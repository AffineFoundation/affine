#!/usr/bin/env python3
"""SN120 liquid: publish every eval result and every rollout to affine.io (Jacob pt1079u, 2026-12-11 19:19 UTC).

Writes, under <site>/public/:
  evals.json                                  live head, payout weights, waiting + in-flight seats, every finished eval
  evals/rollouts/index.json                   every published rollout file (rows, bytes, sha256, url)
  evals/rollouts/seats/<seat>.jsonl.gz        candidate (miner LoRA) rollouts of one eval seat
  evals/rollouts/kings/<bank>.jsonl.gz        king (head) rollouts of one king bank (gate or confirmation draw)

Never published: miner batch files (batch.json), job files, LoRA files or store paths, hosts/ports/IPs of eval nodes,
salts, seeds of the schedule, keys or tokens. (train_report.seed is the one-way training seed, published since 2026-12-14.) Rollout files are immutable and written once (incremental).
All times are UTC.
"""
import gzip, hashlib, json, os, re, sys, tarfile, time, fcntl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seq_params import seq_params, not_sequential
import live_merge as LM
try:
    import seq_recon
except Exception:   # needs the sn120_v2 code (venv python); without it records lacking the block keep inferred params only
    seq_recon = None
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

LIQ = Path("/home/operator/sn120-liquid")
RES, SEATS, KB, ASSIGN = LIQ / "results", LIQ / "seats", LIQ / "kingbank", LIQ / "assignments.jsonl"
WEIGHTS = Path("/home/operator/sn120-v2-weights/weights_state.json")
SITE = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/operator/subnet120/affine/website")
PUB = SITE / "public"
OUT = PUB / "evals"
URL = "https://affine.io/public"
STATE = Path("/home/operator/sn120-liquid-publish/state")
SCHEMA = "sn120-liquid-public-evals-1"
WITHHELD = [0]  # rollout rows dropped by the privacy guard this run
# 2026-12-13T10:55Z (Validator): live-head rollouts (king bank + candidate rollouts carry the live eval prompts) are held
# privately until the head is superseded, then published. Six seats trained on the published live bank (eval contamination).
HOLD = STATE / "held_public"
HEAD = [None]  # live head8 for this run
DQF = LIQ / "disqualified_seats.json"
def live_head():
    try: return (KB / "CURRENT").read_text().strip() or None
    except Exception: return None
def is_live(h):
    return bool(HEAD[0] and h and str(h).startswith(HEAD[0]))
def _mv(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True); os.replace(src, dst)
def hold_rel(rel): _mv(PUB / rel, HOLD / rel)
def release_rel(rel):
    if not (PUB / rel).exists(): _mv(HOLD / rel, PUB / rel)
def sweep_kings():
    """move any public king file of the live head (incl. backups) to HOLD; release held files of superseded heads."""
    kd = PUB / "evals/rollouts/kings"; hd = HOLD / "evals/rollouts/kings"
    if HEAD[0] and kd.is_dir():
        for p in kd.iterdir():
            if p.name.startswith(HEAD[0]): hold_rel("evals/rollouts/kings/" + p.name)
    if hd.is_dir():
        for p in hd.iterdir():
            if not (HEAD[0] and p.name.startswith(HEAD[0])): release_rel("evals/rollouts/kings/" + p.name)

def utc(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)) if ts is not None else None

def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(data); os.chmod(tmp, 0o644); os.replace(tmp, path)

def write_gz(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    n = 0
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as out:
        for r in rows:
            try:
                scrub_check(r)
            except ValueError:
                WITHHELD[0] += 1
                continue
            out.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"); n += 1
    h = hashlib.sha256()
    with tmp.open("rb") as f:
        for c in iter(lambda: f.read(8 << 20), b""): h.update(c)
    os.chmod(tmp, 0o644); os.replace(tmp, path)
    return n, path.stat().st_size, h.hexdigest()

# ---- privacy guard: refuse to publish anything that looks private
def _node_hosts():
    hosts = set()
    for p in LIQ.glob("allowed_*.txt*"):
        for tok in p.read_text().split():
            hosts.add(tok.split(":")[0])
    for p in LIQ.glob("addnode-*.log"):
        hosts.add(p.name[len("addnode-"):-len(".log")])
    for l in ASSIGN.read_text().splitlines():
        try: h = json.loads(l).get("host")
        except Exception: continue
        if h: hosts.add(h)
    return {h for h in hosts if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", h)}
NODE_HOSTS = _node_hosts()
BAD = ["/root/liq", "/home/operator", "batch.json", "private/ff", "r2.cloudflarestorage", "X-Amz-", "pending/rounds",
       "SECRET_ACCESS", "ACCESS_KEY_ID"]
BAD_RE = re.compile("|".join([re.escape(b) for b in BAD] + [r"(?<![\d.])" + re.escape(h) + r"(?![\d])" for h in NODE_HOSTS]))
# Fast path, same matches as BAD_RE: substring tests for the literals, and every IPv4-shaped token with the same
# boundaries ((?<![\d.]) ... (?!\d)) checked against NODE_HOSTS. BAD_RE's 37-host alternation with lookbehinds took
# ~22 ms per 30 KB rollout row (~90 s per seat), which made a 30-seat wave overrun the unit's 3600 s timeout (2026-12-12 UTC).
_ANY_IP_RE = re.compile(r"(?<![\d.])\d+\.\d+\.\d+\.\d+(?!\d)")
def scrub_check(obj):
    s = json.dumps(obj, ensure_ascii=False)
    hit = next((b for b in BAD if b in s), None)
    if hit is None and NODE_HOSTS:
        hit = next((m.group(0) for m in _ANY_IP_RE.finditer(s) if m.group(0) in NODE_HOSTS), None)
    if hit is not None:
        raise ValueError(f"privacy guard refused a row (matched a private pattern of {len(hit)} chars)")

# ---- state
def load_state():
    try: return json.loads((STATE / "state.json").read_text())
    except Exception: return {"seats": {}, "kings": {}, "gold": {}}
def save_state(st):
    STATE.mkdir(parents=True, exist_ok=True); os.chmod(STATE.parent, 0o700)
    tmp = STATE / ".state.tmp"; tmp.write_text(json.dumps(st)); os.replace(tmp, STATE / "state.json")

# ---- assignments
def assignments():
    started, finished, live = {}, {}, {}
    eps = set((LIQ / "allowed_endpoints.txt").read_text().split()) if (LIQ / "allowed_endpoints.txt").exists() else None
    for l in ASSIGN.read_text().splitlines():
        try: d = json.loads(l)
        except Exception: continue
        sid = d.get("seat")
        if "event" in d:
            if d["event"] == "seat_finished" and sid: finished[sid] = d.get("utc")
            continue
        if sid and "host" in d:
            started[sid] = d.get("started_utc")
            if eps is None or f"{d['host']}:{d['port']}" in eps:
                live[(d["host"], d["port"], d["gpu"])] = sid
    return started, finished, set(live.values())

_PATH_RE = re.compile(r"(/root/liq|/home/operator|/tmp)[^\s'\",;)]*")
_IP_RE = re.compile(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?(?![\d.])")
def clean_text(v):
    """Free-text runner reasons can quote node paths or hosts: replace them before publishing."""
    if not isinstance(v, str): return v
    return _IP_RE.sub("<host>", _PATH_RE.sub("<node path>", v))

def phase_of(sid, rec=None, job=None):
    """gate|confirm for legacy two-stage seats; sequential for SEQ-Balanced seats (Jacob 2026-12-11 21:49 UTC)."""
    if (rec and rec.get("sequential")) or (job and job.get("preset") == "seq_balanced"):
        return "sequential"
    # runner bug: some SEQ seats' records lack the sequential block and the tgz has no job.json; the seat's own job template says what it ran
    if not sid.startswith("c") and seat_preset(sid) == "seq_balanced":
        return "sequential"
    return "confirm" if sid.startswith("c") else "gate"
def seat_preset(sid):
    try: return json.loads((SEATS / sid / "job.template.json").read_text()).get("decision", {}).get("preset")
    except Exception: return None
def seat_parts(sid):
    m = re.match(r"^c?(\d+)-([1-9A-HJ-NP-Za-km-z]{8})-([0-9a-f]{8})", sid)
    return (int(m.group(1)), m.group(2), m.group(3)) if m else (None, None, None)

KEEP_REC = ["uid", "hotkey", "status", "reason", "z", "se", "delta", "n", "pass_rate", "king_pass_rate", "head_version_id",
            "batch_sha256", "lora_hash", "registration_block", "king_mode", "serve_mode", "gpu_name", "gpu_hours", "wall_s",
            "stopped_at_look", "stop_reason", "params_hash", "draw_digest", "code_digest", "king_bank_digest",
            "ln_lambda", "ln_fut", "sequential"]
def train_seed_scope(round_seed, batch, seed):
    """2026-12-14 (Validator): which recipe produced train_report.seed (llms.txt promises the train report states it).
    round = int(sha256("<round_seed>|train"))>>193, one seed for every seat on a head; batch = ...|train|<batch_sha256>.
    The seed is a one-way hash; round_seed itself stays private."""
    if not round_seed: return None
    for scope, text in (("round", f"{round_seed}|train"), ("batch", f"{round_seed}|train|{batch}")):
        if int(hashlib.sha256(text.encode()).hexdigest(), 16) >> 193 == seed: return scope
    return None
def backfill_seed(st):
    """one-time per seat: re-read record.json of cached seats so train_report carries seed/train_seed_scope (2026-12-14)."""
    done = set(st.setdefault("seed_backfill", []))
    for sid, c in st["seats"].items():
        if sid in done or not c.get("record"): continue
        try:
            with tarfile.open(RES / sid / "seat.tgz") as tf:
                rec = json.load(tf.extractfile("./record.json"))
            c["record"]["train_report"] = public_record(rec)["train_report"]
        except Exception:
            continue
        done.add(sid)
    st["seed_backfill"] = sorted(done)
def public_record(rec):
    out = {k: rec.get(k) for k in KEEP_REC if k in rec}
    if "n" in rec: out["n_tasks"] = rec.get("n")
    ch = rec.get("cap_hit") or {}
    out["cap_hit"] = {k: ch.get(k) for k in ("rate", "null_rate", "passed") if k in ch}
    kl = rec.get("kl_gate") or {}
    out["kl_gate"] = {k: kl.get(k) for k in ("enabled", "kl_tok", "kl_seq", "kl_seq_se", "kl_k", "kl_tokens") if k in kl}
    tr = rec.get("train_report") or {}
    out["train_report"] = {k: tr.get(k) for k in ("loss", "steps", "tokens", "step_norm", "norm_before_cap", "dropped_rows", "truncated_rows", "wall_s", "seed") if k in tr}
    if tr.get("seed") is not None:
        scope = train_seed_scope(rec.get("round_seed"), rec.get("batch_sha256"), tr["seed"])
        if scope: out["train_report"]["train_seed_scope"] = scope
    co = rec.get("challenger_outcomes") or []
    out["candidate_outcomes"] = co[0] if len(co) == 1 else co
    no = rec.get("null_outcomes") or []
    if no: out["king_outcomes"] = no[0] if len(no) == 1 else no
    return out

def _caps(names):
    return sorted(n for n in names if "/rollouts/liquid/captures/" in n and n.endswith(".jsonl"))

def meta_tgz(sid, tgz, key):
    """Cheap pass (worker process): record/job metadata of one finished seat; rollouts are published later."""
    tgz = Path(tgz)
    c = {"key": key, "collected_at": utc(tgz.stat().st_mtime), "record": None, "job": None, "rollouts": None}
    try:
        with tarfile.open(tgz) as tf:
            names = tf.getnames()
            if "./record.json" in names:
                c["record"] = public_record(json.load(tf.extractfile("./record.json")))
            if "./job.json" in names:
                j = json.load(tf.extractfile("./job.json"))
                try: head = j["contract"]["head"]["head"]["version_id"]
                except Exception: head = None
                c["job"] = {"uid": j.get("uid"), "hotkey": j.get("hotkey"), "batch_sha256": j.get("batch_sha256"), "head_version_id": head,
                            "registration_block": j.get("registration_block"), "preset": (j.get("decision") or {}).get("preset")}
            if _caps(names):
                c["pending_rollouts"] = True
    except (tarfile.TarError, EOFError, OSError, ValueError) as e:
        c["error"] = type(e).__name__
    return sid, c

def rollouts_tgz(sid, tgz, c):
    """Slow pass (worker process): write the seat's rollout file once. Returns (sid, rollouts|None, error|None, gold, withheld)."""
    WITHHELD[0] = 0
    gold = {}
    try:
        with tarfile.open(tgz) as tf:
            caps = _caps(tf.getnames())
            meta = c.get("record") or c.get("job") or {}
            uid, hk8, _ = seat_parts(sid)
            def rows():
                for n in caps:
                    f = tf.extractfile(n)
                    for line in f:
                        try: r = json.loads(line)
                        except Exception: continue
                        if r.get("task_id") is not None and r.get("gold_answer") is not None:
                            gold[r["task_id"]] = r["gold_answer"]
                        yield {"seat": sid, "phase": phase_of(sid, c.get("record"), c.get("job")), "uid": meta.get("uid", uid), "hotkey": meta.get("hotkey"),
                               "head_version_id": meta.get("head_version_id"), "role": r.get("role"), "model": r.get("model_version_id"),
                               "sample_index": r.get("sample_index"), "task_pos": r.get("task_pos"), "task_id": r.get("task_id"),
                               "prompt": r.get("prompt"), "gold_answer": r.get("gold_answer"), "completion": r.get("completion_text"),
                               "extracted_answer": r.get("extracted_answer"), "outcome": r.get("outcome"), "reward": r.get("reward"),
                               "capped": r.get("capped"), "output_tokens": r.get("output_tokens"), "finish_reason": r.get("finish_reason")}
            rel = f"evals/rollouts/seats/{sid}.jsonl.gz"
            n, size, sha = write_gz(PUB / rel, rows())  # 2026-12-13 17:46Z (Jacob): live-head candidate rollouts are public (king bank stays held)
        return sid, {"path": rel, "url": f"{URL}/{rel}", "rows": n, "bytes": size, "sha256": sha}, None, gold, WITHHELD[0]
    except (tarfile.TarError, EOFError, OSError, ValueError) as e:
        if isinstance(e, ValueError) and "privacy guard" in str(e):
            raise
        return sid, None, type(e).__name__, gold, WITHHELD[0]

def publish_king(name, st):
    d = KB / name
    req_p, out_p, bank_p, meta_p = d / "requests.jsonl", d / "out.jsonl", d / "bank.json", d / "meta.json"
    if not (req_p.exists() and out_p.exists() and bank_p.exists() and meta_p.exists()):
        return st["kings"].get(name)
    key = f"{out_p.stat().st_size}:{int(out_p.stat().st_mtime)}:{bank_p.stat().st_size}"
    held = bool(HEAD[0] and name.startswith(HEAD[0]))
    c = st["kings"].get(name)
    if c and c.get("key") == key and bool(c.get("held")) == held and (held or (PUB / c.get("path", "-")).exists()):
        return c
    meta, bank = json.loads(meta_p.read_text()), json.loads(bank_p.read_text())
    reqs = {}
    for l in req_p.open():
        r = json.loads(l); reqs[r["i"]] = r
    n_tasks = int(meta.get("n_tasks") or 0)
    nulls = bank.get("null_outcomes") or []
    phase = "confirm" if name.endswith("-c2000") else "sequential" if "-s4000" in name else "gate"
    gold = st["gold"]
    def rows():
        for l in out_p.open():
            o = json.loads(l); r = reqs.get(o.get("i")) or {}
            s = o.get("s"); i = o.get("i")
            # kb_prep writes i = draw position (0..n_tasks-1) with s separate; older banks may use i + s*n_tasks.
            pos = (i if 0 <= i < n_tasks else i - s * n_tasks) if (n_tasks and isinstance(s, int) and isinstance(i, int)) else None
            oc = nulls[s][pos] if (isinstance(s, int) and pos is not None and s < len(nulls) and 0 <= pos < len(nulls[s])) else None
            body = r.get("body") or {}
            yield {"bank": name, "phase": phase, "head_version_id": meta.get("head_version_id"), "role": "king",
                   "sample_index": s, "task_pos": pos, "task_id": o.get("t"), "prompt": body.get("messages"),
                   "gold_answer": gold.get(o.get("t")), "completion": o.get("text"), "outcome": oc,
                   "reward": (1.0 if oc == "P" else 0.0) if oc else None, "capped": o.get("capped"), "output_tokens": o.get("tokens"),
                   "sampling": {k: body.get(k) for k in ("max_tokens", "temperature", "top_p", "top_k") if k in body}}
    rel = f"evals/rollouts/kings/{name}.jsonl.gz"
    if held:
        hold_rel(rel)
        n, size, sha = (len(nulls) * n_tasks) if nulls else None, None, None
    elif (HOLD / rel).exists() and c and c.get("key") == key and c.get("sha256"):
        release_rel(rel); n, size, sha = c.get("rows"), c.get("bytes"), c.get("sha256")
    else:
        n, size, sha = write_gz(PUB / rel, rows())
    k_bank = len(nulls) or meta.get("K")
    try:  # AFF-154: finite-K bank term = sd of the bank's shared bias (equal weights; info only)
        bse = (sum(sum(1 for t in nulls if t[i] == "P") * (k_bank - sum(1 for t in nulls if t[i] == "P")) / (k_bank * (k_bank - 1)) / k_bank
                   for i in range(n_tasks)) ** 0.5 / n_tasks) if (k_bank or 0) >= 2 and n_tasks else None
    except Exception:
        bse = None
    c = {"key": key, "head_version_id": meta.get("head_version_id"), "phase": phase, "n_tasks": n_tasks, "samples_per_task": k_bank,
         "king_bank_se": round(bse, 6) if bse is not None else None, "pushed": (d / "PUSHED").exists(),
         "max_output_tokens": meta.get("max_output_tokens"), "path": rel, "url": None if held else f"{URL}/{rel}", "rows": n, "bytes": size, "sha256": sha,
         "published_at": None if held else utc(time.time()), "held": held,
         **({"held_reason": "live head: king-bank rollouts are published once this head is superseded"} if held else {})}
    st["kings"][name] = c; save_state(st)
    return c

CONF_Z = 0.5  # legacy confirmation bar (positions 2000-4000); same rule as crownwatch.passes()
def relabel_confirmation(e):
    """Legacy confirmation seats (c*) run the runner's gate decision (z > 1.5), so the raw record's status/reason is
    judged against the wrong bar. Re-judge with the real confirmation rule: n == 2000, z > 0.5, delta > 0."""
    if e.get("phase") != "confirm" or e.get("status") not in ("win", "lost") or e.get("z") is None or e.get("n") != 2000:
        return
    z, delta = float(e["z"]), float(e.get("delta") or 0)
    e["runner_status"], e["runner_reason"] = e["status"], e.get("reason")
    ok = z > CONF_Z and delta > 0
    e["status"] = "win" if ok else "lost"
    e["confirmed"] = ok
    e["reason"] = (f"confirmation passed: z {z:.3f} is above {CONF_Z} with delta {delta:+.5f} over the king" if ok else
                   f"confirmation failed: " + (f"delta {delta:+.5f} does not beat the king; " if delta <= 0 else "") +
                   (f"z {z:.3f} is not above {CONF_Z}" if z <= CONF_Z else f"z {z:.3f}"))
    e["threshold"] = {"z": CONF_Z, "rule": "confirmation: 2000 tasks (positions 2000-4000), z > 0.5 and delta > 0"}

WORKERS = int(os.environ.get("SN120_PUBLISH_WORKERS", "12"))
ROLLOUT_BUDGET_S = int(os.environ.get("SN120_PUBLISH_ROLLOUT_BUDGET_S", "2400"))  # unit TimeoutStartSec is 3600

def main():
    STATE.mkdir(parents=True, exist_ok=True)
    lock = open(STATE / ".lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: print("another publish run is active"); return 0
    t0 = time.time()
    st = load_state(); st.setdefault("gold", {})
    HEAD[0] = live_head()
    # 1) metadata of new/changed seats, in parallel (cheap)
    todo = []
    for sid in sorted(os.listdir(RES)):
        tgz = RES / sid / "seat.tgz"
        if not tgz.is_file() or tgz.stat().st_size == 0: continue
        s = tgz.stat(); key = f"{s.st_size}:{int(s.st_mtime)}"
        c = st["seats"].get(sid)
        if not (c and c.get("key") == key): todo.append((sid, str(tgz), key))
    if todo:
        with ProcessPoolExecutor(max_workers=min(WORKERS, len(todo))) as ex:
            for sid, c in ex.map(meta_tgz, *zip(*todo)):
                st["seats"][sid] = c
        save_state(st)
    backfill_seed(st); save_state(st)
    # 2) evals.json first, so verdicts never wait on rollout export
    build_and_write(st)
    # 3) rollout files of seats that still need them, in parallel, within a time budget; then refresh evals.json
    pending = [sid for sid, c in st["seats"].items() if c.get("pending_rollouts") and (RES / sid / "seat.tgz").is_file()]
    if pending:
        ex = ProcessPoolExecutor(max_workers=min(WORKERS, len(pending)))
        futs = [ex.submit(rollouts_tgz, sid, str(RES / sid / "seat.tgz"), st["seats"][sid]) for sid in pending]
        try:
            for f in as_completed(futs, timeout=ROLLOUT_BUDGET_S):
                sid, roll, err, gold, withheld = f.result()
                c = st["seats"][sid]; c.pop("pending_rollouts", None)
                if roll: c["rollouts"] = roll
                if err: c["error"] = err
                st["gold"].update(gold); WITHHELD[0] += withheld
                save_state(st)
        except TimeoutError:
            print(f"rollout budget {ROLLOUT_BUDGET_S}s reached; remaining seats continue next run")
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
        build_and_write(st)
    print(json.dumps({"run_s": round(time.time() - t0, 1), "seats_meta": len(todo), "seats_rollouts": len(pending)}))
    return 0

def build_and_write(st):
    HEAD[0] = live_head(); sweep_kings()
    try: dq = json.loads(DQF.read_text()).get("seats") or {}
    except Exception: dq = {}
    started, finished, live = assignments()
    now = time.time()
    # finished evals (every result dir; incremental)
    evals = []
    for sid in sorted(os.listdir(RES)):
        tgz = RES / sid / "seat.tgz"
        if not tgz.is_file() or tgz.stat().st_size == 0: continue
        c = st["seats"].get(sid)
        if c is None: continue
        uid, hk8, b8 = seat_parts(sid)
        rec, job = c.get("record"), c.get("job") or {}
        e = {"seat": sid, "phase": phase_of(sid, rec, job), "uid": (rec or job).get("uid", uid), "hotkey": (rec or job).get("hotkey"),
             "batch_sha256": (rec or job).get("batch_sha256"), "head_version_id": (rec or job).get("head_version_id"),
             "started_at": started.get(sid), "finished_at": finished.get(sid) or c.get("collected_at")}
        if rec:
            e.update({k: v for k, v in rec.items() if k not in e or e[k] is None})
        else:
            e["status"] = "interrupted"
            e["reason"] = "runner stopped before a verdict (requeued, superseded by a new king, or infrastructure); no score"
        relabel_confirmation(e)
        e.update(seq_params(e.get("started_at"), e.get("sequential")) if e["phase"] == "sequential" else not_sequential())
        if e["phase"] == "sequential" and not e.get("sequential") and seq_recon and e.get("candidate_outcomes"):
            _rc = st.setdefault("recon", {}).get(sid)
            if _rc is None:
                try:
                    _co = e["candidate_outcomes"]; _rc = seq_recon.reconstruct(sid, [_co] if isinstance(_co, str) else list(_co), e.get("started_at"))
                except Exception as _ex:
                    _rc = {"error": type(_ex).__name__}
                st["recon"][sid] = _rc
            if _rc.get("trajectory"):
                _sp, _t = _rc["sp"], _rc["trajectory"][-1]
                e.update(_sp)
                e["sequential"] = {"preset": "seq_balanced", "L": _sp["seq_l"], "theta_a": _sp["seq_theta_a"], "alpha_target": _sp["seq_alpha"], "tau": _sp["seq_tau"], "K": _sp["seq_k"],
                                   "chunk": _sp["seq_chunk"], "n_min": _sp["seq_n_min"], "max_n": _sp["seq_max_n"], "n_draw": 4000, "looks_evaluated": len(_rc["trajectory"]),
                                   "verdict": _rc["verdict"], "stop_n": _rc["stop_n"], "king_bank_k": _rc.get("king_bank_k"), "trajectory": _rc["trajectory"],
                                   "inferred": True, "reconstructed_from": "candidate outcomes + king bank + IRT draw weights (runner record lacks the sequential block)"}
                e["ln_lambda"], e["ln_fut"], e["stopped_at_look"] = _rc["ln_lambda"], _rc["ln_fut"], _rc["stop_n"]
                e["runner_reason"] = e.get("reason")
                if _rc["verdict"] == "win": e["stop_reason"] = e["reason"] = "sequential crown: ln Lambda %.3f >= %g at %d tasks" % (_rc["ln_lambda"], _sp["seq_l"], _rc["stop_n"])
                elif _rc["verdict"] == "drop":
                    e["stop_reason"] = e["reason"] = ("sequential futility: ln LR(0 vs +%g) %.3f >= ln %g at %d tasks" % (_sp["seq_theta_a"], _rc["ln_fut"], _sp["seq_k"], _rc["stop_n"])
                        if _rc["ln_fut"] is not None and _rc["ln_fut"] >= _sp["seq_ln_k"] else
                        "sequential horizon %d reached: ln Lambda %.3f < %g" % (_rc["stop_n"], _rc["ln_lambda"], _sp["seq_l"]))
                if (_rc["verdict"] == "win") != (e.get("status") == "win"): e["recon_status_mismatch"] = _rc["verdict"]
        # 2026-12-14 statusfix: the status must follow the SEQ verdict. Runner records that lack the sequential block carry the
        # legacy gate decision ("entry 0 ... z above 1.5" -> win), and the recon above only rewrote reason/stop_reason, so a
        # seat that ran to the 4000 horizon without crossing L was published as status "win" (223-5FAccmZN-5a62b39e-r1).
        _sv = (e.get("sequential") or {}).get("verdict") if e["phase"] == "sequential" else None
        _want = {"win": "win", "drop": "lost"}.get(_sv)
        if _want and e.get("status") in ("win", "lost") and e["status"] != _want:
            e.setdefault("runner_status", e["status"]); e.setdefault("runner_reason", e.get("reason"))
            e["status"] = _want
            e.pop("recon_status_mismatch", None)
        if e["phase"] == "sequential" and not e.get("sequential"):  # runner bug: some records lack the block; give the viewers this run's own cutoffs (never today's)
            e["sequential"] = {"preset": "seq_balanced", "L": e["seq_l"], "theta_a": e["seq_theta_a"], "alpha_target": e["seq_alpha"], "tau": e["seq_tau"], "K": e["seq_k"],
                               "chunk": e["seq_chunk"], "n_min": e["seq_n_min"], "max_n": e["seq_max_n"], "inferred": True}
        for k in ("reason", "stop_reason"):
            if k in e: e[k] = clean_text(e[k])
        r = c.get("rollouts")
        if r: release_rel(r["path"])   # candidate rollouts are public at once, live head included (Jacob 2026-12-13 17:46 UTC); only the king bank stays held
        e["rollouts"] = {"url": r["url"], "rows": r["rows"]} if r and (PUB / r["path"]).exists() else None
        if sid in dq:
            e["original_status"] = e.get("status"); e["status"] = "disqualified"
            e["disqualified"] = {"reason": dq[sid].get("reason"), "at": dq[sid].get("at"),
                                 "detail": "training batch contained live eval tasks (published king-bank prompts); excluded from crowning"}
            # 2026-12-13 Option A: the legacy runner reason ("entry 0 had the highest mean pass rate...") must not stay on a disqualified seat.
            _c = dq[sid].get("counts") or {}
            e["original_reason"] = e.get("reason")
            e["reason"] = clean_text("%s: training batch contained live eval tasks (%s of %s training rows matched eval prompts, %s copies of published king rollouts); disqualified, never crowns" % (
                dq[sid].get("reason") or "eval_contamination", _c.get("eval_rows", "?"), _c.get("rows", "?"), _c.get("king_copies", "?")))
        evals.append(e)
    # kings
    kings = {}
    for name in sorted(os.listdir(KB)):
        if (KB / name).is_dir():
            k = publish_king(name, st)
            if k: kings[name] = k
    # waiting + in flight
    done_or_res = set(finished) | {e["seat"] for e in evals}
    waiting, inflight = [], []
    for sid in sorted(os.listdir(SEATS)):
        if sid.startswith("."): continue
        try: sj = json.loads((SEATS / sid / "seat.json").read_text())
        except Exception: sj = {}
        uid, hk8, b8 = seat_parts(sid)
        row = {"seat": sid, "phase": phase_of(sid, job={"preset": seat_preset(sid)}), "uid": sj.get("uid", uid), "hotkey": sj.get("hotkey"), "batch_sha256": sj.get("batch_sha256"),
               "head_version_id": sj.get("head"), "prepared_at": sj.get("prepared_utc")}
        if sj.get("free_reeval"):  # one-time free re-eval on a new head (carry-forward or stale-head abort), Jacob 2026-12-11
            row.update(free_reeval=True, carry_forward_count=int(sj.get("carry_forward_count") or 0), carry_reason=sj.get("carry_reason"))
        if sid in live and sid not in finished:
            row["started_at"] = started.get(sid); inflight.append(row)
        elif sid not in started:
            waiting.append(row)
    # also confirmations in flight that live outside seats/
    for sid in sorted(live):
        if sid in finished or any(r["seat"] == sid for r in inflight): continue
        uid, hk8, b8 = seat_parts(sid)
        inflight.append({"seat": sid, "phase": phase_of(sid), "uid": uid, "hotkey": None, "batch_sha256": None, "head_version_id": None,
                         "prepared_at": None, "started_at": started.get(sid)})
    head_name = (KB / "CURRENT").read_text().strip() if (KB / "CURRENT").exists() else None
    head_full = None
    # SEQ-Balanced heads only have a <head>-s4000 bank (no plain gate bank): read the head id from whichever bank exists.
    head_bank = next((n for n in ((head_name, f"{head_name}-s4000", f"{head_name}-c2000") if head_name else ()) if n in kings), None)
    # AFF-154 (Jacob 2026-12-13 03:00 UTC): the live sequential bank is the PUSHED <head>-s4000* bank with the most king samples (K=8 default, K=16 after a deepening pass)
    seq_live = sorted((n for n in kings if head_name and n.startswith(f"{head_name}-s4000") and (KB / n / "PUSHED").exists()),
                      key=lambda n: (kings[n].get("samples_per_task") or 0, n))
    if seq_live: head_bank = seq_live[-1]
    guard = None
    try:
        guard = json.loads((LIQ / "state" / "bankguard" / f"{head_name}.json").read_text()) if head_name else None
        guard = {k: guard.get(k) for k in ("status", "k_now", "k_target", "triggered_at", "finished_seats", "crowns", "median_delta_pp", "reason") if k in guard}
    except Exception:
        guard = None
    for n in ((head_name, f"{head_name}-s4000", f"{head_name}-c2000") if head_name else ()):
        try: head_full = json.loads((KB / n / "meta.json").read_text())["head_version_id"]; break
        except Exception: pass
    if not head_full:
        try:
            _sh = json.loads((PUB / "head.json").read_text())
            _vid = (_sh.get("head") or _sh).get("version_id")
            if _vid and (not head_name or str(_vid).startswith(head_name)):
                head_full = _vid
        except Exception:
            pass
    weights = None
    try:
        w = json.loads(WEIGHTS.read_text())["last_valid"]
        weights = {"block": w.get("block"), "computed_at": utc(w.get("computed_at")), "rule": "Run 2 trust payout: UID 0 receives 1.0 until the first Run 2 king is crowned. After that, the last 5 crown slots each hold 1/5 of emission, and a crowned slot pays its king (1/5) x that king's rolling 8-epoch trust score if the hotkey is still registered on that UID. Miner emission is capped at 10% in total. All remaining weight burns to UID 0.",
                   "weights": {str(k): v for k, v in sorted(w.get("weights", {}).items(), key=lambda kv: int(kv[0]))}}
    except Exception: pass
    with_r = [e for e in evals if e["rollouts"]]
    doc = {"schema": SCHEMA, "generated_at": utc(now), "netuid": 120,
           "note": ("Every SN120 liquid eval result is public. In-progress evals are public in real time (since 2026-12-13 17:46 UTC): in_flight[].checkpoints / .live carry every scored 128-task look with that run's own cutoff "
                    "(seq_l, seq_theta_a, seq_alpha), and candidate rollouts are published as they are scored (in_flight[].live_rollouts; append-only gzip files, listed in "
                    "rollouts/index.json with live=true). The live head's king bank (all 4000 eval prompts) is held until a new king is crowned, then published. Miner batch files stay private. "
                    "Seats whose training batch contains live eval tasks are disqualified (status 'disqualified', reason eval_contamination)."),
           "rules": {"eval": ("Epochs (since 2026-12-14 17:40 UTC): when an epoch starts, every paid batch that has not been evaluated yet and was uploaded "
                     "before the start runs; unpaid or already-evaluated batches never run, and later uploads wait for the next epoch. No participant cap."),
                     "sequential": ("Retired 2026-12-14 17:40 UTC: there is no sequential test and scoring never stops early. Every batch runs all 4000 tasks of the "
                     "epoch draw; score = draw-weighted pass rate. The epoch closes automatically when every evaluation finishes, and the highest final "
                     "eligible score is crowned (no bar; ties go to the earliest queued). A batch byte-identical to an earlier-queued batch apart from the "
                     "hotkey is ineligible (only the earliest copy competes). A batch is cut at 200 minutes of runtime or after 30 minutes with no "
                     "progress: it fails and is ineligible, and the epoch does not wait for it. sequential_params are historical and decide nothing."),
                     "sequential_params": {"tau": 0.005, "L": 0.91, "L_rule": "max(0.91, 0.91 + 0.383*ln(M)), M = seats on the head at dispatch (1..64), per-seat seq_l shown on each run", "theta_a": 0.015, "K": 10, "chunk": 128, "n_min": 256, "max_n": 4000, "alpha": 0.10},
                     "king_bank": ("Each head has a king bank of K=8 king samples per task on the epoch's 4000-task draw (head.king_bank.k and head.king_bank.rows); "
                     "the king's score is the bank's draw-weighted pass rate. A bank is published after the next crown."),
                     "legacy": "runs before epochs (before 2026-12-14 17:40 UTC) used retired round-era gates (z gates, confirmation, SEQ-Balanced); their fields decide nothing now.",
                     "payout": "Run 2 trust payout: UID 0 receives 1.0 until the first Run 2 king is crowned. After that, the last 5 crown slots each hold 1/5 of emission, and a crowned slot pays its king (1/5) x that king's rolling 8-epoch trust score if the hotkey is still registered on that UID. Miner emission is capped at 10% in total. All remaining weight burns to UID 0."},
           "head": {"version_id": head_full,
                    "king_bank": ({"bank": head_bank, "k": kings[head_bank].get("samples_per_task"), "rows": kings[head_bank].get("rows"),
                                   "n_tasks": kings[head_bank].get("n_tasks"), "phase": kings[head_bank].get("phase"),
                                   "king_bank_se": kings[head_bank].get("king_bank_se"), "url": kings[head_bank]["url"],
                                   "published_at": kings[head_bank].get("published_at"), "held": kings[head_bank].get("held"), "held_reason": kings[head_bank].get("held_reason")} if head_bank else None),
                    "king_bank_url": kings[head_bank]["url"] if head_bank else None,
                    "king_bank_sequential": kings[head_bank]["url"] if head_bank and kings[head_bank].get("phase") == "sequential" else (kings.get(f"{head_name}-s4000", {}).get("url") if head_name else None),
                    "bank_guard": guard},
           "weights": weights,
           "counts": {"in_flight": len(inflight), "waiting": len(waiting), "finished": len(evals),
                      "finished_with_verdict": sum(1 for e in evals if e.get("status") != "interrupted"),
                      "finished_with_rollouts": len(with_r), "candidate_rollouts": sum(e["rollouts"]["rows"] for e in with_r),
                      "king_rollouts": sum(k["rows"] for k in kings.values())},
           "in_flight": inflight, "waiting": waiting,
           "evals": sorted(evals, key=lambda e: (e.get("finished_at") or ""), reverse=True),
           "rollouts_index": f"{URL}/evals/rollouts/index.json"}
    idx = {"schema": "sn120-liquid-public-rollouts-1", "generated_at": utc(now),
           "row_schema": {"candidate": ["seat", "phase", "uid", "hotkey", "head_version_id", "role", "model", "sample_index", "task_pos", "task_id",
                                        "prompt", "gold_answer", "completion", "extracted_answer", "outcome", "reward", "capped", "output_tokens", "finish_reason"],
                          "king": ["bank", "phase", "head_version_id", "role", "sample_index", "task_pos", "task_id", "prompt", "gold_answer",
                                   "completion", "outcome", "reward", "capped", "output_tokens", "sampling"],
                          "outcome_codes": {"P": "pass", "F": "fail", "C": "hit the output-token cap", "E": "error / no gradable answer"}},
           "seats": [{"seat": e["seat"], "phase": e["phase"], "uid": e["uid"], "hotkey": e["hotkey"], "head_version_id": e["head_version_id"],
                      "status": e.get("status"), **st["seats"][e["seat"]]["rollouts"]} for e in with_r],
           "kings": [{"bank": n, **{k: v for k, v in c.items() if k != "key"}} for n, c in sorted(kings.items())]}
    for i in idx["seats"]: i.pop("key", None)
    _lk = LM.lock()   # shared with live_evals.py: a full rebuild merges the live state, never overwrites it with an older patch
    try:
        try: _ls = json.loads((STATE / "live_state.json").read_text())
        except Exception: _ls = {"seats": {}}
        # Epoch block (Jacob 2026-12-14 15:51 UTC: one crown per completed epoch). Public: cohort, live status, scores, result;
        # never seeds before close, coldkeys, batch contents or hosts (sn120_epoch.publish.public_block).
        try:
            import sys as _s; _s.path.insert(0, "/home/operator/sn120-liquid/epoch/pkg")
            from sn120_epoch import state as _est, publish as _epub, config as _ecfg
            _ec = _ecfg.load("/home/operator/sn120-liquid/epoch/epoch_config.json")
            _st = _est.latest("/home/operator/sn120-liquid")
            _rm = _epub.rules_markdown(_ec)
            if "200 minutes" not in _rm and "\n\n" in _rm:  # 2026-12-15 UTC: match llms.txt sections 4-6
                _h, _b = _rm.split("\n\n", 1)
                _rm = (_h + "\n\n- Runs at the epoch start: every paid batch that has not been evaluated yet and was uploaded before the start;\n"
                       "  unpaid or already-evaluated batches never run.\n"
                       "- A batch past 200 minutes of runtime, or with no progress for 30 minutes, is cut: it fails, is ineligible, and the\n"
                       "  epoch does not wait for it.\n" + _b)
            doc.setdefault("rules", {})["epoch"] = _rm
            if _st and _st["status"] != "draft": doc["epoch"] = _epub.public_block(_st)
        except Exception as _e:
            print("epoch_block_error", type(_e).__name__, str(_e)[:200], flush=True)
        LM.apply(doc, idx, _ls)
        # AFF-237 privacy (Dec 22 2026): public copy only; failed/queued Run 2 batches become counts.
        try:
            import privacy_filter as _pf
            print("privacy", json.dumps({"evals": _pf.enforce_evals(doc), "rollouts_index": _pf.enforce_index(idx)}), flush=True)
        except Exception as _pe:
            print("privacy_filter_error", type(_pe).__name__, flush=True)
            doc["waiting_count"] = len(doc.get("waiting") or []); doc["waiting"] = []
        for name, obj in (("evals.json", doc), ("evals/rollouts/index.json", idx)):
            scrub_check(obj)
            ip = re.search(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])", json.dumps(obj))
            if ip: raise ValueError(f"{name}: IPv4-looking text, refusing")
            write_atomic(PUB / name, json.dumps(obj, indent=1, ensure_ascii=False).encode())
    finally:
        _lk.close()
    save_state(st)
    print(json.dumps({"generated_at": doc["generated_at"], **doc["counts"], "rows_withheld_by_guard_this_run": WITHHELD[0]}), flush=True)

if __name__ == "__main__":
    sys.exit(main())
