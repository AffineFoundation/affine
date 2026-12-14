#!/usr/bin/env python3
"""SN120 liquid LIVE publisher (Jacob 2026-12-13 17:46 UTC: publish in-progress eval checkpoint scores and live rollouts in real time).

Every cycle (~45 s, long-running service sn120-liquid-live-evals):
  1. for each in-flight seat, one short ssh per eval node reads only the NEW bytes of the seat's rollout capture file
     (incremental byte offsets, bounded per cycle; unreachable nodes time out and are skipped, never blocking the others);
  2. candidate rows are sanitized (public fields only, same privacy guard as publish_evals.py) and appended to
     public/evals/rollouts/seats/<seat>.jsonl.gz as a new gzip member (append-only; the final file replaces it when the seat finishes);
  3. SEQ-Balanced checkpoints (every complete 128-task prefix: n, delta, se, z, ln_lambda, ln_fut, pass rates) are recomputed
     from the captured outcomes against the king bank with the run's OWN cutoff (seq_l, theta_a, alpha), plus the live partial point;
  4. public/evals.json (in_flight[].live ...), public/evals/rollouts/index.json and public/evals/live.json are patched atomically.
Never published: miner batch files, LoRA files, node hosts/ports/paths, salts/seeds, keys, tokens, private SWE refs.
"""
import sys, os, json, time, gzip, hashlib, subprocess, shlex, fcntl, math, re, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path("/home/operator/sn120-liquid-publish")
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("SN120_CODE", "/home/operator/sn120-liquid/current-code") + "/v2")
_argv = sys.argv; sys.argv = [sys.argv[0], "/home/operator/subnet120/affine/website"]
import publish_evals as P            # privacy guard, paths, row helpers (no side effects at import besides reading allow-lists)
sys.argv = _argv
import live_merge as M
from seq_params import seq_params, K as SEQ_K, N_MIN, CHUNK, MAX_N
from sn120_v2 import judging
from sn120_v2.irt import draw_from_snapshot
from sn120_v2.liquid.decide import seq_statistics

LIQ, SEATS, RES, KB, PUB, STATE = P.LIQ, P.SEATS, P.RES, P.KB, P.PUB, P.STATE
LIVE_STATE = STATE / "live_state.json"
REMOTE = (HERE / "live_remote.py").read_text()
INTERVAL = float(os.environ.get("SN120_LIVE_INTERVAL_S", "40"))
MAX_BYTES = int(os.environ.get("SN120_LIVE_MAX_BYTES", str(12 << 20)))
SSH_TIMEOUT = int(os.environ.get("SN120_LIVE_SSH_TIMEOUT_S", "75"))
LN_K = math.log(SEQ_K)
CTX = {}   # seat -> (weights, bank) cache

def utc(ts=None): return P.utc(time.time() if ts is None else ts)
def log(*a): print(utc(), *a, flush=True)

def load_state():
    try: return json.loads(LIVE_STATE.read_text())
    except Exception: return {"seats": {}}
def save_state(st):
    tmp = LIVE_STATE.with_name(".live_state.tmp"); tmp.write_text(json.dumps(st, separators=(",", ":"))); os.replace(tmp, LIVE_STATE)

def live_seats():
    """seat -> {host, port, gpu, started_at} for dispatched, unfinished seats on allow-listed endpoints."""
    eps = set((LIQ / "allowed_endpoints.txt").read_text().split())
    cur, fin = {}, set()
    for l in P.ASSIGN.read_text().splitlines():
        try: d = json.loads(l)
        except Exception: continue
        if "event" in d:
            if d["event"] == "seat_finished" and d.get("seat"): fin.add(d["seat"])
            continue
        if d.get("seat") and "host" in d and f"{d['host']}:{d['port']}" in eps:
            cur[d["seat"]] = {"host": d["host"], "port": d["port"], "gpu": d.get("gpu"), "started_at": d.get("started_utc")}
    return {s: v for s, v in cur.items() if s not in fin and not (RES / s / "seat.tgz").is_file()}

def ctx_for(sid):
    if sid in CTX: return CTX[sid]
    job = json.loads((SEATS / sid / "job.json").read_text()); seat = json.loads((SEATS / sid / "seat.json").read_text())
    snap = json.loads((LIQ / "irt" / f"{seat['irt_snapshot_id']}.json").read_text())
    stop = job.get("task_stop") or 4000
    draw = draw_from_snapshot(snap, job["round_seed"], stop)
    start = job.get("task_start") or 0
    weights = list(draw.weights[start:stop]); task_ids = list(draw.task_ids[start:stop])
    stem = os.path.basename(job["king_bank_path"])[:-5]
    bank = json.loads((KB / stem / "bank.json").read_text())["null_outcomes"]
    CTX[sid] = {"weights": weights, "task_ids": task_ids, "bank": bank, "uid": job.get("uid"), "hotkey": job.get("hotkey"),
                "head": seat.get("head"), "n": len(weights), "preset": (job.get("decision") or {}).get("preset")}
    return CTX[sid]

def stats_at(ctx, cand, n, sp):
    """one look on the first n tasks: same estimator as the runner (judging.estimate over paired per-task pass rates)."""
    w = ctx["weights"][:n]
    ns = [t[:n] for t in ctx["bank"]]; cs = [t[:n] for t in cand]
    lora, nul = judging.pass_rates(cs, n), judging.pass_rates(ns, n)
    delta, se = judging.estimate(w, [a - b for a, b in zip(lora, nul)])
    z = delta / se if se > 0 else 0.0
    st = seq_statistics(delta, se, theta_a=sp["seq_theta_a"])
    ln_l, ln_f = st if st else (None, None)
    if st is None: status = "continue"
    elif n < N_MIN and n < MAX_N: status = "continue"
    elif ln_f >= LN_K: status = "drop"
    elif z > 0 and ln_l >= sp["seq_l"]: status = "win"
    elif n >= MAX_N: status = "drop"
    else: status = "continue"
    r = lambda v: None if v is None else round(v, 6)
    return {"n": n, "delta": r(delta), "se": r(se), "z": r(z), "ln_lambda": r(ln_l), "ln_fut": r(ln_f), "status": status,
            "pass_rate": r(judging.weighted_mean(w, lora)), "king_pass_rate": r(judging.weighted_mean(w, nul))}

def stats_subset(ctx, cands, idx, sp):
    """same estimator as stats_at, but over an arbitrary set of scored task positions (not a contiguous prefix)."""
    sub = {"weights": [ctx["weights"][i] for i in idx], "bank": ["".join(t[i] for i in idx) for t in ctx["bank"]]}
    return stats_at(sub, ["".join(c[i] for i in idx) for c in cands], len(idx), sp)

EST_MIN_N, SERIES_EVERY_S, SERIES_MAX = 16, 55, 720

def thin_series(series, now):
    """keep every point of the last 2 h and one point per 5 min before that; bound the list at SERIES_MAX."""
    if len(series) <= SERIES_MAX: return series
    out, last = [], None
    for p in series:
        age = now - p[0]
        if age <= 7200 or last is None or p[0] - last >= 300: out.append(p); last = p[0]
    return out[-SERIES_MAX:]

def prefix_len(cands):
    m = None
    for s in cands:
        k = 0
        while k < len(s) and s[k] != "?": k += 1
        m = k if m is None else min(m, k)
    return m or 0

def fetch_node(host, port, seats_spec):
    spec = json.dumps({"seats": seats_spec, "max_bytes": MAX_BYTES}, separators=(",", ":"))
    cmd = ["ssh", "-C", "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=4",
           "-o", f"UserKnownHostsFile={LIQ}/known_hosts_nodes", "-o", "LogLevel=ERROR", f"root@{host}", "python3 - " + shlex.quote(spec)]
    try:
        p = subprocess.run(cmd, input=REMOTE.encode(), capture_output=True, timeout=SSH_TIMEOUT)
    except subprocess.TimeoutExpired:
        return host, port, None, "timeout"
    if p.returncode != 0: return host, port, None, f"ssh rc={p.returncode}"
    out = []
    for l in p.stdout.decode("utf-8", "replace").splitlines():
        if l.strip():
            try: out.append(json.loads(l))
            except Exception: pass
    return host, port, out, None

def public_row(sid, ctx, r):
    tid = r.get("task_id")
    gold = r.get("gold_answer")
    if isinstance(tid, str) and tid.startswith("swe"): gold = None   # private SWE refs never leave AV
    return {"seat": sid, "phase": "sequential", "uid": ctx["uid"], "hotkey": ctx["hotkey"], "head_version_id": ctx["head"], "role": r.get("role"),
            "model": r.get("model_version_id"), "sample_index": r.get("sample_index"), "task_pos": r.get("task_pos"), "task_id": tid,
            "prompt": r.get("prompt"), "gold_answer": gold, "completion": r.get("completion_text"), "extracted_answer": r.get("extracted_answer"),
            "outcome": r.get("outcome"), "reward": r.get("reward"), "capped": r.get("capped"), "output_tokens": r.get("output_tokens"),
            "finish_reason": r.get("finish_reason")}

def seat_file(sid): return PUB / "evals/rollouts/seats" / f"{sid}.jsonl.gz"

def sha_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(8 << 20), b""): h.update(c)
    return h.hexdigest()

def absorb(sid, ss, ctx, chunk):
    """apply one capture chunk to the seat state; append public rows. Returns rows appended."""
    if chunk.get("error") or "lines" not in chunk: return 0
    fname = chunk["file"]
    if chunk.get("reset"):
        ss["cand"] = {}; ss["offsets"] = {}
    n = ctx["n"]
    rows, withheld = [], 0
    for line in chunk["lines"]:
        try: r = json.loads(line)
        except Exception: continue
        if r.get("role") != "candidate" or r.get("task_pos") is None: continue
        pos, s = int(r["task_pos"]), int(r.get("sample_index") or 0)
        if not (0 <= pos < n): continue
        buf = ss["cand"].setdefault(str(s), "?" * n)
        oc = r.get("outcome")
        if isinstance(oc, str) and len(oc) == 1 and buf[pos] == "?":
            ss["cand"][str(s)] = buf[:pos] + oc + buf[pos + 1:]
        row = public_row(sid, ctx, r)
        try: P.scrub_check(row)
        except ValueError: withheld += 1; continue
        rows.append(row)
    ss["withheld"] = ss.get("withheld", 0) + withheld
    if rows:
        blob = gzip.compress(b"".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode() + b"\n" for x in rows), 6, mtime=0)
        PENDING.setdefault(sid, []).append((blob, len(rows)))
    ss["offsets"][fname] = chunk["to"]
    return len(rows)

PENDING = {}   # seat -> [(gzip member, rows)] collected this cycle; appended together right before the public index is patched

def flush_pending(sts):
    """append this cycle's gzip members to the public seat files and update their size/sha (one short burst, so index and files agree)."""
    for sid, parts in PENDING.items():
        ss = sts[sid]; path = seat_file(sid); path.parent.mkdir(parents=True, exist_ok=True)
        if not ss.get("rows") and path.exists(): path.unlink()   # first rows of this seat: start a fresh public file
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            for blob, n in parts:
                os.write(fd, blob); ss["rows"] = ss.get("rows", 0) + n
        finally: os.close(fd)
        ss["bytes"] = path.stat().st_size; ss["sha256"] = sha_of(path); ss["rollouts_updated_at"] = utc()
    PENDING.clear()

def update_checkpoints(sid, ss, ctx, started_at):
    sp = seq_params(started_at, None)
    cands = [ss["cand"][k] for k in sorted(ss["cand"], key=int)]
    n_scored = sum(1 for c in cands[:1] for ch in c if ch != "?") if cands else 0
    pre = prefix_len(cands) if cands else 0
    pre = min(pre, ctx["n"])
    cps = ss.setdefault("checkpoints", [])
    done = {c["n"] for c in cps}
    for stop in range(CHUNK, pre + 1, CHUNK):
        if stop not in done:
            cp = stats_at(ctx, [c[:stop] for c in cands], stop, sp); cp["at"] = utc(); cps.append(cp)
    cps.sort(key=lambda c: c["n"])
    partial = None
    if pre >= 1 and (not cps or cps[-1]["n"] != pre) and pre < ctx["n"]:
        partial = stats_at(ctx, [c[:pre] for c in cands], pre, sp)
    cross = next((c for c in cps if c["status"] != "continue"), None)
    matched = None; est = None
    if cands:  # every task scored by ALL samples so far (not only the contiguous prefix): an ESTIMATE, never an official SEQ look
        idx = [i for i in range(len(cands[0])) if all(c[i] != "?" for c in cands)]
        if len(idx) >= EST_MIN_N:
            e = stats_subset(ctx, cands, idx, sp)
            est = {k: e[k] for k in ("n", "delta", "se", "z", "ln_lambda", "ln_fut", "pass_rate", "king_pass_rate")}
            est.update(official=False, basis="all scored tasks (out-of-order), not a contiguous-prefix SEQ look", at=utc())
            matched = {"n": est["n"], "pass_rate": est["pass_rate"], "king_pass_rate": est["king_pass_rate"], "delta": est["delta"],
                       "note": "all tasks scored so far, not a sequential look (the runner can only judge the contiguous prefix)"}
            ser = ss.setdefault("est_series", []); now = time.time()
            if not ser or now - ser[-1][0] >= SERIES_EVERY_S:
                ser.append([int(now), est["n"], est["ln_lambda"], est["ln_fut"], est["z"]])
                ss["est_series"] = thin_series(ser, now)
    ss["estimate"] = est
    ss["matched"] = matched
    ss.update(n_scored=n_scored, n_prefix=pre, partial=partial, sp=sp, crossed=({"n": cross["n"], "status": cross["status"]} if cross else None),
              updated_at=utc())

def cycle(st):
    t0 = time.time()
    P.NODE_HOSTS = P._node_hosts()
    live = live_seats()
    by_node = {}
    for sid, v in live.items():
        by_node.setdefault((v["host"], v["port"]), {})[sid] = v
    sts = st["seats"]; PENDING.clear()
    for sid in list(sts):
        if sid not in live and not sts[sid].get("done"):
            sts[sid]["done"] = True; sts[sid]["done_at"] = utc(); sts[sid]["done_ts"] = time.time()
    for sid, v in live.items():
        ss = sts.setdefault(sid, {"offsets": {}, "cand": {}, "rows": 0, "bytes": 0, "first_seen": utc()})
        ss.pop("done", None); ss["started_at"] = v["started_at"]; ss["stage"] = ss.get("stage") or "training"
        try:  # crash safety: a public file longer than recorded means a lost state save; cut back to the recorded size
            f = seat_file(sid)
            if ss.get("rows") and f.exists() and f.stat().st_size > ss["bytes"]: os.truncate(f, ss["bytes"])
        except OSError: pass
    ok_nodes, bad_nodes, rows_new = 0, [], 0
    with ThreadPoolExecutor(max_workers=max(1, len(by_node))) as ex:
        futs = [ex.submit(fetch_node, h, p, {sid: sts[sid]["offsets"] for sid in seats}) for (h, p), seats in by_node.items()]
        for f in futs:
            host, port, out, err = f.result()
            if err: bad_nodes.append(err); continue
            ok_nodes += 1
            for chunk in out:
                sid = chunk.get("seat")
                if sid not in live: continue
                try:
                    ctx = ctx_for(sid); ss = sts[sid]
                    n = absorb(sid, ss, ctx, chunk); rows_new += n
                    ss["stage"] = "evaluating" if ss.get("rows") or ss["offsets"] else ss["stage"]
                except Exception as e:
                    log("seat", sid, "error", type(e).__name__, str(e)[:200]); traceback.print_exc()
    for sid in live:
        ss = sts[sid]
        try:
            if ss.get("cand"):
                update_checkpoints(sid, ss, ctx_for(sid), live[sid]["started_at"])
            else:
                ss["sp"] = seq_params(live[sid]["started_at"], None); ss["updated_at"] = utc()
        except Exception as e:
            log("checkpoint error", sid, type(e).__name__, str(e)[:200]); traceback.print_exc()
    # forget purged seats (finished > 1 h ago); drop caches
    for sid in list(sts):
        if sts[sid].get("done") and time.time() - sts[sid].get("done_ts", time.time()) > 3600:
            del sts[sid]; CTX.pop(sid, None)
    flush_pending(sts)
    st["updated_at"] = utc(); save_state(st)
    M.patch_public(st, P)
    with_cp = sum(1 for s in live if sts[s].get("checkpoints"))
    log(json.dumps({"seats": len(live), "nodes_ok": ok_nodes, "nodes_failed": bad_nodes, "rows_new": rows_new, "seats_with_checkpoints": with_cp, "cycle_s": round(time.time() - t0, 1)}))

def main():
    lock = open(STATE / ".live.lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: print("another live publisher is active"); return 0
    st = load_state()
    once = "--once" in sys.argv
    while True:
        t = time.time()
        try: cycle(st)
        except Exception as e:
            log("cycle error", type(e).__name__, str(e)[:300]); traceback.print_exc()
        if once: return 0
        time.sleep(max(5.0, INTERVAL - (time.time() - t)))

if __name__ == "__main__":
    sys.exit(main())
