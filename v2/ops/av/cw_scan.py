# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13): per-seat SEQ cutoff own_L (record L, else dispatch-line seq_l, else 0.766);
# seq_wins rows carry own_l + finished_at (earliest crossing wins a freeze); exposes the active crown freeze of the current head.
"""AV-side scan for crownwatch (read-only). Prints one JSON line."""
import json, os, tarfile, re, time, datetime
from pathlib import Path
R = Path("/home/operator/sn120-liquid")
cur = (R / "kingbank/CURRENT").read_text().strip()
_CP = R / "state" / "cw_scan_cache.json"
try: _C = json.loads(_CP.read_text())
except Exception: _C = {}
_C2 = {}
def rec(seat):
    t = R / "results" / seat / "seat.tgz"
    if not t.exists(): return None
    st = t.stat(); key = "%d:%d" % (st.st_mtime_ns, st.st_size)
    c = _C.get(seat)
    if c and c.get("k") == key and c.get("r") is not None:
        _C2[seat] = c; return c["r"]
    r = _rec(t)
    if r is not None: _C2[seat] = {"k": key, "r": r}
    return r
def _rec(t):
    try:
        with tarfile.open(t) as tf:
            m = next(x for x in tf.getmembers() if x.name.endswith("record.json"))
            return json.load(tf.extractfile(m))
    except Exception:
        return None
# 2026-12-13 Option A retune: SEQ crown threshold L is read from the deployed decide.py (one source of truth; was a literal 1.151).
try:
    import sys as _sysL; _sysL.path.insert(0, str(R / "current-code" / "v2"))
    from sn120_v2.liquid.decide import SEQ_L as _SEQ_L_NOW
except Exception:
    _SEQ_L_NOW = 0.91  # 2026-12-14 multiplicity refit (alpha 10%, M=1 fallback)
def slim(r):
    la = r.get("lora_artifact") or {}
    return {"status": r.get("status"), "z": r.get("z"), "delta": r.get("delta"), "se": r.get("se"), "n": r.get("n"), "head": (r.get("head_version_id") or "")[:8],
            "pass": r.get("pass_rate"), "king": r.get("king_pass_rate"), "uid": r.get("uid"), "hotkey": (r.get("hotkey") or "")[:8],
            "batch": (r.get("batch_sha256") or "")[:8], "tested_base": (r.get("merged_weights_sha256") or "")[:64],
            "adapter_sha": ((la.get("files") or {}).get("adapter_model.safetensors") or ""),
            # SEQ-Balanced single sequential test (Jacob 2026-12-11 21:49 UTC)
            "seq": bool(r.get("sequential")), "seq_verdict": (r.get("sequential") or {}).get("verdict"),
            "ln_lambda": r.get("ln_lambda"), "stop_n": r.get("stopped_at_look"),
            "seq_L": (r.get("sequential") or {}).get("L"), "finished_at": r.get("finished_at")}
confs, gates = {}, {}
for d in sorted((R / "results").iterdir()):
    if d.name.startswith("_"): continue
    r = rec(d.name)
    if d.name.startswith("c") and re.match(r"^c\d+-", d.name):
        confs[d.name] = None if r is None else slim(r)
    elif r is not None:
        gates[d.name] = slim(r)
seat_names = set(os.listdir(R / "seats"))
for s in seat_names:
    if re.match(r"^c\d+-", s) and s not in confs: confs[s] = None
A = [json.loads(l) for l in open(R / "assignments.jsonl")]
assigned = set(); done = set(); curmap = {}
live = set((R / "allowed_endpoints.txt").read_text().split())
for d in A:
    assigned.add(d.get("seat")); assigned.add(d.get("new_seat"))
    if d.get("event") == "seat_finished": done.add(d["seat"]); continue
    if "event" in d or not ("host" in d and "port" in d and "gpu" in d): continue
    if f"{d['host']}:{d['port']}" in live: curmap[(d["host"], d["port"], d["gpu"])] = d
idle = [f"{h}:{p}:{g}" for (h, p, g), d in curmap.items() if d["seat"] in done]
running = {f"{h}:{p}:{g}": d for (h, p, g), d in curmap.items() if d["seat"] not in done}
newest = sorted(((d.get("started_utc", ""), k, d["seat"]) for k, d in running.items() if not d["seat"].startswith("c")), reverse=True)[:6]
gate_wins = {}
for name, r in gates.items():
    if r["status"] == "win" and r["n"] == 2000 and (r["z"] or 0) > 1.5 and r["head"] == cur and not r.get("seq"):  # legacy two-stage only
        gate_wins[name] = {"z": r["z"], "uid": r["uid"], "hotkey": r["hotkey"], "batch": r["batch"]}
line = json.loads((R / "state/public-queue-refresh.json").read_text())["queue"]["line"]
judged = {"%s-%s" % (r["uid"], r["hotkey"]) for r in gates.values() if r["status"] not in (None, "infra") and r["head"] == cur}
valid = [s for s in line if s.get("file_valid") and not s.get("held")]
unj = [s for s in valid if "%s-%s" % (s["uid"], s["hotkey"][:8]) not in judged]
def has_seat(s):
    pre = "%s-%s-" % (s["uid"], s["hotkey"][:8])
    return any(n.startswith(pre) for n in seat_names)
unj_prep = [s for s in unj if has_seat(s)]
started = {d.get("seat") for d in A if "host" in d and "port" in d and "gpu" in d and "event" not in d}
# 2026-12-12T18:35Z hourly-repair: a seat is waiting until it has a dispatch record. Using "assigned" (which also holds new_seat of
# seat_requeued_infra events) hid every infra-requeued seat (-rN) from undispatched -> nodeteardown never raised NEED_NODES (38 hidden after AFF-145 kills).
undisp = [s for s in seat_names if s not in started and not s.startswith((".", "c"))]
unstarted_confs = sorted(x for x in seat_names if re.match(r"^c\d+-", x) and x not in started)
# code-seq-mc-20261213: every seat is judged against ITS OWN cutoff (multiplicity M at its dispatch), never the module default 0.766.
_disp_l = {}
for d in A:  # latest dispatch line per seat; its seq_l (None when dispatched without SEQ_MC_ENABLED)
    if "event" not in d and "host" in d and "port" in d and "gpu" in d and d.get("seat"): _disp_l[d["seat"]] = d.get("seq_l")
def own_L(seat, r):
    if r.get("seq_L") is not None: return float(r["seq_L"])
    if _disp_l.get(seat) is not None: return float(_disp_l[seat])
    return 0.766  # pre-mc seats (seq90)
def fin_at(seat, r):
    """record finished_at (normalised UTC) else the result tgz mtime: the crossing time used to pick the earliest SEQ crown."""
    v = r.get("finished_at")
    try:
        if isinstance(v, (int, float)): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(v)))
        if v:
            t = datetime.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
            if t.tzinfo is None: t = t.replace(tzinfo=datetime.timezone.utc)
            return t.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OverflowError): pass
    try: return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((R / "results" / seat / "seat.tgz").stat().st_mtime))
    except OSError: return None
seq_wins, seq_superseded = {}, {}
for name, r in gates.items():
    if r.get("seq") and r["status"] == "win" and r.get("seq_verdict") == "win" and (r.get("ln_lambda") or 0) >= own_L(name, r) and (r["delta"] or 0) > 0:
        row = {"z": r["z"], "uid": r["uid"], "hotkey": r["hotkey"], "batch": r["batch"], "head": r["head"], "ln_lambda": r["ln_lambda"], "n": r["n"], "adapter_sha": r.get("adapter_sha"), "tested_base": r.get("tested_base"),
               "own_l": own_L(name, r), "finished_at": fin_at(name, r)}
        (seq_wins if r["head"] == cur else seq_superseded)[name] = row
# 2026-12-13T10:55Z hourly-repair: SEQ crown records written without the "sequential" block (prod solo KL phase calls
# evaluator.close(), clearing _solo_scheduler before LiquidSoloRunner captures last_scheduler, so record_from_box skips seq fields
# and keeps the legacy reason). Recover current-head SEQ wins from the sealed prefix (n on a 128-chunk look < 4000) with the
# production seq_decision on the record delta/se. Read-only; marks rows "recovered".
seq_recovered = []
try:
    import sys as _sys; from types import SimpleNamespace as _NS
    _sys.path.insert(0, str(R / "current-code" / "v2"))
    from sn120_v2.liquid.decide import seq_decision as _sd
    for name, r in gates.items():
        if name in seq_wins or r.get("seq") or r["status"] != "win" or r["head"] != cur: continue
        n = r.get("n") or 0
        if not (256 <= n < 4000 and n % 128 == 0) or (r["delta"] or 0) <= 0 or not r.get("se"): continue
        d = _sd(_NS(n_tasks=n, z=r["z"], delta=r["delta"], se=r["se"]), 4000)
        if d.status == "win" and (d.ln_lambda or 0) >= own_L(name, r):
            seq_wins[name] = {"z": r["z"], "uid": r["uid"], "hotkey": r["hotkey"], "batch": r["batch"], "head": r["head"], "ln_lambda": d.ln_lambda,
                              "n": n, "adapter_sha": r.get("adapter_sha"), "tested_base": r.get("tested_base"), "recovered": True,
                              "own_l": own_L(name, r), "finished_at": fin_at(name, r)}
            seq_recovered.append(name)
except Exception as _e:
    seq_recovered.append("ERROR %s" % _e)

# 2026-12-13T10:50Z eval-task decontamination screen (Validator; after 6 seq_wins on 1036878d trained on the published king-bank prompts).
# Disqualified seats (disqualified_seats.json) never crown; any current-head win whose batch matches live eval tasks is auto-disqualified.
# Aggregate counts only, cached per seat in state/decontam/cache.json.
seq_disqualified, decontam_errors = {}, []
try:
    import sys as _sys2; _sys2.path.insert(0, str(R))
    import decontam as _dc
    _dq = _dc.load_dq()["seats"]
    for _pool in (seq_wins, gate_wins):
        for _n in list(_pool):
            if _n not in _dq:
                try:
                    _r = _dc.scan_seat(_n, cur)
                except Exception as _e:
                    _r = None; decontam_errors.append("%s %s" % (_n, type(_e).__name__))
                if _r and _r.get("unscannable"):
                    decontam_errors.append("%s unscannable batch format" % _n); _pool.pop(_n); continue  # fail closed
                if _r and _r.get("contaminated"):
                    _dc.disqualify(_n, "eval_contamination", _r, "cw_scan auto"); _dq = _dc.load_dq()["seats"]
                elif _r is None and (R / "seats" / _n / "batch.json").exists():
                    decontam_errors.append("%s unscanned" % _n); _pool.pop(_n); continue  # fail closed: never crown an unscreened seat
            if _n in _dq:
                seq_disqualified[_n] = {"reason": _dq[_n]["reason"], "eval_rows": (_dq[_n].get("counts") or {}).get("eval_rows")}
                _pool.pop(_n)
    for _n in list(seq_superseded):
        if _n in _dq: _pool = seq_superseded.pop(_n)
except Exception as _e:
    decontam_errors.append("FATAL %s %s" % (type(_e).__name__, _e))
    seq_wins.clear(); gate_wins.clear()  # fail closed
# crownfreeze.py: active freeze of the current head (crownwatch crowns ONLY its winner)
frozen = None
try:
    _fz = json.loads((R / "state" / f"frozen-{cur}.json").read_text())
    if not _fz.get("unfrozen_at"): frozen = {k: _fz.get(k) for k in ("head8", "winner", "winner_finished_at", "frozen_at", "also_crossed")}
except (OSError, ValueError): pass
out = {"frozen": frozen, "dispatch_frozen": (R / "DISPATCH_FROZEN").exists(), "seq_disqualified": seq_disqualified, "decontam_errors": decontam_errors, "seq_recovered": seq_recovered, "seq_wins": seq_wins, "seq_superseded": seq_superseded, "s4000_ready": any((d / "PUSHED").exists() for d in (R / "kingbank").glob(f"{cur}-s4000*")),
       "unstarted_confs": unstarted_confs, "current_head": cur, "confs": confs, "gate_wins": gate_wins, "line": len(line), "valid": len(valid), "unjudged": len(unj),
       "unjudged_prepared": len(unj_prep), "unprepared_unjudged": len(unj) - len(unj_prep), "undispatched": len(undisp),
       "idle_gpus": idle, "newest_started": newest, "running": len(running),
       "c2000_ready": cur == "787147e2" or (R / "kingbank" / f"{cur}-c2000" / "PUSHED").exists(),
       "assigned_confs": sorted(s for s in assigned if s and re.match(r"^c\d+-", s)),
       "queue_snapshots": sorted(p.name for p in R.glob("queue-at-crown-*.json"))}
try:
    _tmp = _CP.with_suffix(".tmp"); _tmp.write_text(json.dumps(_C2)); os.replace(_tmp, _CP)
except Exception: pass
print("JSON" + json.dumps(out))
