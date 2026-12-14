"""Rebuild the SEQ-Balanced trajectory of finished seats whose record.json lacks the sequential block (runner bug, see cw_scan 10:58Z note).
Pure function of the seat's candidate outcomes, the king bank and the IRT draw weights, with that run's own cutoffs (seq_params)."""
import json, math, os, sys
from pathlib import Path
LIQ = Path("/home/operator/sn120-liquid")
sys.path.insert(0, os.environ.get("SN120_CODE", str(LIQ / "current-code")) + "/v2")
from sn120_v2 import judging
from sn120_v2.irt import draw_from_snapshot
from sn120_v2.liquid.decide import seq_statistics
from seq_params import seq_params, K, N_MIN, CHUNK, MAX_N
LN_K = math.log(K)
_R = lambda v: None if v is None else round(v, 6)

def _ctx(sid):
    job = json.loads((LIQ / "seats" / sid / "job.json").read_text()); seat = json.loads((LIQ / "seats" / sid / "seat.json").read_text())
    snap = json.loads((LIQ / "irt" / f"{seat['irt_snapshot_id']}.json").read_text())
    stop = job.get("task_stop") or 4000; start = job.get("task_start") or 0
    draw = draw_from_snapshot(snap, job["round_seed"], stop)
    stem = os.path.basename(job["king_bank_path"])[:-5]
    bank = json.loads((LIQ / "kingbank" / stem / "bank.json").read_text())["null_outcomes"]
    return list(draw.weights[start:stop]), bank

def _look(w, bank, cand, n, sp):
    w = w[:n]; lo = judging.pass_rates([c[:n] for c in cand], n); nu = judging.pass_rates([b[:n] for b in bank], n)
    delta, se = judging.estimate(w, [a - b for a, b in zip(lo, nu)]); z = delta / se if se > 0 else 0.0
    st = seq_statistics(delta, se, theta_a=sp["seq_theta_a"]); ll, lf = st if st else (None, None)
    if st is None or (n < N_MIN and n < MAX_N): status = "continue"
    elif lf >= LN_K: status = "drop"
    elif z > 0 and ll >= sp["seq_l"]: status = "win"
    elif n >= MAX_N: status = "drop"
    else: status = "continue"
    return {"n": n, "delta": _R(delta), "se": _R(se), "z": _R(z), "ln_lambda": _R(ll), "ln_fut": _R(lf), "status": status,
            "pass_rate": _R(judging.weighted_mean(w, lo)), "king_pass_rate": _R(judging.weighted_mean(w, nu))}

def reconstruct(sid, cand, started_at):
    sp = seq_params(started_at, None); w, bank = _ctx(sid)
    cand = [c.rstrip("-") for c in cand]; n_have = min(len(c) for c in cand)
    looks = []
    for stop in sorted(set(range(CHUNK, min(n_have, MAX_N), CHUNK)) | {min(n_have, MAX_N)}):
        looks.append(_look(w, bank, cand, stop, sp))
        if looks[-1]["status"] != "continue": break
    last = looks[-1]
    return {"sp": sp, "trajectory": looks, "verdict": last["status"], "stop_n": last["n"], "ln_lambda": last["ln_lambda"], "ln_fut": last["ln_fut"],
            "king_bank_k": len(bank)}
