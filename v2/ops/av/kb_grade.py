"""AV: grade king-box rollouts with the production grader and write the king bank (sn120-liquid-king-bank-v1). No secrets."""
import json, os, sys
sys.path.insert(0, os.environ.get("SN120_CODE", "/home/operator/sn120-liquid/current-code") + "/v2")
os.environ.setdefault("SN120_RESERVE_DIR", "/home/operator/sn120-liquid/reserve-live")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sn120_v2.liquid.schema import Job
from sn120_v2.liquid.runner import contract_for, draw_for_job, king_bank
from sn120_v2.catalog_view import LiveCatalog
from sn120_v2.envs import math_grader
from sn120_v2.types import PASS, FAIL, CAP, ERROR
seat, d = sys.argv[1], Path(sys.argv[2])
job = Job.from_json(Path(seat).read_text().replace("WORK/", "/tmp/WORK/").replace("PODID", "h-1").replace("GPUIDX", "0").encode())
params = contract_for(job).params; draw = draw_for_job(job, params)
K = params.null_samples  # AFF-154: replaced below by the bank's own sample count once out.jsonl is read
cat = None
def init():
    global cat; cat = LiveCatalog(allow_retired=True)
def g(row):
    if row.get("error"): return row["i"], row["s"], ERROR, 0
    if row["capped"]: return row["i"], row["s"], CAP, row["tokens"]
    code = math_grader.grade(cat.task(row["t"]), row["text"], False).code
    return row["i"], row["s"], (code if code in (PASS, FAIL, ERROR) else ERROR), row["tokens"]
rows = {}
for l in open(d / "out.jsonl"):
    r = json.loads(l); rows[(r["i"], r["s"])] = r
# AFF-154 (K=8 default since 2026-12-13): K = meta.json "K" (kb_prep), else meta "S1" (extension banks), else 1 + the largest
# sample index in the requests, else the contract's null_samples. Never silently shrinks a deeper bank to K=2.
try:
    _m = json.loads((d / "meta.json").read_text())
except Exception:
    _m = {}
_req_k = 0
try:
    for _l in open(d / "requests.jsonl"):
        _req_k = max(_req_k, int(json.loads(_l)["s"]) + 1)
except Exception:
    pass
K = int(_m.get("K") or _m.get("S1") or _req_k or K)
print(json.dumps({"K": K}), flush=True)
missing = [(i, s) for s in range(K) for i in range(len(draw.task_ids)) if (i, s) not in rows]
print(json.dumps({"rows": len(rows), "missing": len(missing)}), flush=True)
if missing and "--partial" not in sys.argv: sys.exit(2)
codes = [["N"] * len(draw.task_ids) for _ in range(K)]
# SWE (AFF-71 2026-12-11): swe_patch_v1 rows are graded by the production SweScorer through the AV relay (Cathedral sealed rooms);
# math rows go through the production math grader exactly as before. No SWE rows -> identical behaviour.
init(); swe_rows = [r for r in rows.values() if not r.get("error") and not r["capped"] and getattr(cat.task(r["t"]), "slice", "") == "swe_patch_v1"]
if swe_rows:
    from sn120_v2.envs.swe.scorer import SweScorer
    from sn120_v2.envs.swe.relay import client
    sc = SweScorer(os.environ.get("SN120_SWE_REFS", "/home/operator/sn120-liquid/swe/pool/swe_grade_refs_v1.jsonl.gz"),
                   grader=client(os.environ.get("SN120_SWE_RELAY", "http://127.0.0.1:18120")))
    for r, gr in zip(swe_rows, sc.grade_many([(cat.task(r["t"]), r["text"], False) for r in swe_rows])):
        codes[r["s"]][r["i"]] = gr.code if gr.code in (PASS, FAIL, ERROR) else ERROR
    print(json.dumps({"swe_rows": len(swe_rows)}), flush=True)
# IF (AFF-138 2026-12-12): if_verify_v1 rows are graded by the production IfScorer (local deterministic verifier), never the math grader.
if_rows = [r for r in rows.values() if not r.get("error") and not r["capped"] and getattr(cat.task(r["t"]), "slice", "") == "if_verify_v1"]
if if_rows:
    from sn120_v2.envs.ifv.scorer import IfScorer
    for r, gr in zip(if_rows, IfScorer().grade_many([(cat.task(r["t"]), r["text"], False) for r in if_rows])):
        codes[r["s"]][r["i"]] = gr.code if gr.code in (PASS, FAIL, ERROR) else ERROR
    print(json.dumps({"if_rows": len(if_rows)}), flush=True)
swe_keys = {(r["i"], r["s"]) for r in swe_rows} | {(r["i"], r["s"]) for r in if_rows}
with ProcessPoolExecutor(32, initializer=init) as ex:
    for i, s, c, _ in ex.map(g, [r for r in rows.values() if (r["i"], r["s"]) not in swe_keys], chunksize=8): codes[s][i] = c
for (i, s) in missing: codes[s][i] = ERROR
p = sum(c == PASS for t in codes for c in t); n = sum(len(t) for t in codes)
# Bank sanity gate (2026-12-11, after the broken 9d834c92-c2000 bank with 34-37% E): a healthy king bank has ~0.1-0.2% E.
# Refuse to write bank.json above KB_MAX_ERR (default 2%); the caller heals by resampling the bad rows (kb_heal.py) and retries.
e = sum(c == ERROR for t in codes for c in t); mx = float(os.environ.get("KB_MAX_ERR", "0.02"))
if n and e / n > mx:
    (d / "bank.REJECTED.json").write_text(json.dumps({"err": e, "n": n, "err_frac": round(e / n, 4), "max": mx}))
    print(json.dumps({"REJECTED": str(d), "err": e, "n": n, "err_frac": round(e / n, 4), "max_err_frac": mx}), flush=True); sys.exit(3)
(d / "bank.REJECTED.json").unlink(missing_ok=True)
bank = king_bank(job, draw, ["".join(c) for c in codes])
(d / "bank.json").write_text(json.dumps(bank))
print(json.dumps({"bank": str(d / "bank.json"), "king_pass_rate": round(p / n, 4), "cap": sum(c == CAP for t in codes for c in t), "err": sum(c == ERROR for t in codes for c in t)}))
