"""seqify.py SEAT_DIR [SEAT_DIR...]  (AV) -- convert prepared liquid seats to the SEQ-Balanced single sequential test
(Jacob 2026-12-11 21:49 UTC): decision preset seq_balanced, ONE 4000-task draw (task_start 0, task_stop 4000), king bank
/root/liq/kingbank/<head8>-s4000.json. Only when kingbank/<head8>-s4000/PUSHED exists (else the seat stays legacy and the
legacy gate+confirmation path handles it). Idempotent; validates with the deployed code (current-code). Kill switch: remove
/home/operator/sn120-liquid/SEQ_ENABLED. Prints one line per seat. Never prints secrets."""
import json, os, sys
from pathlib import Path
R = Path("/home/operator/sn120-liquid")
sys.path.insert(0, str(R / "current-code" / "v2"))
from sn120_v2.liquid.schema import Job
from sn120_v2.liquid.decide import DecisionSettings, SEQ_PRESET, SEQ_MAX_N
def live_bank(h8: str):
    """AFF-154 (Jacob 2026-12-13 03:00 UTC): the PUSHED <h8>-s4000* bank with the most king samples per task (K=8 default,
    K=16 after a deepening pass; legacy <h8>-s4000 is K=2). Returns (name, K) or None."""
    best = None
    for d in (R / "kingbank").glob(f"{h8}-s4000*"):
        if not d.is_dir() or not (d / "PUSHED").exists() or not (d / "bank.json").exists(): continue
        try: k = len(json.loads((d / "bank.json").read_text()).get("null_outcomes") or ())
        except Exception: continue
        if k and (best is None or (k, d.name) > (best[1], best[0])): best = (d.name, k)
    return best
def seqify(d: Path) -> str:
    t = d / "job.template.json"
    if not t.is_file(): return "skip (no job template)"
    jd = json.loads(t.read_text())
    if (jd.get("decision") or {}).get("preset") == SEQ_PRESET: return "already seq"
    if not (R / "SEQ_ENABLED").exists(): return "legacy (SEQ_ENABLED off)"
    if jd.get("king_mode") != "bank" or (jd.get("task_stop") or 0) not in (0, 2000) or (jd.get("task_start") or 0) != 0:
        return "skip (not a bank gate seat)"
    h8 = jd["contract"]["head"]["head"]["version_id"][:8]
    lb = live_bank(h8)
    if lb is None: return f"legacy (no pushed {h8}-s4000 bank yet)"
    jd["decision"] = DecisionSettings(preset=SEQ_PRESET).to_dict()
    jd["task_start"], jd["task_stop"] = 0, SEQ_MAX_N
    jd["king_bank_path"] = f"/root/liq/kingbank/{lb[0]}.json"
    Job.from_json(json.dumps(jd).replace("WORK/", "/tmp/WORK/").replace("PODID", "h-1").replace("GPUIDX", "0").encode())  # validates
    tmp = t.with_name(".job.template.json.seq.tmp"); tmp.write_text(json.dumps(jd, sort_keys=True)); os.replace(tmp, t)
    sj = d / "seat.json"
    if sj.is_file():
        s = json.loads(sj.read_text()); s["decision"] = SEQ_PRESET; s["task_range"] = [0, SEQ_MAX_N]
        sj.write_text(json.dumps(s))
    return "seq (4000-task single draw, bank %s K=%d)" % lb
if __name__ == "__main__":
    for a in sys.argv[1:]:
        try: print(Path(a).name, seqify(Path(a)), flush=True)
        except Exception as e: print(Path(a).name, "ERROR", type(e).__name__, str(e)[:200], flush=True)
