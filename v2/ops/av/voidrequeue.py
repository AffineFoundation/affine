"""voidrequeue.py REASON SEAT...: a seat whose record was caused by a broken machine (not the miner) is voided:
results/SEAT -> results/_void/SEAT, seats/SEAT -> seats/BASE-rK (fresh id, undispatched), event seat_requeued_infra logged. Under .dispatch.lock."""
import json, sys, time, fcntl, os
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); A = R / "assignments.jsonl"
reason, seats = sys.argv[1], sys.argv[2:]
with open(R / ".dispatch.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    used = set()
    for l in A.read_text().splitlines():
        d = json.loads(l); used.add(d.get("seat")); used.add(d.get("new_seat"))
    for sid in seats:
        src = R / "seats" / sid
        if not src.exists(): print("skip (no seat dir)", sid); continue
        base = sid.rsplit("-r", 1)[0] if "-r" in sid[-4:] else sid
        k = 1
        while (R / "seats" / f"{base}-r{k}").exists() or f"{base}-r{k}" in used: k += 1
        dst = R / "seats" / f"{base}-r{k}"
        res = R / "results" / sid
        if res.exists():
            (R / "results" / "_void").mkdir(exist_ok=True); res.rename(R / "results" / "_void" / sid)
        src.rename(dst); used.add(dst.name)
        with open(A, "a") as f:
            f.write(json.dumps({"event": "seat_requeued_infra", "seat": sid, "new_seat": dst.name, "reason": reason,
                                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        print("requeued", sid, "->", dst.name)
