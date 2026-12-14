"""movestage.py STAGE_DIR (AV): move prepared seat dirs from STAGE_DIR into seats/ under .dispatch.lock, skipping any whose
uid-hk8-batch8 already has a seat dir (any -rN). Prints moved/skipped."""
import fcntl, json, os, re, shutil, sys
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); ST = Path(sys.argv[1])
with open(R / ".dispatch.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    have = {re.sub(r"-r\d+$", "", n) for n in os.listdir(R / "seats")}
    moved, skipped = [], []
    for d in sorted(ST.iterdir()):
        if not d.is_dir() or not re.match(r"^\d+-", d.name): continue
        base = re.sub(r"-r\d+$", "", d.name)
        if base in have or (R / "seats" / d.name).exists(): skipped.append(d.name); continue
        shutil.move(str(d), str(R / "seats" / d.name)); moved.append(d.name); have.add(base)
print("moved", len(moved), moved); print("skipped (already have a seat)", len(skipped), skipped)
# SEQ-Balanced (Jacob 2026-12-11 21:49 UTC): convert newly moved seats to the single sequential test once the head has its
# pushed 4000-task bank (seqify.py is a no-op without SEQ_ENABLED or the bank). Never blocks the move.
if moved:
    import subprocess
    r = subprocess.run([str(R / "venv/bin/python"), str(R / "seqify.py")] + [str(R / "seats" / m) for m in moved], capture_output=True, text=True, timeout=300)
    print("seqify:", (r.stdout.strip() or r.stderr.strip()[-300:]).replace("\n", " | "))
