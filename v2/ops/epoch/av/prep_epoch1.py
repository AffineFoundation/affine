#!/usr/bin/env python3
"""prep_epoch1.py [--apply]  (AV, Validator epoch cutover 2026-12-14). Prepare epoch-1 seats on head 51f86a13 into staging dirs:
  prep-epoch1-new   : valid queue-line entries never scored (fee charged by prepsel's evalfee gate; unpaid ones are skipped and stay queued)
  prep-epoch1-carry : the 17 seats interrupted at the 15:21:12Z freeze (state/aborted-at-freeze-8af29056.json), FREE (credit kept);
                      if the hotkey's queue entry now has a newer batch, that batch is prepared instead (one swap per credit).
Uses the head refjob's IRT snapshot (same draw as king bank 51f86a13-s4000-k8). Never prints secrets/seeds. UTC."""
import json, os, re, subprocess, sys, tarfile, shutil
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); APPLY = "--apply" in sys.argv
REF = R / "headapply/refjob-51f86a13/job.template.json"
SNAP = "irt-fc0e94b908e4da813d0053c62c07f2e1b1bd930de4553b2f77e6e58e5099da55"  # same snapshot golive_fast.sh uses for the refjob and king bank
q = json.loads((R / "state/public-queue-refresh.json").read_text())["queue"]["line"]
dq = set(json.loads((R / "disqualified_seats.json").read_text())["seats"])
aborted = json.loads((R / "state/aborted-at-freeze-8af29056.json").read_text())
key = lambda s: "%s-%s-%s" % (s["uid"], s["hotkey"][:8], s["batch_sha256"][:8])
def scored(k):
    for d in R.joinpath("results").glob(k + "*"):
        t = d / "seat.tgz"
        if not t.exists(): continue
        try:
            with tarfile.open(t) as tf:
                m = next(x for x in tf.getmembers() if x.name.endswith("record.json"))
                st = json.loads(tf.extractfile(m).read()).get("status")
        except Exception: continue
        if st not in (None, "infra"): return True
    return False
ab_hk = {}
for a in aborted:
    p = R / "seats" / a / "seat.json"
    if not p.exists(): p = R / "seats-aborted-8af29056" / a / "seat.json"
    ab_hk[json.loads(p.read_text())["hotkey"]] = a
carry, new, skipped = [], [], []
for s in q:
    if not s.get("file_valid") or s.get("held") or s.get("file_verdict") != "valid" or not s.get("batch_sha256"): continue
    k = key(s)
    if k in dq: skipped.append((k, "disqualified")); continue
    if s["hotkey"] in ab_hk: carry.append(k); continue
    if scored(k): skipped.append((k, "already scored")); continue
    new.append(k)
missing_carry = [a for h, a in ab_hk.items() if not any(c.split("-")[1] == h[:8] for c in carry)]
print(json.dumps({"snapshot": SNAP[:16], "queue_line": len(q), "new": len(new), "carry": len(carry), "carry_not_in_line": missing_carry, "skipped": len(skipped)}))
if not APPLY: sys.exit(0)
ad = R / "seats-aborted-8af29056"; ad.mkdir(exist_ok=True)
for a in aborted:
    if (R / "seats" / a).exists(): shutil.move(str(R / "seats" / a), str(ad / a))
def run(stage, sel, free):
    st = R / stage; st.mkdir(mode=0o700, exist_ok=True)
    sf = R / ("select-" + stage + ".json"); sf.write_text(json.dumps(sel))
    env = dict(os.environ, SELECT=str(sf), REPOINT_REF=str(REF), SN120_CODE=str(R / "code"))
    if free: env["FREE_REEVAL"] = "1"
    p = subprocess.run([str(R / "venv/bin/python"), str(R / "prepsel.py"), "https://affine.io/mining.json", str(st), "1000", SNAP], env=env, capture_output=True, text=True, timeout=7200)
    lines = (p.stdout or "").splitlines()
    print(stage, "rc", p.returncode, "|", " | ".join(l for l in lines if not l.endswith(" prepared"))[-1500:], (p.stderr or "")[-400:])
run("prep-epoch1-carry", carry, True)
run("prep-epoch1-new", new, False)
