"""newsubs.py SNAPSHOT_JSON [--apply]  (AV) -- after a crown, prepare seats ONLY for queue-line entries that are NEW or CHANGED
since the crown (uid-hk8-batch8 not in the crown-time snapshot queue-at-crown.json). Never re-prepares the old line.
Default = list only. --apply runs prep against the new head for those entries into seats/ (same code path as prepq.py)."""
import json, os, subprocess, sys
from pathlib import Path
R = Path("/home/operator/sn120-liquid")
snap = json.loads(Path(sys.argv[1]).read_text())
head = snap["head"]
# 2026-12-13 Validator: a crown-snapshot key is "old line" only if it was actually evaluated or seated on some head
# (a results/ dir or a seat dir in seats*/). A batch that was in line at the snapshot but never seated (fee not yet
# covered, or not yet judged) is still prepared on the new head instead of being stranded.
_seen = set()
for _d in [R / "results"] + [x for x in R.glob("seats*") if x.is_dir()]:
    try: _seen.update(n[1:] if n.startswith("c") else n for n in os.listdir(_d))
    except OSError: pass
def _evaluated(k): return any(n == k or n.startswith(k + "-") for n in _seen)
old = {k for k in snap["line"] if _evaluated(k)}
line = json.loads((R / "state" / "public-queue-refresh.json").read_text())["queue"]["line"]
def key(s): return "%s-%s-%s" % (s["uid"], (s.get("hotkey") or "")[:8], (s.get("batch_sha256") or "nobatch")[:8])
new = [s for s in line if key(s) not in old and s.get("file_valid") and not s.get("held") and s.get("batch_sha256")]
prepared = set(os.listdir(R / "seats"))
todo = [s for s in new if not any(p.startswith("%s-%s" % (s["uid"], (s.get("hotkey") or "")[:8])) and s["batch_sha256"][:8] in p for p in prepared)]
print(json.dumps({"head": head[:8], "line": len(line), "new_or_changed": len(new), "not_yet_prepared": len(todo),
                  "ids": [key(s) for s in todo][:20]}))

if "--apply" in sys.argv and todo:
    import tempfile, shutil
    cur = (R / "kingbank/CURRENT").read_text().strip()
    assert cur == head[:8], (cur, head[:8])
    ref = R / "headapply" / ("refjob-" + cur) / "job.template.json"; assert ref.exists(), ref
    stage = R / ("prep-new-" + cur); shutil.rmtree(stage, ignore_errors=True)
    sel = R / ("select-new-" + cur + ".json"); sel.write_text(json.dumps([key(s) for s in todo]))
    env = dict(os.environ, SELECT=str(sel), REPOINT_REF=str(ref), SN120_CODE=str(R / "code"))
    p = subprocess.run([str(R / "venv/bin/python"), str(R / "prepsel.py"), "https://affine.io/mining.json", str(stage), "60",
                        "irt-fc0e94b908e4da813d0053c62c07f2e1b1bd930de4553b2f77e6e58e5099da55"], env=env, capture_output=True, text=True, timeout=900)
    print((p.stdout or "")[-600:], (p.stderr or "")[-300:])
    if stage.exists():
        print(subprocess.run([sys.executable, str(R / "movestage.py"), str(stage)], capture_output=True, text=True).stdout)
