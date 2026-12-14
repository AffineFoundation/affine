"""kb_heal.py BANKDIR: drop king-box rollouts that would grade E (sampler error rows / empty uncapped text) from out.jsonl so the
sampler (which resumes missing (i,s) rows) regenerates them. Writes out.jsonl.preheal-<n> first. Prints counts only."""
import json, sys, os
from pathlib import Path
d = Path(sys.argv[1]); o = d / "out.jsonl"; keep, drop = [], 0
for l in open(o):
    r = json.loads(l)
    if r.get("error") or (not r.get("capped") and not (r.get("text") or "").strip()): drop += 1; continue
    keep.append(l if l.endswith("\n") else l + "\n")
k = len(list(d.glob("out.jsonl.preheal-*")))
os.replace(o, d / f"out.jsonl.preheal-{k}"); o.write_text("".join(keep))
print(json.dumps({"kept": len(keep), "dropped_for_resample": drop}))
