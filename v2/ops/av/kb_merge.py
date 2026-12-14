"""kb_merge.py TARGET_DIR SRC_DIR [SRC_DIR...]  (AV): assemble TARGET/out.jsonl from TARGET/out.sampled.jsonl (rows sampled for TARGET)
plus rows reused from other king-bank dirs of the SAME head whose request is byte-identical (same task, sample, seed and body).
Requests are deterministic per (round_seed, task, sample), so a reused rollout is exactly what the king box would produce again.
Prints counts only."""
import json, sys, hashlib
from pathlib import Path
T = Path(sys.argv[1]); srcs = [Path(p) for p in sys.argv[2:]]
def h(r): return hashlib.sha256(json.dumps([r["t"], r["s"], r["body"]], sort_keys=True).encode()).hexdigest()
want = {}
for l in open(T / "requests.jsonl"):
    r = json.loads(l); want[h(r)] = (r["i"], r["s"], r["t"])
got, used = {}, {}
def take(row, k, src):
    i, s, t = want[k]
    if (i, s) in got: return
    assert row["t"] == t and row["s"] == s
    got[(i, s)] = dict(row, i=i); used[src] = used.get(src, 0) + 1
sampled = T / "out.sampled.jsonl"
if sampled.exists():
    req = {(json.loads(l)["i"], json.loads(l)["s"]): h(json.loads(l)) for l in open(T / "requests.jsonl")}
    for l in open(sampled):
        o = json.loads(l)
        if not o.get("error"): take(o, req[(o["i"], o["s"])], "sampled")
for d in srcs:
    rk = {}
    for l in open(d / "requests.jsonl"):
        r = json.loads(l); rk[(r["i"], r["s"])] = h(r)
    for l in open(d / "out.jsonl"):
        o = json.loads(l); k = rk.get((o["i"], o["s"]))
        if k in want and not o.get("error"): take(o, k, str(d.name))
missing = len(want) - len(got)
(T / "out.jsonl").write_text("".join(json.dumps(got[k]) + "\n" for k in sorted(got)))
print(json.dumps({"want": len(want), "have": len(got), "missing": missing, "from": used}))
sys.exit(0 if missing == 0 else 2)
