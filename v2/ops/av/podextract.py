# Runs on the pod: compact per-seat outcomes, no prompt/answer/completion text.
import json, glob, os, sys
out = {}
for d in glob.glob("/root/liq/seats/*"):
    sid = os.path.basename(d); s = {"king": [], "chall": []}
    for f in glob.glob(d + "/king_pool/*/*.jsonl"):
        s["king"] += [json.loads(l) for l in open(f) if l.strip()]
    for f in glob.glob(d + "/rollouts/liquid/captures/*.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            if r.get("role") == "candidate":
                s["chall"].append({k: r.get(k) for k in ("task_id", "task_pos", "sample_index", "reward", "outcome", "output_tokens", "capped", "model_version_id")})
    if s["king"] or s["chall"]:
        out[sid] = s
json.dump(out, sys.stdout)
