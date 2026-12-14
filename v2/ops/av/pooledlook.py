"""Interim pooled-king looks on AV: merge king rollouts from every seat on the head, pair by task, score each challenger.
Private output only (results/pooled-looks.jsonl). Never prints salts or seeds."""
import json, math, os, statistics as st, subprocess, sys, time, types
from pathlib import Path
sys.path.insert(0, os.environ.get("SN120_CODE", "/home/operator/sn120-liquid/code") + "/v2")
from sn120_v2.liquid.pooled import PoolSample, pooled_score_tasks
from sn120_v2 import judging
from sn120_v2.replicate import Contract
R = Path("/home/operator/sn120-liquid")
H, P = "NODE_IP_REDACTED", 20335  # n15 since 00:20Z Dec 10 (n1 released 16:35Z Dec 9)
O = ["-o", "BatchMode=yes", "-o", f"UserKnownHostsFile={R}/known_hosts_nodes"]
raw = subprocess.run(["ssh", "-p", str(P), *O, f"root@{H}", "python3 -"], input=(R / "podextract.py").read_text(),
                     capture_output=True, text=True, timeout=300).stdout
data = json.loads(raw)
# KING FILTER (01:55Z Dec 9): seat pool stores also hold challenger rows (their own weights_sha256). King rows are the
# weights present in every seat's pool; everything else is a challenger and is not king evidence.
_ws = [set(r["weights_sha256"] for r in s["king"]) for s in data.values() if s["king"]]
_kingw = set.intersection(*_ws) if _ws else set()
if len(_kingw) > 1 and len(_ws) == 1: _kingw = set()  # one seat only: cannot tell king from challenger yet
for _s in data.values(): _s["king"] = [r for r in _s["king"] if r["weights_sha256"] in _kingw]
contract = Contract.load(str(R / "fleet-mining.json")); params = contract.params
jobs = {}
for sid in data:
    jf = R / "seats" / sid / "job.json"
    if jf.exists(): jobs[sid] = json.loads(jf.read_text())
# identity checks: same head, schedule (salted order), round seed, sampling identity
heads = {j["contract"]["head"]["head"]["version_id"] if "head" in j["contract"]["head"] else None for j in jobs.values()}
scheds = {tuple(j["task_schedule"]) for j in jobs.values()}
seeds = {j["round_seed"] for j in jobs.values()}
ident = {(r["head_hash"], r["sampling_params_digest"], r["vllm_version"], r["image_digest"], r["weights_sha256"], r["serve_mode"])
         for s in data.values() for r in s["king"]}
check = {"seats": len(jobs), "same_schedule": len(scheds) == 1, "same_round_seed": len(seeds) == 1, "king_identities": len(ident)}
assert check["same_schedule"] and check["same_round_seed"] and check["king_identities"] <= 1, check
schedule = list(next(iter(scheds)))
n_total = len(schedule)
# DEDUPE (00:25Z Dec 9): king seeds are rollout_seed(round_seed, task, sample_idx) with no runner term, so every seat
# on the same head samples IDENTICAL king rollouts. Rows sharing (task_id, sample_idx) are one sample, not N.
# Persist unique rows on AV per (king identity, schedule, round seed) so seat restarts never lose them.
import hashlib
_seen = {}
_idk = hashlib.sha256(json.dumps([sorted(map(list, ident)), schedule, sorted(seeds)]).encode()).hexdigest()[:16] if ident else None
if _idk:
    _af = R / "results" / "king-archive" / f"{_idk}.jsonl"; _af.parent.mkdir(exist_ok=True)
    if _af.exists():
        for _l in _af.read_text().splitlines():
            _r = json.loads(_l); _seen[(_r["task_id"], _r["sample_idx"])] = _r
    with open(_af, "a") as _f:
        for _s in data.values():
            for _r in _s["king"]:
                _k = (_r["task_id"], _r["sample_idx"])
                if _k not in _seen: _seen[_k] = _r; _f.write(json.dumps(_r) + "\n")
king_rows = [PoolSample(**r) for r in _seen.values()]
by_task = {}
for r in king_rows: by_task.setdefault(r.task_id, []).append(r)
pos = {t: i for i, t in enumerate(schedule)}
tok_k = [r.token_count for r in king_rows]
tok_c = [c["output_tokens"] for s in data.values() for c in s["chall"] if c.get("output_tokens") is not None]
summary = {"dedup": "king rows unique by (task_id, sample_idx); archive " + str(_idk), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "check": check, "n_total": n_total,
           "king_rollouts": len(king_rows), "king_tasks_covered": len(by_task),
           "king_rollouts_per_covered_task": round(len(king_rows) / max(len(by_task), 1), 2),
           "king_tokens_mean": round(st.mean(tok_k)) if tok_k else None,
           "chall_tokens_mean": round(st.mean(tok_c)) if tok_c else None, "seats": []}
look_sizes = params.look_sizes(n_total)
import tarfile, io
for tgz in sorted((R / "results").glob("*/seat.tgz")):
    sid = tgz.parent.name
    try:
        with tarfile.open(tgz) as tf:
            rec = json.load(tf.extractfile("./record.json"))
    except Exception:
        continue
    outs = rec.get("challenger_outcomes") or []
    if not outs or rec.get("head_version_id") is None:
        continue
    draw_ids = schedule  # record outcomes are in schedule order (draw reordered by the shared schedule)
    s = data.setdefault(sid, {"king": [], "chall": []})
    if not s["chall"]:
        for sample, text in enumerate(outs):
            for i, code in enumerate(text):
                if code in "PFC" and i < len(draw_ids):
                    s["chall"].append({"task_id": draw_ids[i], "sample_index": sample, "reward": 1.0 if code == "P" else 0.0})
    s["record"] = {k: rec.get(k) for k in ("status", "reason", "n", "z", "se", "delta", "stopped_at_look", "wall_s")}
for sid, s in sorted(data.items()):
    ch = {}
    for c in s["chall"]: ch.setdefault(c["task_id"], []).append(float(c["reward"]))
    tasks = [t for t in schedule if t in ch]
    row = {"seat": sid, "chall_done": len(tasks), "record": s.get("record")}
    if tasks:
        cm = [st.mean(ch[t]) for t in tasks]
        own = [r for r in king_rows if r.runner_id == f"seat-{sid}" or r.runner_id == jobs.get(sid, {}).get("runner_id")]
        so = pooled_score_tasks(tasks, cm, own, z_crown=params.crown_bar, estimator="cluster")
        sp = pooled_score_tasks(tasks, cm, king_rows, z_crown=params.crown_bar, estimator="cluster")
        row.update(own={"n": so.n, "delta": round(so.delta, 4), "se": round(so.cluster_se, 4), "z": round(so.cluster_z, 3),
                        "model_se": round(so.se, 4)},
                   pooled={"n": sp.n, "delta": round(sp.delta, 4), "se": round(sp.cluster_se, 4), "z": round(sp.cluster_z, 3),
                           "model_se": round(sp.se, 4), "king_per_task": round(st.mean(sp.n_king), 2) if sp.n_king else 0},
                   model_se_ratio_pooled_over_own=round(sp.se / so.se, 3) if so.se else None)
        prefix = 0
        while prefix < n_total and schedule[prefix] in ch: prefix += 1
        row["contiguous_prefix"] = prefix
        for look, size in enumerate(look_sizes[:-1]):
            if prefix >= size:
                t = schedule[:size]
                sc = pooled_score_tasks(t, [st.mean(ch[x]) for x in t], king_rows, z_crown=params.crown_bar, estimator="cluster")
                score = types.SimpleNamespace(z=sc.cluster_z, se=sc.cluster_se, n_tasks=size, delta=sc.delta)
                row[f"look{look}_{size}"] = {"z": round(sc.cluster_z, 3), "se": round(sc.cluster_se, 4),
                                            "upper_final_z": round(judging.upper_final_z(score, look, n_total, params), 3),
                                            "drop": bool(judging.drop_at_look(score, look, n_total, params)),
                                            "king_per_task": round(st.mean(sc.n_king), 2)}
    summary["seats"].append(row)
with open(R / "results" / "pooled-looks.jsonl", "a") as f: f.write(json.dumps(summary) + "\n")
print(json.dumps(summary, indent=1))
