from pathlib import Path
p=Path("/home/operator/sn120-liquid/pooledlook.py"); s=p.read_text()
old='king_rows = [PoolSample(**{k: v for k, v in r.items()}) for s in data.values() for r in s["king"]]\n'
assert old in s
new='''# DEDUPE (00:25Z Dec 9): king seeds are rollout_seed(round_seed, task, sample_idx) with no runner term, so every seat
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
                if _k not in _seen: _seen[_k] = _r; _f.write(json.dumps(_r) + "\\n")
king_rows = [PoolSample(**r) for r in _seen.values()]
'''
s=s.replace(old,new)
s=s.replace('summary = {"utc"','summary = {"dedup": "king rows unique by (task_id, sample_idx); archive " + str(_idk), "utc"',1)
p.write_text(s)
print("patched")
