"""Per-draw D = seat pass - mean(king samples) from a run's draw logs; compares to the sim pmf. Prints no hotkeys."""
import collections, json, sys, time
from pathlib import Path

SIM = {-1.0: .088, -0.5: .141, 0.0: .524, 0.5: .179, 1.0: .068}
state = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/sn120-cont/full")
since = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
rows = []
for seg in sorted((state / "segments").iterdir()):
    for f in sorted((seg / "draws").glob("draws-*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["ts"] >= since:
                rows.append(r | {"seg": seg.name})
by = collections.defaultdict(list)
for r in rows:
    by[(r["seg"], r["draw"], r["generation"])].append(r)
ds, codes, king_pass = [], collections.Counter(), []
per_seat = collections.Counter()
for key, rs in by.items():
    count = collections.Counter(r["model"] for r in rs)
    king = next((m for m, c in count.items() if c >= 2), None)  # the king is the model scored twice per draw
    kings = [r for r in rs if r["model"] == king]
    for r in rs:
        codes[r["code"]] += 1
    if len(kings) < 2 or any(r["code"] == "E" for r in kings):
        continue
    km = sum(r["pass"] for r in kings) / len(kings)
    king_pass.append(km)
    for r in rs:
        if r["model"] != king and r["code"] != "E":
            ds.append(r["pass"] - km)
            per_seat[r["model"][:8]] += 1
n = len(ds)
pmf = collections.Counter(round(d * 2) / 2 for d in ds)
span = (max(r["ts"] for r in rows) - min(r["ts"] for r in rows)) / 3600 if rows else 0
gpus = len({(r["seg"], r["gpu"]) for r in rows})
out = {"samples": len(rows), "draws": len(by), "hours": round(span, 3), "gpus_seen": gpus,
       "samples_per_gpu_hour": round(len(rows) / span / max(1, len({r['gpu'] for r in rows})), 1) if span else None,
       "codes": dict(codes), "king_pass": round(sum(king_pass) / len(king_pass), 4) if king_pass else None,
       "paired_D": n, "D_mean": round(sum(ds) / n, 4) if n else None,
       "D_sd": round((sum(d * d for d in ds) / n - (sum(ds) / n) ** 2) ** .5, 4) if n else None,
       "D_pmf": {str(k): round(pmf[k] / n, 3) for k in sorted(SIM)} if n else None, "sim_pmf": {str(k): v for k, v in SIM.items()},
       "seats_paired": len(per_seat), "min_max_paired_per_seat": [min(per_seat.values()), max(per_seat.values())] if per_seat else None}
print(json.dumps(out, indent=1))
