"""Calibrated evaluation driver: in-sample + 5-split CV holdout + synthetic worlds.

All runs use the v1-calibrated 8xB300 simulator:
- G1b steady-state R(n) (median-pooled: 8,973 tok/s at C=384)
- MTP k=2 curve anchored to spec_bench.md (1.705x at C=16) and live v1 (1.304x = 11.7k at C=384)
- MTP k=2 KV capacity scaled by 0.69 (13,906 -> 9,600 blocks/GPU, matching live v1 ~82-88% KV)
- startup_s = 125.0s (live vLLM boot/load overhead inside --eval-time-limit-s 1800)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsarena import regret


def _mean_se(xs: list[float]) -> tuple[float, float]:
    m = fmean(xs)
    if len(xs) <= 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(v / len(xs))


def eval_cv_holdout(
    pool: regret.OutcomePool,
    algos: list[regret.AlgoConfig],
    *,
    curve: regret.ThroughputCurve,
    kv: regret.KVCapacity,
    t_list: list[float],
    opt_t: float = 30.0,
    n_splits: int = 5,
    replays_per_split: int = 400,
    startup_s: float = 125.0,
    workers: int = 16,
    seed: int = 0,
) -> dict:
    """Average holdout regret/gap/P(<=0.5pt) across ``n_splits`` disjoint 50/50 task splits."""
    per_algo_t: dict[str, dict[float, list[dict]]] = {
        c.name: {t: [] for t in t_list} for c in algos
    }
    static_regs: list[float] = []
    for sp in range(n_splits):
        sim_p, gt_p = pool.split_holdout(0.5, seed=seed + sp * 101)
        rep = regret.run_benchmark(
            sim_p,
            gt_p,
            n_list=[len(pool.batch_players)],
            t_list=t_list,
            opt_t=opt_t,
            algos=algos,
            replays=replays_per_split,
            gt_bootstrap=1000,
            gt_holdout=0.0,
            curve=curve,
            kv=kv,
            n_gpus=8,
            seed=seed + sp * 1009,
            workers=workers,
            startup_s=startup_s,
        )
        res = rep["results"][str(len(pool.batch_players))]
        static_regs.append(res["unweighted_full_data_regret"])
        for c in algos:
            for row in res["curves"][c.name]:
                per_algo_t[c.name][row["T_min"]].append(row)

    total_replays = n_splits * replays_per_split
    summary: dict[str, dict] = {}
    for c in algos:
        by_t = {}
        for t in t_list:
            rows = per_algo_t[c.name][t]
            reg = fmean(r["regret"] for r in rows)
            gap = fmean(r["expected_acc_gap_pts"] for r in rows)
            w05 = fmean(r["p_within_05_pts"] for r in rows)
            gens = fmean(r["mean_gens_used"] for r in rows)
            pc = fmean(r["mean_paired_complete_tasks"] for r in rows)
            pre = fmean(r["mean_preemptions"] for r in rows)
            pkv = fmean(r["mean_peak_kv_util"] for r in rows)
            by_t[str(t)] = {
                "regret": reg,
                "regret_se": math.sqrt(reg * (1.0 - reg) / total_replays),
                "expected_acc_gap_pts": gap,
                "p_within_05_pts": w05,
                "mean_gens_used": gens,
                "mean_paired_complete_tasks": pc,
                "mean_preemptions": pre,
                "mean_peak_kv_util": pkv,
            }
        summary[c.name] = by_t
    return {
        "n_splits": n_splits,
        "replays_per_split": replays_per_split,
        "total_replays": total_replays,
        "static_full_sim_regret": fmean(static_regs),
        "algos": summary,
    }


def make_g1b_synthetic_pool(
    accs: list[float],
    *,
    n_tasks: int = 2000,
    seed: int = 42,
) -> regret.OutcomePool:
    """Synthetic pool matching G1b token-length distribution (bimodal/heavy-tail + 64k cap)
    and realistic task difficulty variance, with known true player accuracies."""
    import random

    rng = random.Random(seed)
    names = ["base"] + [f"p{i}" for i in range(1, len(accs))]
    rows = []
    # Base acc = 0.640, batch accs = accs[1:]
    for tid in range(n_tasks):
        # Task difficulty logit offset (sd=1.4 matches G1b 3.6% all-0 / 19% all-1)
        b_t = rng.gauss(0.0, 1.4)
        # Task base token length (harder tasks slightly longer, matching G1b)
        log_t_base = math.log(24000.0) - 0.12 * b_t + rng.gauss(0.0, 0.55)
        for p, target_acc in zip(names, accs):
            # Logit ability offset
            a_p = math.log(target_acc / (1.0 - target_acc)) - math.log(0.64 / 0.36)
            p_solve = 1.0 / (1.0 + math.exp(-(0.65 + a_p + b_t)))
            # Draw tokens (capped at 65536); wrong answers slightly longer (matching G1b -0.20 corr)
            corr = 1 if rng.random() < p_solve else 0
            tok_shift = -0.18 if corr == 1 else 0.18
            toks = int(min(65536, max(256, math.exp(log_t_base + tok_shift + rng.gauss(0.0, 0.45)))))
            capped = toks >= 65536
            if capped:
                corr = 0
            rows.append(
                {
                    "task_id": f"syn-{tid:04d}",
                    "sample": 0,
                    "player": p,
                    "correct": corr,
                    "output_tokens": toks,
                    "finish_reason": "length" if capped else "stop",
                    "gpu": tid % 8,
                }
            )
    return regret.OutcomePool.from_rows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algos", required=True)
    p.add_argument("--replays", type=int, default=1000)
    p.add_argument("--cv-splits", type=int, default=5)
    p.add_argument("--cv-replays", type=int, default=400)
    p.add_argument("--startup-s", type=float, default=125.0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--skip-insample", action="store_true")
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()

    algos = [regret.AlgoConfig.parse(x.strip()) for x in args.algos.split(",") if x.strip()]
    curve = regret.ThroughputCurve.from_eval_util(
        ["/home/bb/data/tsarena-g1b/g1b_eval_util_slim.jsonl.gz"]
    )
    kv = regret.KVCapacity()
    t_list = [10.0, 20.0, 30.0, 45.0, 60.0]

    out = {"startup_s": args.startup_s, "curve_knots": curve.knots}

    if args.synthetic:
        # Clearer-signal synthetic world (8 batches: 60%..68%, 1% spacing + top gap 1.5%)
        syn_accs = [0.64, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.665, 0.68]
        syn_pool = make_g1b_synthetic_pool(syn_accs, n_tasks=2000, seed=42)
        rep = regret.run_benchmark(
            syn_pool,
            syn_pool,
            n_list=[8],
            t_list=t_list,
            opt_t=30.0,
            algos=algos,
            replays=args.replays,
            gt_bootstrap=1000,
            gt_holdout=0.0,
            curve=curve,
            kv=kv,
            n_gpus=8,
            seed=args.seed,
            workers=args.workers,
            startup_s=args.startup_s,
        )
        out["synthetic_clear"] = rep["results"]["8"]
        print("=== SYNTHETIC CLEAR (60..68%) at T=30m ===")
        for r in rep["results"]["8"]["leaderboard"]:
            print(
                f"  {r['algo']:52s} reg={r['regret']:.4f}±{r['regret_se']:.4f} "
                f"gap={r['expected_acc_gap_pts']:.3f} w05={r['p_within_05_pts']:.4f} "
                f"gens={r['mean_gens_used']:.0f} pc={r['mean_paired_complete_tasks']:.0f} "
                f"pre={r['mean_preemptions']:.0f} kv={100*r['mean_peak_kv_util']:.1f}%"
            )
    else:
        pool = regret.OutcomePool.from_rows(
            regret.load_outcomes(["/home/bb/data/tsarena-g1b/g1b_outcomes_slim.jsonl.gz"])
        )
        if not args.skip_insample:
            rep = regret.run_benchmark(
                pool,
                pool,
                n_list=[8],
                t_list=t_list,
                opt_t=30.0,
                algos=algos,
                replays=args.replays,
                gt_bootstrap=2000,
                gt_holdout=0.0,
                curve=curve,
                kv=kv,
                n_gpus=8,
                seed=args.seed,
                workers=args.workers,
                startup_s=args.startup_s,
            )
            out["insample"] = rep["results"]["8"]
            print(f"=== G1B IN-SAMPLE (startup_s={args.startup_s:.0f}) at T=30m ===")
            for r in rep["results"]["8"]["leaderboard"]:
                print(
                    f"  {r['algo']:52s} reg={r['regret']:.4f}±{r['regret_se']:.4f} "
                    f"gap={r['expected_acc_gap_pts']:.3f} w05={r['p_within_05_pts']:.4f} "
                    f"gens={r['mean_gens_used']:.0f} pc={r['mean_paired_complete_tasks']:.0f} "
                    f"pre={r['mean_preemptions']:.0f} kv={100*r['mean_peak_kv_util']:.1f}%"
                )

        if not args.skip_cv:
            cv = eval_cv_holdout(
                pool,
                algos,
                curve=curve,
                kv=kv,
                t_list=t_list,
                opt_t=30.0,
                n_splits=args.cv_splits,
                replays_per_split=args.cv_replays,
                startup_s=args.startup_s,
                workers=args.workers,
                seed=args.seed,
            )
            out["cv_holdout"] = cv
            print(
                f"\n=== G1B {args.cv_splits}-SPLIT CV HOLDOUT ({cv['total_replays']} replays, "
                f"static full-sim ceiling={cv['static_full_sim_regret']:.4f}) at T=30m ==="
            )
            rows_30 = [(name, by_t["30.0"]) for name, by_t in cv["algos"].items()]
            rows_30.sort(key=lambda x: (x[1]["regret"], x[1]["expected_acc_gap_pts"]))
            for name, r in rows_30:
                print(
                    f"  {name:52s} reg={r['regret']:.4f}±{r['regret_se']:.4f} "
                    f"gap={r['expected_acc_gap_pts']:.3f} w05={r['p_within_05_pts']:.4f} "
                    f"gens={r['mean_gens_used']:.0f} pc={r['mean_paired_complete_tasks']:.0f} "
                    f"pre={r['mean_preemptions']:.0f} kv={100*r['mean_peak_kv_util']:.1f}%"
                )

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
