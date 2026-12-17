"""Real N=16 empirical replay, measured prior refit, and multi-node cost model.

Merges the 1,024 shared tasks between:
- /home/bb/data/tsarena-gt16/gt_n16_outcomes_slim.jsonl.gz (8 new batches + base)
- /home/bb/data/tsarena-g1b/g1b_outcomes_slim.jsonl.gz (8 original G1b batches)
yielding 1,020 clean 100%-paired tasks x 16 batches (+ base) with real per-row
correctness and real per-row output_tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsarena import regret


GT16_PATH = Path("/home/bb/data/tsarena-gt16/gt_n16_outcomes_slim.jsonl.gz")
G1B_PATH = Path("/home/bb/data/tsarena-g1b/g1b_outcomes_slim.jsonl.gz")
G1B_UTIL_PATH = Path("/home/bb/data/tsarena-g1b/g1b_eval_util_slim.jsonl.gz")


def load_real_n16_pool(*, none_policy: str = "drop_task") -> tuple[regret.OutcomePool, dict[str, float], str]:
    """Load the merged real 16-batch (+ base) OutcomePool on the 1,024 shared tasks.

    Returns ``(pool, full_data_acc_pp_by_player, full_data_best_player)``.
    """
    gt16_rows = regret.load_outcomes([GT16_PATH])
    g1b_rows = regret.load_outcomes([G1B_PATH])
    t16_set = {r["task_id"] for r in gt16_rows}
    merged: list[dict] = list(gt16_rows)
    for r in g1b_rows:
        if r["player"] != "base" and r["task_id"] in t16_set:
            merged.append(r)

    pool = regret.OutcomePool.from_rows(merged, none_policy=none_policy)
    full_acc: dict[str, float] = {}
    for p in pool.batch_players:
        vals = [
            rec[p][0][1]
            for rec in pool.task_records
            if p in rec and rec[p] and rec[p][0][1] is not None
        ]
        full_acc[p] = 100.0 * (sum(vals) / len(vals)) if vals else 0.0
    best_p = max(pool.batch_players, key=lambda p: (full_acc[p], p))
    return pool, full_acc, best_p


def _replay_empirical_chunk(args):
    pool, cfg, t_marks_s, curve_knots, kv, n_gpus, startup_s, full_acc, full_best, base_seed, rids = args
    curve = regret.ThroughputCurve(curve_knots)
    k = len(t_marks_s)
    best_acc = full_acc[full_best]

    # Track BOTH:
    # 1. Relative to the 1,024-task empirical crown (bootstrap over tasks via uniform-with-replacement)
    # 2. World-sampling posterior (Bayesian bootstrap over tasks)
    emp_eq_best = [0] * k
    emp_gaps = [[] for _ in range(k)]
    emp_w05 = [0] * k

    ws_eq_best = [0] * k
    ws_gaps = [[] for _ in range(k)]
    ws_w05 = [0] * k

    gens = [[] for _ in range(k)]
    pcs = [[] for _ in range(k)]
    preempts = [[] for _ in range(k)]
    peak_kvs = [[] for _ in range(k)]

    for rid in rids:
        world = regret.sample_world(pool, pool, world_id=rid, seed=base_seed)
        crn_seed = base_seed + rid * 1_000_003
        if cfg.time_dependent:
            snaps = [
                regret.simulate_fixed_time(
                    pool,
                    cfg,
                    time_limit_s=t_s,
                    curve=curve,
                    kv=kv,
                    n_gpus=n_gpus,
                    seed=crn_seed,
                    world=world,
                    startup_s=startup_s,
                )
                for t_s in t_marks_s
            ]
        else:
            snaps = regret.simulate_trajectory(
                pool,
                cfg,
                t_marks_s=t_marks_s,
                curve=curve,
                kv=kv,
                n_gpus=n_gpus,
                seed=crn_seed,
                world=world,
                startup_s=startup_s,
            )
        w_best_acc = 100.0 * world.player_acc[world.best_player]
        for i, res in enumerate(snaps):
            c = res["crowned"]
            # Empirical 1024-task metrics
            if c == full_best:
                emp_eq_best[i] += 1
            eg = max(0.0, best_acc - full_acc.get(c, 0.0))
            emp_gaps[i].append(eg)
            if eg <= 0.5 + 1e-12:
                emp_w05[i] += 1

            # World-sampling posterior metrics
            if c == world.best_player:
                ws_eq_best[i] += 1
            wg = max(0.0, w_best_acc - 100.0 * world.player_acc.get(c, 0.0))
            ws_gaps[i].append(wg)
            if wg <= 0.5 + 1e-12:
                ws_w05[i] += 1

            gens[i].append(res["gens_used"])
            pcs[i].append(res["paired_complete_tasks"])
            preempts[i].append(res["preemptions"])
            peak_kvs[i].append(res["peak_kv_util"])

    return (
        emp_eq_best,
        emp_gaps,
        emp_w05,
        ws_eq_best,
        ws_gaps,
        ws_w05,
        gens,
        pcs,
        preempts,
        peak_kvs,
    )


def _mean_ci95(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = fmean(xs)
    if n == 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, 1.96 * math.sqrt(v / n)


def _prop_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    return p, 1.96 * math.sqrt(p * (1.0 - p) / n)


def run_real_n16_replay(
    algos: list[regret.AlgoConfig],
    *,
    t_list: list[float] = (10.0, 20.0, 30.0, 45.0, 60.0),
    replays: int = 800,
    startup_s: float = 125.0,
    workers: int = 16,
    seed: int = 0,
) -> dict:
    pool, full_acc, full_best = load_real_n16_pool()
    curve = regret.ThroughputCurve.from_eval_util([G1B_UTIL_PATH])
    kv = regret.KVCapacity()
    t_sorted = sorted(float(t) for t in t_list)
    t_marks_s = [t * 60.0 for t in t_sorted]
    rids = list(range(replays))
    eff_w = max(1, min(workers, replays))

    results: dict[str, dict[str, dict]] = {}
    with ProcessPoolExecutor(eff_w, mp_context=get_context("spawn")) as ex:
        for cfg in algos:
            jobs = [
                (
                    pool,
                    cfg,
                    t_marks_s,
                    curve.knots,
                    kv,
                    8,
                    startup_s,
                    full_acc,
                    full_best,
                    seed,
                    rids[i::eff_w],
                )
                for i in range(eff_w)
            ]
            parts = list(ex.map(_replay_empirical_chunk, jobs))
            by_t = {}
            for i, t_min in enumerate(t_sorted):
                ee = sum(p[0][i] for p in parts)
                eg = [x for p in parts for x in p[1][i]]
                ew = sum(p[2][i] for p in parts)
                we = sum(p[3][i] for p in parts)
                wg = [x for p in parts for x in p[4][i]]
                ww = sum(p[5][i] for p in parts)
                gn = [x for p in parts for x in p[6][i]]
                pc = [x for p in parts for x in p[7][i]]
                pr = [x for p in parts for x in p[8][i]]
                pk = [x for p in parts for x in p[9][i]]

                p_emp_best, ci_emp_best = _prop_ci95(ee, replays)
                m_emp_gap, ci_emp_gap = _mean_ci95(eg)
                p_emp_w05, ci_emp_w05 = _prop_ci95(ew, replays)

                p_ws_best, ci_ws_best = _prop_ci95(we, replays)
                m_ws_gap, ci_ws_gap = _mean_ci95(wg)
                p_ws_w05, ci_ws_w05 = _prop_ci95(ww, replays)

                by_t[str(t_min)] = {
                    "T_min": t_min,
                    "p_emp_best": p_emp_best,
                    "p_emp_best_ci95": ci_emp_best,
                    "emp_gap_pp": m_emp_gap,
                    "emp_gap_ci95": ci_emp_gap,
                    "p_emp_w05": p_emp_w05,
                    "p_emp_w05_ci95": ci_emp_w05,
                    "ws_regret": 1.0 - p_ws_best,
                    "ws_regret_ci95": ci_ws_best,
                    "ws_gap_pp": m_ws_gap,
                    "ws_gap_ci95": ci_ws_gap,
                    "p_ws_w05": p_ws_w05,
                    "p_ws_w05_ci95": ci_ws_w05,
                    "mean_gens": fmean(gn),
                    "mean_pc": fmean(pc),
                    "mean_preempts": fmean(pr),
                    "mean_peak_kv": fmean(pk),
                }
            results[cfg.name] = by_t
    return {
        "n_tasks": len(pool.task_ids),
        "n_batches": len(pool.batch_players),
        "full_best": full_best,
        "full_best_acc_pp": full_acc[full_best],
        "full_acc_pp": full_acc,
        "replays": replays,
        "startup_s": startup_s,
        "algos": results,
    }


def make_measured_prior_pool(
    n_batches: int,
    *,
    sigma_true_pp: float,
    n_tasks: int = 1500,
    base_acc: float = 0.625,
    mean_gain_pp: float = 1.08,
    seed: int = 100,
) -> regret.OutcomePool:
    """Synthetic pool with true batch accuracies drawn from N(base + mean_gain, sigma_true^2)
    matching real G1b/gt-n16 task difficulty variance and token distribution."""
    rng = random.Random(seed)
    # Draw N batch accuracies around base_acc + mean_gain_pp/100
    mu = base_acc + mean_gain_pp / 100.0
    sd = sigma_true_pp / 100.0
    batch_accs = [min(0.95, max(0.10, rng.gauss(mu, sd))) for _ in range(n_batches)]
    accs = [base_acc] + batch_accs
    names = ["base"] + [f"p{i}" for i in range(1, n_batches + 1)]
    rows = []
    for tid in range(n_tasks):
        b_t = rng.gauss(0.0, 1.45)
        log_t_base = math.log(24000.0) - 0.12 * b_t + rng.gauss(0.0, 0.55)
        for p, target_acc in zip(names, accs):
            a_p = math.log(target_acc / (1.0 - target_acc)) - math.log(0.64 / 0.36)
            p_solve = 1.0 / (1.0 + math.exp(-(0.65 + a_p + b_t)))
            corr = 1 if rng.random() < p_solve else 0
            tok_shift = -0.18 if corr == 1 else 0.18
            toks = int(min(65536, max(256, math.exp(log_t_base + tok_shift + rng.gauss(0.0, 0.45)))))
            capped = toks >= 65536
            if capped:
                corr = 0
            rows.append(
                {
                    "task_id": f"mp-{tid:04d}",
                    "sample": 0,
                    "player": p,
                    "correct": corr,
                    "output_tokens": toks,
                    "finish_reason": "length" if capped else "stop",
                    "gpu": tid % 8,
                }
            )
    return regret.OutcomePool.from_rows(rows)


def compute_cost_table() -> dict:
    """Analytical + Monte-Carlo paired-Gaussian cost model for hitting E[gap] <= 0.5 pp.

    Calibrated to measured gt-n16 / v2 / G1b parameters:
    - Paired within-task residual SD: sigma_e = sqrt(MS_err) = 41.55 pp
      (measured on 1,020 tasks x 16 batches: sqrt(MS_err/1020) = 1.301 pp -> sigma_e = 41.55 pp).
    - Effective throughput per 8xB300 node at T=30m (1,675s decode after 125s startup)
      with MTP k=2, C=320, M=48k, optimal sharding K*(N) keeping <=9 players/GPU (1.0x):
      ~4,480 completed generations / 30 min / node (4,480 / (N + 1) tasks/player/node at T=30m,
      or 2.675 completed generations/sec/node -> 160.5 gens/min/node).
    - Note: using score=surv1 recovers ~25% effective paired information vs strict paired-complete
      (equivalent to ~0.92x of total gens/(N+1) effective paired tasks K_eff).
    """
    sigma_e_pp = 41.55  # measured sqrt(MS_err) in pp on real N=16
    gens_per_min_1node = 4480.0 / 27.9167  # 160.48 gens/min during active decode
    decode_min_at_30 = 27.9167  # 30.0 - 125/60
    rng = np.random.default_rng(42)

    def expected_gap_mc(N: int, sigma_true_pp: float, K_tasks: float, n_worlds: int = 20000) -> tuple[float, float, float]:
        if sigma_true_pp <= 1e-9:
            return 0.0, 1.0, 1.0 / N
        se_pp = sigma_e_pp / math.sqrt(max(1.0, K_tasks))
        # Draw true accuracies a ~ N(0, sigma_true^2) and observed a_hat = a + N(0, se^2)
        a = rng.normal(0.0, sigma_true_pp, size=(n_worlds, N))
        a_hat = a + rng.normal(0.0, se_pp, size=(n_worlds, N))
        true_best = np.argmax(a, axis=1)
        crowned = np.argmax(a_hat, axis=1)
        gaps = a[np.arange(n_worlds), true_best] - a[np.arange(n_worlds), crowned]
        return float(gaps.mean()), float((gaps <= 0.5).mean()), float((crowned == true_best).mean())

    rows = []
    for sigma_true in [0.7, 0.9, 1.5, 2.0]:
        for N in [16, 32, 64]:
            # Binary search for K_req (effective paired tasks per player) to hit E[gap] <= 0.50 pp
            g0, _, _ = expected_gap_mc(N, sigma_true, 1.0, n_worlds=10000)
            if g0 <= 0.50:
                k_req = 1
            else:
                lo, hi = 1, 50000
                while lo < hi:
                    mid = (lo + hi) // 2
                    g_mid, _, _ = expected_gap_mc(N, sigma_true, float(mid), n_worlds=15000)
                    if g_mid <= 0.50:
                        hi = mid
                    else:
                        lo = mid + 1
                k_req = lo
            # Gens needed across (N + 1) players (with 1.08x in-flight/overhead factor under surv1)
            total_gens_req = k_req * (N + 1) * 1.08
            # 1 node at T=30m produces ~4,480 gens (with optimal sharding K*(N)!)
            nodes_at_30m = total_gens_req / 4480.0
            # Wall time on 1 node (including 2.08m startup)
            mins_on_1node = 2.083 + total_gens_req / gens_per_min_1node
            # What does 1 node at T=30m achieve?
            k_1node_30m = 4480.0 / ((N + 1) * 1.08)
            g_1n, w05_1n, pb_1n = expected_gap_mc(N, sigma_true, k_1node_30m, n_worlds=20000)
            rows.append(
                {
                    "sigma_true_pp": sigma_true,
                    "N": N,
                    "K_1node_30m": round(k_1node_30m, 1),
                    "gap_1node_30m_pp": round(g_1n, 3),
                    "p_w05_1node_30m": round(w05_1n, 3),
                    "p_best_1node_30m": round(pb_1n, 3),
                    "K_req_for_05pp": k_req,
                    "nodes_at_T30m": round(nodes_at_30m, 2),
                    "wall_min_1node": round(mins_on_1node, 1),
                }
            )
    return {"sigma_e_pp": sigma_e_pp, "gens_per_30m_1node": 4480.0, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "prior", "cost"], required=True)
    ap.add_argument("--algos", default="")
    ap.add_argument("--replays", type=int, default=800)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    if args.mode == "replay":
        algos = [regret.AlgoConfig.parse(x.strip()) for x in args.algos.split(",") if x.strip()]
        res = run_real_n16_replay(algos, replays=args.replays, workers=args.workers, seed=args.seed)
        print(
            f"=== REAL N=16 EMPIRICAL REPLAY ({res['n_tasks']} clean tasks, best={res['full_best'][:12]} "
            f"{res['full_best_acc_pp']:.2f}%, {res['replays']} replays) at T=30m ==="
        )
        rows_30 = [(name, by_t["30.0"]) for name, by_t in res["algos"].items()]
        rows_30.sort(key=lambda x: (x[1]["emp_gap_pp"], -x[1]["p_emp_w05"]))
        for name, r in rows_30:
            print(
                f"  {name:56s} | EMP: gap={r['emp_gap_pp']:.3f}±{r['emp_gap_ci95']:.3f}pp "
                f"w05={r['p_emp_w05']:.3f}±{r['p_emp_w05_ci95']:.3f} best={r['p_emp_best']:.3f} | "
                f"WS: gap={r['ws_gap_pp']:.3f}pp w05={r['p_ws_w05']:.3f} reg={r['ws_regret']:.3f} | "
                f"gens={r['mean_gens']:.0f} pc={r['mean_pc']:.0f} kv={100*r['mean_peak_kv']:.1f}%"
            )
        if args.out_json:
            args.out_json.write_text(json.dumps(res, indent=2))
    elif args.mode == "prior":
        curve = regret.ThroughputCurve.from_eval_util([G1B_UTIL_PATH])
        kv = regret.KVCapacity()
        algos = [
            regret.AlgoConfig.parse("uniform:C=320:M=48k:mtp=2:prio=task:layout=shared"),
            regret.AlgoConfig.parse("uniform:C=320:M=48k:mtp=2:prio=task:layout=shared:score=surv1"),
            regret.AlgoConfig.parse("uniform:C=320:M=48k:mtp=2:prio=task:shards=2:score=surv1"),
            regret.AlgoConfig.parse("uniform:C=320:M=48k:mtp=2:prio=task:shards=4:score=surv1"),
            regret.AlgoConfig.parse("uniform:C=320:M=48k:mtp=2:prio=task:layout=shard:score=surv1"),
        ]
        out = {}
        for sigma in [0.7, 0.9, 1.5, 3.1]:
            pool = make_measured_prior_pool(16, sigma_true_pp=sigma, n_tasks=1500, seed=100 + int(sigma * 10))
            rep = regret.run_benchmark(
                pool, pool, n_list=[16], t_list=[30.0], opt_t=30.0, algos=algos,
                replays=args.replays, gt_bootstrap=1000, curve=curve, kv=kv,
                workers=args.workers, seed=args.seed, startup_s=125.0,
            )
            out[str(sigma)] = rep["results"]["16"]["leaderboard"]
            print(f"\n=== PRIOR SENSITIVITY N=16 (sigma_true={sigma:.1f} pp) at T=30m ===")
            for r in rep["results"]["16"]["leaderboard"]:
                print(
                    f"  {r['algo']:58s} reg={r['regret']:.4f}±{r['regret_se']:.4f} "
                    f"gap={r['expected_acc_gap_pts']:.3f}pp w05={r['p_within_05_pts']:.4f} "
                    f"gens={r['mean_gens_used']:.0f} pc={r['mean_paired_complete_tasks']:.0f}"
                )
        if args.out_json:
            args.out_json.write_text(json.dumps(out, indent=2))
    elif args.mode == "cost":
        ct = compute_cost_table()
        print("=== COMPUTE COST FOR E[GAP] <= 0.50 PP (MTP k=2, C=320, M=48k, optimal K*(N), surv1) ===")
        for r in ct["rows"]:
            print(
                f"  sigma={r['sigma_true_pp']:.1f}pp N={r['N']:2d} | 1-node@30m: K={r['K_1node_30m']:5.1f} "
                f"gap={r['gap_1node_30m_pp']:.3f}pp w05={r['p_w05_1node_30m']:.3f} P(best)={r['p_best_1node_30m']:.3f} | "
                f"For <=0.50pp: K_req={r['K_req_for_05pp']:4d} -> {r['nodes_at_T30m']:5.2f} nodes@30m (or {r['wall_min_1node']:5.1f}m on 1 node)"
            )
        if args.out_json:
            args.out_json.write_text(json.dumps(ct, indent=2))
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
