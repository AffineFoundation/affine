"""Real N=16, N=32, N=64 empirical replay (tsarena-gt64 + gt16 + g1b) and 1-2 box budget tables.

Cohorts on the 1,024 shared affine_math tasks:
- N=16: tsarena-g1b orig 8 + tsarena-gt16 8 (+ gt16 base) -> 1,021 clean paired tasks
- N=32: N=16 + tsarena-gt64 shards g2, g3 (+ gt16 base)   -> 1,019 clean paired tasks
- N=64: N=16 + tsarena-gt64 shards g2..g7 (+ gt16 base)   -> 1,019 clean paired tasks
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsarena import regret
from research.eval_n16 import _mean_ci95, _prop_ci95, _replay_empirical_chunk


G1B_PATH = Path("/home/bb/data/tsarena-g1b/g1b_outcomes_slim.jsonl.gz")
G1B_UTIL_PATH = Path("/home/bb/data/tsarena-g1b/g1b_eval_util_slim.jsonl.gz")
GT16_PATH = Path("/home/bb/data/tsarena-gt16/gt_n16_outcomes_slim.jsonl.gz")
GT64_PATH = Path("/home/bb/data/tsarena-gt64/gt_n64_outcomes_slim.jsonl.gz")


def load_real_cohort_pool(
    cohort_n: int,
    *,
    none_policy: str = "drop_task",
) -> tuple[regret.OutcomePool, dict[str, float], str]:
    """Load merged real OutcomePool for cohort_n in {16, 32, 64} on the 1,024 shared tasks."""
    if cohort_n not in (16, 32, 64):
        raise ValueError(f"cohort_n must be 16, 32, or 64, got {cohort_n}")

    gt16_rows = regret.load_outcomes([GT16_PATH])
    g1b_rows = regret.load_outcomes([G1B_PATH])
    t16_set = {r["task_id"] for r in gt16_rows}

    merged: list[dict] = list(gt16_rows)
    for r in g1b_rows:
        if r["player"] != "base" and r["task_id"] in t16_set:
            merged.append(r)

    if cohort_n in (32, 64):
        keep_shards = {"g2", "g3"} if cohort_n == 32 else {"g2", "g3", "g4", "g5", "g6", "g7"}
        gt64_rows = regret.load_outcomes([GT64_PATH])
        for r in gt64_rows:
            if r["player"] != "base" and r.get("shard") in keep_shards and r["task_id"] in t16_set:
                merged.append(r)

    pool = regret.OutcomePool.from_rows(merged, none_policy=none_policy)
    if len(pool.batch_players) != cohort_n:
        raise RuntimeError(f"expected {cohort_n} batch players, got {len(pool.batch_players)}")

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


def run_real_cohort_replay(
    cohort_n: int,
    algos: list[regret.AlgoConfig],
    *,
    t_list: list[float] = (10.0, 20.0, 30.0, 45.0, 60.0),
    n_gpus: int = 8,
    replays: int = 500,
    startup_s: float = 100.0,
    workers: int = 16,
    seed: int = 0,
) -> dict:
    pool, full_acc, full_best = load_real_cohort_pool(cohort_n)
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
                    n_gpus,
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
        "cohort_n": cohort_n,
        "n_gpus": n_gpus,
        "n_tasks": len(pool.task_ids),
        "full_best": full_best,
        "full_best_acc_pp": full_acc[full_best],
        "replays": replays,
        "startup_s": startup_s,
        "algos": results,
    }


def compute_gt64_model_budget_tables() -> dict:
    """MODEL-BASED 1-box and 2-box budget tables at T=120 and T=200 min for N=16, 32, 64.

    Uses MEASURED 8-GPU pooled 64k MTP k=2 throughput (gt-n16 + gt-n64 6 shards):
    - T=120m: 23,100 completed gens / 8xB300 box (gt-n16: 22,848; gt-n64 6-shard mean: 23,352)
    - T=200m: 37,770 completed gens / 8xB300 box (gt-n16: 37,960; gt-n64 6-shard mean: 37,579)
    And MEASURED paired within-task residual SD sigma_e = 41.33 pp (N=64, 1,019 tasks).
    Reports priors:
    - sigma_true = 0.38 pp (MEASURED N=64 paired ANOVA MoM)
    - sigma_true = 0.60 pp (MEASURED N=32 vs-base noise-corrected SD = 0.59 pp)
    - sigma_true = 0.95 pp (MEASURED N=32 ANOVA MoM = 0.955 pp / N=64 upper 95% CI = 0.998 pp)
    """
    gens_1box = {30: 4980.0, 60: 11100.0, 120: 23100.0, 200: 37770.0}
    sigma_e_pp = 41.33
    rng = np.random.default_rng(42)

    def eval_mc(N: int, sigma_true_pp: float, k_eff: float, n_worlds: int = 30000) -> dict:
        if sigma_true_pp <= 1e-9:
            return {"gap_pp": 0.0, "p_w05": 1.0, "p_best": 1.0 / N}
        se_pp = sigma_e_pp / math.sqrt(max(1.0, k_eff))
        a = rng.normal(0.0, sigma_true_pp, size=(n_worlds, N))
        a_hat = a + rng.normal(0.0, se_pp, size=(n_worlds, N))
        tb = np.argmax(a, axis=1)
        cr = np.argmax(a_hat, axis=1)
        gaps = a[np.arange(n_worlds), tb] - a[np.arange(n_worlds), cr]
        return {
            "gap_pp": round(float(gaps.mean()), 3),
            "p_w05": round(float((gaps <= 0.5).mean()), 3),
            "p_best": round(float((cr == tb).mean()), 3),
        }

    out = {"sigma_e_pp": sigma_e_pp, "gens_1box": gens_1box, "tables": {}}
    for sigma_true in [0.38, 0.60, 0.95]:
        rows = []
        for boxes in [1, 2]:
            for N in [16, 32, 64]:
                players_total = N + boxes
                entry = {"boxes": boxes, "N": N, "T": {}}
                for T in [120, 200]:
                    k_eff = (boxes * gens_1box[T]) / (players_total * 1.08)
                    m = eval_mc(N, sigma_true, k_eff)
                    m["k_eff"] = round(k_eff, 1)
                    entry["T"][str(T)] = m
                rows.append(entry)
        out["tables"][str(sigma_true)] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "budget"], required=True)
    ap.add_argument("--cohort", type=int, default=32, choices=[16, 32, 64])
    ap.add_argument("--algos", default="")
    ap.add_argument("--T", default="10,20,30,45,60")
    ap.add_argument("--opt-T", type=float, default=30.0)
    ap.add_argument("--n-gpus", type=int, default=8)
    ap.add_argument("--replays", type=int, default=500)
    ap.add_argument("--startup-s", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    if args.mode == "budget":
        res = compute_gt64_model_budget_tables()
        for sig, rows in res["tables"].items():
            print(f"\n=== MODEL-BASED BUDGET (sigma_true={sig}pp, sigma_e=41.33pp, 8-GPU measured 64k MTP throughput) ===")
            for r in rows:
                t120 = r["T"]["120"]
                t200 = r["T"]["200"]
                print(
                    f"  {r['boxes']} box | N={r['N']:2d} | "
                    f"T=120m (K={t120['k_eff']:5.0f}): gap={t120['gap_pp']:.3f}pp w05={t120['p_w05']:.3f} best={t120['p_best']:.3f} | "
                    f"T=200m (K={t200['k_eff']:5.0f}): gap={t200['gap_pp']:.3f}pp w05={t200['p_w05']:.3f} best={t200['p_best']:.3f}"
                )
        if args.out_json:
            args.out_json.write_text(json.dumps(res, indent=2))
    else:
        t_list = [float(x) for x in args.T.split(",") if x.strip()]
        algos = [regret.AlgoConfig.parse(x.strip()) for x in args.algos.split(",") if x.strip()]
        res = run_real_cohort_replay(
            args.cohort,
            algos,
            t_list=t_list,
            n_gpus=args.n_gpus,
            replays=args.replays,
            startup_s=args.startup_s,
            workers=args.workers,
            seed=args.seed,
        )
        tkey = str(float(args.opt_T))
        print(
            f"=== REAL N={args.cohort} EMPIRICAL REPLAY ({res['n_tasks']} clean tasks, n_gpus={args.n_gpus}, "
            f"best={res['full_best'][:12]} {res['full_best_acc_pp']:.2f}%, {res['replays']} replays) at T={args.opt_T:.0f}m ==="
        )
        rows_t = [(name, by_t[tkey]) for name, by_t in res["algos"].items()]
        rows_t.sort(key=lambda x: (x[1]["emp_gap_pp"], -x[1]["p_emp_w05"]))
        for name, r in rows_t:
            print(
                f"  {name:58s} | EMP: gap={r['emp_gap_pp']:.3f}±{r['emp_gap_ci95']:.3f}pp "
                f"w05={r['p_emp_w05']:.3f}±{r['p_emp_w05_ci95']:.3f} best={r['p_emp_best']:.3f} | "
                f"WS: gap={r['ws_gap_pp']:.3f}pp w05={r['p_ws_w05']:.3f} reg={r['ws_regret']:.3f} | "
                f"gens={r['mean_gens']:.0f} pc={r['mean_pc']:.0f} kv={100*r['mean_peak_kv']:.1f}%"
            )
        if args.out_json:
            args.out_json.write_text(json.dumps(res, indent=2))
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
