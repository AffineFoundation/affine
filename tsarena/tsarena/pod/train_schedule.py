"""DP-aware longest-job-first (DP-LPT) training scheduler.

Given per-seat work estimates (forward tokens across all stages, including
score_old), chooses a data-parallel GPU count k in 1..len(train_gpus) per seat
and packs jobs largest-first onto earliest-free GPUs to minimize makespan.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

DEFAULT_DP_EFF = 0.85
DEFAULT_OVERHEAD_S = 70.0
DEFAULT_TOKENS_PER_S = 10_000.0


def dp_speedup(k: int, dp_eff: float = DEFAULT_DP_EFF) -> float:
    """Effective data-parallel speedup on ``k`` GPUs with efficiency ``dp_eff`` per doubling."""
    if k <= 1:
        return 1.0
    return float(k) * (float(dp_eff) ** math.log2(k))


def estimate_job_seconds(
    tokens: float,
    k: int,
    *,
    dp_eff: float = DEFAULT_DP_EFF,
    overhead_s: float = DEFAULT_OVERHEAD_S,
    tokens_per_s: float = DEFAULT_TOKENS_PER_S,
) -> float:
    """Estimated wall seconds for one seat with ``tokens`` forward tokens on ``k`` GPUs."""
    if tokens <= 0:
        return 0.0
    compute_s = float(tokens) / max(1.0, float(tokens_per_s))
    return float(overhead_s) + compute_s / dp_speedup(k, dp_eff)


def simulate_schedule(
    jobs: Sequence[tuple[str, float]],
    gpu_counts: Sequence[int],
    train_gpus: Sequence[int],
    *,
    dp_eff: float = DEFAULT_DP_EFF,
    overhead_s: float = DEFAULT_OVERHEAD_S,
    tokens_per_s: float = DEFAULT_TOKENS_PER_S,
) -> tuple[float, list[dict[str, Any]]]:
    """Pack jobs onto earliest-free GPUs in descending estimated-duration order."""
    indexed = []
    for idx, ((seat, tokens), k) in enumerate(zip(jobs, gpu_counts)):
        est = estimate_job_seconds(
            tokens, k, dp_eff=dp_eff, overhead_s=overhead_s, tokens_per_s=tokens_per_s
        )
        indexed.append((est, -tokens, seat, idx, int(k), float(tokens)))
    # Longest estimated duration first; deterministic tie-break by tokens desc, seat name asc.
    indexed.sort(key=lambda item: (-item[0], item[1], item[2]))

    gpu_free: dict[int, float] = {int(g): 0.0 for g in train_gpus}
    plan: list[dict[str, Any]] = []
    for est, _, seat, _, k, tokens in indexed:
        chosen = sorted(gpu_free, key=lambda g: (gpu_free[g], g))[:k]
        start_t = max(gpu_free[g] for g in chosen) if chosen else 0.0
        end_t = start_t + est
        for g in chosen:
            gpu_free[g] = end_t
        plan.append(
            {
                "seat": seat,
                "tokens": int(tokens),
                "n_gpus": k,
                "gpus": sorted(chosen),
                "start": round(start_t, 2),
                "est": round(est, 2),
                "end": round(end_t, 2),
                "actual": None,
            }
        )
    makespan = max(gpu_free.values(), default=0.0)
    return makespan, plan


def plan_train_schedule(
    jobs: Sequence[tuple[str, float]],
    train_gpus: Sequence[int],
    *,
    mode: str = "dp-lpt",
    fixed_gpus_per_lora: int = 1,
    dp_eff: float = DEFAULT_DP_EFF,
    overhead_s: float = DEFAULT_OVERHEAD_S,
    tokens_per_s: float = DEFAULT_TOKENS_PER_S,
) -> dict[str, Any]:
    """Build either an ``lpt`` (fixed GPU count) or ``dp-lpt`` (makespan-minimizing DP) plan."""
    gpus = [int(g) for g in train_gpus]
    if not gpus:
        raise ValueError("train_gpus must be non-empty")
    if not jobs:
        return {"mode": mode, "makespan_est_s": 0.0, "dp_eff": dp_eff, "overhead_s": overhead_s, "seats": []}

    ordered_jobs = sorted(((str(s), float(t)) for s, t in jobs), key=lambda item: (-item[1], item[0]))
    max_k = len(gpus)

    if mode == "lpt":
        k = max(1, min(int(fixed_gpus_per_lora), max_k))
        counts = [k] * len(ordered_jobs)
        makespan, plan = simulate_schedule(
            ordered_jobs, counts, gpus, dp_eff=dp_eff, overhead_s=overhead_s, tokens_per_s=tokens_per_s
        )
        return {
            "mode": "lpt",
            "makespan_est_s": round(makespan, 2),
            "dp_eff": dp_eff,
            "overhead_s": overhead_s,
            "seats": plan,
        }

    if mode != "dp-lpt":
        raise ValueError(f"unknown train schedule mode: {mode!r}")

    counts = [1] * len(ordered_jobs)
    best_ms, best_plan = simulate_schedule(
        ordered_jobs, counts, gpus, dp_eff=dp_eff, overhead_s=overhead_s, tokens_per_s=tokens_per_s
    )

    # Greedily increase DP width on jobs whenever doing so strictly reduces makespan.
    while True:
        improved = False
        best_move = None
        for i in range(len(ordered_jobs)):
            cur_k = counts[i]
            if cur_k >= max_k:
                continue
            # Try +1 and also power-of-two jumps to avoid local minima on skewed batches.
            candidates = {cur_k + 1}
            p = 2
            while p <= max_k:
                if p > cur_k:
                    candidates.add(p)
                p *= 2
            for cand_k in sorted(candidates):
                trial = list(counts)
                trial[i] = cand_k
                ms, pl = simulate_schedule(
                    ordered_jobs, trial, gpus, dp_eff=dp_eff, overhead_s=overhead_s, tokens_per_s=tokens_per_s
                )
                if ms < best_ms - 1e-6:
                    best_ms = ms
                    best_plan = pl
                    best_move = (i, cand_k)
                    improved = True
        if not improved or best_move is None:
            break
        counts[best_move[0]] = best_move[1]

    return {
        "mode": "dp-lpt",
        "makespan_est_s": round(best_ms, 2),
        "dp_eff": dp_eff,
        "overhead_s": overhead_s,
        "seats": best_plan,
    }
