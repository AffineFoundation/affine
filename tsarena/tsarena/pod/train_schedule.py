"""FLOPs-based training scheduler: parallel-lpt, serial-dp8, and hybrid (power-of-2 DP)."""

from __future__ import annotations

import math
from contextlib import suppress
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DP_EFF = 0.85
DEFAULT_DP_SLACK = 1.20
DEFAULT_OVERHEAD_S = 70.0
# Nominal single-GPU B300 effective FLOP/s (~1.15e14 FLOP/s for 9B model at ~6.4k train tok/s * 6 * 9e9).
DEFAULT_GPU_FLOPS = 1.15e14
# Fallback FLOPs per weighted token when tsarena.budget is not yet present (~2 * N_params for 9B = 1.8e10).
_FALLBACK_FLOPS_PER_WEIGHTED_TOKEN = 1.8e10


def seat_compute_size(
    seat_dir: Path,
    params: Any,
    base_dir: Path | str | None = None,
    *,
    tokenizer: Any = None,
    model_spec: Any = None,
) -> dict[str, float]:
    """Return ``{'flops': ..., 'weighted_tokens': ...}`` via real ``tsarena.budget.batch_flops``."""
    from tsarena import budget

    try:
        res = budget.batch_flops(
            seat_dir,
            params,
            base_dir if base_dir is not None else Path("model"),
            tokenizer=tokenizer,
            model_spec=model_spec,
        )
        return {
            "flops": float(res["flops"]),
            "weighted_tokens": float(res["weighted_tokens"]),
        }
    except FileNotFoundError:
        import json

        from tsarena.train_cap import estimate_batch_tokens

        meta = json.loads((Path(seat_dir) / "seat.json").read_bytes())
        raw = (Path(seat_dir) / "batch.json").read_bytes()
        score_tok, train_tok = estimate_batch_tokens(raw, meta["hotkey"], params, tokenizer=tokenizer)
        weighted_tokens = float(score_tok) + 3.0 * float(train_tok)
        return {
            "flops": weighted_tokens * _FALLBACK_FLOPS_PER_WEIGHTED_TOKEN,
            "weighted_tokens": weighted_tokens,
        }


def dp_speedup(k: int, dp_eff: float = DEFAULT_DP_EFF) -> float:
    if k <= 1:
        return 1.0
    return float(k) * (float(dp_eff) ** math.log2(k))


def estimate_flops_seconds(
    flops: float,
    k: int,
    *,
    dp_eff: float = DEFAULT_DP_EFF,
    overhead_s: float = DEFAULT_OVERHEAD_S,
    gpu_flops: float = DEFAULT_GPU_FLOPS,
) -> float:
    if flops <= 0:
        return 0.0
    return float(overhead_s) + (float(flops) / max(1.0, float(gpu_flops))) / dp_speedup(k, dp_eff)


def _power_of_two_widths(max_k: int) -> list[int]:
    out = []
    k = 1
    while k <= max_k:
        out.append(k)
        k *= 2
    return out


def simulate_flops_schedule(
    jobs: Sequence[dict[str, Any]],
    gpu_counts: Sequence[int],
    train_gpus: Sequence[int],
    *,
    dp_eff: float = DEFAULT_DP_EFF,
    overhead_s: float = DEFAULT_OVERHEAD_S,
    gpu_flops: float = DEFAULT_GPU_FLOPS,
) -> tuple[float, list[dict[str, Any]]]:
    """Pack jobs onto earliest-free GPUs in descending predicted-duration order."""
    indexed = []
    for job, k in zip(jobs, gpu_counts):
        flops = float(job["flops"])
        pred = estimate_flops_seconds(
            flops, int(k), dp_eff=dp_eff, overhead_s=overhead_s, gpu_flops=gpu_flops
        )
        indexed.append((pred, -flops, str(job["seat"]), int(k), flops, float(job.get("weighted_tokens", 0.0))))
    indexed.sort(key=lambda item: (-item[0], item[1], item[2]))

    gpu_free: dict[int, float] = {int(g): 0.0 for g in train_gpus}
    plan: list[dict[str, Any]] = []
    for pred, _, seat, k, flops, wtok in indexed:
        chosen = sorted(gpu_free, key=lambda g: (gpu_free[g], g))[:k]
        start_t = max(gpu_free[g] for g in chosen) if chosen else 0.0
        end_t = start_t + pred
        for g in chosen:
            gpu_free[g] = end_t
        plan.append(
            {
                "seat": seat,
                "flops": flops,
                "weighted_tokens": wtok,
                "n_gpus": k,
                "gpus": sorted(chosen),
                "start": round(start_t, 2),
                "predicted": round(pred, 2),
                "actual": None,
            }
        )
    return max(gpu_free.values(), default=0.0), plan


def plan_train_schedule(
    jobs: Sequence[dict[str, Any]],
    train_gpus: Sequence[int],
    *,
    mode: str = "hybrid",
    dp_slack: float = DEFAULT_DP_SLACK,
    dp_eff: float = DEFAULT_DP_EFF,
    overhead_s: float = DEFAULT_OVERHEAD_S,
    gpu_flops: float = DEFAULT_GPU_FLOPS,
) -> dict[str, Any]:
    """Build a training schedule in mode: ``parallel-lpt``, ``serial-dp8``, or ``hybrid``."""
    gpus = [int(g) for g in train_gpus]
    if not gpus:
        raise ValueError("train_gpus must be non-empty")
    ordered = sorted(
        (
            {
                "seat": str(j["seat"]),
                "flops": float(j["flops"]),
                "weighted_tokens": float(j.get("weighted_tokens", 0.0)),
            }
            for j in jobs
        ),
        key=lambda j: (-j["flops"], j["seat"]),
    )
    if not ordered:
        return {
            "mode": mode,
            "dp_slack": dp_slack,
            "dp_eff": dp_eff,
            "overhead_s": overhead_s,
            "makespan_est_s": 0.0,
            "total_flops": 0.0,
            "seats": [],
        }

    n_gpus = len(gpus)
    total_flops = sum(j["flops"] for j in ordered)

    if mode == "parallel-lpt":
        counts = [1] * len(ordered)
        ms, seats = simulate_flops_schedule(
            ordered, counts, gpus, dp_eff=dp_eff, overhead_s=overhead_s, gpu_flops=gpu_flops
        )
    elif mode == "serial-dp8":
        counts = [n_gpus] * len(ordered)
        ms, seats = simulate_flops_schedule(
            ordered, counts, gpus, dp_eff=dp_eff, overhead_s=overhead_s, gpu_flops=gpu_flops
        )
    elif mode == "hybrid":
        # Only batches whose FLOPs exceed (total_flops / n_gpus) * dp_slack are eligible for power-of-2 DP.
        threshold = (total_flops / n_gpus) * float(dp_slack)
        widths = _power_of_two_widths(n_gpus)
        eligible = [i for i, j in enumerate(ordered) if j["flops"] > threshold]
        counts = [1] * len(ordered)
        ms, seats = simulate_flops_schedule(
            ordered, counts, gpus, dp_eff=dp_eff, overhead_s=overhead_s, gpu_flops=gpu_flops
        )
        # Greedily choose power-of-2 DP width for eligible outlier batches minimizing predicted makespan.
        while eligible:
            improved = False
            best_move = None
            for i in eligible:
                for cand_k in widths:
                    if cand_k <= counts[i]:
                        continue
                    trial = list(counts)
                    trial[i] = cand_k
                    trial_ms, trial_seats = simulate_flops_schedule(
                        ordered, trial, gpus, dp_eff=dp_eff, overhead_s=overhead_s, gpu_flops=gpu_flops
                    )
                    if trial_ms < ms - 1e-6:
                        ms = trial_ms
                        seats = trial_seats
                        best_move = (i, cand_k)
                        improved = True
            if not improved or best_move is None:
                break
            counts[best_move[0]] = best_move[1]
    else:
        raise ValueError(f"unknown --train-schedule mode: {mode!r}")

    return {
        "mode": mode,
        "dp_slack": dp_slack,
        "dp_eff": dp_eff,
        "overhead_s": overhead_s,
        "makespan_est_s": round(ms, 2),
        "total_flops": total_flops,
        "seats": seats,
    }


def finalize_train_plan_metrics(
    plan: dict[str, Any],
    n_train_gpus: int,
    makespan_actual_s: float,
) -> dict[str, Any]:
    """Attach achieved FLOP/s per GPU and makespan vs ideal = total_flops / (n_gpus * achieved_single_gpu_flops)."""
    seats = plan.get("seats") or []
    total_flops = sum(float(e.get("flops") or 0.0) for e in seats)
    gpu_flops_sum: dict[int, float] = {}
    gpu_time_sum: dict[int, float] = {}
    single_gpu_rates: list[float] = []

    for e in seats:
        actual = e.get("actual")
        flops = float(e.get("flops") or 0.0)
        gpus = e.get("gpus") or []
        if not actual or actual <= 0 or flops <= 0 or not gpus:
            continue
        per_gpu_share = flops / len(gpus)
        for g in gpus:
            gpu_flops_sum[int(g)] = gpu_flops_sum.get(int(g), 0.0) + per_gpu_share
            gpu_time_sum[int(g)] = gpu_time_sum.get(int(g), 0.0) + float(actual)
        if len(gpus) == 1:
            single_gpu_rates.append(flops / float(actual))

    per_gpu_flops_s = {
        str(g): round(gpu_flops_sum[g] / gpu_time_sum[g], 1)
        for g in sorted(gpu_flops_sum)
        if gpu_time_sum.get(g, 0.0) > 0
    }
    if single_gpu_rates:
        achieved_single = sum(single_gpu_rates) / len(single_gpu_rates)
    elif per_gpu_flops_s:
        achieved_single = sum(per_gpu_flops_s.values()) / len(per_gpu_flops_s)
    else:
        achieved_single = 0.0

    ideal_s = (
        total_flops / (max(1, n_train_gpus) * achieved_single)
        if achieved_single > 0 and total_flops > 0
        else 0.0
    )
    ratio = (makespan_actual_s / ideal_s) if ideal_s > 0 else 0.0

    out = dict(plan)
    out.update(
        {
            "makespan_actual_s": round(float(makespan_actual_s), 2),
            "total_flops": total_flops,
            "per_gpu_flops_s": per_gpu_flops_s,
            "achieved_single_gpu_flops": round(achieved_single, 1),
            "ideal_makespan_s": round(ideal_s, 2),
            "makespan_vs_ideal": round(ratio, 3),
        }
    )
    return out
