"""Offline variance, concordance, and tail-latency analysis from saved ``rollouts.jsonl``.

Answers the core statistical optimization questions from real 8xB300 rollouts:
1. Paired SE, unpaired SE, paired correlation ``r``, and variance reduction ratio per model.
2. Exact fraction of tasks that are **all-pass** (every model passed), **all-fail**
   (every model failed/capped), and **discordant/informative**.
   (Note: post-hoc excluding all-pass/all-fail tasks is biased because it inflates
   ``Delta_i``; we report it as a diagnostic and instead use pre-round difficulty
   stratification for unbiased variance reduction.)
3. Empirical ``M x 1`` vs ``M/2 x 2`` SE comparison whenever ``k >= 2`` data exists,
   plus ``sqrt(M / M')`` SE projections at ``M = 512, 800, 1000, 1550, 2000, 2500``.
4. Token & latency tail breakdown (p50/p90/p95/p99/max latency, capped rollouts,
   and share of completion tokens from tasks with mean >30k tokens).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from ..types import CAP, NULL_MODEL, PASS
from .scoring import analyze_variance

PROJECTION_MS = (512, 800, 1000, 1550, 2000, 2500)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def analyze_rollouts_file(
    rollouts_path: Path,
    *,
    heavy_token_threshold: int = 30000,
) -> dict[str, Any]:
    """Load ``rollouts.jsonl`` and compute variance, concordance, and tail diagnostics."""
    rows: list[dict[str, Any]] = []
    with rollouts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return analyze_rollouts(rows, heavy_token_threshold=heavy_token_threshold)


def analyze_rollouts(
    rows: Sequence[dict[str, Any]],
    *,
    heavy_token_threshold: int = 30000,
) -> dict[str, Any]:
    """Compute statistical variance, all-pass/all-fail fractions, M x 1 vs M/2 x 2, and tail metrics."""
    if not rows:
        return {"error": "empty rollouts"}

    by_model: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    task_indices: set[int] = set()
    sample_indices: set[int] = set()
    for r in rows:
        m = str(r["model_id"])
        t = int(r["task_idx"])
        s = int(r["sample_idx"])
        by_model.setdefault(m, {})[(t, s)] = r
        task_indices.add(t)
        sample_indices.add(s)

    if NULL_MODEL not in by_model:
        return {"error": "rollouts missing 'null' king model"}

    all_models = [NULL_MODEL, *sorted(m for m in by_model if m != NULL_MODEL)]
    sorted_tasks = sorted(task_indices)
    sorted_samples = sorted(sample_indices)
    k = len(sorted_samples)

    # Restrict to tasks present for every model and every sample index.
    complete_tasks = [
        t
        for t in sorted_tasks
        if all((t, s) in by_model[m] for m in all_models for s in sorted_samples)
    ]
    m_tasks = len(complete_tasks)
    if m_tasks < 2:
        return {"error": f"need at least 2 complete paired tasks, found {m_tasks}"}

    # 1. All-pass / all-fail / discordant task fractions across all models
    all_pass_tasks = 0
    all_fail_tasks = 0
    discordant_tasks = 0
    for t in complete_tasks:
        codes_here = [str(by_model[m][(t, s)]["code"]) for m in all_models for s in sorted_samples]
        if all(c == PASS for c in codes_here):
            all_pass_tasks += 1
        elif all(c != PASS for c in codes_here):
            all_fail_tasks += 1
        else:
            discordant_tasks += 1

    # 2. Per-model paired SE, correlation, M x 1 vs M/2 x 2 (when k >= 2), and SE projections
    king_codes = [
        [str(by_model[NULL_MODEL][(t, s)]["code"]) for s in sorted_samples]
        for t in complete_tasks
    ]
    per_model: dict[str, Any] = {}
    for m in all_models[1:]:
        cand_codes = [
            [str(by_model[m][(t, s)]["code"]) for s in sorted_samples]
            for t in complete_tasks
        ]
        var = analyze_variance(king_codes, cand_codes, budget_rollouts_per_model=m_tasks * k)
        se_obs = var.get("se_paired")
        projections_by_m: dict[str, float] = {}
        if isinstance(se_obs, (int, float)) and math.isfinite(se_obs):
            for target_m in PROJECTION_MS:
                projections_by_m[f"M={target_m}"] = se_obs * math.sqrt(m_tasks / float(target_m))
        var["se_projections_at_observed_k"] = projections_by_m

        # Direct empirical M x 1 vs (M/2) x 2 comparison when k >= 2
        if k >= 2 and m_tasks >= 4:
            half_m = m_tasks // 2
            var_m_x_1 = analyze_variance(
                [[row[0]] for row in king_codes],
                [[row[0]] for row in cand_codes],
                budget_rollouts_per_model=m_tasks,
            )
            var_halfm_x_2 = analyze_variance(
                [row[:2] for row in king_codes[:half_m]],
                [row[:2] for row in cand_codes[:half_m]],
                budget_rollouts_per_model=half_m * 2,
            )
            var["empirical_mx1_vs_halfmx2"] = {
                "m_x_1": {
                    "n_tasks": m_tasks,
                    "k": 1,
                    "rollouts_per_model": m_tasks,
                    "se_paired": var_m_x_1["se_paired"],
                },
                "half_m_x_2": {
                    "n_tasks": half_m,
                    "k": 2,
                    "rollouts_per_model": half_m * 2,
                    "se_paired": var_halfm_x_2["se_paired"],
                },
                "mx1_se_advantage_ratio": (
                    var_halfm_x_2["se_paired"] / var_m_x_1["se_paired"]
                    if var_m_x_1["se_paired"] > 0
                    else None
                ),
            }
        per_model[m] = var

    # 3. Latency & token tail diagnostics
    latencies = sorted(float(r.get("latency_s", 0.0)) for r in rows)
    total_tokens = sum(int(r.get("completion_tokens", 0)) for r in rows)
    capped_count = sum(1 for r in rows if bool(r.get("cap_hit")) or str(r.get("code")) == CAP)

    tokens_by_task: dict[int, list[int]] = {}
    for r in rows:
        tokens_by_task.setdefault(int(r["task_idx"]), []).append(int(r.get("completion_tokens", 0)))
    heavy_tasks = [
        t for t, toks in tokens_by_task.items() if toks and (sum(toks) / len(toks)) > heavy_token_threshold
    ]
    heavy_tokens = sum(sum(tokens_by_task[t]) for t in heavy_tasks)

    return {
        "n_models": len(all_models),
        "n_complete_paired_tasks": m_tasks,
        "samples_per_task_k": k,
        "total_rollouts": len(rows),
        "concordance": {
            "all_pass_tasks": all_pass_tasks,
            "all_pass_fraction": all_pass_tasks / m_tasks,
            "all_fail_tasks": all_fail_tasks,
            "all_fail_fraction": all_fail_tasks / m_tasks,
            "discordant_tasks": discordant_tasks,
            "discordant_fraction": discordant_tasks / m_tasks,
            "unbiased_exclusion_note": (
                "Post-hoc dropping all-pass/all-fail tasks biases Delta_i upward; "
                "use pre-round difficulty stratification instead."
            ),
        },
        "per_model": per_model,
        "tail_diagnostics": {
            "latency_p50_s": _percentile(latencies, 50),
            "latency_p90_s": _percentile(latencies, 90),
            "latency_p95_s": _percentile(latencies, 95),
            "latency_p99_s": _percentile(latencies, 99),
            "latency_max_s": latencies[-1] if latencies else 0.0,
            "total_completion_tokens": total_tokens,
            "capped_rollouts": capped_count,
            "heavy_token_threshold": heavy_token_threshold,
            "heavy_tasks_count": len(heavy_tasks),
            "heavy_tasks_fraction": len(heavy_tasks) / max(1, len(tokens_by_task)),
            "heavy_tasks_token_share": (heavy_tokens / total_tokens) if total_tokens > 0 else 0.0,
        },
    }
