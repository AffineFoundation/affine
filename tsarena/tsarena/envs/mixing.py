"""Weighted multi-family mixing and common-task cohort normalization.

Scoring contract:
  1. For each family, compute the **common completed task set** across all
     eligible seats: tasks where every eligible seat has ``grade.status == "ok"``
     and ``grade.score is not None``. Tasks dropped due to ``infra_error`` on
     any seat are excluded from the common set so infra failures never bias
     any seat.
  2. Compute each seat's raw mean score on the family's common tasks.
  3. Normalize per-family raw means across the eligible seat cohort using the
     configured method:
       - ``"zscore"``: ``(x - mean) / std`` (0.0 if ``std < 1e-12``)
       - ``"rank"``: average-tie fractional rank mapped to ``[0.0, 1.0]``
       - ``"raw"``: unnormalized raw mean in ``[0.0, 1.0]``
  4. Combine normalized family scores via a weighted sum using normalized
     positive weights over families that have ``>= 1`` common task.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from .base import Grade

NormalizationMode = Literal["zscore", "rank", "raw"]


@dataclass(frozen=True)
class FamilyMixConfig:
    """Configuration for mixing multiple env families inside a single epoch."""

    weights: Mapping[str, float]
    tasks_per_family: Mapping[str, int]
    normalization: NormalizationMode = "zscore"

    def families(self) -> list[str]:
        return [f for f, n in self.tasks_per_family.items() if n > 0 and self.weights.get(f, 0.0) > 0.0]

    def total_tasks(self) -> int:
        return sum(int(self.tasks_per_family.get(f, 0)) for f in self.families())


@dataclass
class CohortScoreResult:
    """Aggregated multi-family cohort scoring output."""

    eligible_seats: list[str]
    composite_scores: dict[str, float]
    per_family_raw: dict[str, dict[str, float]]
    per_family_normalized: dict[str, dict[str, float]]
    common_tasks_by_family: dict[str, list[str]]
    dropped_tasks_by_family: dict[str, list[str]]
    normalization: NormalizationMode
    effective_weights: dict[str, float] = field(default_factory=dict)

    @property
    def has_scored_tasks(self) -> bool:
        return bool(self.effective_weights)

    def ranked_seats(self) -> list[tuple[str, float]]:
        queue_pos = {sid: idx for idx, sid in enumerate(self.eligible_seats)}
        return sorted(
            self.composite_scores.items(),
            key=lambda kv: (-kv[1], queue_pos.get(kv[0], len(queue_pos)), kv[0]),
        )


def _normalize_cohort(
    raw_by_seat: Mapping[str, float],
    mode: NormalizationMode,
) -> dict[str, float]:
    seats = list(raw_by_seat.keys())
    if not seats:
        return {}
    if mode == "raw":
        return {s: float(raw_by_seat[s]) for s in seats}
    if mode == "zscore":
        vals = [float(raw_by_seat[s]) for s in seats]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        if std < 1e-12:
            return {s: 0.0 for s in seats}
        return {s: (float(raw_by_seat[s]) - mean) / std for s in seats}
    if mode == "rank":
        n = len(seats)
        if n == 1:
            return {seats[0]: 1.0}
        # Average rank for ties, mapped to [0, 1] where 1.0 is highest raw score.
        ordered = sorted(seats, key=lambda s: (raw_by_seat[s], s))
        ranks: dict[str, float] = {}
        i = 0
        while i < n:
            j = i + 1
            while j < n and abs(raw_by_seat[ordered[j]] - raw_by_seat[ordered[i]]) < 1e-12:
                j += 1
            avg_rank = 0.5 * (i + (j - 1))
            norm_rank = avg_rank / (n - 1)
            for k in range(i, j):
                ranks[ordered[k]] = norm_rank
            i = j
        return ranks
    raise ValueError(f"Unknown normalization mode: {mode!r}")


def _is_valid_score(val: float | None) -> bool:
    return val is not None and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and 0.0 <= float(val) <= 1.0


def score_mixed_cohort(
    grades: Sequence[Grade],
    eligible_seats: Sequence[str],
    mix: FamilyMixConfig,
) -> CohortScoreResult:
    """Score ``eligible_seats`` on common completed tasks per family, then normalize & weight."""
    seats = list(dict.fromkeys(eligible_seats))
    if not seats:
        return CohortScoreResult(
            eligible_seats=[],
            composite_scores={},
            per_family_raw={},
            per_family_normalized={},
            common_tasks_by_family={},
            dropped_tasks_by_family={},
            normalization=mix.normalization,
            effective_weights={},
        )

    seat_set = set(seats)
    # Index grades by family -> task_id -> seat_id -> Grade
    by_family: dict[str, dict[str, dict[str, Grade]]] = {}
    for g in grades:
        if g.seat_id not in seat_set:
            continue
        by_family.setdefault(g.family, {}).setdefault(g.task_id, {})[g.seat_id] = g

    per_family_raw: dict[str, dict[str, float]] = {}
    per_family_norm: dict[str, dict[str, float]] = {}
    common_by_fam: dict[str, list[str]] = {}
    dropped_by_fam: dict[str, list[str]] = {}
    active_weights: dict[str, float] = {}

    for fam in sorted(mix.weights.keys()):
        w = float(mix.weights.get(fam, 0.0))
        if w <= 0.0:
            continue
        tasks_map = by_family.get(fam, {})
        common_tids: list[str] = []
        dropped_tids: list[str] = []
        for tid in sorted(tasks_map.keys()):
            seat_grades = tasks_map[tid]
            if all(
                s in seat_grades
                and seat_grades[s].status == "ok"
                and _is_valid_score(seat_grades[s].score)
                for s in seats
            ):
                common_tids.append(tid)
            else:
                dropped_tids.append(tid)

        common_by_fam[fam] = common_tids
        dropped_by_fam[fam] = dropped_tids

        if not common_tids:
            continue

        raw_scores: dict[str, float] = {}
        for s in seats:
            vals = [float(tasks_map[tid][s].score) for tid in common_tids]  # type: ignore[arg-type]
            raw_scores[s] = sum(vals) / len(vals)

        per_family_raw[fam] = raw_scores
        per_family_norm[fam] = _normalize_cohort(raw_scores, mix.normalization)
        active_weights[fam] = w

    weight_sum = sum(active_weights.values())
    effective_weights = (
        {fam: w / weight_sum for fam, w in active_weights.items()}
        if weight_sum > 0.0
        else {}
    )

    composite: dict[str, float] = {s: 0.0 for s in seats}
    for fam, norm_w in effective_weights.items():
        fam_scores = per_family_norm[fam]
        for s in seats:
            composite[s] += norm_w * fam_scores[s]

    return CohortScoreResult(
        eligible_seats=seats,
        composite_scores=composite,
        per_family_raw=per_family_raw,
        per_family_normalized=per_family_norm,
        common_tasks_by_family=common_by_fam,
        dropped_tasks_by_family=dropped_by_fam,
        normalization=mix.normalization,
        effective_weights=effective_weights,
    )
