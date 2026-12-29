"""Per-task 1/k_t rarity credit scoring, always-crown-best promotion, exponential decay, and variance analysis.

Live scoring rule (within-round mean 1/k_t rarity, normalized to 1 per round):
- Valid tasks are the M paired tasks that were not symmetrically dropped.
- For each valid task t, s_j[t] = 1 if model j passed it (all samples 'P'), else 0, for
  j in {king, challengers}; k_t = sum_j s_j[t].
- r_j = sum_{t: k_t > 0} s_j[t] / k_t.
- Within-round baseline across evaluated challengers:
  when >= 2 challengers are evaluated, mean_pass = mean(pass_i) and mean_r = mean(r_i);
  when exactly 1 challenger is evaluated, fall back to king_pass and r_king.
- Raw score: raw_i = max(0, pass_i - mean_pass) * max(0, (r_i - mean_r) / M).
- Normalized credit: if sum(raw) > 0, c_i = raw_i / sum(raw) (so paying rounds sum to 1.0);
  otherwise c_i = 0.0. Every challenger with c_i > 0 earns c_i in the 6h decayed ledger.
- Promotion: the challenger with the highest delta_i > 0 is crowned (tie-break: higher
  r_i - r_king, then earlier commit_time, then hotkey). No z / SE gate.

Legacy (rounds before sync_0007) scoring rule:
- Per-task score for model ``i`` on task ``j``:
  ``score_ij = mean_{s=0..k-1} (1.0 if code_{ijs} == 'P' else 0.0)``
  (for k=1, P=1.0, F/C/E=0.0).
- Paired per-task difference: ``d_ij = score_ij - score_king_j``.
- Paired gain: ``Delta_i = mean_j(d_ij)``.
- Paired standard error: ``SE_i = std(d_ij, ddof=1) / sqrt(M)``.
- Winner: ``i* = argmax_i Delta_i`` with tie-break: earliest ``commit_time`` (asc),
  then ``hotkey`` (lexicographically asc).
- Convex credit: ``credit = max(0.0, Delta_{i*} - z * SE_{i*}) ** p``
  (defaults: ``z = 1.5``, ``p = 1.5``).
- Only ``i*`` receives credit; all other models receive ``0.0``.
- Promotion: if ``credit > 0``, ``i*`` is promoted to the new king.
- Exponential decay across rounds:
  ``S_hk = sum_r credit_r * 2 ** (-dt_hours / H)`` with ``H = 12.0`` hours.
- Weights: ``w_hk = S_hk / sum(S)``; if ``sum(S) <= 0``, 100% to burn UID 0.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..types import ERROR, FAIL, NULL_MODEL, PASS
from .config import ScoringConfig


class UngradableThresholdError(RuntimeError):
    """Raised when ungradable ('E') tasks exceed ``max_ungradable_fraction`` (default 0.5%)."""


@dataclass(frozen=True)
class CandidateMeta:
    """Minimal candidate metadata needed for scoring and tie-breaking."""

    model_id: str
    hotkey: str
    uid: int
    commit_time: float


@dataclass(frozen=True)
class ModelStats:
    """Paired evaluation statistics for one model (king or challenger)."""

    model_id: str
    hotkey: str
    uid: int
    commit_time: float
    n_tasks: int
    samples_per_task: int
    total_rollouts: int
    passes: int
    pass_rate: float
    delta: float
    se: float
    unpaired_se: float
    paired_corr_r: float | None
    z_score: float | None
    credit: float
    is_winner: bool
    rarity_score: float | None = None
    king_rarity_score: float | None = None
    rarity_diff: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "hotkey": self.hotkey,
            "uid": self.uid,
            "commit_time": self.commit_time,
            "n_tasks": self.n_tasks,
            "samples_per_task": self.samples_per_task,
            "total_rollouts": self.total_rollouts,
            "passes": self.passes,
            "pass_rate": self.pass_rate,
            "delta": self.delta,
            "se": self.se if math.isfinite(self.se) else None,
            "unpaired_se": self.unpaired_se if math.isfinite(self.unpaired_se) else None,
            "paired_corr_r": self.paired_corr_r,
            "z_score": self.z_score,
            "credit": self.credit,
            "is_winner": self.is_winner,
            "rarity_score": self.rarity_score,
            "king_rarity_score": self.king_rarity_score,
            "rarity_diff": self.rarity_diff,
        }


@dataclass(frozen=True)
class RoundScoreResult:
    """Complete scoring output for one synchronous round."""

    n_paired_tasks: int
    samples_per_task: int
    king_pass_rate: float
    king_stats: ModelStats
    models: tuple[ModelStats, ...]
    winner: ModelStats | None
    credit: float
    promoted: bool
    config: ScoringConfig
    symmetric_dropped_tasks: tuple[int, ...] = ()
    n_valid_tasks: int | None = None
    king_rarity_score: float | None = None
    mean_pass_rate: float | None = None
    mean_rarity_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_paired_tasks": self.n_paired_tasks,
            "samples_per_task": self.samples_per_task,
            "king_pass_rate": self.king_pass_rate,
            "king": self.king_stats.to_dict(),
            "models": [m.to_dict() for m in self.models],
            "winner": self.winner.to_dict() if self.winner is not None else None,
            "credit": self.credit,
            "promoted": self.promoted,
            "scoring_rule": "rarity_1_over_k_mean",
            "credit_rule": "raw_i = max(0, pass_i - mean_pass) * max(0, (r_i - mean_r) / M); c_i = raw_i / sum(raw) (solo challenger uses king baseline)",
            "promotion_rule": "crown highest delta_i > 0 (tie-break: higher r_i - r_king, then earlier commit_time)",
            "n_valid_tasks": self.n_valid_tasks,
            "king_rarity_score": self.king_rarity_score,
            "mean_pass_rate": self.mean_pass_rate,
            "mean_rarity_score": self.mean_rarity_score,
            "symmetric_dropped_count": len(self.symmetric_dropped_tasks),
            "symmetric_dropped_tasks": list(self.symmetric_dropped_tasks),
        }


@dataclass(frozen=True)
class CreditEntry:
    """Historical credit awarded to a hotkey in a completed round."""

    round_id: str
    hotkey: str
    uid: int
    credit: float
    awarded_at: float


@dataclass(frozen=True)
class WeightsResult:
    """Decayed scores, normalized subnet weights, and explicit drought burn telemetry."""

    now_ts: float
    half_life_hours: float
    drought_half_lives: float
    burn_credit_floor: float
    burn_uid: int
    decayed_scores: dict[str, float]  # hotkey -> decayed score S_hk
    weights_by_hotkey: dict[str, float]  # hotkey -> weight (or "burn" when burned)
    weights_by_uid: dict[int, float]  # uid -> weight (includes burn_uid=0 fallback)
    total_decayed_score: float
    is_burn_fallback: bool
    burn_reason: str = ""
    active_credits_count: int = 0
    expired_credits_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "now_ts": self.now_ts,
            "half_life_hours": self.half_life_hours,
            "drought_half_lives": self.drought_half_lives,
            "burn_credit_floor": self.burn_credit_floor,
            "burn_uid": self.burn_uid,
            "decayed_scores": dict(self.decayed_scores),
            "weights_by_hotkey": dict(self.weights_by_hotkey),
            "weights_by_uid": {str(k): v for k, v in sorted(self.weights_by_uid.items())},
            "total_decayed_score": self.total_decayed_score,
            "is_burn_fallback": self.is_burn_fallback,
            "burn_reason": self.burn_reason,
            "active_credits_count": self.active_credits_count,
            "expired_credits_count": self.expired_credits_count,
        }


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _sample_var(xs: Sequence[float], mean: float) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    return sum((x - mean) ** 2 for x in xs) / (n - 1)


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _task_scores_from_codes(
    codes_by_task: Sequence[Sequence[str]],
) -> tuple[list[float], int, int]:
    """Convert per-task sequences of outcome codes into per-task mean pass scores."""
    scores: list[float] = []
    passes = 0
    total = 0
    for task_codes in codes_by_task:
        if not task_codes:
            scores.append(0.0)
            continue
        p = sum(1 for c in task_codes if c == PASS)
        passes += p
        total += len(task_codes)
        scores.append(p / len(task_codes))
    return scores, passes, total


def apply_symmetric_drop(
    king_codes: Sequence[Sequence[str]],
    candidate_codes: Mapping[str, Sequence[Sequence[str]]],
    *,
    max_ungradable_fraction: float = 0.005,
) -> tuple[list[list[str]], dict[str, list[list[str]]], tuple[int, ...]]:
    """Port of ``gpu_worker`` symmetric drop rule for ungradable (``'E'``) tasks.

    Any task ``j`` where the king OR any challenger has code ``'E'`` in any sample
    is marked ungradable:
    - If ``len(dropped) / M <= max_ungradable_fraction`` (default 0.5%):
      symmetrically score task ``j`` as ``'F'`` for ALL models (king + challengers)
      so ungradable tasks never bias paired differences.
    - If ``len(dropped) / M > max_ungradable_fraction``:
      raise ``UngradableThresholdError`` (fail closed on widespread grader/infra fault).
    """
    m = len(king_codes)
    clean_king = [list(row) for row in king_codes]
    clean_cands = {mid: [list(row) for row in rows] for mid, rows in candidate_codes.items()}
    if m == 0:
        return clean_king, clean_cands, ()

    dropped: list[int] = []
    for j in range(m):
        has_e = ERROR in clean_king[j]
        if not has_e:
            for rows in clean_cands.values():
                if j < len(rows) and ERROR in rows[j]:
                    has_e = True
                    break
        if has_e:
            dropped.append(j)

    if dropped:
        frac = len(dropped) / m
        if frac > max_ungradable_fraction:
            raise UngradableThresholdError(
                f"ungradable tasks {len(dropped)}/{m} ({frac:.2%}) exceed max_ungradable_fraction ({max_ungradable_fraction:.2%})"
            )
        for j in dropped:
            clean_king[j] = [FAIL] * len(clean_king[j])
            for rows in clean_cands.values():
                if j < len(rows):
                    rows[j] = [FAIL] * len(rows[j])

    return clean_king, clean_cands, tuple(dropped)


def score_round(
    *,
    king_codes: Sequence[Sequence[str]],
    candidate_metas: Sequence[CandidateMeta],
    candidate_codes: Mapping[str, Sequence[Sequence[str]]],
    config: ScoringConfig = ScoringConfig(),
) -> RoundScoreResult:
    """Score all challengers against the king with the 1/k_t rarity credit rule and always-crown-best promotion.

    ``king_codes`` and each ``candidate_codes[model_id]`` are sequences of length ``M``
    (one element per paired task), where each element is a sequence of ``k`` outcome
    codes (``'P'``, ``'F'``, ``'C'``, ``'E'``).
    Applies the symmetric drop rule (<=0.5% ungradable tasks scored F for all models).
    """
    active_cand_codes = {
        meta.model_id: candidate_codes[meta.model_id]
        for meta in candidate_metas
        if meta.model_id in candidate_codes
    }
    clean_king, clean_cands, dropped_tasks = apply_symmetric_drop(
        king_codes,
        active_cand_codes,
        max_ungradable_fraction=config.max_ungradable_fraction,
    )

    m = len(clean_king)
    k = len(clean_king[0]) if m > 0 else 0
    king_scores, king_passes, king_total = _task_scores_from_codes(clean_king)
    king_mean = _mean(king_scores)
    king_var = _sample_var(king_scores, king_mean)
    king_se = math.sqrt(king_var / m) if m >= 2 else math.inf

    king_stats = ModelStats(
        model_id=NULL_MODEL,
        hotkey="king",
        uid=-1,
        commit_time=0.0,
        n_tasks=m,
        samples_per_task=k,
        total_rollouts=king_total,
        passes=king_passes,
        pass_rate=king_mean,
        delta=0.0,
        se=0.0,
        unpaired_se=king_se,
        paired_corr_r=1.0 if m >= 2 else None,
        z_score=None,
        credit=0.0,
        is_winner=False,
    )

    prelim: list[dict[str, Any]] = []
    for meta in candidate_metas:
        codes = clean_cands.get(meta.model_id)
        if codes is None:
            continue
        if len(codes) != m:
            raise ValueError(
                f"model {meta.model_id} has {len(codes)} tasks, expected {m} paired tasks"
            )
        cand_scores, cand_passes, cand_total = _task_scores_from_codes(codes)
        cand_mean = _mean(cand_scores)
        cand_var = _sample_var(cand_scores, cand_mean)

        diffs = [c - b for c, b in zip(cand_scores, king_scores)]
        delta = _mean(diffs)
        if m >= config.min_paired_tasks:
            diff_var = _sample_var(diffs, delta)
            se = math.sqrt(diff_var / m)
            unpaired_se = math.sqrt((cand_var + king_var) / m)
        else:
            se = math.inf
            unpaired_se = math.inf

        corr_r = _pearson_r(cand_scores, king_scores)
        z_score = (delta / se) if (math.isfinite(se) and se > 0.0) else (
            math.inf if (delta > 0.0 and se == 0.0) else None
        )
        prelim.append(
            {
                "meta": meta,
                "passes": cand_passes,
                "total": cand_total,
                "pass_rate": cand_mean,
                "delta": delta,
                "se": se,
                "unpaired_se": unpaired_se,
                "corr_r": corr_r,
                "z_score": z_score,
            }
        )

    if not prelim:
        return RoundScoreResult(
            n_paired_tasks=m,
            samples_per_task=k,
            king_pass_rate=king_mean,
            king_stats=king_stats,
            models=(),
            winner=None,
            credit=0.0,
            promoted=False,
            config=config,
            symmetric_dropped_tasks=dropped_tasks,
            n_valid_tasks=m - len(dropped_tasks),
            king_rarity_score=0.0,
        )

    # Per-task 1/k_t rarity scores over the valid (non-dropped) tasks.
    dropped_set = set(dropped_tasks)
    valid = [t for t in range(m) if t not in dropped_set]
    m_valid = len(valid)

    def _passed(row: Sequence[str]) -> int:
        return 1 if row and all(c == PASS for c in row) else 0

    king_pass = [_passed(clean_king[t]) for t in range(m)]
    cand_pass = {
        rec["meta"].model_id: [
            _passed(clean_cands[rec["meta"].model_id][t]) if t < len(clean_cands[rec["meta"].model_id]) else 0
            for t in range(m)
        ]
        for rec in prelim
    }
    rarity: dict[str, float] = {NULL_MODEL: 0.0, **{mid: 0.0 for mid in cand_pass}}
    for t in valid:
        k_t = king_pass[t] + sum(cp[t] for cp in cand_pass.values())
        if k_t <= 0:
            continue
        share = 1.0 / k_t
        if king_pass[t]:
            rarity[NULL_MODEL] += share
        for mid, cp in cand_pass.items():
            if cp[t]:
                rarity[mid] += share
    r_king = rarity[NULL_MODEL]
    for rec in prelim:
        r_i = rarity[rec["meta"].model_id]
        rec["rarity"] = r_i
        rec["rarity_diff"] = r_i - r_king

    # Within-round baseline across evaluated challengers (solo challenger falls back to king).
    if len(prelim) >= 2:
        baseline_pass = _mean([rec["pass_rate"] for rec in prelim])
        baseline_r = _mean([rec["rarity"] for rec in prelim])
    else:
        baseline_pass = king_mean
        baseline_r = r_king

    for rec in prelim:
        dr = (rec["rarity"] - baseline_r) / m_valid if m_valid > 0 else 0.0
        rec["dr"] = dr
        rec["raw_credit"] = max(0.0, rec["pass_rate"] - baseline_pass) * max(0.0, dr)

    raw_total = sum(rec["raw_credit"] for rec in prelim)
    for rec in prelim:
        rec["credit"] = (rec["raw_credit"] / raw_total) if raw_total > 0.0 else 0.0

    king_stats = dataclasses.replace(
        king_stats, rarity_score=r_king, king_rarity_score=r_king, rarity_diff=0.0
    )

    # Crown: highest delta_i among challengers with delta_i > 0; tie-break higher
    # r_i - r_king, then earlier commit_time, then hotkey.
    eligible = [rec for rec in prelim if rec["delta"] > 0.0]
    promoted = bool(eligible)
    if eligible:
        winner_rec = min(
            eligible,
            key=lambda rec: (-rec["delta"], -rec["rarity_diff"], rec["meta"].commit_time, rec["meta"].hotkey),
        )
    else:
        # Nobody beat the king: report the top challenger (not crowned) for telemetry.
        winner_rec = min(
            prelim,
            key=lambda rec: (-rec["delta"], -rec["rarity_diff"], rec["meta"].commit_time, rec["meta"].hotkey),
        )
    winner_id = winner_rec["meta"].model_id

    model_stats: list[ModelStats] = []
    winner_stats: ModelStats | None = None
    for rec in prelim:
        meta = rec["meta"]
        is_w = meta.model_id == winner_id
        ms = ModelStats(
            model_id=meta.model_id,
            hotkey=meta.hotkey,
            uid=meta.uid,
            commit_time=meta.commit_time,
            n_tasks=m,
            samples_per_task=k,
            total_rollouts=rec["total"],
            passes=rec["passes"],
            pass_rate=rec["pass_rate"],
            delta=rec["delta"],
            se=rec["se"],
            unpaired_se=rec["unpaired_se"],
            paired_corr_r=rec["corr_r"],
            z_score=rec["z_score"],
            credit=rec["credit"],
            is_winner=is_w and promoted,
            rarity_score=rec["rarity"],
            king_rarity_score=r_king,
            rarity_diff=rec["rarity_diff"],
        )
        model_stats.append(ms)
        if is_w:
            winner_stats = ms

    return RoundScoreResult(
        n_paired_tasks=m,
        samples_per_task=k,
        king_pass_rate=king_mean,
        king_stats=king_stats,
        models=tuple(model_stats),
        winner=winner_stats,
        credit=sum(rec["credit"] for rec in prelim),
        promoted=promoted,
        config=config,
        symmetric_dropped_tasks=dropped_tasks,
        n_valid_tasks=m_valid,
        king_rarity_score=r_king,
        mean_pass_rate=baseline_pass,
        mean_rarity_score=baseline_r,
    )


def compute_decayed_weights(
    credits: Sequence[CreditEntry],
    *,
    now_ts: float,
    half_life_hours: float = 6.0,
    drought_half_lives: float = 5.0,
    burn_credit_floor: float = 1e-9,
    burn_uid: int = 0,
    uid_by_hotkey: Mapping[str, int] | None = None,
) -> WeightsResult:
    """Compute exponentially decayed scores ``S_hk = sum_r credit_r * 2^(-dt_hours / H)``
    with explicit drought burn cutoff:
    (a) Ignore credit events older than ``drought_half_lives`` half-lives
        (``dt_hours > drought_half_lives * half_life_hours``).
    (b) Burn 100% to ``burn_uid`` (UID 0) when total decayed credit ``<= burn_credit_floor``.
    """
    if half_life_hours <= 0:
        raise ValueError("half_life_hours must be > 0")
    if drought_half_lives <= 0:
        raise ValueError("drought_half_lives must be > 0")
    if burn_credit_floor < 0:
        raise ValueError("burn_credit_floor must be >= 0")

    max_age_hours = drought_half_lives * half_life_hours
    scores: dict[str, float] = {}
    latest_uid: dict[str, int] = dict(uid_by_hotkey or {})
    positive_credits = 0
    active_count = 0
    expired_count = 0

    for entry in credits:
        if entry.credit <= 0.0:
            continue
        positive_credits += 1
        dt_hours = max(0.0, (now_ts - entry.awarded_at) / 3600.0)
        if dt_hours > max_age_hours:
            expired_count += 1
            continue
        active_count += 1
        decayed = entry.credit * (2.0 ** (-dt_hours / half_life_hours))
        scores[entry.hotkey] = scores.get(entry.hotkey, 0.0) + decayed
        if entry.hotkey not in latest_uid and entry.uid >= 0:
            latest_uid[entry.hotkey] = entry.uid

    total = sum(scores.values())
    if total <= burn_credit_floor:
        if positive_credits == 0:
            reason = "no_credits"
        elif active_count == 0 and expired_count > 0:
            reason = f"drought_cutoff_exceeded_{drought_half_lives:g}_half_lives"
        else:
            reason = f"total_decayed_credit_below_floor_{burn_credit_floor:g}"
        return WeightsResult(
            now_ts=now_ts,
            half_life_hours=half_life_hours,
            drought_half_lives=drought_half_lives,
            burn_credit_floor=burn_credit_floor,
            burn_uid=burn_uid,
            decayed_scores={},
            weights_by_hotkey={"burn": 1.0},
            weights_by_uid={burn_uid: 1.0},
            total_decayed_score=total,
            is_burn_fallback=True,
            burn_reason=reason,
            active_credits_count=active_count,
            expired_credits_count=expired_count,
        )

    weights_by_hotkey = {hk: val / total for hk, val in sorted(scores.items())}
    weights_by_uid: dict[int, float] = {}
    for hk, w in weights_by_hotkey.items():
        uid = latest_uid.get(hk, burn_uid)
        weights_by_uid[uid] = weights_by_uid.get(uid, 0.0) + w

    return WeightsResult(
        now_ts=now_ts,
        half_life_hours=half_life_hours,
        drought_half_lives=drought_half_lives,
        burn_credit_floor=burn_credit_floor,
        burn_uid=burn_uid,
        decayed_scores=dict(sorted(scores.items())),
        weights_by_hotkey=weights_by_hotkey,
        weights_by_uid=weights_by_uid,
        total_decayed_score=total,
        is_burn_fallback=False,
        burn_reason="",
        active_credits_count=active_count,
        expired_credits_count=expired_count,
    )


def analyze_variance(
    king_codes: Sequence[Sequence[str]],
    cand_codes: Sequence[Sequence[str]],
    *,
    budget_rollouts_per_model: int | None = None,
) -> dict[str, Any]:
    """Empirical variance decomposition for comparing ``k > 1`` rollouts per task
    versus more unique tasks ``M`` under a fixed rollout budget ``B = M * k``.

    For each task ``j`` with ``k`` samples, total paired difference variance decomposes into:
        Var(d_bar_j) = sigma_between^2 + sigma_within^2 / k
    so under a fixed budget ``B = M * k`` rollouts per model:
        Var(Delta_hat) = (sigma_between^2 + sigma_within^2 / k) / (B / k)
                       = (k * sigma_between^2 + sigma_within^2) / B.
    Whenever ``sigma_between^2 > 0``, ``k = 1`` (maximizing unique tasks ``M = B``)
    minimizes SE per rollout; when ``k > 1`` samples are observed, this function
    estimates both components directly from the data.
    """
    m = min(len(king_codes), len(cand_codes))
    if m < 2:
        return {"n_tasks": m, "error": "need at least 2 tasks"}
    k = min(len(king_codes[0]), len(cand_codes[0]))
    king_means = [sum(1.0 for c in row[:k] if c == PASS) / k for row in king_codes[:m]]
    cand_means = [sum(1.0 for c in row[:k] if c == PASS) / k for row in cand_codes[:m]]
    diffs = [c - b for c, b in zip(cand_means, king_means)]

    delta = _mean(diffs)
    var_task_diff = _sample_var(diffs, delta)
    se_paired = math.sqrt(var_task_diff / m)
    var_king = _sample_var(king_means, _mean(king_means))
    var_cand = _sample_var(cand_means, _mean(cand_means))
    se_unpaired = math.sqrt((var_king + var_cand) / m)
    corr_r = _pearson_r(cand_means, king_means)

    budget = budget_rollouts_per_model or (m * k)
    result: dict[str, Any] = {
        "n_tasks": m,
        "k_observed": k,
        "delta": delta,
        "se_paired": se_paired,
        "se_unpaired": se_unpaired,
        "variance_reduction_ratio": (se_unpaired / se_paired) ** 2 if se_paired > 0 else None,
        "paired_corr_r": corr_r,
    }

    if k >= 2:
        # Within-task variance of paired sample differences d_{j,s} = y_{j,s} - x_{j,s}
        within_vars: list[float] = []
        for j in range(m):
            sample_diffs = [
                (1.0 if cand_codes[j][s] == PASS else 0.0) - (1.0 if king_codes[j][s] == PASS else 0.0)
                for s in range(k)
            ]
            within_vars.append(_sample_var(sample_diffs, _mean(sample_diffs)))
        sigma_within_sq = _mean(within_vars)
        sigma_between_sq = max(0.0, var_task_diff - sigma_within_sq / k)
        projections: dict[str, dict[str, float]] = {}
        for k_proj in (1, 2, 4, 8):
            m_proj = max(2, budget // k_proj)
            se_proj = math.sqrt((sigma_between_sq + sigma_within_sq / k_proj) / m_proj)
            projections[f"k={k_proj}"] = {
                "m_tasks": float(m_proj),
                "k_samples": float(k_proj),
                "projected_se": se_proj,
            }
        result["sigma_between_sq"] = sigma_between_sq
        result["sigma_within_sq"] = sigma_within_sq
        result["budget_projections"] = projections
    return result

@dataclass(frozen=True)
class PooledDeltaEntry:
    """Evaluated challenger delta and paired SE from a completed round."""

    round_id: str
    hotkey: str
    uid: int
    delta: float
    se: float
    finished_at: float


@dataclass(frozen=True)
class PooledHotkeyStats:
    """Precision-weighted pooled delta statistics for one hotkey."""

    hotkey: str
    uid: int
    rounds: int
    mu: float
    se: float
    z: float
    raw_weight: float
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "rounds": self.rounds,
            "mu": self.mu,
            "se": self.se,
            "z": self.z,
            "raw_weight": self.raw_weight,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class PooledWeightsResult:
    """Pooled z^2 miner weights with rarity-ledger fallback and full telemetry."""

    now_ts: float
    half_life_hours: float
    drought_half_lives: float
    burn_credit_floor: float
    burn_uid: int
    weights_rule: str
    fallback_used: bool
    decayed_scores: dict[str, float]
    weights_by_hotkey: dict[str, float]
    weights_by_uid: dict[int, float]
    pooled_by_hotkey: dict[str, PooledHotkeyStats]
    ledger_weights_by_hotkey: dict[str, float]
    ledger_weights_by_uid: dict[int, float]
    total_decayed_score: float
    is_burn_fallback: bool
    burn_reason: str = ""
    active_credits_count: int = 0
    expired_credits_count: int = 0
    z_margin: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights_rule": self.weights_rule,
            "z_margin": self.z_margin,
            "fallback_used": self.fallback_used,
            "now_ts": self.now_ts,
            "half_life_hours": self.half_life_hours,
            "drought_half_lives": self.drought_half_lives,
            "burn_credit_floor": self.burn_credit_floor,
            "burn_uid": self.burn_uid,
            "decayed_scores": dict(self.decayed_scores),
            "weights_by_hotkey": dict(self.weights_by_hotkey),
            "weights_by_uid": {str(k): v for k, v in sorted(self.weights_by_uid.items())},
            "pooled_by_hotkey": {
                hk: st.to_dict() for hk, st in sorted(self.pooled_by_hotkey.items())
            },
            "ledger_weights_by_hotkey": dict(self.ledger_weights_by_hotkey),
            "ledger_weights_by_uid": {
                str(k): v for k, v in sorted(self.ledger_weights_by_uid.items())
            },
            "total_decayed_score": self.total_decayed_score,
            "is_burn_fallback": self.is_burn_fallback,
            "burn_reason": self.burn_reason,
            "active_credits_count": self.active_credits_count,
            "expired_credits_count": self.expired_credits_count,
        }


def compute_pooled_z2_weights(
    deltas: Sequence[PooledDeltaEntry],
    credits: Sequence[CreditEntry],
    *,
    now_ts: float,
    half_life_hours: float = 6.0,
    drought_half_lives: float = 5.0,
    burn_credit_floor: float = 1e-9,
    burn_uid: int = 0,
    uid_by_hotkey: Mapping[str, int] | None = None,
    z_margin: float = 1.0,
) -> PooledWeightsResult:
    """Compute miner weights from precision-weighted pooled paired deltas across rounds.

    For each hotkey i over evaluated challenger rounds within drought_half_lives:
      w_ir = 0.5^((now_ts - finished_at_r) / half_life_hours) / se_ir^2
      mu_i = sum(w_ir * delta_ir) / sum(w_ir)
      SE_i = 1 / sqrt(sum(w_ir))
      z_i  = mu_i / SE_i
      weight_i proportional to max(0, z_i - z_margin)^2, normalized to sum to 1.0.

    Default z_margin = 1.0 (weights_rule = "pooled_z_minus1_sq").
    If no hotkey has z_i > z_margin, falls back to the 6h decayed rarity-credit ledger
    (compute_decayed_weights) so miners are always paid when credit exists.
    """
    if half_life_hours <= 0:
        raise ValueError("half_life_hours must be > 0")
    if drought_half_lives <= 0:
        raise ValueError("drought_half_lives must be > 0")
    if burn_credit_floor < 0:
        raise ValueError("burn_credit_floor must be >= 0")
    if z_margin < 0:
        raise ValueError("z_margin must be >= 0")

    if abs(z_margin - 1.0) < 1e-12:
        rule_name = "pooled_z_minus1_sq"
    elif z_margin == 0.0:
        rule_name = "pooled_z2"
    else:
        rule_name = f"pooled_z_minus{z_margin:g}_sq"

    ledger = compute_decayed_weights(
        credits,
        now_ts=now_ts,
        half_life_hours=half_life_hours,
        drought_half_lives=drought_half_lives,
        burn_credit_floor=burn_credit_floor,
        burn_uid=burn_uid,
        uid_by_hotkey=uid_by_hotkey,
    )

    max_age_hours = drought_half_lives * half_life_hours
    sum_w: dict[str, float] = {}
    sum_wd: dict[str, float] = {}
    rounds_count: dict[str, int] = {}
    latest_ts: dict[str, float] = {}
    latest_uid: dict[str, int] = dict(uid_by_hotkey or {})

    for entry in deltas:
        if not entry.hotkey or entry.hotkey == "king":
            continue
        if entry.delta is None or entry.se is None:
            continue
        if not (math.isfinite(entry.delta) and math.isfinite(entry.se)):
            continue
        if entry.se <= 0.0:
            continue
        dt_hours = max(0.0, (now_ts - entry.finished_at) / 3600.0)
        if dt_hours > max_age_hours:
            continue
        w = (2.0 ** (-dt_hours / half_life_hours)) / (entry.se * entry.se)
        hk = entry.hotkey
        sum_w[hk] = sum_w.get(hk, 0.0) + w
        sum_wd[hk] = sum_wd.get(hk, 0.0) + w * entry.delta
        rounds_count[hk] = rounds_count.get(hk, 0) + 1
        if hk not in (uid_by_hotkey or {}) and entry.uid >= 0:
            if hk not in latest_ts or entry.finished_at >= latest_ts[hk]:
                latest_ts[hk] = entry.finished_at
                latest_uid[hk] = entry.uid

    raw_by_hk: dict[str, float] = {}
    temp_stats: dict[str, tuple[int, int, float, float, float, float]] = {}
    for hk, sw in sorted(sum_w.items()):
        if sw <= 0.0:
            continue
        mu = sum_wd[hk] / sw
        se = 1.0 / math.sqrt(sw)
        z = mu / se
        raw = max(0.0, z - z_margin) ** 2
        uid = latest_uid.get(hk, burn_uid)
        temp_stats[hk] = (uid, rounds_count[hk], mu, se, z, raw)
        if raw > 0.0:
            raw_by_hk[hk] = raw

    total_raw = sum(raw_by_hk.values())
    if total_raw > 0.0:
        weights_by_hotkey = {hk: raw / total_raw for hk, raw in sorted(raw_by_hk.items())}
        weights_by_uid: dict[int, float] = {}
        for hk, w in weights_by_hotkey.items():
            uid = latest_uid.get(hk, burn_uid)
            weights_by_uid[uid] = weights_by_uid.get(uid, 0.0) + w
        pooled_by_hotkey = {
            hk: PooledHotkeyStats(
                hotkey=hk,
                uid=uid,
                rounds=n_rnd,
                mu=mu,
                se=se,
                z=z,
                raw_weight=raw,
                weight=weights_by_hotkey.get(hk, 0.0),
            )
            for hk, (uid, n_rnd, mu, se, z, raw) in sorted(temp_stats.items())
        }
        return PooledWeightsResult(
            now_ts=now_ts,
            half_life_hours=half_life_hours,
            drought_half_lives=drought_half_lives,
            burn_credit_floor=burn_credit_floor,
            burn_uid=burn_uid,
            weights_rule=rule_name,
            fallback_used=False,
            decayed_scores=dict(ledger.decayed_scores),
            weights_by_hotkey=weights_by_hotkey,
            weights_by_uid=weights_by_uid,
            pooled_by_hotkey=pooled_by_hotkey,
            ledger_weights_by_hotkey=dict(ledger.weights_by_hotkey),
            ledger_weights_by_uid=dict(ledger.weights_by_uid),
            total_decayed_score=ledger.total_decayed_score,
            is_burn_fallback=False,
            burn_reason="",
            active_credits_count=ledger.active_credits_count,
            expired_credits_count=ledger.expired_credits_count,
            z_margin=z_margin,
        )

    pooled_by_hotkey = {
        hk: PooledHotkeyStats(
            hotkey=hk,
            uid=uid,
            rounds=n_rnd,
            mu=mu,
            se=se,
            z=z,
            raw_weight=raw,
            weight=ledger.weights_by_hotkey.get(hk, 0.0),
        )
        for hk, (uid, n_rnd, mu, se, z, raw) in sorted(temp_stats.items())
    }
    return PooledWeightsResult(
        now_ts=now_ts,
        half_life_hours=half_life_hours,
        drought_half_lives=drought_half_lives,
        burn_credit_floor=burn_credit_floor,
        burn_uid=burn_uid,
        weights_rule=rule_name,
        fallback_used=True,
        decayed_scores=dict(ledger.decayed_scores),
        weights_by_hotkey=dict(ledger.weights_by_hotkey),
        weights_by_uid=dict(ledger.weights_by_uid),
        pooled_by_hotkey=pooled_by_hotkey,
        ledger_weights_by_hotkey=dict(ledger.weights_by_hotkey),
        ledger_weights_by_uid=dict(ledger.weights_by_uid),
        total_decayed_score=ledger.total_decayed_score,
        is_burn_fallback=ledger.is_burn_fallback,
        burn_reason=ledger.burn_reason,
        active_credits_count=ledger.active_credits_count,
        expired_credits_count=ledger.expired_credits_count,
        z_margin=z_margin,
    )

from .repeat_scoring import (  # noqa: E402
    HALF_CREDIT_SE as REPEAT_PAIR_HALF_CREDIT_SE,
    WEIGHTS_RULE as REPEAT_PAIR_WEIGHTS_RULE,
    WINDOW as REPEAT_PAIR_WINDOW,
    Result as RepeatPairResult,
    allocation as compute_repeat_pair_allocation,
    confirmed as repeat_pair_confirmed,
    distribute_units as repeat_pair_distribute_units,
)
