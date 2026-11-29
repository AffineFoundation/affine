"""Judging. Pure functions: a ticket and sealed results in, one decision out.

The box never picks the winner. The controller recomputes everything here
from the outcome strings, so the decision is a fixed function of the score
file and the pinned parameters.

Estimator. For each scored task t, d_t = (LoRA pass rate) - (mean null M
pass rate over its ``null_samples`` outcomes). Sample 0 uses the same seed
for null M and the LoRA; later null-M samples are king-only. With sampling
weights w_t:

    delta = sum(w_t * d_t) / sum(w_t)
    var   = n / (n - 1) * sum((w_t * (d_t - delta))^2) / sum(w_t)^2
    se    = sqrt(var),  z = delta / se

The variance uses the spread of the realised d_t, not a per-task variance
estimate. The tasks are independent draws, so their design-based spread
holds both task-sampling and rollout noise. Averaging k independent king
outcomes reduces the king part of that noise: conditional on the task and
sample-0 pairing, Var(d_t) = Var(lora_t) + Var(king_t)/k - 2Cov(lora_t,
king_t). The design-based se of the realised d_t / sqrt(n), with HT weights,
therefore remains correct with the averaged king. It has no
finite-population term, so it is slightly on the safe side. With equal
weights it is the paired standard error: sd(d) / sqrt(n).

King prior (``king_pool_max`` > 0, crown scoring only). The draw may pin,
at open and before any fresh sample exists, the same king's earlier sealed
null-M outcomes per gate task (same head version, same params apart from the pool settings; see
``sn120_v2.king_prior``): a_t passes in m_t rollouts. Crown scoring then
uses the pooled king rate (fresh passes_t + a_t) / (k + m_t) in d_t. The
prior is fixed before the round and independent of every fresh sample, so
it only lowers Var(king_t); the design-based se of the realised d_t above
stays valid. Everything else stays fresh-only: the reported null pass rate,
the cap-hit and cover checks, the anchor check, the field gate, IRT and
rotation updates, calibration across boxes and ``score_confirmation``.

Win rule. A LoRA is eligible when it was scored on every task, z is strictly
above the crown bar (``params.crown_bar``: ``z_crown`` when set, else ``z_bar``),
and its cap-hit rate is not above
max(cap_hit_floor, null cap-hit rate + cap_hit_margin). Only a rate strictly
greater than that limit is rejected. The eligible LoRA with the highest
delta wins. A tie goes to the earlier-queued entry. With no eligible LoRA,
M stays. The bar has no correction for the number of LoRAs in the round.

Early looks. The win rule runs only at the last look. At an earlier look a
LoRA can only be dropped, and only when it can no longer reach the bar:

* A look that has scored a share t of the draw gives z_t. The z this LoRA
  is heading for at the end of the eval is estimated by z_t / sqrt(t), with
  standard error 1 / sqrt(t).
* Its upper confidence bound is (z_t + c_k) / sqrt(t). The LoRA is dropped
  when that bound is at or below ``z_bar``.
* c_k comes from an alpha-spending function. Look k may spend
  a_k = spent(t_k) - spent(t_(k-1)), with spent(t) = drop_alpha * ln(1 + (e - 1) * t)
  (Lan-DeMets, Pocock type), and c_k is the normal quantile of 1 - a_k.
  The a_k add up to less than ``drop_alpha``. So a LoRA whose true level is
  on the bar or above it is dropped early with a total chance below
  ``drop_alpha``, however many looks there are.

Dropping cannot create a winner, so the final test needs no correction.
"""

from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from statistics import NormalDist, median
from typing import Mapping, Sequence

from .anchors import anchor_positions, gate_draw, gate_outcomes
from .errors import ContractError, HeadMismatchError
from .params import Params
from .sampling import train_seed
from .types import (
    CAP,
    DUPLICATE,
    ERROR,
    LOST,
    NULL_UPDATE,
    NO_DECISION,
    NOT_RUN,
    NOT_SCORED,
    PASS,
    SCORED,
    SKIP,
    WINNER,
    BoxResult,
    Draw,
    KL_FIELDS,
    EntryDecision,
    EntryResult,
    RoundDecision,
    RoundTicket,
    Score,
    check_outcomes,
)

TIE_TOLERANCE = 1e-12

# The two production code identities that issued sample-0-only parent evidence.
# A pinned old identity, not the result's shape, authorizes historical replay and re-settlement.
LEGACY_PARENT_ONE_SAMPLE_CODE_DIGESTS = frozenset({
    "e1a7b6af03451847c349d7b4db459d15d6efec1e7316eacc234c9a384d7ce7fd",
    "ab2922c88558afd37e95938773a7e148e88c1a6ec543f96c1ce05483fd1b7941",
})


def legacy_parent_one_sample(params: Params, parent_samples: int) -> bool:
    return parent_samples == 1 and params.recipe.code_digest in LEGACY_PARENT_ONE_SAMPLE_CODE_DIGESTS


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


def scored_prefix(outcomes: Sequence[str]) -> int:
    """How many leading tasks were run. Every sample string must agree, and nothing may follow a gap."""
    lengths = set()
    for text in outcomes:
        run = len(text.rstrip(NOT_RUN))
        _need(NOT_RUN not in text[:run], "an outcome string has a scored task after a task that was not run")
        lengths.add(run)
    _need(len(lengths) == 1, "sample strings of one entry cover different numbers of tasks")
    return lengths.pop()


def pass_rates(outcomes: Sequence[str], n: int) -> list[float]:
    samples = len(outcomes)
    return [sum(text[t] == PASS for text in outcomes) / samples for t in range(n)]


def code_count(outcomes: Sequence[str], code: str, n: int) -> int:
    return sum(text[:n].count(code) for text in outcomes)


def code_share(outcomes: Sequence[str], code: str, n: int) -> float:
    return code_count(outcomes, code, n) / (n * len(outcomes))


def _as_written(value: float) -> Fraction:
    """A parameter as the decimal it was written as: 0.33 means exactly 33/100."""
    return Fraction(repr(value))


def cap_hit_ok(lora_caps: int, null_caps: int, rollouts: int, params: Params, null_rollouts: int | None = None) -> bool:
    """Exact test of: cap rate <= max(cap_hit_floor, null cap rate + cap_hit_margin).

    ``rollouts`` is the LoRA denominator. ``null_rollouts`` is the king's
    separate denominator when it has extra samples; None retains the old
    equal-sample-count call. Each side is divided by its own whole-number
    count, so doubling the king samples never doubles its cap rate.
    """
    null_rollouts = rollouts if null_rollouts is None else null_rollouts
    limit = max(_as_written(params.cap_hit_floor), Fraction(null_caps, null_rollouts) + _as_written(params.cap_hit_margin))
    return Fraction(lora_caps, rollouts) <= limit


def cover_ok(outcomes: Sequence[str], n: int, params: Params) -> bool:
    """True when enough rollouts resolved: the share without an infrastructure error is at least min_cover."""
    rollouts = n * len(outcomes)
    return Fraction(rollouts - code_count(outcomes, ERROR, n), rollouts) >= _as_written(params.min_cover)


def weighted_mean(weights: Sequence[float], values: Sequence[float]) -> float:
    return math.fsum(w * v for w, v in zip(weights, values)) / math.fsum(weights)


def estimate(weights: Sequence[float], diffs: Sequence[float]) -> tuple[float, float]:
    """(delta, se) of the weighted mean of paired differences. se is 0.0 when it cannot be estimated."""
    n = len(diffs)
    _need(n == len(weights) and n >= 1, "the estimator needs one weight per scored task")
    delta = weighted_mean(weights, diffs)
    if n < 2:
        return delta, 0.0
    total = math.fsum(weights)
    spread = math.fsum((w * (d - delta)) ** 2 for w, d in zip(weights, diffs))
    return delta, math.sqrt(n / (n - 1) * spread) / total


def score_confirmation(
    weights: Sequence[float],
    new_outcomes: Sequence[str],
    parent_outcomes: Sequence[str],
    *,
    z_bar: float = 0.0,
    crown_z: float | None = None,
) -> dict[str, float | int | bool | str]:
    """Fresh paired comparison of per-task means over matched new-head and parent samples.

    With a positive z bar, both the recorded crown-round z and this fresh z
    must be strictly above it. A zero bar retains the delta-only rule.
    """
    _need(new_outcomes and len(new_outcomes) == len(parent_outcomes),
          "confirmation needs the same nonzero number of new-head and parent sample strings")
    n = scored_prefix((*new_outcomes, *parent_outcomes))
    _need(n == len(weights) and all(len(text) == n for text in (*new_outcomes, *parent_outcomes)),
          "confirmation needs every new-head and parent sample over the same full fresh draw")
    new, old = pass_rates(new_outcomes, n), pass_rates(parent_outcomes, n)
    delta, se = estimate(weights, [a - b for a, b in zip(new, old)])
    z = delta / se if se > 0 else 0.0
    confirmed = delta > TIE_TOLERANCE and (z_bar == 0 or (se > 0 and z > z_bar))
    if z_bar > 0:
        confirmed = confirmed and crown_z is not None and crown_z > z_bar
    if confirmed:
        reason = "fresh paired sample-mean delta is positive"
    elif not delta > TIE_TOLERANCE:
        reason = f"fresh paired sample-mean delta {delta:.6g} does not exceed TIE_TOLERANCE {TIE_TOLERANCE:g}"
    elif z_bar > 0 and not (se > 0 and z > z_bar):
        reason = f"fresh paired z {z:.3f} is not above {z_bar:g}"
    elif z_bar > 0:
        reason = f"crown-round z {crown_z:.3f} is not above {z_bar:g}" if crown_z is not None else f"crown-round z is not recorded above {z_bar:g}"
    else:
        reason = "fresh paired sample-mean delta is positive"  # unreachable with the zero-bar predicate above
    return {
        "delta": delta, "se": se, "z": z,
        "new_pass_rate": weighted_mean(weights, new), "old_pass_rate": weighted_mean(weights, old),
        "n_tasks": n, "confirmed": confirmed, "reason": reason,
    }


def cap_limit(null_cap_rate: float, params: Params) -> float:
    return max(params.cap_hit_floor, null_cap_rate + params.cap_hit_margin)


def field_differences(own: Sequence[float], members: Sequence[Sequence[float]], n: int) -> list[float]:
    """Own pass rate minus the field median on each of its scored tasks.

    A member contributes only on tasks it ran. ``statistics.median`` averages
    the two middle values on an even count, including a 0/1 split (0.5).
    """
    return [own[t] - median([rates[t] for rates in members if t < len(rates)]) for t in range(n)]


def _with_field_gate(
    score: Score,
    weights: Sequence[float],
    members: Sequence[Sequence[float]],
    own_index: int,
    params: Params,
) -> Score:
    diffs = field_differences(members[own_index], members, score.n_tasks)
    delta, se = estimate(weights[:score.n_tasks], diffs)
    z = delta / se if se > 0 else 0.0
    reasons = list(score.reasons)
    if not z > params.z_field_bar:
        reasons.append(f"field z {z:.3f} is not above {params.z_field_bar:g}")
    return dataclasses.replace(
        score, field_delta=delta, field_se=se, field_z=z,
        eligible=score.eligible and z > params.z_field_bar, reasons=tuple(reasons),
    )


def king_prior_of(draw: Draw) -> tuple[Sequence[int], Sequence[int]] | None:
    """The draw's pinned king prior as (passes, rollouts) aligned with ``task_ids``; None without one."""
    return (draw.king_prior_passes, draw.king_prior_rollouts) if draw.has_king_prior else None


def pooled_king_rates(null_outcomes: Sequence[str], n: int,
                      king_prior: tuple[Sequence[int], Sequence[int]] | None) -> list[float]:
    """Per-task king rate: fresh passes pooled with the pinned prior, (passes + a_t) / (k + m_t)."""
    if king_prior is None:
        return pass_rates(null_outcomes, n)
    prior_passes, prior_rollouts = king_prior
    _need(len(prior_passes) >= n and len(prior_rollouts) >= n, "the king prior must cover every scored task")
    k = len(null_outcomes)
    return [(sum(text[t] == PASS for text in null_outcomes) + prior_passes[t]) / (k + prior_rollouts[t]) for t in range(n)]


def king_luck_z(weights: Sequence[float], null_outcomes: Sequence[str],
                king_prior: tuple[Sequence[int], Sequence[int]] | None) -> float | None:
    """Diagnostic: (fresh king mean - prior mean) / se over the scored tasks that have a prior.

    With p_t the prior rate, se = sqrt(sum w_t^2 p_t (1 - p_t) (1/k + 1/m_t)) / sum w_t. None without a prior
    task in the scored prefix; 0.0 when that se is 0 (the module's z convention).
    """
    if king_prior is None or not null_outcomes:
        return None
    n, k = scored_prefix(null_outcomes), len(null_outcomes)
    prior_passes, prior_rollouts = king_prior
    tasks = [t for t in range(n) if prior_rollouts[t] > 0]
    if not tasks:
        return None
    fresh = pass_rates(null_outcomes, n)
    w = [weights[t] for t in tasks]
    p = [prior_passes[t] / prior_rollouts[t] for t in tasks]
    diff = weighted_mean(w, [fresh[t] for t in tasks]) - weighted_mean(w, p)
    var = math.fsum(wt * wt * pt * (1.0 - pt) * (1.0 / k + 1.0 / prior_rollouts[t]) for wt, pt, t in zip(w, p, tasks))
    se = math.sqrt(var) / math.fsum(w)
    return diff / se if se > 0 else 0.0


def score_entry(
    weights: Sequence[float],
    null_outcomes: Sequence[str],
    lora_outcomes: Sequence[str],
    params: Params,
    n_total: int | None = None,
    king_prior: tuple[Sequence[int], Sequence[int]] | None = None,
) -> Score:
    """Score one LoRA against null M on the tasks the LoRA was run on.

    ``n_total`` is the size of the full draw. Leave it out to score a part
    of the draw at an early look: then the entry is never eligible.
    ``king_prior`` (passes, rollouts), aligned with ``weights``, pools the
    king's pinned earlier samples into its per-task rate for delta only.
    """
    n = scored_prefix(lora_outcomes)
    _need(n >= 1, "a scored entry needs at least one scored task")
    w = weights[:n]
    lora, null = pass_rates(lora_outcomes, n), pass_rates(null_outcomes, n)
    king = pooled_king_rates(null_outcomes, n, king_prior)
    delta, se = estimate(w, [a - b for a, b in zip(lora, king)])
    z = delta / se if se > 0 else 0.0
    cap_rate, null_cap_rate = code_share(lora_outcomes, CAP, n), code_share(null_outcomes, CAP, n)
    reasons = []
    if n_total is None or n < n_total:
        reasons.append(f"scored on {n} tasks, not on the full draw")
    if n < params.min_scored_tasks:
        reasons.append(f"scored on {n} tasks; the rule needs {params.min_scored_tasks}")
    if params.crown_gate == "argmax_symmetric":
        if not delta > TIE_TOLERANCE:
            reasons.append(f"delta {delta:.6g} does not beat the king by more than {TIE_TOLERANCE:g}")
        if params.crown_bar > 0 and not (se > 0 and z > params.crown_bar):
            reasons.append(f"z {z:.3f} is not above {params.crown_bar:g}")
    elif not z > params.z_bar:
        reasons.append(f"z {z:.3f} is not above {params.z_bar:g}")
    rollouts = n * len(lora_outcomes)
    if not cap_hit_ok(code_count(lora_outcomes, CAP, n), code_count(null_outcomes, CAP, n), rollouts, params, null_rollouts=n * len(null_outcomes)):
        reasons.append(f"cap-hit rate {cap_rate:.4f} is above {cap_limit(null_cap_rate, params):.4f}")
    return Score(
        n_tasks=n,
        delta=delta,
        se=se,
        z=z,
        pass_rate=weighted_mean(w, lora),
        null_pass_rate=weighted_mean(w, null),
        cap_rate=cap_rate,
        null_cap_rate=null_cap_rate,
        cover=1.0 - code_share(lora_outcomes, ERROR, n),
        eligible=not reasons,
        reasons=tuple(reasons),
        null_pooled_pass_rate=None if king_prior is None else weighted_mean(w, king),
    )


def with_anchor_check(score: Score, draw_anchor_positions: Sequence[int], null_outcomes: Sequence[str],
                      lora_outcomes: Sequence[str], params: Params) -> Score:
    """Add the paired anchor estimate and, on the argmax path, the one-sided easy-task veto.

    The estimator is ``estimate`` with weight 1.0 per anchor, over the anchors inside the entry's scored prefix of the
    full evaluation order. The veto removes eligibility only when at least ``anchor_min_scored`` anchors were scored,
    their se is positive and anchor z < -anchor_z_veto. Fewer scored anchors: not evaluated, never a veto (fail-open).
    """
    prefix = scored_prefix(lora_outcomes)
    positions = [index for index in draw_anchor_positions if index < prefix]
    k = len(positions)
    if k:
        entry = [sum(text[i] == PASS for text in lora_outcomes) / len(lora_outcomes) for i in positions]
        king = [sum(text[i] == PASS for text in null_outcomes) / len(null_outcomes) for i in positions]
        delta, se = estimate([1.0] * k, [a - b for a, b in zip(entry, king)])
        entry_pass, king_pass = math.fsum(entry) / k, math.fsum(king) / k
    else:
        delta = se = entry_pass = king_pass = 0.0
    z = delta / se if se > 0 else 0.0
    eligible, reasons = score.eligible, list(score.reasons)
    if k < params.anchor_min_scored:
        check = f"not evaluated: {k} anchors scored; the check needs {params.anchor_min_scored}"
    elif se > 0 and z < -params.anchor_z_veto:
        check = "vetoed"
        reasons.append(f"anchor z {z:.2f} is below -{params.anchor_z_veto:g} (easy-task regression)")
        eligible = False
    else:
        check = "passed"
    return dataclasses.replace(score, anchor_delta=delta, anchor_se=se, anchor_z=z, anchor_n_scored=k,
                               anchor_king_pass=king_pass, anchor_entry_pass=entry_pass, anchor_check=check,
                               eligible=eligible, reasons=tuple(reasons))


def spent_alpha(share: float, alpha: float) -> float:
    """Error that early drops may have spent once ``share`` of the draw is scored (Lan-DeMets, Pocock type)."""
    return alpha * math.log(1.0 + (math.e - 1.0) * share)


def drop_margin(look: int, n_total: int, params: Params) -> float:
    """c_k: how many standard errors the upper confidence bound sits above the estimate at early look k."""
    sizes = params.look_sizes(n_total)
    earlier = sizes[look - 1] / n_total if look else 0.0
    allowed = spent_alpha(sizes[look] / n_total, params.drop_alpha) - spent_alpha(earlier, params.drop_alpha)
    return NormalDist().inv_cdf(1.0 - allowed)


def upper_final_z(score: Score, look: int, n_total: int, params: Params) -> float:
    """Upper confidence bound on the z this LoRA is heading for at the end of the eval."""
    return (score.z + drop_margin(look, n_total, params)) / math.sqrt(score.n_tasks / n_total)


def drop_at_look(score: Score, look: int, n_total: int, params: Params) -> bool:
    """True when a LoRA can no longer reach the win bar. Argmax always scores the full shared prefix."""
    if params.crown_gate == "argmax_symmetric":
        return False
    sizes = params.look_sizes(n_total)
    if not 0 <= look < len(sizes) - 1 or score.n_tasks != sizes[look]:
        return False
    if score.n_tasks < params.min_scored_tasks or score.se <= 0:
        return False
    return upper_final_z(score, look, n_total, params) <= params.z_bar


def pick_winner(candidates: Sequence[tuple[int, Score]]) -> int | None:
    """Queue position of the eligible entry with the highest delta. A tie goes to the earlier queue position."""
    best: tuple[int, float] | None = None
    for queue_pos, score in sorted(candidates, key=lambda pair: pair[0]):
        if score.eligible and (best is None or score.delta > best[1] + TIE_TOLERANCE):
            best = (queue_pos, score.delta)
    return None if best is None else best[0]


def check_result(ticket: RoundTicket, result: BoxResult) -> None:
    """Fail closed unless the sealed result answers exactly this ticket and is well formed."""
    params, draw = ticket.params, ticket.draw
    n, samples = len(draw.task_ids), params.samples_per_task
    _need(
        (result.round_id, result.lease_id, result.box_id) == (ticket.round_id, ticket.lease_id, ticket.box_id),
        "the result names another round, lease or box",
    )
    if result.head_version_id != ticket.head.version_id:
        raise HeadMismatchError("the result was computed against another head than the ticket's")
    _need(result.ticket_digest == ticket.digest(), "the result does not answer this ticket")
    _need(result.image_digest in params.recipe.image_digests, "the worker image is not in the pinned set")
    _need(
        [e.queue_pos for e in result.entries] == [e.queue_pos for e in ticket.entries],
        "the result must report every ticket entry once, in queue order",
    )
    null_scored = 0
    if any(e.status == SCORED for e in result.entries):
        _need(len(result.null_outcomes) == params.null_samples, "null M needs null_samples_per_task outcome strings; one outcome string per sample when null")
        check_outcomes(result.null_outcomes, n, "null M")
        null_scored = scored_prefix(result.null_outcomes)
    if ticket.parent is None:
        _need(not result.parent_outcomes and not result.parent_error, "parent evidence arrived without a pinned parent slot")
    else:
        _need(params.confirm_next_round, "a parent slot requires confirm_next_round")
        _need(bool(result.parent_outcomes) != bool(result.parent_error),
              "a pinned parent needs either fresh sample results or an explicit parent-only failure")
        if ticket.parent.manifest is None:
            _need(not result.parent_outcomes and bool(result.parent_error),
                  "an unavailable parent manifest must produce parent-only no_decision evidence")
        if result.parent_outcomes:
            _need(ticket.parent.manifest is not None, "parent outcomes require the pinned parent manifest")
            parent_samples = len(result.parent_outcomes)
            _need(parent_samples == params.null_samples or legacy_parent_one_sample(params, parent_samples),
                  "the parent needs null_samples fresh samples, except under a pinned legacy code identity")
            check_outcomes(result.parent_outcomes, n, "parent")
            _need(scored_prefix(result.parent_outcomes) == n and len(result.null_outcomes) == params.null_samples
                  and scored_prefix(result.null_outcomes) == n,
                  "parent and new-head null must complete the same full fresh draw")
    _need(not draw.king_prior_rollouts or (params.king_pool_max > 0 and max(draw.king_prior_rollouts) <= params.king_pool_max),
          "a king prior needs king_pool_max and at most king_pool_max prior rollouts per task")
    look_sizes = params.look_sizes(n)
    for seat, entry in zip(ticket.entries, result.entries):
        what = f"entry {entry.queue_pos}"
        from .gpu.merged import assert_tested_result

        assert_tested_result(params, entry)
        _need(entry.kl_seq is None or params.kl_floor_on, f"{what}: KL present while min_kl_seq is off")
        if entry.status != SCORED:
            _need(not entry.outcomes and entry.eliminated_at_look is None, f"{what}: an unscored entry has no outcomes")
            continue
        lora = entry.lora
        _need(lora.head_version_id == ticket.head.version_id, f"{what}: LoRA was trained on another head")
        _need(lora.batch_sha256 == seat.batch.batch_sha256, f"{what}: LoRA was trained on another batch")
        _need(lora.recipe_id == params.recipe_id, f"{what}: LoRA was trained with another recipe")
        recipe = params.recipe.for_miner(seat.batch.train)
        _need(
            (lora.rank, lora.alpha, tuple(lora.target_modules)) == (recipe.rank, recipe.alpha, recipe.target_modules),
            f"{what}: LoRA rank, alpha or target modules differ from the recipe with the miner's values",
        )
        _need(lora.report.image_digest in params.recipe.image_digests, f"{what}: trainer image is not pinned")
        _need(math.isfinite(lora.report.loss), f"{what}: non-finite train loss")
        _need(lora.report.seed == train_seed(ticket.draw.round_seed, seat.batch.batch_sha256, params.train_seed_scope),
              f"{what}: training seed does not match the round's seed scope")
        _need(len(entry.outcomes) == samples, f"{what}: needs one outcome string per sample")
        check_outcomes(entry.outcomes, n, what)
        scored = scored_prefix(entry.outcomes)
        if entry.kl_seq is not None:
            _need(entry.kl_k <= min(params.kl_rollouts, scored), f"{what}: KL samples exceed the permitted scored rollouts")
        _need(scored <= null_scored, f"{what}: scored on more tasks than null M")
        look = entry.eliminated_at_look
        if look is None and result.stopped_at_limit:
            _need(scored == null_scored >= 1, f"{what}: at the time limit, a LoRA that was not dropped is scored on the tasks of null M")
            continue
        if look is None:
            _need(scored == n, f"{what}: not dropped, so it must be scored on every task")
            continue
        _need(params.crown_gate != "argmax_symmetric" and 0 <= look < len(look_sizes) - 1,
              f"{what}: argmax_symmetric has no early drops" if params.crown_gate == "argmax_symmetric"
              else f"{what}: can only be dropped at an early look")
        _need(scored == look_sizes[look], f"{what}: dropped at look {look} but scored on {scored} tasks")
        partial = score_entry(draw.weights, result.null_outcomes, entry.outcomes, params, king_prior=king_prior_of(draw))
        _need(drop_at_look(partial, look, n, params), f"{what}: the drop rule does not hold at look {look}")


def _entry_decision(seat, entry: EntryResult, status: str, reason: str, score: Score | None) -> EntryDecision:
    return EntryDecision(
        queue_pos=seat.queue_pos,
        uid=seat.reg.uid,
        hotkey=seat.reg.hotkey,
        registration_block=seat.reg.registration_block,
        batch_sha256=seat.batch.batch_sha256,
        status=status,
        reason=reason,
        lora_hash=entry.lora.lora_hash if entry.lora else "",
        score=score,
        eliminated_at_look=entry.eliminated_at_look,
        **{name: getattr(entry, name) for name in KL_FIELDS},
    )


def decide(
    leases: Sequence[tuple[RoundTicket, BoxResult]],
    duplicate_evidence: Sequence[EntryDecision] = (),
    duplicate_clusters: Sequence[dict] = (),
    gates: Mapping[int, str] | None = None,
) -> RoundDecision:
    """Settle a round from sealed results and replayable duplicate evidence.

    ``gates`` maps a queue position to a reason it cannot crown (computed by the controller, e.g. the
    anti-recitation check). Such a scored entry, like one above ``max_kl_tok``, stays a charged ``lost``.

    Null updates are terminal before duplicate keepers or scoring candidates are selected. Stage-B
    ``duplicate_evidence`` is an input, not a post-hoc rewrite, so a duplicate can never win.
    """
    _need(len(leases) >= 1, "a round needs at least one lease")
    first = leases[0][0]
    params, n = first.params, len(first.draw.task_ids)
    for ticket, result in leases:
        _need(
            (ticket.round_id, ticket.head.version_id, ticket.draw, ticket.params.params_hash)
            == (first.round_id, first.head.version_id, first.draw, params.params_hash),
            "every lease of a round shares one head, one draw and one parameter set",
        )
        check_result(ticket, result)

    # Everything below judges the gate draw only. Anchors are cut out of every outcome string here; they come back
    # only in ``with_anchor_check``. Without anchors the views are the sealed strings themselves.
    draw = gate_draw(first.draw)
    n = len(draw.task_ids)
    null_views = [gate_outcomes(first.draw, result.null_outcomes) for _, result in leases]
    null_rates, null_caps, problems = [], [], []
    for (ticket, result), null_view in zip(leases, null_views):
        if not any(e.status == SCORED for e in result.entries):
            continue
        run = scored_prefix(null_view)  # null M stops early only when every LoRA was dropped
        null_rates.append(weighted_mean(draw.weights[:run], pass_rates(null_view, run)))
        null_caps.append(code_share(null_view, CAP, run))
        if not cover_ok(null_view, run, params):
            cover = 1.0 - code_share(null_view, ERROR, run)
            problems.append(f"null M on {ticket.box_id}: only {cover:.3f} of rollouts resolved")
    if len(null_rates) > 1 and max(null_rates) - min(null_rates) > params.calibration_tol:
        problems.append("null-M pass rates differ between boxes by more than calibration_tol")
    # Diagnostic only: the first box that scored null M, against the pinned prior.
    luck = next((king_luck_z(draw.weights, null_view, king_prior_of(draw))
                 for (_, result), null_view in zip(leases, null_views)
                 if any(e.status == SCORED for e in result.entries)), None)

    rows: list[tuple[object, EntryResult, str, str, Score | None]] = []
    field_scores: list[tuple[int, Score, Sequence[str]]] = []
    seats = {seat.queue_pos: seat for ticket, _ in leases for seat in ticket.entries}
    _need(len(seats) == sum(len(ticket.entries) for ticket, _ in leases), "a queue position occurs twice")
    blocked = dict(gates or {})
    copies = {}
    for row in duplicate_evidence:
        seat = seats.get(row.queue_pos)
        _need(row.status == DUPLICATE, "duplicate evidence must use the duplicate terminal status")
        _need(row.queue_pos not in copies, "duplicate evidence names a queue position twice")
        _need(seat is not None and (row.uid, row.hotkey, row.registration_block, row.batch_sha256) ==
              (seat.reg.uid, seat.reg.hotkey, seat.reg.registration_block, seat.batch.batch_sha256),
              "duplicate evidence does not match its frozen seat")
        copies[row.queue_pos] = row
    anchor_inputs: dict[int, tuple[Sequence[str], Sequence[str]]] = {}
    for (ticket, result), null_view in zip(leases, null_views):
        for seat, entry in zip(ticket.entries, result.entries):
            if entry.status != SCORED:
                rows.append((seat, entry, entry.status, entry.reason, None))
                continue
            norm = entry.lora.report.step_norm
            if not math.isfinite(norm) or norm < params.min_step_norm:
                shown = "non-finite" if not math.isfinite(norm) else f"{norm:.6g}"
                rows.append((seat, entry, NULL_UPDATE,
                             f"stored update norm {shown} does not meet min_step_norm {params.min_step_norm:g}", None))
                continue
            if params.kl_floor_on:
                if entry.kl_seq is None:
                    enabled = "min_kl_seq" if params.min_kl_seq > 0 else "min_kl_tok" if params.min_kl_tok > 0 else "max_kl_tok"
                    rows.append((seat, entry, NO_DECISION,
                                 f"KL measurement is missing while {enabled} is enabled", None))
                    continue
                if params.min_kl_seq > 0 and entry.kl_seq < params.min_kl_seq:
                    rows.append((seat, entry, NULL_UPDATE,
                                 f"measured KL {entry.kl_seq:.3g} nats/seq is below min_kl_seq {params.min_kl_seq:g}", None))
                    continue
                if params.min_kl_tok > 0 and entry.kl_tok < params.min_kl_tok:
                    rows.append((seat, entry, NULL_UPDATE,
                                 f"measured KL {entry.kl_tok:.3g} nats/token is below min_kl_tok {params.min_kl_tok:g}", None))
                    continue
                if params.max_kl_tok > 0 and entry.kl_tok > params.max_kl_tok and seat.queue_pos not in blocked:
                    blocked[seat.queue_pos] = (f"behaviour KL {entry.kl_tok:.3g} nats/token is above "
                                               f"max_kl_tok {params.max_kl_tok:g}")
            if seat.queue_pos in copies:
                copy = copies[seat.queue_pos]
                rows.append((seat, entry, DUPLICATE, copy.reason, None))
                continue
            # At the round's time limit the box stops early. What it scored is then the whole test, by the same final rule.
            outcomes = gate_outcomes(first.draw, entry.outcomes)
            full = scored_prefix(null_view) if result.stopped_at_limit else n
            score = score_entry(draw.weights, null_view, outcomes, params, n_total=full, king_prior=king_prior_of(draw))
            first_look = params.look_sizes(n)[0]
            if params.anchor_n > 0:
                anchor_inputs[seat.queue_pos] = (result.null_outcomes, entry.outcomes)
            if problems:
                rows.append((seat, entry, NO_DECISION, problems[0], score))
            elif result.stopped_at_limit and full < first_look:
                rows.append((seat, entry, NOT_SCORED, f"the round's time limit ended the scoring after {full} tasks, before the first look of {first_look}", score))
            elif not cover_ok(outcomes, score.n_tasks, params):
                rows.append((seat, entry, NO_DECISION, f"only {score.cover:.3f} of this LoRA's rollouts resolved", score))
            else:
                rows.append((seat, entry, LOST, "", score))
                # A dropped entry helps set the field only on its scored tasks;
                # its final eligibility keeps the unchanged king/full-draw test.
                field_scores.append((seat.queue_pos, score, outcomes))

    candidates = [(position, score) for position, score, _ in field_scores]
    if params.crown_gate == "field_median" and field_scores:
        king_rates = [
            pass_rates(null_view, scored_prefix(null_view))
            for (ticket, result), null_view in zip(leases, null_views)
            if any(e.status == SCORED for e in result.entries)
        ]
        king_n = max(len(rates) for rates in king_rates)
        king = [math.fsum(rates[t] for rates in king_rates if t < len(rates)) /
                sum(t < len(rates) for rates in king_rates) for t in range(king_n)]
        members = [pass_rates(outcomes, score.n_tasks) for _, score, outcomes in field_scores] + [king]
        candidates = [
            (position, _with_field_gate(score, draw.weights, members, index, params))
            for index, (position, score, _) in enumerate(field_scores)
        ]
        gated = {position: score for position, score in candidates}
        rows = [(seat, entry, status, reason, gated[seat.queue_pos] if status == LOST else score)
                for seat, entry, status, reason, score in rows]

    if anchor_inputs:
        # The anchor check is a veto only: it can remove an entry's eligibility, never add it or change its delta.
        positions = anchor_positions(first.draw)
        anchored = {pos: with_anchor_check(score, positions, *anchor_inputs[pos], params)
                    for seat, _, _, _, score in rows if (pos := seat.queue_pos) in anchor_inputs and score is not None}
        candidates = [(position, anchored[position]) for position, _ in candidates]
        rows = [(seat, entry, status, reason, anchored.get(seat.queue_pos, score)) for seat, entry, status, reason, score in rows]

    winner = pick_winner([(position, score) for position, score in candidates if position not in blocked])
    entries = []
    for seat, entry, status, reason, score in sorted(rows, key=lambda row: row[0].queue_pos):
        if status == LOST and seat.queue_pos in blocked:
            reason = blocked[seat.queue_pos]
        elif status == LOST:
            status = WINNER if seat.queue_pos == winner else LOST
            reason = "" if status == WINNER else "; ".join(score.reasons) or "another LoRA had a higher delta"
        entries.append(_entry_decision(seat, entry, status, reason, score))

    if winner is not None and params.crown_gate == "argmax_symmetric":
        why = f"entry {winner} had the highest mean pass rate, above the king" + (f", with z above {params.crown_bar:g}" if params.crown_bar > 0 else "")
    elif winner is not None and params.crown_gate == "field_median":
        why = (f"entry {winner} beat M by more than {params.z_bar:g} SE and the field's "
               f"per-task median by more than {params.z_field_bar:g} SE")
    elif winner is not None:
        why = f"entry {winner} beat M by more than {params.z_bar:g} standard error"
    elif problems:
        why = "no decision: " + "; ".join(problems)
    elif not candidates:
        why = "no entry was scored"
    elif params.crown_gate == "argmax_symmetric":
        why = "king had the highest mean pass rate"
    else:
        why = f"null round: no LoRA beat M by more than {params.z_bar:g} standard error"
        if params.crown_gate == "field_median":
            why += f" and the field's per-task median by more than {params.z_field_bar:g} SE"
    return RoundDecision(
        round_id=first.round_id,
        head_version_id=first.head.version_id,
        winner_queue_pos=winner,
        entries=tuple(entries),
        n_tasks=n,
        null_pass_rate=math.fsum(null_rates) / len(null_rates) if null_rates else 0.0,
        null_cap_rate=math.fsum(null_caps) / len(null_caps) if null_caps else 0.0,
        reason=why,
        duplicate_clusters=tuple(duplicate_clusters),
        king_luck_z=luck,
    )


def duplicate_decision(head_version_id: str, round_id: str, entries: tuple[EntryDecision, ...], clusters=()) -> RoundDecision:
    """A duplicate-only close: copies are charged; any undersized survivors are uncharged ``no_decision`` rows."""
    return RoundDecision(round_id, head_version_id, None, entries, 0, 0.0, 0.0,
                         "no trainable entry remained after duplicate removal", tuple(clusters))
