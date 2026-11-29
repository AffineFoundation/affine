"""The king prior: the same king's earlier sealed null-M outcomes, pinned into a new round's draw at open.

With ``Params.king_pool_max`` > 0, crown scoring averages the king's fresh samples on a task with up to
``king_pool_max`` of its own earlier samples on the same task (``judging.pooled_king_rates``). This module only
counts. The controller chooses which earlier rounds may contribute (``eligible_prior_rounds``): settled rounds of
the same head version whose ticket params have the same ``Params.pool_identity_hash()`` (params_hash with the two
pool params at their defaults, so enabling or retuning the pool keeps the prior; any other change resets it), from
``king_pool_from_round`` on, newest first, at most ``LOOKBACK_ROUNDS`` back. Miners cannot touch any of it: the inputs are the king's own sealed null-M strings, and
the counts are pinned before any fresh sample of the new round exists.

Counting rule per gate task: PASS is a pass; FAIL and CAP are rollouts without a pass; ERROR and NOT_RUN are
skipped (no evidence). Sources are read newest first and a task stops taking rollouts at ``cap``; within one
source its sample strings are read in order. Anchors of the new draw always get 0/0.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

from .types import CAP, FAIL, PASS, Draw

LOOKBACK_ROUNDS = 24  # most recent closed rounds the controller looks at


def king_prior(
    draw_task_ids: Sequence[str],
    anchor_ids: Sequence[str],
    prior_results: Sequence[tuple[Draw, Sequence[str]]],
    cap: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(passes, rollouts) aligned with ``draw_task_ids``.

    ``prior_results`` is newest first: one (draw, null-M outcome strings) per earlier sealed lease, each string
    aligned with that draw's ``task_ids`` (anchors of an earlier draw included; their outcomes count like any task).
    """
    anchors = set(anchor_ids)
    wanted = {task for task in draw_task_ids if task not in anchors}
    passes = dict.fromkeys(wanted, 0)
    rollouts = dict.fromkeys(wanted, 0)
    if cap > 0:
        for draw, outcomes in prior_results:
            for index, task in enumerate(draw.task_ids):
                if task not in wanted:
                    continue
                for text in outcomes:
                    if rollouts[task] >= cap:
                        break
                    code = text[index] if index < len(text) else ""
                    if code == PASS:
                        passes[task] += 1
                        rollouts[task] += 1
                    elif code in (FAIL, CAP):
                        rollouts[task] += 1
    return (tuple(passes.get(task, 0) for task in draw_task_ids),
            tuple(rollouts.get(task, 0) for task in draw_task_ids))


def eligible_prior_rounds(rounds: Sequence, head_version_id: str, from_round: str) -> list:
    """Closed round records that may contribute, newest first, within the last ``LOOKBACK_ROUNDS`` closed rounds.

    A round qualifies here when it was settled (has a decision), ran on the same head version, and its id is at least
    ``from_round``. ``rounds`` is oldest first, as ``State.rounds``. The params check is per
    ticket: the controller compares ``Params.pool_identity_hash()``.
    """
    if not from_round:
        return []
    recent = list(rounds)[-LOOKBACK_ROUNDS:]
    return [record for record in reversed(recent)
            if record.decision is not None and record.head_version_id == head_version_id and record.round_id >= from_round]


def with_king_prior(draw: Draw, passes: Sequence[int], rollouts: Sequence[int]) -> Draw:
    """The draw with its king prior pinned. A prior with no rollout leaves the draw (and its digest) unchanged."""
    if not any(rollouts):
        return draw
    return dataclasses.replace(draw, king_prior_passes=tuple(passes), king_prior_rollouts=tuple(rollouts))
