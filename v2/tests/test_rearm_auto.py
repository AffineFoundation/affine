"""Automatic re-arm after an infrastructure no_decision round: off by default (AUTO_REARM_MAX = 0)."""

from __future__ import annotations

import pytest

from sn120_v2 import controller as controller_module
from sn120_v2 import layout
from sn120_v2.errors import InfraError
from sn120_v2.journal import JOURNAL_FILE, read_journal
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.state import CROWN_REARMED, REARM_MAX, load


def merging(tmp_path) -> SimWorld:
    return SimWorld(tmp_path, sim_params(confirm_next_round=True, merge_after_confirm=True))


def crowned(world: SimWorld):
    world.register(1, 0.3)
    assert world.round().outcome == "applied"
    return world.controller.state.pending_king


def infra_round(world: SimWorld, uid: int):
    """No training finished: the round and its confirmation are both an unscored no_decision."""
    world.now += world.params.apply_retry_s  # after a failed lease the next round waits this long
    world.register(uid, 0.0)
    world.trainer.fail_hotkeys = {f"hk{n}" for n in range(100)}  # every seat of the round, also those back at the front
    record = world.round()
    world.trainer.fail_hotkeys = set()
    assert record.outcome == "no_decision" and record.confirmation is not None
    assert record.confirmation.reason.startswith("no_decision:") and record.confirmation.n_tasks == 0
    return record


def rearms(world: SimWorld) -> int:
    return sum(record.kind == CROWN_REARMED for record in read_journal(world.root / JOURNAL_FILE))


def test_off_by_default_the_crown_expires_unpaid(tmp_path):
    assert controller_module.AUTO_REARM_MAX == 0
    world = merging(tmp_path)
    crowned(world)
    infra_round(world, 2)
    assert world.controller.state.pending_king is None and rearms(world) == 0


def test_enabled_rearms_up_to_the_cap_then_expires(tmp_path, monkeypatch):
    monkeypatch.setattr(controller_module, "AUTO_REARM_MAX", REARM_MAX)
    world = merging(tmp_path)
    pending = crowned(world)
    for count in range(1, REARM_MAX + 1):
        record = infra_round(world, 1 + count)
        state = world.controller.state
        assert record.parent.pending == pending and state.pending_king == pending and rearms(world) == count
        assert state.rearmed[-1]["confirmation_round_id"] == record.round_id
        assert state.rearmed[-1]["reason"] == controller_module.AUTO_REARM_REASON
    last = infra_round(world, 10)
    assert last.parent.pending == pending and world.controller.state.pending_king is None and rearms(world) == REARM_MAX
    assert load(world.root / JOURNAL_FILE) == world.controller.state


def test_enabled_then_a_healthy_round_confirms_merges_and_pays(tmp_path, monkeypatch):
    monkeypatch.setattr(controller_module, "AUTO_REARM_MAX", 1)
    world = merging(tmp_path)
    pending = crowned(world)
    infra_round(world, 2)
    assert world.controller.state.pending_king == pending
    world.now += world.params.apply_retry_s
    world.register(3, -1.0)
    third = world.round()
    state = world.controller.state
    assert third.confirmation.merged and state.head == pending.candidate.head
    assert [(k.uid, k.round_id) for k in state.kings] == [(1, pending.crown_round_id)]
    assert load(world.root / JOURNAL_FILE) == state


def test_enabled_never_for_a_scored_round_or_a_scored_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(controller_module, "AUTO_REARM_MAX", REARM_MAX)
    world = merging(tmp_path)
    crowned(world)

    def broken(ticket, deadline=0):
        raise InfraError("simulated parent failure")
    world.evaluator.score_parent = broken
    world.register(2, -1.0)
    record = world.round()  # the confirmation has no decision, but the round itself was scored
    assert record.outcome == "null" and record.confirmation.reason.startswith("no_decision:")
    assert world.controller.state.pending_king is None and rearms(world) == 0

    other = SimWorld(tmp_path / "other", sim_params(confirm_next_round=True, merge_after_confirm=True))
    crowned(other)
    other.evaluator.candidate_quality = -0.5
    other.register(2, -1.0)
    assert other.round().confirmation.n_tasks > 0
    assert other.controller.state.pending_king is None and rearms(other) == 0


def test_enabled_skipped_when_the_winner_batch_does_not_match(tmp_path, monkeypatch):
    monkeypatch.setattr(controller_module, "AUTO_REARM_MAX", REARM_MAX)
    world = merging(tmp_path)
    pending = crowned(world)
    world.store.put(layout.winner_batch(pending.crown_round_id), b"tampered")
    infra_round(world, 2)
    assert world.controller.state.pending_king is None and rearms(world) == 0
    assert "automatic re-arm skipped" in world.controller.last_error
