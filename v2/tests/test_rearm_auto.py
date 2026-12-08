"""Automatic re-arm after an infrastructure no_decision round: on (AUTO_REARM_MAX = 2), capped by state.REARM_MAX in total."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sn120_v2 import controller as controller_module
from sn120_v2 import layout
from sn120_v2.public import snapshot
from sn120_v2.publisher import check_pair, contract, render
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


def test_on_by_default_within_the_total_cap():
    assert controller_module.AUTO_REARM_MAX == 2 and REARM_MAX == 2


def test_off_the_crown_is_dropped_unpaid(tmp_path, monkeypatch):
    monkeypatch.setattr(controller_module, "AUTO_REARM_MAX", 0)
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


def test_an_operator_rearm_leaves_one_automatic_rearm(tmp_path, monkeypatch):
    """The total per crown is REARM_MAX, operator and automatic together; AUTO_REARM_MAX is not added on top."""
    world = merging(tmp_path)
    pending = crowned(world)

    def broken(ticket, deadline=0):
        raise InfraError("simulated parent failure")
    world.evaluator.score_parent = broken
    world.register(2, -1.0)
    scored = world.round()  # a no_decision confirmation in a round that had a result: no automatic re-arm
    world.evaluator.__dict__.pop("score_parent", None)
    assert scored.outcome == "null" and world.controller.state.pending_king is None and rearms(world) == 0
    world.controller.rearm_confirmation(scored.round_id, "operator", world.clock())
    assert world.controller.state.pending_king == pending and rearms(world) == 1

    infra_round(world, 3)  # the one automatic re-arm left
    assert world.controller.state.pending_king == pending and rearms(world) == REARM_MAX
    assert [entry["reason"] for entry in world.controller.state.rearmed] == ["operator", controller_module.AUTO_REARM_REASON]
    last = infra_round(world, 4)  # the total cap holds although only one automatic re-arm was used
    assert last.parent.pending == pending and world.controller.state.pending_king is None and rearms(world) == REARM_MAX
    assert load(world.root / JOURNAL_FILE) == world.controller.state


def test_a_fault_of_the_rearm_does_not_break_the_close(tmp_path, monkeypatch):
    world = merging(tmp_path)
    crowned(world)

    def faulty(*args, **kwargs):
        raise RuntimeError("simulated re-arm fault")
    monkeypatch.setattr(world.controller, "_auto_rearm", faulty)
    record = infra_round(world, 2)
    state = world.controller.state
    assert state.round is None and state.rounds[-1].round_id == record.round_id and state.pending_king is None
    assert world.controller.last_error == "automatic re-arm failed: RuntimeError: simulated re-arm fault"
    assert load(world.root / JOURNAL_FILE) == state


def test_llms_txt_and_the_contract_state_the_retest_rule_with_the_cap(tmp_path):
    world = merging(tmp_path)
    crowned(world)
    mining, llms = render(snapshot(world.controller.state, world.params, world.clock()), "https://example.org")
    assert check_pair(mining, llms) == []
    text = " ".join(llms.decode().split())
    assert "never re-tested" not in text and "it is never re-tested" not in text
    assert (f"the crown is unpaid, re-armed and re-tested in a following round, up to {REARM_MAX} times in total per crown"
            in text)
    assert "is discarded and never touches the head" in text and "if the head moved it is discarded" in text
    assert "is undecided after its last allowed retry, is discarded unpaid" in text
    assert f"up to {REARM_MAX} times in total per crown; a re-armed crown shows as `pending` again" in text
    assert json.loads(mining)["contract"]["crown_confirmation"]["no_decision_retest_max"] == REARM_MAX
    off = sim_params(confirm_next_round=True)
    assert "no_decision_retest_max" not in contract(off, "https://example.org")["crown_confirmation"]
    page = (Path(__file__).resolve().parents[1] / "site" / "static" / "confirmations.html").read_text()
    assert f"up to {REARM_MAX} times in total" in page
