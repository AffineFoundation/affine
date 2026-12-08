"""Operator re-arm: a deferred crown whose confirmation had no decision (infrastructure) is pending again, once per call.

The next round pins it and confirms it through the ordinary path. Nothing is paid or installed by the re-arm itself.
"""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from sn120_v2 import layout
from sn120_v2.cli import main as cli_main
from sn120_v2.errors import InfraError, JournalCorrupt, V2Error
from sn120_v2.journal import JOURNAL_FILE, JournalRecord, read_journal
from sn120_v2.payout import paid_set
from sn120_v2.public import confirmation_stats, winner_stats
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.state import CROWN_REARMED, REARM_MAX, apply, load, rearm_refusal

REASON = "infra outage in the confirming round"


def merging(tmp_path) -> SimWorld:
    return SimWorld(tmp_path, sim_params(confirm_next_round=True, merge_after_confirm=True))


def journal_bytes(world: SimWorld) -> bytes:
    return (world.root / JOURNAL_FILE).read_bytes()


def kinds(world: SimWorld) -> list[str]:
    return [record.kind for record in read_journal(world.root / JOURNAL_FILE)]


def break_parent(world: SimWorld) -> None:
    def broken(ticket, deadline=0):
        raise InfraError("simulated parent failure")
    world.evaluator.score_parent = broken


def heal_parent(world: SimWorld) -> None:
    world.evaluator.__dict__.pop("score_parent", None)


def no_decision_round(world: SimWorld, uid: int):
    """A confirming round whose parent slot fails (infrastructure); the round has no new winner."""
    break_parent(world)
    world.register(uid, -1.0)
    record = world.round()
    heal_parent(world)
    assert record.confirmation is not None and record.confirmation.reason.startswith("no_decision:")
    assert record.confirmation.n_tasks == 0 and not record.confirmation.confirmed
    assert world.controller.state.pending_king is None
    return record


def dropped_crown(tmp_path):
    """A deferred crown, then a confirming round that had no decision: the crown was dropped unscored."""
    world = merging(tmp_path)
    root = world.controller.state.head
    world.register(1, 0.3)
    first = world.round()
    pending = world.controller.state.pending_king
    assert first.outcome == "applied" and pending.deferred and world.controller.state.head == root
    second = no_decision_round(world, 2)
    assert world.controller.state.kings == [] and world.controller.state.head == root
    return world, first, second, pending


def rearm_record(state, round_id: str, pending_dict: dict, reason: str = REASON) -> JournalRecord:
    return JournalRecord(state.last_seq + 1, 0, 2_000_000, CROWN_REARMED,
                         {"confirmation_round_id": round_id, "pending": pending_dict, "reason": reason}, "")


# ---- the happy path ----


def test_rearm_then_the_next_round_confirms_merges_and_pays(tmp_path):
    world, first, second, pending = dropped_crown(tmp_path)
    root = world.controller.state.head
    assert rearm_refusal(world.controller.state, second.round_id) == ""
    queue, kings, heads, rounds = (dict(world.controller.state.queue), list(world.controller.state.kings),
                                   list(world.controller.state.heads), list(world.controller.state.rounds))
    served = set(world.controller.state.served_regs)

    got = world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
    state = world.controller.state
    assert got == pending and state.pending_king == pending
    assert (state.queue, state.kings, state.heads, state.rounds, state.served_regs) == (queue, kings, heads, rounds, served)
    assert state.rearmed == [{"at": state.rearmed[0]["at"], "confirmation_round_id": second.round_id,
                              "crown_round_id": first.round_id, "new_version_id": pending.new_version_id, "reason": REASON}]
    record = read_journal(world.root / JOURNAL_FILE)[-1]
    assert record.kind == CROWN_REARMED and set(record.data) == {"confirmation_round_id", "pending", "reason"}
    assert state.head == root
    row = confirmation_stats(state)["rows"][0]
    assert (row["round_id"], row["status"], row["confirmation_round_id"], row["paid"]) == (first.round_id, "pending_confirmation", None, False)
    shown = winner_stats(state, world.clock())["winners"][0]
    assert (shown["round_id"], shown["confirmed"], shown["head"]) == (first.round_id, None, None)

    world.register(3, -1.0)
    third = world.round()
    state = world.controller.state
    assert third.parent is not None and third.parent.pending == pending and third.parent.manifest == pending.candidate
    assert third.confirmation.confirmed and third.confirmation.merged and third.confirmation.n_tasks > 0
    assert state.head == pending.candidate.head and state.pending_king is None
    assert [(k.uid, k.round_id, k.head_version_id) for k in state.kings] == [(1, first.round_id, pending.new_version_id)]
    assert [k.round_id for k in paid_set(state.kings, state.null_rounds, world.params)] == [first.round_id]
    row = confirmation_stats(state)["rows"][0]
    assert (row["status"], row["confirmation_round_id"], row["paid"]) == ("paid", third.round_id, True)
    replayed = load(world.root / JOURNAL_FILE)
    assert replayed == state


def test_replay_of_a_rearm_is_identical_and_restarts_cleanly(tmp_path):
    world, first, second, pending = dropped_crown(tmp_path)
    world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
    replayed = load(world.root / JOURNAL_FILE)
    assert replayed == world.controller.state
    assert replayed.rearmed == world.controller.state.rearmed and replayed.pending_king == pending
    world.reopen()  # a restart journals a leader record; everything else is the same state
    assert dataclasses.replace(world.controller.state, last_seq=replayed.last_seq, leader=replayed.leader) == replayed
    world.register(3, -1.0)
    assert world.round().confirmation.merged


# ---- refusals ----


def test_refused_while_a_round_is_open(tmp_path):
    world, _, second, pending = dropped_crown(tmp_path)
    before = journal_bytes(world)
    state = world.controller.state
    state.round = second  # stands in for an open round
    try:
        assert "is open" in rearm_refusal(state, second.round_id)
        with pytest.raises(V2Error, match="is open"):
            world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
        with pytest.raises(JournalCorrupt, match="is open"):
            apply(copy.deepcopy(state), rearm_record(state, second.round_id, pending.to_dict()))
    finally:
        state.round = None
    assert journal_bytes(world) == before


def test_refused_while_a_crown_is_pending_and_twice_for_one_round(tmp_path):
    world, _, second, pending = dropped_crown(tmp_path)
    world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
    before = journal_bytes(world)
    with pytest.raises(V2Error, match="already awaits"):
        world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
    # Even with the slot free again, one no_decision round re-arms its crown once.
    state = copy.deepcopy(world.controller.state)
    state.pending_king = None
    assert "already re-armed after round" in rearm_refusal(state, second.round_id)
    with pytest.raises(JournalCorrupt, match="already re-armed"):
        apply(state, rearm_record(state, second.round_id, pending.to_dict()))
    assert journal_bytes(world) == before


def test_a_crown_is_rearmed_at_most_rearm_max_times(tmp_path):
    world, first, second, pending = dropped_crown(tmp_path)
    confirming = [second]
    for index in range(REARM_MAX):
        world.controller.rearm_confirmation(confirming[-1].round_id, REASON, world.clock())
        confirming.append(no_decision_round(world, 10 + index))
        assert confirming[-1].parent.pending == pending
    state = world.controller.state
    assert len(state.rearmed) == REARM_MAX
    assert f"re-armed {REARM_MAX} times" in rearm_refusal(state, confirming[-1].round_id)
    for record in confirming[:-1]:
        assert "already re-armed after round" in rearm_refusal(state, record.round_id)
    with pytest.raises(V2Error):
        world.controller.rearm_confirmation(confirming[-1].round_id, REASON, world.clock())


def test_refused_after_a_scored_failure(tmp_path):
    world = merging(tmp_path)
    world.register(1, 0.3)
    world.round()
    world.evaluator.candidate_quality = -0.5
    world.register(2, -1.0)
    second = world.round()
    assert second.confirmation.n_tasks > 0 and not second.confirmation.confirmed
    assert "not a no_decision" in rearm_refusal(world.controller.state, second.round_id)
    with pytest.raises(V2Error, match="not a no_decision"):
        world.controller.rearm_confirmation(second.round_id, REASON, world.clock())


def test_refused_after_a_failed_check(tmp_path):
    world, _, second, pending = dropped_crown(tmp_path)
    state = copy.deepcopy(world.controller.state)
    failed = dataclasses.replace(second.confirmation, reason="failed: anti-recitation")
    state.rounds[-1] = dataclasses.replace(state.rounds[-1], confirmation=failed)
    assert "not a no_decision" in rearm_refusal(state, second.round_id)
    with pytest.raises(JournalCorrupt, match="not a no_decision"):
        apply(state, rearm_record(state, second.round_id, pending.to_dict()))
    scored = copy.deepcopy(world.controller.state)
    scored.rounds[-1] = dataclasses.replace(scored.rounds[-1], confirmation=dataclasses.replace(second.confirmation, n_tasks=5))
    assert "not a no_decision" in rearm_refusal(scored, second.round_id)


def test_refused_after_a_confirmation_that_passed(tmp_path):
    world = merging(tmp_path)
    world.register(1, 0.3)
    world.round()
    world.register(2, -1.0)
    second = world.round()
    assert second.confirmation.merged
    assert "passed" in rearm_refusal(world.controller.state, second.round_id)
    with pytest.raises(V2Error, match="passed"):
        world.controller.rearm_confirmation(second.round_id, REASON, world.clock())


def test_refused_when_the_head_moved(tmp_path):
    world, _, second, _ = dropped_crown(tmp_path)
    world.register(3, 0.3)
    assert world.round().outcome == "applied"  # another crown
    world.register(4, -1.0)
    assert world.round().confirmation.merged  # the head moved
    assert "head moved" in rearm_refusal(world.controller.state, second.round_id)
    with pytest.raises(V2Error, match="head moved"):
        world.controller.rearm_confirmation(second.round_id, REASON, world.clock())


def test_refused_when_the_pending_differs_from_the_pinned_one(tmp_path):
    world, _, second, pending = dropped_crown(tmp_path)
    state = copy.deepcopy(world.controller.state)
    for other in (dataclasses.replace(pending, z=pending.z + 1.0), dataclasses.replace(pending, batch_sha256="0" * 64)):
        with pytest.raises(JournalCorrupt, match="not the crown its confirmation round pinned"):
            apply(copy.deepcopy(state), rearm_record(state, second.round_id, other.to_dict()))
    # A confirmation that names another crown than the one its round pinned is refused too.
    odd = copy.deepcopy(state)
    odd.rounds[-1] = dataclasses.replace(odd.rounds[-1], confirmation=dataclasses.replace(second.confirmation, pending_uid=99))
    assert "does not name the crown it pinned" in rearm_refusal(odd, second.round_id)
    with pytest.raises(JournalCorrupt, match="needs a reason"):
        apply(copy.deepcopy(state), rearm_record(state, second.round_id, pending.to_dict(), reason=" "))
    assert "not a closed round" in rearm_refusal(state, "r999999")


def test_refused_and_not_journaled_when_the_winner_batch_does_not_match(tmp_path):
    world, first, second, _ = dropped_crown(tmp_path)
    world.store.put(layout.winner_batch(first.round_id), b"tampered")
    before = journal_bytes(world)
    with pytest.raises(V2Error, match="does not match its batch sha256"):
        world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
    assert journal_bytes(world) == before and world.controller.state.pending_king is None
    world.store.delete(layout.winner_batch(first.round_id))
    with pytest.raises(V2Error, match="could not be read"):
        world.controller.rearm_confirmation(second.round_id, REASON, world.clock())
    assert journal_bytes(world) == before and CROWN_REARMED not in kinds(world)


# ---- the command ----


def cli(world: SimWorld, *args: str) -> int:
    return cli_main([args[0], "--state-dir", str(world.root), "--stack", "sn120_v2.sim:stack", *args[1:]])


def test_cli_dry_run_writes_nothing_then_the_command_rearms(tmp_path, capsys):
    world, first, second, pending = dropped_crown(tmp_path)
    before = journal_bytes(world)
    assert cli(world, "rearm-confirmation", "--round", second.round_id, "--reason", REASON, "--dry-run") == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown == {"dry_run": True, "confirmation_round_id": second.round_id, "accepted": True, "refusal": "",
                     "crown_round_id": first.round_id, "new_version_id": pending.new_version_id[:12],
                     "batch_sha256_check": "ok", "head_version_id": world.controller.state.head.version_id}
    assert journal_bytes(world) == before

    assert cli(world, "rearm-confirmation", "--round", first.round_id, "--reason", REASON, "--dry-run") == 0
    refused = json.loads(capsys.readouterr().out)
    assert refused["accepted"] is False and refused["refusal"]
    assert cli(world, "rearm-confirmation", "--round", first.round_id, "--reason", REASON) == 2
    assert journal_bytes(world) == before

    assert cli(world, "rearm-confirmation", "--round", second.round_id, "--reason", REASON) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is False and out["accepted"] and out["phase"] == "IDLE"
    assert out["pending_king"] == {"crown_round_id": first.round_id, "new_version_id": pending.new_version_id[:12],
                                   "parent_version_id": pending.parent_version_id[:12]}
    after = load(world.root / JOURNAL_FILE)
    assert after.pending_king == pending and len(after.rearmed) == 1
