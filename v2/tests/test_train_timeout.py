"""A batch that had the whole training time and was still training at its end is ``timed_out``: the miner's fault.

Charged, cannot win, not paid, and the turn is used. A try that an infrastructure failure ended before the end of the
training time is tried again; a batch the box gave less time is ``not_trained``. A round where every batch timed out
closes null with no null ledger folded anywhere.
"""
from __future__ import annotations

import json
import threading

import pytest

from sn120_v2 import layout
from sn120_v2.canonical import canonical_json
from sn120_v2.errors import InfraError
from sn120_v2.public import round_text
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.state import NULL, load
from sn120_v2.types import (
    LOST,
    NO_DECISION,
    NOT_TRAINED,
    OUT_OF_TIME,
    SCORED,
    TIMED_OUT,
    WINNER,
    EntryDecision,
    EntryResult,
)


class HourTrainer:
    """Wraps the sim trainer. ``slow`` hotkeys are still training when the training time ends.

    Every batch of the round waits for the others to start, so all start inside the training time; the slow ones
    wait for the fast ones to finish, then the clock moves past the end and the box stops them (as a kill does).
    ``crash`` hotkeys die on their own before the end.
    """

    def __init__(self, world: SimWorld, n: int) -> None:
        self.world, self.inner = world, world.trainer
        self.slow: set[str] = set()
        self.crash: dict[str, int] = {}  # hotkey -> tries that crash early; later tries are slow
        self.tries: dict[str, int] = {}
        self.start = threading.Barrier(n, timeout=20)
        self.lock, self.fast_left = threading.Condition(), n
        self.closed = 0

    def train(self, request):
        hotkey = request.entry.reg.hotkey
        with self.lock:
            self.tries[hotkey] = self.tries.get(hotkey, 0) + 1
            tries = self.tries[hotkey]
        if tries == 1:
            self.start.wait()
        if tries <= self.crash.get(hotkey, 0):
            raise InfraError("simulated crash before the end of the training time")
        if hotkey in self.slow or hotkey in self.crash:
            with self.lock:
                self.lock.wait_for(lambda: self.fast_left <= len(self.slow | set(self.crash)), timeout=20)
                self.world.now = max(self.world.now, self.world.controller.state.round.opened_at + request.params.train_time_budget_s + 10)
            raise InfraError("the training job ended with code -9 and no report")
        try:
            return self.inner.train(request)
        finally:
            with self.lock:
                self.fast_left -= 1
                self.lock.notify_all()

    def close(self) -> None:
        self.closed += 1


def hour_world(tmp_path, qualities, slow=(), crash=None, **changes) -> tuple[SimWorld, HourTrainer]:
    world = SimWorld(tmp_path, sim_params(**changes))
    for uid, quality in qualities.items():
        world.register(uid, quality)
    trainer = HourTrainer(world, len(qualities))
    trainer.slow = {f"hk{uid}" for uid in slow}
    trainer.crash = {f"hk{uid}": n for uid, n in (crash or {}).items()}
    world.runner.trainer = trainer
    return world, trainer


def statuses(record) -> dict[int, str]:
    return {entry.uid: entry.status for entry in record.decision.entries}


def test_every_batch_timed_out_closes_null_charged_unpaid_and_folds_no_ledger(tmp_path):
    world, _ = hour_world(tmp_path, {1: 0.4, 2: 0.4}, slow=(1, 2))
    head = world.controller.state.head.version_id
    snapshot = world.controller.state.snapshot_id
    record = world.round()
    assert record.outcome == NULL and statuses(record) == {1: TIMED_OUT, 2: TIMED_OUT}
    assert record.decision.winner is None and all(entry.charged for entry in record.decision.entries)
    assert all("whole training time" in entry.reason for entry in record.decision.entries)
    assert world.controller.state.head.version_id == head and world.controller.state.snapshot_id == snapshot
    state = world.controller.state
    assert {(uid, block) for uid, block in state.served_regs} >= {(1, 1001), (2, 1002)}
    assert not state.queue, "a timed-out seat used its turn: it does not go back to the front"
    report = json.loads(world.store.get(layout.round_file(record.round_id)))
    assert report["outcome"] == NULL and report["winner_uid"] is None and report["new_head_version_id"] is None
    assert {row["status"] for row in report["entries"]} == {TIMED_OUT}
    assert "timed out: 2 of 2 batches. They had the whole training time and did not finish." in round_text(report)
    # Replay gives the same state, and the controller keeps working on the next round.
    replayed = load(world.root / "journal.jsonl")
    assert replayed.served_regs == state.served_regs and replayed.queue == state.queue and replayed.head == state.head
    world.reopen()
    world.runner.trainer = world.trainer
    world.register(3, 0.0)
    assert world.round().outcome in (NULL, "applied")


def test_one_timed_out_and_the_others_scored(tmp_path):
    world, _ = hour_world(tmp_path, {1: 0.0, 2: 0.0, 3: 0.0}, slow=(2,))
    record = world.round()
    found = statuses(record)
    assert found[2] == TIMED_OUT and found[1] in (LOST, "null_update") and found[3] in (LOST, "null_update")
    assert record.outcome == NULL and record.decision.winner is None
    assert not world.controller.state.queue


def test_timed_out_beside_a_winner(tmp_path):
    world, _ = hour_world(tmp_path, {1: 0.6, 2: 0.6}, slow=(2,))
    record = world.round()
    assert statuses(record) == {1: WINNER, 2: TIMED_OUT}
    assert record.outcome == "applied" and record.decision.winner.uid == 1


def test_timed_out_is_not_an_infra_attempt_and_does_not_go_to_the_front(tmp_path):
    world, _ = hour_world(tmp_path, {1: 0.0, 2: 0.0}, slow=(1,))
    world.round()
    closed = [item for item in world.controller.journal.records if item.kind == "round_closed"][-1].data
    assert [1, 1001, "hk1"] in closed["served"]
    assert [1, 1001] not in closed["front"] and [1, 1001] not in closed["attempted"] and [1, 1001] not in closed["held"]


def test_a_crash_before_the_end_is_retried_and_a_retry_that_runs_out_is_not_trained(tmp_path):
    # Seat 1 crashes once before the end and then trains past it: the box took time from it, so not_trained.
    world, trainer = hour_world(tmp_path, {1: 0.0, 2: 0.0}, crash={1: 1})
    record = world.round()
    entry = next(e for e in record.decision.entries if e.uid == 1)
    assert entry.status == NOT_TRAINED and trainer.tries["hk1"] == 2
    assert (1, 1001) in world.controller.state.queue and world.controller.state.queue[(1, 1001)].front
    assert world.controller.state.queue[(1, 1001)].infra_attempts == 0


def test_a_crash_every_try_stays_no_decision(tmp_path):
    world, trainer = hour_world(tmp_path, {1: 0.0, 2: 0.0}, crash={1: 99})
    trainer.crash = {"hk1": 99}
    trainer.slow = set()
    # Every try crashes on its own, early: the third failure is training failed N times, as before.
    record = world.round()
    entry = next(e for e in record.decision.entries if e.uid == 1)
    assert entry.status == NO_DECISION and entry.reason.startswith("training failed 3 times")


def test_a_late_start_is_not_trained(tmp_path):
    # A pass that did not start at the lease gives no batch the whole time: running out is not_trained.
    world, _ = hour_world(tmp_path, {1: 0.0, 2: 0.0}, slow=(1,))
    real = world.runner.run

    def late(ticket):
        world.now += 1000
        return real(ticket)

    world.runner.run = late
    record = world.round()
    assert statuses(record)[1] == NOT_TRAINED


def test_timed_out_round_trips_and_is_charged():
    result = EntryResult(3, TIMED_OUT, reason="the batch had the whole training time")
    assert EntryResult.from_dict(json.loads(canonical_json(result.to_dict()))) == result
    assert not result.counted_for_seat
    decision = EntryDecision(3, 7, "hk", 9, "a" * 64, TIMED_OUT, reason="the batch had the whole training time")
    assert decision.charged
    assert EntryDecision.from_dict(json.loads(canonical_json(decision.to_dict()))) == decision
    with pytest.raises(Exception):
        EntryResult(3, TIMED_OUT)


def test_legacy_out_of_time_no_decision_keeps_its_seat_count():
    legacy = EntryResult(1, NO_DECISION, reason=f"{OUT_OF_TIME} (2400 s) and did not finish")
    assert legacy.counted_for_seat
    assert EntryResult.from_dict(json.loads(canonical_json(legacy.to_dict()))).counted_for_seat
    assert not EntryResult(1, NO_DECISION, reason="training failed 3 times: crash").counted_for_seat


def test_every_batch_timed_out_with_info_rotation_commits_the_opened_rotation_and_replays(tmp_path):
    from test_rotation_controller import rotated_world
    from sn120_v2.controller import stored_irt_snapshot
    from sn120_v2.journal import read_journal
    from sn120_v2.pool_runtime import PoolRuntime, replay_rotation

    world, pool = rotated_world(tmp_path, 20, rotation_rule="info", rotation_active_size=4, rotation_churn_frac=0.25)
    first = world.round()
    assert first is not None and first.outcome == NULL
    world.register(2, 0.0)
    trainer = HourTrainer(world, 1)
    trainer.slow = {"hk2"}
    world.runner.trainer = trainer
    snapshot = world.controller.state.snapshot_id
    record = world.round()
    assert record.outcome == NULL and statuses(record) == {2: TIMED_OUT}
    opened = world.controller._rotation
    close = read_journal(world.root / "journal.jsonl")[-1]
    assert close.kind == "round_closed" and "rotation_state_sha" not in close.data
    assert world.controller.state.rotation_state_sha == opened.digest() and pool.previous == opened
    assert world.controller.state.snapshot_id == snapshot, "no null ledger was folded into the task table"
    # The next open accepts the unscored previous rotation, live and from a fresh runtime alike.
    replayed = load(world.root / "journal.jsonl")
    fresh = PoolRuntime(world.store, world.params, replayed, root=tmp_path / "reserve", initial_ids=world.pool)
    expected, _ = fresh.open(f"r{replayed.round_seq + 1:06d}", stored_irt_snapshot(world.store, replayed), replayed)
    world.runner.trainer = world.trainer
    world.register(3, 0.0)
    third = world.round()
    assert third is not None and third.outcome in (NULL, "applied")
    assert third.rotation["state_sha"] == expected.digest()
    assert replay_rotation(world.store, third.round_id)["matches"]



def test_a_confirmation_round_with_a_timed_out_batch_beside_a_scored_one_confirms_as_before(tmp_path):
    """Pending-crown confirmation is unaffected: the re-test is scored and resolved; the timed-out seat is charged."""
    from test_merge_after_confirm import assert_replays, crown, merging

    world = merging(tmp_path)
    _, pending = crown(world, 1, 0.3)
    world.register(2, 0.0)
    world.register(3, 0.0)
    trainer = HourTrainer(world, 2)
    trainer.slow = {"hk2"}
    world.runner.trainer = trainer
    record = world.round()
    assert statuses(record)[2] == TIMED_OUT and statuses(record)[3] != TIMED_OUT
    assert record.confirmation is not None and record.confirmation.merged
    assert world.controller.state.head == pending.candidate.head and world.controller.state.pending_king is None
    assert (2, 1002) not in world.controller.state.queue
    assert_replays(world)


def test_a_confirmation_round_where_nothing_was_scored_keeps_the_existing_no_decision_path(tmp_path):
    """With no batch scored the box has no new-head null for the parent re-test, so the lease fails as it did before
    (as with every batch not_trained): the round is no_decision, the crown is re-armed, the seat goes back to the
    front uncounted. The runner (gpu/solo.py) writes no null without a scored entry; that rule is unchanged here."""
    from test_merge_after_confirm import assert_replays, crown, merging

    world = merging(tmp_path)
    crown(world, 1, 0.3)
    world.register(2, 0.0)
    trainer = HourTrainer(world, 1)
    trainer.slow = {"hk2"}
    world.runner.trainer = trainer
    record = world.round()
    assert record.outcome == "no_decision" and record.decision is None
    assert world.controller.state.pending_king is not None
    entry = world.controller.state.queue[(2, 1002)]
    assert entry.front and entry.infra_attempts == 0
    assert_replays(world)
