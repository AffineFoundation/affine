from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from sn120_v2.cli import changed_params
from sn120_v2.errors import JournalCorrupt, V2Error
from sn120_v2.journal import JOURNAL_FILE, JournalRecord, read_journal
from sn120_v2.params import Params
from sn120_v2.queue import cleanup_drops, select_round
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.state import ROUND_CLOSED, ROUND_OPENED, SEATS_DROPPED, State, apply, load
from sn120_v2.types import Verdict

PH = "p" * 64
MISSING = "no batch file at its turn"
NOT_VALID = "batch not valid at its turn"
REFUSED = "batch refused at its turn"
CLEAN_MISSING = "cleanup at the switch: no batch file"
CLEAN_NOT_VALID = "cleanup at the switch: batch not valid"


def bad(hotkey):
    return Verdict(hotkey, False, batch_sha256=f"{hotkey}-sha")


def drop_pick(build, queue, *, cap=3, missing=(), final=(), judged_valid=(), verdicts=None, freeze=None, **kw):
    kw.setdefault("refused", lambda key: False)
    return select_round(queue, verdicts if verdicts is not None else {}, freeze or (lambda reg: build.batch(reg)), cap,
                        drop_at_turn=True, missing=missing, final=final, judged_valid=judged_valid, params_hash=PH, **kw)


def test_walk_drops_only_definitive_missing_and_final_not_valid(build):
    queue = build.queue(*(build.seat(uid) for uid in range(1, 6)))
    verdicts = {"hk2": bad("hk2"), "hk3": bad("hk3"), "hk4": bad("hk4"), **build.verdicts("hk5")}
    picked = drop_pick(build, queue, missing={"hk1"}, final={"hk2", "hk3"}, judged_valid=None, verdicts=verdicts)
    assert [entry.reg.uid for entry in picked.entries] == [5]
    assert picked.dropped == (((1, 101), MISSING),)
    assert picked.skipped == ((2, 102), (3, 103), (4, 104)), "unreadable ledger and a transient verdict keep their places"


def test_walk_does_not_drop_a_pair_valid_under_these_params(build):
    queue = build.queue(build.seat(1), build.seat(2))
    picked = drop_pick(build, queue, final={"hk1", "hk2"}, judged_valid={("hk1-sha", PH)},
                       verdicts={"hk1": bad("hk1"), "hk2": bad("hk2")})
    assert picked.skipped == ((1, 101),) and picked.dropped == (((2, 102), NOT_VALID),)


def test_walk_and_cleanup_do_not_drop_a_sha_valid_under_other_params(build):
    queue = build.queue(build.seat(1), build.seat(2))
    other = "q" * 64
    verdicts = {"hk1": bad("hk1"), "hk2": bad("hk2")}
    picked = drop_pick(build, queue, final={"hk1", "hk2"}, judged_valid={("hk1-sha", other)}, verdicts=verdicts)
    assert picked.skipped == ((1, 101),) and picked.dropped == (((2, 102), NOT_VALID),)
    dropped = cleanup_drops(queue, verdicts, missing=set(), final={"hk1", "hk2"}, judged_valid={("hk1-sha", other)}, params_hash=PH)
    assert dropped == [((2, 102), CLEAN_NOT_VALID)]


def test_recipe_refusal_drops_but_infra_none_skips(build):
    queue = build.queue(build.seat(1), build.seat(2), build.seat(3))

    def freeze(reg):
        return None if reg.uid < 3 else build.batch(reg)

    picked = drop_pick(build, queue, freeze=freeze, verdicts=build.verdicts("hk1", "hk2", "hk3"),
                       refused=lambda key: key[0] == 1)
    assert picked.dropped == (((1, 101), REFUSED),)
    assert picked.skipped == ((2, 102),)
    assert [entry.reg.uid for entry in picked.entries] == [3]


def test_held_same_hotkey_and_carried_hotkey_are_passed_over_not_dropped(build):
    queue = build.queue(build.seat(1, held=True), build.seat(2, hotkey="same"), build.seat(3, hotkey="same"),
                        build.seat(4, hotkey="carried"), build.seat(5, leased=True), build.seat(6))
    picked = drop_pick(build, queue, missing={seat.reg.hotkey for seat in queue.values()}, skip_hotkeys={"carried"},
                       verdicts=build.verdicts("same"))
    assert [entry.reg.uid for entry in picked.entries] == [2]
    assert picked.dropped == (((6, 106), MISSING),) and picked.skipped == ()


def test_held_and_carried_invalid_seats_keep_their_place(build):
    queue = build.queue(build.seat(1, held=True), build.seat(2, hotkey="carried"), build.seat(3, leased=True))
    picked = drop_pick(build, queue, missing={"hk1", "carried"}, skip_hotkeys={"carried"})
    assert picked.dropped == () and picked.skipped == () and picked.entries == ()


def test_cap_preserves_later_seats_and_zone_order(build):
    queue = build.queue(build.seat(1), build.seat(2, demoted=True), build.seat(3, front=True), build.seat(4), build.seat(5))
    picked = drop_pick(build, queue, cap=2, missing={"hk3", "hk1"}, verdicts=build.verdicts("hk2", "hk4", "hk5"))
    assert picked.dropped == (((3, 103), MISSING), ((1, 101), MISSING))
    assert [entry.reg.uid for entry in picked.entries] == [4, 5]
    assert picked.skipped == ()


def test_cleanup_all_zones_no_age_cut_keeps_valid_unknown_and_leased(build):
    queue = build.queue(build.seat(1, registered_at=1), build.seat(2, demoted=True), build.seat(3, front=True),
                        build.seat(4, held=True), build.seat(5, leased=True), build.seat(6))
    verdicts = {"hk1": bad("hk1"), "hk2": bad("hk2"), "hk4": bad("hk4"), **build.verdicts("hk6")}
    dropped = cleanup_drops(queue, verdicts, missing={"hk3"}, final={"hk1", "hk2", "hk4"}, judged_valid=set(), params_hash=PH)
    assert dropped == [((3, 103), CLEAN_MISSING), ((1, 101), CLEAN_NOT_VALID), ((2, 102), CLEAN_NOT_VALID)]


def world(tmp_path: Path, **kw):
    return SimWorld(tmp_path, sim_params(n_min_start=1, batch_cap=2, **kw))


def drops_of(w):
    return [record for record in read_journal(w.root / JOURNAL_FILE) if record.kind == SEATS_DROPPED]


def test_controller_cleanup_once_walk_replay_and_no_journal_without_an_open(tmp_path):
    w = world(tmp_path)
    w.register(1, None)
    w.register(2, None)
    w.register(3, 0.0, valid=False)
    assert w.controller.open_round(w.clock(), "e") == []
    assert drops_of(w) == []
    w.register(4, 0.0)
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.round()
    assert [row["uid"] for row in w.controller.state.queue_dropped] == [1, 2, 3]
    assert w.controller.state.queue_cleanup_done
    assert w.controller.state.served_hotkeys == {"hk1", "hk2", "hk3", "hk4"}
    assert load(w.root / JOURNAL_FILE).queue == w.controller.state.queue
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=False), w.clock())
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.controller.open_round(w.clock(), "e")
    assert len(drops_of(w)) == 1, "the cleanup record does not repeat after off/on"


def test_zero_drop_cleanup_is_recorded_and_dropped_hotkey_cannot_reenter(tmp_path):
    w = world(tmp_path)
    w.register(1, 0.0)
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.round()
    assert drops_of(w)[0].data["keys"] == [] and drops_of(w)[0].data["cleanup"] is True
    from sn120_v2.types import Registration
    w.chain[1] = Registration(1, "hk1", 1001, w.now)
    w.sync()
    assert not any(seat.reg.hotkey == "hk1" for seat in w.controller.state.queue.values())
    w.register(2, None)
    assert any(seat.reg.uid == 2 for seat in w.controller.state.queue.values())


def test_walk_drop_journal_round_id_and_bounded_public_rows(tmp_path):
    w = world(tmp_path)
    w.register(1, 0.0)
    w.register(2, 0.0)
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.round()
    w.register(3, None)
    w.register(4, 0.0)
    w.controller.open_round(w.clock(), "e")
    rows = [r for r in read_journal(w.root / JOURNAL_FILE) if r.kind == SEATS_DROPPED]
    assert rows[-1].data == {"keys": [[3, 1003]], "reasons": {"3,1003": MISSING}, "round_id": "r000002", "cleanup": False}
    snap = w.publisher.snapshots[-1]
    assert snap["queue"]["drop_at_turn"] is True and snap["queue"]["dropped"][0]["uid"] == 3
    assert set(snap["queue"]["dropped"][0]) == {"uid", "hotkey", "registration_block", "round_id", "reason", "cleanup"}
    assert "batch_sha256" not in json.dumps(snap["queue"]["dropped"])


def test_off_publication_and_squat_trim_resume_after_on(tmp_path):
    w = world(tmp_path, squat_min_wait_s=1)
    w.register(1, 0.0)
    w.round()
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=False), w.clock())
    w.register(2, None)
    w.now += 100
    w.controller.open_round(w.clock(), "e")
    assert any(seat.demoted for seat in w.controller.state.queue.values())
    assert "drop_at_turn" not in w.publisher.snapshots[-1]["queue"]


def test_set_params_refuses_an_open_round_and_changed_names_only_new_field(tmp_path):
    w = world(tmp_path)
    w.register(1, 0.0)
    w.controller.open_round(w.clock(), "e")
    with pytest.raises(V2Error):
        w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    before, after = w.params, dataclasses.replace(w.params, queue_drop_at_turn=True)
    assert changed_params(before, after) == {"queue_drop_at_turn": {"before": False, "after": True}}


def test_duplicate_null_close_orders_drops_open_close_and_replays(tmp_path):
    from sn120_v2 import layout

    w = SimWorld(tmp_path, sim_params(n_min_start=2, batch_cap=3, dedup_enabled=True, queue_drop_at_turn=True))
    w.register(1, 0.0)
    w.register(2, 0.0)
    w.register(3, 0.0)
    raw = w.store.get(layout.miner_object("hk1"))
    w.store.put(layout.miner_object("hk2"), raw)
    w.store.put(layout.miner_object("hk3"), raw)
    assert w.controller.open_round(w.clock(), "e") == []
    kinds = [r.kind for r in read_journal(w.root / JOURNAL_FILE)]
    assert kinds[-3:] == [SEATS_DROPPED, ROUND_OPENED, ROUND_CLOSED]
    assert w.controller.state.round is None and len(w.controller.state.rounds) == 1
    assert load(w.root / JOURNAL_FILE) == w.controller.state


def test_queue_refresh_replays_and_publishes_drop_history(tmp_path):
    from sn120_v2.queue_refresh import refresh

    w = world(tmp_path)
    w.register(1, None)
    w.register(2, 0.0)
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.round()
    state = load(w.root / JOURNAL_FILE)
    report = refresh(state=state, params=state.params, admission=w.admission, now=w.clock(), publish=False)
    assert report["snapshot"]["queue"]["drop_at_turn"] is True
    assert report["snapshot"]["queue"]["dropped"][0]["uid"] == 1


def test_params_default_omitted_and_bool_checked():
    params = Params()
    assert params.queue_drop_at_turn is False and "queue_drop_at_turn" not in params.to_dict()
    assert Params.from_dict(params.to_dict()).params_hash == params.params_hash
    with pytest.raises(Exception):
        Params(queue_drop_at_turn=1)


def test_replay_refuses_leased_unknown_and_carried_seats():
    for key in ([1, 101], [1, 102]):
        state = State()
        from sn120_v2.types import QueueEntry, Registration
        state.queue[(1, 101)] = QueueEntry(Registration(1, "hk1", 101, 1), leased=key == [1, 101])
        state.carried = [type("C", (), {"reg": Registration(1, "hk1", 101, 1)})()] if key == [1, 102] else []
        with pytest.raises(JournalCorrupt):
            apply(state, JournalRecord(seq=0, fence=1, at=1, kind=SEATS_DROPPED, prev="",
                  data={"keys": [[1, 101]], "reasons": {"1,101": MISSING}, "round_id": "r000001", "cleanup": False}))


def test_refresh_appends_mid_round_valid_pairs_to_the_ledger(tmp_path):
    import hashlib

    from sn120_v2 import layout
    from sn120_v2.queue_refresh import refresh

    w = world(tmp_path)
    w.register(1, 0.0)
    state = w.controller.state
    refresh(state=state, params=state.params or w.params, admission=w.admission, now=w.clock(), publish=False, store=w.store)
    raw = json.loads(w.store.get(layout.QUEUE_JUDGED_VALID))
    sha = hashlib.sha256(w.store.get(layout.miner_object("hk1"))).hexdigest()
    ph = (state.params or w.params).params_hash
    assert sha in raw[ph]


def test_requeue_puts_a_dropped_seat_back_in_registration_order_and_clears_the_ban(tmp_path):
    from sn120_v2.queue import waiting
    from sn120_v2.state import SEATS_REQUEUED

    w = world(tmp_path)
    first = w.register(1, None)
    w.register(2, 0.0)
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.round()
    assert [row["uid"] for row in w.controller.state.queue_dropped] == [1]
    assert "hk1" in w.controller.state.served_hotkeys
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=False), w.clock())
    w.register(3, 0.0)
    w.controller.requeue_seats([first], "wrongful cleanup drop", w.clock())
    state = w.controller.state
    seat = next(s for s in state.queue.values() if s.reg.uid == 1)
    assert not seat.demoted and not seat.front and not seat.leased
    assert first.key not in state.served_regs
    assert "hk1" not in state.served_hotkeys
    assert not any(row["uid"] == 1 for row in state.queue_dropped)
    assert [s.reg.uid for s in waiting(state.queue)][0] == 1
    assert load(w.root / JOURNAL_FILE).queue == state.queue
    records = [r for r in read_journal(w.root / JOURNAL_FILE) if r.kind == SEATS_REQUEUED]
    assert records and records[-1].data["reason"] == "wrongful cleanup drop"


def test_requeue_refuses_an_open_round_and_an_unknown_seat(tmp_path):
    from sn120_v2.types import Registration

    w = world(tmp_path)
    first = w.register(1, None)
    w.register(2, 0.0)
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=True), w.clock())
    w.round()
    w.controller.set_params(dataclasses.replace(w.params, queue_drop_at_turn=False), w.clock())
    w.register(3, 0.0)
    assert w.controller.open_round(w.clock(), "e")
    assert w.controller.state.round is not None
    with pytest.raises(V2Error, match="open"):
        w.controller.requeue_seats([first], "no", w.clock())

    dropped = world(tmp_path / "dropped")
    first = dropped.register(1, None)
    dropped.register(2, 0.0)
    dropped.controller.set_params(dataclasses.replace(dropped.params, queue_drop_at_turn=True), dropped.clock())
    dropped.round()
    dropped.controller.set_params(dataclasses.replace(dropped.params, queue_drop_at_turn=False), dropped.clock())
    with pytest.raises(V2Error, match="no drop history|not served"):
        dropped.controller.requeue_seats([Registration(9, "hk9", 1009, 0)], "no", dropped.clock())
