"""Offline production admission and single-seat opening for liquid workers."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from sn120_v2.canonical import canonical_json

import pytest

from sn120_v2 import layout
from sn120_v2.admission import StoreAdmission
from sn120_v2.canonical import sha256_hex
from sn120_v2.errors import ConfigError, ContractError, InfraError, VerifyError
from sn120_v2.journal import Journal
from sn120_v2.liquid.net import NetworkCoordinator
from sn120_v2.liquid.seats import SeatOpener
from sn120_v2.params import Params, Recipe
from sn120_v2.state import SEAT_OPENED, SEATS_REQUEUED, load
from sn120_v2.types import QueueEntry, Registration
from test_liquid_net import bootstrap


@dataclasses.dataclass
class LocalState:
    """The read-only State fields used by SeatOpener; no production journal."""
    params: Params
    queue: dict
    turn_times: list = dataclasses.field(default_factory=list)
    last_seq: int = -1
    round_seq: int = 0
    queue_cleanup_done: bool = False

    def turns_last_day(self, now):
        return sum(1 for at in self.turn_times if at > now - 86400)



class FakeStore(dict):
    """Small local ObjectStore; no network, credentials, or production keys."""

    def put(self, key, raw):
        self[key] = raw

    def get(self, key):
        return self[key]

    def size(self, key):
        return len(self[key])

    def sha256(self, key):
        return sha256_hex(self[key])

    def delete(self, key):
        self.pop(key, None)

    def exists(self, key):
        return key in self


class Tokens:
    def prompt_tokens(self, text):
        return len(text.split())

    def output_tokens(self, text):
        return len(text.split())


def opaque_batch(hotkey, marker="valid"):
    """Opaque synthetic content: no task, grader, real batch, or gold answer."""
    if marker == "bad":
        return b"not a batch"
    if marker == "valid":
        marker = "opaque " * 80
    return json.dumps({
        "version": "affine-batch-v1", "hotkey": hotkey,
        "groups": [{"prompt": marker, "rollouts": [
            {"output": marker, "reward": 0},
            {"output": marker + " distinct", "reward": 1},
        ]}],
    }).encode()


def fixture(*regs, queue_drop_at_turn=False, valid=None, judged_valid=()):
    params = Params(
        n_tasks=8, min_scored_tasks=2, looks=(1.0,), batch_cap=1,
        recipe=Recipe(image_digests=("offline-image",)),
        min_reasoning_tokens=2, reasoning_token_share=0.0,
        max_answer_only_frac=1.0, min_signal_rollouts=1,
        min_step_norm=0.0, min_pool_prompt_frac=0.0,
        queue_drop_at_turn=queue_drop_at_turn,
        squat_min_wait_s=10, squat_age_factor=1.0,
    )
    store = FakeStore()
    for reg in regs:
        if valid is None:
            marker = "valid"
        elif reg.hotkey in valid:
            marker = "valid"
        else:
            continue
        store.put(layout.miner_object(reg.hotkey), opaque_batch(reg.hotkey, marker))
    admission = StoreAdmission(store, params, tokens=Tokens(), grader=None, clock=lambda: 100.0)
    state = LocalState(params=params, queue={reg.key: QueueEntry(reg) for reg in regs})
    return state, store, admission, judged_valid


def marker_for(hotkey):
    return "x"  # marker used only to make explicitly invalid synthetic batches


def opener(state, store, admission, *, judged_valid=(), duplicate=None, on_open=None):
    calls = []

    def open_seat(entry, **kwargs):
        calls.append((entry, kwargs))
        if on_open is not None:
            on_open(entry, kwargs)
        return f"s{state.last_seq + 1:08d}-{entry.reg.uid}-{entry.reg.registration_block}"

    helper = SeatOpener(
        state, store, admission, open_seat,
        duplicate or (lambda entry, now: None), judged_valid=judged_valid,
    )
    return helper, calls


def test_opens_one_in_registration_order_and_freezes_only_liquid_bytes():
    later = Registration(2, "hk2", 100, 1)
    first = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(later, first)
    helper, calls = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="b" * 64)
    assert result.opened.entry.reg == first
    assert result.opened.seat_id == "s00000000-1-100"
    key = layout.liquid_seat_batch(result.opened.seat_id)
    assert result.opened.entry.batch.uri == key
    assert store.get(key) == opaque_batch("hk1")
    assert len(calls) == 1
    assert calls[0][1]["changes"] is result.changes
    assert not any(k.startswith("private/rounds/") for k in store)
    # The callback leases the first production registration in its journal.
    state.queue[first.key] = dataclasses.replace(state.queue[first.key], leased=True)
    state.last_seq += 1
    second = helper.open_next(now=101, block_hash="b" * 64)
    assert second.opened.entry.reg == later
    assert len(calls) == 2


def test_one_hotkey_cannot_open_two_registrations_in_one_call():
    one = Registration(1, "same", 100, 1)
    two = Registration(2, "same", 101, 1)
    state, store, admission, seen = fixture(one, two)
    helper, calls = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="block")
    assert result.opened.entry.reg == one
    assert len(calls) == 1


def test_missing_file_is_a_skip_not_a_drop_without_queue_drop_mode():
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg, valid=set())
    helper, calls = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="block")
    assert result.opened is None
    assert result.changes.skipped == (reg.key,)
    assert result.changes.turn_drops == () and calls == []
    assert not any(k.startswith("private/seats/") for k in store)


def test_queue_drop_and_cleanup_preserve_once_valid_sha_protection():
    missing = Registration(1, "missing", 100, 1)
    bad = Registration(2, "bad", 101, 1)
    protected = Registration(3, "protected", 102, 1)
    valid = Registration(4, "good", 103, 1)
    state, store, admission, _ = fixture(missing, bad, protected, valid, queue_drop_at_turn=True, valid={"bad", "protected", "good"})
    # Two tiny synthetic groups give the same final answer in both rollouts.
    # Keep immutable pre-change digests before installing once-valid evidence.
    standalone_state, standalone_store, standalone_admission, _ = fixture(
        Registration(1, "bad", 101, 1), valid=set(),
    )
    standalone_store.put(layout.miner_object("bad"), opaque_batch("bad", "bad"))
    assert standalone_admission.verdicts(["bad"])["bad"].valid is False
    store.put(layout.miner_object(bad.hotkey), canonical_json({
        "version": "affine-batch-v1", "hotkey": "bad",
        "groups": [{"prompt": "opaque " * 80, "rollouts": [
            {"output": "opaque " * 80, "reward": 0}, {"output": "opaque " * 80, "reward": 0},
        ]}],
    }))
    store.put(layout.miner_object(protected.hotkey), opaque_batch(protected.hotkey, "bad"))
    invalid_sha = sha256_hex(opaque_batch("protected", "bad"))
    seen = {(invalid_sha, state.params.params_hash)}
    helper, calls = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="block")
    assert result.opened.entry.reg == valid
    assert result.changes.cleanup_drops[0] == (missing.key, "cleanup at the switch: no batch file")
    assert (bad.key, "cleanup at the switch: batch not valid") in result.changes.cleanup_drops
    assert all(key != protected.key for key, _ in result.changes.cleanup_drops + result.changes.turn_drops)
    assert len(calls) == 1


def test_held_and_leased_seats_are_never_considered():
    held = Registration(1, "held", 100, 1)
    leased = Registration(2, "leased", 99, 1)
    normal = Registration(3, "normal", 101, 1)
    state, store, admission, seen = fixture(held, leased, normal)
    state.queue[held.key] = dataclasses.replace(state.queue[held.key], held=True)
    state.queue[leased.key] = dataclasses.replace(state.queue[leased.key], leased=True)
    helper, calls = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="block")
    assert result.opened.entry.reg == normal
    assert len(calls) == 1


def test_squat_demotion_and_valid_back_seat_restoration_are_planned():
    old = Registration(1, "old", 100, 1)
    back = Registration(2, "back", 99, 1)
    front = Registration(3, "front", 98, 1)
    state, store, admission, seen = fixture(old, back, front, valid={"back", "front"})
    store.put(layout.miner_object("old"), opaque_batch("old", "bad"))
    state.turn_times = [99]
    state.queue[back.key] = dataclasses.replace(state.queue[back.key], demoted=True)
    state.queue[front.key] = dataclasses.replace(state.queue[front.key], front=True)
    helper, calls = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="block")
    assert result.opened.entry.reg == front
    assert result.changes.demoted == (old.key,)
    assert result.changes.restored == (back.key,)
    assert len(calls) == 1


def test_zero_recent_turns_never_demotes_a_squatting_seat():
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg, valid=set())
    helper, _ = opener(state, store, admission, judged_valid=seen)
    result = helper.open_next(now=100, block_hash="block")
    assert result.changes.demoted == ()


def test_duplicate_is_not_opened_and_callback_error_removes_only_new_copy():
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg)
    helper, calls = opener(state, store, admission, judged_valid=seen, duplicate=lambda entry, now: "copy")
    result = helper.open_next(now=100, block_hash="block")
    assert result.opened is None and result.duplicate_reason == "copy"
    assert len(calls) == 1 and calls[0][1]["duplicate_reason"] == "copy"
    assert layout.liquid_seat_batch("s00000000-1-100") not in store
    helper, _ = opener(state, store, admission, judged_valid=seen,
                       on_open=lambda entry, kwargs: (_ for _ in ()).throw(InfraError("offline")))
    with pytest.raises(InfraError, match="offline"):
        helper.open_next(now=100, block_hash="block")
    assert layout.liquid_seat_batch("s00000000-1-100") not in store
    assert layout.miner_object("hk1") in store


def test_unavailable_duplicate_evidence_aborts_without_open():
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg)
    def unavailable(entry, now):
        raise InfraError("evidence unavailable")
    helper, calls = opener(state, store, admission, judged_valid=seen, duplicate=unavailable)
    with pytest.raises(InfraError):
        helper.open_next(now=100, block_hash="block")
    assert calls == []


def test_wrong_seat_id_and_existing_destination_are_refused():
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg)
    helper, _ = opener(state, store, admission, judged_valid=seen,
                       on_open=lambda entry, kwargs: None)
    helper.open_seat = lambda entry, **kwargs: "s99999999-1-100"
    with pytest.raises(ContractError, match="different liquid seat ID"):
        helper.open_next(now=100, block_hash="block")
    state, store, admission, seen = fixture(reg)
    store.put(layout.liquid_seat_batch("s00000000-1-100"), b"stale")
    helper, calls = opener(state, store, admission, judged_valid=seen)
    with pytest.raises(ContractError, match="already exists"):
        helper.open_next(now=100, block_hash="block")
    assert calls == []


def test_corrupt_frozen_copy_never_reaches_open(monkeypatch):
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg)
    original = store.put
    def corrupt(key, raw):
        original(key, raw + b"corrupt" if key.startswith("private/seats/") else raw)
    store.put = corrupt
    helper, calls = opener(state, store, admission, judged_valid=seen)
    with pytest.raises(VerifyError):
        helper.open_next(now=100, block_hash="block")
    assert calls == []


def coordinator_opener(tmp_path, build, *, registrations=1, queue_drop_at_turn=False, duplicate=None):
    """SeatOpener connected to the real coordinator, journal reducer and local store."""
    path, journal, state = bootstrap(tmp_path, build, registrations=registrations)
    params = dataclasses.replace(
        state.params, n_tasks=8, min_scored_tasks=2, batch_cap=6,
        min_reasoning_tokens=2, reasoning_token_share=0.0,
        max_answer_only_frac=1.0, min_signal_rollouts=1,
        min_step_norm=0.0, min_pool_prompt_frac=0.0,
        queue_drop_at_turn=queue_drop_at_turn,
        squat_min_wait_s=10, squat_age_factor=1.0,
    )
    from sn120_v2.state import PARAMS_SET
    journal.append(PARAMS_SET, {"params": params.to_dict()}, 102)
    control = NetworkCoordinator(
        journal, clock=lambda: 103.0, random_bytes=lambda n: b"\x5a" * n,
    )
    assert control.state.params.params_hash == params.params_hash
    store = FakeStore()
    if not queue_drop_at_turn:
        # Replay once-valid evidence for every admitted object; no task/gold data is used.
        judged_valid = {(sha256_hex(opaque_batch(entry.reg.hotkey)), state.params.params_hash)
                        for entry in control.state.queue.values()}
    else:
        judged_valid = ()
    for entry in control.state.queue.values():
        raw = opaque_batch(entry.reg.hotkey)
        store.put(layout.miner_object(entry.reg.hotkey), raw)
    admission = StoreAdmission(store, params, tokens=Tokens(), grader=None, clock=lambda: 103.0)
    helper = SeatOpener(
        control.state, store, admission, control.open_seat,
        duplicate or (lambda entry, now: None), judged_valid=judged_valid,
    )
    # SeatOpener intentionally reads the live coordinator state; it does not own a reducer shadow.
    original_open = helper.open_next

    def open_next(**kwargs):
        result = original_open(**kwargs)
        helper.state = control.state
        return result

    helper.open_next = open_next
    return path, control, store, helper


def test_coordinator_open_freezes_real_entry_and_replays_production_hashes(tmp_path, build):
    path, control, store, helper = coordinator_opener(tmp_path, build)
    params = control.state.params
    result = helper.open_next(now=103, block_hash="a" * 64)
    opened = result.opened
    assert opened is not None
    seat_id = opened.seat_id
    assert seat_id == "s00000005-1-1"
    assert opened.entry.reg == build.reg(1, 1)
    seat = control.state.liquid_seats[seat_id]
    assert seat["uid"] == opened.entry.reg.uid
    assert seat["hotkey"] == opened.entry.reg.hotkey
    assert seat["registration_block"] == opened.entry.reg.registration_block
    assert seat["batch_sha256"] == sha256_hex(opaque_batch("hk1")) == opened.entry.batch.batch_sha256
    assert seat["batch_uri"] == opened.entry.batch.uri == layout.liquid_seat_batch(seat_id)
    assert store.get(seat["batch_uri"]) == opaque_batch("hk1")
    assert not any(key.startswith("private/rounds/") for key in store)
    queue_entry = control.state.queue[opened.entry.reg.key]
    assert isinstance(queue_entry, QueueEntry) and queue_entry.leased
    assert queue_entry.reg == opened.entry.reg
    assert not hasattr(queue_entry, "batch")  # the queue retains registration/flags, not the frozen Entry payload
    replayed = load(path)
    assert replayed == control.state
    assert replayed.params.params_hash == params.params_hash
    assert replayed.queue[opened.entry.reg.key].reg == opened.entry.reg
    opened_record = next(record for record in control.journal.records if record.kind == SEAT_OPENED)
    assert opened_record.data["batch_sha256"] == opened.entry.batch.batch_sha256
    assert opened_record.data["seat_id"] == seat_id


def test_coordinator_replays_cleanup_drop_restore_and_requeue(tmp_path, build):
    path, control, store, helper = coordinator_opener(
        tmp_path, build, registrations=3, queue_drop_at_turn=True,
    )
    missing, restored, valid = [build.reg(uid, uid) for uid in range(1, 4)]
    store.delete(layout.miner_object(missing.hotkey))
    control._append("seats_demoted", {"keys": [list(restored.key)]})
    helper.state = control.state
    result = helper.open_next(now=103, block_hash="b" * 64)
    assert result.opened is not None and result.opened.entry.reg == restored
    assert result.changes.restored == (restored.key,)
    assert result.changes.cleanup_drops == ((missing.key, "cleanup at the switch: no batch file"),)
    assert control.state.queue_cleanup_done
    assert missing.key not in control.state.queue
    assert not control.state.queue[restored.key].demoted
    assert control.state.queue[restored.key].leased
    before = load(path)
    assert before == control.state
    control._append(SEATS_REQUEUED, {
        "reason": "offline replay test", "seats": [missing.to_dict()],
    })
    helper.state = control.state
    replayed = load(path)
    assert replayed == control.state
    assert replayed.queue[missing.key] == QueueEntry(missing)
    assert replayed.queue[restored.key].demoted is False
    assert replayed.params.params_hash == control.state.params.params_hash
    assert not any(row["uid"] == missing.uid for row in replayed.queue_dropped)
    assert store.get(layout.liquid_seat_batch(result.opened.seat_id)) == opaque_batch(restored.hotkey)


def test_duplicate_settlements_never_create_accounting_or_null_rounds(tmp_path, build):
    path, control, store, helper = coordinator_opener(
        tmp_path, build, registrations=6, duplicate=lambda entry, now: f"copy-{entry.reg.uid}",
    )
    closed = []
    before_round_seq = control.state.round_seq
    for uid in range(1, 7):
        result = helper.open_next(now=103, block_hash="c" * 64)
        assert result.opened is None and result.duplicate_reason == f"copy-{uid}"
        assert result.changes.empty
        assert control.state.null_rounds == [] and control.state.round_seq == before_round_seq
        assert build.reg(uid, uid).key in control.state.served_regs
        assert build.reg(uid, uid).key not in control.state.queue
        assert not control.state.liquid_seats
    assert closed == []
    assert control.state.params.batch_cap == 6
    assert control.state.liquid_last_settlement_at == 103
    replayed = load(path)
    assert replayed == control.state
    assert not any(record.kind == "accounting_round_closed" for record in control.journal.records)
    duplicates = [record for record in control.journal.records
                  if record.kind == SEAT_OPENED and record.data["duplicate_reason"]]
    assert len(duplicates) == 6
    assert [record.data["duplicate_reason"] for record in duplicates] == [f"copy-{uid}" for uid in range(1, 7)]
    assert len(replayed.queue_dropped) == 6


def test_constructor_binds_production_admission_store_and_callbacks():
    reg = Registration(1, "hk1", 100, 1)
    state, store, admission, seen = fixture(reg)
    with pytest.raises(ConfigError, match="share"):
        SeatOpener(state, FakeStore(), admission, lambda *a, **k: "", lambda *a, **k: None, judged_valid=seen)
    with pytest.raises(ConfigError, match="StoreAdmission"):
        SeatOpener(state, store, object(), lambda *a, **k: "", lambda *a, **k: None, judged_valid=seen)
