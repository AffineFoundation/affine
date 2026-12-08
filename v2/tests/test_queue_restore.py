"""Seats at the back with a valid file return to normal at a round open; the squat trim moves only proven cases."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from sn120_v2 import layout
from sn120_v2.journal import JOURNAL_FILE, read_journal
from sn120_v2.queue_refresh import RUN_VERDICTS, check_waiting, read_run_verdicts, refresh, run_verdicts_path
from sn120_v2.sim import SimAdmission, SimWorld, sim_params
from sn120_v2.state import SEATS_DEMOTED, SEATS_RESTORED, load
from sn120_v2.types import Verdict

ROOT = Path(__file__).resolve().parents[1]
STATES = Path(__file__).parent / "data" / "state_515d7e9f"


class FlipAdmission(SimAdmission):
    """The sim check, except the given shas are judged not valid and the given hotkeys get a held (not final) verdict."""

    def __init__(self, store, flip=(), held=()) -> None:
        super().__init__(store)
        self.flip, self.held = set(flip), set(held)

    def verdicts(self, hotkeys):
        out = super().verdicts(hotkeys)
        for hotkey, verdict in out.items():
            if verdict.batch_sha256 in self.flip:
                out[hotkey] = replace(verdict, valid=False, rule="grader", reason="not valid")
        self.final_hotkeys = self.final_hotkeys - self.held
        return out


def world_with_a_turn(tmp_path: Path, admission: SimAdmission | None = None) -> SimWorld:
    """A world where a turn was charged in the last day, so the squat trim can move seats (it has a known wait)."""
    world = SimWorld(tmp_path, sim_params(squat_min_wait_s=1, batch_cap=2, n_min_start=2))
    for uid in (2, 3):
        world.register(uid, 0.0)
    world.round()
    assert world.controller.state.turns_last_day(world.now) > 0
    if admission is not None:
        use(world, admission)
    return world


def use(world: SimWorld, admission: SimAdmission) -> None:
    """A run-loop restart with another admission: a new process, so no memory of earlier checks."""
    world.admission = admission
    world.reopen()


def sha(world: SimWorld, hotkey: str) -> str:
    return hashlib.sha256(world.store.get(layout.miner_object(hotkey))).hexdigest()


def kinds_with(world: SimWorld, kind: str) -> list[list[list[int]]]:
    return [record.data["keys"] for record in read_journal(world.root / JOURNAL_FILE) if record.kind == kind]


def open_once(world: SimWorld) -> None:
    world.now += 100  # every seat is older than squat_age_factor * squat_min_wait_s
    world.controller.open_round(world.clock(), "entropy")


def demoted(world: SimWorld, uid: int) -> bool:
    return next(seat for seat in world.controller.state.queue.values() if seat.reg.uid == uid).demoted


# ------------------------------------------------------------------ restore


def test_a_back_seat_with_a_valid_file_at_the_open_returns_to_normal(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.register(11, None)  # no file: proven missing at the open
    open_once(world)
    assert demoted(world, 11) and kinds_with(world, SEATS_DEMOTED) == [[[11, 1011]]]

    world.admission.upload("hk11", 0.0)
    open_once(world)
    assert not demoted(world, 11)
    restores = [record for record in read_journal(world.root / JOURNAL_FILE) if record.kind == SEATS_RESTORED]
    assert [record.data for record in restores] == [{"keys": [[11, 1011]], "reason": "valid file at the open check"}]
    assert load(world.root / JOURNAL_FILE).queue == world.controller.state.queue, "the record replays to the same queue"


def test_no_restore_for_missing_not_valid_or_not_judged_files_and_none_for_front_seats(tmp_path):
    world = world_with_a_turn(tmp_path)
    for uid in (11, 12, 13):
        world.register(uid, None)
    open_once(world)
    assert all(demoted(world, uid) for uid in (11, 12, 13))
    world.admission.upload("hk12", 0.0, valid=False)
    use(world, FlipAdmission(world.store))
    world.admission.verdicts = lambda hotkeys, real=world.admission.verdicts: {k: v for k, v in real(hotkeys).items() if k != "hk13"}
    world.admission.upload("hk13", 0.0)  # stored, but this check gives no verdict (not judged)
    open_once(world)
    assert kinds_with(world, SEATS_RESTORED) == []
    assert all(demoted(world, uid) for uid in (11, 12, 13))

    world.controller.front_seats([(11, 1011)], "operator test", world.clock())
    world.admission.upload("hk11", 0.0)
    open_once(world)
    assert [11, 1011] not in sum(kinds_with(world, SEATS_RESTORED), []), "a front seat is never restored"


# ------------------------------------------------------------------ safer trim


def test_a_file_once_valid_is_not_trimmed_for_a_contradicting_check_after_a_restart(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.register(10, 0.0)
    world.controller.check_files(world.clock())  # judged valid: the pair goes into the ledger
    ledger = json.loads(world.store.get(layout.QUEUE_JUDGED_VALID))
    assert sha(world, "hk10") in ledger[world.controller.params.params_hash]

    use(world, FlipAdmission(world.store, flip={sha(world, "hk10")}))  # new process: same bytes, same params, now not valid
    open_once(world)
    assert not demoted(world, 10) and kinds_with(world, SEATS_DEMOTED) == []

    use(world, FlipAdmission(world.store, flip={sha(world, "hk10")}))  # another restart: the ledger in the store still says so
    open_once(world)
    assert not demoted(world, 10)


def test_without_the_ledger_row_the_same_final_not_valid_file_is_trimmed(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.register(10, 0.0, valid=False)
    open_once(world)
    assert demoted(world, 10), "final, never valid, aged: moved back"


def test_a_held_or_transient_not_valid_verdict_is_not_trimmed(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.register(10, 0.0, valid=False)
    use(world, FlipAdmission(world.store, held={"hk10"}))
    open_once(world)
    assert not demoted(world, 10)


def test_a_ledger_read_failure_moves_no_seat_for_not_valid_but_still_for_missing(tmp_path, monkeypatch):
    world = world_with_a_turn(tmp_path)
    world.register(10, 0.0, valid=False)
    world.register(11, None)
    real = world.store.get

    def get(key):
        if key == layout.QUEUE_JUDGED_VALID:
            raise OSError("store down")
        return real(key)

    monkeypatch.setattr(world.store, "get", get)
    open_once(world)
    assert not demoted(world, 10) and demoted(world, 11)


def test_a_malformed_ledger_is_left_unchanged_and_moves_no_seat_for_not_valid(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.store.put(layout.QUEUE_JUDGED_VALID, b"[1, 2]")
    world.register(10, 0.0, valid=False)
    open_once(world)
    assert not demoted(world, 10)
    assert world.store.get(layout.QUEUE_JUDGED_VALID) == b"[1, 2]"


def test_the_zero_turn_guard_still_moves_nothing(tmp_path):
    world = SimWorld(tmp_path, sim_params(squat_min_wait_s=1, n_min_start=2))
    world.register(10, 0.0, valid=False)
    world.register(11, None)
    open_once(world)
    assert world.controller.state.turns_last_day(world.now) == 0 and kinds_with(world, SEATS_DEMOTED) == []


def test_store_admission_reports_missing_and_final_hotkeys(tmp_path):
    from sn120_v2.admission import StoreAdmission
    from sn120_v2.store import LocalStore

    store = LocalStore(tmp_path)
    admission = StoreAdmission(store, sim_params(), tokens=None, grader=None)
    store.put(layout.miner_object("hk1"), b"not a batch")
    out = admission.verdicts(["hk1", "hk2"])
    assert set(out) == {"hk1"} and not out["hk1"].valid
    assert admission.missing_hotkeys == {"hk2"} and admission.final_hotkeys == {"hk1"}


# ------------------------------------------------------------------ public verdict = run verdict


def test_the_run_writes_its_open_time_verdicts_beside_the_journal(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.register(10, 0.0)
    world.controller.check_files(world.clock())
    payload = json.loads((world.root / RUN_VERDICTS).read_text())
    row = payload["verdicts"]["hk10"]
    assert set(row) == {"hotkey", "valid", "batch_sha256", "checked_at"} and row["valid"] is True
    assert read_run_verdicts(run_verdicts_path(world.root))["hk10"].batch_sha256 == sha(world, "hk10")


def test_queue_refresh_shows_the_run_verdict_for_the_same_bytes_and_its_own_for_changed_files(tmp_path):
    world = world_with_a_turn(tmp_path)
    world.register(10, 0.0)
    world.register(11, 0.0)
    world.controller.check_files(world.clock())  # the run: both valid
    refresher = FlipAdmission(world.store, flip={sha(world, "hk10"), sha(world, "hk11")})  # the refresh disagrees on the same bytes
    world.admission.upload("hk11", 0.5, valid=False)  # hk11 changed since the run check: the refresh's own check counts
    report = refresh(state=world.controller.state, params=world.controller.params, admission=refresher, now=world.clock(),
                     publish=False, run_verdicts=run_verdicts_path(world.root))
    shown = {row["hotkey"]: row["file_verdict"] for row in report["snapshot"]["queue"]["files"]["verdicts"]}
    assert shown["hk10"] == "valid", "same sha: the run's verdict, the one that admits seats"
    assert shown["hk11"] == "not_valid"
    without = check_waiting(refresher, world.controller.state, world.now)
    assert not without["hk10"].valid, "without the sidecar the refresh shows its own check"


# ------------------------------------------------------------------ invariants


# SPRT fields of State, RoundRecord, RoundDecision and Params. An old journal leaves them at their defaults; the digest omits them only then.
SPRT_FIELDS = {"carried": [], "sprt_pending_drops": [], "sprt_alpha": None, "sprt_beta": 0.1, "sprt_delta1": 0.010, "sprt_shared_sd": 0.006,
               "sprt_min_rounds": 2, "sprt_carry_cap": 4, "sprt_clip_z": 4.0, "sprt": False, "sprt_dropped": (), "sprt_settled": None,
               "sprt_test": "wald", "sprt_tau": 0.005, "sprt_max_rounds": None, "sprt_futility_rounds": None,
               "sprt_futility_edge": 0.0025, "sprt_mixture_tau": None, "sprt_evidence": {},
               "sum_w": None, "sum_wd": None, "queue_drop_at_turn": False, "queue_cleanup_done": False, "queue_dropped": []}


def sprt_default(owner, name: str) -> bool:
    if name not in SPRT_FIELDS:
        return False
    default = {("sprt", "RoundDecision"): (), ("carried", "RoundRecord"): ()}.get((name, type(owner).__name__), SPRT_FIELDS[name])
    return getattr(owner, name) == default and type(getattr(owner, name)) is type(default)


def plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: plain(getattr(value, field.name)) for field in dataclasses.fields(value) if not sprt_default(value, field.name)}
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((plain(item) for item in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


# Computed with the code before the seats_restored record (affineii/queue-restore-base).
OLD_STATE_DIGESTS = {
    "idle": "f50db57dfe26553a88188a36839eee237b8e98e829016211a0879124941ada85",
    "open_round": "ebe2239a6b65b33f918b79fef494605a4d78f2d5e48e8179e60cced6f0663ed2",
}


@pytest.mark.parametrize("name", sorted(OLD_STATE_DIGESTS))
def test_journals_without_the_record_replay_to_the_same_state(name):
    state = load(STATES / name / "journal.jsonl")
    digest = hashlib.sha256(json.dumps(plain(state), sort_keys=True, default=repr).encode()).hexdigest()
    assert digest == OLD_STATE_DIGESTS[name]


def test_gpu_code_digest_is_unchanged():
    out = subprocess.run([sys.executable, "-m", "sn120_v2.gpu.plan"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert json.loads(out.strip().splitlines()[-1])["code_digest"] == "2f38961e9bdff064cf2c67ff67f8b7522a3f3d3148f620cf415d284458f721c4"


def test_params_hash_of_the_live_shaped_params_is_unchanged():
    from sn120_v2.params import load_params

    assert load_params(ROOT / "ops" / "trainer_options_params.json").params_hash == "98e6733daf95232a1c028a3ddfaee29d1db75ad76517da87a985893a007c945f"
