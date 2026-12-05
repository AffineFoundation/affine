"""Symmetric z (`z_sym`): one bar to advance and to confirm, every passer advances, one merge per round, a decaying bar.

Unit checks of the params and the merge pick, then CPU rounds on ``SimWorld`` with the real store publisher. In the
simulator a batch's ``quality`` sets its effect: 0.3 on 64 tasks gives z about 6, a negative quality a negative z.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from sn120_v2 import layout
from sn120_v2.controller import HeadPublish
from sn120_v2.errors import V2Error
from sn120_v2.headchain import ChainWriter
from sn120_v2.judging import TIE_TOLERANCE, CrownStats, passes_bar, pick_merge, pooled
from sn120_v2.params import Params
from sn120_v2.payout import paid_set
from sn120_v2.publisher import SYMMETRIC_Z_CHANGELOG, StorePublisher, check_pair, rule_changelog
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.state import APPLIED, NO_DECISION, NULL, load
from sn120_v2.types import Score

V2 = Path(__file__).resolve().parents[1]
LIVE = V2 / "ops" / "trainer_options_params.json"
LIVE_HASH = "98e6733daf95232a1c028a3ddfaee29d1db75ad76517da87a985893a007c945f"
GPU_CODE_DIGEST = "2f38961e9bdff064cf2c67ff67f8b7522a3f3d3148f620cf415d284458f721c4"
PUBLIC_CANDIDATE = {"uid", "crown_round_id", "z", "bar"}


# ------------------------------------------------------------------ params


def live() -> dict:
    return json.loads(LIVE.read_text())


def symmetric_live(z_sym: float) -> dict:
    raw = live() | {"z_sym": z_sym, "confirm_next_round": False, "merge_after_confirm": False}
    raw.pop("z_crown")
    return raw


def test_live_params_hash_is_unchanged_and_the_symmetric_fields_are_left_out_at_default():
    params = Params.from_dict(live())
    assert params.params_hash == LIVE_HASH and not params.symmetric
    assert not {"z_sym", "z_sym_decay", "z_sym_floor"} & set(params.to_dict())


@pytest.mark.parametrize("z_sym, expected", [
    (1.7, "b4003046642c7beb65e0054bf1a8208ce69280c8950828d12510fc018ebbad43"),
    (1.75, "667a0383e782d6bc7132c9d3718433e1a4a5491688d96abd7107969f08bc469c"),
])
def test_symmetric_live_params_hash_the_same_from_both_decoders(z_sym, expected):
    raw = symmetric_live(z_sym)
    stored, public = Params.from_dict(raw), Params.from_public_dict(raw)
    assert stored.params_hash == public.params_hash == expected
    assert stored.to_dict()["z_sym"] == z_sym and "z_sym_decay" not in stored.to_dict()  # defaults stay left out


def test_bar_decays_by_ten_percent_per_decided_round_down_to_the_floor():
    params = Params.from_dict(symmetric_live(1.75))
    bars = [params.sym_bar(k) for k in range(20)]
    assert bars[:3] == [1.75, 1.75 * 0.9, 1.75 * 0.9 ** 2]
    assert all(a >= b for a, b in zip(bars, bars[1:]))
    first_floor = next(k for k, bar in enumerate(bars) if bar == 0.5)
    assert 1.75 * 0.9 ** first_floor < 0.5 <= 1.75 * 0.9 ** (first_floor - 1) and set(bars[first_floor:]) == {0.5}
    undecayed = dataclasses.replace(params, z_sym_decay=1.0)
    assert {undecayed.sym_bar(k) for k in range(10)} == {1.75}


@pytest.mark.parametrize("change, words", [
    ({"crown_gate": "king"}, "argmax_symmetric"),
    ({"z_sym_floor": 0.0}, "z_sym_floor"),
    ({"z_sym_floor": 1.8}, "z_sym_floor"),
    ({"z_sym_decay": 0.0}, "z_sym_decay"),
    ({"z_sym_decay": 1.01}, "z_sym_decay"),
    ({"confirm_next_round": True}, "confirm_next_round"),
    ({"merge_after_confirm": True, "confirm_next_round": True}, ""),
    ({"z_crown": 1.5}, "z_crown"),
    ({"z_sym": math.inf}, ""),
    ({"z_sym": math.nan}, ""),
])
def test_invalid_symmetric_params_are_refused(change, words):
    raw = symmetric_live(1.75) | change
    with pytest.raises(V2Error, match=words):  # a non-finite number fails at decoding, the rest at validation
        Params.from_dict(raw)


def test_gpu_code_digest_is_unchanged():
    out = subprocess.run([sys.executable, "-m", "sn120_v2.gpu.plan"], cwd=V2, capture_output=True, text=True, timeout=300)
    assert GPU_CODE_DIGEST in out.stdout + out.stderr


# ------------------------------------------------------------------ the merge pick


def score(delta: float, se: float) -> Score:
    return Score(64, delta, se, delta / se if se > 0 else 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, True)


def test_bar_is_inclusive_and_needs_a_positive_se():
    assert passes_bar(score(0.2, 0.1), 2.0)  # z == bar advances
    assert not passes_bar(score(0.199, 0.1), 2.0)
    assert not passes_bar(Score(64, 0.1, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, True), 0.0)


def test_pooled_z_and_its_tie_breaks():
    crown = CrownStats(bar=2.0, delta=0.3, se=0.1, crown_round_id="r000002")
    z, delta = pooled(crown, score(0.1, 0.1))
    assert z == pytest.approx(0.4 / math.sqrt(0.02)) and delta == pytest.approx(0.2)
    # highest pooled z wins, whatever the queue order
    assert pick_merge({0: (crown, score(0.1, 0.1)), 1: (crown, score(0.2, 0.1))}) == 1
    # equal pooled z: the higher pooled delta
    low = CrownStats(2.0, 0.1, 0.05, "r000001")
    high = CrownStats(2.0, 0.2, 0.1, "r000003")
    assert pooled(low, score(0.1, 0.05))[0] == pytest.approx(pooled(high, score(0.2, 0.1))[0])
    assert pick_merge({0: (low, score(0.1, 0.05)), 1: (high, score(0.2, 0.1))}) == 1
    # equal pooled z and delta: the earlier crown round, then the lower queue position
    early, late = CrownStats(2.0, 0.3, 0.1, "r000001"), CrownStats(2.0, 0.3, 0.1, "r000002")
    assert pick_merge({0: (late, score(0.1, 0.1)), 1: (early, score(0.1, 0.1))}) == 1
    assert pick_merge({3: (early, score(0.1, 0.1)), 2: (early, score(0.1, 0.1))}) == 2
    assert pick_merge({}) is None


# ------------------------------------------------------------------ rounds


def sym_world(tmp_path: Path, z_sym: float = 2.0, publish: bool = True, **changes) -> SimWorld:
    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric", **changes))
    if publish:
        world.controller.publisher = StorePublisher(world.store, "https://files.example")
        world.controller.head = HeadPublish(chain=ChainWriter(world.store))
    turn_on(world, z_sym)
    return world


def turn_on(world: SimWorld, z_sym: float, **more) -> None:
    world.controller.set_params(dataclasses.replace(world.controller.params, z_sym=z_sym, **more), world.clock())
    world.params = world.controller.params


def mining(world: SimWorld) -> dict:
    return json.loads(world.store.get(layout.MINING_JSON))


def assert_pair(world: SimWorld) -> None:
    raw = world.store.get(layout.MINING_JSON)
    assert check_pair(raw, world.store.get(layout.LLMS_TXT)) == []


def rows(record) -> dict[int, object]:
    return {row.uid: row for row in record.decision.entries}


def results(record) -> dict[int, dict]:
    return {row["uid"]: row for row in record.candidate_results}


def public_keys(world: SimWorld) -> list[str]:
    root = world.store.root if hasattr(world.store, "root") else world.root / "store"
    return [str(path.relative_to(root)) for path in Path(root).rglob("*") if path.is_file() and str(path.relative_to(root)).startswith("public/")]


def public_bytes(world: SimWorld) -> list[bytes]:
    root = Path(world.store.root if hasattr(world.store, "root") else world.root / "store")
    return [(root / key).read_bytes() for key in public_keys(world)]


def test_turning_on_starts_at_the_base_bar_with_no_candidates(tmp_path):
    world = sym_world(tmp_path, 1.75)
    state = world.controller.state
    assert state.sym_k == 0 and state.candidates == []
    world.register(1, -0.5)
    first = world.round()
    assert first.sym_bar == 1.75 and first.outcome == NULL
    assert world.controller.state.sym_k == 1 and mining(world)["symmetric_z"]["bar"] == pytest.approx(1.75 * 0.9)


def test_set_params_refuses_to_turn_on_while_a_crown_is_pending(tmp_path):
    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric", confirm_next_round=True, merge_after_confirm=True))
    world.register(1, 0.3)
    world.round()
    assert world.controller.state.pending_king is not None
    on = dataclasses.replace(world.controller.params, z_sym=2.0, confirm_next_round=False, merge_after_confirm=False)
    with pytest.raises(V2Error, match="pending"):
        world.controller.set_params(on, world.clock())
    assert not world.controller.params.symmetric


def test_null_rounds_decay_the_bar_and_no_decision_rounds_do_not(tmp_path):
    world = sym_world(tmp_path, 50.0, publish=False)
    bars = []
    for uid in (1, 2, 3):
        world.register(uid, 0.3)
        record = world.round()
        bars.append(record.sym_bar)
        assert record.outcome == NULL and world.controller.state.candidates == []
    assert bars == pytest.approx([50.0, 45.0, 40.5]) and world.controller.state.sym_k == 3
    world.evaluator.fail_looks = {0, 1}
    world.register(4, 0.3)
    failed = world.round()
    assert failed.outcome == NO_DECISION and failed.sym_bar == pytest.approx(50.0 * 0.9 ** 3)
    assert world.controller.state.sym_k == 3, "a round with no decision does not decay the bar"


def test_every_passer_advances_and_losers_or_ties_never_do(tmp_path):
    world = sym_world(tmp_path, 2.0)
    for uid, quality in ((1, 0.3), (2, 0.28), (3, 0.26), (4, -0.5)):
        world.register(uid, quality)
    record = world.round()
    scored = rows(record)
    assert record.outcome == NULL and record.decision.winner is None
    advanced = {c.uid for c in world.controller.state.candidates}
    assert advanced == {1, 2, 3} == {uid for uid, row in scored.items() if row.score.z >= 2.0}
    assert scored[4].score.delta <= TIE_TOLERANCE and 4 not in advanced
    assert all(c.bar == 2.0 and c.crown_round_id == record.round_id and c.tries == 0 for c in world.controller.state.candidates)
    assert [dict(row) for row in record.advanced] == [c.public() for c in world.controller.state.candidates]
    # nothing is applied or paid at advancement
    assert world.controller.state.kings == [] and world.controller.state.head.round_id != record.round_id


def test_other_gates_apply_at_advancement(tmp_path):
    world = sym_world(tmp_path, 0.5, publish=False, z_sym_floor=0.5)
    world.register(1, 0.7, cap_rate=0.4)  # a strong effect above the cap-hit limit (0.33)
    world.register(2, 0.3)
    record = world.round()
    assert not rows(record)[1].score.eligible and rows(record)[1].score.z > 0.5
    assert [c.uid for c in world.controller.state.candidates] == [2]


def test_candidates_take_seats_first_and_the_queue_fills_the_rest(tmp_path):
    world = sym_world(tmp_path, 2.0, batch_cap=4)
    for uid, quality in ((1, 0.26), (2, 0.3), (3, 0.28)):
        world.register(uid, quality)
    crown = world.round()
    order = [c.uid for c in sorted(world.controller.state.candidates, key=lambda c: -c.z)]
    shown = mining(world)
    assert [row["uid"] for row in shown["queue"]["confirming"]] == order
    assert all(set(row) == PUBLIC_CANDIDATE for row in shown["symmetric_z"]["candidates"])
    assert all(set(row) == PUBLIC_CANDIDATE | {"status"} and row["status"] == "confirming" for row in shown["queue"]["confirming"])
    assert shown["queue"]["bar"] == shown["symmetric_z"]["bar"] == pytest.approx(1.8)
    for uid in (4, 5, 6):
        world.register(uid, -0.5)
    turns = len(world.controller.state.turn_times)
    confirm = world.round()
    seats = sorted((entry.queue_pos, entry.reg.uid) for lease in confirm.leases for entry in lease.entries)
    assert [uid for _, uid in seats] == [*order, 4] and confirm.sym_bar == pytest.approx(1.8)
    assert [c.uid for c in confirm.confirming] == order and all(c.crown_round_id == crown.round_id for c in confirm.confirming)
    # only the queue entry is charged a turn; the candidates' registrations were charged at their crown round
    assert len(world.controller.state.turn_times) == turns + 1
    assert sorted(seat.reg.uid for seat in world.controller.state.queue.values() if seat.reg.uid in (5, 6)) == [5, 6]
    assert_pair(world)


def test_candidates_can_take_every_seat(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False, batch_cap=2)
    for uid, quality in ((1, 0.3), (2, 0.28)):
        world.register(uid, quality)
    world.round()
    world.register(3, 0.27)  # waits behind the two candidates
    world.register(4, 0.26)
    assert len(world.controller.state.candidates) == 2
    second = world.round()  # two candidates fill both seats
    assert {c.uid for c in second.confirming} == {1, 2} and not any(e.reg.uid in (3, 4) for l in second.leases for e in l.entries)


def test_over_cap_candidate_is_not_seated_and_keeps_its_tries(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False, batch_cap=3)
    for uid, quality in ((1, 0.3), (2, 0.29), (3, 0.28)):
        world.register(uid, quality)
    world.round()
    assert len(world.controller.state.candidates) == 3
    world.controller.set_params(dataclasses.replace(world.controller.params, batch_cap=2), world.clock())
    world.params = world.controller.params
    second = world.round()
    seated = {c.uid for c in second.confirming}
    assert len(seated) == 2 and len(results(second)) == 2
    waiting = [c for c in world.controller.state.candidates if c.uid not in seated]
    assert len(waiting) == 1 and waiting[0].tries == 0 and waiting[0].uid == 3  # the lowest crown z waits


def test_candidate_hotkey_takes_no_queue_seat_while_it_waits(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False)
    world.register(1, 0.3)
    world.round()
    assert [c.uid for c in world.controller.state.candidates] == [1]
    world.register(7, -0.5)
    world.register(1, 0.3, block=5000)  # the same hotkey on a new registration
    second = world.round()
    seated = [(e.reg.uid, e.reg.registration_block) for lease in second.leases for e in lease.entries]
    assert seated.count((1, 5000)) == 0 and (1, 1001) in seated and (7, 1007) in seated


def test_confirmation_uses_the_candidates_own_crown_bar(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False)
    world.register(1, 0.3)
    world.register(2, 0.3, block=990)
    world.round()
    state = world.controller.state
    assert {c.uid for c in state.candidates} == {1, 2}
    # Make uid 2's own crown bar unreachable: its fresh z then fails although it clears the decayed round bar.
    state.candidates[:] = [dataclasses.replace(c, bar=100.0) if c.uid == 2 else c for c in state.candidates]
    world.register(3, -0.5)
    second = world.round()
    fresh = rows(second)
    assert second.sym_bar == pytest.approx(1.8) and fresh[2].score.z > 1.8
    assert results(second)[2]["status"] == "failed" and "100" in results(second)[2]["reason"]
    assert results(second)[1]["status"] == "confirmed" and results(second)[1]["merged"]
    assert second.outcome == APPLIED and second.decision.winner.uid == 1
    assert world.controller.state.candidates == []



def test_a_named_merge_whose_round_is_abandoned_is_shown_unmerged(tmp_path):
    from sn120_v2.public import round_symmetric_view
    from sn120_v2.state import ABANDONED
    world = sym_world(tmp_path, 2.0, publish=False)
    world.register(1, 0.3)
    world.round()
    world.register(3, -0.5)
    second = world.round()
    assert round_symmetric_view(second)["results"][0]["merged"] is True
    view = round_symmetric_view(dataclasses.replace(second, outcome=ABANDONED))
    assert [row["merged"] for row in view["results"]] == [False]

def test_one_merge_by_pooled_z_others_unpaid_and_never_readvanced(tmp_path):
    world = sym_world(tmp_path, 2.0)
    for uid, quality in ((1, 0.3), (2, 0.28), (3, 0.26)):
        world.register(uid, quality)
    crown = world.round()
    crowns = {c.uid: c for c in world.controller.state.candidates}
    world.register(4, -0.5)
    second = world.round()
    found = results(second)
    confirmed = {uid: row for uid, row in found.items() if row["status"] == "confirmed"}
    assert len(confirmed) >= 2
    pick = max(confirmed, key=lambda uid: (confirmed[uid]["pooled_z"], confirmed[uid]["pooled_delta"]))
    assert [uid for uid, row in found.items() if row["merged"]] == [pick]
    for uid, row in found.items():
        expected = pooled(CrownStats(crowns[uid].bar, crowns[uid].delta, crowns[uid].se, crown.round_id), rows(second)[uid].score)
        assert row["pooled_z"] == pytest.approx(expected[0]) and row["fresh_z"] == rows(second)[uid].score.z
    state = world.controller.state
    assert second.outcome == APPLIED and second.decision.winner.uid == pick
    assert second.decision.winner_queue_pos == next(e.queue_pos for e in second.decision.entries if e.uid == pick)
    assert [(k.uid, k.round_id) for k in state.kings] == [(pick, second.round_id)]
    assert [k.uid for k in paid_set(state.kings, state.null_rounds, world.params)] == [pick]
    assert state.candidates == [] and state.sym_k == 0, "the others are not re-advanced; a merge resets the bar"
    # the confirming round's own new entries can advance as usual; uid 4 lost
    assert second.advanced == ()
    shown = mining(world)
    assert shown["symmetric_z"]["bar"] == 2.0 and shown["symmetric_z"]["candidates"] == []
    view = shown["history"][-1]["symmetric_z"]
    assert {row["uid"]: row["status"] for row in view["results"]} == {uid: row["status"] for uid, row in found.items()}
    assert all("hotkey" not in row and "registration_block" not in row for row in view["results"])
    assert_pair(world)


def test_no_decision_carries_a_candidate_once_then_drops_it_unpaid(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False)
    world.register(1, 0.3)
    world.round()
    world.trainer.fail_hotkeys.add("hk1")
    world.register(2, -0.5)
    second = world.round()
    assert results(second)[1]["status"] == "carried" and results(second)[1]["tries"] == 0
    assert [(c.uid, c.tries) for c in world.controller.state.candidates] == [(1, 1)]
    world.register(3, -0.5)
    third = world.round()
    assert results(third)[1]["status"] == "dropped" and world.controller.state.candidates == []
    assert world.controller.state.kings == []


def test_missing_or_changed_pinned_copy_is_dropped_with_a_public_reason(tmp_path):
    world = sym_world(tmp_path, 2.0)
    world.register(1, 0.3)
    world.register(2, 0.29)
    world.round()
    pins = {c.uid: c.batch.uri for c in world.controller.state.candidates}
    assert all(uri.startswith("private/candidates/") for uri in pins.values())
    world.store.delete(pins[1]) if hasattr(world.store, "delete") else (world.root / "store" / pins[1]).unlink()
    world.store.put(pins[2], b"changed bytes")
    world.register(3, -0.5)
    second = world.round()
    assert second.confirming == () and world.controller.state.candidates == []
    shown = mining(world)["symmetric_z"]
    assert shown["candidates"] == []
    assert sorted(row["uid"] for row in shown["dropped_at_open"]) == [1, 2]
    assert all(set(row) == PUBLIC_CANDIDATE | {"at_round_id", "reason"} and "sha256" in row["reason"] for row in shown["dropped_at_open"])
    assert all(row["at_round_id"] == second.round_id for row in shown["dropped_at_open"])
    state = load(world.root / "journal.jsonl")
    assert state.candidates == [] and state.kings == []


def test_candidate_batches_and_loras_stay_private_until_merged(tmp_path):
    world = sym_world(tmp_path, 2.0)
    world.register(1, 0.3)
    world.register(2, 0.28)
    crown = world.round()
    candidates = list(world.controller.state.candidates)
    batches = {c.uid: world.store.get(c.batch.uri) for c in candidates}
    published = public_bytes(world)
    for uid, raw in batches.items():
        assert raw not in published, "a candidate batch is never public before its merge"
    loras = {e.uid: e.lora_hash for e in crown.decision.entries if e.uid in batches}
    assert all(lora and not any(key.startswith(layout.public_lora_prefix(lora)) for key in public_keys(world)) for lora in loras.values())
    shown = mining(world)
    assert [set(row) for row in shown["symmetric_z"]["candidates"]] == [PUBLIC_CANDIDATE] * 2
    assert not world.store.exists(layout.winner_batch(crown.round_id))
    world.register(3, -0.5)
    second = world.round()
    merged = second.decision.winner.uid
    published = public_bytes(world)
    assert batches[merged] in published and world.store.exists(layout.winner_batch(second.round_id))
    other = next(uid for uid in batches if uid != merged)
    assert batches[other] not in published, "a confirmed candidate that was not merged stays private"
    assert not any(key.startswith(layout.public_lora_prefix(loras[other])) for key in public_keys(world))


def test_turning_off_between_rounds_drops_the_candidates_unpaid(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False)
    world.register(1, 0.3)
    world.round()
    off = dataclasses.replace(world.controller.params, z_sym=None)
    world.controller.set_params(off, world.clock())
    assert world.controller.state.candidates == [] and world.controller.state.sym_k == 0 and world.controller.state.kings == []
    world.register(2, -0.5)
    world.round()
    assert "symmetric_z" not in world.controller.state.rounds[-1].to_dict()


def test_replay_gives_the_same_state(tmp_path):
    world = sym_world(tmp_path, 2.0, publish=False)
    for uid, quality in ((1, 0.3), (2, 0.28)):
        world.register(uid, quality)
    world.round()
    world.register(3, -0.5)
    world.round()
    world.register(4, -0.5)
    world.round()
    live_state = world.controller.state
    again = world.reopen().state
    assert (again.candidates, again.sym_k, again.rounds, again.kings) == (live_state.candidates, live_state.sym_k, live_state.rounds, live_state.kings)


def test_every_journal_fixture_replays_with_the_mode_off():
    journals = sorted((V2 / "tests").rglob("journal.jsonl"))
    assert journals
    for path in journals:
        state = load(path)
        assert state.candidates == [] and state.sym_k == 0 and not state.params.symmetric if state.params else True
        assert all(record.sym_bar is None and record.confirming == () for record in state.rounds)


def test_changelog_line_only_in_symmetric_mode():
    off = Params.from_dict(live())
    on = Params.from_dict(symmetric_live(1.75))
    assert SYMMETRIC_Z_CHANGELOG[0] not in rule_changelog(off) and SYMMETRIC_Z_CHANGELOG[0] in rule_changelog(on)
    assert SYMMETRIC_Z_CHANGELOG[0].startswith("- 2026-12-05: symmetric z. One bar Z") and "UTC" not in SYMMETRIC_Z_CHANGELOG[0]


def test_e2e_advance_then_confirm_and_merge_then_decay(tmp_path):
    """Three rounds via set-params: two advance; one merges at the next open's confirmation; then the bar decays."""
    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric"))
    world.controller.publisher = StorePublisher(world.store, "https://files.example")
    world.controller.head = HeadPublish(chain=ChainWriter(world.store))
    world.register(9, -0.5)
    world.round()  # one round under the old rule: no symmetric records at all
    assert world.controller.state.rounds[-1].sym_bar is None and "symmetric_z" not in mining(world)
    turn_on(world, 1.75)
    root = world.controller.state.head
    for uid, quality in ((1, 0.3), (2, 0.28)):
        world.register(uid, quality)
    advance = world.round()
    assert advance.sym_bar == 1.75 and advance.outcome == NULL and len(world.controller.state.candidates) == 2
    assert world.controller.state.head == root
    assert mining(world)["symmetric_z"]["bar"] == pytest.approx(1.575)
    assert_pair(world)
    llms = world.store.get(layout.LLMS_TXT).decode()
    assert "every entry at" in llms and "symmetric z" in llms and "2026-12-05: symmetric z." in llms
    world.register(3, -0.5)
    merge = world.round()
    assert merge.outcome == APPLIED and merge.sym_bar == pytest.approx(1.575)
    assert world.controller.state.head != root and world.controller.state.sym_k == 0
    assert mining(world)["symmetric_z"]["bar"] == 1.75
    assert_pair(world)
    world.register(4, -0.5)
    decay = world.round()
    assert decay.outcome == NULL and decay.sym_bar == 1.75 and world.controller.state.sym_k == 1
    assert mining(world)["symmetric_z"]["bar"] == pytest.approx(1.575)
    assert_pair(world)
