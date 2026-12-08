"""SPRT running score (`sprt_alpha`): carry entries across rounds, crown on strong evidence, drop on weak.

Pure checks of ``sn120_v2.sprt`` and the params, then CPU rounds on ``SimWorld`` with the real store publisher, then a
fast Monte Carlo of ``ops/sprt_mc.py``. In the simulator a batch's ``quality`` sets its effect: 0.3 on 64 tasks gives
delta about 0.33 with se about 0.06; a negative quality a negative delta. The sim tests use a large ``sprt_delta1`` and no
shared noise so that a strong entry reaches the upper bound in its first round (and crowns in its second).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from sn120_v2 import layout, sprt
from sn120_v2.controller import HeadPublish
from sn120_v2.errors import V2Error
from sn120_v2.headchain import ChainWriter
from sn120_v2.params import Params
from sn120_v2.payout import paid_set
from sn120_v2.publisher import SPRT_CHANGELOG, StorePublisher, check_pair, rule_changelog
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.sprt import CARRIED, CROWNED, DROPPED, FAILED, MISSED, RESTARTED, SCORED, Config, Obs, Seat, Track, settle
from sn120_v2.state import APPLIED, NULL, load

V2 = Path(__file__).resolve().parents[1]
LIVE = V2 / "ops" / "trainer_options_params.json"
LIVE_HASH = "98e6733daf95232a1c028a3ddfaee29d1db75ad76517da87a985893a007c945f"
SPRT_LIVE_HASH = "c5f1dacabb2e5ddbb12030d3e57b2915d9d5cfde9928773c7e5ee3450ca63bd6"
GPU_CODE_DIGEST = "2f38961e9bdff064cf2c67ff67f8b7522a3f3d3148f620cf415d284458f721c4"
CFG = Config(alpha=0.08, beta=0.1, delta1=0.010, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0)
PUBLIC_CARRIED = {"uid", "first_round_id", "rounds", "score", "pooled_delta"}
SPRT_FIELDS = ("sprt_alpha", "sprt_beta", "sprt_delta1", "sprt_shared_sd", "sprt_min_rounds", "sprt_carry_cap", "sprt_clip_z")


# ------------------------------------------------------------------ bounds and the step


def test_bounds_for_the_live_numbers_and_in_general():
    assert CFG.upper == pytest.approx(2.4204, abs=5e-5) and CFG.lower == pytest.approx(-2.2192, abs=5e-5)
    for alpha, beta in ((0.05, 0.2), (0.01, 0.01), (0.3, 0.4)):
        upper, lower = sprt.bounds(alpha, beta)
        assert upper == pytest.approx(math.log((1 - beta) / alpha)) and lower == pytest.approx(math.log(beta / (1 - alpha)))


def test_step_at_se_one_percent_is_z_minus_a_half_over_1_36():
    for z in (-3.0, -0.5, 0.0, 0.5, 1.0, 2.5):
        assert sprt.llr_step(z * 0.01, 0.01, CFG) == pytest.approx((z - 0.5) / 1.36)


def test_step_with_another_se_and_shared_sd():
    d, se = 0.03, 0.02
    v = se ** 2 + 0.006 ** 2
    assert sprt.llr_step(d, se, CFG) == pytest.approx((0.010 / v) * ((d / se) * se - 0.005))
    no_shared = dataclasses.replace(CFG, shared_sd=0.0)
    assert sprt.llr_step(d, se, no_shared) == pytest.approx((0.010 / se ** 2) * (d - 0.005))
    with pytest.raises(ValueError):
        sprt.llr_step(0.1, 0.0, CFG)


def test_clip_a_z_of_22_contributes_as_4():
    assert sprt.llr_step(0.22, 0.01, CFG) == pytest.approx(sprt.llr_step(0.04, 0.01, CFG)) == pytest.approx(3.5 / 1.36)
    assert sprt.llr_step(-0.22, 0.01, CFG) == pytest.approx((-4.0 - 0.5) / 1.36)
    assert Track().scored(0.22, 0.01, CFG).last_z == pytest.approx(22.0)  # the shown z is the unclipped one


# ------------------------------------------------------------------ settle


def scored(pos: int, z: float, track: Track = Track(), first: str = "r000001", carried: bool | None = None) -> Seat:
    return Seat(pos, first, track, track.rounds > 0 if carried is None else carried, Obs(SCORED, z * 0.01, 0.01))


def by_pos(outcomes) -> dict[int, sprt.Outcome]:
    return {o.pos: o for o in outcomes}


def at(score: float, rounds: int, delta: float = 0.0) -> Track:
    return Track(score=score, rounds=rounds, sum_delta=delta * rounds, sum_var=rounds * 1e-4)


def test_between_the_bounds_carries_at_the_lower_bound_drops():
    out = by_pos(settle([scored(0, 1.0), scored(1, -3.0), scored(2, -1.0, at(-1.0, 1))], CFG))
    assert out[0].status == CARRIED and out[0].track.score == pytest.approx(0.5 / 1.36) and out[0].track.rounds == 1
    assert out[1].status == DROPPED and out[1].track.score <= CFG.lower and "lower bound" in out[1].reason
    assert out[2].track.score == pytest.approx(-1.0 - 1.5 / 1.36) and out[2].track.score > CFG.lower and out[2].status == CARRIED


def test_exactly_at_the_lower_bound_drops():
    track = at(CFG.lower - sprt.llr_step(0.01, 0.01, CFG), 1)
    (out,) = settle([scored(0, 1.0, track)], CFG)
    assert out.track.score == pytest.approx(CFG.lower) and out.status == DROPPED


def test_upper_bound_needs_the_minimum_rounds():
    (first,) = settle([scored(0, 4.0, first="r000001", carried=False)], CFG)
    assert first.track.score == pytest.approx(3.5 / 1.36) and first.track.score >= CFG.upper and first.track.rounds == 1
    assert first.status == CARRIED and "1 of 2 rounds" in first.reason
    (second,) = settle([scored(0, 1.0, first.track)], CFG)
    assert second.status == CROWNED and second.track.rounds == 2


def test_the_highest_score_crowns_the_other_ready_ones_restart():
    outs = by_pos(settle([scored(0, 2.0, at(2.0, 2)), scored(1, 2.0, at(3.0, 3)), scored(2, 1.0, at(0.5, 1))], CFG))
    assert outs[1].status == CROWNED
    assert outs[0].status == RESTARTED and outs[0].track == Track()
    assert outs[2].status == RESTARTED and outs[2].track == Track()
    assert sprt.crowned(list(outs.values())) == 1


def test_crown_ties_go_to_pooled_delta_then_first_round_then_position():
    same = at(3.0, 2, delta=0.02)
    higher_delta = at(3.0, 2, delta=0.03)
    assert sprt.crowned(settle([scored(0, 1.0, same), scored(1, 1.0, higher_delta)], CFG)) == 1
    assert sprt.crowned(settle([scored(0, 1.0, same, first="r000005"), scored(1, 1.0, same, first="r000002")], CFG)) == 1
    assert sprt.crowned(settle([scored(3, 1.0, same), scored(2, 1.0, same)], CFG)) == 2


def test_a_crowned_round_restarts_every_survivor_and_drops_the_weak():
    outs = by_pos(settle([scored(0, 2.0, at(3.0, 2)), scored(1, 0.5, at(1.0, 3)), scored(2, -4.0, at(-1.0, 2))], CFG))
    assert outs[0].status == CROWNED and outs[1].status == RESTARTED and outs[2].status == DROPPED


def test_seat_cap_keeps_the_top_four_of_six_and_drops_the_rest():
    seats = [scored(pos, 0.5, at(score, 1)) for pos, score in enumerate((0.1, 1.0, -0.5, 0.8, 1.5, -1.0))]
    outs = by_pos(settle(seats, CFG))
    kept = sorted((pos for pos, o in outs.items() if o.status == CARRIED), key=lambda pos: -outs[pos].track.score)
    assert kept == [4, 1, 3, 0]
    assert {pos for pos, o in outs.items() if o.status == DROPPED} == {2, 5}
    assert all(sprt.OVER_CAP in outs[pos].reason for pos in (2, 5))


def test_gate_failure_drops_and_no_decision_keeps_score_then_drops_after_two():
    track = at(1.2, 2)
    outs = by_pos(settle([Seat(0, "r1", track, True, Obs(FAILED, reason="its cap-hit rate is too high")),
                          Seat(1, "r1", track, True, Obs(MISSED, reason="not trained")),
                          Seat(2, "r2", Track(), False, Obs(MISSED, reason="not trained"))], CFG))
    assert outs[0].status == DROPPED and outs[0].reason == "dropped: its cap-hit rate is too high"
    assert outs[1].status == CARRIED and outs[1].track.score == 1.2 and outs[1].track.rounds == 2 and outs[1].track.misses == 1
    assert 2 not in outs, "a new entry with no decision has no outcome; it goes back to the queue"
    (again,) = settle([Seat(1, "r1", outs[1].track, True, Obs(MISSED, reason="not trained"))], CFG)
    assert again.status == DROPPED and "2 rounds in a row" in again.reason
    (scored_again,) = settle([scored(1, 1.0, outs[1].track)], CFG)
    assert scored_again.track.misses == 0, "a scored round resets the count of missed rounds"


def test_no_decision_round_keeps_every_carried_score():
    outs = sprt.no_decision([(0, "r1", at(1.0, 2)), (1, "r1", at(-0.4, 1))], "the round was abandoned", CFG)
    assert [(o.status, o.track.score, o.track.rounds, o.track.misses) for o in outs] == [(CARRIED, 1.0, 2, 1), (CARRIED, -0.4, 1, 1)]


def test_journal_row_round_trip():
    (out,) = settle([scored(0, 1.0, at(0.3, 1, 0.01))], CFG)
    row = sprt.outcome_row(out)
    assert sprt.row_track(json.loads(json.dumps(row))) == out.track and row["queue_pos"] == 0 and row["status"] == CARRIED


# ------------------------------------------------------------------ params


def live() -> dict:
    return json.loads(LIVE.read_text())


def sprt_live(**more) -> dict:
    raw = live() | {"sprt_alpha": 0.08, "confirm_next_round": False, "merge_after_confirm": False}
    raw.pop("z_crown")
    return raw | more


def test_live_params_hash_is_unchanged_and_the_sprt_fields_are_left_out_at_default():
    params = Params.from_dict(live())
    assert params.params_hash == LIVE_HASH and not params.sprt
    assert not set(SPRT_FIELDS) & set(params.to_dict()) and set(SPRT_FIELDS) <= set(Params.LEFT_OUT_AT_DEFAULT)


def test_sprt_live_params_hash_the_same_from_both_decoders():
    raw = sprt_live()
    stored, public = Params.from_dict(raw), Params.from_public_dict(raw)
    assert stored.params_hash == public.params_hash == SPRT_LIVE_HASH
    assert {k: v for k, v in stored.to_dict().items() if k.startswith("sprt_")} == {"sprt_alpha": 0.08}
    assert stored.sprt_config() == CFG


@pytest.mark.parametrize("change, words", [
    ({"crown_gate": "king"}, "argmax_symmetric"),
    ({"confirm_next_round": True}, "confirm_next_round"),
    ({"merge_after_confirm": True, "confirm_next_round": True}, ""),
    ({"z_crown": 1.5}, "z_crown"),
    ({"sprt_alpha": 0.0}, "sprt_alpha"),
    ({"sprt_alpha": 0.5}, "sprt_alpha"),
    ({"sprt_beta": 0.0}, "sprt_beta"),
    ({"sprt_beta": 0.5}, "sprt_beta"),
    ({"sprt_delta1": 0.0}, "sprt_delta1"),
    ({"sprt_shared_sd": -0.001}, "sprt_shared_sd"),
    ({"sprt_min_rounds": 0}, "sprt_min_rounds"),
    ({"sprt_carry_cap": 0}, "sprt_carry_cap"),
    ({"sprt_carry_cap": 6}, "sprt_carry_cap"),
    ({"sprt_clip_z": 0.0}, "sprt_clip_z"),
    ({"sprt_alpha": math.inf}, ""),
    ({"sprt_alpha": math.nan}, ""),
])
def test_invalid_sprt_params_are_refused(change, words):
    with pytest.raises(V2Error, match=words or None):  # a non-finite number fails at decoding, the rest at validation
        Params.from_dict(sprt_live(**change))


def test_gpu_code_digest_is_unchanged():
    out = subprocess.run([sys.executable, "-m", "sn120_v2.gpu.plan"], cwd=V2, capture_output=True, text=True, timeout=300)
    assert GPU_CODE_DIGEST in out.stdout + out.stderr


def test_changelog_line_only_in_sprt_mode():
    off, on = Params.from_dict(live()), Params.from_dict(sprt_live())
    assert SPRT_CHANGELOG[0] not in rule_changelog(off) and SPRT_CHANGELOG[0] in rule_changelog(on)
    assert SPRT_CHANGELOG[0] == (
        "- 2026-12-05: SPRT running score. Each entry keeps a running score over the rounds it plays (trained again on the "
        "king and scored on fresh tasks each round). It crowns when the score reaches the upper bound after at least 2 "
        "rounds, is dropped when it reaches the lower bound, and otherwise carries to the next round, taking one of up to "
        "4 carried seats. On a crown the other carried entries restart against the new king. The crown pays immediately; "
        "there is no separate confirm round.")


# ------------------------------------------------------------------ rounds


def sprt_world(tmp_path: Path, publish: bool = True, delta1: float = 0.05, **changes) -> SimWorld:
    world = SimWorld(tmp_path / "world", sim_params(**({"crown_gate": "argmax_symmetric", "batch_cap": 6} | changes)))
    if publish:
        world.controller.publisher = StorePublisher(world.store, "https://files.example")
        world.controller.head = HeadPublish(chain=ChainWriter(world.store))
    turn_on(world, delta1)
    return world


def turn_on(world: SimWorld, delta1: float = 0.05, **more) -> None:
    on = dataclasses.replace(world.controller.params, sprt_alpha=0.08, sprt_delta1=delta1, sprt_shared_sd=0.0, **more)
    world.controller.set_params(on, world.clock())
    world.params = world.controller.params


def mining(world: SimWorld) -> dict:
    return json.loads(world.store.get(layout.MINING_JSON))


def assert_pair(world: SimWorld) -> None:
    assert check_pair(world.store.get(layout.MINING_JSON), world.store.get(layout.LLMS_TXT)) == []


def settled(record) -> dict[int, dict]:
    return {row["uid"]: row for row in record.sprt_settled}


def seated(record) -> list[tuple[int, int]]:
    return sorted((entry.queue_pos, entry.reg.uid) for lease in record.leases for entry in lease.entries)


def public_keys(world: SimWorld) -> list[str]:
    root = Path(world.store.root if hasattr(world.store, "root") else world.root / "store")
    return [str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and str(path.relative_to(root)).startswith("public/")]


def public_bytes(world: SimWorld) -> list[bytes]:
    root = Path(world.store.root if hasattr(world.store, "root") else world.root / "store")
    return [(root / key).read_bytes() for key in public_keys(world)]


def test_set_params_refuses_to_turn_on_while_a_crown_is_pending(tmp_path):
    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric", batch_cap=6, confirm_next_round=True,
                                                    merge_after_confirm=True))
    world.register(1, 0.3)
    world.round()
    assert world.controller.state.pending_king is not None
    on = dataclasses.replace(world.controller.params, sprt_alpha=0.08, confirm_next_round=False, merge_after_confirm=False)
    with pytest.raises(V2Error, match="pending"):
        world.controller.set_params(on, world.clock())
    assert not world.controller.params.sprt


def test_round_steps_follow_the_pure_rule_and_the_journal_replays(tmp_path):
    world = sprt_world(tmp_path, publish=False)
    for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
        world.register(uid, quality)
    record = world.round()
    rows = {e.uid: e for e in record.decision.entries}
    cfg = world.params.sprt_config()
    for uid, row in settled(record).items():
        assert row["score"] == pytest.approx(sprt.llr_step(rows[uid].score.delta, rows[uid].score.se, cfg))
        assert row["rounds"] == 1 and row["first_round_id"] == record.round_id
    assert settled(record)[3]["status"] == DROPPED and "lower bound" in settled(record)[3]["reason"]
    assert {c.uid for c in world.controller.state.carried} == {1, 2}
    assert world.reopen().state.carried == world.controller.state.carried


def test_e2e_carry_drop_crown_pays_at_once_and_restart(tmp_path):
    """Via set-params: one round under the old rule, then carry and drop, a crown that pays in its round with a restart,
    and a round after the crown against the new king."""
    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric", batch_cap=6))
    world.controller.publisher = StorePublisher(world.store, "https://files.example")
    world.controller.head = HeadPublish(chain=ChainWriter(world.store))
    world.register(9, -0.5)
    old = world.round()
    assert not old.sprt and "sprt" not in mining(world) and "sprt" not in old.to_dict()
    turn_on(world)
    root = world.controller.state.head
    for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
        world.register(uid, quality)
    first = world.round()
    assert first.sprt and first.outcome == NULL and world.controller.state.head == root
    assert {uid: row["status"] for uid, row in settled(first).items()} == {1: CARRIED, 2: CARRIED, 3: DROPPED}
    assert settled(first)[1]["score"] >= world.params.sprt_config().upper, "at the upper bound after one round: carried"
    shown = mining(world)
    assert [row["uid"] for row in shown["sprt"]["carried"]] == [1, 2] and all(set(r) == PUBLIC_CARRIED for r in shown["sprt"]["carried"])
    assert shown["sprt"]["A"] == pytest.approx(2.4204, abs=5e-5) and shown["sprt"]["B"] == pytest.approx(-2.2192, abs=5e-5)
    assert [row["uid"] for row in shown["queue"]["carried"]] == [1, 2]
    assert_pair(world)
    llms = world.store.get(layout.LLMS_TXT).decode()
    assert " ".join(SPRT_CHANGELOG[0].split()) in " ".join(llms.split()) and "SPRT running score" in llms and "2.4204" in llms and "-2.2192" in llms
    assert "symmetric z" not in llms and "z_sym" not in llms
    world.register(4, -0.5)
    turns = len(world.controller.state.turn_times)
    crown = world.round()
    assert seated(crown) == [(0, 1), (1, 2), (2, 4)], "carried entries first, highest score first; the queue fills the rest"
    assert len(world.controller.state.turn_times) == turns + 1, "only the new queue entry is charged a turn"
    found = settled(crown)
    assert found[1]["status"] == CROWNED and found[1]["rounds"] == 2
    assert found[2]["status"] == RESTARTED and found[2]["score"] == 0 and found[2]["rounds"] == 0
    assert found[4]["status"] == DROPPED
    state = world.controller.state
    assert crown.outcome == APPLIED and crown.decision.winner.uid == 1 and state.head != root
    assert [(k.uid, k.round_id) for k in state.kings] == [(1, crown.round_id)]
    assert [k.uid for k in paid_set(state.kings, state.null_rounds, world.params)] == [1]
    assert [(c.uid, c.rounds, c.score, c.first_round_id) for c in state.carried] == [(2, 0, 0.0, first.round_id)]
    crown_head = state.head.version_id
    view = mining(world)["history"][-1]["sprt"]
    assert {row["uid"]: row["status"] for row in view["results"]} == {1: CROWNED, 2: RESTARTED, 4: DROPPED}
    assert all("hotkey" not in row and "uri" not in row and "batch_sha256" not in row for row in view["results"])
    assert_pair(world)
    world.register(5, -0.5)
    after = world.round()
    assert seated(after)[0] == (0, 2) and settled(after)[2]["rounds"] == 1, "the restarted entry plays against the new king"
    assert after.head_version_id == crown_head and crown_head != root.version_id, "the round after the crown plays against the new king"
    assert_pair(world)
    again = world.reopen().state
    assert (again.carried, again.rounds, again.kings) == (state.carried, world.controller.state.rounds, world.controller.state.kings)


def test_seat_cap_six_alive_top_four_carry_and_new_seats_fill_the_rest(tmp_path):
    world = sprt_world(tmp_path, publish=False, delta1=0.01)
    for uid in range(1, 7):
        world.register(uid, 0.02 + 0.005 * uid)
    first = world.round()
    found = settled(first)
    alive = sorted((row for row in found.values() if row["status"] == CARRIED), key=lambda row: -row["score"])
    over = [row for row in found.values() if row["reason"] == f"dropped: {sprt.OVER_CAP}"]
    assert len(alive) == 4 and len(alive) + len(over) == 6, found
    assert min(row["score"] for row in alive) >= max(row["score"] for row in over)
    assert [c.uid for c in world.controller.state.carried] == [row["uid"] for row in alive]
    for uid in (7, 8, 9):
        world.register(uid, -0.5)
    world.register(alive[0]["uid"], 0.3, block=5000)  # the same hotkey on a new registration waits
    second = world.round()
    seats = seated(second)
    assert [uid for _, uid in seats[:4]] == [row["uid"] for row in alive] and [uid for _, uid in seats[4:]] == [7, 8]
    assert all(entry.reg.registration_block != 5000 for lease in second.leases for entry in lease.entries)


def test_infra_no_decision_keeps_score_and_two_in_a_row_drop(tmp_path):
    world = sprt_world(tmp_path, publish=False)
    world.register(1, 0.03)
    world.register(2, -0.5)
    first = world.round()
    kept = settled(first)[1]
    assert kept["status"] == CARRIED
    world.trainer.fail_hotkeys.add("hk1")
    world.register(3, -0.5)
    second = world.round()
    row = settled(second)[1]
    assert row["status"] == CARRIED and (row["score"], row["rounds"], row["misses"]) == (kept["score"], kept["rounds"], 1)
    world.register(4, -0.5)
    third = world.round()
    assert settled(third)[1]["status"] == DROPPED and "2 rounds in a row" in settled(third)[1]["reason"]
    assert all(c.uid != 1 for c in world.controller.state.carried) and all(k.uid != 1 for k in world.controller.state.kings)


def test_gate_failure_drops_an_entry_with_its_reason(tmp_path):
    world = sprt_world(tmp_path, publish=False)
    world.register(1, 0.7, cap_rate=0.4)  # a strong effect above the cap-hit limit
    world.register(2, 0.3)
    record = world.round()
    row = settled(record)[1]
    assert row["status"] == DROPPED and row["reason"].startswith("dropped: ") and "cap" in row["reason"]
    assert [c.uid for c in world.controller.state.carried] == [2]


def test_missing_or_changed_pinned_copy_is_dropped_with_a_public_reason(tmp_path):
    world = sprt_world(tmp_path)
    world.register(1, 0.3)
    world.register(2, 0.29)
    world.round()
    pins = {c.uid: c.batch.uri for c in world.controller.state.carried}
    assert all(uri.startswith("private/sprt/") for uri in pins.values())
    world.store.delete(pins[1]) if hasattr(world.store, "delete") else (world.root / "store" / pins[1]).unlink()
    world.store.put(pins[2], b"changed bytes")
    world.register(3, -0.5)
    second = world.round()
    assert second.carried == () and world.controller.state.carried == [] and world.controller.state.kings == []
    shown = mining(world)["sprt"]
    assert shown["carried"] == [] and shown["dropped_at_open"] == []  # shown once, by the round that opened after them
    dropped = mining(world)["history"][-1]["sprt"]["dropped_at_open"]
    assert sorted(row["uid"] for row in dropped) == [1, 2]
    assert all(set(row) == PUBLIC_CARRIED | {"at_round_id", "reason"} and "sha256" in row["reason"] for row in dropped)
    assert all(row["at_round_id"] == second.round_id for row in dropped)
    state = load(world.root / "journal.jsonl")
    assert state.carried == [] and state.kings == []


def test_carried_batches_and_loras_stay_private_until_crowned(tmp_path):
    world = sprt_world(tmp_path)
    world.register(1, 0.3)
    world.register(2, 0.03)
    first = world.round()
    batches = {c.uid: world.store.get(c.batch.uri) for c in world.controller.state.carried}
    loras = {e.uid: e.lora_hash for e in first.decision.entries}
    published = public_bytes(world)
    assert set(batches) == {1, 2} and not any(raw in published for raw in batches.values())
    assert not any(key.startswith(layout.public_lora_prefix(lora)) for lora in loras.values() if lora for key in public_keys(world))
    assert not world.store.exists(layout.winner_batch(first.round_id))
    world.register(3, -0.5)
    crown = world.round()
    assert crown.decision.winner.uid == 1
    published = public_bytes(world)
    assert batches[1] in published and world.store.exists(layout.winner_batch(crown.round_id))
    assert batches[2] not in published, "a restarted entry stays private"
    other = [e.lora_hash for e in crown.decision.entries if e.uid == 2] + [loras[2]]
    assert not any(key.startswith(layout.public_lora_prefix(lora)) for lora in other if lora for key in public_keys(world))


def test_turning_off_between_rounds_drops_the_carried_entries_unpaid(tmp_path):
    world = sprt_world(tmp_path, publish=False)
    world.register(1, 0.03)
    world.round()
    assert world.controller.state.carried
    world.controller.set_params(dataclasses.replace(world.controller.params, sprt_alpha=None), world.clock())
    assert world.controller.state.carried == [] and world.controller.state.kings == []
    world.register(2, -0.5)
    assert not world.round().sprt


def test_every_journal_fixture_replays_with_the_mode_off():
    journals = sorted((V2 / "tests").rglob("journal.jsonl"))
    assert journals
    for path in journals:
        state = load(path)
        assert state.carried == [] and state.sprt_pending_drops == []
        assert state.params is None or not state.params.sprt
        assert all(not record.sprt and record.carried == () and record.sprt_settled is None for record in state.rounds)


# ------------------------------------------------------------------ Monte Carlo (ops/sprt_mc.py)


def mc():
    spec = importlib.util.spec_from_file_location("sprt_mc", V2 / "ops" / "sprt_mc.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_monte_carlo_fast_bands():
    module = mc()
    cfg = Config(**module.LIVE)
    spec = module.report(module.simulate(20_000, 7, cfg, **module.MODEL))
    assert 0.50 <= spec["P(crown | mu=1.0)"] <= 0.72
    assert spec["P(crown | mu=1.5)"] >= 0.75
    assert spec["null crowns per null entry"] <= 0.022
    assert 3.7 <= spec["mean carried seats"] <= 4.0
    assert 3.5 <= spec["mean rounds to crown at mu=1.0 (k at the crown)"] <= 6.5
    # The operator's reference false-positive rate (1.4-1.5% per null entry) is the narrow-prior model (mu sd 0.08).
    narrow = module.report(module.simulate(20_000, 7, cfg, **(module.MODEL | {"mu_sd": 0.08})))
    assert 0.008 <= narrow["null crowns per null entry"] <= 0.022
    assert 0.50 <= narrow["P(crown | mu=1.0)"] <= 0.72
