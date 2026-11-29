"""King prior pool: the same king's earlier sealed null-M samples pooled into its crown baseline (off by default)."""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import pytest

from sn120_v2 import anchors, layout, public, publisher, sim
from sn120_v2.canonical import digest, to_jsonable
from sn120_v2.errors import ConfigError, ContractError
from sn120_v2.judging import decide, estimate, king_luck_z, king_prior_of, score_confirmation, score_entry
from sn120_v2.king_prior import LOOKBACK_ROUNDS, eligible_prior_rounds, king_prior, with_king_prior
from sn120_v2.params import Params, Recipe
from sn120_v2.state import RoundRecord
from sn120_v2.types import BoxResult, Draw, RoundDecision, RoundTicket

sys.path.insert(0, str(Path(__file__).parent))
from test_anchors import (  # noqa: E402  the pre-anchor reference fixtures pin bytes from before this change too
    BASE_DECISION_DIGEST, BASE_PARAMS_HASH, BASE_TICKET_DIGEST, DEFAULT_PARAMS_HASH, _reference_round,
)

ARGMAX = dict(crown_gate="argmax_symmetric", z_bar=0.0, z_field_bar=99.0, min_scored_tasks=2)
POOL = dict(king_pool_max=4, king_pool_from_round="r000001")


def _draw(task_ids, anchor_ids=()):
    return Draw("snap", "seed", tuple(task_ids), (1.0,) * len(task_ids), tuple(anchor_ids), (0.9,) * len(anchor_ids))


# ---- params ----


def test_defaults_keep_every_params_hash_and_json():
    assert Params().params_hash == DEFAULT_PARAMS_HASH
    assert Params(king_pool_max=0, king_pool_from_round="").params_hash == DEFAULT_PARAMS_HASH
    assert not {"king_pool_max", "king_pool_from_round"} & set(Params().to_dict())
    argmax = Params(crown_gate="argmax_symmetric")
    assert Params(crown_gate="argmax_symmetric", king_pool_max=0).params_hash == argmax.params_hash


def test_enabled_changes_the_hash_and_roundtrips():
    params = Params(crown_gate="argmax_symmetric", **POOL)
    assert params.params_hash != Params(crown_gate="argmax_symmetric").params_hash
    data = params.to_dict()
    assert data["king_pool_max"] == 4 and data["king_pool_from_round"] == "r000001"
    assert Params.from_dict(data).params_hash == params.params_hash


@pytest.mark.parametrize("change", [
    dict(king_pool_max=-1), dict(king_pool_max=65), dict(king_pool_max=1.5), dict(king_pool_max=True),
    dict(king_pool_from_round="r1"), dict(king_pool_from_round="R000001"), dict(king_pool_from_round=7),
    dict(king_pool_max=4, king_pool_from_round=""),  # on needs a from-round
])
def test_params_are_validated(change):
    with pytest.raises(ConfigError):
        Params(crown_gate="argmax_symmetric", **change)


def test_pool_needs_the_symmetric_gate():
    with pytest.raises(ConfigError):
        Params(**POOL)  # field_median
    assert Params(crown_gate="argmax_symmetric", king_pool_max=64, king_pool_from_round="r000001").king_pool_max == 64
    assert Params(king_pool_from_round="r000009").king_pool_max == 0, "a from-round alone is inert"


# ---- draw ----


def test_old_draw_ticket_and_decision_keep_their_bytes(build):
    ticket, decision, params = _reference_round(build)
    assert ticket.digest() == BASE_TICKET_DIGEST and params.params_hash == BASE_PARAMS_HASH
    assert digest(to_jsonable(decision)) == BASE_DECISION_DIGEST
    assert "king_prior_passes" not in ticket.draw.to_dict() and "king_luck_z" not in decision.to_dict()
    assert all(e.score is None or "null_pooled_pass_rate" not in e.score.to_dict() for e in decision.entries)


def test_draw_prior_roundtrips_and_an_empty_prior_keeps_the_digest():
    draw = _draw(["a", "b", "c"])
    assert with_king_prior(draw, (0, 0, 0), (0, 0, 0)) is draw
    pinned = with_king_prior(draw, (1, 0, 2), (2, 0, 3))
    assert pinned.digest() != draw.digest() and Draw.from_dict(pinned.to_dict()) == pinned
    assert pinned.to_dict()["king_prior_rollouts"] == [2, 0, 3] and pinned.has_king_prior


@pytest.mark.parametrize("passes, rollouts", [
    ((1, 0), (2, 0)),            # not aligned with task_ids
    ((1, 0, 0), ()),             # only one side
    ((3, 0, 0), (2, 0, 0)),      # passes above rollouts
    ((-1, 0, 0), (1, 0, 0)),     # negative
    ((1.0, 0, 0), (2, 0, 0)),    # not an integer
])
def test_draw_refuses_a_malformed_prior(passes, rollouts):
    with pytest.raises(ContractError):
        Draw("s", "seed", ("a", "b", "c"), (1.0,) * 3, king_prior_passes=passes, king_prior_rollouts=rollouts)


def test_draw_refuses_a_prior_on_an_anchor():
    with pytest.raises(ContractError):
        Draw("s", "seed", ("a", "b", "c"), (1.0,) * 3, ("b",), (0.9,), king_prior_passes=(0, 1, 0), king_prior_rollouts=(0, 1, 0))


def test_gate_draw_cuts_anchors_out_of_the_prior():
    gate = Draw("s", "seed", tuple(f"t{i}" for i in range(4)), (2.0, 1.0, 1.0, 3.0))
    draw = anchors.interleave(gate, ["x", "y"], [0.9, 0.95])
    passes, rollouts = king_prior(draw.task_ids, draw.anchor_ids, [(_draw(["t0", "t1", "t2", "t3", "x"]), ("PFPPP", "PPFFP"))], 4)
    pinned = with_king_prior(draw, passes, rollouts)
    cut = anchors.gate_draw(pinned)
    assert cut.task_ids == gate.task_ids and cut.weights == gate.weights
    assert cut.king_prior_passes == (2, 1, 1, 1) and cut.king_prior_rollouts == (2, 2, 2, 2)


# ---- the counting helper ----


def test_counts_pass_fail_cap_and_skips_error_and_not_run():
    draw = _draw(["a", "b", "c", "d", "e"])
    passes, rollouts = king_prior(["a", "b", "c", "d", "e"], (), [(draw, ("PFCE-", "PPEC-"))], 8)
    assert passes == (2, 1, 0, 0, 0) and rollouts == (2, 2, 1, 1, 0)


def test_newest_first_cap_and_task_alignment_by_id():
    newest = _draw(["b", "a"])       # a different order: counted by task id, not position
    older = _draw(["a", "c", "b"])
    sources = [(newest, ("PF", "FF")), (older, ("PPP", "PPP", "PPP"))]
    passes, rollouts = king_prior(["a", "b", "c", "z"], (), sources, 3)
    # a: newest gives F,F; older adds one P to reach the cap 3. b: newest P,F; older one P. c: older only, 3 P.
    assert passes == (1, 2, 3, 0) and rollouts == (3, 3, 3, 0)
    assert king_prior(["a"], (), sources, 0) == ((0,), (0,)), "cap 0 is off"
    assert king_prior(["a"], (), list(reversed(sources)), 2) == ((2,), (2,)), "order decides which samples are kept"


def test_anchors_of_the_new_draw_get_nothing():
    passes, rollouts = king_prior(["a", "b"], ["b"], [(_draw(["a", "b"]), ("PP",))], 4)
    assert passes == (1, 0) and rollouts == (1, 0)


def _record(round_id, head="H", params_hash="P", settled=True):
    decision = RoundDecision(round_id, head, None, (), 1, 0.0, 0.0) if settled else None
    return RoundRecord(round_id, head, params_hash, "recipe", "seed", "snap", 1, 0, (), decision=decision)


def test_eligible_rounds_need_same_head_settled_and_from_round():
    rounds = [_record("r000001"), _record("r000002", head="OTHER"), _record("r000003", params_hash="Q"),
              _record("r000004"), _record("r000005", settled=False), _record("r000006")]
    got = [r.round_id for r in eligible_prior_rounds(rounds, "H", "r000002")]
    assert got == ["r000006", "r000004", "r000003"], "newest first; r000001 is before the from-round"
    assert eligible_prior_rounds(rounds, "OTHER-HEAD", "r000001") == [], "a new head has an empty prior"
    assert eligible_prior_rounds(rounds, "H", "") == []


def test_lookback_is_bounded():
    rounds = [_record(f"r{i:06d}") for i in range(1, 41)]
    got = eligible_prior_rounds(rounds, "H", "r000001")
    assert len(got) == LOOKBACK_ROUNDS == 24 and got[0].round_id == "r000040" and got[-1].round_id == "r000017"


def test_pool_identity_ignores_only_the_pool_params():
    off = Params(crown_gate="argmax_symmetric")
    on = Params(crown_gate="argmax_symmetric", **POOL)
    retuned = Params(crown_gate="argmax_symmetric", king_pool_max=64, king_pool_from_round="r000200")
    assert on.params_hash != off.params_hash
    assert on.pool_identity_hash() == off.pool_identity_hash() == retuned.pool_identity_hash() == off.params_hash
    assert Params(crown_gate="argmax_symmetric", z_bar=0.5, **POOL).pool_identity_hash() != on.pool_identity_hash()


# ---- scoring ----

NULL, LORA = ("PPFF", "PFFF"), ("PPPF",)
PRIOR = ((2, 0, 0, 0), (2, 2, 2, 0))


def test_score_entry_pools_the_prior_into_delta_only(build):
    params = build.params(n_tasks=4, **ARGMAX, **POOL, null_samples_per_task=2)
    fresh = score_entry((1.0,) * 4, NULL, LORA, params, n_total=4)
    pooled = score_entry((1.0,) * 4, NULL, LORA, params, n_total=4, king_prior=PRIOR)
    # fresh king [1, .5, 0, 0]; pooled king [(2+2)/4, (1+0)/4, 0/4, 0/2] = [1, .25, 0, 0]; LoRA [1, 1, 1, 0].
    assert fresh.delta == pytest.approx(0.375) and fresh.null_pooled_pass_rate is None
    d = [0.0, 0.75, 1.0, 0.0]
    delta = sum(d) / 4
    se = math.sqrt(4 / 3 * sum((x - delta) ** 2 for x in d)) / 4
    assert pooled.delta == pytest.approx(0.4375) == pytest.approx(delta)
    assert pooled.se == pytest.approx(se) and pooled.z == pytest.approx(delta / se)
    assert pooled.null_pass_rate == fresh.null_pass_rate == pytest.approx(0.375), "the reported king rate is fresh"
    assert pooled.null_pooled_pass_rate == pytest.approx(0.3125)
    assert (pooled.cap_rate, pooled.null_cap_rate, pooled.cover) == (fresh.cap_rate, fresh.null_cap_rate, fresh.cover)
    all_zero = score_entry((1.0,) * 4, NULL, LORA, params, n_total=4, king_prior=((0,) * 4, (0,) * 4))
    assert all_zero.delta == fresh.delta and all_zero.se == fresh.se


def test_king_luck_z_by_hand():
    # Prior tasks t0..t2: p = [.5, .5, 0]; fresh [1, .5, 0]. diff = 1/2 - 1/3; se = sqrt(.25 * 1 * 2) / 3.
    z = king_luck_z((1.0,) * 4, NULL, ((1, 1, 0, 0), (2, 2, 2, 0)))
    assert z == pytest.approx((1 / 6) / (math.sqrt(0.5) / 3))
    assert king_luck_z((1.0,) * 4, NULL, None) is None
    assert king_luck_z((1.0,) * 4, NULL, ((0,) * 4, (0,) * 4)) is None


def _pooled_round(build, **changes):
    params = build.params(n_tasks=4, **(ARGMAX | POOL | dict(null_samples_per_task=2) | changes))
    ticket = build.ticket(2, 4, params)
    ticket = dataclasses.replace(ticket, draw=with_king_prior(ticket.draw, *PRIOR))
    result = build.result(ticket, NULL, {0: LORA, 1: "PFFF"})
    return ticket, result


def test_decide_end_to_end_matches_the_hand_computation(build):
    ticket, result = _pooled_round(build)
    decision = decide([(ticket, result)])
    top, other = decision.entries
    assert top.score.delta == pytest.approx(0.4375) and decision.winner_queue_pos == 0
    # Entry 1: LoRA [1, 0, 0, 0] vs pooled [1, .25, 0, 0]: delta -0.0625 (fresh would be -0.125).
    assert other.score.delta == pytest.approx(-0.0625)
    assert decision.null_pass_rate == pytest.approx(0.375), "the decision's king rate stays fresh"
    assert decision.king_luck_z == pytest.approx(0.0), "all prior rates are 0 or 1: se 0"
    assert "king_luck_z" in decision.to_dict()


def test_a_prior_without_the_param_is_refused(build):
    ticket, result = _pooled_round(build)
    off = dataclasses.replace(ticket, params=build.params(n_tasks=4, **ARGMAX, null_samples_per_task=2))
    with pytest.raises(ContractError):
        decide([(off, build.result(off, NULL, {0: LORA, 1: "PFFF"}))])
    small = dataclasses.replace(ticket, params=build.params(n_tasks=4, **ARGMAX, null_samples_per_task=2,
                                                            king_pool_max=1, king_pool_from_round="r000001"))
    with pytest.raises(ContractError):
        decide([(small, build.result(small, NULL, {0: LORA, 1: "PFFF"}))])


def test_replicate_rederives_the_decision_from_the_ticket_and_the_public_round_file(build):
    """The prior lives in the ticket's draw: ``decide([(ticket, result)])`` needs no other input."""
    ticket, result = _pooled_round(build)
    decision = decide([(ticket, result)])
    stored = RoundTicket.from_json(ticket.to_json()), BoxResult.from_json(result.to_json())
    assert stored[0].digest() == ticket.digest() == result.ticket_digest
    assert decide([stored]) == decision and digest(to_jsonable(decide([stored]))) == digest(to_jsonable(decision))
    # The public round file's draw also carries the prior, so score_entry alone gives the winner's score again.
    record = RoundRecord(ticket.round_id, ticket.head.version_id, ticket.params.params_hash, ticket.params.recipe_id,
                         ticket.draw.round_seed, ticket.draw.snapshot_id, 4, 1000, (), decision=decision)
    report = json.loads(json.dumps(to_jsonable(public.round_report(record, [(ticket, result)]))))
    draw = Draw.from_dict(report["draw"])
    again = score_entry(draw.weights, report["null_outcomes"][ticket.box_id], report["winner_outcomes"], ticket.params,
                        n_total=4, king_prior=king_prior_of(draw))
    assert again == decision.winner.score
    assert report["king_luck_z"] == decision.king_luck_z


def test_confirmation_stays_fresh_paired(build):
    ticket, _ = _pooled_round(build)
    plain = build.ticket(2, 4, ticket.params)
    assert anchors.gate_draw(ticket.draw).weights == anchors.gate_draw(plain.draw).weights
    new, old = ("PPPF", "PPFF"), ("PFFF", "PFFF")
    with_prior = score_confirmation(anchors.gate_draw(ticket.draw).weights, new, old, z_bar=0.0)
    without = score_confirmation(anchors.gate_draw(plain.draw).weights, new, old, z_bar=0.0)
    assert with_prior == without


# ---- controller ----


def _world(tmp_path, **changes):
    params = sim.sim_params(**(dict(crown_gate="argmax_symmetric", z_bar=0.0, looks=(1.0,), n_tasks=48, min_scored_tasks=4,
                                    null_samples_per_task=2) | changes))
    world = sim.SimWorld(tmp_path, params)
    world.pool = world.pool[:80]  # small pool: rounds overlap on many tasks
    world.reopen()
    return world


def _null_rounds(world, n, first_uid=10):
    records = []
    for index in range(n):
        world.register(first_uid + index, -0.6)  # always loses: the head stays the same
        records.append(world.round())
        assert records[-1].outcome == "null"
    return records


def _ticket_of(world, record):
    return RoundTicket.from_json(world.store.get(layout.ticket(record.round_id, record.leases[0].lease_id)))


def _result_of(world, record):
    return BoxResult.from_json(world.store.get(layout.sealed_result(record.round_id, record.leases[0].lease_id)))


def test_controller_pins_the_prior_from_earlier_sealed_rounds(tmp_path):
    world = _world(tmp_path, **POOL)
    first, second, third = _null_rounds(world, 3)
    assert not _ticket_of(world, first).draw.has_king_prior, "no earlier round"
    draw = _ticket_of(world, third).draw
    sources = [(_ticket_of(world, r).draw, _result_of(world, r).null_outcomes) for r in (second, first)]
    assert draw.has_king_prior
    assert (draw.king_prior_passes, draw.king_prior_rollouts) == king_prior(draw.task_ids, draw.anchor_ids, sources, 4)
    score = next(e.score for e in third.decision.entries if e.score is not None)
    assert score.null_pooled_pass_rate is not None and third.decision.king_luck_z is not None
    report = json.loads(world.store.get(layout.round_file(third.round_id)))
    assert report["draw"]["king_prior_rollouts"] == list(draw.king_prior_rollouts)


def test_controller_from_round_and_off_leave_the_draw_alone(tmp_path):
    world = _world(tmp_path / "late", king_pool_max=4, king_pool_from_round="r000003")
    records = _null_rounds(world, 3)
    assert not any(_ticket_of(world, r).draw.has_king_prior for r in records), "r000001-2 are before the from-round"
    world = _world(tmp_path / "off")
    records = _null_rounds(world, 3)
    assert not any("king_prior_passes" in _ticket_of(world, r).draw.to_dict() for r in records)
    assert all(r.decision.king_luck_z is None for r in records)


def test_controller_opens_without_a_prior_when_a_read_fails(tmp_path, capsys):
    world = _world(tmp_path, **POOL)
    _null_rounds(world, 2)
    real = world.store.get

    def broken(key, *args, **kwargs):
        if key.endswith("/result.json"):
            raise OSError("store outage")
        return real(key, *args, **kwargs)

    world.store.get = broken
    opened = world.controller.state.round_seq
    world.register(30, -0.6)
    world.controller.open_round(world.clock(), "entropy-x")
    world.store.get = real
    record = world.controller.state.round
    assert record is not None and record.round_id == f"r{opened + 1:06d}"
    assert not _ticket_of(world, record).draw.has_king_prior
    assert "king prior unavailable" in capsys.readouterr().err


def test_enabling_the_pool_keeps_the_pre_enable_prior_but_another_change_resets_it(tmp_path):
    for label, extra, expect_prior in (("enable", {}, True), ("z_bar", dict(z_bar=0.25), False)):
        world = _world(tmp_path / label)
        (before,) = _null_rounds(world, 1)
        assert not _ticket_of(world, before).draw.has_king_prior and _ticket_of(world, before).params.king_pool_max == 0
        params = dataclasses.replace(world.params, king_pool_max=4, king_pool_from_round=before.round_id, **extra)
        world.controller.set_params(params, world.clock())  # the operator's params_set
        world.params = params
        world.reopen()
        (after,) = _null_rounds(world, 1, first_uid=20)
        ticket = _ticket_of(world, after)
        assert ticket.params.king_pool_max == 4 and ticket.params.params_hash != _ticket_of(world, before).params.params_hash
        if expect_prior:
            sources = [(_ticket_of(world, before).draw, _result_of(world, before).null_outcomes)]
            assert ticket.draw.has_king_prior, "enabling the pool alone keeps the immediately preceding round"
            assert (ticket.draw.king_prior_passes, ticket.draw.king_prior_rollouts) == \
                king_prior(ticket.draw.task_ids, ticket.draw.anchor_ids, sources, 4)
        else:
            assert not ticket.draw.has_king_prior, "any other param change empties the prior"


# ---- publication ----


def _render(tmp_path, **changes):
    params = sim.sim_params(**(ARGMAX | changes))
    snap = public.snapshot(sim.SimWorld(tmp_path / "world", params).controller.state, params, 1_800_000_000)
    mining, llms = publisher.render(snap, "https://files.example")
    return json.loads(mining), llms.decode(), params


def test_publication_off_has_no_pool_text_or_rows_but_the_changelog_line(tmp_path):
    line = next(line for line in publisher.RULE_CHANGELOG if "`king_pool_max`" in line)
    assert line.startswith("- 2026-11-29 / ") and "params hashes are unchanged while off" in line
    doc, text, params = _render(tmp_path)
    assert "King prior (crown scoring only)" not in text and "| `king_pool_" not in text
    assert not any(key.startswith("king_pool_") for key in doc["params"])
    assert " ".join(text.split()).count("- 2026-11-29 / `king_pool_max` + `king_pool_from_round`") == 1
    assert publisher.check_pair(json.dumps(doc).encode(), text.encode(), params) == []


def test_publication_on_states_the_rule_and_both_params(tmp_path):
    doc, text, params = _render(tmp_path, king_pool_max=6, king_pool_from_round="r000186")
    flat = " ".join(text.split())
    assert "- King prior (crown scoring only): at open, before any fresh sample of the round" in flat
    assert "up to `king_pool_max` (6)" in flat and "at least `king_pool_from_round` (r000186)" in flat
    assert f"last {LOOKBACK_ROUNDS} closed rounds" in flat
    assert "| `king_pool_max` | 6 |" in text and "| `king_pool_from_round` | r000186 |" in text
    assert doc["params"]["king_pool_max"] == 6
    assert publisher.check_pair(json.dumps(doc).encode(), text.encode(), params) == []
