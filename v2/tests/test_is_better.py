"""The is-better crown test: the normal-mixture SPRT on the running edge (``sprt_test`` = mixture), mode-gated.

The Wald SPRT (``tests/test_sprt.py``) stays the default; this module checks the mixture statistic, the settle rule
under it, the transition from a Wald journal written before (I, Y) were kept, the public text and the params hashes.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from sn120_v2 import layout, sprt
from sn120_v2.canonical import digest, to_jsonable
from sn120_v2.controller import HeadPublish
from sn120_v2.errors import JournalCorrupt, V2Error
from sn120_v2.headchain import ChainWriter
from sn120_v2.params import Params
from sn120_v2.payout import paid_set
from sn120_v2.publisher import IS_BETTER_CHANGELOG, SPRT_CHANGELOG, StorePublisher, check_pair, llms_text, rule_changelog
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.sprt import (CARRIED, CROWNED, DROPPED, FAILED, MISSED, MIXTURE, RESTARTED, SCORED, Config, Obs, Seat, Track,
                           log_phi, mixture_minus, mixture_plus, settle)
from sn120_v2.state import APPLIED, NULL, load

V2 = Path(__file__).resolve().parents[1]
LIVE = V2 / "tests" / "fixtures" / "sprt_live_params.json"
SPRT_LIVE_HASH = "c5f1dacabb2e5ddbb12030d3e57b2915d9d5cfde9928773c7e5ee3450ca63bd6"
GPU_CODE_DIGEST = "2f38961e9bdff064cf2c67ff67f8b7522a3f3d3148f620cf415d284458f721c4"
# sprt_beta 0.10 is the default
GO_LIVE = {"sprt_test": "mixture", "sprt_alpha": 0.292, "sprt_tau": 0.005, "sprt_max_rounds": 4, "sprt_futility_rounds": 2,
           "sprt_futility_edge": 0.0025}
GO_LIVE_HASH = "7aa16bdbe9f5e1247dfd98f6664142e4f4ca59e0ae1f34f91290c375d9c77458"
OLD_GO_LIVE_HASH = "5ccd8e2d6470a31c886b48c76c4b7d3e8e13f02189fb5d9e545173f85368aa7f"  # alpha 0.2276, no limit, no early drop
NEW_FIELDS = {"sprt_test", "sprt_tau", "sprt_max_rounds", "sprt_futility_rounds", "sprt_futility_edge"}
WALD = Config(alpha=0.08, beta=0.1, delta1=0.010, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0)
MIX = Config(alpha=0.2276, beta=0.1, delta1=0.010, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0, test=MIXTURE, tau=0.005)
# With the shared sd 0.006 of the go-live numbers one round cannot reach the crown bound; without it, one round can.
MIX0 = dataclasses.replace(MIX, shared_sd=0.0)
PUBLIC_CARRIED = {"uid", "first_round_id", "rounds", "score", "pooled_delta"}
FIXTURE = V2 / "tests" / "fixtures" / "sprt_wald_base.journal.jsonl"  # written by the code before this change (Wald)
FIXTURE_ROWS = V2 / "tests" / "fixtures" / "sprt_wald_base_rows.json"
# The state digests of the journal fixtures, computed with the code before this change (``state_digest`` below).
BASE_DIGESTS = {
    "fixtures/sprt_wald_base.journal.jsonl": "cb8b66d415fcade66da5177f22227f1f9cf8e77752e25ebc7f6ebf786bb29cf1",
    "data/state_515d7e9f/idle/journal.jsonl": "2721af0807370f1cc2fbea39a5f668b284bfbf4f5f8dd111278bc4fd42e4567d",
    "data/state_515d7e9f/open_round/journal.jsonl": "2721af0807370f1cc2fbea39a5f668b284bfbf4f5f8dd111278bc4fd42e4567d",
}


# ------------------------------------------------------------------ the statistic


def integral(y: float, i: float, tau: float, sign: int) -> float:
    """ln of the half-normal mixture of exp(theta * Y - theta^2 I / 2) over sign * theta > 0, by Simpson's rule."""
    a = 1 + tau * tau * i
    centre, width = max(0.0, sign * tau * tau * y / a), tau / math.sqrt(a)
    top = centre + 12 * width + 12 * tau
    n = 20_000
    h = top / n
    exps = []
    for j in range(n + 1):
        t = j * h
        exps.append(sign * t * y - t * t * i / 2 - t * t / (2 * tau * tau))
    peak = max(exps)
    total = sum((1 if j in (0, n) else 4 if j % 2 else 2) * math.exp(e - peak) for j, e in enumerate(exps)) * h / 3
    return peak + math.log(total * 2 / (tau * math.sqrt(2 * math.pi)))


@pytest.mark.parametrize("y, i", [(0.0, 0.0), (0.0, 5_000.0), (120.0, 6_000.0), (-80.0, 4_000.0), (400.0, 30_000.0),
                                  (-400.0, 30_000.0), (35.0, 900.0)])
def test_m_plus_and_m_minus_match_numerical_integration(y, i):
    assert mixture_plus(y, i, 0.005) == pytest.approx(integral(y, i, 0.005, +1), abs=1e-6)
    assert mixture_minus(y, i, 0.005) == pytest.approx(integral(y, i, 0.005, -1), abs=1e-6)
    assert mixture_plus(0.0, 0.0, 0.005) == pytest.approx(0.0, abs=1e-15), "no evidence: M+ = M- = 0"


def test_large_y_is_finite_and_monotone():
    for y in (1e3, 1e5, 1e7, 1e9):
        plus, minus = mixture_plus(y, 1e4, 0.005), mixture_minus(y, 1e4, 0.005)
        assert math.isfinite(plus) and math.isfinite(minus) and plus > 0 > minus
        assert mixture_plus(-y, 1e4, 0.005) == pytest.approx(minus, rel=1e-12)
    values = [mixture_plus(y, 5_000.0, 0.005) for y in range(-20_000, 20_001, 50)]
    assert all(b > a for a, b in zip(values, values[1:])), "M+ rises with Y"


def test_log_phi_is_stable_and_continuous_at_the_switch():
    for x in (-5.0, -1.0, 0.0, 2.0, 8.0):
        assert log_phi(x) == pytest.approx(math.log(0.5 * math.erfc(-x / math.sqrt(2))), rel=1e-12)
    assert log_phi(-30.0 + 1e-9) == pytest.approx(log_phi(-30.0 - 1e-9), rel=1e-9)
    assert log_phi(-1e6) == pytest.approx(-0.5e12 - math.log(1e6) - 0.5 * math.log(2 * math.pi), rel=1e-12)
    for x in (-29.0, -30.5, -45.0):  # the tail series against mpmath-free high-precision: erfc in log space via the series is continuous
        assert math.isfinite(log_phi(x))
    assert log_phi(40.0) == 0.0 or abs(log_phi(40.0)) < 1e-300


def test_bounds_of_the_go_live_numbers():
    assert MIX.crown_bound == pytest.approx(1.48017, abs=1e-5) and MIX.drop_bound == pytest.approx(2.30259, abs=1e-5)


def test_clip_a_z_of_22_contributes_as_4():
    w, wd = sprt.evidence_step(0.22, 0.01, MIX)
    v = 0.01 ** 2 + 0.006 ** 2
    assert w == pytest.approx(1 / v) and wd == pytest.approx(4 * 0.01 / v)
    assert sprt.evidence_step(-0.22, 0.01, MIX)[1] == pytest.approx(-4 * 0.01 / v)


# ------------------------------------------------------------------ the settle rule under the mixture


def ev(y: float, i: float, rounds: int, score: float = 0.0, delta: float | None = None) -> Track:
    """A track with evidence (I, Y) after ``rounds`` rounds; pooled delta Y / I unless given."""
    pooled = y / i if delta is None and i else (delta or 0.0)
    return Track(score=score, rounds=rounds, sum_delta=pooled * rounds, sum_var=0.0001 * rounds, sum_w=i, sum_wd=y)


def seat(pos: int, d: float, track: Track = Track(), first: str = "r000001", se: float = 0.01, carried: bool | None = None) -> Seat:
    return Seat(pos, first, track, track.rounds > 0 if carried is None else carried, Obs(SCORED, d, se))


def by_pos(outcomes) -> dict[int, sprt.Outcome]:
    return {o.pos: o for o in outcomes}


def round_one(d: float) -> Track:
    return settle([seat(0, d)], MIX)[0].track


def test_crown_at_the_bound_needs_two_rounds_not_one():
    first = settle([seat(0, 0.04)], MIX0)[0]
    assert first.track.plus(MIX0) >= MIX0.crown_bound and first.status == CARRIED and "1 of 2 rounds" in first.reason
    second = settle([seat(0, 0.04, first.track)], MIX0)[0]
    assert second.status == CROWNED and second.track.rounds == 2 and "crown bound" in second.reason


def test_crown_exactly_at_the_threshold():
    w, _ = sprt.evidence_step(0.0, 0.01, MIX)
    i = 2 * w
    lo, hi = 0.0, 1_000.0  # Y at which M+ is just at the crown bound after two rounds
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if mixture_plus(mid, i, MIX.tau) >= MIX.crown_bound else (mid, hi)
    before = ev(hi - w * 0.0, w, 1)  # one round of evidence; the second round adds d = 0
    before = dataclasses.replace(before, sum_wd=hi)
    out = settle([seat(0, 0.0, before)], MIX)[0]
    assert out.track.plus(MIX) >= MIX.crown_bound and out.status == CROWNED
    below = dataclasses.replace(before, sum_wd=lo - 1e-6)
    assert settle([seat(0, 0.0, below)], MIX)[0].status == CARRIED


def test_the_highest_m_plus_crowns_the_other_ready_ones_restart():
    a, b, c = round_one(0.04), round_one(0.05), round_one(0.002)
    out = by_pos(settle([seat(0, 0.04, a, "r000001"), seat(1, 0.06, b, "r000002"), seat(2, 0.0, c, "r000003")], MIX))
    assert out[1].status == CROWNED
    assert out[0].status == RESTARTED and out[0].track == Track() and out[2].status == RESTARTED
    assert "restarted against the new king" in out[0].reason


def test_restart_resets_s_k_i_and_y():
    ready = round_one(0.05)
    weak = dataclasses.replace(round_one(0.01), score=1.7)
    out = by_pos(settle([seat(0, 0.05, ready), seat(1, 0.01, weak, "r000002")], MIX))
    assert out[0].status == CROWNED and out[1].status == RESTARTED
    assert (out[1].track.score, out[1].track.rounds, out[1].track.sum_w, out[1].track.sum_wd) == (0.0, 0, 0.0, 0.0)


def test_mirror_drop_at_the_drop_bound():
    out = settle([seat(0, -0.03, se=0.005)], MIX0)[0]
    assert out.track.minus(MIX0) >= MIX0.drop_bound and out.status == DROPPED and "drop bound" in out.reason
    near = settle([seat(0, -0.004)], MIX0)[0]
    assert near.track.minus(MIX0) < MIX0.drop_bound and near.status == CARRIED
    one = settle([seat(0, -0.03, se=0.005)], MIX)[0]  # with the shared sd: one round is not enough, two are
    assert one.status == CARRIED and settle([seat(0, -0.03, one.track, se=0.005)], MIX)[0].status == DROPPED


def test_carry_keeps_i_y_and_k():
    first = settle([seat(0, 0.005)], MIX)[0]
    second = settle([seat(0, 0.004, first.track)], MIX)[0]
    w, wd = sprt.evidence_step(0.004, 0.01, MIX)
    assert second.status == CARRIED and second.track.rounds == 2
    assert second.track.sum_w == pytest.approx(first.track.sum_w + w) and second.track.sum_wd == pytest.approx(first.track.sum_wd + wd)


def test_over_the_cap_the_weakest_by_m_plus_is_dropped():
    # six alive entries, none at a bound: the four highest M+ carry; the order is by M+, not by the Wald S
    tracks = [dataclasses.replace(round_one(0.002 * k), score=-float(k)) for k in range(6)]
    seats = [seat(k, 0.002 * k, tracks[k], f"r00000{k + 1}") for k in range(6)]
    out = by_pos(settle(seats, MIX))
    assert all(o.status in (CARRIED, DROPPED) for o in out.values())
    kept = sorted((k for k, o in out.items() if o.status == CARRIED), key=lambda k: -out[k].track.plus(MIX))
    assert kept == [5, 4, 3, 2] and {k for k, o in out.items() if o.status == DROPPED} == {0, 1}
    assert all("carry cap" in out[k].reason or "seat" in out[k].reason for k in (0, 1))


def test_gate_failure_and_two_misses_drop_and_a_miss_keeps_evidence():
    held = round_one(0.01)
    failed = settle([Seat(0, "r000001", held, True, Obs(FAILED, reason="dropped: the cap-hit check failed"))], MIX)[0]
    assert failed.status == DROPPED and "cap-hit" in failed.reason
    once = settle([Seat(0, "r000001", held, True, Obs(MISSED, reason="no decision"))], MIX)[0]
    assert once.status == CARRIED and (once.track.sum_w, once.track.sum_wd, once.track.rounds) == (held.sum_w, held.sum_wd, held.rounds)
    twice = settle([Seat(0, "r000001", once.track, True, Obs(MISSED, reason="no decision"))], MIX)[0]
    assert twice.status == DROPPED


@pytest.mark.parametrize("cfg", [WALD, MIX], ids=["wald", "mixture"])
def test_round_limit_drops_in_both_tests(cfg):
    capped = dataclasses.replace(cfg, max_rounds=3)
    track = Track()
    for k in range(1, 4):
        out = settle([seat(0, 0.002, track)], capped)[0]
        track = out.track
        if k < 3:
            assert out.status == CARRIED
    assert out.status == DROPPED and out.reason == "dropped: reached the round limit"
    assert settle([seat(0, 0.002, Track(rounds=2, sum_w=0.0, sum_wd=0.0))], cfg)[0].status == CARRIED, "no limit by default"


def test_crown_ties_go_to_pooled_delta_then_first_round_then_position():
    same = round_one(0.05)
    out = by_pos(settle([seat(0, 0.05, same, "r000002"), seat(1, 0.05, same, "r000001")], MIX))
    assert out[1].status == CROWNED, "equal M+ and pooled delta: the earlier first round"


def test_wald_settle_is_unchanged_by_the_evidence_fields():
    """The Wald decision does not read I or Y: the same seats with and without them decide the same, bit for bit."""
    seats = [seat(0, 0.02, Track(score=1.9, rounds=1, sum_delta=0.02, sum_var=1e-4)), seat(1, -0.05), seat(2, 0.004)]
    bare = [dataclasses.replace(s, track=dataclasses.replace(s.track, sum_w=None, sum_wd=None)) for s in seats]
    strip = lambda o: (o.pos, o.status, o.reason, *(getattr(o.track, n) for n in sprt.TRACK_FIELDS))  # noqa: E731
    assert [strip(o) for o in settle(seats, WALD)] == [strip(o) for o in settle(bare, WALD)]


# ------------------------------------------------------------------ the round limit and the early drop (go-live numbers)


FUT = dataclasses.replace(MIX, alpha=0.292, max_rounds=4, futility_rounds=2, futility_edge=0.0025)
FUT0 = dataclasses.replace(FUT, shared_sd=0.0)


def early(edge_pp: float, k: int) -> str:
    return f"dropped: running edge {edge_pp:.2f} pp is below the early-drop cutoff 0.25 pp after {k} rounds"


def test_go_live_crown_bound_is_ln_one_over_0_292():
    assert FUT.crown_bound == pytest.approx(math.log(1 / 0.292)) and f"{FUT.crown_bound:.4f}" == "1.2310"
    assert f"{FUT.drop_bound:.3f}" == "2.303"


def test_early_drop_at_round_two_below_the_cutoff():
    first = settle([seat(0, 0.001)], FUT)[0]
    assert first.status == CARRIED and first.track.edge == pytest.approx(0.001), "not applied before round 2"
    second = settle([seat(0, 0.001, first.track)], FUT)[0]
    assert second.status == DROPPED and second.track.rounds == 2 and second.track.edge == pytest.approx(0.001)
    assert second.reason == early(0.10, 2)


def test_early_drop_keeps_an_entry_at_or_above_the_cutoff():
    track = Track()
    for k in (1, 2, 3):
        out = settle([seat(0, 0.003, track)], FUT)[0]
        assert out.status == CARRIED and out.track.plus(FUT) < FUT.crown_bound, k
        track = out.track
    w, _ = sprt.evidence_step(0.0, 0.01, FUT)
    at = Track(rounds=1, sum_delta=0.0025, sum_var=1e-4, sum_w=w, sum_wd=w * 0.0025)  # exactly at the cutoff: kept
    out = settle([seat(0, 0.0025, at)], FUT)[0]
    assert out.track.edge == pytest.approx(0.0025) and out.track.edge >= FUT.futility_edge and out.status == CARRIED


def test_early_drop_is_not_applied_before_round_two():
    out = settle([seat(0, -0.002)], FUT)[0]
    assert out.status == CARRIED and out.track.edge < FUT.futility_edge and out.track.rounds == 1
    late = dataclasses.replace(FUT, futility_rounds=3)
    two = settle([seat(0, 0.0, out.track)], late)[0]
    assert two.status == CARRIED and two.track.rounds == 2
    assert settle([seat(0, 0.0, two.track)], late)[0].reason == early(-0.07, 3)


def test_off_by_default_and_in_the_wald_test():
    plain = dataclasses.replace(FUT, futility_rounds=None)
    first = settle([seat(0, 0.001)], plain)[0]
    assert settle([seat(0, 0.001, first.track)], plain)[0].status == CARRIED
    assert MIX.futility_rounds is None and WALD.futility_rounds is None and MIX.futility_edge == 0.0025


def test_crown_is_checked_before_the_early_drop():
    cfg = dataclasses.replace(FUT0, alpha=0.292)
    first = settle([seat(0, 0.0015, se=0.0005)], cfg)[0]
    out = settle([seat(0, 0.0015, first.track, se=0.0005)], cfg)[0]
    assert out.track.edge < cfg.futility_edge and out.track.plus(cfg) >= cfg.crown_bound
    assert out.status == CROWNED and out.track.rounds == 2


def test_the_drop_bound_is_checked_before_the_early_drop():
    first = settle([seat(0, -0.03, se=0.005)], FUT)[0]
    out = settle([seat(0, -0.03, first.track, se=0.005)], FUT)[0]
    assert out.track.edge < FUT.futility_edge and out.status == DROPPED and "drop bound" in out.reason


def test_the_early_drop_reads_the_clipped_edge():
    first = settle([seat(0, -0.037)], FUT)[0]
    assert first.status == CARRIED
    out = settle([seat(0, 0.08, first.track)], FUT)[0]  # z = 8, clipped to 4: the clipped delta is 0.04, not 0.08
    assert out.track.edge == pytest.approx((-0.037 + 0.04) / 2) and out.track.pooled_delta > FUT.futility_edge
    assert out.status == DROPPED and out.reason == early(0.15, 2)


def test_the_early_drop_is_checked_before_the_round_limit():
    w, _ = sprt.evidence_step(0.0, 0.01, FUT)
    held = Track(rounds=3, sum_delta=0.009, sum_var=3e-4, sum_w=3 * w, sum_wd=3 * w * 0.003)
    out = settle([seat(0, -0.011, held)], FUT)[0]
    assert out.track.rounds == 4 and out.track.edge < FUT.futility_edge and out.reason == early(-0.05, 4)


def test_round_limit_four_drops_at_round_four_without_a_crown():
    track = Track()
    for k in (1, 2, 3, 4):
        out = settle([seat(0, 0.004, track)], FUT)[0]
        track = out.track
        assert out.track.edge >= FUT.futility_edge and out.track.plus(FUT) < FUT.crown_bound
        assert out.status == (CARRIED if k < 4 else DROPPED), k
    assert out.reason == "dropped: reached the round limit"


def test_a_crown_at_round_four_still_crowns():
    w, _ = sprt.evidence_step(0.0, 0.01, FUT)
    held = Track(rounds=3, sum_delta=0.015, sum_var=3e-4, sum_w=3 * w, sum_wd=3 * w * 0.005)
    assert held.plus(FUT) < FUT.crown_bound
    out = settle([seat(0, 0.04, held)], FUT)[0]
    assert out.track.rounds == 4 and out.track.plus(FUT) >= FUT.crown_bound and out.status == CROWNED


def test_a_crown_at_round_one_is_refused_under_the_go_live_numbers():
    out = settle([seat(0, 0.04)], FUT0)[0]
    assert out.track.plus(FUT0) >= FUT0.crown_bound and out.status == CARRIED and "1 of 2 rounds" in out.reason


def test_on_a_crown_an_early_drop_stays_dropped_and_the_rest_restart():
    ready, low, mid = round_one(0.05), round_one(0.001), round_one(0.004)
    out = by_pos(settle([seat(0, 0.05, ready), seat(1, 0.001, low, "r000002"), seat(2, 0.004, mid, "r000003")], FUT))
    assert out[0].status == CROWNED and out[1].reason == early(0.10, 2) and out[2].status == RESTARTED
    assert out[2].track == Track()
    again = settle([seat(2, 0.0, out[2].track, "r000003", carried=True)], FUT)[0]
    assert again.status == CARRIED and again.track.rounds == 1, "a restart resets k: no early drop at its first round back"


def test_carry_cap_by_m_plus_is_unchanged_under_the_go_live_numbers():
    tracks = [dataclasses.replace(round_one(0.003 + 0.0005 * k), score=-float(k)) for k in range(6)]
    seats = [seat(k, 0.003 + 0.0005 * k, tracks[k], f"r00000{k + 1}") for k in range(6)]
    out = by_pos(settle(seats, FUT))
    assert {k for k, o in out.items() if o.status == CARRIED} == {2, 3, 4, 5}
    assert all(out[k].status == DROPPED and "carry cap" in out[k].reason for k in (0, 1))


def test_the_order_matches_the_reference_rule():
    """Crown first; then drop on M- or the early drop; then the round limit; then the carry cap by M+ (the operator's
    simulator), on random rounds."""
    import random

    rng = random.Random(5)
    for _ in range(400):
        seats = []
        for pos in range(rng.randint(1, 6)):
            k = rng.randint(0, 4)
            w = rng.uniform(1_000, 20_000) * k
            track = Track(rounds=k, sum_delta=0.0, sum_var=1e-4 * k, sum_w=w, sum_wd=w * rng.uniform(-0.01, 0.012))
            seats.append(seat(pos, rng.uniform(-0.03, 0.04), track, f"r00000{pos + 1}", se=rng.uniform(0.004, 0.02), carried=k > 0))
        out = by_pos(settle(seats, FUT))
        crown = sprt.crowned(out.values())
        for pos, o in out.items():
            t = o.track if o.status != RESTARTED else None
            if pos == crown:
                assert t.rounds >= 2 and t.plus(FUT) >= FUT.crown_bound
            elif o.status == DROPPED and "drop bound" in o.reason:
                assert o.track.minus(FUT) >= FUT.drop_bound
            elif o.status == DROPPED and "early-drop" in o.reason:
                assert o.track.minus(FUT) < FUT.drop_bound and o.track.rounds >= 2 and o.track.edge < 0.0025
            elif o.status == DROPPED and "round limit" in o.reason:
                assert o.track.minus(FUT) < FUT.drop_bound and o.track.rounds >= 4 and o.track.edge >= 0.0025
            elif o.status in (CARRIED, RESTARTED):
                n = next(s for s in seats if s.pos == pos)
                grown = n.track.scored(n.obs.d, n.obs.se, FUT)
                assert grown.minus(FUT) < FUT.drop_bound and grown.rounds < 4
                assert grown.rounds < 2 or grown.edge >= 0.0025


# ------------------------------------------------------------------ params


def live() -> dict:
    return json.loads(LIVE.read_text())["params"]


def test_live_params_hash_unchanged_and_the_new_fields_are_left_out_at_default():
    params = Params.from_dict(live())
    assert params.params_hash == SPRT_LIVE_HASH
    assert Params.from_public_dict(live()).params_hash == SPRT_LIVE_HASH
    assert NEW_FIELDS <= set(Params.LEFT_OUT_AT_DEFAULT)
    assert not NEW_FIELDS & set(params.to_dict())
    assert (params.sprt_test, params.sprt_tau, params.sprt_max_rounds) == ("wald", 0.005, None)
    assert (params.sprt_futility_rounds, params.sprt_futility_edge) == (None, 0.0025)
    assert Params.from_dict(live() | {"sprt_futility_edge": 0.0025}).params_hash == SPRT_LIVE_HASH, "hash-neutral at default"


def test_go_live_params_hash_is_the_same_from_both_decoders():
    raw = live() | GO_LIVE
    stored, public = Params.from_dict(raw), Params.from_public_dict(raw)
    assert stored.params_hash == public.params_hash == GO_LIVE_HASH != OLD_GO_LIVE_HASH
    assert stored.sprt_mixture and stored.sprt_config() == FUT
    assert {k: v for k, v in stored.to_dict().items() if k in GO_LIVE} == {
        "sprt_test": "mixture", "sprt_alpha": 0.292, "sprt_max_rounds": 4, "sprt_futility_rounds": 2}
    old = live() | {"sprt_test": "mixture", "sprt_alpha": 0.2276}
    assert Params.from_dict(old).params_hash == Params.from_public_dict(old).params_hash == OLD_GO_LIVE_HASH
    assert Params.from_dict(old).sprt_config() == MIX


@pytest.mark.parametrize("change, words", [
    ({"sprt_test": "bayes"}, "sprt_test"),
    ({"sprt_tau": 0.0}, "sprt_tau"),
    ({"sprt_tau": -0.01}, "sprt_tau"),
    ({"sprt_tau": math.inf}, ""),
    ({"sprt_max_rounds": 1}, "sprt_max_rounds"),
    ({"sprt_max_rounds": 0}, "sprt_max_rounds"),
    ({"sprt_delta1": 0.0, "sprt_test": "mixture"}, "sprt_delta1"),
    ({"sprt_futility_rounds": 2}, "sprt_futility_rounds"),  # the Wald test has no early drop
    ({"sprt_futility_rounds": 2, "sprt_test": "wald", "sprt_max_rounds": 4}, "mixture"),
    ({"sprt_futility_rounds": 0, "sprt_test": "mixture"}, "sprt_futility_rounds"),
    ({"sprt_futility_rounds": 5, "sprt_test": "mixture", "sprt_max_rounds": 4}, "sprt_futility_rounds"),
    ({"sprt_futility_rounds": 2.0, "sprt_test": "mixture"}, "sprt_futility_rounds"),
    ({"sprt_futility_rounds": True, "sprt_test": "mixture"}, "sprt_futility_rounds"),
    ({"sprt_futility_edge": math.inf, "sprt_test": "mixture"}, "sprt_futility_edge"),
    ({"sprt_futility_edge": math.nan, "sprt_test": "mixture", "sprt_futility_rounds": 2}, "sprt_futility_edge"),
    ({"sprt_futility_edge": "0.0025", "sprt_test": "mixture"}, "sprt_futility_edge"),
])
def test_invalid_is_better_params_are_refused(change, words):
    with pytest.raises(V2Error, match=words or None):
        Params.from_dict(live() | change)


def test_valid_round_limit_and_both_tests_load():
    for change in ({"sprt_max_rounds": 2}, {"sprt_max_rounds": 30, "sprt_test": "mixture"}, {"sprt_test": "wald"},
                   {"sprt_test": "mixture", "sprt_futility_rounds": 1}, {"sprt_test": "mixture", "sprt_futility_rounds": 7},
                   {"sprt_test": "mixture", "sprt_futility_rounds": 4, "sprt_max_rounds": 4}, {"sprt_futility_edge": 0.0},
                   GO_LIVE):
        Params.from_dict(live() | change)


def test_gpu_code_digest_is_unchanged():
    out = subprocess.run([sys.executable, "-m", "sn120_v2.gpu.plan"], cwd=V2, capture_output=True, text=True, timeout=300)
    assert GPU_CODE_DIGEST in out.stdout + out.stderr


# ------------------------------------------------------------------ Wald journals replay as before


def state_digest(state) -> str:
    return digest(to_jsonable({"rounds": [r.to_dict() for r in state.rounds], "carried": [c.to_dict() for c in state.carried],
                               "kings": [k.to_dict() for k in state.kings], "head": state.head.to_dict() if state.head else None,
                               "params": state.params.to_dict() if state.params else None,
                               "drops": [dict(r) for r in state.sprt_pending_drops]}))


@pytest.mark.parametrize("name", sorted(BASE_DIGESTS))
def test_journal_fixtures_replay_to_the_state_digest_of_the_code_before(name):
    assert state_digest(load(V2 / "tests" / name)) == BASE_DIGESTS[name]


def test_the_wald_fixture_settles_bit_identically():
    """Re-settle every Wald round of the fixture with the pure rule: the rows the code before wrote, bit for bit."""
    state = load(FIXTURE)
    expected = [{key: value for key, value in r.items() if key != "carried"} for r in json.loads(FIXTURE_ROWS.read_text())]
    keys = ("uid", "queue_pos", "status", "reason", *sprt.TRACK_FIELDS, "first_round_id")
    got = [{"round_id": r.round_id, "outcome": r.outcome, "reason": r.decision.reason if r.decision else "",
            "rows": [{key: row[key] for key in keys} for row in r.sprt_settled]} for r in state.rounds if r.sprt]
    assert not any(name in row for r in state.rounds if r.sprt for row in r.sprt_settled for name in sprt.EVIDENCE_FIELDS)
    assert got == expected
    assert [(c.uid, c.first_round_id, c.rounds) for c in state.carried] == [(9, "r000006", 2), (11, "r000007", 1)]
    assert all(c.sum_w is None for c in state.carried), "a record written before (I, Y) were kept has neither"


# ------------------------------------------------------------------ rounds


def world_of(tmp_path: Path, publish: bool = True, **more) -> SimWorld:
    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric", batch_cap=6, **more))
    if publish:
        world.controller.publisher = StorePublisher(world.store, "https://files.example")
        world.controller.head = HeadPublish(chain=ChainWriter(world.store))
    return world


def set_params(world: SimWorld, **changes) -> None:
    world.controller.set_params(dataclasses.replace(world.controller.params, **changes), world.clock())
    world.params = world.controller.params


def mixture_on(world: SimWorld, tau: float = 0.05, **more) -> None:
    """The sim's deltas are tens of points: a tau of the same size, so that an e2e run decides in a few rounds."""
    set_params(world, **({"sprt_alpha": 0.2276, "sprt_shared_sd": 0.0, "sprt_test": "mixture", "sprt_tau": tau} | more))


def settled(record) -> dict[int, dict]:
    return {row["uid"]: row for row in record.sprt_settled}


def seated(record) -> list[tuple[int, int]]:
    return sorted((entry.queue_pos, entry.reg.uid) for lease in record.leases for entry in lease.entries)


def mining(world: SimWorld) -> dict:
    return json.loads(world.store.get(layout.MINING_JSON))


def assert_pair(world: SimWorld) -> None:
    assert check_pair(world.store.get(layout.MINING_JSON), world.store.get(layout.LLMS_TXT)) == []


def recompute(world: SimWorld, uid: int, first: str, cfg: Config) -> tuple[float, float, int]:
    """(I, Y, k) of a carried entry from its own round decisions since its last restart, independent of the replay."""
    i = y = 0.0
    k = 0
    for record in world.controller.state.rounds:
        if not record.sprt or record.round_id < first:
            continue
        row = next((row for row in record.sprt_settled or () if row["uid"] == uid), None)
        if row is None:
            continue
        if row["status"] == RESTARTED:
            i = y = 0.0
            k = 0
            continue
        entry = next((e for e in (record.decision.entries if record.decision else ()) if e.uid == uid), None)
        if entry is not None and entry.score is not None and entry.score.se > 0:
            v = entry.score.se ** 2 + cfg.shared_sd ** 2
            z = max(-cfg.clip_z, min(cfg.clip_z, entry.score.delta / entry.score.se))
            i, y, k = i + 1 / v, y + z * entry.score.se / v, k + 1
    return i, y, k


def without_evidence(monkeypatch):
    """Write SPRT rows as the code before this change did: no sum_w / sum_wd."""
    real = sprt.outcome_row

    def old(outcome):
        row = real(outcome)
        for name in sprt.EVIDENCE_FIELDS:
            row.pop(name, None)
        return row

    monkeypatch.setattr(sprt, "outcome_row", old)
    return real


def test_transition_wald_rounds_then_mixture_keeps_the_evidence(tmp_path, monkeypatch):
    world = world_of(tmp_path)
    real = without_evidence(monkeypatch)
    set_params(world, sprt_alpha=0.08, sprt_delta1=0.02, sprt_shared_sd=0.006)
    for uid, quality in ((1, 0.03), (2, 0.02), (3, 0.015), (4, -0.5)):
        world.register(uid, quality)
    with_carried = 0
    for n in range(4):
        record = world.round()
        assert record.sprt and all("sum_w" not in row for row in record.sprt_settled)
        with_carried += bool(world.controller.state.carried)
        world.register(10 + n, -0.5)
    assert any(row["status"] == RESTARTED for r in world.controller.state.rounds if r.sprt for row in r.sprt_settled)
    state = world.controller.state
    old = [(c.uid, c.first_round_id, c.rounds) for c in state.carried]
    assert with_carried >= 3 and old and max(k for _, _, k in old) >= 1, "Wald rounds with carried entries before the switch"
    assert all(c.sum_w is None for c in state.carried)
    monkeypatch.setattr(sprt, "outcome_row", real)
    s_before = {c.uid: c.score for c in state.carried}
    set_params(world, **GO_LIVE)  # the go-live numbers: alpha 0.292, limit 4, early drop after 2 rounds below 0.25 pt
    state = world.controller.state
    cfg = world.params.sprt_config()
    assert cfg == dataclasses.replace(FUT, delta1=0.02)
    assert cfg.mixture and [(c.uid, c.first_round_id, c.rounds) for c in state.carried] != []
    for c in state.carried:
        i, y, k = recompute(world, c.uid, c.first_round_id, cfg)
        assert (c.sum_w, c.sum_wd, c.rounds) == (pytest.approx(i, rel=1e-12), pytest.approx(y, rel=1e-12, abs=1e-12), k)
        assert c.score == s_before[c.uid], "the Wald S is kept"
    pluses = [c.track.plus(cfg) for c in state.carried]
    assert pluses == sorted(pluses, reverse=True), "seats follow M+ after the switch"
    again = load(world.root / "journal.jsonl")
    assert again.carried == state.carried, "the replay backfills the same evidence"
    before = {c.uid: c.track for c in state.carried}
    record = world.round()
    assert record.sprt and record.sprt_mixture_tau == 0.005
    assert_settled_in_order(record, before, cfg)
    rows = settled(record)
    assert any(row["reason"].endswith("early-drop cutoff 0.25 pp after 2 rounds") for row in rows.values()), "the early drop applies"
    assert all("sum_w" in row for row in rows.values())
    assert any("evidence for" in row["reason"] for row in rows.values()), "the round settles under the is-better test"
    for c in world.controller.state.carried:
        i, y, k = recompute(world, c.uid, c.first_round_id, cfg)
        assert (c.sum_w, c.sum_wd) == (pytest.approx(i, rel=1e-12), pytest.approx(y, rel=1e-12, abs=1e-12))
    assert_pair(world)
    view = mining(world)["sprt"]
    assert view["test"] == "mixture" and all(set(row) == PUBLIC_CARRIED for row in view["carried"])
    # back to Wald: the evidence stays with the entries, S decides again
    with pytest.raises(V2Error, match="sprt_futility_rounds needs sprt_test mixture"):
        set_params(world, sprt_test="wald", sprt_alpha=0.08)
    set_params(world, sprt_test="wald", sprt_alpha=0.08, sprt_max_rounds=None, sprt_futility_rounds=None)
    assert world.controller.state.carried == load(world.root / "journal.jsonl").carried
    back = world.round()
    assert back.sprt and back.sprt_mixture_tau is None
    assert all("running score" in row["reason"] or "dropped" in row["reason"] or "crowned" in row["reason"] for row in back.sprt_settled)
    assert "sprt" in mining(world) and "test" not in mining(world)["sprt"] and "A" in mining(world)["sprt"]
    assert_pair(world)
    assert world.reopen().state.carried == world.controller.state.carried


def test_set_params_refuses_a_test_change_with_an_open_round_or_a_pending_crown(tmp_path):
    world = world_of(tmp_path, publish=False)
    set_params(world, sprt_alpha=0.08, sprt_delta1=0.02, sprt_shared_sd=0.0)
    world.register(1, 0.01)
    world.controller.open_round(world.clock(), "sim-open")
    assert world.controller.state.round is not None
    for change in ({"sprt_test": "mixture"}, {"sprt_tau": 0.01}, {"sprt_max_rounds": 5}, {"sprt_beta": 0.05},
                   {"sprt_futility_edge": 0.004}, {"sprt_test": "mixture", "sprt_futility_rounds": 2}):
        with pytest.raises(V2Error, match="open|between rounds"):
            world.controller.set_params(dataclasses.replace(world.controller.params, **change), world.clock())
    assert world.controller.params.sprt_test == "wald"
    world.round()
    world.controller.state.pending_king = object()  # a crown pending (an old-rule state), seen by set-params
    try:
        for change in ({"sprt_test": "mixture"}, {"sprt_futility_edge": 0.004}):
            with pytest.raises(V2Error, match="pending"):
                world.controller.set_params(dataclasses.replace(world.controller.params, **change), world.clock())
    finally:
        world.controller.state.pending_king = None
    set_params(world, sprt_test="mixture")
    assert world.controller.params.sprt_mixture


def test_the_replay_refuses_a_test_change_inside_a_round():
    from sn120_v2 import state as state_mod

    s = load(FIXTURE)
    s.round = dataclasses.replace(s.rounds[-1], decision=None)
    raw = s.params.to_dict() | {"sprt_test": "mixture"}
    with pytest.raises(JournalCorrupt):
        state_mod._params_set(s, {"params": raw}, 0)


def test_e2e_mixture_carry_drop_crown_pays_at_once_and_restart(tmp_path):
    world = world_of(tmp_path)
    world.register(9, -0.5)
    assert not world.round().sprt
    mixture_on(world)
    root = world.controller.state.head
    for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
        world.register(uid, quality)
    first = world.round()
    cfg = world.params.sprt_config()
    assert first.sprt and first.outcome == NULL and first.sprt_mixture_tau == 0.05
    found = settled(first)
    assert {uid: row["status"] for uid, row in found.items()} == {1: CARRIED, 2: CARRIED, 3: DROPPED}
    assert "drop bound" in found[3]["reason"]
    assert sprt.row_track(found[1]).plus(cfg) >= cfg.crown_bound and "1 of 2 rounds" in found[1]["reason"]
    shown = mining(world)
    block = shown["sprt"]
    assert block["test"] == "mixture" and block["max_rounds"] is None and "A" not in block and "delta1" not in block
    assert block["futility_rounds"] is None and block["futility_edge"] == 0.0025
    assert block["crown_bound"] == pytest.approx(1.4802, abs=5e-5) and block["drop_bound"] == pytest.approx(2.3026, abs=5e-5)
    assert [row["uid"] for row in block["carried"]] == [1, 2] and all(set(r) == PUBLIC_CARRIED for r in block["carried"])
    assert block["carried"][0]["score"] == pytest.approx(sprt.row_track(found[1]).plus(cfg))
    assert shown["contract"]["sprt"]["test"] == "mixture"
    assert_pair(world)
    llms = world.store.get(layout.LLMS_TXT).decode()
    flat = " ".join(llms.split())
    assert " ".join(IS_BETTER_CHANGELOG[0].split()) in flat and " ".join(SPRT_CHANGELOG[0].split()) in flat
    assert "is-better test" in llms and "1.480" in llms and "2.303" in llms and "about 1.5 percent" in flat
    for row in ("| `sprt_test` | mixture |", "| `sprt_tau` | 0.05 |", "| `sprt_max_rounds` | none |",
                "| `sprt_delta1` | 0.01 (not used by the is-better test) |"):
        assert row in llms, row
    world.register(4, -0.5)
    crown = world.round()
    assert seated(crown) == [(0, 1), (1, 2), (2, 4)]
    found = settled(crown)
    assert found[1]["status"] == CROWNED and found[1]["rounds"] == 2 and "crown bound" in found[1]["reason"]
    assert found[2]["status"] == RESTARTED and (found[2]["sum_w"], found[2]["sum_wd"], found[2]["rounds"]) == (0.0, 0.0, 0)
    assert found[4]["status"] == DROPPED
    state = world.controller.state
    assert crown.outcome == APPLIED and crown.decision.winner.uid == 1 and state.head != root
    assert [k.uid for k in paid_set(state.kings, state.null_rounds, world.params)] == [1]
    assert [(c.uid, c.rounds, c.sum_w, c.sum_wd) for c in state.carried] == [(2, 0, 0.0, 0.0)]
    assert_pair(world)
    world.register(5, 0.2)
    after = world.round()
    assert seated(after)[0] == (0, 2) and settled(after)[2]["rounds"] == 1
    world.register(6, -0.5)
    world.round()
    assert_pair(world)
    again = world.reopen().state
    assert (again.carried, again.rounds, again.kings) == (world.controller.state.carried, world.controller.state.rounds,
                                                          world.controller.state.kings)


def assert_settled_in_order(record, before: dict[int, Track], cfg: Config) -> None:
    """Every row of a settled round against the reference order: crown first; then the drop bound or the early drop;
    then the round limit; then the carry cap by M+. ``before``: each seat's track before the round, by uid."""
    by_uid = {e.uid: e for e in record.decision.entries} if record.decision else {}
    for uid, row in settled(record).items():
        track = before.get(uid, Track(sum_w=0.0, sum_wd=0.0))
        entry = by_uid.get(uid)
        if entry is None or entry.score is None or not entry.score.se > 0:
            continue
        grown = track.scored(entry.score.delta, entry.score.se, cfg)
        up, down = grown.plus(cfg), grown.minus(cfg)
        if row["status"] == CROWNED:
            assert grown.rounds >= cfg.min_rounds and up >= cfg.crown_bound
        elif grown.rounds >= cfg.min_rounds and up >= cfg.crown_bound:
            assert row["status"] in (CARRIED, RESTARTED) or "drop bound" in row["reason"], "another entry crowned first"
        elif down >= cfg.drop_bound:
            assert row["status"] == DROPPED and "drop bound" in row["reason"], row
        elif cfg.futility_rounds is not None and grown.rounds >= cfg.futility_rounds and grown.edge < cfg.futility_edge:
            assert row["status"] == DROPPED and "early-drop cutoff" in row["reason"], row
        elif cfg.max_rounds is not None and grown.rounds >= cfg.max_rounds:
            assert row["status"] == DROPPED and row["reason"] == "dropped: reached the round limit", row
        else:
            assert row["status"] in (CARRIED, RESTARTED) or "carry cap" in row["reason"], row


def test_e2e_go_live_round_limit_early_drop_mirror_drop_crown_and_restart(tmp_path):
    """The go-live numbers end to end (limit 4, early drop after 2 rounds below 0.25 pt). The sim's draw is 1024 tasks,
    so that its se is near a real round's and the go-live tau applies unchanged."""
    world = world_of(tmp_path, n_tasks=1024)
    world.register(99, -0.5)
    assert not world.round().sprt
    set_params(world, sprt_alpha=0.08, sprt_delta1=0.02, sprt_shared_sd=0.006)
    set_params(world, **GO_LIVE)
    cfg = world.params.sprt_config()
    assert cfg == dataclasses.replace(FUT, delta1=0.02)
    root = world.controller.state.head
    for uid, quality in ((1, 0.03), (3, -0.1), (6, 0.008), (7, -0.003)):
        world.register(uid, quality)
    records, statuses = [], []
    for n in range(8):
        if n == 4:
            world.register(4, 0.3)
            world.register(5, 0.02)
        before = {c.uid: c.track for c in world.controller.state.carried}
        record = world.round()
        assert record.sprt and record.sprt_mixture_tau == 0.005
        assert_settled_in_order(record, before, cfg)
        records.append(record)
        statuses.append({uid: (row["status"], row["rounds"]) for uid, row in settled(record).items()})
        assert_pair(world)
    assert statuses[0] == {1: (CARRIED, 1), 3: (CARRIED, 1), 6: (CARRIED, 1), 7: (CARRIED, 1)}
    found = settled(records[1])
    assert found[1]["status"] == CROWNED and found[1]["rounds"] == 2 and "crown bound 1.2310" in found[1]["reason"]
    assert found[3]["status"] == DROPPED and "drop bound" in found[3]["reason"], "mirror drop"
    assert found[7]["status"] == DROPPED and found[7]["reason"].startswith("dropped: running edge -") and \
        found[7]["reason"].endswith("pp is below the early-drop cutoff 0.25 pp after 2 rounds"), "early drop"
    assert found[6]["status"] == RESTARTED and (found[6]["sum_w"], found[6]["sum_wd"], found[6]["rounds"]) == (0.0, 0.0, 0)
    assert records[1].outcome == APPLIED and records[1].decision.winner.uid == 1, "the crown is paid at once"
    assert [k.round_id for k in world.controller.state.kings if k.uid == 1] == [records[1].round_id]
    # uid 6 restarted at the crown: its round limit counts from the restart, so its fourth round after it ends it
    assert [statuses[n][6] for n in (2, 3, 4)] == [(CARRIED, 1), (CARRIED, 2), (CARRIED, 3)]
    assert statuses[5][6] == (DROPPED, 4) and settled(records[5])[6]["reason"] == "dropped: reached the round limit"
    assert statuses[5][4] == (CROWNED, 2) and statuses[5][5] == (RESTARTED, 0), "a crown and a limit drop in one round"
    assert records[5].outcome == APPLIED and records[5].decision.winner.uid == 4
    state = world.controller.state
    assert state.head != root and {1, 4} <= {k.uid for k in paid_set(state.kings, state.null_rounds, world.params)}
    block = mining(world)["sprt"]
    assert (block["max_rounds"], block["futility_rounds"], block["futility_edge"]) == (4, 2, 0.0025)
    again = world.reopen().state
    assert (again.carried, again.rounds, again.kings) == (world.controller.state.carried, world.controller.state.rounds,
                                                          world.controller.state.kings)


def test_mixture_public_text_hides_batches_answers_and_judge_text(tmp_path):
    world = world_of(tmp_path)
    mixture_on(world)
    world.register(1, 0.3)
    world.register(2, 0.03)
    first = world.round()
    carried = {c.uid: world.store.get(c.batch.uri) for c in world.controller.state.carried}
    root = Path(world.store.root)
    published = [p.read_bytes() for p in root.rglob("*") if p.is_file() and str(p.relative_to(root)).startswith("public/")]
    assert carried and not any(raw in published for raw in carried.values())
    assert not world.store.exists(layout.winner_batch(first.round_id))
    view = mining(world)
    for row in view["sprt"]["carried"] + view["history"][-1]["sprt"]["results"]:
        assert not {"hotkey", "uri", "batch_sha256", "lora_hash"} & set(row)


def test_wald_publish_does_not_name_the_is_better_test(tmp_path):
    world = world_of(tmp_path)
    set_params(world, sprt_alpha=0.08, sprt_delta1=0.05, sprt_shared_sd=0.0)
    world.register(1, 0.03)
    world.round()
    llms = world.store.get(layout.LLMS_TXT).decode()
    assert "is-better" not in llms.lower() and IS_BETTER_CHANGELOG[0] not in llms and "crown_bound" not in mining(world)["sprt"]
    assert IS_BETTER_CHANGELOG[0] not in rule_changelog(world.params)
    assert IS_BETTER_CHANGELOG[0] == (
        "- 2026-12-07: Is-better test. The running score now asks whether an entry is better than the king at all, instead "
        "of testing for a fixed 1-point gain. Evidence is the weighted average of the entry's paired deltas over the rounds "
        "it plays; it crowns when the evidence for better reaches the crown bound after at least 2 rounds and is dropped "
        "when the evidence for worse reaches the drop bound. Each entry gets at most 4 rounds of evidence, and an entry "
        "whose weighted edge is still below the early-drop cutoff after 2 rounds is dropped early. Entries carried at the "
        "switch keep their evidence. Carry "
        "seats, gates, restarts on a crown and immediate pay are unchanged; the false-crown rate is tuned to match the "
        "previous rule.")


def test_go_live_rule_text_states_the_round_limit_and_the_early_drop():
    from sn120_v2.publisher import mixture_contract, mixture_rule_lines

    params = Params.from_dict(live() | GO_LIVE)
    flat = " ".join(" ".join(mixture_rule_lines(params)).split())
    for words in ("ln(1 / alpha) = 1.231", "ln(1 / beta) = 2.303", "`sprt_tau` = 0.005 (0.5 pt)",
                  "at most `sprt_max_rounds` = 4 rounds of evidence (rounds since its last restart)",
                  "still below `sprt_futility_edge` = 0.0025 (0.25 pt) after `sprt_futility_rounds` = 2 rounds",
                  "A crown still needs at least 2 rounds", "about 1.5 percent of entries with no gain crown, the same as under the previous rule",
                  "the crown is checked first; then the drop bound and the early drop; then the round limit; then the carry cap"):
        assert words in flat, words
    assert "no limit" not in flat
    plain = " ".join(" ".join(mixture_rule_lines(Params.from_dict(live() | {"sprt_test": "mixture", "sprt_alpha": 0.2276}))).split())
    assert "There is no limit on the rounds an entry may carry." in plain and "Early drop" not in plain
    assert "sprt_futility_rounds" in mixture_contract()["drop_rule"] and "crown first" in mixture_contract()["order"]
    assert rule_changelog(params)[-1] == IS_BETTER_CHANGELOG[0]


def test_go_live_publish_lists_the_limit_and_the_early_drop(tmp_path):
    world = world_of(tmp_path)
    set_params(world, sprt_alpha=0.08, sprt_delta1=0.02, sprt_shared_sd=0.006)
    set_params(world, **GO_LIVE)
    world.register(1, 0.03)
    world.round()
    block = mining(world)["sprt"]
    assert (block["max_rounds"], block["futility_rounds"], block["futility_edge"]) == (4, 2, 0.0025)
    assert block["crown_bound"] == pytest.approx(math.log(1 / 0.292))
    assert "at most 4 rounds" in block["screen_target"] and "0.25 pp after 2 rounds" in block["screen_target"]
    llms = world.store.get(layout.LLMS_TXT).decode()
    for row in ("| `sprt_max_rounds` | 4 |", "| `sprt_futility_rounds` | 2 |", "| `sprt_futility_edge` | 0.0025 |", "| `sprt_alpha` | 0.292 |"):
        assert row in llms, row
    assert_pair(world)
    assert sprt.config_from_mining(mining(world)) == FUT, "the block has no delta1: the placeholder 0.01"


def test_public_text_is_utc_only(tmp_path):
    world = world_of(tmp_path)
    mixture_on(world)
    world.register(1, 0.03)
    world.round()
    import re

    text = llms_text(mining(world)) + json.dumps(mining(world))
    assert not re.search(r"\b(PST|PDT|EST|EDT|CST|CDT|CET|CEST|BST|JST|IST|AEST|local time)\b", text)
    assert not re.search(r"\d\d:\d\d(:\d\d)?(\.\d+)?[+-]\d\d:?\d\d\b", text), "times are UTC (Z), never an offset"


# ------------------------------------------------------------------ the miner tool and convert-preview


def test_miner_tool_reads_the_mixture_block(tmp_path):
    world = world_of(tmp_path)
    mixture_on(world, tau=0.005)
    world.register(1, 0.03)
    world.round()
    doc = mining(world)
    cfg = sprt.config_from_mining(doc)
    assert cfg.mixture and cfg.tau == 0.005 and cfg.crown_bound == pytest.approx(MIX.crown_bound)
    assert "crown bound" in sprt.show_text(doc, cfg, "test") and "is-better" in sprt.screen_target(cfg)
    assert "Is-better step" in sprt.step_line(0.01, 0.01, cfg)
    odds = sprt.simulate(cfg, 0.0, 0.01, paths=2_000, rounds=40)
    assert odds["p_crown"] < 0.2
    path = tmp_path / "mining.json"
    path.write_text(json.dumps(doc))
    assert sprt.main(["show", "--mining-json", str(path)]) == 0
    block = doc["sprt"] | {"max_rounds": 4, "futility_rounds": 2, "futility_edge": 0.0025}
    limited = sprt.config_from_mining(doc | {"sprt": block})
    assert (limited.max_rounds, limited.futility_rounds, limited.futility_edge) == (4, 2, 0.0025)
    assert "early drop" in sprt.show_text(doc | {"sprt": block}, limited, "test") and "early drop" in sprt.rule_text(limited)
    odds = sprt.simulate(limited, 0.0, 0.01, paths=2_000, rounds=40)
    assert odds["p_carried"] == 0 and all(row["round"] <= 4 or row["p_crown"] + row["p_drop"] == 0 for row in odds["table"])
    assert set(odds["p_drop_by_reason"]) <= {"the drop bound", "the early drop", "the round limit"}
    assert odds["p_drop_by_reason"]["the early drop"] > 0.3 and "the early drop" in sprt.simulate_text(limited, odds, "test")
    assert sprt.main(["step", "--mining-json", str(path), "--delta", "0.01", "--se", "0.01", "--score", "0", "--rounds", "1",
                      "--sum-w", "7000", "--sum-wd", "60"]) == 0


def test_convert_preview_reads_only_and_shows_the_carried_entries(tmp_path, capsys):
    target = tmp_path / "state"
    target.mkdir()
    (target / "journal.jsonl").write_bytes(FIXTURE.read_bytes())
    before = sorted((p.name, p.stat().st_mtime_ns, p.read_bytes()) for p in target.iterdir())
    assert sprt.main(["convert-preview", "--state-dir", str(target)]) == 0
    out = capsys.readouterr().out
    assert sorted((p.name, p.stat().st_mtime_ns, p.read_bytes()) for p in target.iterdir()) == before, "nothing is written"
    lines = [line for line in out.splitlines() if line.startswith("r0000")]
    assert [line.split()[0] for line in lines] == ["r000006", "r000007"]
    state = load(FIXTURE)
    rows = sprt.convert_preview(state, MIX)
    for row in rows:
        c = next(c for c in state.carried if c.first_round_id == row["first_round_id"])
        assert row["wald_score"] == c.score and row["m_plus"] == pytest.approx(mixture_plus(row["sum_wd"], row["sum_w"], 0.005))
        assert row["now"].startswith(("carries", "at the", "over the", "would restart"))
    assert "early drop edge below 0.25 pp after 1 round" in out and "max_rounds 4" in out and "alpha 0.314" in out, "the go-live defaults: limit 4, early drop after its first round"


def test_convert_preview_says_what_the_limit_and_the_early_drop_would_do():
    state = load(FIXTURE)
    rows = {row["first_round_id"]: row for row in sprt.convert_preview(state, FUT)}
    for row in rows.values():
        c = next(c for c in state.carried if c.first_round_id == row["first_round_id"])
        assert row["edge"] == pytest.approx(row["sum_wd"] / row["sum_w"])
        if row["now"].startswith("carries"):
            left = 4 - row["rounds"]
            assert (f"{left} rounds left before the round limit" in row["now"]) == (left > 1)
            assert ("early drop at its next round" in row["now"]) == (row["edge"] < 0.0025), row
    assert {row["rounds"] for row in rows.values()} == {2, 1}
    capped = sprt.convert_preview(state, dataclasses.replace(FUT, max_rounds=3, futility_rounds=None))
    two = next(row for row in capped if row["rounds"] == 2)
    assert "its next round is its last before the round limit" in two["now"] and "early drop" not in two["now"]


# ------------------------------------------------------------------ Monte Carlo (ops/sprt_mc.py)


def test_monte_carlo_go_live_bands():
    # 500k-round runs (seed 1, default model): mixture go-live P(crown | mu=1.0) .344 vs Wald .587,
    # null crowns per null entry 0.83% vs 0.66%, k at crown 3.02, carried seats 3.60.
    import importlib.util

    spec = importlib.util.spec_from_file_location("sprt_mc_isb", V2 / "ops" / "sprt_mc.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    wald = module.report(module.simulate(20_000, 7, Config(**module.LIVE), **module.MODEL))
    mix = module.report(module.simulate(20_000, 7, Config(**module.GO_LIVE), **module.MODEL))
    assert 0.25 <= mix["P(crown | mu=1.0)"] <= 0.45 and mix["P(crown | mu=1.0)"] < wald["P(crown | mu=1.0)"]
    assert mix["P(crown | mu=1.5)"] >= 0.55 and mix["P(crown | mu=2.0)"] >= 0.80 and 0.04 <= mix["P(crown | mu=0.5)"] <= 0.20
    assert mix["null crowns per null entry"] <= 0.015 and abs(mix["null crowns per null entry"] - wald["null crowns per null entry"]) <= 0.006
    assert 2.0 <= mix["mean rounds to crown at mu=1.0 (k at the crown)"] <= 4.0
    assert mix["mean rounds a planted mu=0 entry plays before it leaves"] <= 4.0
    assert 2.5 <= mix["mean carried seats"] <= 4.0
    reasons = mix["drops per 100 rounds by reason"]
    assert set(reasons) <= {"the drop bound", "the early drop", "the round limit", "the carry cap"}
    assert reasons["the early drop"] > reasons["the round limit"] > 0


# ------------------------------------------------------------------ the 2026-12-07 go-live: early drop after round 1


K1 = dataclasses.replace(FUT, alpha=0.314, futility_rounds=1)
K1_PARAMS = {"sprt_test": "mixture", "sprt_alpha": 0.314, "sprt_tau": 0.005, "sprt_max_rounds": 4,
             "sprt_futility_rounds": 1, "sprt_futility_edge": 0.0025}
K1_HASH = "83a63befdde998a7a3752e6310d9a7dea88749e7dc790c570b315d8695f9c36d"
EARLY_DROP_ROUND_1_CHANGELOG = (
    "- 2026-12-07: Early drop after round 1. An entry whose weighted edge is still below the early-drop cutoff after its first "
    "round is dropped then, instead of after 2 rounds. A crown still needs at least 2 rounds, each entry still gets at most 4 "
    "rounds, and the crown bound is retuned so the false-crown rate still matches the previous rule."
)


def test_round_one_early_drop_cutoff_and_round_two_crown():
    assert K1.crown_bound == pytest.approx(1.15836, abs=1e-5)
    out = settle([seat(0, 0.00249)], K1)[0]
    assert out.status == DROPPED and out.track.rounds == 1
    assert out.reason == "dropped: running edge 0.25 pp is below the early-drop cutoff 0.25 pp after 1 round"
    out = settle([seat(0, 0.0025)], K1)[0]
    assert out.status == CARRIED and out.track.edge == pytest.approx(0.0025)
    huge = settle([seat(0, 0.04)], dataclasses.replace(K1, shared_sd=0.0))[0]
    assert huge.track.plus(K1) >= K1.crown_bound and huge.status == CARRIED and huge.track.rounds == 1
    assert "1 of 2 rounds" in huge.reason
    crown = settle([seat(0, 0.0025, huge.track)], dataclasses.replace(K1, shared_sd=0.0))[0]
    assert crown.status == CROWNED and crown.track.rounds == 2
    assert "after 2 rounds" in crown.reason
    assert settle([seat(0, 0.004, Track(rounds=2))], K1)[0].reason.endswith("after 3 rounds")


def test_round_one_crown_beats_the_early_drop_and_the_round_four_limit_remains():
    cfg = dataclasses.replace(K1, shared_sd=0.0)
    first = settle([seat(0, 0.0015, se=0.0005)], FUT0)[0]
    assert first.track.edge < cfg.futility_edge and first.status == CARRIED
    crown = settle([seat(0, 0.0015, first.track, se=0.0005)], cfg)[0]
    assert crown.track.edge < cfg.futility_edge and crown.status == CROWNED and crown.track.rounds == 2
    track = Track()
    for k in (1, 2, 3, 4):
        out = settle([seat(0, 0.004, track)], K1)[0]
        assert out.track.plus(K1) < K1.crown_bound
        assert out.status == (DROPPED if k == 4 else CARRIED)
        track = out.track
    assert out.reason == "dropped: reached the round limit"


def test_a_carried_entry_at_the_switch_is_dropped_at_its_next_round():
    w, _ = sprt.evidence_step(0.0, 0.01, K1)
    carried = ev(2 * w * 0.00249, w, 1)
    switched = settle([seat(0, 0.0, carried)], K1)[0]
    assert switched.status == DROPPED and switched.track.rounds == 2
    assert "early-drop cutoff" in switched.reason and switched.reason.endswith("after 2 rounds")


def test_the_go_live_switch_settles_nothing_and_is_refused_during_a_crown(tmp_path):
    world = world_of(tmp_path, publish=False)
    set_params(world, sprt_alpha=0.08, sprt_delta1=0.02, sprt_shared_sd=0.006)
    set_params(world, **GO_LIVE)
    world.register(1, 0.01)
    world.register(2, 0.01)
    before = world.round()
    assert not world.controller.state.kings and before.outcome == NULL
    state = (world.controller.state.carried, world.controller.state.rounds, world.controller.state.kings, world.controller.state.head)
    set_params(world, sprt_alpha=0.314, sprt_futility_rounds=1)
    assert (world.controller.state.carried, world.controller.state.rounds, world.controller.state.kings,
            world.controller.state.head) == state
    assert world.controller.params.sprt_config() == dataclasses.replace(K1, delta1=0.02)
    assert world.reopen().state.carried == world.controller.state.carried
    change = dataclasses.replace(world.controller.params, sprt_alpha=0.292, sprt_futility_rounds=2)
    world.controller.open_round(world.clock(), "sim-open")
    with pytest.raises(V2Error, match="open|between rounds"):
        world.controller.set_params(change, world.clock())
    world.controller.state.round = None
    world.controller.state.pending_king = object()
    try:
        with pytest.raises(V2Error, match="pending"):
            world.controller.set_params(change, world.clock())
    finally:
        world.controller.state.pending_king = None


def test_k1_params_hash_is_the_same_from_both_decoders():
    raw = live() | K1_PARAMS
    stored, public = Params.from_dict(raw), Params.from_public_dict(raw)
    print(f"early-drop-after-round-1 params hash: {K1_HASH}")
    assert stored.params_hash == public.params_hash == K1_HASH
    assert stored.sprt_config() == K1


def test_futility_two_publish_is_byte_identical_to_the_is_better_baseline(tmp_path):
    """Fixtures rendered by ea20b1f0 from this snapshot, before this text-only patch."""
    from sn120_v2.publisher import render

    snap = json.loads(baseline_bytes("published-futility-2-snapshot.json"))
    assert Params.from_dict(snap["params"]).params_hash == GO_LIVE_HASH
    llms, mining = render(snap, "https://files.example", "")
    assert mining == baseline_bytes("published-futility-2.mining.json")
    assert llms == baseline_bytes("published-futility-2.llms.txt")


def baseline_bytes(name: str) -> bytes:
    return (V2 / "tests" / "fixtures" / name).read_bytes()


def test_round_one_changelog_is_gated_and_all_new_text_is_utc_only(tmp_path):
    from sn120_v2.publisher import EARLY_DROP_ROUND_1_CHANGELOG as actual, mixture_rule_lines

    assert actual[0] == EARLY_DROP_ROUND_1_CHANGELOG
    old, new = Params.from_dict(live() | GO_LIVE), Params.from_dict(live() | K1_PARAMS)
    assert rule_changelog(old)[-1] == IS_BETTER_CHANGELOG[0]
    assert actual[0] not in rule_changelog(old)
    assert rule_changelog(new)[-2:] == (IS_BETTER_CHANGELOG[0], actual[0])
    assert actual[0] not in rule_changelog(Params.from_dict(live() | {"sprt_test": "mixture"}))
    flat = " ".join(" ".join(mixture_rule_lines(new)).split())
    assert "ln(1 / alpha) = 1.158" in flat
    assert "after `sprt_futility_rounds` = 1 round" in flat
    assert "1 rounds" not in flat and "after 1 rounds" not in flat
    assert sprt.rule_text(K1).endswith("after 1 round")
    assert "after 2 rounds" in sprt.rule_text(FUT)
    assert "after 1 round" in sprt.limits_text(K1)
    assert "at most 1 round" in sprt.limits_text(dataclasses.replace(K1, max_rounds=1, min_rounds=1))
    assert "after at least 1 round" in sprt.step_line(0.01, 0.01, dataclasses.replace(K1, min_rounds=1))
    assert "futility_rounds 1 round" in sprt.show_text({}, K1, "test")
    odds = sprt.simulate(K1, 0.0, 0.01, paths=10, rounds=1)
    assert "after 1 round" in sprt.simulate_text(K1, odds, "test")
    for world, params in ((world_of(tmp_path / "old"), GO_LIVE),
                          (world_of(tmp_path / "new"), K1_PARAMS)):
        set_params(world, **params)
        world.register(1, 0.03)
        world.round()
        text = world.store.get(layout.LLMS_TXT).decode()
        flat = " ".join(text.split())
        assert ("Early drop after round 1" in flat) == (params is K1_PARAMS)
        import re
        text += json.dumps(mining(world))
        assert not re.search(r"\b(PST|PDT|EST|EDT|CST|CDT|CET|CEST|BST|JST|IST|AEST|local time)\b", text)
        assert not re.search(r"\d\d:\d\d(:\d\d)?(\.\d+)?[+-]\d\d:?\d\d\b", text)
        assert_pair(world)
