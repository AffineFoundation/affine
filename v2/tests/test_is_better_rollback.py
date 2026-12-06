"""Rollback from the is-better validator: this checkout runs the Wald SPRT only, but loads a journal that the newer
validator wrote under ``sprt_test`` wald (its params fields and the I, Y evidence of its tracks)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from sn120_v2 import sprt
from sn120_v2.errors import ConfigError
from sn120_v2.params import Params
from sn120_v2.sprt import CARRIED, DROPPED, SCORED, Config, Obs, Seat, Track, settle
from sn120_v2.state import load

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# Written by the is-better validator under the Wald test, sprt_tau 0.007 and sprt_max_rounds 5: two rounds without the
# evidence fields (as the code before wrote them), then rounds with them, a no-decision miss and an infrastructure round.
JOURNAL = FIXTURES / "sprt_is_better_wald.journal.jsonl"
LIVE_HASH = "c5f1dacabb2e5ddbb12030d3e57b2915d9d5cfde9928773c7e5ee3450ca63bd6"
CFG = Config(alpha=0.08, beta=0.1, delta1=0.02, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0)


def live() -> dict:
    return json.loads((FIXTURES / "sprt_live_params.json").read_text())["params"]


def test_the_newer_validators_wald_journal_loads():
    state = load(JOURNAL)
    assert (state.params.sprt_test, state.params.sprt_tau, state.params.sprt_max_rounds) == ("wald", 0.007, 5)
    rows = [row for record in state.rounds if record.sprt for row in record.sprt_settled or ()]
    assert any("sum_w" in row for row in rows) and any("sum_w" not in row for row in rows)
    assert [(c.reg.uid, c.first_round_id, c.rounds) for c in state.carried] == [(12, "r000004", 2), (13, "r000005", 1)]
    assert all(c.sum_w is not None and c.sum_wd is not None for c in state.carried)
    assert [record.outcome for record in state.rounds][-1] == "no_decision"


def test_live_params_hash_unchanged_and_the_is_better_test_is_refused():
    assert Params.from_public_dict(live()).params_hash == LIVE_HASH
    with pytest.raises(ConfigError, match="Wald SPRT test only"):
        Params.from_public_dict(live() | {"sprt_test": "mixture", "sprt_alpha": 0.2276})
    wald = Params.from_public_dict(live() | {"sprt_test": "wald", "sprt_tau": 0.01, "sprt_max_rounds": 9})
    assert wald.to_dict()["sprt_max_rounds"] == 9 and "sprt_test" not in wald.to_dict()


def test_round_limit_drops_and_a_scored_track_leaves_the_evidence_out():
    known = Track(score=0.5, rounds=1, sum_delta=0.01, sum_var=1e-4, last_z=1.0, sum_w=100.0, sum_wd=1.0)
    seats = [Seat(0, "r000001", known, True, Obs(SCORED, d=0.01, se=0.01)), Seat(1, "r000001", known, True, Obs(SCORED, d=0.01, se=0.01))]
    out = settle(seats, CFG)
    assert [o.status for o in out] == [CARRIED, CARRIED] and out[0].track.sum_w is None
    assert "sum_w" not in sprt.outcome_row(out[0])
    limited = settle(seats, dataclasses.replace(CFG, max_rounds=2))
    assert [(o.status, o.reason) for o in limited] == [(DROPPED, f"dropped: {sprt.ROUND_LIMIT}")] * 2
    row = sprt.outcome_row(sprt.Outcome(0, CARRIED, "kept", known))
    assert (row["sum_w"], row["sum_wd"]) == (100.0, 1.0) and sprt.row_track(row) == known
