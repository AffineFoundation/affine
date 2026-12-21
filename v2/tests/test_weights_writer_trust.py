"""weights_writer trust-payout mode: intentional UID 0 burn allowed only with an explicit opt-in."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from sn120_v2 import weights_writer as ww
from sn120_v2.errors import ContractError
from test_weights_writer import Rig  # noqa: F401

EPOCH = Path(__file__).resolve().parents[1] / "ops" / "epoch"
if str(EPOCH) not in sys.path:
    sys.path.insert(0, str(EPOCH))
from sn120_epoch import trust_payout as tp  # noqa: E402


@pytest.fixture
def rig(tmp_path) -> Rig:
    return Rig(tmp_path / "writer")


def trust_state(tmp_path, slots, name="trust.json"):
    """Build a real trust-payout state from crown slots via the epoch module."""
    reg = {uid: f"hk{uid}" for uid in range(16)}
    weights = tp.compute_five_king_weights(slots, reg, kings_window=5, burn_uid=0)
    path = tmp_path / name
    tp_cfg = tp.TrustPayoutConfig()
    doc = {"schema": "sn120-trust-payout-state-v1", "payout_mode": "trust_5king", "allow_burn_uid_weight": True,
           "config": {"trust_window": 8, "delta_target": 0.005, "kings_window": 5, "burn_uid": 0},
           "latest_weights": {str(k): v for k, v in weights.items()}}
    path.write_text(json.dumps(doc))
    return path, weights


def submitted(rig):
    return dict(rig.chain.weights)


def test_full_burn_on_null_crown_epoch_is_submitted(rig, tmp_path):
    path, w = trust_state(tmp_path, [tp.CrownSlot(e, None, None, 0.0) for e in range(1, 6)])
    assert w == {0: 1.0}
    r = rig.run(trust_payout_path=path)
    assert r.status == "set", r
    assert submitted(rig) == {0: 1.0}


def test_empty_slots_early_epoch_full_burn(rig, tmp_path):
    path, w = trust_state(tmp_path, [])
    assert w == {0: 1.0}
    assert rig.run(trust_payout_path=path).status == "set"
    assert submitted(rig) == {0: 1.0}


def test_partial_burn_when_trust_below_one_or_fewer_than_five_kings(rig, tmp_path):
    path, w = trust_state(tmp_path, [tp.CrownSlot(1, 1, "hk1", 0.125)])
    assert math.isclose(w[1], 0.025) and math.isclose(w[0], 0.975)
    assert rig.run(trust_payout_path=path).status == "set"
    got = submitted(rig)
    assert math.isclose(got[1], 0.025) and math.isclose(got[0], 0.975)

    rig.chain.advance(1000)
    rig.chain.now += 7200
    path2, w2 = trust_state(tmp_path, [tp.CrownSlot(e, e, f"hk{e}", 0.5) for e in range(1, 6)], "t2.json")
    assert math.isclose(w2[0], 0.5)
    r2 = rig.run(trust_payout_path=path2, force=True)
    assert r2.status == "set", r2
    got = submitted(rig)
    assert math.isclose(got[0], 0.5) and all(math.isclose(got[u], 0.1) for u in range(1, 6))


def test_zero_burn_when_five_kings_have_full_trust(rig, tmp_path):
    path, w = trust_state(tmp_path, [tp.CrownSlot(e, e, f"hk{e}", 1.0) for e in range(1, 6)])
    assert 0 not in w
    assert rig.run(trust_payout_path=path).status == "set"
    assert submitted(rig) == {u: 0.2 for u in range(1, 6)}


def test_legacy_mode_still_refuses_burn_and_unflagged_state(rig, tmp_path):
    rig.chain.keys.update({1: "new-a", 2: "new-b"})  # no king registered -> legacy table would burn
    r = rig.run()
    assert r.status == "deferred" and "never burns" in r.reason
    assert rig.chain.submissions == 0

    # a trust state without the explicit opt-in is refused, even if passed
    path, _ = trust_state(tmp_path, [tp.CrownSlot(1, 1, "hk1", 0.5)])
    doc = json.loads(path.read_text()); doc["allow_burn_uid_weight"] = False; path.write_text(json.dumps(doc))
    rig.chain.now += 7200
    r = rig.run(trust_payout_path=path)
    assert r.status == "deferred" and "opt in" in r.reason
    assert rig.chain.submissions == 0


@pytest.mark.parametrize("bad", [
    {"0": 0.5, "1": 0.4},            # sum != 1
    {"0": 0.9, "1": -0.1, "2": 0.2}, # negative
    {"0": 0.5, "1": float("nan")},   # non-finite
    {"0": 0.1, "1": 1.0},            # miners exceed 1
    {"0": 0.5, "x": 0.5},            # invalid uid
    {"0": 0.5, "99": 0.5},           # uid not on chain
    {},
])
def test_invalid_trust_tables_are_refused(rig, tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema": "sn120-trust-payout-state-v1", "payout_mode": "trust_5king",
                                "allow_burn_uid_weight": True, "latest_weights": bad}))
    r = rig.run(trust_payout_path=path)
    assert r.status == "deferred" and "trust payout refused" in r.reason
    assert rig.chain.submissions == 0


def test_validate_trust_table_accepts_string_keys_and_checks_burn():
    assert ww.validate_trust_table({"1": 0.25, "0": 0.75}, 0) == {0: 0.75, 1: 0.25}
    with pytest.raises(ContractError):
        ww.validate_trust_table({1: 0.25, 0: 0.70}, 0)


def test_close_epoch_state_file_carries_opt_in(tmp_path):
    decision = {"crown": True, "winner": {"uid": 3, "hotkey": "hk3", "delta": 0.01},
                "scores": [{"uid": 3, "hotkey": "hk3", "complete": True, "delta": 0.01}]}
    path = tmp_path / "trust-payout-state.json"
    tp.record_epoch_trust_payout(path, 1, decision)
    doc = ww.load_trust_payout(path)
    assert doc["payout_mode"] == "trust_5king" and doc["allow_burn_uid_weight"] is True
