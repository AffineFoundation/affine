"""Emission ramp cap: trust_payout.max_miner_emission limits total non-burn miner weight (Jacob t1685u)."""
from __future__ import annotations

import math

import pytest

from sn120_epoch import config, trust_payout


def _slots():
    return [trust_payout.CrownSlot(epoch_id=i, uid=10 + i, hotkey=f"hk{i}", trust_score=1.0) for i in range(5)]


def _reg(slots):
    return {s.uid: s.hotkey for s in slots}


def test_default_cap_is_one_and_unchanged():
    slots = _slots()
    base = trust_payout.compute_five_king_weights(slots, _reg(slots))
    same = trust_payout.compute_five_king_weights(slots, _reg(slots), max_miner_emission=1.0)
    assert base == same
    assert math.isclose(sum(w for u, w in base.items() if u != 0), 1.0)
    assert trust_payout.TrustPayoutConfig().max_miner_emission == 1.0


def test_cap_010_limits_miners_to_ten_percent_and_burns_rest():
    slots = _slots()
    w = trust_payout.compute_five_king_weights(slots, _reg(slots), max_miner_emission=0.10)
    miners = sum(v for u, v in w.items() if u != 0)
    assert miners <= 0.10 + 1e-12
    assert math.isclose(miners, 0.10, abs_tol=1e-9)
    assert w[0] >= 0.90 - 1e-9
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    # proportional: five equal kings each get 0.02
    assert all(math.isclose(w[10 + i], 0.02, abs_tol=1e-9) for i in range(5))


def test_cap_does_not_raise_miner_share_below_cap():
    slots = [trust_payout.CrownSlot(epoch_id=1, uid=11, hotkey="hk", trust_score=0.2)]
    w = trust_payout.compute_five_king_weights(slots, {11: "hk"}, max_miner_emission=0.10)
    assert math.isclose(w[11], 0.04, abs_tol=1e-9)  # 0.2 * 1/5 unchanged
    assert math.isclose(w[0], 0.96, abs_tol=1e-9)


def test_record_epoch_uses_config_cap(tmp_path):
    cfg = trust_payout.TrustPayoutConfig(max_miner_emission=0.10)
    dec = {"crown": True, "winner": {"uid": 7, "hotkey": "hk7"}, "scores": []}
    out = trust_payout.record_epoch_trust_payout(tmp_path / "tp.json", 4, dec, cfg=cfg)
    miners = sum(v for u, v in out["weights"].items() if u != 0)
    assert miners <= 0.10 + 1e-9


@pytest.mark.parametrize("bad", [-0.1, 1.5, True, "0.1"])
def test_invalid_cap_rejected(bad):
    with pytest.raises(ValueError):
        trust_payout.TrustPayoutConfig(max_miner_emission=bad)
