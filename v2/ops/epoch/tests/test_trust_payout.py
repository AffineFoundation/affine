"""Tests for SN120 > 0 crown floor, rolling W=8 trust score T_i, and 5-king UID 0 burn payout."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from sn120_epoch import close_epoch, config, open_epoch, score, state as st, trust_payout
from conftest import outcome
from test_e2e import build as build_e2e_cfg, run_dispatch

# Also import sn120_v2.payout to verify exact parity between epoch and v2 payout modules
V2_DIR = Path(__file__).resolve().parents[3]
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))
from sn120_v2 import payout as v2_payout  # noqa: E402


def _weights(n: int = 20) -> list[float]:
    return [1.0] * n


def _king(passes: int, n: int = 20, k: int = 4) -> dict:
    s = "P" * passes + "F" * (n - passes)
    return score.king_score([s] * k, _weights(n))


def _entry(qpos: int, uid: int, hotkey: str, passes: int, n: int = 20) -> dict:
    return {
        "queue_pos": qpos,
        "seat": f"s-{uid}-{qpos}",
        "uid": uid,
        "hotkey": hotkey,
        "outcomes": ["P" * passes + "F" * (n - passes)],
        "eligible": True,
    }


def test_positive_delta_crown_floor_crowns_above_zero_and_skips_at_or_below_zero():
    w = _weights(20)
    king = _king(10, 20)  # king score = 0.50

    # Slightly above king (+0.05, low z) -> crowns under positive_delta
    res_pos = score.decide([_entry(0, 7, "hk7", 11, 20)], w, king, rule="positive_delta", fwer=0.10)
    assert res_pos["crown"] is True
    assert res_pos["winner"]["uid"] == 7
    assert math.isclose(res_pos["winner"]["delta"], 0.05, abs_tol=1e-12)

    # Exactly equal to king (delta == 0.0) -> does NOT crown
    res_zero = score.decide([_entry(0, 7, "hk7", 10, 20)], w, king, rule="positive_delta", fwer=0.10)
    assert res_zero["crown"] is False
    assert math.isclose(res_zero["winner"]["delta"], 0.0, abs_tol=1e-12)

    # Worse than king (delta < 0.0) -> does NOT crown
    res_neg = score.decide([_entry(0, 7, "hk7", 8, 20)], w, king, rule="positive_delta", fwer=0.10)
    assert res_neg["crown"] is False
    assert res_neg["winner"]["delta"] < 0.0

    # Missing king bank -> does NOT crown
    res_noking = score.decide([_entry(0, 7, "hk7", 15, 20)], w, None, rule="positive_delta", fwer=0.10)
    assert res_noking["crown"] is False
    assert "king bank" in res_noking["reason"]

    # Ineligible top scorer skipped; next eligible with delta > 0 wins
    entries = [_entry(0, 1, "hk1", 15, 20), _entry(1, 2, "hk2", 12, 20)]
    res_elig = score.decide(entries, w, king, rule="positive_delta", fwer=0.10, eligible=lambda r: r["uid"] != 1)
    assert res_elig["crown"] is True
    assert res_elig["winner"]["uid"] == 2


def test_config_accepts_positive_delta_and_trust_payout_validation():
    cfg = config.load(overrides={
        "crown_bar": "positive_delta",
        "trust_payout": {"enabled": True, "trust_window": 8, "delta_target": 0.02, "kings_window": 5, "burn_uid": 0},
    })
    assert cfg["crown_bar"] == "positive_delta"
    assert cfg["trust_payout"]["enabled"] is True

    for bad_tp in (
        {"trust_window": 0},
        {"kings_window": 0},
        {"delta_target": 0.0},
        {"delta_target": -0.01},
        {"burn_uid": -1},
        {"enabled": "yes"},
    ):
        with pytest.raises(config.ConfigError):
            config.load(overrides={"trust_payout": bad_tp})


def test_trust_score_sybil_consistent_ramp_decay_and_negative_penalty():
    W = 8
    dt = 0.01

    # 1. Fresh Sybil getting lucky on Epoch 1 with delta = delta_target -> T = 1/8 = 0.125
    hist_sybil = [trust_payout.EpochDeltaRecord(epoch_id=1, hotkey="sybil", uid=9, delta=0.01)]
    assert math.isclose(trust_payout.compute_trust_score("sybil", 1, hist_sybil, trust_window=W, delta_target=dt), 0.125)

    # 2. Consistent miner submitting delta = 0.01 every epoch ramps smoothly to 1.0 by Epoch 8
    hist_steady = [trust_payout.EpochDeltaRecord(epoch_id=e, hotkey="steady", uid=2, delta=0.01) for e in range(1, 11)]
    for e in range(1, 9):
        t = trust_payout.compute_trust_score("steady", e, hist_steady, trust_window=W, delta_target=dt)
        assert math.isclose(t, e / 8.0, abs_tol=1e-12)
    # Epoch 9 & 10 stay clipped at 1.0
    assert trust_payout.compute_trust_score("steady", 10, hist_steady, trust_window=W, delta_target=dt) == 1.0

    # 3. Missed-epoch decay: steady stops submitting after Epoch 8
    # At Epoch 12, window is [5..12], only epochs 5,6,7,8 have +0.01 -> 4/8 = 0.5
    hist_stop = [trust_payout.EpochDeltaRecord(epoch_id=e, hotkey="steady", uid=2, delta=0.01) for e in range(1, 9)]
    assert math.isclose(trust_payout.compute_trust_score("steady", 12, hist_stop, trust_window=W, delta_target=dt), 0.5)
    # At Epoch 16, window is [9..16], all missed -> 0.0
    assert trust_payout.compute_trust_score("steady", 16, hist_stop, trust_window=W, delta_target=dt) == 0.0

    # 4. Negative-delta penalty subtracts directly and clips at 0.0
    hist_neg = [
        trust_payout.EpochDeltaRecord(epoch_id=1, hotkey="rug", uid=3, delta=0.02),
        trust_payout.EpochDeltaRecord(epoch_id=2, hotkey="rug", uid=3, delta=0.02),
        trust_payout.EpochDeltaRecord(epoch_id=3, hotkey="rug", uid=3, delta=-0.03),
    ]
    # sum = 0.01, denom = 0.08 -> 0.125
    assert math.isclose(trust_payout.compute_trust_score("rug", 3, hist_neg, trust_window=W, delta_target=dt), 0.125)
    hist_neg.append(trust_payout.EpochDeltaRecord(epoch_id=4, hotkey="rug", uid=3, delta=-0.05))
    # sum = -0.04 -> clipped to 0.0
    assert trust_payout.compute_trust_score("rug", 4, hist_neg, trust_window=W, delta_target=dt) == 0.0


def test_five_king_payout_invariants_and_v2_parity():
    reg = {1: "hk1", 2: "hk2", 3: "hk3", 4: "hk4", 5: "hk5"}

    def check_both(slots, registered):
        w_ep = trust_payout.compute_five_king_weights(slots, registered, kings_window=5, burn_uid=0)
        v2_slots = [v2_payout.TrustCrownSlot(s.epoch_id, s.uid, s.hotkey, s.trust_score) for s in slots]
        w_v2 = v2_payout.trust_weights(v2_slots, registered, kings_window=5, burn_uid=0)
        assert set(w_ep) == set(w_v2)
        for uid in w_ep:
            assert math.isclose(w_ep[uid], w_v2[uid], abs_tol=1e-12)
        assert math.isclose(math.fsum(w_ep.values()), 1.0, abs_tol=1e-9)
        return w_ep

    # Case 1: Early epoch (< 5 crowns): 1 fresh Sybil with T=0.125 -> 0.2 * 0.125 = 0.025, burn = 0.975
    w1 = check_both([trust_payout.CrownSlot(1, 1, "hk1", 0.125)], reg)
    assert math.isclose(w1[1], 0.025)
    assert math.isclose(w1[0], 0.975)

    # Case 2: Repeat winner holding 3 of 5 slots + 1 null/burn slot + 1 other miner
    slots = [
        trust_payout.CrownSlot(1, 1, "hk1", 0.5),   # 0.10 to uid 1
        trust_payout.CrownSlot(2, None, None, 0.0), # 0.20 burn
        trust_payout.CrownSlot(3, 1, "hk1", 0.75),  # 0.15 to uid 1
        trust_payout.CrownSlot(4, 2, "hk2", 1.0),   # 0.20 to uid 2
        trust_payout.CrownSlot(5, 1, "hk1", 1.0),   # 0.20 to uid 1
    ]
    w2 = check_both(slots, reg)
    assert math.isclose(w2[1], 0.45)
    assert math.isclose(w2[2], 0.20)
    assert math.isclose(w2[0], 0.35)

    # Case 3: Deregistered hotkey (uid 2 rotated to another hotkey) -> its 0.20 burns to UID 0
    reg_rotated = {1: "hk1", 2: "hk_new_owner"}
    w3 = check_both(slots, reg_rotated)
    assert math.isclose(w3[1], 0.45)
    assert 2 not in w3
    assert math.isclose(w3[0], 0.55)

    # Case 4: Window eviction (6th epoch evicts Epoch 1) + full trust = 0 burn
    full_slots = [
        trust_payout.CrownSlot(1, 1, "hk1", 0.2),  # evicted!
        trust_payout.CrownSlot(2, 2, "hk2", 1.0),
        trust_payout.CrownSlot(3, 3, "hk3", 1.0),
        trust_payout.CrownSlot(4, 4, "hk4", 1.0),
        trust_payout.CrownSlot(5, 5, "hk5", 1.0),
        trust_payout.CrownSlot(6, 1, "hk1", 1.0),
    ]
    w4 = check_both(full_slots, reg)
    assert 0 not in w4
    for uid in (1, 2, 3, 4, 5):
        assert math.isclose(w4[uid], 0.2)

    # Case 5: All null/burn slots -> 100% burn to UID 0
    w5 = check_both([trust_payout.CrownSlot(e, None, None, 0.0) for e in range(1, 6)], reg)
    assert w5 == {0: 1.0}


def test_close_epoch_e2e_with_positive_delta_and_trust_payout(tmp_path, hooks_factory):
    # Case A: positive delta crowns and computes 5-king trust payout
    root_a = tmp_path / "pos"
    cfg_a = build_e2e_cfg(root_a, "positive_delta")
    data_a = json.loads(cfg_a.read_text())
    data_a["trust_payout"] = {"enabled": True, "trust_window": 8, "delta_target": 0.05, "kings_window": 5, "burn_uid": 0}
    cfg_a.write_text(json.dumps(data_a))

    hooks_a, _ = hooks_factory(root_a)
    assert open_epoch.main(["--config", str(cfg_a), "--apply", "--i-have-owner-decision"], hooks_a, lambda *_: None) == 0
    # King bank is 0.50; UID 12 scores 0.70 (delta = +0.20), others below 0.50
    records_pos = {
        10: {"status": "decided", "challenger_outcomes": [outcome(0.30)]},
        11: {"status": "decided", "challenger_outcomes": [outcome(0.40)]},
        12: {"status": "decided", "challenger_outcomes": [outcome(0.70)]},
        13: {"status": "infra", "challenger_outcomes": [outcome(0.9)[:700]]},
        14: {"status": "invalid_batch", "challenger_outcomes": []},
    }
    run_dispatch(root_a, records_pos)
    assert close_epoch.main(["--config", str(cfg_a), "--apply"], hooks_a, lambda *_: None) == 0

    plan_a = json.loads((st.epochs_dir(root_a) / "epoch-0001.crown-plan.json").read_text())
    assert plan_a["crown"] is True
    assert plan_a["uid"] == 12
    tp_a = plan_a["trust_payout"]
    # delta ~ +0.20 under non-uniform draw weights; W*delta_target = 8*0.05 = 0.40 -> T_winner = delta / 0.40
    expected_t = plan_a["delta"] / (8 * 0.05)
    assert 0.49 < expected_t < 0.51
    assert math.isclose(tp_a["crown_slot"]["trust_score"], expected_t, abs_tol=1e-12)
    # 1st crown of 5 slots: winner UID 12 gets 0.2 * T_winner, burn UID 0 gets 1 - 0.2 * T_winner
    weights_a = {int(k): float(v) for k, v in tp_a["weights"].items()}
    assert math.isclose(weights_a[12], 0.2 * expected_t, abs_tol=1e-12)
    assert math.isclose(weights_a[0], 1.0 - 0.2 * expected_t, abs_tol=1e-12)

    state_doc_a = json.loads((st.epochs_dir(root_a) / "trust-payout-state.json").read_text())
    assert state_doc_a["last_epoch"] == 1
    assert len(state_doc_a["crown_slots"]) == 1

    # Case B: all batches <= king (delta <= 0) -> no crown, null/burn slot, 100% burn to UID 0
    root_b = tmp_path / "neg"
    cfg_b = build_e2e_cfg(root_b, "positive_delta")
    data_b = json.loads(cfg_b.read_text())
    data_b["trust_payout"] = {"enabled": True, "trust_window": 8, "delta_target": 0.05, "kings_window": 5, "burn_uid": 0}
    cfg_b.write_text(json.dumps(data_b))

    hooks_b, _ = hooks_factory(root_b)
    assert open_epoch.main(["--config", str(cfg_b), "--apply", "--i-have-owner-decision"], hooks_b, lambda *_: None) == 0
    records_neg = {
        10: {"status": "decided", "challenger_outcomes": [outcome(0.30)]},
        11: {"status": "decided", "challenger_outcomes": [outcome(0.40)]},
        12: {"status": "decided", "challenger_outcomes": [outcome(0.45)]},
        13: {"status": "infra", "challenger_outcomes": [outcome(0.9)[:700]]},
        14: {"status": "invalid_batch", "challenger_outcomes": []},
    }
    run_dispatch(root_b, records_neg)
    assert close_epoch.main(["--config", str(cfg_b), "--apply"], hooks_b, lambda *_: None) == 0

    plan_b = json.loads((st.epochs_dir(root_b) / "epoch-0001.crown-plan.json").read_text())
    assert plan_b["crown"] is False
    tp_b = plan_b["trust_payout"]
    assert tp_b["crown_slot"]["uid"] is None
    weights_b = {int(k): float(v) for k, v in tp_b["weights"].items()}
    assert weights_b == {0: 1.0}
