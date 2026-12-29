"""Unit tests for pooled_z_minus1_sq precision-weighted miner weights and feed parity."""
from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
from pathlib import Path

import pytest

from sn120_v2.sync.scoring import (
    CreditEntry,
    PooledDeltaEntry,
    compute_decayed_weights,
    compute_pooled_z2_weights,
)


def _load_feed_module():
    path = Path(__file__).resolve().parents[2] / "ops" / "sn120_sync" / "sync_public_feed.py"
    spec = importlib.util.spec_from_file_location("sync_public_feed", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_consistent_multi_round_miner_beats_one_lucky_round():
    now = 1_800_000_000.0
    deltas = [
        PooledDeltaEntry("sync_0003", "hk_lucky", 10, 0.016, 0.0082, now),
        PooledDeltaEntry("sync_0000", "hk_steady", 20, 0.009, 0.0082, now),
        PooledDeltaEntry("sync_0001", "hk_steady", 20, 0.009, 0.0082, now),
        PooledDeltaEntry("sync_0002", "hk_steady", 20, 0.009, 0.0082, now),
        PooledDeltaEntry("sync_0003", "hk_steady", 20, 0.009, 0.0082, now),
    ]
    res = compute_pooled_z2_weights(deltas, [], now_ts=now)
    assert res.weights_rule == "pooled_z_minus1_sq"
    assert res.z_margin == pytest.approx(1.0)
    assert not res.fallback_used
    assert not res.is_burn_fallback
    assert res.pooled_by_hotkey["hk_steady"].z > res.pooled_by_hotkey["hk_lucky"].z
    assert res.weights_by_hotkey["hk_steady"] > res.weights_by_hotkey["hk_lucky"]
    assert sum(res.weights_by_hotkey.values()) == pytest.approx(1.0)
    assert sum(res.weights_by_uid.values()) == pytest.approx(1.0)


def test_exponential_decay_and_drought_cutoff():
    now = 1_800_000_000.0
    hour = 3600.0
    deltas = [
        PooledDeltaEntry("r0", "hk_expired", 1, 0.05, 0.005, now - 31.0 * hour),
        PooledDeltaEntry("r1", "hk_old", 2, 0.03, 0.01, now - 6.0 * hour),
        PooledDeltaEntry("r2", "hk_new", 3, 0.03, 0.01, now),
    ]
    res = compute_pooled_z2_weights(deltas, [], now_ts=now, half_life_hours=6.0, drought_half_lives=5.0)
    assert "hk_expired" not in res.pooled_by_hotkey
    assert "hk_expired" not in res.weights_by_hotkey
    z_new = 3.0
    z_old = 3.0 / math.sqrt(2.0)
    assert res.pooled_by_hotkey["hk_new"].z == pytest.approx(z_new)
    assert res.pooled_by_hotkey["hk_old"].z == pytest.approx(z_old)
    raw_new = (z_new - 1.0) ** 2
    raw_old = (z_old - 1.0) ** 2
    assert res.weights_by_hotkey["hk_new"] == pytest.approx(raw_new / (raw_new + raw_old))
    assert res.weights_by_hotkey["hk_old"] == pytest.approx(raw_old / (raw_new + raw_old))


def test_fallback_to_rarity_ledger_when_no_z_above_margin():
    now = 1_800_000_000.0
    # Positive z <= 1.0 should still trigger fallback under z_margin=1.0
    deltas = [
        PooledDeltaEntry("r1", "hk_a", 11, 0.007, 0.008, now),  # z = 0.875 <= 1.0
        PooledDeltaEntry("r1", "hk_b", 12, 0.008, 0.008, now),  # z = 1.000 <= 1.0
    ]
    credits = [
        CreditEntry("r1", "hk_a", 11, 0.75, now),
        CreditEntry("r1", "hk_b", 12, 0.25, now),
    ]
    res = compute_pooled_z2_weights(deltas, credits, now_ts=now)
    ledger = compute_decayed_weights(credits, now_ts=now)
    assert res.weights_rule == "pooled_z_minus1_sq"
    assert res.fallback_used is True
    assert res.is_burn_fallback is False
    assert res.weights_by_hotkey == ledger.weights_by_hotkey
    assert res.weights_by_uid == ledger.weights_by_uid
    assert res.weights_by_hotkey["hk_a"] == pytest.approx(0.75)
    assert res.weights_by_hotkey["hk_b"] == pytest.approx(0.25)


def test_burn_fallback_when_no_z_above_margin_and_no_credits():
    now = 1_800_000_000.0
    deltas = [PooledDeltaEntry("r1", "hk_a", 11, 0.004, 0.008, now)]  # z = 0.5 <= 1.0
    res = compute_pooled_z2_weights(deltas, [], now_ts=now)
    assert res.fallback_used is True
    assert res.is_burn_fallback is True
    assert res.weights_by_hotkey == {"burn": 1.0}
    assert res.weights_by_uid == {0: 1.0}


def test_normalization_margin_and_sub_margin_gets_zero():
    now = 1_800_000_000.0
    deltas = [
        PooledDeltaEntry("r1", "hk_z3", 1, 0.015, 0.005, now),    # z = 3.0 -> (3-1)^2 = 4.0
        PooledDeltaEntry("r1", "hk_z2", 2, 0.010, 0.005, now),    # z = 2.0 -> (2-1)^2 = 1.0
        PooledDeltaEntry("r1", "hk_z09", 6, 0.0045, 0.005, now),  # z = 0.9 -> 0.0
        PooledDeltaEntry("r1", "hk_neg", 3, -0.02, 0.005, now),
        PooledDeltaEntry("r1", "hk_bad_se", 4, 0.05, 0.0, now),
        PooledDeltaEntry("r1", "hk_neg_se", 5, 0.05, -0.01, now),
    ]
    res = compute_pooled_z2_weights(deltas, [], now_ts=now)
    assert "hk_z09" not in res.weights_by_hotkey
    assert res.pooled_by_hotkey["hk_z09"].weight == 0.0
    assert "hk_neg" not in res.weights_by_hotkey
    assert res.pooled_by_hotkey["hk_neg"].weight == 0.0
    assert "hk_bad_se" not in res.pooled_by_hotkey
    assert "hk_neg_se" not in res.pooled_by_hotkey
    assert res.weights_by_hotkey["hk_z3"] == pytest.approx(0.8)
    assert res.weights_by_hotkey["hk_z2"] == pytest.approx(0.2)
    assert sum(res.weights_by_hotkey.values()) == pytest.approx(1.0)


def test_legacy_zero_margin_preserves_pooled_z2():
    now = 1_800_000_000.0
    deltas = [
        PooledDeltaEntry("r1", "hk_pos1", 1, 0.01, 0.005, now),
        PooledDeltaEntry("r1", "hk_pos2", 2, 0.005, 0.005, now),
    ]
    res = compute_pooled_z2_weights(deltas, [], now_ts=now, z_margin=0.0)
    assert res.weights_rule == "pooled_z2"
    assert res.weights_by_hotkey["hk_pos1"] == pytest.approx(0.8)
    assert res.weights_by_hotkey["hk_pos2"] == pytest.approx(0.2)


def test_cloning_loses_weight_under_margin():
    now = 1_800_000_000.0
    single_deltas = [
        PooledDeltaEntry(f"r{i}", "hk_main", 1, 0.01, 0.008, now) for i in range(4)
    ] + [
        PooledDeltaEntry(f"r{i}", "hk_other", 2, 0.01, 0.008, now) for i in range(2)
    ]
    res_single = compute_pooled_z2_weights(single_deltas, [], now_ts=now)

    clone_deltas = [
        PooledDeltaEntry("r0", "hk_clone1", 1, 0.01, 0.008, now),
        PooledDeltaEntry("r1", "hk_clone1", 1, 0.01, 0.008, now),
        PooledDeltaEntry("r2", "hk_clone2", 3, 0.01, 0.008, now),
        PooledDeltaEntry("r3", "hk_clone2", 3, 0.01, 0.008, now),
    ] + [
        PooledDeltaEntry(f"r{i}", "hk_other", 2, 0.01, 0.008, now) for i in range(2)
    ]
    res_clone = compute_pooled_z2_weights(clone_deltas, [], now_ts=now)

    combined_clone_w = res_clone.weights_by_hotkey["hk_clone1"] + res_clone.weights_by_hotkey["hk_clone2"]
    assert combined_clone_w < res_single.weights_by_hotkey["hk_main"]
    assert res_clone.pooled_by_hotkey["hk_clone1"].z < res_single.pooled_by_hotkey["hk_main"].z


def test_sync_public_feed_parity_with_scoring(tmp_path: Path):
    now = 1_800_000_000.0
    db_path = tmp_path / "sync_state.db"
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE rounds (
            round_id TEXT PRIMARY KEY,
            head_version_id TEXT NOT NULL,
            round_seed TEXT NOT NULL,
            entropy TEXT NOT NULL,
            layout TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at REAL NOT NULL,
            finished_at REAL,
            config_json TEXT NOT NULL,
            draw_json TEXT,
            report_json TEXT
        );
        CREATE TABLE candidates (
            round_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            hotkey TEXT NOT NULL,
            uid INTEGER NOT NULL,
            commit_time REAL NOT NULL,
            batch_sha256 TEXT NOT NULL,
            job_dir TEXT NOT NULL,
            status TEXT NOT NULL,
            adapter_path TEXT,
            train_wall_s REAL,
            gpu_id INTEGER,
            error TEXT,
            PRIMARY KEY (round_id, model_id)
        );
        CREATE TABLE rollouts (
            round_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            task_idx INTEGER NOT NULL,
            sample_idx INTEGER NOT NULL,
            code TEXT NOT NULL
        );
        """
    )
    report0 = {
        "scoring": {
            "n_paired_tasks": 2000,
            "king_pass_rate": 0.80,
            "king": {"model_id": "king", "n_tasks": 2000, "pass_rate": 0.80, "rarity_score": 100.0},
            "models": [
                {"model_id": "m1", "hotkey": "hk_a", "uid": 10, "n_tasks": 2000, "pass_rate": 0.815, "delta": 0.015, "se": 0.008, "credit": 0.7, "rarity_score": 105.0, "rarity_diff": 5.0},
                {"model_id": "m2", "hotkey": "hk_b", "uid": 20, "n_tasks": 2000, "pass_rate": 0.795, "delta": -0.005, "se": 0.008, "credit": 0.3, "rarity_score": 101.0, "rarity_diff": 1.0},
            ],
            "winner": {"model_id": "m1", "hotkey": "hk_a", "uid": 10},
            "promoted": True,
            "credit": 1.0,
            "scoring_rule": "rarity_1_over_k_mean",
        },
        "promotion": {"new_head_version_id": "head_v1", "mode": "replay_fold"},
        "timings": {"eval_s": 1000.0, "train_s": 300.0},
    }
    report1 = {
        "scoring": {
            "n_paired_tasks": 2000,
            "king_pass_rate": 0.81,
            "king": {"model_id": "king", "n_tasks": 2000, "pass_rate": 0.81, "rarity_score": 100.0},
            "models": [
                {"model_id": "m3", "hotkey": "hk_a", "uid": 10, "n_tasks": 2000, "pass_rate": 0.825, "delta": 0.015, "se": 0.008, "credit": 0.6, "rarity_score": 104.0, "rarity_diff": 4.0},
                {"model_id": "m4", "hotkey": "hk_c", "uid": 30, "n_tasks": 2000, "pass_rate": 0.822, "delta": 0.012, "se": 0.008, "credit": 0.4, "rarity_score": 102.0, "rarity_diff": 2.0},
            ],
            "winner": {"model_id": "m3", "hotkey": "hk_a", "uid": 10},
            "promoted": True,
            "credit": 1.0,
            "scoring_rule": "rarity_1_over_k_mean",
        },
        "promotion": {"new_head_version_id": "head_v2", "mode": "replay_fold"},
        "timings": {"eval_s": 1000.0, "train_s": 300.0},
    }
    t0 = now - 7200.0
    t1 = now - 1800.0
    con.execute(
        "INSERT INTO rounds VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("sync_0000", "head_v0", "s0", "e0", "l0", "completed", t0 - 1500, t0, "{}", "{}", json.dumps(report0)),
    )
    con.execute(
        "INSERT INTO rounds VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("sync_0001", "head_v1", "s1", "e1", "l1", "completed", t1 - 1500, t1, "{}", "{}", json.dumps(report1)),
    )
    con.commit()
    con.close()

    feed_mod = _load_feed_module()
    feed = feed_mod.build(db_path, now_ts=now)
    assert feed["rules"]["weights_rule"] == "pooled_z_minus1_sq"
    assert feed["rules"]["draw"]["active_frac"] == pytest.approx(0.95)
    assert feed["rules"]["draw"]["regression_easy_frac"] == pytest.approx(0.05)
    w = feed["weights"]
    assert w["weights_rule"] == "pooled_z_minus1_sq"
    assert w["z_margin"] == pytest.approx(1.0)
    assert w["fallback_used"] is False
    assert w["head_version_id"] == "head_v2"

    expected = compute_pooled_z2_weights(
        [
            PooledDeltaEntry("sync_0000", "hk_a", 10, 0.015, 0.008, t0),
            PooledDeltaEntry("sync_0000", "hk_b", 20, -0.005, 0.008, t0),
            PooledDeltaEntry("sync_0001", "hk_a", 10, 0.015, 0.008, t1),
            PooledDeltaEntry("sync_0001", "hk_c", 30, 0.012, 0.008, t1),
        ],
        [
            CreditEntry("sync_0000", "hk_a", 10, 0.7, t0),
            CreditEntry("sync_0000", "hk_b", 20, 0.3, t0),
            CreditEntry("sync_0001", "hk_a", 10, 0.6, t1),
            CreditEntry("sync_0001", "hk_c", 30, 0.4, t1),
        ],
        now_ts=now,
    ).to_dict()

    assert w["weights_by_hotkey"] == pytest.approx(expected["weights_by_hotkey"])
    assert w["weights_by_uid"] == pytest.approx(expected["weights_by_uid"])
    assert w["decayed_scores"] == pytest.approx(expected["decayed_scores"])
    for hk in ("hk_a", "hk_b", "hk_c"):
        assert w["pooled_by_hotkey"][hk]["mu"] == pytest.approx(expected["pooled_by_hotkey"][hk]["mu"])
        assert w["pooled_by_hotkey"][hk]["se"] == pytest.approx(expected["pooled_by_hotkey"][hk]["se"])
        assert w["pooled_by_hotkey"][hk]["z"] == pytest.approx(expected["pooled_by_hotkey"][hk]["z"])
