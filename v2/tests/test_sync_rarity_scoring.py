"""SN120 synchronous rounds: within-round mean 1/k_t rarity credit (normalized to 1.0), multi-earner ledger, always-crown-best."""

from __future__ import annotations

import math
from pathlib import Path

from sn120_v2.sync.scoring import (
    CandidateMeta,
    CreditEntry,
    compute_decayed_weights,
    score_round,
)
from sn120_v2.sync.state import SyncStateStore
from sn120_v2.types import ERROR, FAIL, PASS


def rows(pattern: str) -> list[list[str]]:
    return [[PASS] if ch == "P" else [FAIL] for ch in pattern]


def by_id(res):
    return {m.model_id: m for m in res.models}


def manual_rarity(king: str, cands: dict[str, str]):
    ids = ["king", *cands]
    pats = {"king": king, **cands}
    r = {i: 0.0 for i in ids}
    for t in range(len(king)):
        k_t = sum(1 for i in ids if pats[i][t] == "P")
        if k_t == 0:
            continue
        for i in ids:
            if pats[i][t] == "P":
                r[i] += 1.0 / k_t
    return r


def test_rarity_scores_and_normalized_mean_credit_formula() -> None:
    king = "PPPPPPFFFF"
    cands = {
        "a": "PPPPPPPPFF",  # 0.8
        "b": "PPPPPPPFFF",  # 0.7
        "c": "PPPFFFFFFF",  # 0.3
    }
    metas = [CandidateMeta(m, f"hk_{m}", i, 100.0 + i) for i, m in enumerate(cands)]
    res = score_round(
        king_codes=rows(king),
        candidate_metas=metas,
        candidate_codes={m: rows(p) for m, p in cands.items()},
    )
    exp = manual_rarity(king, cands)
    m_valid = 10
    assert res.n_valid_tasks == m_valid
    assert math.isclose(res.king_rarity_score, exp["king"], rel_tol=1e-12)
    assert math.isclose(res.king_stats.rarity_score, exp["king"], rel_tol=1e-12)

    mean_pass = sum(p.count("P") / m_valid for p in cands.values()) / len(cands)
    mean_r = sum(exp[m] for m in cands) / len(cands)
    assert math.isclose(res.mean_pass_rate, mean_pass, rel_tol=1e-12)
    assert math.isclose(res.mean_rarity_score, mean_r, rel_tol=1e-12)

    raw = {
        m: max(0.0, pat.count("P") / m_valid - mean_pass) * max(0.0, (exp[m] - mean_r) / m_valid)
        for m, pat in cands.items()
    }
    raw_sum = sum(raw.values())
    models = by_id(res)
    for m, pat in cands.items():
        ms = models[m]
        delta = (pat.count("P") - king.count("P")) / m_valid
        assert math.isclose(ms.delta, delta, abs_tol=1e-12)
        assert math.isclose(ms.rarity_score, exp[m], rel_tol=1e-12)
        assert math.isclose(ms.king_rarity_score, exp["king"], rel_tol=1e-12)
        assert math.isclose(ms.rarity_diff, exp[m] - exp["king"], abs_tol=1e-12)
        assert math.isclose(ms.credit, raw[m] / raw_sum, abs_tol=1e-15)

    assert math.isclose(res.credit, 1.0, rel_tol=1e-12)
    assert math.isclose(sum(m.credit for m in res.models), 1.0, rel_tol=1e-12)

    d = res.to_dict()
    assert d["scoring_rule"] == "rarity_1_over_k_mean"
    assert "z" not in d and "p" not in d
    assert d["models"][0]["rarity_score"] is not None
    assert "rarity_diff" in d["models"][0]
    assert math.isclose(d["mean_pass_rate"], mean_pass, rel_tol=1e-12)
    assert math.isclose(d["mean_rarity_score"], mean_r, rel_tol=1e-12)


def test_always_pays_when_all_challengers_below_king_while_king_holds() -> None:
    # Strong king passes 9/10; all challengers are below king, so king holds,
    # yet above-mean challengers still split 1.0 normalized credit.
    king = "PPPPPPPPPF"
    cands = {
        "a": "PPPPPPPPFF",  # 0.8 (delta = -0.1)
        "b": "PPPPPPPFFF",  # 0.7 (delta = -0.2)
        "c": "PPPPPFFFFF",  # 0.5 (delta = -0.4)
        "d": "PPPPFFFFFF",  # 0.4 (delta = -0.5)
    }
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(cands)]
    res = score_round(
        king_codes=rows(king),
        candidate_metas=metas,
        candidate_codes={m: rows(p) for m, p in cands.items()},
    )
    assert res.promoted is False
    assert res.winner is not None and res.winner.model_id == "a"
    assert not res.winner.is_winner
    models = by_id(res)
    assert models["a"].credit > models["b"].credit > 0.0
    assert models["c"].credit == 0.0
    assert models["d"].credit == 0.0
    assert math.isclose(res.credit, 1.0, rel_tol=1e-12)


def test_solo_challenger_falls_back_to_king_baseline() -> None:
    king = "PPPPPPFFFF"
    better = "PPPPPPPPFF"
    worse = "PPPPFFFFFF"
    res_better = score_round(
        king_codes=rows(king),
        candidate_metas=[CandidateMeta("m1", "hk_1", 1, 10.0)],
        candidate_codes={"m1": rows(better)},
    )
    assert res_better.promoted is True
    assert math.isclose(res_better.mean_pass_rate, 0.6, rel_tol=1e-12)
    assert math.isclose(res_better.mean_rarity_score, res_better.king_rarity_score, rel_tol=1e-12)
    assert math.isclose(res_better.models[0].credit, 1.0, rel_tol=1e-12)
    assert math.isclose(res_better.credit, 1.0, rel_tol=1e-12)

    res_worse = score_round(
        king_codes=rows(king),
        candidate_metas=[CandidateMeta("m1", "hk_1", 1, 10.0)],
        candidate_codes={"m1": rows(worse)},
    )
    assert res_worse.promoted is False
    assert res_worse.models[0].credit == 0.0
    assert res_worse.credit == 0.0


def test_unique_solves_earn_more_than_shared_solves() -> None:
    # 'u' uniquely solves task 5; 's','x','y' share task 4; 'z' is weaker so mean_pass < 5/8.
    king = "PPPPFFFF"
    cands = {
        "u": "PPPPFPFF",
        "s": "PPPPPFFF",
        "x": "PPPPPFFF",
        "y": "PPPPPFFF",
        "z": "PPFFFFFF",
    }
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(cands)]
    res = score_round(
        king_codes=rows(king),
        candidate_metas=metas,
        candidate_codes={m: rows(p) for m, p in cands.items()},
    )
    models = by_id(res)
    assert math.isclose(models["u"].pass_rate, models["s"].pass_rate, abs_tol=1e-12)
    assert models["u"].rarity_score > models["s"].rarity_score
    assert models["u"].credit > models["s"].credit
    assert math.isclose(res.credit, 1.0, rel_tol=1e-12)


def test_zero_credit_when_pass_below_mean_even_if_rarity_above_mean() -> None:
    # noisy breaks 3 easy tasks everyone else passes but uniquely fixes 1 hard task:
    # pass_rate < mean_pass while rarity_score > mean_r -> credit must be 0.
    king = "P" * 8 + "FF"
    cands = {"noisy": "FFFPPPPPPF", **{f"o{i}": king for i in range(6)}}
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(cands)]
    res = score_round(
        king_codes=rows(king),
        candidate_metas=metas,
        candidate_codes={m: rows(p) for m, p in cands.items()},
    )
    noisy = by_id(res)["noisy"]
    assert noisy.pass_rate < res.mean_pass_rate
    assert noisy.rarity_score > res.mean_rarity_score
    assert noisy.credit == 0.0


def test_two_copy_sybil_clone_is_diluted() -> None:
    # Independent strong miners w (uniquely solves tasks 14, 15) and b (uniquely solves 16, 17),
    # plus weak background miners. Cloning w into w_clone splits w's unique solves and pulls
    # mean_pass and mean_r upward, shrinking w + w_clone's combined normalized share.
    king = "P" * 12 + "F" * 8
    w = "P" * 12 + "FFPPFFFF"
    b = "P" * 12 + "FFFFPPFF"
    weak = "P" * 10 + "F" * 10

    base_c = {"w": w, "b": b, "o1": weak, "o2": weak, "o3": weak}
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(base_c)]
    base = score_round(
        king_codes=rows(king),
        candidate_metas=metas,
        candidate_codes={m: rows(p) for m, p in base_c.items()},
    )
    base_w_share = by_id(base)["w"].credit
    assert math.isclose(base_w_share, 0.5, rel_tol=1e-9)

    syb_c = {"w": w, "w_clone": w, "b": b, "o1": weak, "o2": weak}
    metas2 = [
        CandidateMeta(m, "hk_w" if m in ("w", "w_clone") else f"hk_{m}", i, 10.0 + i)
        for i, m in enumerate(syb_c)
    ]
    syb = score_round(
        king_codes=rows(king),
        candidate_metas=metas2,
        candidate_codes={m: rows(p) for m, p in syb_c.items()},
    )
    sm = by_id(syb)
    assert sm["w"].credit < base_w_share
    assert sm["w"].credit + sm["w_clone"].credit < base_w_share
    assert sm["b"].credit > 0.5
    assert math.isclose(syb.credit, 1.0, rel_tol=1e-12)


def test_multi_earner_ledger_and_6h_decay(tmp_path: Path) -> None:
    store = SyncStateStore(tmp_path / "sync_state.db")
    try:
        now = 1_800_000_000.0
        store.record_credit(
            round_id="sync_0006", hotkey="hk_old", uid=9, credit=1.0,
            awarded_at=now - 36 * 3600.0, promoted=True,
        )
        store.record_credit_share(
            round_id="sync_0007", hotkey="hk_a", uid=1, credit=0.6,
            awarded_at=now, promoted=True,
        )
        store.record_credit_share(
            round_id="sync_0007", hotkey="hk_b", uid=2, credit=0.4,
            awarded_at=now - 6 * 3600.0, promoted=False,
        )
        # idempotent on resume
        store.record_credit_share(
            round_id="sync_0007", hotkey="hk_b", uid=2, credit=0.4,
            awarded_at=now - 6 * 3600.0, promoted=False,
        )
        store.record_credit_share(
            round_id="sync_0008", hotkey="hk_b", uid=2, credit=0.4,
            awarded_at=now, promoted=False,
        )
        credits = store.load_credits()
        keys = sorted((c.round_id, c.hotkey) for c in credits)
        assert keys == [
            ("sync_0006", "hk_old"),
            ("sync_0007", "hk_a"),
            ("sync_0007", "hk_b"),
            ("sync_0008", "hk_b"),
        ]
        w = compute_decayed_weights(credits, now_ts=now, half_life_hours=6.0, drought_half_lives=5.0)
        assert "hk_old" not in w.decayed_scores
        assert math.isclose(w.decayed_scores["hk_a"], 0.6, rel_tol=1e-9)
        assert math.isclose(w.decayed_scores["hk_b"], 0.2 + 0.4, rel_tol=1e-9)
        assert math.isclose(w.weights_by_hotkey["hk_a"], 0.5, rel_tol=1e-9)
        assert math.isclose(w.weights_by_hotkey["hk_b"], 0.5, rel_tol=1e-9)
    finally:
        store.close()


def test_symmetric_dropped_tasks_excluded_from_m() -> None:
    king = rows("P" * 150 + "F" * 50)
    cand1 = rows("P" * 165 + "F" * 35)
    cand2 = rows("P" * 155 + "F" * 45)
    cand1[199] = [ERROR]
    res = score_round(
        king_codes=king,
        candidate_metas=[CandidateMeta("m1", "hk1", 1, 1.0), CandidateMeta("m2", "hk2", 2, 2.0)],
        candidate_codes={"m1": cand1, "m2": cand2},
    )
    assert res.symmetric_dropped_tasks == (199,)
    assert res.n_valid_tasks == 199
    assert math.isclose(res.credit, 1.0, rel_tol=1e-12)
    assert math.isclose(by_id(res)["m1"].credit, 1.0, rel_tol=1e-12)
    assert by_id(res)["m2"].credit == 0.0
