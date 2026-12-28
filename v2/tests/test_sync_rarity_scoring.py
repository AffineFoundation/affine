"""SN120 synchronous rounds: 1/k_t rarity credit, multi-earner ledger, always-crown-best."""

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
from sn120_v2.types import FAIL, PASS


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


def test_rarity_scores_and_credit_formula() -> None:
    king = "PPPPPPFFFF"
    cands = {
        "a": "PPPPPPPPFF",  # fixes 2 king failures
        "b": "PPPPPPPF FF".replace(" ", ""),
        "c": "PPPFFFFFFF",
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
    models = by_id(res)
    for m, pat in cands.items():
        ms = models[m]
        delta = (pat.count("P") - king.count("P")) / m_valid
        assert math.isclose(ms.delta, delta, abs_tol=1e-12)
        assert math.isclose(ms.rarity_score, exp[m], rel_tol=1e-12)
        assert math.isclose(ms.king_rarity_score, exp["king"], rel_tol=1e-12)
        assert math.isclose(ms.rarity_diff, exp[m] - exp["king"], abs_tol=1e-12)
        expected = max(0.0, delta) * max(0.0, (exp[m] - exp["king"]) / m_valid)
        assert math.isclose(ms.credit, expected, abs_tol=1e-15)
    d = res.to_dict()
    assert d["scoring_rule"] == "rarity_1_over_k"
    assert "z" not in d and "p" not in d
    assert d["models"][0]["rarity_score"] is not None
    assert "rarity_diff" in d["models"][0]


def test_unique_solves_earn_more_than_shared_solves() -> None:
    # 'u' uniquely solves one hard task; 's' solves one task that two others also solve.
    king = "PPPPFFFF"
    cands = {
        "u": "PPPP PFFF".replace(" ", ""),
        "s": "PPPPPFFF",
        "x": "PPPPPFFF",
        "y": "PPPPPFFF",
    }
    # make s/x/y share task 4, u uniquely solves task 5
    cands = {"u": "PPPPFPFF", "s": "PPPPPFFF", "x": "PPPPPFFF", "y": "PPPPPFFF"}
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(cands)]
    res = score_round(king_codes=rows(king), candidate_metas=metas,
                      candidate_codes={m: rows(p) for m, p in cands.items()})
    models = by_id(res)
    assert math.isclose(models["u"].delta, models["s"].delta, abs_tol=1e-12)
    assert models["u"].rarity_diff > models["s"].rarity_diff
    assert models["u"].credit > models["s"].credit


def test_zero_credit_when_delta_not_positive_even_if_rarity_above_king() -> None:
    # noisy breaks 2 easy tasks everyone else passes but uniquely fixes 1 hard task:
    # delta < 0 while its rarity score is above the king's.
    king = "P" * 8 + "FF"
    cands = {"noisy": "FFPPPPPPPF", **{f"o{i}": king for i in range(6)}}
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(cands)]
    res = score_round(king_codes=rows(king), candidate_metas=metas,
                      candidate_codes={m: rows(p) for m, p in cands.items()})
    noisy = by_id(res)["noisy"]
    assert noisy.delta < 0.0
    assert noisy.rarity_diff > 0.0
    assert noisy.credit == 0.0


def test_two_copy_sybil_clone_is_diluted() -> None:
    # King uniquely passes task 0 (every challenger fails it); w fixes tasks 16 and 17.
    king = "P" * 16 + "F" * 4
    w = "F" + "P" * 15 + "PP" + "FF"
    o = king
    base_c = {"w": w, "o": o, "k1": o, "k2": o, "k3": o}
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(base_c)]
    base = score_round(king_codes=rows(king), candidate_metas=metas,
                       candidate_codes={m: rows(p) for m, p in base_c.items()})
    base_credit = by_id(base)["w"].credit
    assert base_credit > 0.0

    # The same strategy occupies a second slot with an exact clone of w.
    syb_c = {"w": w, "w_clone": w, "o": o, "k1": o, "k2": o}
    metas2 = [CandidateMeta(m, "hk_w" if m in ("w", "w_clone") else f"hk_{m}", i, 10.0 + i)
              for i, m in enumerate(syb_c)]
    syb = score_round(king_codes=rows(king), candidate_metas=metas2,
                      candidate_codes={m: rows(p) for m, p in syb_c.items()})
    sm = by_id(syb)
    assert sm["w"].rarity_diff < by_id(base)["w"].rarity_diff
    assert sm["w"].credit < base_credit
    assert sm["w"].credit + sm["w_clone"].credit < base_credit


def test_crown_highest_positive_delta_tiebreak_rarity_then_commit() -> None:
    king = "PPPPPPFFFF"
    # a and b both +2 tasks (delta 0.2); b's fixes are shared with nobody? construct equal delta.
    cands = {
        "a": "PPPPPPPPFF",
        "b": "PPPPPPPFPF",
        "c": "PPPPPPPFFF",
    }
    metas = [
        CandidateMeta("a", "hk_a", 1, 300.0),
        CandidateMeta("b", "hk_b", 2, 200.0),
        CandidateMeta("c", "hk_c", 3, 100.0),
    ]
    res = score_round(king_codes=rows(king), candidate_metas=metas,
                      candidate_codes={m: rows(p) for m, p in cands.items()})
    models = by_id(res)
    assert math.isclose(models["a"].delta, models["b"].delta)
    assert res.promoted is True
    # equal delta and symmetric rarity -> earlier commit_time (b) wins
    assert math.isclose(models["a"].rarity_diff, models["b"].rarity_diff)
    assert res.winner.model_id == "b"
    assert models["b"].is_winner and not models["a"].is_winner

    # Higher rarity diff breaks a delta tie before commit_time.
    cands2 = {
        "a": "PPPPPPPPFF",  # fixes 6 and 7, both shared with d
        "b": "PPPPPPPFFP",  # fixes 7 and 9; 9 is unique
        "d": "PPPPPPPPFF",
    }
    metas2 = [
        CandidateMeta("a", "hk_a", 1, 100.0),
        CandidateMeta("b", "hk_b", 2, 500.0),
        CandidateMeta("d", "hk_d", 4, 50.0),
    ]
    res2 = score_round(king_codes=rows(king), candidate_metas=metas2,
                       candidate_codes={m: rows(p) for m, p in cands2.items()})
    m2 = by_id(res2)
    assert math.isclose(m2["a"].delta, m2["b"].delta)
    assert m2["b"].rarity_diff > m2["a"].rarity_diff  # b's task-7 fix is unique, a shares task 6/7 with d
    assert res2.winner.model_id == "b"


def test_no_crown_when_all_deltas_non_positive() -> None:
    king = "PPPPPPFFFF"
    cands = {"a": "PPPPPFFFFF", "b": "PPPPPPFFFF", "c": "FFFFPPPPPP"}
    metas = [CandidateMeta(m, f"hk_{m}", i, 10.0 + i) for i, m in enumerate(cands)]
    res = score_round(king_codes=rows(king), candidate_metas=metas,
                      candidate_codes={m: rows(p) for m, p in cands.items()})
    assert res.promoted is False
    assert all(m.credit == 0.0 for m in res.models)
    assert all(not m.is_winner for m in res.models)
    assert res.credit == 0.0


def test_small_positive_delta_crowns_even_below_legacy_z_gate() -> None:
    king = "P" * 80 + "F" * 20
    cand = "P" * 81 + "F" * 19
    res = score_round(king_codes=rows(king), candidate_metas=[CandidateMeta("m", "hk", 1, 1.0)],
                      candidate_codes={"m": rows(cand)})
    w = res.models[0]
    assert w.delta > 0 and w.delta - 2.0 * w.se < 0  # would not clear legacy z = 2
    assert res.promoted is True
    assert w.credit > 0


def test_multi_earner_ledger_accumulates_and_decays_6h(tmp_path: Path) -> None:
    store = SyncStateStore(tmp_path / "s.db")
    try:
        now = 1_000_000.0
        now_legacy = now - 31 * 3600.0
        # Legacy historical winner-only row stays readable.
        store.record_credit(round_id="sync_0006", hotkey="hk_old", uid=9, credit=0.5,
                            awarded_at=now_legacy, promoted=True)
        now = 1_000_000.0
        store.record_credit_share(round_id="sync_0007", hotkey="hk_a", uid=1, credit=1.0,
                                  awarded_at=now - 6 * 3600.0, promoted=True)
        store.record_credit_share(round_id="sync_0007", hotkey="hk_b", uid=2, credit=0.5,
                                  awarded_at=now - 6 * 3600.0, promoted=False)
        # idempotent on resume
        store.record_credit_share(round_id="sync_0007", hotkey="hk_b", uid=2, credit=0.5,
                                  awarded_at=now - 6 * 3600.0, promoted=False)
        store.record_credit_share(round_id="sync_0008", hotkey="hk_b", uid=2, credit=0.25,
                                  awarded_at=now, promoted=False)
        credits = store.load_credits()
        keys = sorted((c.round_id, c.hotkey) for c in credits)
        assert keys == [("sync_0006", "hk_old"), ("sync_0007", "hk_a"),
                        ("sync_0007", "hk_b"), ("sync_0008", "hk_b")]
        legacy = store._conn.execute("SELECT COUNT(*) FROM credits").fetchone()[0]
        assert legacy == 1
        w = compute_decayed_weights(credits, now_ts=now, half_life_hours=6.0, drought_half_lives=5.0)
        # hk_old at t=0 is > 30h old -> expired
        assert "hk_old" not in w.decayed_scores
        assert math.isclose(w.decayed_scores["hk_a"], 0.5, rel_tol=1e-9)
        assert math.isclose(w.decayed_scores["hk_b"], 0.25 + 0.25, rel_tol=1e-9)
        assert math.isclose(w.weights_by_hotkey["hk_a"], 0.5, rel_tol=1e-9)
        assert math.isclose(w.weights_by_hotkey["hk_b"], 0.5, rel_tol=1e-9)
    finally:
        store.close()


def test_symmetric_dropped_tasks_excluded_from_m() -> None:
    from sn120_v2.types import ERROR
    king = rows("P" * 150 + "F" * 50)
    cand = rows("P" * 160 + "F" * 40)
    cand[199] = [ERROR]
    res = score_round(king_codes=king, candidate_metas=[CandidateMeta("m", "hk", 1, 1.0)],
                      candidate_codes={"m": cand})
    assert res.symmetric_dropped_tasks == (199,)
    assert res.n_valid_tasks == 199
    ms = res.models[0]
    exp = max(0.0, ms.delta) * max(0.0, ms.rarity_diff / 199)
    assert math.isclose(ms.credit, exp, abs_tol=1e-15)
