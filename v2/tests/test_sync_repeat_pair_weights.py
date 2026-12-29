"""Tests for the SN120 repeat-pair training weights rule and historical-prefix feed."""
from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from itertools import product
from pathlib import Path
from unittest import TestCase

from sn120_v2.sync.repeat_scoring import (
    Result,
    _max_weight_matching_pure,
    allocation,
    confirmed,
    distribute_units,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_CSV = Path(__file__).resolve().parent / "fixtures" / "sync_0019_evaluations.csv"


def _load_feed_module():
    spec = importlib.util.spec_from_file_location(
        "sync_public_feed",
        REPO_ROOT / "ops" / "sn120_sync" / "sync_public_feed.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def b(k: str, d: float, ident: int, se: float = 1.0) -> Result:
    return Result(k, d, se, str(ident))


class RepeatPairScoringTests(TestCase):
    def test_outlier_cannot_cash_alone(self):
        rounds = [
            [b("b", 0.5, 1), b("c", 2000, 2), b("d", 0, 3), b("e", -1, 4), b("f", -1, 5)],
            [b("b", 0.5, 6), b("d", 0, 7), b("a", -1, 8)],
        ]
        self.assertEqual(allocation(rounds), ({"b": 1.0}, 0.0, "confirmed"))

    def test_stronger_field_reprices_unchanged_results(self):
        history = [
            [b("a", 0.5, 1), b("b", 1, 2), b("d", 0, 3), b("e", 0, 4), b("f", 0, 5)],
            [b("a", 0.5, 6), b("b", 1, 7), b("d", 0, 8), b("e", 0, 9), b("f", 0, 10)],
        ]
        w, bar, mode = allocation(history)
        self.assertEqual((bar, mode), (0, "confirmed"))
        self.assertAlmostEqual(w["b"] / w["a"], 0.8 / 0.5)
        history.append([b(str(i), 0.6, i) for i in range(11, 18)])
        self.assertEqual(allocation(history), ({"b": 1.0}, 0.6, "confirmed"))

    def test_work_clock_and_expiration(self):
        history = [
            [b("a", 1, 1), b("b", -0.5, 2), b("c", -0.5, 3)],
            [b("a", 1, 4), b("b", -0.5, 5), b("c", -0.5, 6)],
        ]
        self.assertEqual(allocation(history), allocation(history + [[]] * 100))
        self.assertEqual(allocation(history)[0], {"a": 1.0})
        tail = [[b("c", -1, 10 + j)] for j in range(16)]
        self.assertNotIn("a", allocation(history + tail)[0])
        self.assertEqual(allocation(history + tail)[2], "per_batch")

    def test_fallback_and_sum(self):
        r = [[b("a", -1, 1), b("b", 0, 2)], [b("a", -1, 3)]]
        w, _bar, m = allocation(r)
        self.assertEqual((w, m), ({"a": 2 / 3, "b": 1 / 3}, "per_batch"))
        for budget in (0, 1, 10, 999, 10**15):
            self.assertEqual(sum(distribute_units(w, budget).values()), budget)
        self.assertEqual(allocation(r, registered={"b"})[0], {"b": 1.0})
        self.assertEqual(allocation(r, registered=set())[2], "keep_previous")
        self.assertEqual(allocation([])[2], "keep_previous")

    def test_duplicates_and_zero_se(self):
        r = [[b("a", 0, 1, 0)], [b("a", 0, 2, 0)]]
        self.assertEqual(allocation(r)[2], "per_batch")
        with self.assertRaises(ValueError):
            allocation(r + r)

    def test_cross_round_matching(self):
        self.assertEqual(confirmed([(0, 1), (0, 0.9)]), 0)
        # The two best results in different rounds must sometimes be matched with
        # the two lower results from the same round to maximize summed credit.
        self.assertAlmostEqual(confirmed([(0, 1), (1, 0.9), (2, 0.8), (2, 0.7)]), 1.5)
        self.assertAlmostEqual(confirmed([(0, 1), (1, 0.6), (2, 0.55), (3, 0.2)]), 0.8)
        # Verify pure-Python matching fallback directly matches exact expectations too.
        self.assertAlmostEqual(
            _max_weight_matching_pure([(1.0, 0), (0.9, 1), (0.8, 2), (0.7, 2)]),
            1.5,
        )
        self.assertAlmostEqual(
            _max_weight_matching_pure([(1.0, 0), (0.6, 1), (0.55, 2), (0.2, 3)]),
            0.8,
        )
        for ids in product((0, 1, 2), repeat=4):
            whole = list(enumerate([0.2, 0.8, 0.4, 1.0]))
            total = confirmed(whole)
            pieces = [
                confirmed([x for x, label in zip(whole, ids) if label == k])
                for k in set(ids)
            ]
            self.assertLessEqual(sum(pieces), total + 1e-12)

    def test_deregistration_cannot_lower_bar(self):
        r = [[b("a", 1, 1), b("b", 0.5, 2), b("c", 0, 3)]]
        self.assertEqual(allocation(r)[1], allocation(r, registered={"c"})[1])

    def test_sync_0019_sanity_fixture(self):
        """Sanity fixture through sync_0019: B=+0.10pp and exact 7-UID payout vector."""
        with FIXTURE_CSV.open() as fh:
            rows = list(csv.DictReader(fh))
        round_ids = sorted({row["round"] for row in rows})
        self.assertEqual(round_ids[-1], "sync_0019")
        uid_by_alias = {row["hotkey_alias"]: int(row["uid"]) for row in rows}
        rounds = [
            [
                Result(row["hotkey_alias"], float(row["delta"]), float(row["paired_se"]), str(idx))
                for idx, row in enumerate(rows)
                if row["round"] == rid
            ]
            for rid in round_ids
        ]
        weights, bar, mode = allocation(rounds)
        self.assertEqual(mode, "confirmed")
        self.assertAlmostEqual(bar * 100.0, 0.10, places=4)
        by_uid_pct = {uid_by_alias[k]: round(v * 100.0, 3) for k, v in weights.items()}
        expected_pct = {
            402: 39.376,
            673: 16.676,
            54: 16.358,
            549: 14.481,
            146: 6.763,
            763: 3.175,
            770: 3.172,
        }
        self.assertEqual(by_uid_pct, expected_pct)


class SyncPublicFeedRepeatPairTests(TestCase):
    def test_historical_prefix_no_lookahead(self):
        """Feed replay must compute each round's cutoff strictly from rounds <= i."""
        import tempfile

        feed_mod = _load_feed_module()
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "sync_state.db"
            con = sqlite3.connect(db_path)
            con.execute(
                "CREATE TABLE rounds (round_id TEXT, head_version_id TEXT, status TEXT, "
                "started_at REAL, finished_at REAL, report_json TEXT, config_json TEXT)"
            )
            con.execute(
                "CREATE TABLE candidates (round_id TEXT, model_id TEXT, status TEXT, train_wall_s REAL)"
            )
            con.execute(
                "CREATE TABLE rollouts (round_id TEXT, model_id TEXT, code TEXT)"
            )

            def insert_round(rid: str, t0: float, models: list[dict]):
                report = {
                    "scoring": {
                        "king": {"model_id": "king", "n_tasks": 1200, "pass_rate": 0.50},
                        "king_pass_rate": 0.50,
                        "n_paired_tasks": 1200,
                        "models": models,
                        "promoted": False,
                    },
                    "timings": {"eval_s": 100.0, "train_s": 20.0},
                }
                con.execute(
                    "INSERT INTO rounds VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (rid, "head0", "completed", t0, t0 + 120.0, json.dumps(report), "{}"),
                )

            # Round 0: hk_a (+0.02) and hk_b (-0.01) -> no cross-round pairs yet -> per_batch 50/50
            insert_round(
                "sync_0000",
                1000.0,
                [
                    {"model_id": "m0a", "hotkey": "hk_a", "uid": 10, "delta": 0.02, "se": 0.008, "pass_rate": 0.52, "n_tasks": 1200},
                    {"model_id": "m0b", "hotkey": "hk_b", "uid": 20, "delta": -0.01, "se": 0.008, "pass_rate": 0.49, "n_tasks": 1200},
                ],
            )
            # Round 1: hk_a repeats (+0.02) -> confirmed pair for hk_a (100%)
            insert_round(
                "sync_0001",
                2000.0,
                [
                    {"model_id": "m1a", "hotkey": "hk_a", "uid": 10, "delta": 0.02, "se": 0.008, "pass_rate": 0.52, "n_tasks": 1200},
                    {"model_id": "m1c", "hotkey": "hk_c", "uid": 30, "delta": 0.05, "se": 0.008, "pass_rate": 0.55, "n_tasks": 1200},
                    {"model_id": "m1d", "hotkey": "hk_d", "uid": 40, "delta": -0.005, "se": 0.008, "pass_rate": 0.495, "n_tasks": 1200},
                    {"model_id": "m1e", "hotkey": "hk_e", "uid": 50, "delta": -0.002, "se": 0.008, "pass_rate": 0.498, "n_tasks": 1200},
                ],
            )
            con.commit()
            con.close()

            data = feed_mod.build(db_path, now_ts=3000.0)
            self.assertEqual(data["rules"]["weights_rule"], "repeat_pair")
            self.assertEqual(data["weights"]["weights_rule"], "repeat_pair")
            self.assertEqual(data["weights"]["mode"], "confirmed")
            self.assertEqual(data["weights"]["weights_by_hotkey"], {"hk_a": 1.0})
            self.assertEqual(len(data["weights"]["window_rounds"]), 2)

            # Newest-first in rounds: index 0 is sync_0001, index 1 is sync_0000.
            r1, r0 = data["rounds"]
            self.assertEqual(r0["round"], "sync_0000")
            self.assertEqual(r0["weights_mode"], "per_batch")
            self.assertEqual(r0["weights_by_hotkey"], {"hk_a": 0.5, "hk_b": 0.5})
            self.assertEqual(r1["round"], "sync_0001")
            self.assertEqual(r1["weights_mode"], "confirmed")
            self.assertEqual(r1["weights_by_hotkey"], {"hk_a": 1.0})
