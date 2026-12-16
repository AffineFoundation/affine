import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "v2"), str(ROOT / "tsarena")]

from tsarena import tasks as ts_tasks


class _FakeTask:
    def __init__(self, task_id: str, slice_name: str = "affine_math", source: str | None = None):
        self.task_id = task_id
        self.slice = slice_name
        self.problem = f"Solve {task_id}"
        self.answer = "42"
        if source is not None:
            self.source = source


class _FakePool:
    def __init__(self, items: list[_FakeTask]):
        self._tasks = {t.task_id: t for t in items}
        self.task_ids = [t.task_id for t in items]
        self.sha256 = "0" * 64
        self.active = None

    def task(self, task_id: str) -> _FakeTask:
        return self._tasks[task_id]


def _make_mixed_pool(n_gen: int = 12) -> _FakePool:
    items = [
        _FakeTask("dapo:1"),
        _FakeTask("math:2"),
        _FakeTask("ifv:3", slice_name="if_verify_v1"),
        _FakeTask("polaris:4"),
        _FakeTask("nmv2:5"),
        _FakeTask("other:6"),
        _FakeTask("swe:7", slice_name="swe_patch_v1"),
    ]
    for i in range(n_gen):
        items.append(_FakeTask(f"gen:task_{i:03d}"))
    # Also one task identified via catalog source field
    items.append(_FakeTask("custom_gen_source", source="generator"))
    return _FakePool(items)


class GeneratorPoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_draw_only_generator_tasks_and_raises_when_short(self):
        pool = _make_mixed_pool(n_gen=5)  # 5 gen: + 1 source="generator" = 6 eligible
        out = self.root / "run1"
        out.mkdir()
        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            ts_tasks.draw(out, 6, gen_accepted_dir=self.root / "missing")
        doc = json.loads((out / "tasks.json").read_text())
        drawn_ids = [t["task_id"] for t in doc["tasks"]]
        self.assertEqual(len(drawn_ids), 6)
        for tid in drawn_ids:
            self.assertTrue(tid.startswith("gen:") or tid == "custom_gen_source", tid)
            for forbidden in ("dapo:", "math:", "ifv:", "polaris:", "nmv2:", "other:", "swe:"):
                self.assertFalse(tid.startswith(forbidden), tid)
        self.assertEqual(doc["meta"]["source"], "generator")
        self.assertEqual(doc["meta"]["eligible_count"], 6)

        # Asking for more than eligible must raise a clear error (no silent fallback to non-gen)
        out2 = self.root / "run2"
        out2.mkdir()
        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            with self.assertRaisesRegex(ValueError, "not enough eligible generator tasks: need 7, have 6"):
                ts_tasks.draw(out2, 7, gen_accepted_dir=self.root / "missing")

    def test_burn_on_use_ledger_and_adaptive_mark_used(self):
        pool = _make_mixed_pool(n_gen=9)  # 10 eligible total
        ledger = self.root / "used.jsonl"

        # Epoch 1: draw 4 with burn_on_draw=True
        out1 = self.root / "ep1"
        out1.mkdir()
        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            ts_tasks.draw(out1, 4, used_ledger=ledger, gen_accepted_dir=None)
        ids1 = {t["task_id"] for t in json.loads((out1 / "tasks.json").read_text())["tasks"]}
        self.assertEqual(len(ids1), 4)
        self.assertEqual(ts_tasks.load_used_ids(out1 / "used_tasks.jsonl"), ids1)
        self.assertEqual(ts_tasks.load_used_ids(ledger), ids1)

        # Epoch 2: draw 4 more -> completely disjoint from Epoch 1
        out2 = self.root / "ep2"
        out2.mkdir()
        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            ts_tasks.draw(out2, 4, used_ledger=ledger, gen_accepted_dir=None)
        ids2 = {t["task_id"] for t in json.loads((out2 / "tasks.json").read_text())["tasks"]}
        self.assertEqual(len(ids2), 4)
        self.assertTrue(ids1.isdisjoint(ids2))
        self.assertEqual(ts_tasks.load_used_ids(ledger), ids1 | ids2)

        # Epoch 3: only 2 remain -> asking for 3 raises clear error
        out3 = self.root / "ep3"
        out3.mkdir()
        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            with self.assertRaisesRegex(ValueError, "need 3, have 2 remaining.*10 eligible, 8 already used"):
                ts_tasks.draw(out3, 3, used_ledger=ledger, gen_accepted_dir=None)

        # Adaptive duel: burn_on_draw=False draws 2, then mark_used burns only the 1 actually issued
        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            ts_tasks.draw(out3, 2, used_ledger=ledger, gen_accepted_dir=None, burn_on_draw=False)
        self.assertEqual(len(ts_tasks.load_used_ids(ledger)), 8)  # not yet burned
        drawn3 = [t["task_id"] for t in json.loads((out3 / "tasks.json").read_text())["tasks"]]
        added = ts_tasks.mark_used([drawn3[0]], ledger, out_dir=out3, run_id="ep3")
        self.assertEqual(added, 1)
        self.assertEqual(len(ts_tasks.load_used_ids(ledger)), 9)
        # Idempotent re-mark adds 0
        self.assertEqual(ts_tasks.mark_used([drawn3[0]], ledger, out_dir=out3, run_id="ep3"), 0)

    def test_freshness_warning_and_tasks_json_meta(self):
        pool = _make_mixed_pool(n_gen=5)
        reserve = self.root / "reserve-live"
        reserve.mkdir()
        ingested = reserve / "generator-ingested.jsonl"
        ingested.write_text(json.dumps({"epoch": "20261215T0000Z", "ingested": 100}) + "\n")
        old_t = time.time() - 3600
        os.utime(ingested, (old_t, old_t))

        stage = self.root / "stage"
        stage.mkdir()
        # Already ingested & older .done -> ignored
        (stage / "accepted-20261215T0000Z.jsonl").write_text('{"task_id": "old1"}\n')
        old_done = stage / "accepted-20261215T0000Z.done"
        old_done.write_text('{"rows": 1}\n')
        os.utime(old_done, (old_t - 60, old_t - 60))

        # Newer .done with 3 rows (1 already in catalog as gen:task_000, 2 not in catalog)
        (stage / "accepted-20261216T0100Z.jsonl").write_text(
            '{"task_id": "task_000"}\n{"task_id": "new_1"}\n{"task_id": "new_2"}\n'
        )
        (stage / "accepted-20261216T0100Z.done").write_text('{"rows": 3}\n')

        # File without .done -> ignored
        (stage / "accepted-20261216T0200Z.jsonl").write_text('{"task_id": "incomplete"}\n')

        out = self.root / "run_fresh"
        out.mkdir()
        with (
            patch.object(ts_tasks, "_load_catalog", return_value=pool),
            self.assertLogs(ts_tasks.log, level="WARNING") as cm,
        ):
            ts_tasks.draw(out, 3, gen_accepted_dir=stage, reserve_dir=reserve)
        self.assertTrue(any("2 accepted rows" in m and "20261216T0100Z" in m for m in cm.output))
        meta = json.loads((out / "tasks.json").read_text())["meta"]
        self.assertEqual(meta["pending_accepted_rows"], 2)
        self.assertEqual(meta["pending_epochs"], ["20261216T0100Z"])
        # Freshness check must not modify generator-ingested.jsonl
        self.assertEqual(len(ingested.read_text().splitlines()), 1)

    def test_pool_status_and_cli(self):
        pool = _make_mixed_pool(n_gen=19)  # 20 eligible total
        ledger = self.root / "used.jsonl"
        ts_tasks.mark_used(["gen:task_000", "gen:task_001", "gen:task_002", "dapo:not_in_gen"], ledger)

        with patch.object(ts_tasks, "_load_catalog", return_value=pool):
            st = ts_tasks.pool_status(used_ledger=ledger, k=8, gen_accepted_dir=None)
        self.assertEqual(st["eligible"], 20)
        self.assertEqual(st["used"], 3)
        self.assertEqual(st["remaining"], 17)
        self.assertEqual(st["epochs_remaining"], 2)
        self.assertAlmostEqual(st["epochs_remaining_exact"], 2.12, places=2)

        # CLI test against packaged reserve (--source all and --source generator)
        env = dict(os.environ, PYTHONPATH=f"{ROOT / 'v2'}{os.pathsep}{ROOT / 'tsarena'}")
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "tsarena.tasks",
                "pool-status",
                "--k",
                "1024",
                "--reserve-dir",
                str(ROOT / "v2/sn120_v2/envs/reserve"),
                "--gen-accepted-dir",
                str(self.root / "missing"),
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["source"], "generator")
        self.assertEqual(doc["eligible"], 0)
        self.assertEqual(doc["epochs_remaining"], 0)


if __name__ == "__main__":
    unittest.main()
