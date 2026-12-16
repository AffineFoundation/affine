import asyncio
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "v2"), str(ROOT / "tsarena")]
from sn120_v2.params import (
    DEFAULT_MINER_BOUNDS,
    Params,
    Recipe,
)
from tsarena.hparams import validate
from tsarena.pod.run_pod import Arena, make_job
from tsarena.select import select
from tsarena.sim import simulate
from tsarena.tasks import draw

from tsarena import rating, report


class Ratings(unittest.TestCase):
    def test_update(self):
        a = (25, 25 / 3)
        b = (28, 7)
        x, y = rating.update(a, a, 1)
        self.assertAlmostEqual(x[0], 29.39557565)
        self.assertAlmostEqual(y[1], 7.17114146)
        for sign in [-1, 0, 1]:
            self.assertEqual(rating.update(a, b, sign), rating.update(b, a, -sign)[::-1])
        x, y = rating.update(a, a, 0)
        self.assertEqual(x, y)
        self.assertEqual(x[0], 25)
        self.assertLess(x[1], a[1])

    def test_reference(self):
        try:
            import trueskill
        except ImportError:
            self.skipTest("optional trueskill")
        for p in [0.05, 0.5, 0.98]:
            normal = NormalDist()
            env = trueskill.TrueSkill(
                tau=0, draw_probability=p, backend=(normal.cdf, normal.pdf, normal.inv_cdf)
            )
            for result in [0, 1]:
                a, b = (25, 7), (27, 6)
                expected = env.rate(
                    [(env.create_rating(*a),), (env.create_rating(*b),)], ranks=[0, result]
                )
                for r, (e,) in zip(rating.update(a, b, result, p), expected):
                    self.assertAlmostEqual(r[0], e.mu, delta=1e-6)
                    self.assertAlmostEqual(r[1], e.sigma, delta=1e-6)

    def test_pairs(self):
        players = ["base", "a", "b", "c", "d"]
        rows = [{"player": p, "task_id": 1, "correct": x} for p, x in zip(players, [1, 1, 0, 1, 1])]
        rows[-1]["error"] = "timeout"
        rows[-2]["finish_reason"] = "length"
        groups, m, stats = rating.expand(rows, players)
        self.assertEqual(len(groups[0]), 6)
        self.assertEqual(m["base"]["a"]["draw"], 1)
        self.assertEqual(m["b"]["c"]["draw"], 1)
        self.assertEqual(m["c"]["a"]["loss"], 1)
        self.assertEqual(m["a"]["b"]["win"], 1)
        self.assertEqual(stats["d"]["dropped"], 4)
        self.assertEqual(stats["c"]["accuracy"], 0)

    def test_crown(self):
        players, rows = simulate([0.98, 0.55, 0.85], 1024)
        stats = rating.rate(rows, players)["players"]
        positions = {"base": 0, "p1": 1, "p2": 2}
        self.assertGreater(stats["base"]["mu"], stats["p2"]["mu"])
        self.assertEqual(rating.crown(stats, positions), "p2")
        stats["p1"] = dict(stats["p2"], conservative=-1)
        self.assertEqual(rating.crown(stats, positions), "p2")
        stats["p1"] = stats["p2"]
        self.assertEqual(rating.crown(stats, positions), "p1")

    def test_stability(self):
        players, rows = simulate([0.1, 0.5, 0.9], 96)
        s = rating.stability(rows, players)
        self.assertGreater(s["kendall_tau"], 0.94)
        self.assertGreater(s["bootstrap_top1"]["p2"], 0.98)
        for r in rows:
            r["correct"] = 1
        s = rating.stability(rows, players)
        self.assertAlmostEqual(s["top1_agreement"], 1 / 3, delta=0.1)


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir / "out"
        self.seats = self.dir / "seats"
        self.params = Params(min_signal_rollouts=2)

    def seat(self, name, pos, version=2, prompt="q"):
        d = self.seats / name
        d.mkdir(parents=True)
        hotkey = name + "private"
        groups = [
            {"prompt": prompt, "rollouts": [{"output": "A", "reward": 1}, {"output": "B", "reward": 0}]}
        ]
        batch = {"version": f"affine-batch-v{version}", "hotkey": hotkey}
        if version == 4:
            batch.update(
                train={"rank": 32, "alpha": 64},
                stages=[
                    {"groups": groups, "train": {"steps": 2}},
                    {"groups": [dict(groups[0], prompt="second")]},
                ],
            )
        else:
            batch["groups"] = groups
        raw = json.dumps(batch).encode()
        (d / "batch.json").write_bytes(raw)
        meta = {
            "uid": pos,
            "seat": name,
            "position": pos,
            "hotkey": hotkey,
            "batch_sha256": hashlib.sha256(raw).hexdigest(),
        }
        (d / "seat.json").write_text(json.dumps(meta))
        return d

    def test_formats_and_order(self):
        self.seat("a", 3)
        self.seat("z", 1)
        self.seat("b", 2, 1)
        self.seat("c", 4, 3)
        self.seat("d", 5, 4)
        selected = select(self.seats, 4, self.params, self.out)
        self.assertEqual([s["seat"] for s in selected], ["z", "b", "c", "d"])
        self.assertIn("duplicate", (self.out / "selection.json").read_text())
        for s in selected:
            job, r = make_job(self.out / "batches" / s["seat"], Path("model"), self.params, 12)
            if s["seat"] == "d":
                self.assertEqual(r.rank, 32)
                self.assertEqual([t["recipe"]["steps"] for t in job["stages"]], [2, 1])
            else:
                self.assertEqual(len(job["rows"]), 2)

    def test_limits(self):
        from sn120_v2 import params as api

        options = getattr(api, "TRAINER_OPTION_MINER_BOUNDS", ())
        params = Params(recipe=Recipe(miner_bounds=DEFAULT_MINER_BOUNDS + options))
        self.assertTrue(validate({}, params)[0])
        self.assertTrue(
            validate(
                {
                    "train": {
                        "rank": 8,
                        "alpha": 16,
                        "steps": 2,
                        **({"lr_decay": "linear"} if options else {}),
                    }
                },
                params,
            )[0]
        )
        for bad in [
            {"rank": 8},
            {"rank": 20},
            {"lora_lr": 0.0002},
            {"steps": 3},
            {"global_norm_cap": 0},
            {"extra": True},
            {"target_modules": ["bad"]},
            {"pack": 2},
            {"minibatches": 65},
            {"target_len": 41000},
            {"length_penalty": 2},
            {"warmup_steps": 11},
        ]:
            self.assertFalse(validate({"train": bad}, params)[0], bad)
        self.assertFalse(validate({"stages": [{"train": {"rank": 16}}]})[0])
        self.assertFalse(validate({"stages": [{}] * 6})[0])

    def test_draw(self):
        with patch.dict("os.environ", SN120_RESERVE_DIR=str(ROOT / "v2/sn120_v2/envs/reserve")):
            draw(self.dir, 8)
        tasks = (self.dir / "tasks.json").read_text()
        self.assertNotIn((self.dir / "private.seed").read_text(), tasks)
        self.assertEqual(len({r["task_id"] for r in json.loads(tasks)["tasks"]}), 8)

    def test_refuse(self):
        p = subprocess.run(
            [sys.executable, "-B", "-m", "tsarena.epoch"], cwd=ROOT, capture_output=True, check=False
        )
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"live mode not implemented", p.stderr)

    def test_pod_inputs(self):
        self.seat("a", 1)
        (self.dir / "params").write_bytes(self.params.to_json())
        task = {"task_id": "q", "kind": "math", "problem": "1+1", "answer": "2", "seed": 7}
        (self.dir / "tasks").write_text(json.dumps({"tasks": [task], "train_seed": 3}))
        args = SimpleNamespace(
            contract=self.dir / "params", tasks=self.dir / "tasks", batches=self.seats, overlap="full"
        )
        with (
            patch.dict(sys.modules, {"sn120_v2.envs.math_grader": SimpleNamespace(GradePool=None)}),
            patch.dict("os.environ", {}),
        ):
            arena = Arena(args)
        self.assertEqual(arena.tasks[0][0].messages()[-1]["content"], "1+1")
        self.assertEqual(arena.tasks[0][1], 7)

    def test_controller(self):
        from tsarena import epoch

        self.seat("seat1", 1)
        contract = self.dir / "params"
        contract.write_bytes(self.params.to_json())
        args = SimpleNamespace(
            contract=contract,
            seats_dir=self.seats,
            out=self.out,
            v2_dir=ROOT / "v2",
            skip_boot=True,
            overlap="full",
            k=4,
            n=1,
            workers=1,
            train_frac=None,
            mem_frac=0.4,
            usd_per_hour=2,
            train_cap_s=900,
        )

        def sync(local, remote, **kwargs):
            if remote == "result/":
                tasks = json.loads((local / "tasks.json").read_bytes())["tasks"]
                rows = [
                    {"player": p, "task_id": r["task_id"], "correct": int(p == "base")}
                    for r in tasks
                    for p in ("base", "seat1")
                ]
                (local / "outcomes.jsonl").write_text("\n".join(map(json.dumps, rows)))
                (local / "timings.json").write_text(
                    json.dumps({"failed": {}, "phases": {}, "longest": {"player": "base"}})
                )
            if remote == "result/merge.json":
                local.write_text(json.dumps({"base_hash": "abc"}))

        with (
            patch.object(epoch, "Remote") as remote,
            patch.dict("os.environ", SN120_RESERVE_DIR=str(ROOT / "v2/sn120_v2/envs/reserve")),
        ):
            pod = remote.return_value
            pod.path = "/mock"
            pod.call.return_value = b'{"base":"m","master":"f"}'
            pod.sync.side_effect = sync
            epoch.run(args)
            self.assertEqual(pod.launch.call_args.args[0], "merge")
        self.assertEqual(json.loads((self.out / "report.json").read_bytes())["winner"], "1-seat…")

    def test_detached(self):
        from tsarena.epoch import Remote

        remote = object.__new__(Remote)
        remote.out = self.dir
        remote.path = str(self.dir)
        remote.offset = {}
        remote.call = lambda cmd: subprocess.check_output(["bash", "-c", cmd])
        remote.launch("test", ["printf", "one"])
        remote.launch("test", ["printf", "two"])
        with patch("tsarena.epoch.time.sleep"):
            remote.wait("test")
        self.assertEqual((self.dir / "pod.log").read_text(), "one")

    def test_download(self):
        from io import BytesIO

        from sn120_v2.canonical import manifest_digest
        from tsarena.pod import fetch

        sha = hashlib.sha256(b"abc").hexdigest()
        doc = {
            "id": manifest_digest({"weights": sha}),
            "files": [{"name": "weights", "sha256": sha, "size": 3, "url": "unused"}],
        }
        with (
            patch.object(fetch, "ROOT", self.dir),
            patch.object(fetch, "get", side_effect=[BytesIO(b"bad"), BytesIO(b"abc")]),
            patch.object(fetch.time, "sleep"),
        ):
            fetch.fetch_set(doc)
        self.assertEqual((self.dir / "models" / doc["id"] / "weights").read_bytes(), b"abc")

    def test_report(self):
        players, rows = simulate([0.5, 0.6], 12)
        result = rating.rate(rows, players)
        result.update(winner="p1", stability=rating.stability(rows, players, splits=2, bootstrap=2))
        timings = {
            "phases": {"epoch": {"seconds": 360}, "train/p1": {"seconds": 20}},
            "longest": {"player": "p1"},
            "failed": {},
        }
        report.build(
            self.dir,
            result,
            timings,
            [{"seat": "p1", "uid": 1, "hotkey": "secret-long"}],
            {},
            20,
            "hash",
        )
        for ext in ("json", "md"):
            text = (self.dir / f"report.{ext}").read_text()
            self.assertNotIn("secret-long", text)
            self.assertIn("1-secr…", text)
        self.assertEqual(json.loads((self.dir / "report.json").read_text())["cost_usd"], 2)


class Schedule(unittest.IsolatedAsyncioTestCase):
    async def test_barriers(self):
        await self.schedule(False)
        await self.schedule(True)

    async def schedule(self, full):
        arena = object.__new__(Arena)
        events = []
        arena.full = full
        arena.phases = {}
        arena.queue = asyncio.Queue()
        arena.seats = [Path("first"), Path("slow")]

        async def train(g, path):
            await asyncio.sleep(0.03 if g else 0.01)
            events.append(path.name)
            return path.name

        async def server(g):
            events.append("server")

        async def load(p):
            events.append("load" + p)
            return p

        async def generate(p):
            events.append("gen" + p)

        async def grade():
            await arena.queue.get()
            events.append("grade")

        arena.train, arena.server, arena.load, arena.generate, arena.grade = (
            train,
            server,
            load,
            generate,
            grade,
        )
        await arena.pipeline()
        self.assertEqual(events.index("genbase") < events.index("slow"), full)
        self.assertEqual(events.index("genfirst") < events.index("slow"), full)
        self.assertEqual(events[-1], "grade")
