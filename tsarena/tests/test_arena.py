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
            {"steps": 5},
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
        # Contract steps bound (DEFAULT_MINER_BOUNDS allows 1..4) is respected.
        self.assertTrue(validate({"train": {"steps": 4}}, params)[0])
        # Contract defaults alone always pass validate, including uncapped global_norm_cap=1e6.
        gnc_bounds = tuple(
            api.MinerBound("global_norm_cap", 0.01, 1000000.0, decided=True)
            if b.key == "global_norm_cap"
            else b
            for b in DEFAULT_MINER_BOUNDS
        )
        uncapped_params = Params(
            recipe=Recipe(
                global_norm_cap=1000000.0,
                steps=3,
                minibatches=128,
                miner_bounds=gnc_bounds + options,
            )
        )
        self.assertTrue(validate({}, uncapped_params)[0])
        self.assertTrue(validate({"train": {"global_norm_cap": 1000000.0}}, uncapped_params)[0])
        self.assertTrue(validate({"train": {"global_norm_cap": 5.0}}, uncapped_params)[0])
        self.assertFalse(validate({"train": {"global_norm_cap": 50.0}}, uncapped_params)[0])
        self.assertFalse(validate({"stages": [{"train": {"rank": 16}}]})[0])
        self.assertFalse(validate({"stages": [{}] * 6})[0])

    def test_draw(self):
        with patch.dict("os.environ", SN120_RESERVE_DIR=str(ROOT / "v2/sn120_v2/envs/reserve")):
            with self.assertRaisesRegex(ValueError, "not enough eligible generator tasks"):
                draw(self.dir, 8)
            draw(self.dir, 8, source="all")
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
        tasks = [
            {"task_id": f"q{i}", "kind": "math", "problem": f"{i}+1", "answer": str(i + 1), "seed": 7 + i}
            for i in range(4)
        ]
        (self.dir / "tasks").write_text(json.dumps({"tasks": tasks, "train_seed": 3}))
        args = SimpleNamespace(
            contract=self.dir / "params", tasks=self.dir / "tasks", batches=self.seats, overlap="full"
        )
        with (
            patch.dict(sys.modules, {"sn120_v2.envs.math_grader": SimpleNamespace(GradePool=None)}),
            patch.dict("os.environ", {"SN120_SWE_REFS": "/stale"}),
        ):
            arena = Arena(args)
            self.assertNotIn("SN120_SWE_REFS", __import__("os").environ)
        self.assertEqual(len(arena.tasks), 4)
        self.assertEqual(arena.tasks[0][0].messages()[-1]["content"], "0+1")
        self.assertEqual(arena.tasks[0][1], 7)

        args_limited = SimpleNamespace(
            contract=self.dir / "params",
            tasks=self.dir / "tasks",
            batches=self.seats,
            overlap="none",
            tasks_limit=2,
            max_tokens=2048,
            reserve_dir=self.dir / "res",
            swe_refs=self.dir / "swe.jsonl.gz",
            heartbeat_s=0.05,
            out=self.out,
        )
        with (
            patch.dict(sys.modules, {"sn120_v2.envs.math_grader": SimpleNamespace(GradePool=None)}),
            patch.dict("os.environ", {}),
        ):
            arena2 = Arena(args_limited)
            self.assertEqual(__import__("os").environ["SN120_RESERVE_DIR"], str(self.dir / "res"))
            self.assertEqual(__import__("os").environ["SN120_SWE_REFS"], str(self.dir / "swe.jsonl.gz"))
        self.assertEqual(len(arena2.tasks), 2)
        self.assertEqual(arena2.max_tokens, 2048)
        self.assertEqual(arena2.grade_expected, 4)

    def test_already_booted_flags(self):
        from tsarena import epoch

        self.seat("seat1", 1)
        self.seat("seat2", 2, prompt="q2")
        contract = self.dir / "params"
        contract.write_bytes(self.params.to_json())
        reserve = ROOT / "v2/sn120_v2/envs/reserve"
        args = SimpleNamespace(
            contract=contract,
            seats_dir=self.seats,
            out=self.out,
            v2_dir=ROOT / "v2",
            reserve_dir=reserve,
            pod_root="/root/ts",
            pod_venv="/root/liq/venv",
            pod_base="/root/liq/fleet/shared/cache/basehash123",
            pod_master="/root/liq/fleet/shared/cache/masterhash456",
            swe_refs="/root/liq/swe_grade_refs_v1.jsonl.gz",
            max_tokens=2048,
            heartbeat_s=30.0,
            skip_boot=True,
            overlap="none",
            k=4,
            n=2,
            workers=1,
            train_frac=None,
            mem_frac=0.4,
            usd_per_hour=0,
            train_cap_s=900,
            task_source="all",
        )
        synced = []

        def sync(local, remote, **kwargs):
            synced.append((Path(local), remote, kwargs.get("pull", False)))
            if remote == "result/":
                tasks = json.loads((local / "tasks.json").read_bytes())["tasks"]
                rows = [
                    {"player": p, "task_id": r["task_id"], "correct": int(p == "seat1")}
                    for r in tasks
                    for p in ("base", "seat1", "seat2")
                ]
                (local / "outcomes.jsonl").write_text("\n".join(map(json.dumps, rows)))
                (local / "timings.json").write_text(
                    json.dumps({"failed": {}, "phases": {}, "longest": {"player": "seat1"}})
                )
            if remote == "result/merge.json":
                local.write_text(json.dumps({"base_hash": "merged789"}))

        with patch.object(epoch, "Remote") as remote:
            pod = remote.return_value
            pod.path = "/root/ts/runs/mock"
            pod.call.return_value = b""
            pod.sync.side_effect = sync
            epoch.run(args)
            check_cmd = pod.call.call_args_list[0].args[0]
            self.assertIn("/root/liq/venv/bin/python", check_cmd)
            self.assertIn("basehash123", check_cmd)
            self.assertIn("masterhash456", check_cmd)
            self.assertIn("swe_grade_refs_v1.jsonl.gz", check_cmd)
            arena_cmd = pod.launch.call_args_list[0].args[1]
            self.assertEqual(arena_cmd[0], "/root/liq/venv/bin/python")
            self.assertIn("--reserve-dir", arena_cmd)
            self.assertIn("/root/ts/runs/mock/reserve", arena_cmd)
            self.assertIn("--swe-refs", arena_cmd)
            self.assertIn("/root/liq/swe_grade_refs_v1.jsonl.gz", arena_cmd)
            self.assertIn("--max-tokens", arena_cmd)
            self.assertIn("2048", arena_cmd)
            self.assertTrue(any(r == "reserve" and not pull for _, r, pull in synced))

    def test_smoke_and_overrides(self):
        from tsarena import epoch

        captured = {}
        with patch.object(epoch, "run", side_effect=lambda a: captured.update(a=a)):
            with patch.object(
                sys,
                "argv",
                [
                    "epoch",
                    "--dry-run",
                    "--smoke",
                    "--skip-boot",
                    "--seats-dir",
                    str(self.seats),
                    "--contract",
                    str(self.dir / "c.json"),
                    "--out",
                    str(self.out),
                    "--pod",
                    "root@127.0.0.1:22",
                ],
            ):
                epoch.main()
        self.assertEqual((captured["a"].n, captured["a"].k, captured["a"].max_tokens), (2, 16, 2048))

        with patch.object(epoch, "run", side_effect=lambda a: captured.update(a=a)):
            with patch.object(
                sys,
                "argv",
                [
                    "epoch",
                    "--dry-run",
                    "--smoke",
                    "--tasks-limit",
                    "32",
                    "--skip-boot",
                    "--seats-dir",
                    str(self.seats),
                    "--contract",
                    str(self.dir / "c.json"),
                    "--out",
                    str(self.out),
                    "--pod",
                    "root@127.0.0.1:22",
                ],
            ):
                epoch.main()
        self.assertEqual(captured["a"].k, 32)

    def test_tar_fallback(self):
        from tsarena.epoch import Remote

        remote_root = self.dir / "remote"
        remote_root.mkdir()
        remote = object.__new__(Remote)
        remote.out = self.out
        remote.path = str(remote_root)
        remote.ssh = ["bash"]
        remote.host = "-c"
        remote.use_rsync = False

        # Push single file with rename
        src_file = self.dir / "orig.txt"
        src_file.write_text("hello")
        remote.sync(src_file, "freeze.txt")
        self.assertEqual((remote_root / "freeze.txt").read_text(), "hello")

        # Push directory contents (batches -> batches/seat1/batch.json)
        batches = self.dir / "batches"
        (batches / "seat1").mkdir(parents=True)
        (batches / "seat1" / "batch.json").write_text("{}")
        remote.sync(batches, "batches")
        self.assertEqual((remote_root / "batches" / "seat1" / "batch.json").read_text(), "{}")
        self.assertFalse((remote_root / "batches" / "batches").exists())

        # Push directory as subdirectory (sn120_v2 -> code/v2/sn120_v2/mod.py)
        pkg = self.dir / "sn120_v2"
        pkg.mkdir()
        (pkg / "mod.py").write_text("x = 1")
        remote.sync(pkg, "code/v2/")
        self.assertEqual((remote_root / "code" / "v2" / "sn120_v2" / "mod.py").read_text(), "x = 1")

        # Pull filtered result directory (excluding lora weights)
        res = remote_root / "result"
        (res / "train" / "seat1" / "lora").mkdir(parents=True)
        (res / "outcomes.jsonl").write_text("{}\n")
        (res / "timings.json").write_text("{}")
        (res / "heartbeat.json").write_text('{"status":"done"}')
        (res / "train" / "seat1" / "report.json").write_text('{"ok":true}')
        (res / "train" / "seat1" / "lora" / "weights.bin").write_bytes(b"big")
        (res / "merge.json").write_text('{"base_hash":"abc"}')

        pulled = self.dir / "pulled"
        remote.sync(
            pulled,
            "result/",
            pull=True,
            tar_paths=("outcomes.jsonl", "timings.json", "heartbeat.json", "train/*/report.json"),
        )
        self.assertEqual((pulled / "outcomes.jsonl").read_text(), "{}\n")
        self.assertEqual((pulled / "train" / "seat1" / "report.json").read_text(), '{"ok":true}')
        self.assertFalse((pulled / "train" / "seat1" / "lora").exists())

        # Pull single file
        remote.sync(pulled / "merge.json", "result/merge.json", pull=True)
        self.assertEqual((pulled / "merge.json").read_text(), '{"base_hash":"abc"}')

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
            task_source="all",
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

    async def test_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            arena = object.__new__(Arena)
            arena.a = SimpleNamespace(out=out)
            arena.started_mono = 0.0
            arena.heartbeat_s = 0.02
            arena.servers_ready = 8
            arena.trained = ["s1"]
            arena.failed = {}
            arena.loras_loaded = ["s1"]
            arena.gen_done = {"base": 2, "s1": 1}
            arena.gen_errors = {}
            arena.tasks = [None, None]
            arena.grade_done = 1
            arena.grade_expected = 4
            task = asyncio.create_task(arena._heartbeat_loop())
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            hb = json.loads((out / "heartbeat.json").read_bytes())
            self.assertEqual(hb["status"], "running")
            self.assertEqual(hb["servers_ready"], 8)
            self.assertEqual(hb["grade_done"], 1)
            self.assertEqual(hb["gen_total"], 2)


class _StubTokenizer:
    unk_token_id = 0

    def convert_tokens_to_ids(self, tok):
        return 99 if tok == "<|im_end|>" else 0

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **_kw):
        return " | ".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):
        return [i + 1 for i, _ in enumerate(text.split())]


class TrainTelemetryAndBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.params = Params(min_signal_rollouts=2)

    def _make_seat(self, seats_dir, name, pos, version=2, prompt="2+2"):
        d = seats_dir / name
        d.mkdir(parents=True, exist_ok=True)
        hotkey = name + "hk"
        groups = [
            {
                "prompt": prompt,
                "rollouts": [
                    {"output": "four is the answer", "reward": 1},
                    {"output": "five", "reward": 0},
                ],
            }
        ]
        batch = {"version": f"affine-batch-v{version}", "hotkey": hotkey}
        if version == 4:
            batch.update(
                train={"rank": 16, "alpha": 32},
                stages=[
                    {"groups": groups, "train": {"steps": 2, "minibatches": 2}},
                    {"groups": [dict(groups[0], prompt="3+3")], "train": {"steps": 1, "minibatches": 1}},
                ],
            )
        else:
            batch["groups"] = groups
            batch["train"] = {"minibatches": 2, "steps": 1}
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

    def test_progress_format_and_summary(self):
        from tsarena.pod import train_wrap

        t = [0.0]

        def clock():
            return t[0]

        p = self.dir / "progress.jsonl"
        tracker = train_wrap.ProgressTracker(p, interval_s=20.0, clock=clock, mem_fn=lambda: 2 * 1024**3)
        tracker.start_tokenize(4)
        t[0] = 1.5
        tracker.end_tokenize(4, 4, 400, 3, 3, 300, 2)

        tracker.start_load()
        t[0] = 6.5
        tracker.end_load()

        tracker.start_warm_up(128)
        t[0] = 8.5
        tracker.end_warm_up(128)

        rows = [{"prompt_ids": [1, 2], "tokens": [3, 4, 5]}] * 3
        tracker.enter_score_old(rows)
        t[0] = 30.0
        tracker.on_step_tokens(1, 100)  # triggers tick (>= 20s since start)
        t[0] = 38.5
        tracker.on_step_tokens(2, 200)
        tracker.exit_score_old()

        tracker.enter_train_rows(rows, 3)
        t[0] = 58.5
        tracker.on_step_tokens(3, 300)
        tracker.exit_train_rows()
        tracker.on_update_done(0, 2)

        latest = train_wrap.latest_progress_line(p)
        self.assertIn("phase='train update 1/2'", latest)
        self.assertIn("rows=3/3", latest)
        self.assertIn("tokens=300/", latest)
        self.assertIn("mem=2.00GiB", latest)

        summary = train_wrap.parse_progress_summary(p)
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(summary["active_rows"], 3)
        self.assertAlmostEqual(summary["phase_seconds"]["tokenize"], 1.5)
        self.assertAlmostEqual(summary["phase_seconds"]["load"], 5.0)
        self.assertAlmostEqual(summary["phase_seconds"]["warm_up"], 2.0)
        self.assertAlmostEqual(summary["phase_seconds"]["score_old"], 30.0)
        self.assertAlmostEqual(summary["phase_seconds"]["train"], 20.0)
        self.assertEqual(summary["peak_memory_bytes"], 2 * 1024**3)
        self.assertGreater(summary["phase_tokens_s"]["train"], 0)

    def test_install_patches_preserves_results(self):
        from tsarena.pod import train_wrap

        t = [0.0]
        p = self.dir / "patched_progress.jsonl"
        tracker = train_wrap.ProgressTracker(p, interval_s=10.0, clock=lambda: t[0], mem_fn=lambda: 1024**3)

        class FakeReplica:
            def __init__(self, base_dir, device, dtype, recipe, seed):
                t[0] += 1.0
                self.recipe = recipe

            def hidden(self, ids):
                t[0] += 5.0
                return len(ids)

            def warm_up(self, ids):
                self.hidden(ids)

            def train_rows(self, rows, n_rows):
                tot = sum(self.hidden(r["prompt_ids"] + r["tokens"]) for r in rows)
                return 0.5, tot

        def fake_encode(tokenizer, rows, recipe):
            t[0] += 0.5
            return [
                {"prompt_ids": [1, 2], "tokens": [3, 4], "advantage": 1.0, "truncated": False}
                for _ in rows
            ], 0

        def fake_score_old(replica, rows):
            for r in rows:
                replica.hidden(r["prompt_ids"] + r["tokens"])
            return "scored"

        def fake_set_lr(opt, recipe, update, total):
            return update

        fake_tj = SimpleNamespace(
            Replica=FakeReplica,
            encode=fake_encode,
            score_old=fake_score_old,
            set_lr=fake_set_lr,
        )
        fake_pack = SimpleNamespace(
            score_old=lambda rep, rows: fake_tj.score_old(rep, rows),
            train_rows=lambda rep, rows, n_rows: rep.train_rows(rows, n_rows),
        )
        train_wrap.install_patches(tracker, fake_tj, packing_mod=fake_pack)

        recipe = SimpleNamespace(steps=1, minibatches=2)
        encoded, dropped = fake_tj.encode(None, [{}, {}], recipe)
        self.assertEqual((len(encoded), dropped), (2, 0))
        rep = fake_tj.Replica("base", "cpu", "bf16", recipe, 0)
        rep.warm_up([1, 2, 3])
        self.assertEqual(fake_pack.score_old(rep, encoded), "scored")
        self.assertEqual(fake_pack.train_rows(rep, encoded[:1], 1), (0.5, 4))
        fake_tj.set_lr(None, recipe, 0, 2)
        self.assertEqual(fake_pack.train_rows(rep, encoded[1:], 1), (0.5, 4))
        fake_tj.set_lr(None, recipe, 1, 2)

        recs = [json.loads(line) for line in p.read_text().splitlines()]
        phases = [r["phase"] for r in recs if r["event"] == "end"]
        self.assertEqual(
            phases,
            ["tokenize", "load", "warm_up", "score_old", "train update 1/2", "train update 2/2"],
        )

    def test_cap_default_and_flags(self):
        from tsarena import epoch
        from tsarena.pod import run_pod

        parser = run_pod._build_arena_parser()
        a = parser.parse_args(
            [
                "--base",
                "b",
                "--master",
                "m",
                "--out",
                "o",
                "--batches",
                "ba",
                "--tasks",
                "t",
                "--contract",
                "c",
            ]
        )
        self.assertEqual(a.train_cap_min, 20.0)
        self.assertIsNone(a.train_cap_s)
        self.assertFalse(a.force_pack)

        captured = {}
        with patch.object(epoch, "run", side_effect=lambda args: captured.update(a=args)):
            with patch.object(
                sys,
                "argv",
                [
                    "epoch",
                    "--dry-run",
                    "--skip-boot",
                    "--seats-dir",
                    str(self.dir),
                    "--contract",
                    str(self.dir / "c.json"),
                    "--out",
                    str(self.dir / "out"),
                    "--pod",
                    "root@127.0.0.1:22",
                ],
            ):
                epoch.main()
        self.assertEqual(captured["a"].train_cap_min, 20.0)
        self.assertIsNone(captured["a"].train_cap_s)
        self.assertFalse(captured["a"].force_pack)

    def test_make_job_pack_and_rows_limit(self):
        seats = self.dir / "seats"
        d = self._make_seat(seats, "s4", 1, version=4)
        job, recipe = make_job(d, Path("model"), self.params, 7, pack=1, rows_limit=2)
        self.assertEqual(recipe.pack, 1)
        self.assertEqual(job["recipe"]["pack"], 1)
        self.assertTrue(all(st["recipe"]["pack"] == 1 for st in job["stages"]))
        self.assertEqual(sum(len(st["rows"]) for st in job["stages"]), 2)

    def test_bench_batches_synthetic(self):
        from tsarena.pod.run_pod import format_batches_table, inspect_batches

        seats = self.dir / "seats"
        self._make_seat(seats, "s_v2", 1, version=2)
        self._make_seat(seats, "s_v4", 2, version=4)
        contract_path = self.dir / "mining.json"
        contract_path.write_bytes(self.params.to_json())

        rows = inspect_batches(seats, contract_path, Path("model"), tokenizer=_StubTokenizer())
        self.assertEqual([r["seat"] for r in rows], ["s_v2", "s_v4"])
        v2, v4 = rows
        self.assertEqual(v2["version"], "affine-batch-v2")
        self.assertEqual(v2["rows"], 2)
        self.assertEqual(v2["active_rows"], 2)
        self.assertGreater(v2["tokens"], 0)
        self.assertGreater(v2["longest_tokens"], 0)
        self.assertEqual(v2["minibatches"], 2)
        self.assertEqual(v2["steps"], 1)
        self.assertEqual(v2["stages"], 0)

        self.assertEqual(v4["version"], "affine-batch-v4")
        self.assertEqual(v4["rows"], 4)
        self.assertEqual(v4["active_rows"], 4)
        self.assertEqual(v4["stages"], 2)
        self.assertEqual(v4["steps"], 3)
        self.assertEqual(v4["minibatches"], [2, 1])

        table = format_batches_table(rows)
        self.assertIn("s_v2", table)
        self.assertIn("s_v4", table)
        self.assertIn("affine-batch-v4", table)

    def test_build_server_argv_and_env(self):
        from tsarena.pod.run_pod import build_server_argv, build_server_env

        # Multi layout (LoRA enabled, custom max_loras=17, max_lora_rank=32)
        argv_multi = build_server_argv(
            "/base",
            8100,
            self.params,
            model_name="base",
            merged=False,
            max_loras=17,
            max_lora_rank=32,
            max_num_seqs=64,
            max_num_batched_tokens=32768,
            vllm_extra="--enforce-eager --disable-log-requests",
        )
        self.assertIn("--enable-lora", argv_multi)
        self.assertEqual(argv_multi[argv_multi.index("--max-loras") + 1], "17")
        self.assertEqual(argv_multi[argv_multi.index("--max-lora-rank") + 1], "32")
        self.assertEqual(argv_multi[argv_multi.index("--max-num-seqs") + 1], "64")
        self.assertEqual(argv_multi[argv_multi.index("--max-num-batched-tokens") + 1], "32768")
        self.assertIn("--enforce-eager", argv_multi)
        self.assertIn("--disable-log-requests", argv_multi)

        # Single merged mode (no --enable-lora, even when params.eval_merged is False)
        argv_merged = build_server_argv(
            "/merged/s1",
            8101,
            self.params,
            model_name="s1",
            merged=True,
        )
        self.assertNotIn("--enable-lora", argv_merged)
        self.assertNotIn("--max-loras", argv_merged)
        self.assertEqual(argv_merged[argv_merged.index("--served-model-name") + 1], "s1")

        # Single lora mode (--enable-lora --max-loras 1)
        argv_lora = build_server_argv(
            "/base",
            8102,
            self.params,
            model_name="base",
            merged=False,
            max_loras=1,
        )
        self.assertIn("--enable-lora", argv_lora)
        self.assertEqual(argv_lora[argv_lora.index("--max-loras") + 1], "1")

        # Persistent per-GPU cache dirs
        cache_root = self.dir / "persistent-cache"
        env = build_server_env(3, self.dir / "run", cache_root=cache_root)
        self.assertEqual(env["VLLM_CACHE_ROOT"], str(cache_root / "gpu3" / "vllm"))
        self.assertEqual(env["TORCHINDUCTOR_CACHE_DIR"], str(cache_root / "gpu3" / "inductor"))
        self.assertEqual(env["TRITON_CACHE_DIR"], str(cache_root / "gpu3" / "triton"))
        self.assertTrue((cache_root / "gpu3" / "vllm").is_dir())
        self.assertTrue((cache_root / "gpu3" / "inductor").is_dir())
        self.assertTrue((cache_root / "gpu3" / "triton").is_dir())

        from tsarena.pod.run_pod import build_train_env, round_robin_imbalance

        tenv = build_train_env([2, 3], self.dir / "run", cache_root=cache_root)
        self.assertEqual(tenv["CUDA_VISIBLE_DEVICES"], "2,3")
        self.assertEqual(tenv["TRITON_CACHE_DIR"], str(cache_root / "train-gpu2" / "triton"))
        self.assertEqual(tenv["TORCHINDUCTOR_CACHE_DIR"], str(cache_root / "train-gpu2" / "inductor"))
        self.assertTrue((cache_root / "train-gpu2" / "triton").is_dir())
        self.assertTrue((cache_root / "train-gpu2" / "inductor").is_dir())

        imb = round_robin_imbalance([4000, 3000, 1000, 500], 4)
        self.assertGreater(imb["max_over_mean"], 1.8)
        self.assertAlmostEqual(imb["max_over_min"], 8.0)

    def test_persistent_model_cache_strips_lora_and_replay(self):
        from tsarena.pod import train_wrap

        class FakeLinear:
            def __init__(self, tag):
                self.tag = tag

        class FakeLora:
            def __init__(self, base, job_id):
                self.base = base
                self.lora_A = f"A-{job_id}"
                self.lora_B = f"B-{job_id}"

        class FakeBlock:
            def __init__(self):
                self.q_proj = FakeLinear("q")
                self._orig_forward = self.forward

            def forward(self, x):
                return x

            def named_children(self):
                return [("q_proj", self.q_proj)]

        class FakeModel:
            def __init__(self):
                self.block = FakeBlock()

            def modules(self):
                return [self, self.block]

            def named_children(self):
                return [("block", self.block)]

        load_calls = 0
        warm_calls = 0

        def fake_load_head(base_dir, dtype):
            nonlocal load_calls
            load_calls += 1
            return FakeModel()

        class FakeReplica:
            def __init__(self, device):
                self.device = device

            def warm_up(self, ids):
                nonlocal warm_calls
                warm_calls += 1

        fake_tj = SimpleNamespace(load_head=fake_load_head, LoraLinear=FakeLora, Replica=FakeReplica)
        cache = train_wrap.PersistentModelCache()
        cache.install(fake_tj)

        # Job 1: loads head, wraps q_proj in FakeLora and wraps block.forward, runs warm_up
        cache.begin_job()
        m1 = fake_tj.load_head("/base", "bfloat16")
        orig_linear = m1.block.q_proj
        orig_fwd = m1.block.forward
        m1.block.q_proj = FakeLora(orig_linear, job_id=1)
        m1.block.forward = lambda x: ("replayed", x)
        rep1 = fake_tj.Replica("cuda:0")
        rep1.warm_up([1, 2, 3])
        self.assertEqual((load_calls, warm_calls), (1, 1))

        # Job 2: returns cached model with FakeLora stripped and block.forward restored; skips warm_up
        cache.begin_job()
        m2 = fake_tj.load_head("/base", "bfloat16")
        self.assertIs(m2, m1)
        self.assertIs(m2.block.q_proj, orig_linear)
        self.assertEqual(m2.block.forward, orig_fwd)
        rep2 = fake_tj.Replica("cuda:0")
        rep2.warm_up([1, 2, 3])
        self.assertEqual((load_calls, warm_calls), (1, 1))

    def test_report_records_layout_and_masks_per_gpu(self):
        players, rows = simulate([0.5, 0.6], 12)
        result = rating.rate(rows, players)
        result.update(winner="p1", stability=rating.stability(rows, players, splits=2, bootstrap=2))
        timings = {
            "serve_layout": "single",
            "single_mode": "merged",
            "phases": {
                "epoch": {"seconds": 120},
                "train/p1": {"seconds": 20},
                "merge/p1": {"seconds": 10},
            },
            "per_gpu": {
                "0": {"player": "p1", "merge_s": 10.0, "server_start_s": 30.0, "generate_s": 40.0, "tokens": 4000, "tokens_s": 100.0},
                "1": {"player": "base", "merge_s": 0.0, "server_start_s": 25.0, "generate_s": 35.0, "tokens": 3500, "tokens_s": 100.0},
            },
            "longest": {"player": "p1"},
            "failed": {},
        }
        report.build(
            self.dir,
            result,
            timings,
            [{"seat": "p1", "uid": 1, "hotkey": "secret-long"}],
            {},
            10,
            "hash",
        )
        doc = json.loads((self.dir / "report.json").read_text())
        self.assertEqual(doc["serve_layout"], "single")
        self.assertEqual(doc["single_mode"], "merged")
        self.assertEqual(doc["timings"]["per_gpu"]["0"]["player"], "1-secr…")
        self.assertEqual(doc["timings"]["per_gpu"]["1"]["player"], "base")
        self.assertIn("merge/1-secr…", doc["timings"]["phases"])
        self.assertNotIn("secret-long", (self.dir / "report.json").read_text())


class SingleLayoutSchedule(unittest.IsolatedAsyncioTestCase):
    async def test_single_merged_under_8_seats_no_barrier(self):
        arena = object.__new__(Arena)
        arena.a = SimpleNamespace(base=Path("/base"), out=Path("/out"))
        arena.serve_layout = "single"
        arena.single_mode = "merged"
        arena.full = False
        arena.train_gpus_per_lora = 1
        arena.phases = {}
        arena.queue = asyncio.Queue()
        arena.seats = [Path("fast"), Path("slow")]
        arena.tasks = [(f"t{i}", 100 + i) for i in range(4)]

        events = []
        generated = {}

        async def train(g, path):
            await asyncio.sleep(0.05 if path.name == "slow" else 0.005)
            events.append(("train_done", g, path.name))
            return path.name

        async def merge_seat(g, p):
            events.append(("merge", g, p))
            return Path(f"/merged/{p}")

        async def server(g, **kw):
            events.append(("server", g, kw.get("model_name"), kw.get("merged")))
            return None

        async def generate(p, *, gpu=None, task_indices=None):
            idxs = list(range(len(arena.tasks))) if task_indices is None else list(task_indices)
            generated.setdefault(p, []).extend((gpu, i, arena.tasks[i][1]) for i in idxs)
            events.append(("gen_done", gpu, p))

        async def grade():
            await arena.queue.get()
            events.append(("grade_done",))

        arena.train, arena.merge_seat, arena.server, arena.generate, arena.grade = (
            train,
            merge_seat,
            server,
            generate,
            grade,
        )
        await arena.pipeline()

        # Fast seat finished generating BEFORE slow seat finished training (no cross-GPU barrier).
        self.assertLess(
            events.index(("gen_done", 0, "fast")),
            events.index(("train_done", 1, "slow")),
        )
        # Base got free GPU 2 with merged=True (plain server, no --enable-lora).
        self.assertIn(("server", 2, "base", True), events)
        # Paired seeds across all players for all K tasks.
        for p in ("base", "fast", "slow"):
            self.assertEqual([(i, s) for _, i, s in generated[p]], [(i, 100 + i) for i in range(4)])

    async def test_single_8_seats_lora_and_merged_base_timeshare(self):
        # 1) 8 seats in lora mode: base sharded across the 8 already-running servers (no restart).
        arena = object.__new__(Arena)
        arena.a = SimpleNamespace(base=Path("/base"), out=Path("/out"))
        arena.serve_layout = "single"
        arena.single_mode = "lora"
        arena.full = False
        arena.train_gpus_per_lora = 1
        arena.phases = {}
        arena.queue = asyncio.Queue()
        arena.seats = [Path(f"s{i}") for i in range(8)]
        arena.tasks = [(f"t{i}", 200 + i) for i in range(16)]

        server_calls = []
        base_shards = []

        async def train(g, path):
            return path.name

        async def server(g, **kw):
            server_calls.append((g, kw.get("merged"), kw.get("max_loras")))
            return None

        async def load(p, *, gpus=None):
            self.assertEqual(len(gpus), 1)
            return p

        async def generate(p, *, gpu=None, task_indices=None):
            if p == "base":
                base_shards.append((gpu, list(task_indices)))

        async def grade():
            await arena.queue.get()

        arena.train, arena.server, arena.load, arena.generate, arena.grade = (
            train,
            server,
            load,
            generate,
            grade,
        )
        await arena.pipeline()
        # Only 8 server starts total (zero restarts for base) and all 16 base tasks covered.
        self.assertEqual(len(server_calls), 8)
        self.assertTrue(all(merged is False and max_loras == 1 for _, merged, max_loras in server_calls))
        covered = sorted(i for _, idxs in base_shards for i in idxs)
        self.assertEqual(covered, list(range(16)))

        # 2) 8 seats in merged mode: base runs on the first GPU whose seat finishes.
        arena2 = object.__new__(Arena)
        arena2.a = SimpleNamespace(base=Path("/base"), out=Path("/out"))
        arena2.serve_layout = "single"
        arena2.single_mode = "merged"
        arena2.full = False
        arena2.train_gpus_per_lora = 1
        arena2.phases = {}
        arena2.queue = asyncio.Queue()
        arena2.seats = [Path(f"s{i}") for i in range(8)]
        arena2.tasks = [(f"t{i}", 300 + i) for i in range(8)]

        base_gpus = []

        async def train2(g, path):
            await asyncio.sleep(0.002 if g == 5 else 0.03)
            return path.name

        async def merge2(g, p):
            return Path(f"/merged/{p}")

        async def server2(g, **kw):
            return None

        async def generate2(p, *, gpu=None, task_indices=None):
            if p == "base":
                base_gpus.append(gpu)

        async def grade2():
            await arena2.queue.get()

        arena2.train, arena2.merge_seat, arena2.server, arena2.generate, arena2.grade = (
            train2,
            merge2,
            server2,
            generate2,
            grade2,
        )
        await arena2.pipeline()
        self.assertEqual(base_gpus, [5])

    async def test_decoupled_pools_n16_lpt_and_full_overlap(self):
        from tsarena.pod.run_pod import schedule_seats_lpt

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            seats_dir = d / "seats"
            params = Params(min_signal_rollouts=2)
            # Create 16 seats with varying output lengths so LPT ordering is non-trivial.
            for i in range(16):
                sd = seats_dir / f"seat_{i:02d}"
                sd.mkdir(parents=True)
                hotkey = f"hk_{i:02d}"
                words = " ".join(["tok"] * (5 + (i % 5) * 20))
                batch = {
                    "version": "affine-batch-v2",
                    "hotkey": hotkey,
                    "groups": [
                        {
                            "prompt": f"p{i}",
                            "rollouts": [
                                {"output": words, "reward": 1},
                                {"output": "short", "reward": 0},
                            ],
                        }
                    ],
                }
                raw = json.dumps(batch).encode()
                (sd / "batch.json").write_bytes(raw)
                (sd / "seat.json").write_text(
                    json.dumps(
                        {
                            "uid": i + 1,
                            "seat": sd.name,
                            "position": i + 1,
                            "hotkey": hotkey,
                            "batch_sha256": hashlib.sha256(raw).hexdigest(),
                        }
                    )
                )

            contract_path = d / "mining.json"
            contract_path.write_bytes(params.to_json())
            tasks_path = d / "tasks.json"
            tasks_path.write_text(
                json.dumps(
                    {
                        "train_seed": 1,
                        "tasks": [
                            {"task_id": f"q{i}", "kind": "math", "problem": "1+1", "answer": "2", "seed": i}
                            for i in range(4)
                        ],
                    }
                )
            )

            # LPT ordering places longest-token seats first
            all_seats = sorted(seats_dir.iterdir())
            lpt = schedule_seats_lpt(all_seats, params, Path("model"), tokenizer=_StubTokenizer())
            costs = [c for _, c in lpt]
            self.assertEqual(costs, sorted(costs, reverse=True))

            # Arena accepts N=16 seats, defaults max_loras to 17, and rejects max_loras < 17
            args_ok = SimpleNamespace(
                contract=contract_path,
                tasks=tasks_path,
                batches=seats_dir,
                base=Path("model"),
                overlap="full",
                train_gpus="0,1,2,3",
                eval_gpus="4,5,6,7",
            )
            with patch.dict(sys.modules, {"sn120_v2.envs.math_grader": SimpleNamespace(GradePool=None)}):
                arena = Arena(args_ok)
            self.assertEqual(len(arena.seats), 16)
            self.assertEqual(arena.max_loras, 17)
            self.assertEqual(arena.max_lora_rank, 16)
            self.assertEqual(arena.train_gpus, [0, 1, 2, 3])
            self.assertEqual(arena.eval_gpus, [4, 5, 6, 7])
            self.assertEqual(arena.train_cap_min, 20.0)
            self.assertEqual(arena.train_cap_s, 1200.0)

            args_bad = SimpleNamespace(**vars(args_ok), max_loras=16)
            with patch.dict(sys.modules, {"sn120_v2.envs.math_grader": SimpleNamespace(GradePool=None)}):
                with self.assertRaises(ValueError):
                    Arena(args_bad)

            # Run decoupled full-overlap pipeline: train on 0..3 back-to-back, eval on 4..7
            eval_servers_started = []
            train_gpus_used = []
            train_start_order = []
            loaded_order = []
            active_train = 0
            max_active_train = 0

            async def mock_server(g):
                eval_servers_started.append(g)

            async def mock_train(g, path):
                nonlocal active_train, max_active_train
                active_train += 1
                max_active_train = max(max_active_train, active_train)
                train_gpus_used.append(g)
                train_start_order.append(path.name)
                await asyncio.sleep(0.005)
                active_train -= 1
                return path.name

            async def mock_load(p):
                loaded_order.append(p)
                return p

            async def mock_generate(p):
                pass

            async def mock_grade():
                await arena.queue.get()

            arena.server = mock_server
            arena.train = mock_train
            arena.load = mock_load
            arena.generate = mock_generate
            arena.grade = mock_grade
            await arena.pipeline()

            self.assertEqual(sorted(eval_servers_started), [4, 5, 6, 7])
            self.assertTrue(set(train_gpus_used) <= {0, 1, 2, 3})
            self.assertLessEqual(max_active_train, 4)
            self.assertEqual(len(train_start_order), 16)
            self.assertEqual(len(loaded_order), 16)
            # First batch started is one of the longest seats (cost == max cost)
            max_cost = costs[0]
            top_names = {p.name for p, c in lpt if c == max_cost}
            self.assertIn(train_start_order[0], top_names)

    async def test_eval_dispatcher_saturation_and_adaptive_source(self):
        from tsarena.pod.eval_dispatch import (
            EvalDispatcher,
            EvalRequest,
            FullKRequestSource,
            parse_nvidia_smi_csv,
            parse_vllm_metrics,
            summarize_eval_util,
        )
        from tsarena.pod.run_pod import build_server_argv, compute_max_lora_rank

        # 1) Server saturation flag defaults
        params = Params()
        argv = build_server_argv("/base", 8100, params, max_loras=9, max_lora_rank=32)
        self.assertIn("--enable-prefix-caching", argv)
        self.assertIn("--enable-chunked-prefill", argv)
        self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], "16384")
        self.assertNotIn("--enforce-eager", argv)

        # compute_max_lora_rank rounds up to 16/32/64
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, r in (("a", 8), ("b", 24)):
                (d / name).mkdir()
                (d / name / "batch.json").write_text(json.dumps({"train": {"rank": r}}))
            self.assertEqual(compute_max_lora_rank([d / "a"], params), 16)
            self.assertEqual(compute_max_lora_rank([d / "a", d / "b"], params), 32)

        # 2) Shared work queue: slow straggler on GPU 0 does not block GPU 1; hot-loaded player joins immediately
        tasks = [(f"t{i}", i) for i in range(12)]
        source = FullKRequestSource(tasks)
        per_gpu_inflight = {0: 0, 1: 0}
        per_gpu_max = {0: 0, 1: 0}
        per_gpu_count = {0: 0, 1: 0}
        seen = []

        async def answer_fn(req, gpu):
            per_gpu_inflight[gpu] += 1
            per_gpu_max[gpu] = max(per_gpu_max[gpu], per_gpu_inflight[gpu])
            # Simulate one slow straggler on GPU 0
            delay = 0.04 if (gpu == 0 and req.task_index == 0 and req.player == "base") else 0.002
            await asyncio.sleep(delay)
            per_gpu_inflight[gpu] -= 1
            per_gpu_count[gpu] += 1
            seen.append((req.player, req.task_index, gpu))
            return {"player": req.player, "task_index": req.task_index, "correct": 1}

        disp = EvalDispatcher([0, 1], source, answer_fn, target_inflight=4)
        await disp.add_player("base")
        run_task = asyncio.create_task(disp.run())
        await asyncio.sleep(0.005)
        await disp.add_player("lora1")  # hot-loaded mid-eval
        await disp.finish_players()
        stats = await run_task

        self.assertEqual(stats["completed"], 24)
        self.assertLessEqual(per_gpu_max[0], 4)
        self.assertLessEqual(per_gpu_max[1], 4)
        self.assertGreater(per_gpu_count[0], 0)
        self.assertGreater(per_gpu_count[1], 0)
        self.assertEqual({(p, i) for p, i, _ in seen}, {(p, i) for p in ("base", "lora1") for i in range(12)})

        # 3) Adaptive wave source (simulating duel.py shrinking contenders and topping up survivors)
        class AdaptiveWaveSource:
            def __init__(self):
                self.contenders = ["base", "a", "b"]
                self.next_idx = {p: 0 for p in self.contenders}
                self.wave_calls = 0
                self.results = 0

            def add_player(self, player):
                pass

            def finish_players(self):
                pass

            def on_result(self, req, row):
                self.results += 1
                # Drop contender "b" once 4 results arrive
                if self.results >= 4 and "b" in self.contenders:
                    self.contenders.remove("b")

            def next_wave(self, want):
                self.wave_calls += 1
                out = []
                while len(out) < want and self.contenders:
                    progressed = False
                    for p in list(self.contenders):
                        if self.next_idx[p] < 6 and len(out) < want:
                            i = self.next_idx[p]
                            self.next_idx[p] += 1
                            out.append(EvalRequest(player=p, task_index=i, task=f"t{i}", seed=i))
                            progressed = True
                    if not progressed:
                        break
                return out

            def is_exhausted(self):
                return all(self.next_idx[p] >= 6 for p in self.contenders)

        adaptive = AdaptiveWaveSource()
        disp2 = EvalDispatcher(
            [0, 1],
            adaptive,
            lambda req, gpu: asyncio.sleep(0.001, result={"ok": True}),
            target_inflight=2,
            low_water=2,
            wave_size=2,
        )
        stats2 = await disp2.run()
        self.assertGreater(adaptive.wave_calls, 1)
        self.assertEqual(stats2["completed"], adaptive.results)
        self.assertEqual(adaptive.next_idx["base"], 6)
        self.assertEqual(adaptive.next_idx["a"], 6)

        # 4) Telemetry parsing & summary (real vLLM 0.32 labels, *_created ignored, prefix hit rate, gen_tokens_s delta)
        metrics_txt = (
            "# HELP vllm:num_requests_running Running\n"
            'vllm:num_requests_running{engine="0",model_name="base"} 256.0\n'
            'vllm:num_requests_running{engine="0",model_name="lora1"} 128.0\n'
            'vllm:num_requests_waiting{engine="0",model_name="base"} 12.0\n'
            'vllm:kv_cache_usage_perc{engine="0",model_name="base"} 0.12\n'
            'vllm:prompt_tokens_total{engine="0",model_name="base"} 50000.0\n'
            'vllm:generation_tokens_total{engine="0",model_name="base"} 98765.0\n'
            'vllm:generation_tokens_created{engine="0",model_name="base"} 1700000000.0\n'
            'vllm:prefix_cache_hits_total{engine="0",model_name="base"} 30000.0\n'
            'vllm:prefix_cache_queries_total{engine="0",model_name="base"} 40000.0\n'
        )
        parsed_m = parse_vllm_metrics(metrics_txt)
        self.assertEqual(parsed_m["num_requests_running"], 384.0)
        self.assertEqual(parsed_m["num_requests_waiting"], 12.0)
        self.assertAlmostEqual(parsed_m["kv_cache_usage"], 0.12)
        self.assertEqual(parsed_m["prompt_tokens_total"], 50000.0)
        self.assertEqual(parsed_m["generation_tokens_total"], 98765.0)
        self.assertNotIn("generation_tokens_created", parsed_m)
        self.assertAlmostEqual(parsed_m["prefix_hit_rate"], 0.75)

        from tsarena.pod.run_pod import default_max_num_seqs

        self.assertEqual(default_max_num_seqs(params, gpu_mem_gib=280.0), 1024)
        self.assertEqual(default_max_num_seqs(params, gpu_mem_gib=141.0), 512)
        self.assertEqual(default_max_num_seqs(params, gpu_mem_gib=80.0), params.max_num_seqs)

        # EvalUtilSampler records per-sample gen_tokens_s delta
        from tsarena.pod.eval_dispatch import EvalUtilSampler

        with tempfile.TemporaryDirectory() as tmp:
            up_delta = Path(tmp) / "util_delta.jsonl"
            sampler = EvalUtilSampler(up_delta, [0], http_session=None, interval_s=1.0)
            seq = iter([
                {"generation_tokens_total": 1000.0, "num_requests_running": 512.0},
                {"generation_tokens_total": 3000.0, "num_requests_running": 512.0},
            ])

            async def fake_fetch(g):
                return next(seq)

            sampler._fetch_metrics = fake_fetch
            with patch(
                "tsarena.pod.eval_dispatch._query_nvidia_smi",
                return_value={0: {"sm_pct": 99.0, "mem_pct": 50.0, "power_w": 600.0}},
            ):
                r1 = await sampler.sample_once()
                await asyncio.sleep(0.05)
                r2 = await sampler.sample_once()
            self.assertNotIn("gen_tokens_s", r1["gpus"]["0"])
            self.assertGreater(r2["gpus"]["0"]["gen_tokens_s"], 0.0)

        smi_txt = "0, 99, 80, 650.5\n1, 40, 75, 420.0\n"
        parsed_smi = parse_nvidia_smi_csv(smi_txt)
        self.assertEqual(parsed_smi[0]["sm_pct"], 99.0)
        self.assertEqual(parsed_smi[1]["power_w"], 420.0)

        with tempfile.TemporaryDirectory() as tmp:
            up = Path(tmp) / "eval_util.jsonl"
            samples = [
                {"elapsed_s": 0.0, "gpus": {"0": {"sm_pct": 95.0}, "1": {"sm_pct": 40.0}}},
                {"elapsed_s": 2.0, "gpus": {"0": {"sm_pct": 99.0}, "1": {"sm_pct": 90.0}}},
                {"elapsed_s": 4.0, "gpus": {"0": {"sm_pct": 97.0}, "1": {"sm_pct": 30.0}}},
            ]
            up.write_text("\n".join(json.dumps(s) for s in samples) + "\n")
            summ = summarize_eval_util(up, interval_s=2.0, tail_s=1.25, gpu_tokens={0: 6000, 1: 4000}, eval_elapsed_s=6.0)
            self.assertAlmostEqual(summ["tail_s"], 1.25)
            self.assertEqual(summ["per_gpu"]["0"]["idle_s"], 0.0)
            self.assertEqual(summ["per_gpu"]["1"]["idle_s"], 4.0)
            self.assertAlmostEqual(summ["per_gpu"]["0"]["mean_sm_pct"], 97.0)
            self.assertAlmostEqual(summ["per_gpu"]["0"]["tokens_s"], 1000.0)

    async def test_reuse_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            prev = d / "prev"
            (prev / "train" / "seat_ok" / "lora").mkdir(parents=True)
            (prev / "train" / "seat_ok" / "lora" / "adapter_model.safetensors").write_bytes(b"weights")
            (prev / "train" / "seat_ok" / "report.json").write_text(json.dumps({"status": "ok", "step_norm": 0.5}))
            (prev / "train" / "seat_bad" / "lora").mkdir(parents=True)
            (prev / "train" / "seat_bad" / "report.json").write_text(json.dumps({"status": "failed"}))

            out = d / "cur"
            arena = object.__new__(Arena)
            arena.a = SimpleNamespace(out=out)
            arena.reuse_train = prev
            arena.phases = {}
            arena.trained = []
            arena.reused_train = []

            # seat_ok is reused without touching any GPU or spawning a process
            res = await arena.train(0, d / "batches" / "seat_ok")
            self.assertEqual(res, "seat_ok")
            self.assertTrue(arena.phases["train/seat_ok"]["reused"])
            self.assertEqual(arena.reused_train, ["seat_ok"])
            self.assertTrue((out / "train" / "seat_ok" / "lora" / "adapter_model.safetensors").exists())
            self.assertEqual(json.loads((out / "train" / "seat_ok" / "report.json").read_text())["status"], "ok")

            # seat_bad (status != ok) is NOT reused
            self.assertFalse(arena._try_reuse_train("seat_bad", out / "train" / "seat_bad"))

    async def test_gpu_preflight_and_lock(self):
        from tsarena.pod.gpu_lock import (
            GpuLockPool,
            foreign_apps_on_gpu,
            parse_compute_apps,
            parse_gpu_uuids,
        )

        # 1) Parse nvidia-smi GPU UUIDs and compute apps
        uuids = parse_gpu_uuids("0, GPU-aaa\n1, GPU-bbb\n")
        self.assertEqual(uuids, {"GPU-aaa": 0, "GPU-bbb": 1})
        apps = parse_compute_apps("GPU-aaa, 999999, python, 4096\nGPU-bbb, 1, init, 100\n", uuids)
        self.assertEqual(apps[0][0]["pid"], 999999)
        # Own PID is excluded from foreign apps
        self.assertEqual(foreign_apps_on_gpu(0, {0: [{"pid": __import__("os").getpid(), "name": "self", "used_mib": "10"}]}), [])
        self.assertEqual(len(foreign_apps_on_gpu(0, apps)), 1)

        with tempfile.TemporaryDirectory() as tmp:
            lock_dir = Path(tmp)
            # 2) Exclusive flock blocks second pool until timeout, succeeds after release
            p1 = GpuLockPool(wait_s=0.1, poll_s=0.05, lock_dir=lock_dir, query_fn=lambda: {})
            p2 = GpuLockPool(wait_s=0.15, poll_s=0.05, lock_dir=lock_dir, query_fn=lambda: {})
            try:
                await p1.acquire([0, 1])
                # Same pool re-acquiring its own GPU succeeds immediately (overlap full)
                await p1.acquire([0])
                with self.assertRaisesRegex(RuntimeError, "held by another process"):
                    await p2.acquire([1])
            finally:
                p1.release_all()
            # After release, p2 acquires cleanly
            try:
                await p2.acquire([1])
            finally:
                p2.release_all()

            # 3) Foreign compute app triggers wait then clear error
            p3 = GpuLockPool(
                wait_s=0.15,
                poll_s=0.05,
                lock_dir=lock_dir,
                query_fn=lambda: {0: [{"pid": 999999, "name": "rogue_bench", "used_mib": "8192"}]},
            )
            try:
                with self.assertRaisesRegex(RuntimeError, "foreign compute process.*rogue_bench"):
                    await p3.acquire([0])
            finally:
                p3.release_all()

    async def test_train_cap_selection_and_cap_table_and_no_barrier_transition(self):
        from tsarena.train_cap import cap_table_rows, check_train_cap, format_cap_table

        # 1) cap-table for 10/15/20/30 min
        rows = cap_table_rows((10, 15, 20, 30), est_score_tok_s=13600.0, est_train_tok_s=6400.0, overhead_s=70.0)
        self.assertEqual([r["cap_min"] for r in rows], [10, 15, 20, 30])
        self.assertTrue(all(r["max_active_tokens_s1_mb1"] > r["max_active_tokens_s1_mbN"] > r["max_active_tokens_s2_mbN"] for r in rows))
        tbl = format_cap_table()
        self.assertIn("13600", tbl)
        self.assertIn("6400", tbl)
        self.assertIn("20", tbl)

        # 2) Selection pre-check: over_train_cap rejected, near_train_cap flagged, ok accepted
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            seats_dir = d / "seats"
            out_dir = d / "out"
            params = Params(min_signal_rollouts=2)

            def write_seat(name, pos, n_words):
                sd = seats_dir / name
                sd.mkdir(parents=True)
                hotkey = name + "_hotkey"
                text = " ".join(["w"] * n_words)
                batch = {
                    "version": "affine-batch-v2",
                    "hotkey": hotkey,
                    "train": {"minibatches": 2, "steps": 1},
                    "groups": [
                        {
                            "prompt": f"p-{name}",
                            "rollouts": [
                                {"output": text, "reward": 1},
                                {"output": text, "reward": 0},
                            ],
                        }
                    ],
                }
                raw = json.dumps(batch).encode()
                (sd / "batch.json").write_bytes(raw)
                (sd / "seat.json").write_text(
                    json.dumps(
                        {
                            "uid": pos,
                            "seat": name,
                            "position": pos,
                            "hotkey": hotkey,
                            "batch_sha256": hashlib.sha256(raw).hexdigest(),
                        }
                    )
                )
                return raw, hotkey

            # With cap_min=2.0 (120s), overhead=70s -> 50s compute budget.
            # Using est_score=100, est_train=100 -> 2500 active tokens = 50s (120s total).
            write_seat("s_huge", 1, 2000)   # > 4000 active tokens -> over_train_cap
            write_seat("s_near", 2, 1100)   # ~2200 active tokens -> ~114s >= 108s (within 10% of 120s)
            write_seat("s_fast", 3, 100)    # ~200 active tokens -> ~74s -> ok

            selected = select(
                seats_dir,
                2,
                params,
                out_dir,
                train_cap_min=2.0,
                est_score_tok_s=100.0,
                est_train_tok_s=100.0,
                overhead_s=70.0,
                tokenizer=_StubTokenizer(),
            )
            self.assertEqual([s["seat"] for s in selected], ["s_near", "s_fast"])
            self.assertTrue(selected[0].get("near_train_cap"))
            self.assertFalse(selected[1].get("near_train_cap", False))
            sel_doc = json.loads((out_dir / "selection.json").read_text())
            self.assertEqual(sel_doc["skipped"][0]["seat"], "s_huge")
            self.assertEqual(sel_doc["skipped"][0]["reason"], "over_train_cap")
            self.assertGreater(sel_doc["skipped"][0]["est_s"], 120.0)

        # 3) No global barrier: fast GPU finishes training -> immediately starts vLLM & evaluates
        #    BEFORE slow GPU finishes training!
        arena = object.__new__(Arena)
        arena.full = False
        arena.serve_layout = "multi"
        arena.train_gpus = [0, 1]
        arena.eval_gpus = [0, 1]
        arena.target_inflight = 2
        arena.phases = {}
        arena.queue = asyncio.Queue()
        arena.seats = [Path("fast"), Path("slow")]
        arena.tasks = [(f"t{i}", i) for i in range(4)]

        events = []

        async def mock_train(gpu, path):
            await asyncio.sleep(0.06 if path.name == "slow" else 0.005)
            events.append(("train_done", gpu, path.name))
            return path.name

        async def mock_server(gpu):
            events.append(("server_ready", gpu))

        async def mock_load(p, *, gpus=None):
            events.append(("load", p, list(gpus)))
            return p

        async def mock_answer(p, i, task, seed, *, gpu=None, sample=0):
            events.append(("answer", gpu, p, i))
            await asyncio.sleep(0.002)
            return {"player": p, "task_index": i}

        async def mock_grade():
            await arena.queue.get()

        arena.train = mock_train
        arena.server = mock_server
        arena.load = mock_load
        arena.answer = mock_answer
        arena.grade = mock_grade
        await arena.pipeline()

        # GPU 0 started its vLLM server and answered eval requests BEFORE GPU 1 finished training!
        slow_done_idx = events.index(("train_done", 1, "slow"))
        gpu0_server_idx = events.index(("server_ready", 0))
        first_gpu0_answer_idx = next(i for i, e in enumerate(events) if e[0] == "answer" and e[1] == 0)
        self.assertLess(gpu0_server_idx, slow_done_idx)
        self.assertLess(first_gpu0_answer_idx, slow_done_idx)

    def test_train_schedules_flops_and_dp_equivalence(self):
        import random
        import struct

        from tsarena.pod.train_schedule import (
            finalize_train_plan_metrics,
            plan_train_schedule,
            seat_compute_size,
        )

        # 1) seat_compute_size calls real tsarena.budget.batch_flops with base_dir
        from tsarena import budget

        with patch.object(
            budget,
            "batch_flops",
            return_value={"flops": 1.23e16, "weighted_tokens": 650_000},
        ) as mock_bf:
            sz = seat_compute_size(Path("dummy"), Params(), Path("base_model"))
        mock_bf.assert_called_once()
        self.assertEqual(sz["flops"], 1.23e16)
        self.assertEqual(sz["weighted_tokens"], 650_000)

        # 2) parallel-lpt, serial-dp8, and hybrid on pass0-like FLOPs skew
        scale = 1.8e10 * 3.0  # FLOPs per active token (approx)
        jobs = [
            {"seat": "seat-197", "flops": 2_000_000 * scale, "weighted_tokens": 6_000_000},
            {"seat": "seat-337", "flops": 10_900_000 * scale, "weighted_tokens": 32_700_000},
            {"seat": "seat-201", "flops": 6_000_000 * scale, "weighted_tokens": 18_000_000},
            {"seat": "seat-205", "flops": 5_500_000 * scale, "weighted_tokens": 16_500_000},
            {"seat": "seat-214", "flops": 5_000_000 * scale, "weighted_tokens": 15_000_000},
            {"seat": "seat-228", "flops": 4_500_000 * scale, "weighted_tokens": 13_500_000},
            {"seat": "seat-240", "flops": 3_800_000 * scale, "weighted_tokens": 11_400_000},
            {"seat": "seat-255", "flops": 3_200_000 * scale, "weighted_tokens": 9_600_000},
        ]
        gpus = list(range(8))
        p_lpt = plan_train_schedule(jobs, gpus, mode="parallel-lpt")
        s_dp8 = plan_train_schedule(jobs, gpus, mode="serial-dp8")
        hyb = plan_train_schedule(jobs, gpus, mode="hybrid", dp_slack=1.20)

        self.assertTrue(all(e["n_gpus"] == 1 for e in p_lpt["seats"]))
        self.assertTrue(all(e["n_gpus"] == 8 for e in s_dp8["seats"]))
        by_seat = {e["seat"]: e for e in hyb["seats"]}
        # Outlier seat-337 gets power-of-2 DP (2 or 4); normal seats stay on 1 GPU
        self.assertIn(by_seat["seat-337"]["n_gpus"], (2, 4, 8))
        self.assertEqual(by_seat["seat-197"]["n_gpus"], 1)
        self.assertLess(hyb["makespan_est_s"], p_lpt["makespan_est_s"] * 0.70)

        # 3) finalize_train_plan_metrics computes per_gpu_flops_s and makespan_vs_ideal
        for e in hyb["seats"]:
            e["actual"] = e["predicted"]
        fin = finalize_train_plan_metrics(hyb, 8, hyb["makespan_est_s"])
        self.assertGreater(fin["achieved_single_gpu_flops"], 0)
        self.assertGreater(fin["ideal_makespan_s"], 0)
        self.assertGreater(fin["makespan_vs_ideal"], 0)
        self.assertEqual(len(fin["per_gpu_flops_s"]), 8)

        # 4) 2-GPU DP vs 1-GPU gradient & Adam update equivalence (float32 simulation of v2's LoRA step)
        def f32(x):
            return struct.unpack("f", struct.pack("f", float(x)))[0]

        rng = random.Random(42)
        d_in, d_out, rank = 4, 3, 2
        # Synthetic minibatch of 6 rows: (x vector, target vector)
        group = [
            ([rng.uniform(-1, 1) for _ in range(d_in)], [rng.uniform(-1, 1) for _ in range(d_out)])
            for _ in range(6)
        ]

        def run_step(n_replicas):
            g_init = random.Random(123)
            A = [[f32(g_init.uniform(-0.5, 0.5)) for _ in range(d_in)] for _ in range(rank)]
            B = [[f32(0.0) for _ in range(rank)] for _ in range(d_out)]
            scale_lora = f32(2.0)

            def shard_grads(rows, n_rows):
                gA = [[f32(0.0) for _ in range(d_in)] for _ in range(rank)]
                gB = [[f32(0.0) for _ in range(rank)] for _ in range(d_out)]
                for x, y in rows:
                    # h = A @ x; out = scale * (B @ h); loss = 0.5 * sum((out - y)^2) / n_rows
                    h = [f32(sum(f32(A[r][j] * x[j]) for j in range(d_in))) for r in range(rank)]
                    out = [f32(scale_lora * sum(f32(B[o][r] * h[r]) for r in range(rank))) for o in range(d_out)]
                    dout = [f32((out[o] - y[o]) / n_rows) for o in range(d_out)]
                    for o in range(d_out):
                        for r in range(rank):
                            gB[o][r] = f32(gB[o][r] + f32(scale_lora * dout[o] * h[r]))
                    dh = [f32(scale_lora * sum(f32(B[o][r] * dout[o]) for o in range(d_out))) for r in range(rank)]
                    for r in range(rank):
                        for j in range(d_in):
                            gA[r][j] = f32(gA[r][j] + f32(dh[r] * x[j]))
                return gA, gB

            shares = [group[i::n_replicas] for i in range(n_replicas)]
            # Sum gradients across replicas (matching v2 train_job.py)
            tot_gA = [[f32(0.0) for _ in range(d_in)] for _ in range(rank)]
            tot_gB = [[f32(0.0) for _ in range(rank)] for _ in range(d_out)]
            for sh in shares:
                gA, gB = shard_grads(sh, len(group))
                for r in range(rank):
                    for j in range(d_in):
                        tot_gA[r][j] = f32(tot_gA[r][j] + gA[r][j])
                for o in range(d_out):
                    for r in range(rank):
                        tot_gB[o][r] = f32(tot_gB[o][r] + gB[o][r])

            # Single Adam step (m=0, v=0 initially, beta1=0.9, beta2=0.999, lr=1e-3, eps=1e-8)
            lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
            for W, gW in ((A, tot_gA), (B, tot_gB)):
                for i in range(len(W)):
                    for j in range(len(W[i])):
                        g = gW[i][j]
                        m = (1 - b1) * g
                        v = (1 - b2) * g * g
                        m_hat = m / (1 - b1)
                        v_hat = v / (1 - b2)
                        W[i][j] = f32(W[i][j] - lr * m_hat / (v_hat**0.5 + eps))
            return A, B

        A1, B1 = run_step(1)
        A2, B2 = run_step(2)
        max_delta = max(
            max(abs(A1[r][j] - A2[r][j]) for r in range(rank) for j in range(d_in)),
            max(abs(B1[o][r] - B2[o][r]) for o in range(d_out) for r in range(rank)),
        )
        self.assertLess(max_delta, 1e-6)

    async def test_duel_sampler_wiring_and_unload(self):
        from tsarena.pod.eval_dispatch import DuelDispatcherSource, EvalDispatcher

        tasks = [(SimpleNamespace(task_id=f"t{i}"), i) for i in range(64)]
        unloaded = []

        def on_retire(retired):
            unloaded.extend(retired)

        source = DuelDispatcherSource(
            tasks,
            positions={"strong": 1, "weak": 2},
            on_retire=on_retire,
            wave_size=8,
            min_waves=1,
            delta=0.2,
            wave_requests=12,
        )

        async def answer_fn(req, gpu):
            # strong always wins, weak always loses -> weak retires early
            correct = 1 if req.player == "strong" else 0
            return {
                "task_id": req.task.task_id,
                "player": req.player,
                "correct": correct,
                "error": None,
            }

        disp = EvalDispatcher([0, 1], source, answer_fn, target_inflight=4, low_water=8, wave_size=8)
        source.on_update = lambda retired: asyncio.create_task(disp.notify_update(retired))
        await disp.add_player("base")
        await disp.add_player("strong")
        await disp.add_player("weak")
        await disp.finish_players()
        stats = await disp.run()

        self.assertIn("weak", unloaded)
        # Stopped well before full 3 * 64 = 192 requests
        self.assertLess(stats["completed"], 3 * 64)
        self.assertEqual(source.winner(), "strong")

    def test_compare_update_metrics(self):
        from tsarena.pod.run_pod import compare_update_metrics

        w0 = {"a": [1.0, 2.0], "b": [0.0, 0.0]}
        w_ref = {"a": [1.0 + 3e-4, 2.0 + 4e-4], "b": [0.0, 0.0]}
        # Update norm on "a" is 5e-4; perturb "a" by (3e-5, 4e-5) -> 5e-5 error -> 0.10 rel error
        w_dp = {"a": [1.0 + 3.3e-4, 2.0 + 4.4e-4], "b": [0.0, 0.0]}
        g_ref = {"a": [0.3, 0.4], "b": [0.0, 0.0]}
        g_dp = {"a": [0.303, 0.404], "b": [0.0, 0.0]}

        m = compare_update_metrics(w0, w_ref, w_dp, g_ref_src=g_ref, g_test_src=g_dp)
        self.assertAlmostEqual(m["overall_rel_update_err"], 0.10, places=5)
        self.assertAlmostEqual(m["overall_rel_grad_err"], 0.01, places=5)
        self.assertAlmostEqual(m["max_abs_delta"], 4e-5, places=8)
        self.assertEqual(m["top_tensors"][0]["tensor"], "a")

        same = compare_update_metrics(w0, w_ref, w_ref, g_ref_src=g_ref, g_test_src=g_ref)
        self.assertEqual(same["overall_rel_update_err"], 0.0)
        self.assertEqual(same["overall_rel_grad_err"], 0.0)

        from tsarena.pod.run_pod import _raise_nofile

        soft, hard = _raise_nofile()
        self.assertIsNotNone(soft)
        self.assertEqual(soft, hard)

    async def test_eval_dispatcher_8_gpus_staggered_all_fed_and_watchdog(self):
        from tsarena.pod.eval_dispatch import EvalDispatcher, FullKRequestSource

        # Reproduces the exact B300 failure ratio:
        # 9 players x 128 tasks = 1152 total requests, target_inflight = 256 per GPU
        # (so 5 GPUs * 256 = 1280 > 1152 would starve GPUs 1, 3, 6 under greedy drain!).
        tasks = [(SimpleNamespace(task_id=f"t{i}"), i) for i in range(128)]
        source = FullKRequestSource(tasks)
        per_gpu = {g: 0 for g in range(8)}
        logs = []

        async def answer_fn(req, gpu):
            await asyncio.sleep(0.005)
            per_gpu[gpu] += 1
            return {"player": req.player, "task_id": req.task.task_id, "correct": 1}

        disp = EvalDispatcher(
            [],
            source,
            answer_fn,
            target_inflight=256,
            expected_gpus=8,
            watchdog_s=0.1,
            log_interval_s=0.05,
            log_fn=logs.append,
        )
        for p in ("base", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"):
            await disp.add_player(p)
        await disp.finish_players()

        run_task = asyncio.create_task(disp.run())
        # First 5 GPUs come online immediately (0, 2, 4, 5, 7); GPUs 1, 3, 6 join 30ms later.
        for g in (0, 2, 4, 5, 7):
            await disp.add_gpu(g)
        await asyncio.sleep(0.03)
        for g in (1, 3, 6):
            await disp.add_gpu(g)

        stats = await run_task
        self.assertEqual(stats["completed"], 9 * 128)
        # Every single GPU 0..7 MUST receive requests (no GPU starved to 0!)
        for g in range(8):
            self.assertGreater(per_gpu[g], 0, f"GPU {g} received 0 requests: {per_gpu}")
        # Periodic in-flight log emitted
        self.assertTrue(any("eval inflight" in line for line in logs))

    async def test_samples_per_task_task_major_and_rich_outcomes(self):
        from sn120_v2.sampling import rollout_seed
        from tsarena.pod.eval_dispatch import FullKRequestSource

        tasks = [(SimpleNamespace(task_id=f"t{i}", slice="math", messages=lambda: [{"role": "user", "content": "1+1"}]), 100 + i) for i in range(3)]
        src = FullKRequestSource(tasks, samples_per_task=2)
        for p in ("base", "p1", "p2"):
            src.add_player(p)
        src.finish_players()

        wave = src.next_wave(18)
        self.assertEqual(len(wave), 18)
        # Task-major (task, sample) interleaving across all players:
        # first 3 are (t0, s0) for base, p1, p2; next 3 are (t0, s1) for base, p1, p2!
        self.assertEqual([(r.task_index, r.sample, r.player) for r in wave[:6]], [
            (0, 0, "base"),
            (0, 0, "p1"),
            (0, 0, "p2"),
            (0, 1, "base"),
            (0, 1, "p1"),
            (0, 1, "p2"),
        ])
        # Seeds match rollout_seed(seed, task_id, s) and are identical across players
        self.assertEqual(wave[0].seed, rollout_seed("100", "t0", 0))
        self.assertEqual(wave[0].seed, wave[1].seed)
        self.assertEqual(wave[0].seed, wave[2].seed)
        self.assertEqual(wave[3].seed, rollout_seed("100", "t0", 1))
        self.assertNotEqual(wave[0].seed, wave[3].seed)
        self.assertTrue(src.is_exhausted())

    def test_lora_dirs_players_subset_and_96_resident(self):
        from tsarena.pod.run_pod import discover_lora_dirs, estimate_lora_memory

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run1 = d / "run1"
            run2 = d / "run2"
            # Put 48 LoRAs in run1/train/* and 48 in run2/* (96 total!) + 1 failed LoRA
            for i in range(48):
                sd = run1 / "train" / f"seat_{i:02d}"
                (sd / "lora").mkdir(parents=True)
                (sd / "lora" / "adapter_config.json").write_text(json.dumps({"r": 16}))
                (sd / "lora" / "adapter_model.safetensors").write_bytes(b"x" * 1024)
                (sd / "report.json").write_text(json.dumps({"status": "ok"}))
            for i in range(48, 96):
                sd = run2 / f"seat_{i:02d}"
                (sd / "lora").mkdir(parents=True)
                (sd / "lora" / "adapter_config.json").write_text(json.dumps({"r": 32}))
                (sd / "lora" / "adapter_model.safetensors").write_bytes(b"y" * 2048)
                (sd / "report.json").write_text(json.dumps({"status": "ok"}))
            # Failed seat must be ignored
            bad = run2 / "seat_bad"
            (bad / "lora").mkdir(parents=True)
            (bad / "lora" / "adapter_config.json").write_text(json.dumps({"r": 16}))
            (bad / "report.json").write_text(json.dumps({"status": "failed"}))

            found = discover_lora_dirs(f"{run1},{run2}")
            self.assertEqual(len(found), 96)
            self.assertNotIn("seat_bad", found)

            sub = discover_lora_dirs(f"{run1},{run2}", players_subset="seat_00,seat_50,base")
            self.assertEqual(list(sub.keys()), ["seat_00", "seat_50"])

            mem = estimate_lora_memory(found, 32, 96)
            self.assertEqual(mem["n_loras"], 96)
            self.assertGreater(mem["safetensors_mib"], 0.0)

            # Arena accepts 96 preloaded LoRAs without --batches and sets max_loras=97, max_lora_rank=32
            params = Params()
            contract_path = d / "mining.json"
            contract_path.write_bytes(params.to_json())
            tasks_path = d / "tasks.json"
            tasks_path.write_text(
                json.dumps(
                    {
                        "train_seed": 1,
                        "tasks": [{"task_id": "q0", "kind": "math", "problem": "1+1", "answer": "2", "seed": 7}],
                    }
                )
            )
            args = SimpleNamespace(
                contract=contract_path,
                tasks=tasks_path,
                batches=None,
                lora_dirs=f"{run1},{run2}",
                players=None,
                overlap="none",
            )
            with patch.dict(sys.modules, {"sn120_v2.envs.math_grader": SimpleNamespace(GradePool=None)}):
                arena = Arena(args)
            self.assertEqual(len(arena.seats), 96)
            self.assertEqual(arena.max_loras, 97)
            self.assertEqual(arena.max_lora_rank, 32)

    def test_train_many_resumable_and_defaults(self):
        from tsarena.pod.run_pod import _build_train_many_parser, resolve_train_many_seats

        p = _build_train_many_parser()
        a = p.parse_args(["--base", "b", "--contract", "c", "--out", "o", "--batches", "ba"])
        self.assertEqual(a.train_schedule, "parallel-lpt")
        self.assertTrue(a.persistent_trainers)
        self.assertTrue(a.warm_train)
        self.assertEqual(a.fast_bucket, "geom")
        self.assertTrue(a.fast_shared_cache)
        self.assertEqual(a.fast_fusion, "off")
        self.assertEqual(a.fast_attn, "off")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            batches = d / "batches"
            out = d / "out"
            for name in ("s1", "s2", "s3", "s4"):
                (batches / name).mkdir(parents=True)
            # Plain files inside --batches must be skipped cleanly
            (batches / "README.txt").write_text("notes")
            (batches / "manifest.json").write_text("{}")
            # Mark s1 as already completed (status == ok); s2 failed (should re-run)
            (out / "train" / "s1" / "lora").mkdir(parents=True)
            (out / "train" / "s1" / "lora" / "adapter_config.json").write_text(json.dumps({"r": 16}))
            (out / "train" / "s1" / "report.json").write_text(json.dumps({"status": "ok"}))
            (out / "train" / "s2" / "lora").mkdir(parents=True)
            (out / "train" / "s2" / "lora" / "adapter_config.json").write_text(json.dumps({"r": 16}))
            (out / "train" / "s2" / "report.json").write_text(json.dumps({"status": "failed"}))

            todo, done = resolve_train_many_seats(batches, None, out, skip_seats="s4")
            self.assertEqual([x.name for x in done], ["s1"])
            self.assertEqual([x.name for x in todo], ["s2", "s3"])

    async def test_eval_util_all_8_gpus_running_waiting_gen_tok_s(self):
        from tsarena.pod.eval_dispatch import EvalUtilSampler, summarize_eval_util

        with tempfile.TemporaryDirectory() as tmp:
            up = Path(tmp) / "eval_util.jsonl"
            sampler = EvalUtilSampler(up, list(range(8)), http_session=None, interval_s=2.0)
            step = [0]

            async def fake_fetch(g):
                return {
                    "num_requests_running": 512.0 + g,
                    "num_requests_waiting": 64.0,
                    "generation_tokens_total": float(1000 * (step[0] + 1) + g * 10),
                }

            sampler._fetch_metrics = fake_fetch
            smi_doc = {g: {"sm_pct": 98.0, "mem_pct": 60.0, "power_w": 620.0} for g in range(8)}
            with patch("tsarena.pod.eval_dispatch._query_nvidia_smi", return_value=smi_doc):
                await sampler.sample_once()
                step[0] = 1
                await asyncio.sleep(0.05)
                rec2 = await sampler.sample_once()

            for g in range(8):
                gd = rec2["gpus"][str(g)]
                self.assertEqual(gd["num_requests_running"], 512.0 + g)
                self.assertEqual(gd["num_requests_waiting"], 64.0)
                self.assertGreater(gd["gen_tokens_s"], 0.0)

            summ = summarize_eval_util(up, interval_s=2.0)
            self.assertEqual(len(summ["per_gpu"]), 8)
            for g in range(8):
                pg = summ["per_gpu"][str(g)]
                self.assertEqual(pg["metrics_samples"], 2)
                self.assertAlmostEqual(pg["mean_running"], 512.0 + g)
                self.assertAlmostEqual(pg["mean_waiting"], 64.0)
                self.assertGreater(pg["mean_gen_tokens_s"], 0.0)

    async def test_priority_modes_time_limit_censoring_and_paired_crown(self):
        from tsarena.pod.eval_dispatch import (
            EvalDispatcher,
            FullKRequestSource,
            paired_complete_crown,
        )
        from tsarena.pod.run_pod import build_server_argv

        # 1) vLLM --scheduling-policy priority flag
        params = Params()
        argv_none = build_server_argv("/base", 8100, params, priority_mode="none")
        argv_task = build_server_argv("/base", 8100, params, priority_mode="task")
        argv_submit = build_server_argv("/base", 8100, params, priority_mode="submit")
        self.assertNotIn("--scheduling-policy", argv_none)
        self.assertEqual(argv_task[argv_task.index("--scheduling-policy") + 1], "priority")
        self.assertEqual(argv_submit[argv_submit.index("--scheduling-policy") + 1], "priority")

        # 2) priority_mode="task": same priority per (task, sample) across all players; lower = earlier
        tasks = [(SimpleNamespace(task_id=f"t{i}"), 10 + i) for i in range(4)]
        src_t = FullKRequestSource(tasks, samples_per_task=2)
        seen_task_prio = []

        async def rec_prio(req, gpu, priority=None):
            seen_task_prio.append((req.task_index, req.sample, req.player, priority))
            return {"task_id": req.task.task_id, "sample": req.sample, "player": req.player, "correct": 1}

        disp_t = EvalDispatcher([0, 1], src_t, rec_prio, target_inflight=4, priority_mode="task")
        for p in ("base", "p1", "p2"):
            await disp_t.add_player(p)
        await disp_t.finish_players()
        await disp_t.run()

        by_unit = {}
        for ti, sa, pl, pr in seen_task_prio:
            by_unit.setdefault((ti, sa), set()).add(pr)
        # Every (task, sample) unit has exactly one shared priority across all 3 players
        self.assertEqual(len(by_unit), 8)
        for u, prs in by_unit.items():
            self.assertEqual(len(prs), 1, f"unit {u} had mixed priorities {prs}")
        self.assertLess(next(iter(by_unit[(0, 0)])), next(iter(by_unit[(1, 0)])))

        # 3) priority_mode="submit": strictly increasing 0..N-1
        src_s = FullKRequestSource(tasks[:2], samples_per_task=1)
        seen_sub_prio = []

        async def rec_sub(req, gpu, priority=None):
            seen_sub_prio.append(priority)
            return {"task_id": req.task.task_id, "sample": req.sample, "player": req.player, "correct": 1}

        disp_s = EvalDispatcher([0, 1], src_s, rec_sub, target_inflight=4, priority_mode="submit")
        for p in ("base", "p1"):
            await disp_s.add_player(p)
        await disp_s.finish_players()
        await disp_s.run()
        self.assertEqual(sorted(seen_sub_prio), [0, 1, 2, 3])

        # 4) time_limit_s: fast tasks finish paired-complete, slow in-flight tasks are aborted & censored,
        #    and paired_complete_crown uses ONLY paired-complete (task, sample) units
        tasks_tl = [(SimpleNamespace(task_id=f"t{i}"), 100 + i) for i in range(6)]
        src_tl = FullKRequestSource(tasks_tl, samples_per_task=1)
        recorded_rows = []
        logs = []
        timed_out_flag = [False]

        async def slow_tail_answer(req, gpu, priority=None):
            # Tasks 0 and 1 finish immediately; tasks 2..5 sleep past the 0.08s deadline
            try:
                if req.task_index >= 2:
                    await asyncio.sleep(5.0)
                else:
                    await asyncio.sleep(0.002)
                correct = 1 if req.player == "p1" else 0
                row = {
                    "task_id": req.task.task_id,
                    "sample": req.sample,
                    "player": req.player,
                    "finish_reason": "stop",
                    "correct": correct,
                    "error": None,
                }
            except asyncio.CancelledError:
                if not timed_out_flag[0]:
                    raise
                row = {
                    "task_id": req.task.task_id,
                    "sample": req.sample,
                    "player": req.player,
                    "finish_reason": "censored",
                    "correct": None,
                    "error": None,
                }
            recorded_rows.append(row)
            return row

        disp_tl = EvalDispatcher(
            [0, 1],
            src_tl,
            slow_tail_answer,
            target_inflight=4,
            expected_players=3,
            priority_mode="task",
            time_limit_s=0.08,
            on_time_limit=lambda: timed_out_flag.__setitem__(0, True),
            log_interval_s=0.03,
            log_fn=logs.append,
        )
        for p in ("base", "p1", "p2"):
            await disp_tl.add_player(p)
        await disp_tl.finish_players()
        st = await disp_tl.run()

        self.assertTrue(st["timed_out"])
        self.assertEqual(st["paired_complete_tasks"], 2)
        self.assertGreater(st["censored"], 0)
        self.assertTrue(any("paired_complete_tasks=" in line for line in logs))

        crown = paired_complete_crown(recorded_rows, ["base", "p1", "p2"], positions={"p1": 1, "p2": 2})
        self.assertEqual(crown["winner"], "p1")
        self.assertEqual(crown["paired_complete_units"], 2)
        self.assertEqual(crown["paired_complete_tasks"], 2)
        self.assertGreater(crown["censored_rows"], 0)
        self.assertEqual(crown["completed_rows"], 6)

    async def test_task_major_dispatch_prefix_fairness_and_priority(self):
        from tsarena.pod.eval_dispatch import EvalDispatcher, FullKRequestSource
        from tsarena.pod.run_pod import build_server_argv

        # 1) vLLM server gets --scheduling-policy priority when priority != none
        params = Params()
        self.assertNotIn("--scheduling-policy", build_server_argv("/base", 8100, params, priority_mode="none"))
        argv_p = build_server_argv("/base", 8100, params, priority_mode="task")
        self.assertEqual(argv_p[argv_p.index("--scheduling-policy") + 1], "priority")

        # 2) 9 players x 20 tasks x 2 samples = 360 requests on 8 fake GPU servers with per-GPU inflight cap
        players = ["base", "337", "914", "p3", "p4", "p5", "p6", "p7", "p8"]
        tasks = [(SimpleNamespace(task_id=f"t{i}"), 1000 + i) for i in range(20)]
        source = FullKRequestSource(tasks, samples_per_task=2)

        submissions = []
        inflight = {g: 0 for g in range(8)}
        max_inflight = {g: 0 for g in range(8)}
        per_gpu_count = {g: 0 for g in range(8)}

        async def fake_server_answer(req, gpu, priority=None):
            submissions.append((req.player, req.task_index, req.sample, priority, gpu))
            inflight[gpu] += 1
            max_inflight[gpu] = max(max_inflight[gpu], inflight[gpu])
            await asyncio.sleep(0.002)
            inflight[gpu] -= 1
            per_gpu_count[gpu] += 1
            return {"player": req.player, "task_id": req.task.task_id, "sample": req.sample, "correct": 1}

        disp = EvalDispatcher(
            [],
            source,
            fake_server_answer,
            target_inflight=16,
            expected_gpus=8,
            priority_mode="task",
            watchdog_s=1.0,
            log_interval_s=1.0,
        )
        # Register all 9 players before GPUs finish starting (simulating --reuse-train / --overlap none)
        for p in players:
            await disp.add_player(p)
        await disp.finish_players()

        run_task = asyncio.create_task(disp.run())
        # Bring all 8 GPUs online (staggered)
        for g in (0, 2, 4, 5, 7):
            await disp.add_gpu(g)
        await asyncio.sleep(0.005)
        for g in (1, 3, 6):
            await disp.add_gpu(g)
        stats = await run_task

        self.assertEqual(stats["completed"], len(players) * len(tasks) * 2)
        # Every GPU received requests and respected target_inflight cap
        for g in range(8):
            self.assertGreater(per_gpu_count[g], 0)
            self.assertLessEqual(max_inflight[g], 16)

        # Prefix fairness invariant: after ANY prefix of submissions, per-player submitted counts
        # (and distinct submitted task counts) differ by at most 1!
        counts = {p: 0 for p in players}
        tasks_seen = {p: set() for p in players}
        for idx, (p, ti, sa, prio, _g) in enumerate(submissions):
            # vLLM priority == task index for every request
            self.assertEqual(prio, ti)
            counts[p] += 1
            tasks_seen[p].add(ti)
            self.assertLessEqual(
                max(counts.values()) - min(counts.values()),
                1,
                f"unfair submission counts at prefix {idx + 1}: {counts}",
            )
            task_counts = [len(s) for s in tasks_seen.values()]
            self.assertLessEqual(
                max(task_counts) - min(task_counts),
                1,
                f"unfair task counts at prefix {idx + 1}: {task_counts}",
            )

        # Samples are interleaved within each task: first 9 are (task 0, s=0), next 9 are (task 0, s=1), next 9 are (task 1, s=0)
        self.assertTrue(all(ti == 0 and sa == 0 for _, ti, sa, _, _ in submissions[:9]))
        self.assertTrue(all(ti == 0 and sa == 1 for _, ti, sa, _, _ in submissions[9:18]))
        self.assertTrue(all(ti == 1 and sa == 0 for _, ti, sa, _, _ in submissions[18:27]))
