"""Pod only. Each trainer and server owns an isolated process group."""

import argparse
import asyncio
import json
import math
import os
import signal
import sys
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path

GPUS = range(8)


def log(msg):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def _tail_line(path, max_bytes=4096, max_chars=160):
    with suppress(OSError):
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            chunk = f.read().decode("utf-8", errors="replace")
        for line in reversed(chunk.splitlines()):
            s = line.strip()
            if s:
                return s[:max_chars]
    return ""


def _write_heartbeat(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


def make_job(path, base, params, seed):
    from sn120_v2.admission import check_batch
    from sn120_v2.gpu.batch import staged_rows, training_rows
    from tsarena.hparams import validate

    meta = read(path / "seat.json")
    raw = (path / "batch.json").read_bytes()
    batch = check_batch(raw, meta["hotkey"], params)
    if batch.sha256 != meta["batch_sha256"] or not validate(json.loads(raw), params, size=len(raw))[0]:
        raise ValueError("invalid staged input")
    recipe = params.recipe.for_miner(batch.train)
    if recipe.method != "grpo-lora" or recipe.dropout or recipe.kl:
        raise ValueError("unsupported training contract")
    job = {
        "base_dir": str(base),
        "base_hash": base.name,
        "dtype": params.dtype,
        "recipe": recipe.to_dict(),
        "seed": seed,
    }
    if batch.stages:
        job["stages"] = []
        for stage in batch.frozen_stages():
            r = recipe.for_miner(stage["train"])
            job["stages"].append({"recipe": r.to_dict(), "rows": staged_rows(stage, r)})
    else:
        job["rows"] = training_rows(batch.groups, recipe.group_size)
    return job, recipe


async def stop(proc):
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with suppress(TimeoutError):
        await asyncio.wait_for(proc.wait(), 4)
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


async def spawn(argv, env, log):
    with log.open("wb") as f:
        task = asyncio.create_task(
            asyncio.create_subprocess_exec(*argv, env=env, stdout=f, stderr=f, start_new_session=True)
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await stop(await task)
            raise


class Arena:
    def __init__(self, a):
        from sn120_v2.envs.math_grader import GradePool
        from tsarena.hparams import contract

        self.a = a
        reserve_dir = getattr(a, "reserve_dir", None)
        if reserve_dir is not None:
            os.environ["SN120_RESERVE_DIR"] = str(reserve_dir)
        swe_refs = getattr(a, "swe_refs", None)
        if swe_refs is not None:
            os.environ["SN120_SWE_REFS"] = str(swe_refs)
        else:
            os.environ.pop("SN120_SWE_REFS", None)

        self.params = contract(a.contract)
        self.full = a.overlap == "full"
        self.grade_workers = getattr(a, "grade_workers", 16)
        self.heartbeat_s = getattr(a, "heartbeat_s", 30.0)
        self.max_tokens = getattr(a, "max_tokens", None) or self.params.max_output_tokens
        self.phases = {}
        self.failed = {}
        self.servers = []
        self.queue = asyncio.Queue()
        self.tokens = Counter()
        self.gpu_tokens = Counter()
        self.longest = {}
        self.started_mono = time.monotonic()
        self.servers_ready = 0
        self.trained = []
        self.loras_loaded = []
        self.gen_done = Counter()
        self.gen_errors = Counter()
        self.grade_done = 0

        doc = read(a.tasks)
        self.seed = doc["train_seed"]
        self.tasks = []
        try:
            from sn120_v2.envs.mixed_grader import build_grader
            from sn120_v2.envs.registry import make_task
        except ModuleNotFoundError as exc:
            if exc.name not in ("sn120_v2.envs.registry", "sn120_v2.envs.mixed_grader"):
                raise
            from sn120_v2.envs.math_pool import Task as make_task

            def build_grader(factory):
                return factory()

        raw_tasks = doc["tasks"]
        tasks_limit = getattr(a, "tasks_limit", None)
        if tasks_limit is not None:
            raw_tasks = raw_tasks[:tasks_limit]
        for r in raw_tasks:
            self.tasks.append((make_task(r["task_id"], r["kind"], r["problem"], r["answer"]), r["seed"]))
        self.seats = sorted(p for p in a.batches.iterdir() if p.is_dir())
        if not 1 <= len(self.seats) <= 8:
            raise ValueError("expected 1-8 seats")
        self.grade_expected = (1 + len(self.seats)) * len(self.tasks)
        self.grader_factory = lambda: build_grader(
            lambda: GradePool(workers=self.grade_workers, timeout_s=60)
        )
        self.grader = None

    def _heartbeat_payload(self, status="running"):
        return {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "epoch_s": time.time(),
            "elapsed_s": round(time.monotonic() - self.started_mono, 1),
            "status": status,
            "servers_ready": self.servers_ready,
            "servers_total": len(GPUS),
            "trained": list(self.trained),
            "failed": dict(self.failed),
            "loras_loaded": list(self.loras_loaded),
            "gen_done": dict(self.gen_done),
            "gen_errors": dict(self.gen_errors),
            "gen_total": len(self.tasks),
            "grade_done": self.grade_done,
            "grade_expected": self.grade_expected,
        }

    async def _heartbeat_loop(self):
        hb_path = self.a.out / "heartbeat.json"
        while True:
            _write_heartbeat(hb_path, self._heartbeat_payload("running"))
            await asyncio.sleep(self.heartbeat_s)

    async def train(self, gpu, path):
        from sn120_v2.gpu.trainer import LoraTrainer, job_env
        from tsarena.timing import phase

        p = path.name
        d = self.a.out / "train" / p
        (d / "lora").mkdir(parents=True)
        t0 = time.monotonic()
        log(f"train start gpu={gpu} seat={p}")
        with phase(self.phases, "train/" + p):
            try:
                async with asyncio.timeout(self.a.train_cap_s):
                    job, recipe = await asyncio.to_thread(
                        make_job, path, self.a.base, self.params, self.seed
                    )
                    await asyncio.to_thread(lambda: (d / "job.json").write_text(json.dumps(job)))
                    env = job_env([gpu], self.a.out)
                    if self.full:
                        env["TS_TRAIN_SHARE"] = str(self.a.train_frac or 0.95 - self.a.mem_frac)
                    proc = await spawn([sys.executable, __file__, "train", str(d)], env, d / "log")
                    try:
                        while True:
                            try:
                                rc = await asyncio.wait_for(proc.wait(), 30)
                                break
                            except TimeoutError:
                                tail = _tail_line(d / "log")
                                elapsed = time.monotonic() - t0
                                suffix = f" last={tail!r}" if tail else ""
                                log(f"train progress gpu={gpu} seat={p} elapsed={elapsed:.0f}s{suffix}")
                        if rc:
                            raise RuntimeError("training process failed")
                    finally:
                        await stop(proc)
                    report = LoraTrainer._check(read(d / "report.json"), recipe)
                    if not math.isfinite(report["step_norm"]):
                        raise ValueError("nonfinite norm")
                    self.trained.append(p)
                    log(
                        f"train done gpu={gpu} seat={p} elapsed={time.monotonic() - t0:.1f}s "
                        f"step_norm={report['step_norm']:.4f}"
                    )
                    return p
            except Exception as exc:  # noqa: BLE001 - isolate individual job or rollout failures
                self.failed[p] = type(exc).__name__
                self.grade_expected = max(0, self.grade_expected - len(self.tasks))
                log(
                    f"train failed gpu={gpu} seat={p} elapsed={time.monotonic() - t0:.1f}s "
                    f"reason={self.failed[p]}"
                )
                if not (d / "report.json").exists():
                    (d / "report.json").write_text(
                        json.dumps({"status": "failed", "reason": self.failed[p]})
                    )
            finally:
                (d / "job.json").unlink(missing_ok=True)

    async def server(self, gpu):
        import aiohttp
        from sn120_v2.gpu.evaluator import server_argv, server_env

        port = 8100 + gpu
        t0 = time.monotonic()
        log(f"server start gpu={gpu} port={port}")
        argv = server_argv(
            str(self.a.base), port, self.params, max_loras=9, model_name="base", merged=False
        )
        argv[argv.index("--max-lora-rank") + 1] = "64"
        if self.full:
            argv += ["--gpu-memory-utilization", str(self.a.mem_frac)]
        proc = await spawn(argv, server_env(gpu, self.a.out), self.a.out / f"server-{gpu}.log")
        self.servers.append(proc)
        async with asyncio.timeout(1200):
            while proc.returncode is None:
                try:
                    async with self.http.get(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if r.status == 200:
                            self.servers_ready += 1
                            log(
                                f"server ready gpu={gpu} port={port} "
                                f"ready={self.servers_ready}/{len(GPUS)} "
                                f"elapsed={time.monotonic() - t0:.1f}s"
                            )
                            return
                except (aiohttp.ClientError, TimeoutError):
                    pass
                await asyncio.sleep(1)
        raise RuntimeError(f"server {gpu} exited")

    async def load(self, p):
        from tsarena.timing import end, start

        t0 = time.monotonic()
        log(f"lora load start seat={p}")
        start(self.phases, "load")

        async def one(g):
            body = {"lora_name": p, "lora_path": str(self.a.out / "train" / p / "lora")}
            async with self.http.post(
                f"http://127.0.0.1:{8100 + g}/v1/load_lora_adapter", json=body, timeout=300
            ) as r:
                r.raise_for_status()

        try:
            replies = await asyncio.gather(*(one(g) for g in GPUS), return_exceptions=True)
            for reply in replies:
                if isinstance(reply, Exception):
                    raise reply
        except Exception as exc:  # noqa: BLE001 - isolate individual job or rollout failures
            self.failed[p] = "load " + type(exc).__name__
            self.grade_expected = max(0, self.grade_expected - len(self.tasks))
            log(
                f"lora load failed seat={p} elapsed={time.monotonic() - t0:.1f}s "
                f"reason={self.failed[p]}"
            )
            return None
        finally:
            end(self.phases, "load")
        self.loras_loaded.append(p)
        log(f"lora loaded seat={p} gpus={len(GPUS)} elapsed={time.monotonic() - t0:.1f}s")
        return p

    async def answer(self, p, i, task, seed):
        from sn120_v2.gpu.evaluator import chat_body, read_reply
        from tsarena.timing import end, start

        g = i % 8
        row = {
            "task_id": task.task_id,
            "kind": task.slice,
            "gpu": g,
            "player": p,
            "correct": None,
            "finish_reason": None,
            "output_tokens": 0,
            "error": None,
        }
        start(self.phases, f"gpu/{g}")
        t = time.monotonic()
        text = None
        try:
            body = chat_body(p, task.messages(), seed, self.params)
            if getattr(self.a, "max_tokens", None) is not None:
                body["max_tokens"] = self.a.max_tokens
            async with self.http.post(
                f"http://127.0.0.1:{8100 + g}/v1/chat/completions", json=body
            ) as r:
                r.raise_for_status()
                doc = await r.json()
            if doc["choices"][0]["finish_reason"] == "length":
                text, capped = "", True
            else:
                text, capped = read_reply(doc)
            row.update(
                finish_reason="length" if capped else "stop",
                output_tokens=doc["usage"]["completion_tokens"],
            )
            if capped:
                row["correct"] = 0
        except Exception as exc:  # noqa: BLE001 - isolate individual job or rollout failures
            row["error"] = type(exc).__name__
        row["latency_s"] = time.monotonic() - t
        end(self.phases, f"gpu/{g}")
        self.tokens[p] += row["output_tokens"]
        self.gpu_tokens[g] += row["output_tokens"]
        self.gen_done[p] += 1
        if row["error"]:
            self.gen_errors[p] += 1
        total = len(self.tasks)
        step = max(1, min(64, total // 4))
        done = self.gen_done[p]
        if done % step == 0 or done == total:
            log(
                f"generate progress player={p} done={done}/{total} "
                f"errors={self.gen_errors[p]} tokens={self.tokens[p]}"
            )
        if row["latency_s"] > self.longest.get("latency_s", -1):
            self.longest = {
                k: row[k] for k in ("player", "task_id", "gpu", "latency_s", "output_tokens")
            }
        self.queue.put_nowait((row, task, text))

    async def generate(self, p):
        from tsarena.timing import end, start

        if p is None:
            return
        t0 = time.monotonic()
        log(f"generate start player={p} total={len(self.tasks)}")
        start(self.phases, "generate")
        await asyncio.gather(*(self.answer(p, i, t, s) for i, (t, s) in enumerate(self.tasks)))
        end(self.phases, "generate")
        log(
            f"generate done player={p} done={self.gen_done[p]}/{len(self.tasks)} "
            f"errors={self.gen_errors[p]} tokens={self.tokens[p]} "
            f"elapsed={time.monotonic() - t0:.1f}s"
        )

    async def grade(self):
        from tsarena.timing import phase

        t0 = time.monotonic()
        item = await self.queue.get()
        log(f"grade start workers={self.grade_workers} expected={self.grade_expected}")
        with phase(self.phases, "grade"), (self.a.out / "outcomes.jsonl").open("w") as f:
            init = asyncio.create_task(asyncio.to_thread(self.grader_factory))
            try:
                self.grader = await asyncio.shield(init)
            except asyncio.CancelledError:
                self.grader = await init
                raise
            while item is not None:
                batch = [item]
                while len(batch) < 128 and not self.queue.empty():
                    item = self.queue.get_nowait()
                    if item is None:
                        break
                    batch.append(item)
                jobs = [
                    (task, text, False)
                    for row, task, text in batch
                    if not row["error"] and row["finish_reason"] == "stop"
                ]
                grades = iter(await asyncio.to_thread(self.grader.grade_many, jobs) if jobs else [])
                for row, _, _ in batch:
                    if not row["error"] and row["finish_reason"] == "stop":
                        grade = next(grades)
                        if grade.code == "E":
                            row["error"] = grade.rule
                        else:
                            row["correct"] = int(grade.reward)
                    f.write(json.dumps(row) + "\n")
                f.flush()
                self.grade_done += len(batch)
                log(f"grade progress done={self.grade_done}/{self.grade_expected}")
                if item is not None:
                    item = await self.queue.get()
        log(
            f"grade done total={self.grade_done}/{self.grade_expected} "
            f"elapsed={time.monotonic() - t0:.1f}s"
        )

    async def pipeline(self):
        from tsarena.timing import phase

        async def servers():
            with phase(self.phases, "servers"):
                async with asyncio.TaskGroup() as servers_group:
                    for g in GPUS:
                        servers_group.create_task(self.server(g))

        async with asyncio.TaskGroup() as group:
            ready = group.create_task(servers()) if self.full else None

            async def play(job=None):
                p = await job if job else "base"
                if p:
                    await ready
                    await self.generate(await self.load(p) if job else p)

            if self.full:
                group.create_task(self.grade())
                plays = [group.create_task(play())]
            with phase(self.phases, "train"):
                jobs = [group.create_task(self.train(g, path)) for g, path in enumerate(self.seats)]
                if self.full:
                    plays.extend(group.create_task(play(j)) for j in jobs)
                trained = await asyncio.gather(*jobs)
            if not self.full:
                await servers()
                loaded = await asyncio.gather(*(self.load(p) for p in trained if p))
                plays = [group.create_task(self.generate(p)) for p in ["base", *loaded]]
            await asyncio.gather(*plays)
            self.queue.put_nowait(None)
            if not self.full:
                await self.grade()

    async def run(self):
        import aiohttp

        loop = asyncio.get_running_loop()
        main = asyncio.current_task()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, main.cancel)
        log(
            f"arena start seats={len(self.seats)} tasks={len(self.tasks)} "
            f"overlap={self.a.overlap} max_tokens={self.max_tokens} base={self.a.base.name}"
        )
        hb_task = asyncio.create_task(self._heartbeat_loop())
        status = "done"
        try:
            connector = aiohttp.TCPConnector(limit=2048, limit_per_host=256)
            async with aiohttp.ClientSession(
                connector=connector, timeout=aiohttp.ClientTimeout(total=7200)
            ) as self.http:
                await self.pipeline()
        except BaseException:
            status = "error"
            raise
        finally:
            hb_task.cancel()
            with suppress(asyncio.CancelledError):
                await hb_task
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            await asyncio.gather(*(stop(p) for p in self.servers))
            if self.grader:
                await asyncio.to_thread(self.grader.close)
            throughput = {
                g: n / max(self.phases[f"gpu/{g}"]["seconds"], 1e-9)
                for g, n in self.gpu_tokens.items()
            }
            timings = {
                "phases": self.phases,
                "failed": self.failed,
                "tokens": self.tokens,
                "gpu_tokens_s": throughput,
                "longest": self.longest,
            }
            (self.a.out / "timings.json").write_text(json.dumps(timings, indent=2))
            _write_heartbeat(self.a.out / "heartbeat.json", self._heartbeat_payload(status))
            log(
                f"arena finish status={status} failed={len(self.failed)} "
                f"graded={self.grade_done}/{self.grade_expected} "
                f"elapsed={time.monotonic() - self.started_mono:.1f}s"
            )


def main():
    if sys.argv[1:2] == ["train"]:
        from sn120_v2.gpu import train_job

        if "TS_TRAIN_SHARE" in os.environ:
            train_job.torch_share = lambda _: float(os.environ["TS_TRAIN_SHARE"])
        train_job.main(Path(sys.argv[2]))
        return
    merge = sys.argv[1:2] == ["merge"]
    parser = argparse.ArgumentParser()
    for name in ("base", "master", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
    if merge:
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--lora", type=Path)
        source.add_argument("--merge-winner-from", type=Path)
    else:
        for name in ("batches", "tasks", "contract"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--overlap", choices=["none", "full"], default="none")
        parser.add_argument("--train-cap-s", type=float, default=900)
        parser.add_argument("--grade-workers", type=int, default=16)
        parser.add_argument("--mem-frac", type=float, default=0.4)
        parser.add_argument("--train-frac", type=float)
        parser.add_argument("--tasks-limit", type=int)
        parser.add_argument("--max-tokens", type=int)
        parser.add_argument("--reserve-dir", type=Path)
        parser.add_argument("--swe-refs", type=Path)
        parser.add_argument("--heartbeat-s", type=float, default=30.0)
    a = parser.parse_args(sys.argv[2:] if merge else None)
    paths = [str(a.code / "v2"), str(a.code / "tsarena")]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    if merge:
        from sn120_v2.gpu.merged import build_candidate_base

        lora = (
            a.lora or a.merge_winner_from.parent / "train" / read(a.merge_winner_from)["winner"] / "lora"
        )
        if a.out.exists():
            raise FileExistsError(a.out)
        t0 = time.monotonic()
        log(f"merge start lora={lora} out={a.out}")
        _write_heartbeat(
            a.out.parent / "heartbeat.json",
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "epoch_s": time.time(),
                "status": "merging",
                "lora": str(lora),
            },
        )
        result = build_candidate_base(
            a.master, a.base, lora, read(lora / "adapter_config.json")["r"], a.out
        )
        (a.out.parent / "merge.json").write_text(json.dumps({"base_hash": result.base_hash}))
        _write_heartbeat(
            a.out.parent / "heartbeat.json",
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "epoch_s": time.time(),
                "status": "merged",
                "base_hash": result.base_hash,
                "elapsed_s": round(time.monotonic() - t0, 1),
            },
        )
        log(f"merge done base_hash={result.base_hash} elapsed={time.monotonic() - t0:.1f}s")
    else:
        if not math.isfinite(a.train_cap_s) or a.train_cap_s <= 0:
            parser.error("invalid training cap")
        if not 0 < a.mem_frac < 0.95 or (
            a.train_frac is not None and not 0 < a.train_frac <= 0.95 - a.mem_frac + 1e-9
        ):
            parser.error("invalid training/server memory fractions")
        if a.tasks_limit is not None and a.tasks_limit < 1:
            parser.error("invalid tasks-limit")
        if a.max_tokens is not None and a.max_tokens < 1:
            parser.error("invalid max-tokens")
        if not math.isfinite(a.heartbeat_s) or a.heartbeat_s <= 0:
            parser.error("invalid heartbeat-s")
        a.out.mkdir(parents=True, exist_ok=True)
        asyncio.run(Arena(a).run())


if __name__ == "__main__":
    main()
