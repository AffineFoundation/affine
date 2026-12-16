"""Pod only. Each trainer and server owns an isolated process group."""

import argparse
import asyncio
import dataclasses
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
TRAIN_WRAP = Path(__file__).resolve().with_name("train_wrap.py")


def log(msg):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def _latest_progress(job_dir):
    from tsarena.pod.train_wrap import latest_progress_line

    return latest_progress_line(Path(job_dir) / "progress.jsonl")


def _write_heartbeat(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


def _apply_pack(job, recipe, pack_val):
    pack_val = int(pack_val)
    if pack_val not in (0, 1):
        raise ValueError(f"invalid pack value: {pack_val}")
    if pack_val:
        job["recipe"]["pack"] = 1
    else:
        job["recipe"].pop("pack", None)
    for stage in job.get("stages", ()):
        if pack_val:
            stage["recipe"]["pack"] = 1
        else:
            stage["recipe"].pop("pack", None)
    return dataclasses.replace(recipe, pack=pack_val) if hasattr(recipe, "pack") else recipe


def _limit_rows(rows, limit, length_penalty=0.0):
    if len(rows) <= limit:
        return rows
    if length_penalty > 0:
        # Keep whole prompt groups when length shaping is active.
        cut = 0
        i = 0
        while i < len(rows):
            j = i + 1
            while j < len(rows) and rows[j]["prompt"] == rows[i]["prompt"]:
                j += 1
            if j <= limit:
                cut = j
            else:
                break
            i = j
        if cut > 0:
            return rows[:cut]
    return rows[:limit]


def _apply_rows_limit(job, limit):
    if limit < 1:
        raise ValueError("rows-limit must be >= 1")
    if "stages" in job:
        remaining = limit
        kept = []
        for stage in job["stages"]:
            if remaining <= 0:
                break
            lp = float(stage["recipe"].get("length_penalty", 0.0))
            sliced = _limit_rows(stage["rows"], remaining, lp)
            if sliced:
                stage["rows"] = sliced
                kept.append(stage)
                remaining -= len(sliced)
        job["stages"] = kept
    elif "rows" in job:
        lp = float(job["recipe"].get("length_penalty", 0.0))
        job["rows"] = _limit_rows(job["rows"], limit, lp)


def make_job(path, base, params, seed, *, pack=None, rows_limit=None):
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
    if pack is not None:
        recipe = _apply_pack(job, recipe, pack)
    if rows_limit is not None:
        _apply_rows_limit(job, rows_limit)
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
        self.train_gpus_per_lora = int(getattr(a, "train_gpus_per_lora", 1))
        self.force_pack = bool(getattr(a, "force_pack", False))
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

    async def train(self, gpus, path):
        from sn120_v2.gpu.trainer import LoraTrainer, job_env
        from tsarena.timing import phase

        gpu_list = [gpus] if isinstance(gpus, int) else list(gpus)
        gpu_label = ",".join(str(g) for g in gpu_list)
        p = path.name
        d = self.a.out / "train" / p
        (d / "lora").mkdir(parents=True)
        t0 = time.monotonic()
        log(f"train start gpu={gpu_label} seat={p}")
        with phase(self.phases, "train/" + p):
            try:
                async with asyncio.timeout(self.a.train_cap_s):
                    pack = 1 if self.force_pack else None
                    job, recipe = await asyncio.to_thread(
                        make_job, path, self.a.base, self.params, self.seed, pack=pack
                    )
                    await asyncio.to_thread(lambda: (d / "job.json").write_text(json.dumps(job)))
                    env = job_env(gpu_list, self.a.out)
                    if self.full:
                        env["TSARENA_TRAIN_FRAC"] = str(self.a.train_frac or 0.95 - self.a.mem_frac)
                    proc = await spawn([sys.executable, str(TRAIN_WRAP), str(d)], env, d / "log")
                    try:
                        while True:
                            try:
                                rc = await asyncio.wait_for(proc.wait(), 30)
                                break
                            except TimeoutError:
                                prog = _latest_progress(d)
                                elapsed = time.monotonic() - t0
                                suffix = f" {prog}" if prog else ""
                                log(f"train progress gpu={gpu_label} seat={p} elapsed={elapsed:.0f}s{suffix}")
                        if rc:
                            raise RuntimeError("training process failed")
                    finally:
                        await stop(proc)
                    report = LoraTrainer._check(read(d / "report.json"), recipe)
                    if not math.isfinite(report["step_norm"]):
                        raise ValueError("nonfinite norm")
                    self.trained.append(p)
                    log(
                        f"train done gpu={gpu_label} seat={p} elapsed={time.monotonic() - t0:.1f}s "
                        f"step_norm={report['step_norm']:.4f}"
                    )
                    return p
            except Exception as exc:  # noqa: BLE001 - isolate individual job or rollout failures
                self.failed[p] = type(exc).__name__
                self.grade_expected = max(0, self.grade_expected - len(self.tasks))
                log(
                    f"train failed gpu={gpu_label} seat={p} elapsed={time.monotonic() - t0:.1f}s "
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
                n_per = getattr(self, "train_gpus_per_lora", 1)
                if n_per <= 1:
                    jobs = [group.create_task(self.train(g, path)) for g, path in enumerate(self.seats)]
                else:
                    gpu_slots = asyncio.Queue()
                    for k in range(len(GPUS) // n_per):
                        gpu_slots.put_nowait(list(range(k * n_per, (k + 1) * n_per)))

                    async def train_with_slot(path):
                        slot = await gpu_slots.get()
                        try:
                            return await self.train(slot, path)
                        finally:
                            gpu_slots.put_nowait(slot)

                    jobs = [group.create_task(train_with_slot(path)) for path in self.seats]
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
                "force_pack": self.force_pack,
                "train_gpus_per_lora": self.train_gpus_per_lora,
            }
            (self.a.out / "timings.json").write_text(json.dumps(timings, indent=2))
            _write_heartbeat(self.a.out / "heartbeat.json", self._heartbeat_payload(status))
            log(
                f"arena finish status={status} failed={len(self.failed)} "
                f"graded={self.grade_done}/{self.grade_expected} "
                f"elapsed={time.monotonic() - self.started_mono:.1f}s"
            )


def _parse_gpus(spec):
    parts = [s.strip() for s in str(spec).split(",") if s.strip()]
    if not parts:
        raise ValueError("empty --gpus")
    gpus = [int(p) for p in parts]
    if any(g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError(f"invalid --gpus: {spec!r}")
    return gpus


def _encode_rows(tokenizer, rows, recipe):
    """Tokenize rows using train_job.encode (or its identical pure-Python batch.py path when torch is absent)."""
    try:
        from sn120_v2.gpu.train_job import encode

        return encode(tokenizer, rows, recipe)
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    from sn120_v2.errors import InfraError
    from sn120_v2.gpu.batch import END_OF_TURN, fit_tokens, render_prompt_ids, shape

    eos = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if not isinstance(eos, int) or eos < 0 or eos == tokenizer.unk_token_id:
        raise InfraError(f"the tokenizer has no {END_OF_TURN} token")
    prompts = {}
    out, dropped = [], 0
    outputs = [tokenizer.encode(row["output"], add_special_tokens=False) for row in rows]
    advantage = shape(rows, outputs, recipe) if recipe.length_penalty > 0 else [row["advantage"] for row in rows]
    for row, output, row_advantage in zip(rows, outputs, advantage):
        if row["prompt"] not in prompts:
            prompts[row["prompt"]] = render_prompt_ids(tokenizer, row["prompt"])
        prompt_ids = prompts[row["prompt"]]
        tokens, capped, cut = fit_tokens(
            len(prompt_ids),
            output,
            eos,
            recipe.train_max_output_tokens,
            recipe.train_max_context_tokens,
        )
        if not tokens:
            dropped += 1
            continue
        rec = {
            "prompt_ids": prompt_ids,
            "tokens": tokens,
            "capped": capped,
            "truncated": cut,
            "advantage": row_advantage,
        }
        if "kind" in row:
            rec["kind"] = row["kind"]
        out.append(rec)
    return out, dropped


def inspect_batches(batches_dir, contract_path, base_dir, *, tokenizer=None):
    """CPU-only batch inspection: tokenize every seat with train_job's encode path and collect cost metrics."""
    from sn120_v2.params import Recipe
    from tsarena.hparams import contract

    params = contract(Path(contract_path))
    if tokenizer is None:
        import transformers

        tokenizer = transformers.AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)

    seats = sorted(p for p in Path(batches_dir).iterdir() if p.is_dir())
    summary = []
    for seat_dir in seats:
        raw_doc = read(seat_dir / "batch.json")
        version = str(raw_doc.get("version", "?"))
        job, recipe = make_job(seat_dir, Path(base_dir), params, seed=0)
        if "stages" in job:
            stages_count = len(job["stages"])
            total_rows = 0
            active_rows = 0
            total_tokens = 0
            active_tokens = 0
            forward_tokens = 0
            longest_tokens = 0
            mb_list = []
            steps_list = []
            for stage in job["stages"]:
                st_recipe = Recipe.from_dict(stage["recipe"])
                encoded, _ = _encode_rows(tokenizer, stage["rows"], st_recipe)
                active = [
                    r
                    for r in encoded
                    if (r.get("kind") == "sft" and st_recipe.sft_weight > 0)
                    or (r.get("kind", "grpo") == "grpo" and r["advantage"] != 0)
                ]
                lengths = [len(r["prompt_ids"]) + len(r["tokens"]) for r in encoded]
                total_rows += len(encoded)
                active_rows += len(active)
                total_tokens += sum(lengths)
                active_tokens += sum(len(r["prompt_ids"]) + len(r["tokens"]) for r in active)
                if lengths:
                    longest_tokens = max(longest_tokens, max(lengths))
                grpo_tok = sum(
                    len(r["prompt_ids"]) + len(r["tokens"]) for r in active if r.get("kind", "grpo") == "grpo"
                )
                sft_tok = sum(
                    len(r["prompt_ids"]) + len(r["tokens"]) for r in active if r.get("kind") == "sft"
                )
                forward_tokens += grpo_tok * (st_recipe.steps + 1) + sft_tok * st_recipe.steps
                mb_list.append(st_recipe.minibatches)
                steps_list.append(st_recipe.steps)
            minibatches = mb_list[0] if len(set(mb_list)) == 1 else mb_list
            steps = sum(steps_list)
        else:
            stages_count = 0
            encoded, _ = _encode_rows(tokenizer, job["rows"], recipe)
            active = [r for r in encoded if r["advantage"] != 0]
            lengths = [len(r["prompt_ids"]) + len(r["tokens"]) for r in encoded]
            total_rows = len(encoded)
            active_rows = len(active)
            total_tokens = sum(lengths)
            active_tokens = sum(len(r["prompt_ids"]) + len(r["tokens"]) for r in active)
            longest_tokens = max(lengths, default=0)
            minibatches = recipe.minibatches
            steps = recipe.steps
            forward_tokens = active_tokens * (recipe.steps + (1 if recipe.minibatches > 1 else 0))
        summary.append(
            {
                "seat": seat_dir.name,
                "version": version,
                "rows": total_rows,
                "active_rows": active_rows,
                "tokens": total_tokens,
                "active_tokens": active_tokens,
                "forward_tokens": forward_tokens,
                "longest_tokens": longest_tokens,
                "minibatches": minibatches,
                "steps": steps,
                "stages": stages_count,
            }
        )
    return summary


def format_batches_table(rows):
    headers = ("seat", "version", "rows", "active", "tokens", "longest", "minibatches", "steps", "stages")
    lines = [
        f"{headers[0]:<22} {headers[1]:<16} {headers[2]:>6} {headers[3]:>6} "
        f"{headers[4]:>10} {headers[5]:>8} {headers[6]:>11} {headers[7]:>5} {headers[8]:>6}"
    ]
    for r in rows:
        mb = ",".join(str(x) for x in r["minibatches"]) if isinstance(r["minibatches"], list) else str(r["minibatches"])
        lines.append(
            f"{r['seat']:<22} {r['version']:<16} {r['rows']:>6} {r['active_rows']:>6} "
            f"{r['tokens']:>10} {r['longest_tokens']:>8} {mb:>11} {r['steps']:>5} {r['stages']:>6}"
        )
    return "\n".join(lines)


async def run_bench_train(a):
    from sn120_v2.gpu.trainer import job_env
    from tsarena.hparams import contract
    from tsarena.pod.train_wrap import parse_progress_summary

    gpu_ids = _parse_gpus(a.gpus)
    gpu_label = ",".join(str(g) for g in gpu_ids)
    params = contract(a.contract)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lora").mkdir(parents=True, exist_ok=True)

    job, recipe = make_job(
        a.batch,
        a.base,
        params,
        a.seed,
        pack=a.pack,
        rows_limit=a.rows_limit,
    )
    (a.out / "job.json").write_text(json.dumps(job))
    env = job_env(gpu_ids, a.out)
    if a.train_frac is not None:
        env["TSARENA_TRAIN_FRAC"] = str(a.train_frac)

    t0 = time.monotonic()
    log(
        f"bench-train start seat={a.batch.name} gpus={gpu_label} "
        f"pack={getattr(recipe, 'pack', 0)} rows_limit={a.rows_limit}"
    )
    rc = -1
    try:
        async with asyncio.timeout(a.train_cap_s):
            proc = await spawn([sys.executable, str(TRAIN_WRAP), str(a.out)], env, a.out / "log")
            try:
                while True:
                    try:
                        rc = await asyncio.wait_for(proc.wait(), 30)
                        break
                    except TimeoutError:
                        prog = _latest_progress(a.out)
                        elapsed = time.monotonic() - t0
                        suffix = f" {prog}" if prog else ""
                        log(f"bench-train progress gpus={gpu_label} seat={a.batch.name} elapsed={elapsed:.0f}s{suffix}")
            finally:
                await stop(proc)
    finally:
        (a.out / "job.json").unlink(missing_ok=True)

    elapsed = time.monotonic() - t0
    report_path = a.out / "report.json"
    report = read(report_path) if report_path.exists() else {}
    prog_summary = parse_progress_summary(a.out / "progress.jsonl")
    bench = {
        "seat": a.batch.name,
        "gpus": gpu_ids,
        "pack": getattr(recipe, "pack", 0),
        "rows_limit": a.rows_limit,
        "exit_code": rc,
        "elapsed_s": round(elapsed, 3),
        "rows": report.get("rows", prog_summary["rows"]),
        "active_rows": prog_summary["active_rows"],
        "forward_tokens": report.get("forward_tokens", 0),
        "trained_tokens": report.get("tokens", 0),
        "phase_seconds": prog_summary["phase_seconds"],
        "phase_tokens_s": prog_summary["phase_tokens_s"],
        "peak_memory_bytes": prog_summary["peak_memory_bytes"],
        "peak_memory_gib": prog_summary["peak_memory_gib"],
        "report": report,
    }
    (a.out / "bench.json").write_text(json.dumps(bench, indent=2))
    log(
        f"bench-train done seat={a.batch.name} rc={rc} elapsed={elapsed:.1f}s "
        f"phases={bench['phase_seconds']} peak_mem={bench['peak_memory_gib']:.2f}GiB"
    )
    if rc != 0:
        raise RuntimeError(f"bench-train failed with exit code {rc}")
    return bench


def _build_arena_parser():
    parser = argparse.ArgumentParser()
    for name in ("base", "master", "out", "batches", "tasks", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
    parser.add_argument("--overlap", choices=["none", "full"], default="none")
    parser.add_argument("--train-cap-s", type=float, default=3600)
    parser.add_argument(
        "--train-gpus-per-lora",
        type=int,
        default=1,
        help="GPUs per LoRA training job (default 1). Values >1 use data-parallel replicas over "
        "CUDA_VISIBLE_DEVICES: same recipe, different gradient reduction order.",
    )
    parser.add_argument(
        "--force-pack",
        action="store_true",
        help="Force recipe pack=1 (packed micro-batches) for all training jobs in this arena run.",
    )
    parser.add_argument("--grade-workers", type=int, default=16)
    parser.add_argument("--mem-frac", type=float, default=0.4)
    parser.add_argument("--train-frac", type=float)
    parser.add_argument("--tasks-limit", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--reserve-dir", type=Path)
    parser.add_argument("--swe-refs", type=Path)
    parser.add_argument("--heartbeat-s", type=float, default=30.0)
    return parser


def _setup_code_path(code_dir):
    paths = [str(code_dir / "v2"), str(code_dir / "tsarena")]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        from tsarena.pod import train_wrap

        train_wrap.main(Path(sys.argv[2]))
        return
    if cmd == "bench-train":
        parser = argparse.ArgumentParser(prog="run_pod.py bench-train")
        for name in ("batch", "base", "contract", "out"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
        parser.add_argument("--gpus", required=True)
        parser.add_argument("--pack", type=int, choices=[0, 1])
        parser.add_argument("--rows-limit", type=int)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--train-cap-s", type=float, default=3600)
        parser.add_argument("--train-frac", type=float)
        a = parser.parse_args(sys.argv[2:])
        if a.rows_limit is not None and a.rows_limit < 1:
            parser.error("invalid --rows-limit")
        if not math.isfinite(a.train_cap_s) or a.train_cap_s <= 0:
            parser.error("invalid --train-cap-s")
        _setup_code_path(a.code)
        asyncio.run(run_bench_train(a))
        return
    if cmd == "bench-batches":
        parser = argparse.ArgumentParser(prog="run_pod.py bench-batches")
        for name in ("batches", "contract", "base"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
        a = parser.parse_args(sys.argv[2:])
        _setup_code_path(a.code)
        rows = inspect_batches(a.batches, a.contract, a.base)
        print(format_batches_table(rows))
        return
    if cmd == "merge":
        parser = argparse.ArgumentParser(prog="run_pod.py merge")
        for name in ("base", "master", "out"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--lora", type=Path)
        source.add_argument("--merge-winner-from", type=Path)
        a = parser.parse_args(sys.argv[2:])
        _setup_code_path(a.code)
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
        return

    parser = _build_arena_parser()
    a = parser.parse_args()
    _setup_code_path(a.code)
    if not math.isfinite(a.train_cap_s) or a.train_cap_s <= 0:
        parser.error("invalid training cap")
    if not 1 <= a.train_gpus_per_lora <= len(GPUS):
        parser.error("invalid --train-gpus-per-lora")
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
