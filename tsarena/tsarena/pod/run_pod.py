"""Pod only. Each trainer and server owns an isolated process group."""

import argparse
import asyncio
import dataclasses
import json
import math
import os
import resource
import shlex
import signal
import sys
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path

GPUS = range(8)
TRAIN_WRAP = Path(__file__).resolve().with_name("train_wrap.py")
DEFAULT_VLLM_CACHE_DIR = Path("/root/ts/cache")


def _probe_gpu_mem_gib():
    """Return minimum GPU total memory in GiB via nvidia-smi, or None if unavailable."""
    try:
        import subprocess

        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        if r.returncode != 0:
            return None
        vals = [float(line.strip()) / 1024.0 for line in r.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]
        return min(vals) if vals else None
    except Exception:
        return None


def default_max_num_seqs(params, *, gpu_mem_gib=None):
    """Auto-size --max-num-seqs from GPU KV capacity (e.g. 1024 on B300) instead of vLLM's 256."""
    mem = _probe_gpu_mem_gib() if gpu_mem_gib is None else gpu_mem_gib
    base = int(getattr(params, "max_num_seqs", 256) or 256)
    if mem is not None:
        if mem >= 180.0:
            return max(1024, base)
        if mem >= 120.0:
            return max(512, base)
    return base


MAX_RESIDENT_LORAS = 96


def discover_lora_dirs(lora_dirs_spec, players_subset=None):
    """Discover trained LoRA directories across one or more comma-separated run directories."""
    if not lora_dirs_spec:
        return {}
    dirs = [Path(s.strip()) for s in str(lora_dirs_spec).split(",") if s.strip()]
    found = {}
    for root in dirs:
        candidates = []
        if (root / "train").is_dir():
            candidates.extend(sorted(p for p in (root / "train").iterdir() if p.is_dir()))
        if root.is_dir():
            candidates.extend(sorted(p for p in root.iterdir() if p.is_dir() and p.name != "train"))
        for seat_dir in candidates:
            seat = seat_dir.name
            if seat in found or seat == "base":
                continue
            lora_dir = seat_dir / "lora"
            if not (lora_dir / "adapter_config.json").is_file():
                continue
            rep_path = seat_dir / "report.json"
            if rep_path.is_file():
                try:
                    if read(rep_path).get("status") != "ok":
                        continue
                except Exception:
                    continue
            found[seat] = lora_dir.resolve()
    if players_subset:
        wanted = [p.strip() for p in str(players_subset).split(",") if p.strip() and p.strip() != "base"]
        missing = [p for p in wanted if p not in found]
        if missing:
            raise ValueError(f"--players not found in --lora-dirs: {missing}")
        found = {p: found[p] for p in wanted}
    return found


def estimate_lora_memory(lora_paths, max_rank, n_loras):
    """Estimate resident GPU memory for loaded LoRAs and return summary dict."""
    total_bytes = 0
    counted = 0
    for lp in lora_paths.values():
        st = Path(lp) / "adapter_model.safetensors"
        if st.is_file():
            total_bytes += st.stat().st_size
            counted += 1
    if counted > 0:
        avg_bytes = total_bytes / counted
        est_total_bytes = int(avg_bytes * n_loras)
    else:
        # Rough fallback (~3.5 MiB per rank-16 LoRA in bf16 -> ~7 MiB fp32 safetensors)
        est_total_bytes = int(n_loras * max_rank * 450_000)
    # fp32 safetensors -> bf16 GPU weights (~0.5x) + vLLM LoRA table overhead (~1.5x) ~= 0.75x fp32 size
    est_vram_bytes = int(est_total_bytes * 0.75)
    return {
        "n_loras": int(n_loras),
        "max_rank": int(max_rank),
        "safetensors_mib": round(est_total_bytes / (1024**2), 2),
        "est_vram_gib": round(est_vram_bytes / (1024**3), 3),
    }


def compute_max_lora_rank(seats, params, lora_paths=None):
    """Max LoRA rank across seats and preloaded LoRAs, rounded up to 16 / 32 / 64."""
    max_r = getattr(params.recipe, "rank", 16)
    for seat_dir in seats:
        with suppress(Exception):
            doc = read(seat_dir / "batch.json")
            r = (doc.get("train") or {}).get("rank")
            if isinstance(r, int) and r > max_r:
                max_r = r
    for lp in (lora_paths or {}).values():
        with suppress(Exception):
            cfg = read(Path(lp) / "adapter_config.json")
            r = cfg.get("r")
            if isinstance(r, int) and r > max_r:
                max_r = r
    for bucket in (16, 32, 64):
        if max_r <= bucket:
            return bucket
    return 64


def build_server_argv(
    model_dir,
    port,
    params,
    *,
    model_name="base",
    merged=False,
    max_loras=9,
    max_lora_rank=64,
    max_cpu_loras=None,
    max_num_seqs=None,
    max_num_batched_tokens=16384,
    enable_prefix_caching=True,
    enable_chunked_prefill=True,
    kv_cache_dtype=None,
    enforce_eager=False,
    priority_mode="none",
    mem_frac=None,
    vllm_extra="",
    spec_config=None,
):
    from sn120_v2.gpu.evaluator import server_argv

    eff_params = params
    if merged:
        eff_params = dataclasses.replace(eff_params, eval_merged=True)
    if kv_cache_dtype is not None:
        eff_params = dataclasses.replace(eff_params, kv_cache_dtype=kv_cache_dtype)
    argv = server_argv(
        str(model_dir),
        port,
        eff_params,
        max_seqs=max_num_seqs,
        max_loras=None if merged else max_loras,
        model_name=model_name,
        merged=merged,
    )
    if not merged and "--max-lora-rank" in argv and max_lora_rank is not None:
        argv[argv.index("--max-lora-rank") + 1] = str(max_lora_rank)
    if not merged and max_cpu_loras is not None:
        if "--max-cpu-loras" in argv:
            argv[argv.index("--max-cpu-loras") + 1] = str(max_cpu_loras)
        else:
            argv += ["--max-cpu-loras", str(max_cpu_loras)]
    if not enable_prefix_caching and "--enable-prefix-caching" in argv:
        argv.remove("--enable-prefix-caching")
    if enable_chunked_prefill and "--enable-chunked-prefill" not in argv:
        argv.append("--enable-chunked-prefill")
    if enforce_eager and "--enforce-eager" not in argv:
        argv.append("--enforce-eager")
    if priority_mode != "none" and "--scheduling-policy" not in argv:
        argv += ["--scheduling-policy", "priority"]
    if mem_frac is not None:
        argv += ["--gpu-memory-utilization", str(mem_frac)]
    if max_num_batched_tokens is not None:
        argv += ["--max-num-batched-tokens", str(max_num_batched_tokens)]
    if spec_config is not None:
        spec_obj = json.loads(spec_config) if isinstance(spec_config, str) else spec_config
        if spec_obj:
            argv += ["--speculative-config", json.dumps(spec_obj, separators=(",", ":"))]
    if vllm_extra:
        argv += shlex.split(vllm_extra)
    return argv


def build_server_env(
    gpu,
    work_dir,
    cache_root=DEFAULT_VLLM_CACHE_DIR,
    *,
    king_spec=None,
    enable_lora: bool = True,
):
    from sn120_v2.gpu.evaluator import server_env
    from tsarena.pod.vllm_patches import moe_vllm_env

    env = server_env(gpu, work_dir)
    gpu_cache = Path(cache_root) / f"gpu{gpu}"
    for key, sub in (
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
    ):
        d = gpu_cache / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    if enable_lora:
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    env.update(moe_vllm_env(king_spec, enable_lora=enable_lora))
    return env


def build_train_env(gpu_ids, work_dir, cache_root=DEFAULT_VLLM_CACHE_DIR):
    from sn120_v2.gpu.trainer import job_env

    env = job_env(gpu_ids, work_dir)
    gpu_cache = Path(cache_root) / f"train-gpu{gpu_ids[0]}"
    for key, sub in (
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ):
        d = gpu_cache / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def round_robin_imbalance(lengths, n_gpus):
    """Return max/mean and max/min token load ratios for v2's descending round-robin group[i::n]."""
    if n_gpus <= 1 or not lengths:
        return {"max_over_mean": 1.0, "max_over_min": 1.0}
    desc = sorted(lengths, reverse=True)
    loads = [sum(desc[i::n_gpus]) for i in range(n_gpus)]
    mean = sum(loads) / n_gpus
    mx, mn = max(loads), min(loads)
    return {
        "max_over_mean": round(mx / mean, 4) if mean > 0 else 1.0,
        "max_over_min": round(mx / mn, 4) if mn > 0 else float("inf"),
    }


class PersistentTrainer:
    """One long-lived train_wrap.py worker process per training GPU slot."""

    def __init__(self, gpu_ids, env, log_path):
        self.gpu_ids = list(gpu_ids)
        self.gpu_label = ",".join(str(g) for g in self.gpu_ids)
        self.env = dict(env)
        self.log_path = Path(log_path)
        self.proc = None
        self._log_file = None

    async def _ensure_started(self):
        if self.proc is not None and self.proc.returncode is None:
            return
        await self.close()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("ab")
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(TRAIN_WRAP),
            "worker",
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._log_file,
            start_new_session=True,
        )

    async def run_job(self, job_dir, seat_name, t0):
        await self._ensure_started()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        req = json.dumps({"job_dir": str(job_dir)}) + "\n"
        self.proc.stdin.write(req.encode("utf-8"))
        await self.proc.stdin.drain()
        read_task = asyncio.create_task(self.proc.stdout.readline())
        try:
            while True:
                done, _ = await asyncio.wait({read_task}, timeout=30)
                if done:
                    line = read_task.result()
                    break
                prog = _latest_progress(job_dir)
                elapsed = time.monotonic() - t0
                suffix = f" {prog}" if prog else ""
                log(f"train progress gpu={self.gpu_label} seat={seat_name} elapsed={elapsed:.0f}s{suffix}")
        except BaseException:
            read_task.cancel()
            with suppress(asyncio.CancelledError):
                await read_task
            await self.close()
            raise
        if not line:
            await self.close()
            raise RuntimeError("persistent trainer worker exited unexpectedly")
        resp = json.loads(line.decode("utf-8", errors="replace"))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "persistent training job failed")
        return resp

    async def close(self):
        proc = self.proc
        self.proc = None
        if proc is not None:
            with suppress(Exception):
                if proc.stdin is not None and proc.returncode is None:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    await proc.stdin.drain()
                    proc.stdin.close()
            await stop(proc)
        if self._log_file is not None:
            with suppress(OSError):
                self._log_file.close()
            self._log_file = None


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


def _is_grader_timeout(grade) -> bool:
    return getattr(grade, "code", None) == "E" and "timeout" in str(getattr(grade, "rule", "") or "").lower()


def grade_jobs_with_timeout_retry(grader, jobs):
    """Run ``grader.grade_many(jobs)``, retrying any grader-timeout items once."""
    if not jobs:
        return []
    grades = list(grader.grade_many(jobs))
    retry_idxs = [i for i, g in enumerate(grades) if _is_grader_timeout(g)]
    if retry_idxs:
        retry_jobs = [jobs[i] for i in retry_idxs]
        retry_grades = list(grader.grade_many(retry_jobs))
        for i, rg in zip(retry_idxs, retry_grades):
            grades[i] = rg
    return grades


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
        self.serve_layout = getattr(a, "serve_layout", "multi")
        self.single_mode = getattr(a, "single_mode", "merged")
        self.sampler = getattr(a, "sampler", "full")
        self.priority_mode = getattr(a, "priority", "none") or "none"
        self.eval_time_limit_s = getattr(a, "eval_time_limit_s", None)
        self._eval_timed_out = False
        self._graded_hook = None
        self.duel_state = None
        self.vllm_extra = getattr(a, "vllm_extra", "") or ""
        max_num_seqs_opt = getattr(a, "max_num_seqs", None)
        self.max_num_seqs = (
            int(max_num_seqs_opt)
            if max_num_seqs_opt is not None
            else default_max_num_seqs(self.params)
        )
        self.max_num_batched_tokens = getattr(a, "max_num_batched_tokens", 16384)
        self.enable_prefix_caching = getattr(a, "enable_prefix_caching", True)
        self.enable_chunked_prefill = getattr(a, "enable_chunked_prefill", True)
        self.kv_cache_dtype = getattr(a, "kv_cache_dtype", None)
        self.enforce_eager = bool(getattr(a, "enforce_eager", False))
        from tsarena.pod.spec_bench import parse_spec_flag

        self.spec_config = parse_spec_flag(
            getattr(a, "spec_config", None),
            batch_schedule=getattr(a, "spec_batch_schedule", None),
            rejection_sample_method=getattr(a, "spec_rejection_method", None),
        )
        self.eval_inflight_per_gpu = getattr(a, "eval_inflight_per_gpu", None)
        self.eval_inflight_mult = float(getattr(a, "eval_inflight_mult", 2.0))
        self.util_sample_s = float(getattr(a, "util_sample_s", 2.0))
        self.max_loras_opt = getattr(a, "max_loras", None)
        self.max_lora_rank_opt = getattr(a, "max_lora_rank", None)
        self.vllm_cache_dir = Path(getattr(a, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR))
        self.dispatch_stats = {}
        self.request_source = None
        self.grade_workers = getattr(a, "grade_workers", 16)
        self.heartbeat_s = getattr(a, "heartbeat_s", 30.0)
        self.max_tokens = getattr(a, "max_tokens", None) or self.params.max_output_tokens
        self.samples_per_task = int(getattr(a, "samples_per_task", 1) or 1)
        self.temperature_override = getattr(a, "temperature", None)
        self.top_p_override = getattr(a, "top_p", None)
        self._eval_t0 = None
        self._util_sampler = None
        self._active_dispatcher = None
        train_gpus_spec = getattr(a, "train_gpus", None)
        eval_gpus_spec = getattr(a, "eval_gpus", None)
        self.train_gpus = _parse_gpus(train_gpus_spec) if train_gpus_spec else list(GPUS)
        self.eval_gpus = _parse_gpus(eval_gpus_spec) if eval_gpus_spec else list(GPUS)
        from tsarena.train_cap import (
            DEFAULT_EST_SCORE_TOK_S,
            DEFAULT_EST_TRAIN_TOK_S,
            DEFAULT_TRAIN_CAP_MIN,
            DEFAULT_TRAIN_OVERHEAD_S,
        )

        self.train_cap_min = float(getattr(a, "train_cap_min", DEFAULT_TRAIN_CAP_MIN))
        cap_s_override = getattr(a, "train_cap_s", None)
        self.train_cap_s = float(cap_s_override) if cap_s_override is not None else self.train_cap_min * 60.0
        self.est_score_tok_s = float(getattr(a, "est_score_tok_s", DEFAULT_EST_SCORE_TOK_S))
        self.est_train_tok_s = float(getattr(a, "est_train_tok_s", DEFAULT_EST_TRAIN_TOK_S))
        self.train_overhead_s = float(getattr(a, "train_overhead_s", DEFAULT_TRAIN_OVERHEAD_S))
        self.train_schedule = getattr(a, "train_schedule", "hybrid")
        self.dp_slack = float(getattr(a, "dp_slack", 1.20))
        self.dp_eff = float(getattr(a, "dp_eff", 0.85))
        self.train_plan = {}
        self.train_estimates = {}
        self.force_pack = bool(getattr(a, "force_pack", False))
        self.persistent_trainers = bool(getattr(a, "persistent_trainers", False))
        from tsarena.models import detect_king_model, get_king_model

        king_arg = getattr(a, "king_model", None)
        self.king_spec = get_king_model(king_arg) if king_arg else detect_king_model(getattr(a, "base", None))
        self.moe_lora_targets = getattr(a, "moe_lora_targets", "attn+experts")
        from tsarena.pod.fast import FastConfig

        self.fast_config = FastConfig.from_args(a)
        reuse = getattr(a, "reuse_train", None)
        self.reuse_train = Path(reuse) if reuse is not None else None
        self.reused_train = []
        self._train_workers = {}
        from tsarena.pod.gpu_lock import DEFAULT_GPU_WAIT_S, GpuLockPool

        self.gpu_wait_s = float(getattr(a, "gpu_wait_s", DEFAULT_GPU_WAIT_S))
        self.gpu_locks = GpuLockPool(wait_s=self.gpu_wait_s, log_fn=log)
        self.phases = {}
        self.failed = {}
        self.servers = []
        self.server_http = {}
        self.http = None
        self.queue = asyncio.Queue()
        self.tokens = Counter()
        self.gpu_tokens = Counter()
        self.gpu_timings = {}
        self.longest = {}
        self.train_order = []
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
        lora_dirs_spec = getattr(a, "lora_dirs", None)
        players_spec = getattr(a, "players", None)
        self.lora_paths = discover_lora_dirs(lora_dirs_spec, players_spec) if lora_dirs_spec else {}
        batches_dir = getattr(a, "batches", None)
        if batches_dir is not None and Path(batches_dir).is_dir():
            raw_seats = sorted(p for p in Path(batches_dir).iterdir() if p.is_dir())
            if players_spec and not lora_dirs_spec:
                wanted = {p.strip() for p in str(players_spec).split(",") if p.strip() and p.strip() != "base"}
                raw_seats = [p for p in raw_seats if p.name in wanted]
            self.seats = raw_seats
        elif self.lora_paths:
            self.seats = [Path(name) for name in self.lora_paths]
        else:
            raise ValueError("expected --batches or --lora-dirs")
        if len(self.seats) < 1:
            raise ValueError("expected at least 1 seat")
        self.num_boxes = int(getattr(a, "num_boxes", 1) or 1)
        self.box_index = int(getattr(a, "box_index", 0) or 0)
        if self.num_boxes < 1 or not (0 <= self.box_index < self.num_boxes):
            raise ValueError(f"invalid --box-index={self.box_index} --num-boxes={self.num_boxes}")
        self.box_name = f"box{self.box_index}"
        self.epoch_plan = None
        self.outcome_streamer = None
        epoch_plan_path = getattr(a, "epoch_plan", None)
        if epoch_plan_path is not None or self.num_boxes > 1:
            from tsarena.multibox import (
                EpochPlan,
                default_box_names,
                plan_epoch as build_epoch_plan,
                verify_stream_digest,
            )

            task_by_id = {str(getattr(t, "task_id", i)): (t, s) for i, (t, s) in enumerate(self.tasks)}
            if epoch_plan_path is not None:
                self.epoch_plan = EpochPlan.from_json(Path(epoch_plan_path).read_text(encoding="utf-8"))
                self.box_name, assigned = self.epoch_plan.shard_for_index(self.box_index, self.num_boxes)
                # Verify local tasks match the plan's deterministic stream digest.
                local_ordered = [tid for tid in self.epoch_plan.stream if tid in task_by_id]
                verify_stream_digest(self.epoch_plan, local_ordered)
                self.tasks = [task_by_id[tid] for tid in self.epoch_plan.stream]
            else:
                boxes = default_box_names(self.num_boxes)
                seat_names = [s.name for s in self.seats]
                self.epoch_plan = build_epoch_plan(
                    epoch=int(doc.get("epoch", 0)),
                    seed=str(self.seed),
                    parent_base_hash=str(doc.get("base_hash", "")),
                    boxes=boxes,
                    loras=seat_names,
                    pool=list(task_by_id),
                    n_tasks=len(task_by_id),
                )
                self.box_name, assigned = self.epoch_plan.shard_for_index(self.box_index, self.num_boxes)
                self.tasks = [task_by_id[tid] for tid in self.epoch_plan.stream if tid in task_by_id]
            assigned_set = set(assigned)
            self.seats = [s for s in self.seats if s.name in assigned_set]
            if self.lora_paths:
                self.lora_paths = {k: v for k, v in self.lora_paths.items() if k in assigned_set}
            log(
                f"multibox shard box={self.box_name} ({self.box_index}/{self.num_boxes}) "
                f"seats={len(self.seats)} stream_digest={self.epoch_plan.stream_digest[:12]}"
            )
        stream_dir = getattr(a, "outcome_stream_dir", None)
        if stream_dir is not None:
            from tsarena.multibox import LocalDirStore, OutcomeStreamer

            ep_id = self.epoch_plan.epoch if self.epoch_plan is not None else int(doc.get("epoch", 0))
            interval_s = float(getattr(a, "outcome_stream_interval_s", 30.0))
            self.outcome_streamer = OutcomeStreamer(
                LocalDirStore(Path(stream_dir)), ep_id, self.box_name, interval_s=interval_s
            )
        if len(self.seats) > MAX_RESIDENT_LORAS and self.max_loras_opt is None:
            raise ValueError(f"seat count {len(self.seats)} exceeds max resident LoRAs ({MAX_RESIDENT_LORAS})")
        min_loras = len(self.seats) + 1
        if self.max_loras_opt is not None:
            if self.serve_layout == "multi" and self.max_loras_opt < min_loras:
                raise ValueError(f"--max-loras ({self.max_loras_opt}) must be >= N+1 ({min_loras})")
            self.max_loras = self.max_loras_opt
        else:
            self.max_loras = min_loras
        self.max_lora_rank = (
            self.max_lora_rank_opt
            if self.max_lora_rank_opt is not None
            else compute_max_lora_rank(self.seats, self.params, self.lora_paths)
        )
        self.max_cpu_loras = None
        self.gpu_lora_plan = None
        self.player_gpus = None
        l_max_opt = getattr(a, "max_loras_per_gpu", None)
        if l_max_opt is None and self.king_spec.is_moe:
            l_max_opt = self.king_spec.default_max_loras_per_gpu
        if l_max_opt is not None and self.serve_layout == "multi":
            from tsarena.pod.eval_dispatch import assign_loras_to_gpus

            self.gpu_lora_plan = assign_loras_to_gpus(
                [s.name for s in self.seats],
                self.eval_gpus,
                l_max=int(l_max_opt),
                lora_rank=self.max_lora_rank,
            )
            self.player_gpus = self.gpu_lora_plan.player_gpus
            if self.max_loras_opt is None:
                self.max_loras = self.gpu_lora_plan.max_loras_per_gpu
            self.max_cpu_loras = self.gpu_lora_plan.max_cpu_loras_per_gpu
        hot_load_gate_opt = getattr(a, "hot_load_gate", None)
        self.hot_load_gate = bool(self.king_spec.is_moe) if hot_load_gate_opt is None else bool(hot_load_gate_opt)
        self.eval_policy_name = getattr(a, "eval_policy", "fixed_t") or "fixed_t"
        self.lora_memory = estimate_lora_memory(self.lora_paths, self.max_lora_rank, len(self.seats))
        gpu_gib = _probe_gpu_mem_gib()
        if gpu_gib is not None and self.lora_memory["est_vram_gib"] > gpu_gib * 0.35:
            log(
                f"WARNING lora memory high: n={len(self.seats)} est_vram={self.lora_memory['est_vram_gib']:.2f}GiB "
                f"gpu_mem={gpu_gib:.1f}GiB"
            )
        else:
            log(
                f"lora memory n={len(self.seats)} max_loras={self.max_loras} max_rank={self.max_lora_rank} "
                f"safetensors_mib={self.lora_memory['safetensors_mib']:.1f} "
                f"est_vram_gib={self.lora_memory['est_vram_gib']:.3f}"
            )
        eff_seqs = self.max_num_seqs or getattr(self.params, "max_num_seqs", 32)
        self.target_inflight = (
            self.eval_inflight_per_gpu
            if self.eval_inflight_per_gpu is not None
            else max(1, int(round(eff_seqs * self.eval_inflight_mult)))
        )
        self.grade_expected = (1 + len(self.seats)) * len(self.tasks) * self.samples_per_task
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
            "servers_total": len(getattr(self, "eval_gpus", GPUS)),
            "trained": list(self.trained),
            "failed": dict(self.failed),
            "loras_loaded": list(self.loras_loaded),
            "gen_done": dict(self.gen_done),
            "gen_errors": dict(self.gen_errors),
            "gen_total": len(self.tasks) * getattr(self, "samples_per_task", 1),
            "grade_done": self.grade_done,
            "grade_expected": self.grade_expected,
        }

    async def _heartbeat_loop(self):
        hb_path = self.a.out / "heartbeat.json"
        while True:
            _write_heartbeat(hb_path, self._heartbeat_payload("running"))
            await asyncio.sleep(self.heartbeat_s)

    def _get_train_worker(self, gpu_list, env):
        key = tuple(gpu_list)
        worker = self._train_workers.get(key)
        if worker is None:
            tag = "_".join(str(g) for g in gpu_list)
            worker = PersistentTrainer(gpu_list, env, self.a.out / "train" / f"worker-gpu{tag}.log")
            self._train_workers[key] = worker
        return worker

    def _try_reuse_train(self, seat_name, dest_dir):
        pre = getattr(self, "lora_paths", {}).get(seat_name)
        if pre is not None and Path(pre).is_dir():
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_lora = dest_dir / "lora"
            if not dest_lora.exists():
                os.symlink(Path(pre).resolve(), dest_lora)
            src_rep = Path(pre).parent / "report.json"
            if src_rep.is_file():
                (dest_dir / "report.json").write_bytes(src_rep.read_bytes())
            elif not (dest_dir / "report.json").exists():
                (dest_dir / "report.json").write_text(json.dumps({"status": "ok", "reused_from": str(pre)}))
            return True
        reuse_root = getattr(self, "reuse_train", None)
        if reuse_root is None:
            return False
        src = reuse_root / "train" / seat_name
        src_lora = src / "lora"
        src_report = src / "report.json"
        if not (src_lora.is_dir() and src_report.is_file()):
            return False
        try:
            rep = read(src_report)
        except Exception:
            return False
        if rep.get("status") != "ok":
            return False
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_lora = dest_dir / "lora"
        if not dest_lora.exists():
            os.symlink(src_lora.resolve(), dest_lora)
        (dest_dir / "report.json").write_bytes(src_report.read_bytes())
        return True

    async def train(self, gpus, path):
        from sn120_v2.gpu.trainer import LoraTrainer
        from tsarena.timing import phase

        gpu_list = [gpus] if isinstance(gpus, int) else list(gpus)
        gpu_label = ",".join(str(g) for g in gpu_list)
        p = path.name
        d = self.a.out / "train" / p
        if self._try_reuse_train(p, d):
            with phase(self.phases, "train/" + p):
                pass
            self.phases["train/" + p]["reused"] = True
            self.trained.append(p)
            self.reused_train.append(p)
            src_label = (
                self.lora_paths[p]
                if p in getattr(self, "lora_paths", {})
                else (self.reuse_train / "train" / p)
            )
            log(f"train reused seat={p} from={src_label}")
            return p
        (d / "lora").mkdir(parents=True)
        t0 = time.monotonic()
        log(f"train start gpu={gpu_label} seat={p}")
        with phase(self.phases, "train/" + p):
            try:
                if getattr(self, "gpu_locks", None) is not None:
                    await self.gpu_locks.acquire(gpu_list)
                cap_s = getattr(self, "train_cap_s", getattr(self.a, "train_cap_s", None) or 1200.0)
                async with asyncio.timeout(cap_s):
                    pack = 1 if self.force_pack else None
                    job, recipe = await asyncio.to_thread(
                        make_job, path, self.a.base, self.params, self.seed, pack=pack
                    )
                    await asyncio.to_thread(lambda: (d / "job.json").write_text(json.dumps(job)))
                    env = build_train_env(
                        gpu_list, self.a.out, getattr(self, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR)
                    )
                    if getattr(self, "fast_config", None) is not None and self.fast_config.is_enabled():
                        env.update(self.fast_config.to_env())
                    king_spec = getattr(self, "king_spec", None)
                    if king_spec is not None and king_spec.is_moe:
                        env["TSARENA_MOE_LORA_TARGETS"] = getattr(self, "moe_lora_targets", "attn+experts")
                        if king_spec.experts_implementation:
                            env["TSARENA_EXPERTS_IMPL"] = king_spec.experts_implementation
                        env["TSARENA_MOE_LORA_DTYPE"] = king_spec.default_lora_dtype
                    eval_set = set(getattr(self, "eval_gpus", GPUS))
                    shares_with_eval = bool(set(gpu_list) & eval_set)
                    if self.a.train_frac is not None:
                        env["TSARENA_TRAIN_FRAC"] = str(self.a.train_frac)
                    elif self.full and shares_with_eval:
                        env["TSARENA_TRAIN_FRAC"] = str(0.95 - self.a.mem_frac)
                    if getattr(self, "persistent_trainers", False):
                        worker = self._get_train_worker(gpu_list, env)
                        await worker.run_job(d, p, t0)
                    else:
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
            except TimeoutError:
                self.failed[p] = "timed_out"
                self.grade_expected = max(0, self.grade_expected - len(self.tasks))
                log(
                    f"train timed_out gpu={gpu_label} seat={p} elapsed={time.monotonic() - t0:.1f}s "
                    f"cap_s={getattr(self, 'train_cap_s', 0):.0f}s"
                )
                (d / "report.json").write_text(
                    json.dumps({"status": "timed_out", "reason": "timed_out", "ineligible": True})
                )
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

    def _gpu_timing(self, gpu, player=None):
        entry = self.gpu_timings.setdefault(
            gpu,
            {"player": player, "merge_s": 0.0, "server_start_s": 0.0, "generate_s": 0.0},
        )
        if player is not None and entry.get("player") is None:
            entry["player"] = player
        return entry

    async def merge_seat(self, gpu, p):
        from sn120_v2.gpu.merged import build_candidate_base
        from tsarena.timing import phase

        lora = self.a.out / "train" / p / "lora"
        merged_dir = self.a.out / "merged" / p
        t0 = time.monotonic()
        log(f"merge start gpu={gpu} seat={p} out={merged_dir}")
        with phase(self.phases, "merge/" + p):
            try:
                rank = read(lora / "adapter_config.json")["r"]
                await asyncio.to_thread(
                    build_candidate_base, self.a.master, self.a.base, lora, rank, merged_dir
                )
            except Exception as exc:  # noqa: BLE001 - isolate individual seat failures
                self.failed[p] = "merge " + type(exc).__name__
                self.grade_expected = max(0, self.grade_expected - len(self.tasks))
                log(
                    f"merge failed gpu={gpu} seat={p} elapsed={time.monotonic() - t0:.1f}s "
                    f"reason={self.failed[p]}"
                )
                return None
        elapsed = time.monotonic() - t0
        self._gpu_timing(gpu, p)["merge_s"] = round(elapsed, 3)
        log(f"merge done gpu={gpu} seat={p} elapsed={elapsed:.1f}s")
        return merged_dir

    def _http_for(self, gpu):
        return getattr(self, "server_http", {}).get(gpu, getattr(self, "http", None))

    async def server(
        self,
        gpu,
        *,
        model_dir=None,
        model_name="base",
        merged=False,
        max_loras=None,
        player=None,
        log_name=None,
    ):
        import aiohttp

        port = 8100 + gpu
        if getattr(self, "gpu_locks", None) is not None:
            await self.gpu_locks.acquire([gpu])
        t0 = time.monotonic()
        model_path = self.a.base if model_dir is None else model_dir
        eff_max_loras = getattr(self, "max_loras", 9) if max_loras is None else max_loras
        mode_tag = "merged" if merged else f"lora(max={eff_max_loras})"
        log(f"server start gpu={gpu} port={port} model={model_name} mode={mode_tag}")
        train_set = set(getattr(self, "train_gpus", GPUS))
        argv = build_server_argv(
            model_path,
            port,
            self.params,
            model_name=model_name,
            merged=merged,
            max_loras=eff_max_loras,
            max_lora_rank=getattr(self, "max_lora_rank", 64),
            max_cpu_loras=getattr(self, "max_cpu_loras", None),
            max_num_seqs=getattr(self, "max_num_seqs", None),
            max_num_batched_tokens=getattr(self, "max_num_batched_tokens", 16384),
            enable_prefix_caching=getattr(self, "enable_prefix_caching", True),
            enable_chunked_prefill=getattr(self, "enable_chunked_prefill", True),
            kv_cache_dtype=getattr(self, "kv_cache_dtype", None),
            enforce_eager=getattr(self, "enforce_eager", False),
            priority_mode=getattr(self, "priority_mode", "none"),
            mem_frac=self.a.mem_frac
            if (self.full and self.serve_layout == "multi" and gpu in train_set)
            else None,
            vllm_extra=getattr(self, "vllm_extra", ""),
            spec_config=getattr(self, "spec_config", None),
        )
        king_spec = getattr(self, "king_spec", None)
        if king_spec is not None and king_spec.is_moe and enable_lora:
            from tsarena.pod.vllm_patches import apply_vllm_moe_lora_patch

            apply_vllm_moe_lora_patch(allow_missing=True)
        env = build_server_env(
            gpu,
            self.a.out,
            getattr(self, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR),
            king_spec=king_spec,
            enable_lora=enable_lora,
        )
        log_file = self.a.out / (log_name or f"server-{gpu}.log")
        proc = await spawn(argv, env, log_file)
        self.servers.append(proc)
        async with asyncio.timeout(1200):
            while proc.returncode is None:
                try:
                    async with self._http_for(gpu).get(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if r.status == 200:
                            elapsed = time.monotonic() - t0
                            self.servers_ready += 1
                            entry = self._gpu_timing(gpu, player)
                            entry["server_start_s"] = round(entry["server_start_s"] + elapsed, 3)
                            log(
                                f"server ready gpu={gpu} port={port} model={model_name} "
                                f"ready={self.servers_ready}/{len(getattr(self, 'eval_gpus', GPUS))} "
                                f"server_start_s={elapsed:.1f}s"
                            )
                            return proc
                except (aiohttp.ClientError, TimeoutError):
                    pass
                await asyncio.sleep(1)
        raise RuntimeError(f"server {gpu} exited")

    async def load(self, p, *, gpus=None):
        from tsarena.timing import end, start

        if gpus is None:
            pg = getattr(self, "player_gpus", None)
            if pg is not None and p in pg:
                target_gpus = list(pg[p])
            else:
                target_gpus = list(getattr(self, "eval_gpus", GPUS))
        else:
            target_gpus = list(gpus)
        t0 = time.monotonic()
        log(f"lora load start seat={p} gpus={len(target_gpus)}")
        start(self.phases, "load")

        async def one(g):
            lora_dir = getattr(self, "lora_paths", {}).get(p, self.a.out / "train" / p / "lora")
            body = {"lora_name": p, "lora_path": str(lora_dir)}
            async with self._http_for(g).post(
                f"http://127.0.0.1:{8100 + g}/v1/load_lora_adapter", json=body, timeout=300
            ) as r:
                r.raise_for_status()

        try:
            replies = await asyncio.gather(*(one(g) for g in target_gpus), return_exceptions=True)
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
        log(f"lora loaded seat={p} gpus={len(target_gpus)} elapsed={time.monotonic() - t0:.1f}s")
        return p

    async def unload_lora(self, p, *, gpus=None):
        if p == "base" or (not getattr(self, "server_http", None) and getattr(self, "http", None) is None):
            return
        target_gpus = list(getattr(self, "eval_gpus", GPUS)) if gpus is None else list(gpus)

        async def one(g):
            body = {"lora_name": p}
            sess = self._http_for(g)
            if sess is None:
                return
            with suppress(Exception):
                async with sess.post(
                    f"http://127.0.0.1:{8100 + g}/v1/unload_lora_adapter", json=body, timeout=30
                ) as r:
                    await r.read()

        await asyncio.gather(*(one(g) for g in target_gpus), return_exceptions=True)
        log(f"lora unloaded seat={p} gpus={len(target_gpus)}")

    async def answer(self, p, i, task, seed, *, gpu=None, sample=0, priority=None):
        from sn120_v2.gpu.evaluator import chat_body, read_reply
        from tsarena.timing import end, start

        eval_gpus = getattr(self, "eval_gpus", list(GPUS))
        g = eval_gpus[i % len(eval_gpus)] if gpu is None else gpu
        eval_t0 = getattr(self, "_eval_t0", None)
        if eval_t0 is None:
            eval_t0 = self.started_mono
        t_submit_abs = time.monotonic()
        t_submit = round(t_submit_abs - eval_t0, 4)
        sampler = getattr(self, "_util_sampler", None)
        disp = getattr(self, "_active_dispatcher", None)
        srv_running = None
        if sampler is not None and g in sampler.latest_running:
            srv_running = sampler.latest_running[g]
        elif disp is not None:
            srv_running = disp._inflight.get(g)
        row = {
            "task_id": task.task_id,
            "kind": task.slice,
            "gpu": g,
            "player": p,
            "sample": int(sample),
            "seed": int(seed),
            "correct": None,
            "finish_reason": None,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "t_submit": t_submit,
            "t_first": None,
            "t_done": None,
            "server_running_at_submit": srv_running,
            "error": None,
        }
        if priority is not None:
            row["priority"] = int(priority)
        start(self.phases, f"gpu/{g}")
        t = t_submit_abs
        text = None
        try:
            body = chat_body(p, task.messages(), seed, self.params)
            if getattr(self.a, "max_tokens", None) is not None:
                body["max_tokens"] = self.a.max_tokens
            if getattr(self, "temperature_override", None) is not None:
                body["temperature"] = self.temperature_override
            if getattr(self, "top_p_override", None) is not None:
                body["top_p"] = self.top_p_override
            if priority is not None:
                body["priority"] = int(priority)
            async with self._http_for(g).post(
                f"http://127.0.0.1:{8100 + g}/v1/chat/completions", json=body
            ) as r:
                row["t_first"] = round(time.monotonic() - eval_t0, 4)
                r.raise_for_status()
                doc = await r.json()
            if doc["choices"][0]["finish_reason"] == "length":
                text, capped = "", True
            else:
                text, capped = read_reply(doc)
            usage = doc.get("usage") or {}
            row.update(
                finish_reason="length" if capped else "stop",
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            )
            if capped:
                row["correct"] = 0
        except asyncio.CancelledError:
            if not getattr(self, "_eval_timed_out", False):
                raise
            row["finish_reason"] = "censored"
            row["correct"] = None
            t_done_abs = time.monotonic()
            row["t_done"] = round(t_done_abs - eval_t0, 4)
            row["latency_s"] = t_done_abs - t
            end(self.phases, f"gpu/{g}")
            self.queue.put_nowait((row, task, None))
            return row
        except Exception as exc:  # noqa: BLE001 - isolate individual job or rollout failures
            row["error"] = type(exc).__name__
        t_done_abs = time.monotonic()
        row["t_done"] = round(t_done_abs - eval_t0, 4)
        row["latency_s"] = t_done_abs - t
        end(self.phases, f"gpu/{g}")
        self.tokens[p] += row["output_tokens"]
        self.gpu_tokens[g] += row["output_tokens"]
        self.gen_done[p] += 1
        if row["error"]:
            self.gen_errors[p] += 1
        total = len(self.tasks) * getattr(self, "samples_per_task", 1)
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
        return row

    async def generate(self, p, *, gpu=None, task_indices=None):
        from tsarena.timing import end, start

        if p is None:
            return
        items = (
            [(i, self.tasks[i][0], self.tasks[i][1]) for i in task_indices]
            if task_indices is not None
            else [(i, t, s) for i, (t, s) in enumerate(self.tasks)]
        )
        t0 = time.monotonic()
        gpu_tag = f" gpu={gpu}" if gpu is not None else ""
        log(f"generate start player={p}{gpu_tag} total={len(items)}")
        start(self.phases, "generate")
        await asyncio.gather(*(self.answer(p, i, t, s, gpu=gpu) for i, t, s in items))
        end(self.phases, "generate")
        elapsed = time.monotonic() - t0
        if gpu is not None:
            entry = self._gpu_timing(gpu, p)
            entry["generate_s"] = round(entry["generate_s"] + elapsed, 3)
        log(
            f"generate done player={p}{gpu_tag} done={self.gen_done[p]}/{len(self.tasks)} "
            f"errors={self.gen_errors[p]} tokens={self.tokens[p]} "
            f"elapsed={elapsed:.1f}s"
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
                grades = iter(
                    await asyncio.to_thread(grade_jobs_with_timeout_retry, self.grader, jobs)
                    if jobs
                    else []
                )
                for row, _, _ in batch:
                    if not row["error"] and row["finish_reason"] == "stop":
                        grade = next(grades)
                        if grade.code == "E":
                            row["error"] = grade.rule
                        else:
                            row["correct"] = int(grade.reward)
                    f.write(json.dumps(row) + "\n")
                    if getattr(self, "outcome_streamer", None) is not None and row.get("correct") is not None:
                        from tsarena.multibox import Outcome

                        self.outcome_streamer.append(
                            Outcome(
                                box=self.box_name,
                                player=str(row["player"]),
                                task=str(row["task_id"]),
                                correct=int(row["correct"]),
                            )
                        )
                    if getattr(self, "_graded_hook", None) is not None:
                        self._graded_hook(row)
                f.flush()
                self.grade_done += len(batch)
                log(f"grade progress done={self.grade_done}/{self.grade_expected}")
                if item is not None:
                    item = await self.queue.get()
        if getattr(self, "outcome_streamer", None) is not None:
            self.outcome_streamer.flush(force=True)
        log(
            f"grade done total={self.grade_done}/{self.grade_expected} "
            f"elapsed={time.monotonic() - t0:.1f}s"
        )

    async def pipeline_single(self):
        """One player per GPU: train -> (merge) -> serve -> generate all K tasks with no cross-GPU barrier."""
        from tsarena.timing import phase

        n_seats = len(self.seats)
        n_per = getattr(self, "train_gpus_per_lora", 1)
        single_mode = getattr(self, "single_mode", "merged")
        use_free_gpu_for_base = n_seats < len(GPUS)
        first_free_gpu = asyncio.get_running_loop().create_future() if (not use_free_gpu_for_base and single_mode == "merged") else None

        async def _stop_proc(proc):
            if proc is not None:
                await stop(proc)

        async def run_seat_on_gpu(gpu, path, trained_slot=None):
            p = await self.train(trained_slot if trained_slot is not None else gpu, path)
            proc = None
            server_started = False
            try:
                if p is not None:
                    if single_mode == "merged":
                        merged_dir = await self.merge_seat(gpu, p)
                        if merged_dir is not None:
                            proc = await self.server(
                                gpu,
                                model_dir=merged_dir,
                                model_name=p,
                                merged=True,
                                player=p,
                                log_name=f"server-{gpu}-{p}.log",
                            )
                            server_started = True
                            await self.generate(p, gpu=gpu)
                    else:
                        proc = await self.server(
                            gpu,
                            model_dir=self.a.base,
                            model_name="base",
                            merged=False,
                            max_loras=1,
                            player=p,
                            log_name=f"server-{gpu}-{p}.log",
                        )
                        server_started = True
                        loaded = await self.load(p, gpus=[gpu])
                        if loaded is not None:
                            await self.generate(loaded, gpu=gpu)

                # Base time-sharing in lora mode when all 8 GPUs hold seats:
                # reuse the already-running base+LoRA server on this GPU (zero restart)
                # for this GPU's 1/8 shard of base tasks.
                if not use_free_gpu_for_base and single_mode == "lora":
                    shard = [i for i in range(len(self.tasks)) if i % len(GPUS) == gpu]
                    if shard:
                        if not server_started:
                            proc = await self.server(
                                gpu,
                                model_dir=self.a.base,
                                model_name="base",
                                merged=True,
                                player="base",
                                log_name=f"server-{gpu}-base.log",
                            )
                            server_started = True
                        await self.generate("base", gpu=gpu, task_indices=shard)
            finally:
                await _stop_proc(proc)
                if first_free_gpu is not None and not first_free_gpu.done():
                    first_free_gpu.set_result(gpu)

        async def run_base_on_gpu(gpu):
            proc = await self.server(
                gpu,
                model_dir=self.a.base,
                model_name="base",
                merged=True,
                player="base",
                log_name=f"server-{gpu}-base.log",
            )
            try:
                await self.generate("base", gpu=gpu)
            finally:
                await _stop_proc(proc)

        async with asyncio.TaskGroup() as group:
            group.create_task(self.grade())
            tasks = []
            if n_per <= 1:
                for g, path in enumerate(self.seats):
                    tasks.append(group.create_task(run_seat_on_gpu(g, path)))
                if use_free_gpu_for_base:
                    tasks.append(group.create_task(run_base_on_gpu(n_seats)))
                elif first_free_gpu is not None:
                    async def run_base_after_first():
                        free_g = await first_free_gpu
                        await run_base_on_gpu(free_g)

                    tasks.append(group.create_task(run_base_after_first()))
            else:
                # Multi-GPU training slots: train all seats first, then serve 1 player per GPU.
                with phase(self.phases, "train"):
                    gpu_slots = asyncio.Queue()
                    for k in range(len(GPUS) // n_per):
                        gpu_slots.put_nowait(list(range(k * n_per, (k + 1) * n_per)))

                    async def train_with_slot(path):
                        slot = await gpu_slots.get()
                        try:
                            return await self.train(slot, path)
                        finally:
                            gpu_slots.put_nowait(slot)

                    trained_seats = await asyncio.gather(*(train_with_slot(path) for path in self.seats))

                async def serve_only(gpu, p):
                    proc = None
                    server_started = False
                    try:
                        if p is not None:
                            if single_mode == "merged":
                                merged_dir = await self.merge_seat(gpu, p)
                                if merged_dir is not None:
                                    proc = await self.server(
                                        gpu,
                                        model_dir=merged_dir,
                                        model_name=p,
                                        merged=True,
                                        player=p,
                                        log_name=f"server-{gpu}-{p}.log",
                                    )
                                    server_started = True
                                    await self.generate(p, gpu=gpu)
                            else:
                                proc = await self.server(
                                    gpu,
                                    model_dir=self.a.base,
                                    model_name="base",
                                    merged=False,
                                    max_loras=1,
                                    player=p,
                                    log_name=f"server-{gpu}-{p}.log",
                                )
                                server_started = True
                                loaded = await self.load(p, gpus=[gpu])
                                if loaded is not None:
                                    await self.generate(loaded, gpu=gpu)
                        if not use_free_gpu_for_base and single_mode == "lora":
                            shard = [i for i in range(len(self.tasks)) if i % len(GPUS) == gpu]
                            if shard:
                                if not server_started:
                                    proc = await self.server(
                                        gpu,
                                        model_dir=self.a.base,
                                        model_name="base",
                                        merged=True,
                                        player="base",
                                        log_name=f"server-{gpu}-base.log",
                                    )
                                    server_started = True
                                await self.generate("base", gpu=gpu, task_indices=shard)
                    finally:
                        await _stop_proc(proc)
                        if first_free_gpu is not None and not first_free_gpu.done():
                            first_free_gpu.set_result(gpu)

                for g, p in enumerate(trained_seats):
                    tasks.append(group.create_task(serve_only(g, p)))
                if use_free_gpu_for_base:
                    tasks.append(group.create_task(run_base_on_gpu(n_seats)))
                elif first_free_gpu is not None:
                    async def run_base_after_first():
                        free_g = await first_free_gpu
                        await run_base_on_gpu(free_g)

                    tasks.append(group.create_task(run_base_after_first()))

            await asyncio.gather(*tasks)
            self.queue.put_nowait(None)

    def _build_train_plan(self, train_gpus):
        """Build FLOPs-based schedule (parallel-lpt | serial-dp8 | hybrid) using budget.batch_flops."""
        from tsarena.pod.train_schedule import plan_train_schedule, seat_compute_size

        by_name = {p.name: p for p in self.seats}
        mode = getattr(self, "train_schedule", "hybrid")
        if hasattr(self, "params") and hasattr(self, "a") and getattr(self.a, "base", None) is not None:
            from tsarena.budget import load_model_spec

            tok = None
            with suppress(Exception):
                import transformers

                tok = transformers.AutoTokenizer.from_pretrained(str(self.a.base), local_files_only=True)
            model_spec = None
            with suppress(Exception):
                model_spec = load_model_spec(self.a.base)
            jobs = []
            for p in self.seats:
                try:
                    sz = seat_compute_size(
                        p, self.params, self.a.base, tokenizer=tok, model_spec=model_spec
                    )
                except Exception:
                    sz = {"flops": 0.0, "weighted_tokens": 0.0}
                jobs.append({"seat": p.name, "flops": sz["flops"], "weighted_tokens": sz["weighted_tokens"]})
            plan = plan_train_schedule(
                jobs,
                train_gpus,
                mode=mode,
                dp_slack=getattr(self, "dp_slack", 1.20),
                dp_eff=getattr(self, "dp_eff", 0.85),
                overhead_s=getattr(self, "train_overhead_s", 70.0),
            )
            self.train_plan = plan
            self.train_order = [e["seat"] for e in plan["seats"]]
            log(
                f"train plan mode={plan['mode']} makespan_est={plan['makespan_est_s']:.1f}s: "
                + ", ".join(
                    f"{e['seat']}(k={e['n_gpus']},pred={e['predicted']:.0f}s)" for e in plan["seats"]
                )
            )
            return [(by_name[e["seat"]], e) for e in plan["seats"]]
        self.train_order = [p.name for p in self.seats]
        entries = [
            {
                "seat": p.name,
                "flops": 0.0,
                "weighted_tokens": 0.0,
                "n_gpus": len(train_gpus) if mode == "serial-dp8" else 1,
                "gpus": [],
                "start": 0.0,
                "predicted": 0.0,
                "actual": None,
            }
            for p in self.seats
        ]
        self.train_plan = {"mode": mode, "makespan_est_s": 0.0, "total_flops": 0.0, "seats": entries}
        return [(p, e) for p, e in zip(self.seats, entries)]

    async def pipeline(self):
        if getattr(self, "serve_layout", "multi") == "single":
            return await self.pipeline_single()
        from tsarena.pod.eval_dispatch import (
            DuelDispatcherSource,
            EvalDispatcher,
            EvalUtilSampler,
            FullKRequestSource,
        )
        from tsarena.pod.train_schedule import finalize_train_plan_metrics
        from tsarena.timing import phase

        train_gpus = list(getattr(self, "train_gpus", GPUS))
        eval_gpus = list(getattr(self, "eval_gpus", GPUS))
        eval_set = set(eval_gpus)
        use_legacy_generate = "generate" in self.__dict__

        async def servers(gpus_to_start):
            with phase(self.phases, "servers"):
                async with asyncio.TaskGroup() as servers_group:
                    for g in gpus_to_start:
                        servers_group.create_task(self.server(g))

        async def run_planned_pool(group, *, on_trained=None, on_gpu_done=None):
            planned = self._build_train_plan(train_gpus)
            free_gpus = set(train_gpus)
            cond = asyncio.Condition()
            next_idx = [0]
            total_jobs = len(planned)
            t_phase0 = time.monotonic()
            gpu_handed_off: set[int] = set()

            async def maybe_handoff_idle_gpus():
                if on_gpu_done is None:
                    return
                to_handoff = []
                async with cond:
                    if next_idx[0] >= total_jobs:
                        for g in sorted(free_gpus):
                            if g not in gpu_handed_off:
                                gpu_handed_off.add(g)
                                to_handoff.append(g)
                for g in to_handoff:
                    group.create_task(on_gpu_done(g))

            async def run_one(idx, path, entry):
                k = max(1, min(int(entry["n_gpus"]), len(train_gpus)))
                async with cond:
                    while next_idx[0] != idx or len(free_gpus) < k:
                        await cond.wait()
                    chosen = sorted(free_gpus)[:k]
                    for g in chosen:
                        free_gpus.remove(g)
                    next_idx[0] += 1
                    cond.notify_all()
                await maybe_handoff_idle_gpus()
                entry["gpus"] = chosen
                entry["start"] = round(time.monotonic() - t_phase0, 2)
                t0 = time.monotonic()
                res = None
                try:
                    arg = chosen[0] if len(chosen) == 1 else chosen
                    res = await self.train(arg, path)
                    return res
                finally:
                    entry["actual"] = round(time.monotonic() - t0, 2)
                    async with cond:
                        for g in chosen:
                            free_gpus.add(g)
                        cond.notify_all()
                    if res and on_trained is not None:
                        await on_trained(res)
                    await maybe_handoff_idle_gpus()

            t_start = time.monotonic()
            jobs = [group.create_task(run_one(i, path, entry)) for i, (path, entry) in enumerate(planned)]
            if total_jobs == 0:
                await maybe_handoff_idle_gpus()
            results = await asyncio.gather(*jobs)
            self.train_plan = finalize_train_plan_metrics(
                self.train_plan, len(train_gpus), time.monotonic() - t_start
            )
            return results

        if use_legacy_generate:
            async with asyncio.TaskGroup() as group:
                ready = group.create_task(servers(eval_gpus)) if self.full else None
                plays = []

                async def play_ready(p):
                    if p:
                        if ready is not None:
                            await ready
                        await self.generate(await self.load(p) if p != "base" else p)

                if self.full:
                    group.create_task(self.grade())
                    plays.append(group.create_task(play_ready("base")))

                async def _schedule_play(p):
                    plays.append(group.create_task(play_ready(p)))

                with phase(self.phases, "train"):
                    trained = await run_planned_pool(
                        group,
                        on_trained=_schedule_play if self.full else None,
                    )

                if not self.full:
                    await servers(eval_gpus)
                    loaded = await asyncio.gather(*(self.load(p) for p in trained if p))
                    plays = [group.create_task(self.generate(p)) for p in ["base", *loaded]]
                await asyncio.gather(*plays)
                self.queue.put_nowait(None)
                if not self.full:
                    await self.grade()
            return

        sampler_mode = getattr(self, "sampler", "full")
        eval_policy_name = getattr(self, "eval_policy_name", "fixed_t")
        stop_policy = None
        duel_source = None
        if getattr(self, "request_source", None) is not None:
            source = self.request_source
        elif sampler_mode == "duel":
            positions = {}
            for idx, sp in enumerate(self.seats):
                try:
                    positions[sp.name] = int(read(sp / "seat.json").get("position", idx))
                except Exception:
                    positions[sp.name] = idx
            unload_tasks: list[asyncio.Task] = []

            def _on_retire(retired):
                for p in retired:
                    if p != "base":
                        unload_tasks.append(
                            asyncio.create_task(self.unload_lora(p, gpus=sorted(ready_eval_gpus) or eval_gpus))
                        )

            duel_source = DuelDispatcherSource(self.tasks, positions=positions, on_retire=_on_retire)
            source = duel_source
            self._graded_hook = duel_source.record_outcome
        elif eval_policy_name and eval_policy_name != "fixed_t":
            from tsarena.policy import get_policy

            epol = get_policy(
                eval_policy_name,
                tasks=self.tasks,
                samples_per_task=getattr(self, "samples_per_task", 1),
                time_limit_s=getattr(self, "eval_time_limit_s", None),
            )
            source = epol.task_policy
            stop_policy = epol.stop_policy
        else:
            source = FullKRequestSource(
                self.tasks, samples_per_task=getattr(self, "samples_per_task", 1)
            )
        target_inflight = getattr(self, "target_inflight", 40)
        priority_mode = getattr(self, "priority_mode", "none")
        eval_time_limit_s = getattr(self, "eval_time_limit_s", None)

        async def _dispatch_answer(req, gpu, priority=None):
            if priority is None:
                return await self.answer(
                    req.player, req.task_index, req.task, req.seed, gpu=gpu, sample=req.sample
                )
            return await self.answer(
                req.player,
                req.task_index,
                req.task,
                req.seed,
                gpu=gpu,
                sample=req.sample,
                priority=priority,
            )
        def _mark_eval_timed_out():
            self._eval_timed_out = True

        dispatcher = EvalDispatcher(
            [],
            source,
            _dispatch_answer,
            target_inflight=target_inflight,
            expected_gpus=len(eval_gpus),
            expected_players=1 + len(self.seats),
            low_water=target_inflight * max(1, len(eval_gpus)),
            wave_size=target_inflight * max(1, len(eval_gpus)),
            priority_mode=priority_mode,
            time_limit_s=eval_time_limit_s,
            on_time_limit=_mark_eval_timed_out,
            player_gpus=getattr(self, "player_gpus", None),
            gate_until_players_ready=getattr(self, "hot_load_gate", False),
            stop_policy=stop_policy,
            watchdog_s=20.0,
            log_interval_s=30.0,
            log_fn=log,
        )
        self._active_dispatcher = dispatcher
        if duel_source is not None:
            duel_source.on_update = lambda retired: asyncio.create_task(dispatcher.notify_update(retired))
        util_sampler = None
        if hasattr(self, "a") and getattr(self.a, "out", None) is not None:
            util_sampler = EvalUtilSampler(
                self.a.out / "eval_util.jsonl",
                eval_gpus,
                http_session=None,
                interval_s=getattr(self, "util_sample_s", 2.0),
            )
            self._util_sampler = util_sampler

        sync_lock = asyncio.Lock()
        ready_eval_gpus: set[int] = set()
        trained_loras: list[str] = []
        loaded_on_gpu: dict[int, set[str]] = {g: set() for g in eval_gpus}
        enqueued_players: set[str] = set()
        sampler_started = [False]
        eval_server_tasks: list[asyncio.Task] = []

        async def ensure_gpu_serving(gpu):
            await self.server(gpu)
            if util_sampler is not None and not sampler_started[0]:
                sampler_started[0] = True
                util_sampler.start()
            while True:
                async with sync_lock:
                    missing = [p for p in trained_loras if p not in loaded_on_gpu[gpu]]
                    if not missing:
                        ready_eval_gpus.add(gpu)
                        break
                for p in missing:
                    ok = await self.load(p, gpus=[gpu])
                    async with sync_lock:
                        if ok is not None:
                            loaded_on_gpu[gpu].add(p)
            await dispatcher.add_gpu(gpu)

        async def on_lora_trained(p):
            async with sync_lock:
                trained_loras.append(p)
                targets = sorted(ready_eval_gpus)
            if targets:
                ok = await self.load(p, gpus=targets)
                if ok is None:
                    return
                async with sync_lock:
                    for g in targets:
                        loaded_on_gpu[g].add(p)
            async with sync_lock:
                if p not in enqueued_players:
                    enqueued_players.add(p)
                    await dispatcher.add_player(p)

        async def on_train_gpu_idle(gpu):
            if not self.full and gpu in eval_set:
                await ensure_gpu_serving(gpu)

        async with asyncio.TaskGroup() as group:
            group.create_task(self.grade())
            self._eval_t0 = time.monotonic()
            await dispatcher.add_player("base")
            enqueued_players.add("base")
            soft_fd, hard_fd = resource.getrlimit(resource.RLIMIT_NOFILE)
            log(
                f"eval start gpus={eval_gpus} target_inflight_per_gpu={target_inflight} "
                f"max_num_seqs={getattr(self, 'max_num_seqs', None)} sampler={sampler_mode} "
                f"nofile={soft_fd}/{hard_fd}"
            )
            eval_task = group.create_task(dispatcher.run())

            immediate_eval = list(eval_gpus) if self.full else [g for g in eval_gpus if g not in set(train_gpus)]
            for g in immediate_eval:
                eval_server_tasks.append(group.create_task(ensure_gpu_serving(g)))

            with phase(self.phases, "train"):
                await run_planned_pool(
                    group,
                    on_trained=on_lora_trained,
                    on_gpu_done=on_train_gpu_idle,
                )

            if eval_server_tasks:
                await asyncio.gather(*eval_server_tasks)
            await dispatcher.finish_players()
            try:
                with phase(self.phases, "generate"):
                    self.dispatch_stats = await eval_task
            finally:
                if duel_source is not None:
                    self.duel_state = duel_source.state()
                    self._graded_hook = None
                if util_sampler is not None:
                    await util_sampler.stop()
            self.queue.put_nowait(None)

    async def run(self):
        import aiohttp

        soft_fd, hard_fd = _raise_nofile()
        loop = asyncio.get_running_loop()
        main = asyncio.current_task()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, main.cancel)
        log(
            f"arena start seats={len(self.seats)} tasks={len(self.tasks)} "
            f"overlap={self.a.overlap} serve_layout={self.serve_layout} "
            f"single_mode={self.single_mode if self.serve_layout == 'single' else '-'} "
            f"max_tokens={self.max_tokens} max_num_seqs={self.max_num_seqs} "
            f"target_inflight_per_gpu={self.target_inflight} nofile={soft_fd}/{hard_fd} "
            f"base={self.a.base.name}"
        )
        hb_task = asyncio.create_task(self._heartbeat_loop())
        status = "done"
        conn_limit = max(32, int(self.target_inflight) + 16)
        timeout = aiohttp.ClientTimeout(total=7200)
        self.server_http = {
            g: aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=conn_limit, limit_per_host=conn_limit),
                timeout=timeout,
            )
            for g in set(self.eval_gpus) | set(GPUS)
        }
        self.http = next(iter(self.server_http.values()))
        try:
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
            await asyncio.gather(*(s.close() for s in self.server_http.values()), return_exceptions=True)
            self.server_http.clear()
            self.http = None
            await asyncio.gather(*(w.close() for w in self._train_workers.values()))
            await asyncio.gather(*(stop(p) for p in self.servers))
            if getattr(self, "gpu_locks", None) is not None:
                self.gpu_locks.release_all()
            if self.grader:
                await asyncio.to_thread(self.grader.close)
            throughput = {
                g: n / max(self.phases[f"gpu/{g}"]["seconds"], 1e-9)
                for g, n in self.gpu_tokens.items()
            }
            per_gpu = {}
            for g in sorted(set(self.gpu_timings) | set(self.gpu_tokens)):
                entry = dict(
                    self.gpu_timings.get(
                        g,
                        {"player": None, "merge_s": 0.0, "server_start_s": 0.0, "generate_s": 0.0},
                    )
                )
                toks = int(self.gpu_tokens.get(g, 0))
                gen_s = float(entry.get("generate_s") or 0.0)
                if not gen_s and f"gpu/{g}" in self.phases:
                    gen_s = round(float(self.phases[f"gpu/{g}"]["seconds"]), 3)
                    entry["generate_s"] = gen_s
                entry["tokens"] = toks
                entry["tokens_s"] = round(toks / gen_s, 1) if gen_s > 0 else 0.0
                per_gpu[str(g)] = entry
            from tsarena.pod.eval_dispatch import paired_complete_crown, summarize_eval_util

            eval_util = summarize_eval_util(
                self.a.out / "eval_util.jsonl",
                interval_s=getattr(self, "util_sample_s", 2.0),
                tail_s=self.dispatch_stats.get("tail_s", 0.0),
                gpu_tokens=self.gpu_tokens,
                eval_elapsed_s=self.dispatch_stats.get("elapsed_s", 0.0),
            )
            crown_doc = None
            outcomes_path = self.a.out / "outcomes.jsonl"
            if outcomes_path.is_file():
                try:
                    out_rows = [
                        json.loads(line)
                        for line in outcomes_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    active_players = ["base", *(p.name for p in self.seats if p.name not in self.failed)]
                    positions = {}
                    for idx, sp in enumerate(self.seats):
                        if sp.name in self.failed:
                            continue
                        try:
                            positions[sp.name] = int(read(sp / "seat.json").get("position", idx))
                        except Exception:
                            positions[sp.name] = idx
                    crown_doc = paired_complete_crown(out_rows, active_players, positions=positions)
                    (self.a.out / "crown.json").write_text(json.dumps(crown_doc, indent=2))
                    log(
                        f"crown winner={crown_doc['winner']} completed={crown_doc['completed_rows']} "
                        f"censored={crown_doc['censored_rows']} "
                        f"paired_complete_units={crown_doc['paired_complete_units']} "
                        f"paired_complete_tasks={crown_doc['paired_complete_tasks']}"
                    )
                except Exception as exc:  # noqa: BLE001 - never fail cleanup on crown write
                    log(f"WARNING crown computation failed: {type(exc).__name__}: {exc}")
            timings = {
                "serve_layout": self.serve_layout,
                "single_mode": self.single_mode if self.serve_layout == "single" else None,
                "sampler": getattr(self, "sampler", "full"),
                "priority": getattr(self, "priority_mode", "none"),
                "eval_time_limit_s": getattr(self, "eval_time_limit_s", None),
                "crown": {
                    k: crown_doc[k]
                    for k in (
                        "winner",
                        "total_rows",
                        "completed_rows",
                        "censored_rows",
                        "paired_complete_units",
                        "paired_complete_tasks",
                    )
                }
                if crown_doc is not None
                else None,
                "sampling_overrides": {
                    "samples_per_task": self.samples_per_task,
                    "temperature": self.temperature_override,
                    "top_p": self.top_p_override,
                    "max_tokens": self.max_tokens,
                },
                "duel_state": getattr(self, "duel_state", None),
                "phases": self.phases,
                "failed": self.failed,
                "tokens": self.tokens,
                "gpu_tokens_s": throughput,
                "per_gpu": per_gpu,
                "eval_dispatch": self.dispatch_stats,
                "eval_util": eval_util,
                "longest": self.longest,
                "force_pack": self.force_pack,
                "persistent_trainers": self.persistent_trainers,
                "reused_train": list(self.reused_train),
                "train_gpus": self.train_gpus,
                "eval_gpus": self.eval_gpus,
                "train_cap_min": self.train_cap_min,
                "max_loras": self.max_loras,
                "max_lora_rank": self.max_lora_rank,
                "lora_memory": getattr(self, "lora_memory", None),
                "train_order": list(self.train_order),
                "train_plan": self.train_plan,
                "train_estimates": self.train_estimates,
                "fast_config": self.fast_config.to_dict() if getattr(self, "fast_config", None) else None,
                "spec_config": getattr(self, "spec_config", None),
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


def resolve_gpus_per_lora(spec, n_seats, n_train_gpus):
    """Resolve --train-gpus-per-lora (positive int or 'auto') against seat count and train GPU pool."""
    if n_train_gpus < 1:
        raise ValueError("train GPU pool must be non-empty")
    s = str(spec).strip().lower()
    if s == "auto":
        if n_seats >= n_train_gpus:
            return 1
        return max(1, n_train_gpus // max(1, n_seats))
    val = int(s)
    if not 1 <= val <= n_train_gpus:
        raise ValueError(f"--train-gpus-per-lora ({val}) must be in 1..{n_train_gpus}")
    return val


def _seat_metrics(seat_dir, params, base_dir, tokenizer):
    from sn120_v2.params import Recipe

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
    return {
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


def _fallback_seat_cost(seat_dir, params):
    """Lightweight character-based cost estimate if tokenizer files are unavailable."""
    try:
        job, recipe = make_job(seat_dir, Path("model"), params, seed=0)
    except Exception:
        return (seat_dir / "batch.json").stat().st_size if (seat_dir / "batch.json").exists() else 0
    if "stages" in job:
        cost = 0
        for st in job["stages"]:
            steps = int(st["recipe"].get("steps", 1))
            for r in st["rows"]:
                if r.get("kind") == "sft" or r.get("advantage", 0) != 0:
                    cost += (len(r["prompt"]) + len(r["output"])) * (steps + 1)
        return cost
    steps = recipe.steps + (1 if recipe.minibatches > 1 else 0)
    return sum((len(r["prompt"]) + len(r["output"])) * steps for r in job["rows"] if r["advantage"] != 0)


def schedule_seats_lpt(seats, params, base_dir, *, tokenizer=None):
    """Order seats longest-processing-time-first by predicted forward_tokens (bench-batches logic)."""
    tok = tokenizer
    if tok is None and base_dir is not None:
        with suppress(Exception):
            import transformers

            tok = transformers.AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    scored = []
    for seat_dir in seats:
        if tok is not None:
            try:
                cost = int(_seat_metrics(seat_dir, params, base_dir, tok)["forward_tokens"])
            except Exception:
                cost = _fallback_seat_cost(seat_dir, params)
        else:
            cost = _fallback_seat_cost(seat_dir, params)
        scored.append((seat_dir, cost))
    scored.sort(key=lambda item: (-item[1], item[0].name))
    return scored


def inspect_batches(batches_dir, contract_path, base_dir, *, tokenizer=None):
    """CPU-only batch inspection: tokenize every seat with train_job's encode path and collect cost metrics."""
    from tsarena.hparams import contract

    params = contract(Path(contract_path))
    if tokenizer is None:
        import transformers

        tokenizer = transformers.AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)

    seats = sorted(p for p in Path(batches_dir).iterdir() if p.is_dir())
    return [_seat_metrics(seat_dir, params, base_dir, tokenizer) for seat_dir in seats]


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


def _sha256_file(path):
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


async def run_verify_persistent(a):
    """Self-check: train the same job fresh vs persistent (first + reused) and compare adapter sha256."""
    from tsarena.hparams import contract
    from tsarena.pod.gpu_lock import DEFAULT_GPU_WAIT_S, GpuLockPool

    gpu_ids = _parse_gpus(a.gpus)
    gpu_locks = GpuLockPool(wait_s=getattr(a, "gpu_wait_s", DEFAULT_GPU_WAIT_S), log_fn=log)
    await gpu_locks.acquire(gpu_ids)
    try:
        return await _run_verify_persistent_locked(a, gpu_ids, contract)
    finally:
        gpu_locks.release_all()


async def _run_verify_persistent_locked(a, gpu_ids, contract):
    params = contract(a.contract)
    a.out.mkdir(parents=True, exist_ok=True)
    job, recipe = make_job(
        a.batch,
        a.base,
        params,
        a.seed,
        pack=a.pack,
        rows_limit=a.rows_limit,
    )
    cache_root = getattr(a, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR)
    env = build_train_env(gpu_ids, a.out, cache_root)
    if a.train_frac is not None:
        env["TSARENA_TRAIN_FRAC"] = str(a.train_frac)

    fresh_dir = a.out / "verify-fresh"
    p1_dir = a.out / "verify-persist-1"
    p2_dir = a.out / "verify-persist-2"
    for d in (fresh_dir, p1_dir, p2_dir):
        (d / "lora").mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(job))

    log(f"verify-persistent start seat={a.batch.name} gpus={a.gpus} rows_limit={a.rows_limit}")
    # 1) Fresh process
    t0 = time.monotonic()
    proc = await spawn([sys.executable, str(TRAIN_WRAP), str(fresh_dir)], env, fresh_dir / "log")
    try:
        rc = await asyncio.wait_for(proc.wait(), a.train_cap_s)
    finally:
        await stop(proc)
    if rc != 0:
        raise RuntimeError(f"fresh training failed (rc={rc})")
    fresh_s = round(time.monotonic() - t0, 3)

    # 2) Persistent worker: job 1 (cold load) + job 2 (cached head, stripped LoRA)
    worker = PersistentTrainer(gpu_ids, env, a.out / "verify-worker.log")
    try:
        t1 = time.monotonic()
        await asyncio.wait_for(worker.run_job(p1_dir, a.batch.name + "/p1", t1), a.train_cap_s)
        p1_s = round(time.monotonic() - t1, 3)

        t2 = time.monotonic()
        await asyncio.wait_for(worker.run_job(p2_dir, a.batch.name + "/p2", t2), a.train_cap_s)
        p2_s = round(time.monotonic() - t2, 3)
    finally:
        await worker.close()

    h_fresh = _sha256_file(fresh_dir / "lora" / "adapter_model.safetensors")
    h_p1 = _sha256_file(p1_dir / "lora" / "adapter_model.safetensors")
    h_p2 = _sha256_file(p2_dir / "lora" / "adapter_model.safetensors")
    result = {
        "seat": a.batch.name,
        "gpus": gpu_ids,
        "pack": getattr(recipe, "pack", 0),
        "rows_limit": a.rows_limit,
        "fresh_s": fresh_s,
        "persist_1_s": p1_s,
        "persist_2_s": p2_s,
        "fresh_sha256": h_fresh,
        "persist_1_sha256": h_p1,
        "persist_2_sha256": h_p2,
        "match_first": h_fresh == h_p1,
        "match_reused": h_fresh == h_p2,
    }
    (a.out / "verify_persistent.json").write_text(json.dumps(result, indent=2))
    log(
        f"verify-persistent done fresh_s={fresh_s} p1_s={p1_s} p2_s={p2_s} "
        f"match_first={result['match_first']} match_reused={result['match_reused']}"
    )
    if not (result["match_first"] and result["match_reused"]):
        raise RuntimeError(f"persistent trainer adapter mismatch: {result}")
    return result


def _load_tensor_dict(src):
    """Load safetensors file into {name: flat float list or numpy array} (or pass through dict)."""
    if isinstance(src, dict):
        return src
    try:
        from safetensors.torch import load_file

        return {k: v.float().cpu().numpy() for k, v in load_file(str(src)).items()}
    except ImportError:
        from safetensors.numpy import load_file

        return {k: v.astype("float64") for k, v in load_file(str(src)).items()}


def _l2_and_abs(a, b):
    """Return (sum_sq_diff, sum_abs_diff, max_abs_diff, n_elem) for two array-likes."""
    if hasattr(a, "ravel"):
        diff = (a.astype("float64") - b.astype("float64")).ravel()
        abs_d = abs(diff)
        return (
            float((diff * diff).sum()),
            float(abs_d.sum()),
            float(abs_d.max()) if diff.size else 0.0,
            int(diff.size),
        )
    s_sq = 0.0
    s_abs = 0.0
    mx = 0.0
    n = 0
    for x, y in zip(a, b):
        d = float(x) - float(y)
        ad = abs(d)
        s_sq += d * d
        s_abs += ad
        if ad > mx:
            mx = ad
        n += 1
    return s_sq, s_abs, mx, n


def _l2_sq(a):
    if hasattr(a, "ravel"):
        arr = a.astype("float64").ravel()
        return float((arr * arr).sum())
    return sum(float(x) * float(x) for x in a)


def compare_update_metrics(w0_src, w_ref_src, w_test_src, *, g_ref_src=None, g_test_src=None):
    """Compute per-tensor and overall relative update error ||(W_test - W0) - (W_ref - W0)|| / ||W_ref - W0||
    plus optional pre-step summed gradient relative error ||g_test - g_ref|| / ||g_ref||.
    """
    w0 = _load_tensor_dict(w0_src)
    w_ref = _load_tensor_dict(w_ref_src)
    w_test = _load_tensor_dict(w_test_src)
    keys = sorted(w_ref.keys())
    if keys != sorted(w_test.keys()):
        raise ValueError("adapter tensor keys differ")

    tot_err_sq = 0.0
    tot_ref_sq = 0.0
    tot_abs = 0.0
    tot_elem = 0
    max_abs = 0.0
    per_tensor = []

    for k in keys:
        if hasattr(w_ref[k], "ravel"):
            d_ref = w_ref[k].astype("float64") - w0[k].astype("float64")
            d_test = w_test[k].astype("float64") - w0[k].astype("float64")
        else:
            d_ref = [float(a) - float(b) for a, b in zip(w_ref[k], w0[k])]
            d_test = [float(a) - float(b) for a, b in zip(w_test[k], w0[k])]
        err_sq, err_abs, err_max, n_el = _l2_and_abs(d_test, d_ref)
        ref_sq = _l2_sq(d_ref)
        rel_k = math.sqrt(err_sq / ref_sq) if ref_sq > 0 else (0.0 if err_sq == 0 else float("inf"))
        tot_err_sq += err_sq
        tot_ref_sq += ref_sq
        tot_abs += err_abs
        tot_elem += n_el
        if err_max > max_abs:
            max_abs = err_max
        per_tensor.append(
            {
                "tensor": k,
                "rel_update_err": rel_k,
                "max_abs_delta": err_max,
                "ref_update_norm": math.sqrt(ref_sq),
            }
        )

    rel_vals = sorted(t["rel_update_err"] for t in per_tensor if math.isfinite(t["rel_update_err"]))
    overall_rel = math.sqrt(tot_err_sq / tot_ref_sq) if tot_ref_sq > 0 else 0.0
    median_rel = rel_vals[len(rel_vals) // 2] if rel_vals else 0.0
    top5 = sorted(per_tensor, key=lambda t: (-t["rel_update_err"], t["tensor"]))[:5]

    out = {
        "tensors_compared": len(keys),
        "overall_rel_update_err": overall_rel,
        "median_tensor_rel_update_err": median_rel,
        "max_tensor_rel_update_err": rel_vals[-1] if rel_vals else 0.0,
        "ref_update_norm": math.sqrt(tot_ref_sq),
        "max_abs_delta": max_abs,
        "mean_abs_delta": (tot_abs / tot_elem) if tot_elem else 0.0,
        "top_tensors": top5,
    }

    if g_ref_src is not None and g_test_src is not None:
        g_ref = _load_tensor_dict(g_ref_src)
        g_test = _load_tensor_dict(g_test_src)
        g_keys = sorted(g_ref.keys())
        g_err_sq = 0.0
        g_ref_sq = 0.0
        g_max_abs = 0.0
        g_rel_list = []
        for k in g_keys:
            e_sq, _, e_mx, _ = _l2_and_abs(g_test[k], g_ref[k])
            r_sq = _l2_sq(g_ref[k])
            g_err_sq += e_sq
            g_ref_sq += r_sq
            if e_mx > g_max_abs:
                g_max_abs = e_mx
            if r_sq > 0:
                g_rel_list.append(math.sqrt(e_sq / r_sq))
        out["overall_rel_grad_err"] = math.sqrt(g_err_sq / g_ref_sq) if g_ref_sq > 0 else 0.0
        out["max_tensor_rel_grad_err"] = max(g_rel_list) if g_rel_list else 0.0
        out["max_abs_grad_delta"] = g_max_abs
    return out


async def run_dp_check(a):
    """GPU check mode: run single-GPU twice (nondeterminism floor + warm cache) vs warm DP2,
    comparing relative update error ||(W_dp - W0) - (W_single - W0)|| / ||W_single - W0||
    and pre-step summed step-0 gradients.
    """
    from tsarena.hparams import contract
    from tsarena.pod.gpu_lock import DEFAULT_GPU_WAIT_S, GpuLockPool

    gpu_ids = _parse_gpus(a.gpus)
    if len(gpu_ids) < 2:
        raise ValueError("--dp-check requires at least 2 GPUs in --gpus (e.g. --gpus 0,1)")
    gpu_locks = GpuLockPool(wait_s=getattr(a, "gpu_wait_s", DEFAULT_GPU_WAIT_S), log_fn=log)
    await gpu_locks.acquire(gpu_ids[:2])
    try:
        params = contract(a.contract)
        a.out.mkdir(parents=True, exist_ok=True)
        job, recipe = make_job(
            a.batch,
            a.base,
            params,
            a.seed,
            pack=a.pack,
            rows_limit=a.rows_limit,
        )
        cache_root = getattr(a, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR)
        d_s1 = a.out / "dp-check-single-1"
        d_s2 = a.out / "dp-check-single-2"
        d_dp = a.out / "dp-check-dp2"
        for d in (d_s1, d_s2, d_dp):
            (d / "lora").mkdir(parents=True, exist_ok=True)
            (d / "job.json").write_text(json.dumps(job))

        def _make_env(glist, diag_dir):
            env = build_train_env(glist, a.out, cache_root)
            if a.train_frac is not None:
                env["TSARENA_TRAIN_FRAC"] = str(a.train_frac)
            env["TSARENA_DUMP_DIAG_DIR"] = str(diag_dir)
            return env

        async def _run_one(label, glist, d):
            t0 = time.monotonic()
            proc = await spawn([sys.executable, str(TRAIN_WRAP), str(d)], _make_env(glist, d), d / "log")
            try:
                rc = await asyncio.wait_for(proc.wait(), a.train_cap_s)
            finally:
                await stop(proc)
            if rc != 0:
                raise RuntimeError(f"dp-check {label} failed (rc={rc})")
            return round(time.monotonic() - t0, 3)

        log(f"dp-check start seat={a.batch.name} gpus={gpu_ids[:2]} rows_limit={a.rows_limit}")
        # Run 1: single-GPU (warms Triton/Inductor cache on train-gpu{gpu_ids[0]})
        s1_s = await _run_one("single-1", gpu_ids[:1], d_s1)
        # Run 2: single-GPU warm repeat (nondeterminism floor + warm single timing)
        s2_s = await _run_one("single-2", gpu_ids[:1], d_s2)
        # Run 3: DP2 on the same warm cache
        dp2_s = await _run_one("dp2", gpu_ids[:2], d_dp)

        s_vs_s = compare_update_metrics(
            d_s1 / "w0.safetensors",
            d_s1 / "lora" / "adapter_model.safetensors",
            d_s2 / "lora" / "adapter_model.safetensors",
            g_ref_src=(d_s1 / "grad_step0.safetensors") if (d_s1 / "grad_step0.safetensors").exists() else None,
            g_test_src=(d_s2 / "grad_step0.safetensors") if (d_s2 / "grad_step0.safetensors").exists() else None,
        )
        dp_vs_s = compare_update_metrics(
            d_s2 / "w0.safetensors",
            d_s2 / "lora" / "adapter_model.safetensors",
            d_dp / "lora" / "adapter_model.safetensors",
            g_ref_src=(d_s2 / "grad_step0.safetensors") if (d_s2 / "grad_step0.safetensors").exists() else None,
            g_test_src=(d_dp / "grad_step0.safetensors") if (d_dp / "grad_step0.safetensors").exists() else None,
        )
        floor = s_vs_s["overall_rel_update_err"]
        dp_err = dp_vs_s["overall_rel_update_err"]
        ratio = (dp_err / floor) if floor > 0 else (0.0 if dp_err == 0 else float("inf"))

        result = {
            "seat": a.batch.name,
            "gpus": gpu_ids[:2],
            "pack": getattr(recipe, "pack", 0),
            "rows_limit": a.rows_limit,
            "single_1_cold_s": s1_s,
            "single_2_warm_s": s2_s,
            "dp2_warm_s": dp2_s,
            "warm_speedup": round(s2_s / dp2_s, 3) if dp2_s > 0 else 0.0,
            "single_vs_single": s_vs_s,
            "dp2_vs_single": dp_vs_s,
            "ratio_dp_over_floor": round(ratio, 3) if math.isfinite(ratio) else None,
        }
        (a.out / "dp_check.json").write_text(json.dumps(result, indent=2))
        log(
            f"dp-check done seat={a.batch.name} single_warm={s2_s}s dp2_warm={dp2_s}s "
            f"speedup={result['warm_speedup']}x "
            f"rel_upd(s2s={floor:.3e}, dp2={dp_err:.3e}, ratio={result['ratio_dp_over_floor']}) "
            f"rel_grad(s2s={s_vs_s.get('overall_rel_grad_err', 0):.3e}, dp2={dp_vs_s.get('overall_rel_grad_err', 0):.3e})"
        )
        return result
    finally:
        gpu_locks.release_all()


async def run_bench_train(a):
    from tsarena.hparams import contract
    from tsarena.pod.gpu_lock import DEFAULT_GPU_WAIT_S, GpuLockPool
    from tsarena.pod.train_wrap import parse_progress_summary

    if getattr(a, "dp_check", False):
        return await run_dp_check(a)
    if getattr(a, "verify_persistent", False):
        return await run_verify_persistent(a)

    gpu_ids = _parse_gpus(a.gpus)
    gpu_locks = GpuLockPool(wait_s=getattr(a, "gpu_wait_s", DEFAULT_GPU_WAIT_S), log_fn=log)
    await gpu_locks.acquire(gpu_ids)
    try:
        return await _run_bench_train_locked(a, gpu_ids, contract, parse_progress_summary)
    finally:
        gpu_locks.release_all()


async def _run_bench_train_locked(a, gpu_ids, contract, parse_progress_summary):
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
    from tsarena.pod.fast import FastConfig

    fast_cfg = FastConfig.from_args(a)
    env = build_train_env(gpu_ids, a.out, getattr(a, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR))
    if fast_cfg.is_enabled():
        env.update(fast_cfg.to_env())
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
        "fast_config": fast_cfg.to_dict(),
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


def resolve_train_many_seats(batches_dir, seats_spec, out_dir, *, skip_seats=None):
    """Resolve seat directories to train, skipping non-dirs, --skip-seats, and completed (status==ok) seats."""
    skip_set = {s.strip() for s in str(skip_seats or "").split(",") if s.strip()}
    candidates = []
    seen = set()
    if seats_spec:
        for item in str(seats_spec).split(","):
            s = item.strip()
            if not s:
                continue
            p = Path(s)
            if not p.is_dir() and batches_dir is not None and (Path(batches_dir) / s).is_dir():
                p = Path(batches_dir) / s
            if not p.is_dir():
                raise ValueError(f"seat directory not found: {s}")
            if p.name not in seen and p.name not in skip_set:
                seen.add(p.name)
                candidates.append(p)
    elif batches_dir is not None:
        for p in sorted(Path(batches_dir).iterdir()):
            if not p.is_dir():
                continue
            if p.name in seen or p.name in skip_set:
                continue
            seen.add(p.name)
            candidates.append(p)
    else:
        raise ValueError("supply --batches or --seats")

    todo = []
    already_done = []
    for p in candidates:
        dst = Path(out_dir) / "train" / p.name
        rep_path = dst / "report.json"
        lora_cfg = dst / "lora" / "adapter_config.json"
        if lora_cfg.is_file() and rep_path.is_file():
            try:
                if read(rep_path).get("status") == "ok":
                    already_done.append(p)
                    continue
            except Exception:
                pass
        todo.append(p)
    return todo, already_done


def _build_train_many_parser():
    from tsarena.pod.fast import add_fast_args

    parser = argparse.ArgumentParser(prog="run_pod.py train-many")
    for name in ("base", "contract", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batches", type=Path)
    parser.add_argument("--seats", help="Comma-separated seat directories (or seat names under --batches).")
    parser.add_argument("--skip-seats", help="Comma-separated seat names to skip.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
    parser.add_argument("--king-model", help="Registered king model key; auto-detected from --base if omitted.")
    parser.add_argument(
        "--moe-lora-targets",
        choices=["attn", "attn+experts"],
        default="attn+experts",
        help="MoE LoRA target set: attn (attention + linear-attn only) or attn+experts (+ shared_expert + 3D routed experts, rank <= 16).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-schedule", choices=["parallel-lpt", "serial-dp8", "hybrid"], default="parallel-lpt")
    parser.add_argument("--dp-slack", type=float, default=1.20)
    parser.add_argument("--dp-eff", type=float, default=0.85)
    parser.add_argument("--train-overhead-s", type=float, default=70.0)
    parser.add_argument("--train-cap-min", type=float, default=20.0)
    parser.add_argument("--train-cap-s", type=float)
    parser.add_argument("--gpu-wait-s", type=float, default=600.0)
    parser.add_argument("--vllm-cache-dir", type=Path, default=DEFAULT_VLLM_CACHE_DIR)
    parser.add_argument("--force-pack", action="store_true")
    parser.add_argument("--persistent-trainers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warm-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help="Concurrent LoRA trainer workers per GPU for small batches (default: 1, off).",
    )
    add_fast_args(parser)
    # Measured B300 defaults: geom buckets + shared cache; fusion/attn left off.
    parser.set_defaults(fast_bucket="geom", fast_shared_cache=True, fast_fusion="off", fast_attn="off")
    return parser


async def run_train_many(a):
    from sn120_v2.gpu.trainer import LoraTrainer
    from tsarena.budget import load_model_spec
    from tsarena.hparams import contract
    from tsarena.pod.fast import FastConfig
    from tsarena.pod.gpu_lock import GpuLockPool
    from tsarena.pod.train_schedule import plan_train_schedule, seat_compute_size

    gpu_ids = _parse_gpus(a.gpus)
    workers_per_gpu = int(getattr(a, "workers_per_gpu", 1) or 1)
    if workers_per_gpu < 1:
        raise ValueError(f"--workers-per-gpu must be >= 1, got {workers_per_gpu}")
    params = contract(a.contract)
    a.out.mkdir(parents=True, exist_ok=True)
    fast_cfg = FastConfig.from_args(a)
    cap_s = float(a.train_cap_s) if a.train_cap_s is not None else float(a.train_cap_min) * 60.0

    todo, already_done = resolve_train_many_seats(
        a.batches, a.seats, a.out, skip_seats=getattr(a, "skip_seats", None)
    )
    log(
        f"train-many start total={len(todo) + len(already_done)} todo={len(todo)} "
        f"reused={len(already_done)} gpus={gpu_ids} workers_per_gpu={workers_per_gpu} "
        f"schedule={a.train_schedule} persistent={a.persistent_trainers} fast={fast_cfg.to_dict()}"
    )

    records = {}
    for p in already_done:
        rep = read(a.out / "train" / p.name / "report.json")
        records[p.name] = {
            "seat": p.name,
            "status": "ok",
            "reused": True,
            "gpus": [],
            "seconds": 0.0,
            "tokens": int(rep.get("tokens", 0)),
            "forward_tokens": int(rep.get("forward_tokens", 0)),
            "flops": 0.0,
            "weighted_tokens": 0.0,
            "step_norm": rep.get("step_norm"),
        }

    t_all = time.monotonic()
    telemetry = {
        "workers_per_gpu": workers_per_gpu,
        "max_concurrent_jobs": 0,
        "max_concurrent_per_gpu": {str(g): 0 for g in gpu_ids},
        "slot_dispatches": {},
    }

    def _write_summary(failed_map):
        doc = {
            "elapsed_s": round(time.monotonic() - t_all, 2),
            "gpus": gpu_ids,
            "workers_per_gpu": workers_per_gpu,
            "schedule": a.train_schedule,
            "persistent_trainers": bool(a.persistent_trainers),
            "fast_config": fast_cfg.to_dict(),
            "concurrency_telemetry": {
                "workers_per_gpu": telemetry["workers_per_gpu"],
                "max_concurrent_jobs": telemetry["max_concurrent_jobs"],
                "max_concurrent_per_gpu": dict(telemetry["max_concurrent_per_gpu"]),
                "slot_dispatches": dict(sorted(telemetry["slot_dispatches"].items())),
            },
            "reused": [p.name for p in already_done],
            "failed": dict(failed_map),
            "seats": [records[k] for k in sorted(records)],
        }
        tmp = a.out / "train-many.json.tmp"
        tmp.write_text(json.dumps(doc, indent=2))
        os.replace(tmp, a.out / "train-many.json")
        return doc

    failed = {}
    if not todo:
        doc = _write_summary(failed)
        log("train-many done: all seats already completed")
        return doc

    gpu_locks = GpuLockPool(wait_s=a.gpu_wait_s, log_fn=log)
    await gpu_locks.acquire(gpu_ids)
    workers = {}
    try:
        # One-time warm-train on gpu_ids[0] into shared NVMe cache before starting trainers.
        if a.warm_train and fast_cfg.bucket:
            warm_out = a.out / "warm-train.json"
            warm_argv = [
                sys.executable,
                "-u",
                __file__,
                "warm-train",
                "--base",
                str(a.base),
                "--code",
                str(a.code),
                "--gpu",
                str(gpu_ids[0]),
                "--fast-bucket",
                str(fast_cfg.bucket),
                "--fast-cache-dir",
                str(fast_cfg.cache_dir),
                "--fast-fusion",
                str(fast_cfg.fusion),
                "--fast-attn",
                str(fast_cfg.attn),
                "--moe-lora-targets",
                str(getattr(a, "moe_lora_targets", "attn+experts")),
                "--out",
                str(warm_out),
            ]
            log(f"train-many warm-train start gpu={gpu_ids[0]} bucket={fast_cfg.bucket} cache={fast_cfg.cache_dir}")
            t_w = time.monotonic()
            proc = await spawn(warm_argv, os.environ.copy(), a.out / "warm-train.log")
            try:
                rc = await asyncio.wait_for(proc.wait(), 1800)
            finally:
                await stop(proc)
            if rc != 0:
                log(f"WARNING train-many warm-train exited rc={rc} after {time.monotonic() - t_w:.1f}s; continuing")
            else:
                log(f"train-many warm-train done elapsed={time.monotonic() - t_w:.1f}s")

        # Estimate FLOPs and plan schedule
        tok = None
        with suppress(Exception):
            import transformers

            tok = transformers.AutoTokenizer.from_pretrained(str(a.base), local_files_only=True)
        model_spec = None
        with suppress(Exception):
            model_spec = load_model_spec(a.base)
        by_name = {p.name: p for p in todo}
        jobs_spec = []
        for p in todo:
            try:
                sz = seat_compute_size(p, params, a.base, tokenizer=tok, model_spec=model_spec)
            except Exception:
                sz = {"flops": 0.0, "weighted_tokens": 0.0}
            jobs_spec.append({"seat": p.name, "flops": sz["flops"], "weighted_tokens": sz["weighted_tokens"]})
        plan = plan_train_schedule(
            jobs_spec,
            gpu_ids,
            mode=a.train_schedule,
            dp_slack=a.dp_slack,
            dp_eff=a.dp_eff,
            overhead_s=a.train_overhead_s,
        )
        planned = [(by_name[e["seat"]], e) for e in plan["seats"]]
        free_slots = {g: set(range(workers_per_gpu)) for g in gpu_ids}
        active_per_gpu = {g: 0 for g in gpu_ids}
        cond = asyncio.Condition()
        next_idx = [0]

        async def run_one(idx, path, entry):
            k = max(1, min(int(entry["n_gpus"]), len(gpu_ids)))
            async with cond:
                while True:
                    if next_idx[0] == idx:
                        if k == 1:
                            avail = [g for g in gpu_ids if free_slots[g]]
                            if avail:
                                # Spread across GPUs first (fewest active), then lowest GPU id
                                g = min(avail, key=lambda x: (active_per_gpu[x], x))
                                slot = min(free_slots[g])
                                free_slots[g].remove(slot)
                                chosen = [g]
                                acquired_slots = [(g, slot)]
                                break
                        else:
                            idle = [g for g in gpu_ids if len(free_slots[g]) == workers_per_gpu]
                            if len(idle) >= k:
                                chosen = sorted(idle)[:k]
                                acquired_slots = []
                                for g in chosen:
                                    for s in sorted(free_slots[g]):
                                        acquired_slots.append((g, s))
                                    free_slots[g].clear()
                                slot = 0
                                break
                    await cond.wait()
                for g in chosen:
                    active_per_gpu[g] += 1
                    telemetry["max_concurrent_per_gpu"][str(g)] = max(
                        telemetry["max_concurrent_per_gpu"][str(g)], active_per_gpu[g]
                    )
                cur_total = sum(active_per_gpu.values())
                if cur_total > telemetry["max_concurrent_jobs"]:
                    telemetry["max_concurrent_jobs"] = cur_total
                concurrent_at_start = max(active_per_gpu[g] for g in chosen)
                slot_key = f"{chosen[0]}:{slot}"
                telemetry["slot_dispatches"][slot_key] = telemetry["slot_dispatches"].get(slot_key, 0) + 1
                next_idx[0] += 1
                cond.notify_all()
            p_name = path.name
            d = a.out / "train" / p_name
            (d / "lora").mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            log(f"train-many seat start gpu={chosen} slot={slot} concurrent={concurrent_at_start} seat={p_name}")
            try:
                async with asyncio.timeout(cap_s):
                    pack = 1 if a.force_pack else None
                    job, recipe = await asyncio.to_thread(make_job, path, a.base, params, a.seed, pack=pack)
                    await asyncio.to_thread(lambda: (d / "job.json").write_text(json.dumps(job)))
                    env = build_train_env(chosen, a.out, a.vllm_cache_dir)
                    env.update(fast_cfg.to_env())
                    from tsarena.models import detect_king_model, get_king_model

                    king_arg = getattr(a, "king_model", None)
                    king_spec = get_king_model(king_arg) if king_arg else detect_king_model(a.base)
                    if king_spec.is_moe:
                        env["TSARENA_MOE_LORA_TARGETS"] = getattr(a, "moe_lora_targets", "attn+experts")
                        if king_spec.experts_implementation:
                            env["TSARENA_EXPERTS_IMPL"] = king_spec.experts_implementation
                        env["TSARENA_MOE_LORA_DTYPE"] = king_spec.default_lora_dtype
                    if workers_per_gpu > 1 and k == 1 and "TSARENA_TRAIN_FRAC" not in env:
                        env["TSARENA_TRAIN_FRAC"] = f"{min(0.92 / workers_per_gpu, 0.90):.4f}"
                    if a.persistent_trainers:
                        key = (tuple(chosen), slot) if workers_per_gpu > 1 else tuple(chosen)
                        worker = workers.get(key)
                        if worker is None:
                            tag = "_".join(str(g) for g in chosen)
                            suffix = f"-s{slot}" if workers_per_gpu > 1 else ""
                            worker = PersistentTrainer(chosen, env, a.out / "train" / f"worker-gpu{tag}{suffix}.log")
                            workers[key] = worker
                        await worker.run_job(d, p_name, t0)
                    else:
                        proc = await spawn([sys.executable, str(TRAIN_WRAP), str(d)], env, d / "log")
                        try:
                            rc = await proc.wait()
                            if rc:
                                raise RuntimeError(f"training exited rc={rc}")
                        finally:
                            await stop(proc)
                    rep = LoraTrainer._check(read(d / "report.json"), recipe)
                    elapsed = round(time.monotonic() - t0, 2)
                    records[p_name] = {
                        "seat": p_name,
                        "status": "ok",
                        "reused": False,
                        "gpus": chosen,
                        "worker_slot": slot,
                        "concurrent_on_gpu": concurrent_at_start,
                        "seconds": elapsed,
                        "tokens": int(rep.get("tokens", 0)),
                        "forward_tokens": int(rep.get("forward_tokens", 0)),
                        "flops": float(entry["flops"]),
                        "weighted_tokens": float(entry["weighted_tokens"]),
                        "step_norm": rep.get("step_norm"),
                    }
                    log(f"train-many seat done gpu={chosen} slot={slot} seat={p_name} elapsed={elapsed:.1f}s")
            except TimeoutError:
                elapsed = round(time.monotonic() - t0, 2)
                failed[p_name] = "timed_out"
                (d / "report.json").write_text(
                    json.dumps({"status": "timed_out", "reason": "timed_out", "ineligible": True})
                )
                records[p_name] = {
                    "seat": p_name,
                    "status": "timed_out",
                    "reused": False,
                    "gpus": chosen,
                    "worker_slot": slot,
                    "concurrent_on_gpu": concurrent_at_start,
                    "seconds": elapsed,
                    "tokens": 0,
                    "forward_tokens": 0,
                    "flops": float(entry["flops"]),
                    "weighted_tokens": float(entry["weighted_tokens"]),
                    "step_norm": None,
                }
                log(f"train-many seat timed_out gpu={chosen} slot={slot} seat={p_name} elapsed={elapsed:.1f}s")
            except Exception as exc:  # noqa: BLE001 - isolate seat failures
                elapsed = round(time.monotonic() - t0, 2)
                failed[p_name] = type(exc).__name__
                if not (d / "report.json").exists():
                    (d / "report.json").write_text(json.dumps({"status": "failed", "reason": failed[p_name]}))
                records[p_name] = {
                    "seat": p_name,
                    "status": "failed",
                    "reason": failed[p_name],
                    "reused": False,
                    "gpus": chosen,
                    "worker_slot": slot,
                    "concurrent_on_gpu": concurrent_at_start,
                    "seconds": elapsed,
                    "tokens": 0,
                    "forward_tokens": 0,
                    "flops": float(entry["flops"]),
                    "weighted_tokens": float(entry["weighted_tokens"]),
                    "step_norm": None,
                }
                log(f"train-many seat failed gpu={chosen} slot={slot} seat={p_name} reason={failed[p_name]}")
            finally:
                (d / "job.json").unlink(missing_ok=True)
                _write_summary(failed)
                async with cond:
                    for g in chosen:
                        active_per_gpu[g] -= 1
                    for g, s in acquired_slots:
                        free_slots[g].add(s)
                    cond.notify_all()

        await asyncio.gather(*(run_one(i, path, entry) for i, (path, entry) in enumerate(planned)))
        doc = _write_summary(failed)
        log(f"train-many done ok={len(records) - len(failed)} failed={len(failed)} elapsed={doc['elapsed_s']}s")
        return doc
    finally:
        await asyncio.gather(*(w.close() for w in workers.values()), return_exceptions=True)
        gpu_locks.release_all()


def _build_arena_parser():
    parser = argparse.ArgumentParser()
    for name in ("base", "master", "out", "tasks", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batches", type=Path)
    parser.add_argument(
        "--lora-dirs",
        help="Comma-separated run directories containing trained LoRAs (train/<seat>/lora or <seat>/lora).",
    )
    parser.add_argument(
        "--players",
        help="Comma-separated subset of seat names to evaluate (from --lora-dirs or --batches).",
    )
    parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
    parser.add_argument("--king-model", help="Registered king model key (e.g. qwen3.5-9b, qwen3.6-35b-a3b); auto-detected from --base if omitted.")
    parser.add_argument(
        "--moe-lora-targets",
        choices=["attn", "attn+experts"],
        default="attn+experts",
        help="MoE LoRA target set: attn (attention + linear-attn only) or attn+experts (+ shared_expert + 3D routed experts, rank <= 16).",
    )
    parser.add_argument("--box-index", type=int, default=0, help="0-based box index m in 1/M LoRA sharding.")
    parser.add_argument("--num-boxes", type=int, default=1, help="Number of eval boxes M (default 1 = single-box unchanged).")
    parser.add_argument("--epoch-plan", type=Path, help="Optional coordinator EpochPlan JSON file.")
    parser.add_argument("--outcome-stream-dir", type=Path, help="Optional store directory for periodic ~30s outcome streaming.")
    parser.add_argument("--outcome-stream-interval-s", type=float, default=30.0)
    parser.add_argument("--overlap", choices=["none", "full"], default="none")
    parser.add_argument("--serve-layout", choices=["multi", "single"], default="multi")
    parser.add_argument("--single-mode", choices=["merged", "lora"], default="merged")
    parser.add_argument("--sampler", choices=["full", "duel"], default="full")
    parser.add_argument("--eval-policy", default="fixed_t", help="Registered TaskPolicy/StopPolicy name (default: fixed_t).")
    parser.add_argument("--max-loras-per-gpu", type=int, help="Per-GPU LoRA cap L_max (default: 8 for 35B MoE, uncapped for 9B).")
    parser.add_argument(
        "--hot-load-gate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gate eval dispatch until all box LoRAs are hot-loaded or failed (default: true for MoE).",
    )
    parser.add_argument("--priority", choices=["none", "task", "submit"], default="none")
    parser.add_argument("--eval-time-limit-s", type=float)
    parser.add_argument("--vllm-extra", default="")
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--spec-config",
        help="Speculative decoding config passthrough: off, mtp:K, ngram:K:min:max, suffix[:K], or raw JSON.",
    )
    parser.add_argument(
        "--spec-batch-schedule",
        help="Optional batch-size-dependent schedule for num_speculative_tokens_per_batch_size "
        "(e.g. '1:16:3,17:64:1,65:4096:0' or JSON list).",
    )
    parser.add_argument("--spec-rejection-method", help="Optional rejection_sample_method for SpeculativeConfig.")
    parser.add_argument("--eval-inflight-per-gpu", type=int)
    parser.add_argument("--eval-inflight-mult", type=float, default=2.0)
    parser.add_argument("--util-sample-s", type=float, default=2.0)
    parser.add_argument("--max-loras", type=int)
    parser.add_argument("--max-lora-rank", type=int)
    parser.add_argument("--vllm-cache-dir", type=Path, default=DEFAULT_VLLM_CACHE_DIR)
    parser.add_argument("--train-cap-min", type=float, default=20.0)
    parser.add_argument("--train-cap-s", type=float)
    parser.add_argument("--est-score-tok-s", type=float, default=13600.0)
    parser.add_argument("--est-train-tok-s", type=float, default=6400.0)
    parser.add_argument("--train-overhead-s", type=float, default=70.0)
    parser.add_argument(
        "--train-schedule",
        choices=["parallel-lpt", "serial-dp8", "hybrid"],
        default="hybrid",
        help="Training schedule: parallel-lpt (1 batch/GPU), serial-dp8 (DP across all train GPUs), "
        "or hybrid (power-of-2 DP only for batches > total/N * dp-slack, rest 1/GPU).",
    )
    parser.add_argument("--dp-slack", type=float, default=1.20)
    parser.add_argument("--dp-eff", type=float, default=0.85)
    parser.add_argument(
        "--train-gpus",
        help="Comma-separated GPU IDs used for training (default: 0,1,2,3,4,5,6,7).",
    )
    parser.add_argument(
        "--eval-gpus",
        help="Comma-separated GPU IDs used for vLLM eval servers (default: 0,1,2,3,4,5,6,7).",
    )
    parser.add_argument(
        "--force-pack",
        action="store_true",
        help="Force recipe pack=1 (packed micro-batches) for all training jobs in this arena run.",
    )
    parser.add_argument(
        "--persistent-trainers",
        action="store_true",
        help="Keep one long-lived trainer worker process per training GPU slot across jobs, "
        "caching the frozen base head and stripping/re-adding LoRA layers per job.",
    )
    parser.add_argument(
        "--reuse-train",
        type=Path,
        help="Directory of a previous run: reuse train/<seat>/{lora,report.json} when status==ok.",
    )
    parser.add_argument("--grade-workers", type=int, default=16)
    parser.add_argument("--mem-frac", type=float, default=0.4)
    parser.add_argument("--train-frac", type=float)
    parser.add_argument("--tasks-limit", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--reserve-dir", type=Path)
    parser.add_argument("--swe-refs", type=Path)
    parser.add_argument("--heartbeat-s", type=float, default=30.0)
    parser.add_argument("--gpu-wait-s", type=float, default=600.0)
    from tsarena.pod.fast import add_fast_args

    add_fast_args(parser)
    return parser


def _setup_code_path(code_dir):
    paths = [str(code_dir / "v2"), str(code_dir / "tsarena")]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)


def _raise_nofile(target=65536):
    """Raise RLIMIT_NOFILE soft limit up to hard limit (or target) to avoid EMFILE under high concurrency."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = hard if hard != resource.RLIM_INFINITY else max(soft, target)
        if desired > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
            return desired, hard
        return soft, hard
    except (OSError, ValueError):
        return None, None


def main():
    _raise_nofile()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        from tsarena.pod import train_wrap
        from tsarena.pod.fast import FastConfig, add_fast_args

        parser = argparse.ArgumentParser(prog="run_pod.py train")
        parser.add_argument("job_dir", type=Path)
        add_fast_args(parser)
        a = parser.parse_args(sys.argv[2:])
        fast_cfg = FastConfig.from_args(a)
        if fast_cfg.is_enabled():
            os.environ.update(fast_cfg.to_env())
        train_wrap.main(a.job_dir)
        return
    if cmd == "warm-train":
        from tsarena.pod.fast import warm

        parser = warm.build_parser()
        a = parser.parse_args(sys.argv[2:])
        _setup_code_path(a.code)
        warm.main(sys.argv[2:])
        return
    if cmd == "bench-spec":
        from tsarena.pod.spec_bench import run_bench_spec

        parser = argparse.ArgumentParser(prog="run_pod.py bench-spec")
        for name in ("base", "tasks", "contract", "out"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
        parser.add_argument("--gpu", type=int, required=True)
        parser.add_argument("--loras-dir", type=Path, help="Directory containing <seat>/lora or <seat> adapters.")
        parser.add_argument(
            "--spec",
            action="append",
            help="Speculative config shorthand (repeatable): off, mtp:K, ngram:K:min:max, suffix[:K], or JSON.",
        )
        parser.add_argument("--spec-json", help="Raw JSON string (or @file.json) for --speculative-config.")
        parser.add_argument("--spec-batch-schedule", help="Batch-size schedule: min:max:k,... or JSON list.")
        parser.add_argument("--spec-rejection-method", help="Optional rejection_sample_method.")
        parser.add_argument("--concurrency", help="Comma-separated concurrency levels (default: 8,64,1024; 16 in --tail-mode).")
        parser.add_argument("--tasks-limit", type=int, default=64)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--tail-mode", action="store_true", help="Filter to long-answer tasks from --tail-outcomes.")
        parser.add_argument("--tail-outcomes", type=Path, help="Prior outcomes.jsonl for --tail-mode filtering.")
        parser.add_argument("--tail-min-tokens", type=int, default=32768)
        parser.add_argument("--max-tokens", type=int)
        parser.add_argument("--max-loras", type=int)
        parser.add_argument("--max-lora-rank", type=int)
        parser.add_argument("--max-num-seqs", type=int)
        parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
        parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--kv-cache-dtype")
        parser.add_argument("--enforce-eager", action="store_true")
        parser.add_argument("--mem-frac", type=float)
        parser.add_argument("--vllm-extra", default="")
        parser.add_argument("--vllm-cache-dir", type=Path, default=DEFAULT_VLLM_CACHE_DIR)
        parser.add_argument("--grade-workers", type=int, default=16)
        parser.add_argument("--reserve-dir", type=Path)
        parser.add_argument("--swe-refs", type=Path)
        parser.add_argument("--gpu-wait-s", type=float, default=600.0)
        a = parser.parse_args(sys.argv[2:])
        if a.tasks_limit is not None and a.tasks_limit < 1:
            parser.error("invalid --tasks-limit")
        _setup_code_path(a.code)
        asyncio.run(run_bench_spec(a))
        return
    if cmd == "bench-fast":
        from tsarena.pod.fast import add_fast_args
        from tsarena.pod.fast.bench import run_bench_fast

        parser = argparse.ArgumentParser(prog="run_pod.py bench-fast")
        for name in ("batch", "base", "contract", "out"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
        parser.add_argument("--gpus", required=True)
        parser.add_argument("--pack", type=int, choices=[0, 1])
        parser.add_argument("--rows-limit", type=int)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--train-cap-s", type=float, default=3600)
        parser.add_argument("--train-frac", type=float)
        parser.add_argument("--gpu-wait-s", type=float, default=600.0)
        parser.add_argument("--vllm-cache-dir", type=Path, default=DEFAULT_VLLM_CACHE_DIR)
        parser.add_argument(
            "--repeat",
            action="store_true",
            help="Also run a second pass (warm cache or --persistent-trainers) after the fresh first pass.",
        )
        parser.add_argument(
            "--persistent-trainers",
            action="store_true",
            help="Use a persistent worker for --repeat so the second pass runs in-process with cached head.",
        )
        parser.add_argument(
            "--verify-parity",
            action="store_true",
            help="Also run a baseline (unflagged) fresh pass on the same rows and report max |delta LoRA|.",
        )
        parser.add_argument("--parity-tol", type=float, default=1e-3)
        add_fast_args(parser)
        a = parser.parse_args(sys.argv[2:])
        if a.rows_limit is not None and a.rows_limit < 1:
            parser.error("invalid --rows-limit")
        if not math.isfinite(a.train_cap_s) or a.train_cap_s <= 0:
            parser.error("invalid --train-cap-s")
        _setup_code_path(a.code)
        asyncio.run(run_bench_fast(a))
        return
    if cmd == "train-many":
        parser = _build_train_many_parser()
        a = parser.parse_args(sys.argv[2:])
        _setup_code_path(a.code)
        asyncio.run(run_train_many(a))
        return
    if cmd == "bench-train":
        from tsarena.pod.fast import add_fast_args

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
        parser.add_argument("--gpu-wait-s", type=float, default=600.0)
        parser.add_argument("--vllm-cache-dir", type=Path, default=DEFAULT_VLLM_CACHE_DIR)
        parser.add_argument(
            "--verify-persistent",
            action="store_true",
            help="Self-check: train the same job fresh and twice in a persistent worker, comparing adapter sha256.",
        )
        parser.add_argument(
            "--dp-check",
            action="store_true",
            help="GPU check mode: train one small batch single-GPU vs DP2 and report max |delta| of LoRA weights.",
        )
        add_fast_args(parser)
        a = parser.parse_args(sys.argv[2:])
        if a.rows_limit is not None and a.rows_limit < 1:
            parser.error("invalid --rows-limit")
        if not math.isfinite(a.train_cap_s) or a.train_cap_s <= 0:
            parser.error("invalid --train-cap-s")
        _setup_code_path(a.code)
        asyncio.run(run_bench_train(a))
        return
    if cmd == "cap-table":
        parser = argparse.ArgumentParser(prog="run_pod.py cap-table")
        parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
        parser.add_argument("--est-score-tok-s", type=float, default=13600.0)
        parser.add_argument("--est-train-tok-s", type=float, default=6400.0)
        parser.add_argument("--train-overhead-s", type=float, default=70.0)
        a = parser.parse_args(sys.argv[2:])
        try:
            if a.code.exists():
                _setup_code_path(a.code)
            else:
                sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        except OSError:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tsarena.train_cap import format_cap_table

        print(
            format_cap_table(
                est_score_tok_s=a.est_score_tok_s,
                est_train_tok_s=a.est_train_tok_s,
                overhead_s=a.train_overhead_s,
            )
        )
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
    if cmd == "bench-merge":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tsarena.pipeline.merge import main as merge_main

        rc = merge_main(sys.argv[2:], prog="run_pod.py bench-merge")
        if rc:
            sys.exit(rc)
        return
    if cmd == "bench-swap":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tsarena.pipeline.handoff import main as swap_main

        rc = swap_main(sys.argv[2:], prog="run_pod.py bench-swap")
        if rc:
            sys.exit(rc)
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
    if not math.isfinite(a.train_cap_min) or a.train_cap_min <= 0:
        parser.error("invalid --train-cap-min")
    if a.train_cap_s is not None and (not math.isfinite(a.train_cap_s) or a.train_cap_s <= 0):
        parser.error("invalid training cap")
    try:
        if a.train_gpus:
            _parse_gpus(a.train_gpus)
        if a.eval_gpus:
            _parse_gpus(a.eval_gpus)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 < a.mem_frac < 0.95 or (
        a.train_frac is not None and not 0 < a.train_frac <= 0.95 - a.mem_frac + 1e-9
    ):
        parser.error("invalid training/server memory fractions")
    if a.tasks_limit is not None and a.tasks_limit < 1:
        parser.error("invalid tasks-limit")
    if a.max_tokens is not None and a.max_tokens < 1:
        parser.error("invalid max-tokens")
    if a.samples_per_task < 1:
        parser.error("invalid --samples-per-task")
    if a.temperature is not None and (not math.isfinite(a.temperature) or a.temperature < 0):
        parser.error("invalid --temperature")
    if a.top_p is not None and not (0.0 < a.top_p <= 1.0):
        parser.error("invalid --top-p")
    if a.eval_time_limit_s is not None and (not math.isfinite(a.eval_time_limit_s) or a.eval_time_limit_s <= 0):
        parser.error("invalid --eval-time-limit-s")
    if a.max_num_seqs is not None and a.max_num_seqs < 1:
        parser.error("invalid max-num-seqs")
    if a.max_num_batched_tokens is not None and a.max_num_batched_tokens < 1:
        parser.error("invalid max-num-batched-tokens")
    if a.max_loras is not None and a.max_loras < 1:
        parser.error("invalid max-loras")
    if a.max_lora_rank is not None and a.max_lora_rank < 1:
        parser.error("invalid max-lora-rank")
    if a.eval_inflight_per_gpu is not None and a.eval_inflight_per_gpu < 1:
        parser.error("invalid eval-inflight-per-gpu")
    if not math.isfinite(a.eval_inflight_mult) or a.eval_inflight_mult <= 0:
        parser.error("invalid eval-inflight-mult")
    if not math.isfinite(a.util_sample_s) or a.util_sample_s <= 0:
        parser.error("invalid util-sample-s")
    if not math.isfinite(a.heartbeat_s) or a.heartbeat_s <= 0:
        parser.error("invalid heartbeat-s")
    a.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(Arena(a).run())


if __name__ == "__main__":
    main()
