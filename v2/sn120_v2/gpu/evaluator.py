"""Paired null/LoRA scoring on one vLLM server per GPU.

Task index determines the server for every model. ``evaluate`` retains the
block-at-a-time seam used by the CPU simulation; ``stream`` drives the same
servers without a block barrier and reports graded rollouts in draw order.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import queue
import re
import resource
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from ..errors import ContractError, InfraError
from ..params import Params
from ..rollouts import RolloutCapture
from ..sampling import rollout_seed
from ..seams import ObjectStore
from ..types import CAP, ERROR, FAIL, NOT_RUN, NULL_MODEL, PASS, EvalChunk, EvalRequest, HeadVersion, RoundTicket

from .batch import CHAT_TEMPLATE_KWARGS, END_OF_TURN
from .fold_input import FoldInput, unchanged
from .plan import BoxConfig, check_pins, log_phase
from .procs import Child, Process, Spawn, gpu_env, nvidia_smi, stop_all, wait_gpus_free
from .resident import Resident, resident_head, resident_parent_base


def samples_for_model(params: Params, model: str) -> int:
    """The king's independent samples; every LoRA keeps its own count."""
    return params.null_samples if model == NULL_MODEL else params.samples_per_task


class TaskPool(Protocol):
    def task(self, task_id: str) -> Any: ...


class Grader(Protocol):
    def grade_many(self, jobs: Sequence[tuple[Any, str, bool]]) -> list[Any]: ...


class HttpError(Exception):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


class _Cancelled(Exception):
    pass


class _Deadline(Exception):
    pass


def http_json(url: str, body: dict | None, timeout_s: float) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as reply:  # noqa: S310 - a local http server
            raw = reply.read()
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code) from exc
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class CancellableHttp:
    """JSON HTTP whose in-flight model requests can be disconnected.

    vLLM aborts a generation when its client disconnects. Cancellation is
    per model: a dropped LoRA must not disconnect null or another LoRA.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled: set[str] = set()
        self._active: dict[str, set[http.client.HTTPConnection]] = {}

    def reset(self, *, stale_ok: bool = False) -> None:
        """Start an evaluation with no cancellations left by an earlier one.

        ``stale_ok`` forgets leftover request bookkeeping instead of raising;
        the caller uses it only when no request of the current evaluation exists yet.
        """
        with self._lock:
            if not stale_ok and any(self._active.values()):
                raise ContractError("an earlier evaluation still has requests in flight")
            self._cancelled.clear()
            if stale_ok:
                self._active.clear()

    def cancel(self, model: str) -> None:
        with self._lock:
            self._cancelled.add(model)
            replies = tuple(self._active.get(model, ()))
        for reply in replies:
            sock = reply.sock
            if sock is None:
                sock = getattr(reply, "_cancel_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            reply.close()

    def __call__(self, url: str, body: dict | None, timeout_s: float) -> dict:
        model = body.get("model", "") if body and url.endswith("/v1/chat/completions") else ""
        parsed_url = urllib.parse.urlsplit(url)
        if parsed_url.scheme != "http":
            raise ContractError("the cancellable vLLM transport requires http")
        data = None if body is None else json.dumps(body).encode("utf-8")
        connection = http.client.HTTPConnection(parsed_url.netloc, timeout=timeout_s)
        connection._cancel_sock = None
        target = urllib.parse.urlunsplit(("", "", parsed_url.path, parsed_url.query, ""))
        try:
            with self._lock:
                if model in self._cancelled:
                    raise _Cancelled(model)
                if model:
                    self._active.setdefault(model, set()).add(connection)
            connection.request("POST" if body is not None else "GET", target, body=data, headers={"Content-Type": "application/json"})
            # getresponse() clears connection.sock while its response retains a
            # buffered reader. Keep the socket so cancel can also abort that read.
            connection._cancel_sock = connection.sock
            reply = connection.getresponse()
            raw = reply.read()
            if reply.status >= 400:
                raise HttpError(reply.status)
            try:
                parsed = json.loads(raw)
            except ValueError:
                return {"text": raw.decode("utf-8", errors="replace")}
            return parsed if isinstance(parsed, dict) else {}
        except (OSError, http.client.HTTPException, ValueError) as exc:
            with self._lock:
                cancelled = model in self._cancelled
            if cancelled:
                raise _Cancelled(model) from exc
            raise
        finally:
            # Close on header/read timeouts too: vLLM aborts on disconnect.
            with self._lock:
                if model:
                    self._active.get(model, set()).discard(connection)
            connection.close()


def vllm_metrics(raw: str) -> dict[str, float | dict[str, float]]:
    """Read samples, not Prometheus help text. Labels select cache config."""
    samples: dict[str, float | dict[str, float]] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.match(r"(vllm:[\w:]+)(?:\{([^}]*)\})?\s+(\S+)", line)
        if match is None:
            continue
        try:
            value = float(match[3])
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        name, raw_labels = match[1], match[2]
        if name == "vllm:cache_config_info" and raw_labels is not None:
            labels = dict(re.findall(r'(\w+)="([^"]*)"', raw_labels))
            config = {}
            for key in ("kv_cache_size_tokens", "kv_cache_max_concurrency", "num_gpu_blocks", "block_size"):
                try:
                    config[key] = float(labels[key])
                except (KeyError, ValueError):
                    pass
            samples[name] = config
        else:
            # vLLM labels every gauge (engine, model_name): sum across engines.
            previous = samples.get(name, 0.0)
            samples[name] = (previous if isinstance(previous, float) else 0.0) + value
    return samples


class AdaptiveInFlight:
    """Keep vLLM busy without over-committing its KV cache.

    Dec 11 2026 (kvcap2, anti-runaway): the first version grew the limit by
    1/16 every poll whenever vLLM's waiting queue was momentarily empty, and
    only looked at metrics while a caller was blocked. Rollouts admitted while
    sequences were short later grew past the KV cache, vLLM preempted them and
    800-900 requests per engine sat in waiting until the per-try clock ran out.
    Now: metrics are read on every poll (fetch outside the lock); the limit
    tracks the engine's real concurrent capacity (running + a small margin)
    whenever waiting > 0 or KV usage > 95%; it grows additively by 1 per poll
    (1 per 10 s above the last saturated capacity) only while waiting == 0,
    KV usage < 90% and no back-off happened in the last 30 s; preemptions cut it to 90% of running at most every 10 s. A transient
    metrics failure holds the current limit; only metrics that never parsed
    restore configured-client admission. Requests wait here without a timeout
    budget. Nothing here changes a score.
    """

    def __init__(self, url: str, configured: int, read_metrics: Callable[[], dict], *, poll_s: float = 2.0, waiting_threshold: int = 4, clock: Callable[[], float] = time.monotonic, kv_high: float = 0.95, kv_grow: float = 0.90, cooldown_s: float = 30.0, preempt_cut_s: float = 10.0, log_s: float = 60.0):
        if configured < 1:
            raise ContractError("a rollout client limit must be positive")
        self.url, self.configured = url, configured
        self.read_metrics, self.poll_s, self.waiting_threshold, self.clock = read_metrics, poll_s, waiting_threshold, clock
        self.kv_high, self.kv_grow, self.cooldown_s, self.preempt_cut_s, self.log_s = kv_high, kv_grow, cooldown_s, preempt_cut_s, log_s
        self._condition = threading.Condition()
        self._active = self._next_refresh = 0
        self._refreshing = False
        self._preemptions: float | None = None
        self._estimate_seen = False
        self._last_backoff = self._last_cut = self._last_grow = -math.inf
        self.saturated_at: int | None = None
        self._next_log = 0.0
        self.peak_active = 0
        self.backoffs = 0
        self.metric_failures = 0
        self.last_sample: dict[str, float] = {}
        self.limit = configured

    @property
    def active(self) -> int:
        with self._condition:
            return self._active

    def _fetch(self):
        """Read and parse /metrics; returns a tuple or the exception. No lock held."""
        try:
            raw = self.read_metrics().get("text", "")
            samples = vllm_metrics(raw)
            running, waiting = samples["vllm:num_requests_running"], samples["vllm:num_requests_waiting"]
            config = samples["vllm:cache_config_info"]
            preemptions = samples["vllm:num_preemptions_total"]
            if not isinstance(running, (int, float)) or not isinstance(waiting, (int, float)) or not isinstance(config, dict) or not isinstance(preemptions, (int, float)):
                raise ValueError("queue metrics are incomplete")
            kv = samples.get("vllm:kv_cache_usage_perc", samples.get("vllm:gpu_cache_usage_perc"))
            kv = float(kv) if isinstance(kv, (int, float)) else None
            floor = math.ceil(config.get("kv_cache_max_concurrency", 0.0))
            if floor < 1:
                # Older builds can report only the raw cache token count.
                tokens = config.get("kv_cache_size_tokens")
                if tokens is None and "num_gpu_blocks" in config and "block_size" in config:
                    tokens = config["num_gpu_blocks"] * config["block_size"]
                if tokens is None:
                    raise ValueError("cache concurrency is absent")
                # A modest 4K-token floor estimate, not a worst-case cap.
                floor = max(1, math.ceil(tokens / 4096))
            if running < 0 or waiting < 0:
                raise ValueError("negative queue depth")
            return (float(running), float(waiting), kv, float(preemptions), int(floor))
        except Exception as exc:  # noqa: BLE001 - metrics never fail a seat
            return exc

    def _apply(self, sample) -> None:
        """Update the limit from one sample. Caller holds the condition."""
        if isinstance(sample, Exception):
            self.metric_failures += 1
            if not self._estimate_seen:
                self.limit = self.configured  # metrics never worked: configured clients, as before
            return  # transient failure: hold the current limit (never jump to configured)
        running, waiting, kv, preemptions, floor = sample
        now = self.clock()
        self.last_sample = {"running": running, "waiting": waiting, "kv": -1.0 if kv is None else kv}
        preempted = self._preemptions is not None and preemptions > self._preemptions
        self._preemptions = preemptions
        base = min(self.configured, floor)
        if not self._estimate_seen:
            self.limit = base
            self._estimate_seen = True
        capacity = max(base, int(running) + self.waiting_threshold)
        kv_hot = kv is not None and kv > self.kv_high
        if preempted and now - self._last_cut >= self.preempt_cut_s:
            self.limit = max(base, min(self.limit, capacity, int(running * 0.9)))
            self._last_cut = self._last_backoff = now
            self.backoffs += 1
            self.saturated_at = capacity
        elif waiting > 0 or kv_hot or preempted:
            # The engine's real concurrency is what it schedules: never queue work behind it.
            if self.limit > capacity:
                self.backoffs += 1
            self.limit = max(base, min(self.limit, capacity))
            self._last_backoff = now
            self.saturated_at = capacity
        elif (kv is None or kv < self.kv_grow) and now - self._last_backoff >= self.cooldown_s:
            # Additive, slow growth (+1 per poll, about 30 a minute): KV usage lags
            # admission by minutes as sequences lengthen, so multiplicative growth
            # overshoots. Above the last capacity seen at saturation: +1 per 10 s.
            if self.saturated_at is None or self.limit < self.saturated_at or now - self._last_grow >= 10.0:
                self.limit = min(self.configured, self.limit + 1)
                self._last_grow = now
        if now >= self._next_log:
            self._next_log = now + self.log_s
            print(f"kvadapt {self.url}: limit {self.limit} active {self._active} peak {self.peak_active} running {int(running)} waiting {int(waiting)} kv {'na' if kv is None else round(kv, 3)} backoffs {self.backoffs}", file=sys.stderr, flush=True)

    def _refresh(self) -> None:
        sample = self._fetch()
        with self._condition:
            self._apply(sample)
            self._condition.notify_all()

    def __enter__(self):
        with self._condition:
            while True:
                now = self.clock()
                if now >= self._next_refresh and not self._refreshing:
                    self._next_refresh = now + self.poll_s
                    self._refreshing = True
                    self._condition.release()
                    try:
                        sample = self._fetch()
                    finally:
                        self._condition.acquire()
                        self._refreshing = False
                    self._apply(sample)
                    self._condition.notify_all()
                if self._active < self.limit:
                    break
                self._condition.wait(timeout=max(0.001, min(self.poll_s, self._next_refresh - self.clock())))
            self._active += 1
            if self._active > self.peak_active:
                self.peak_active = self._active
            return self

    def __exit__(self, exc_type, exc, traceback):
        with self._condition:
            self._active -= 1
            self._condition.notify()


RolloutResult = tuple[str, int, int, tuple[str, bool] | None]


def socket_room(sockets: int, spare: int) -> int:
    """Raise the soft open-file limit and return room for rollout sockets."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return sockets
    wanted = sockets + spare
    reachable = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    if reachable > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (reachable, hard))
            soft = reachable
        except (OSError, ValueError):
            pass
    return max(0, soft - spare)


@dataclass(frozen=True)
class ServeSettings:
    """Local serving knobs. None of them changes a score."""

    first_port: int = 8100
    start_timeout_s: float = 1800.0
    clients_per_server: int | None = None
    admin_sockets_per_server: int = 8
    retries: int = 2
    spare_files: int = 512
    free_limit_mib: int = 1024
    free_timeout_s: float = 120.0
    grade_tries: int = 3
    rollout_timeout_s: float | None = None


def rollout_timeout(settings: ServeSettings, params: Params) -> float:
    """Execution-only: params_hash and sampling are unchanged (AFF-145).

    Four hours admits a full 65,536-token reply on the slower admitted GPUs.
    The explicit settings value takes precedence over the process environment;
    neither is ever below the published request budget.
    """
    if getattr(settings, "rollout_timeout_s", None) is not None:
        configured = settings.rollout_timeout_s
    else:
        raw = os.environ.get("SN120_ROLLOUT_TIMEOUT_S", "14400")
        try:
            configured = float(raw)
        except ValueError as exc:
            raise InfraError("SN120_ROLLOUT_TIMEOUT_S must be a positive finite number of seconds") from exc
    if not math.isfinite(configured) or configured <= 0:
        raise InfraError("the rollout timeout must be a positive finite number of seconds")
    return max(float(params.eval_time_budget_s), float(configured))


class RolloutTimeout(InfraError):
    """An incomplete sample is an infrastructure failure, never a failed rollout."""


def lora_table(params: Params, batches: int = 0) -> int:
    """The ticket fixes --max-loras for the whole round, on every box."""
    if not 0 <= batches <= params.max_loras_per_box:
        raise ContractError("the batches of a look must be inside max_loras_per_box")
    return batches or params.max_loras_per_box




# Tuned vLLM flags for Qwen/Qwen4-35B-A3B (measured 2026-12-18 with vllm/vllm-openai:qwen4).
# MTP speculative decoding plus the NVFP4 KV cache was the fastest config that kept reasoning,
# code and tool-call output correct (~5,500 output tok/s at concurrency 64 on the merged checkpoint).
QWEN4_SPECULATIVE_CONFIG = '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
QWEN4_VLLM_IMAGE = "vllm/vllm-openai:qwen4"


def is_qwen4_checkpoint(base_dir: str) -> bool:
    """True when ``base_dir/config.json`` names the Qwen4 MoE architecture."""
    try:
        cfg = json.loads((Path(base_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    types = (str(cfg.get("model_type") or ""), str(text.get("model_type") or ""))
    archs = [str(a) for a in (cfg.get("architectures") or ())]
    return any(t.startswith("qwen4") for t in types) or any(a.startswith("Qwen4") for a in archs)


def qwen4_server_flags(argv: list[str]) -> list[str]:
    """Apply the Qwen4 serving flags (MTP-3 + NVFP4 KV + indexer FP8, trust_remote_code) to ``argv``.

    The Run 1 params carry kv_cache_dtype fp8, so an existing ``--kv-cache-dtype`` is replaced by nvfp4
    (the verified winning config), not kept.
    """
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == "--kv-cache-dtype":
            skip = True
            continue
        if a.startswith("--kv-cache-dtype="):
            continue
        out.append(a)
    out += ["--kv-cache-dtype", "nvfp4"]
    if "--trust-remote-code" not in out:
        out.append("--trust-remote-code")
    if "--reasoning-parser" not in out:
        out += ["--reasoning-parser", "qwen4"]
    if "--tool-call-parser" not in out:
        out += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen4"]
    if not any(a.startswith("--attention-config") for a in out):
        out += ["--attention-config.indexer_kv_dtype", "fp8"]
    if "--speculative-config" not in out:
        out += ["--speculative-config", QWEN4_SPECULATIVE_CONFIG]
    if "--gpu-memory-utilization" not in out:
        out += ["--gpu-memory-utilization", "0.90"]
    return out

def server_argv(
    base_dir: str,
    port: int,
    params: Params,
    max_seqs: int | None = None,
    max_loras: int | None = None,
    *,
    model_name: str = NULL_MODEL,
    merged: bool | None = None,
) -> list[str]:
    rank = params.recipe.bound("rank")
    max_rank = int(rank.high) if rank else params.recipe.rank
    max_seqs = params.max_num_seqs if max_seqs is None else max_seqs
    merged = params.eval_merged if merged is None else merged
    if merged and not params.eval_merged:
        raise ContractError("a merged-model server requires eval_merged")
    argv = [
        *(sys.executable, "-m", "vllm.entrypoints.openai.api_server"),
        *("--model", base_dir, "--served-model-name", model_name),
        *("--host", "127.0.0.1", "--port", str(port)),
        *("--dtype", params.dtype, *(("--kv-cache-dtype", params.kv_cache_dtype) if params.kv_cache_dtype != "auto" else ()), "--max-model-len", str(params.max_context_tokens)),
        *(("--enable-prefix-caching", "--enable-lora", "--max-num-seqs", str(max_seqs)) if not merged else ("--enable-prefix-caching", "--max-num-seqs", str(max_seqs))),
        *((("--max-loras", str(max_loras or lora_table(params)), "--max-lora-rank", str(max_rank))) if not merged else ()),
        *("--limit-mm-per-prompt", '{"image":0,"video":0}'),
    ]
    if is_qwen4_checkpoint(base_dir):
        argv = qwen4_server_flags(argv)
    return argv


def server_env(gpu: int, work_dir: Path) -> dict[str, str]:
    cache = work_dir / "vllm-cache" / f"gpu{gpu}"
    names = {"VLLM_CACHE_ROOT": "vllm", "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "inductor"}
    for name in names.values():
        (cache / name).mkdir(parents=True, exist_ok=True)
    env = gpu_env([gpu])
    env.update({key: str(cache / name) for key, name in names.items()})
    env.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    return env


WORKER_DIED = "worker-died"


def box_fault(grade: Any) -> bool:
    return getattr(grade, "machine_cause", None) == WORKER_DIED


def chat_body(model: str, messages: list[dict[str, str]], seed: int, params: Params) -> dict:
    return {
        "model": model,
        "messages": messages,
        "seed": seed,
        "max_tokens": params.max_output_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "top_k": params.top_k,
        "skip_special_tokens": False,
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    }


def read_reply(reply: dict) -> tuple[str, bool]:
    choice = reply["choices"][0]
    text, reason = choice["message"].get("content"), choice.get("finish_reason")
    if reason == "length":
        if text is None:
            text = ""
        elif not isinstance(text, str):
            raise ValueError(f"unexpected reply: finish_reason {reason!r}")
        return text, True
    if reason == "stop":
        if not isinstance(text, str):
            raise ValueError(f"unexpected reply: finish_reason {reason!r}")
        if text.endswith(END_OF_TURN):
            text = text[: -len(END_OF_TURN)]
        return text, False
    raise ValueError(f"unexpected reply: finish_reason {reason!r}")


def written_facts(written: Sequence[tuple[int, float]]) -> dict[str, Any]:
    longest = max(written, key=lambda pair: pair[1], default=(0, 0.0))
    tokens = [count for count, _ in written]
    return {"output_tokens": sum(tokens), "longest_rollout_s": longest[1], "longest_rollout_tokens": longest[0], "most_output_tokens": max(tokens, default=0)}


def execution_facts(request: EvalRequest, settings: ServeSettings) -> dict[str, float]:
    """Runtime-only execution facts; deliberately not part of the contract."""
    return {"rollout_timeout_s": rollout_timeout(settings, request.params)}


def rollout_facts(settings, params: Params) -> dict[str, float]:
    """The same fact for runners whose small test doubles have partial settings."""
    return {"rollout_timeout_s": rollout_timeout(ServeSettings(rollout_timeout_s=getattr(settings, "rollout_timeout_s", None)), params)}


class VllmEvaluator:
    def __init__(
        self,
        store: ObjectStore,
        config: BoxConfig,
        pool: TaskPool,
        grader: Grader,
        *,
        spawn: Spawn = Child,
        http: Http | None = None,
        gpus_free: Callable[[int, float], None] = wait_gpus_free,
        settings: ServeSettings = ServeSettings(),
        sleep: Callable[[float], None] = time.sleep,
        room: Callable[[int, int], int] = socket_room,
        fold_input: FoldInput = unchanged,
    ):
        self.store, self.config, self.pool, self.grader, self.fold_input = store, config, pool, grader, fold_input
        self.spawn, self.gpus_free, self.settings, self.sleep, self.room = spawn, gpus_free, settings, sleep, room
        self.http = CancellableHttp() if http is None else http
        self._inflight: dict[str, AdaptiveInFlight] = {}
        self.resident = Resident(store, config.work_dir)
        self._servers: list[Process] = []
        self._urls: list[str] = []
        self._head: HeadVersion | None = None
        self._table = 0
        self._loaded: set[str] = set()
        self._stream_lock = threading.Lock()
        self._solo_servers: dict[int, Process] = {}
        self._solo_server_clients: dict[int, int] = {}
        self._solo_urls: dict[int, str] = {}
        self._solo_loaded: dict[int, set[str]] = {}
        self._solo_models: dict[int, str] = {}
        self._solo_base_dirs: dict[int, str] = {}
        self._merged_lock = threading.Lock()
        self._merged_reserved: dict[str, int] = {}
        self._solo_start_locks: dict[int, threading.Lock] = {}
        self._solo_lock = threading.RLock()
        self._rollout_failures: dict[tuple[str, int, int], Counter[str]] = {}
        self._solo_clients: int | None = None
        self._grader_lock = threading.Lock()
        self._grader_failure = False
        self._grade_lock = threading.Lock()
        # Side-effect-only public rollout spool. It is not read by any scoring path.
        self.capture: RolloutCapture | None = RolloutCapture(config.work_dir / "rollouts", pool)
        self._round_head: HeadVersion | None = None
        self._confirming_parent: HeadVersion | None = None

    def begin_round(self, ticket: RoundTicket) -> None:
        """Retain the new head and one old parent through this round's confirming settlement."""
        self._rollout_failures.clear()
        self._round_head = ticket.head
        self._confirming_parent = ticket.parent.manifest.head if ticket.parent is not None and ticket.parent.manifest is not None else None

    def score_parent(self, ticket: RoundTicket, deadline: int = 0) -> tuple[str, ...]:
        """Fresh parent samples on every solo GPU, matched to the new-head null samples."""
        started = time.monotonic()
        served = started
        jobs = [("parent", sample, index) for sample in range(ticket.params.null_samples) for index in range(len(ticket.draw.task_ids))]
        replies: list[tuple[str, bool] | None] = [None] * len(jobs)
        servers: dict[int, str] = {}
        error = None
        # Parent rollout archives are optional. Do not send an extra model through the existing head/winner archiver.
        capture, self.capture = self.capture, None
        try:
            if ticket.parent is None or ticket.parent.manifest is None:
                raise InfraError("the pinned parent manifest is unavailable")
            if not ticket.params.eval_merged:
                raise InfraError("production parent confirmation requires merged-model evaluation")
            parent = ticket.parent.manifest.head
            base_dir = resident_parent_base(self.resident, ticket.parent.manifest)

            def start(gpu: int) -> tuple[int, str | None, Exception | None]:
                try:
                    # The candidate count/table is unchanged. A failed card does not discard its healthy peers.
                    return gpu, self._serve_one(parent, ticket.params, len(ticket.entries), gpu, model="parent", base_dir=base_dir), None
                except Exception as exc:  # noqa: BLE001 - remaining servers can still complete the identical draw
                    return gpu, None, exc

            with ThreadPoolExecutor(ticket.params.n_gpus) as threads:
                started_servers = threads.map(start, range(ticket.params.n_gpus))
                for gpu, url, startup_error in started_servers:
                    if startup_error is not None:
                        print(f"parent vLLM server on GPU {gpu} failed to start: {type(startup_error).__name__}: {startup_error}", file=sys.stderr, flush=True)
                    elif url is not None:
                        servers[gpu] = url
            served = time.monotonic()
            if not servers:
                raise InfraError("no parent vLLM server started for confirmation")
            request = EvalRequest(ticket.round_id, parent, (), ticket.draw.task_ids, ticket.draw.round_seed, 0,
                                  ticket.params, deadline, len(ticket.entries))
            written: list[tuple[int, float]] = []
            work: queue.Queue[tuple[int, tuple[str, int, int]]] = queue.Queue()
            for position, job in enumerate(jobs):
                work.put((position, job))
            stop = threading.Event()

            def client(server: tuple[int, str]) -> None:
                _, url = server
                while not stop.is_set():
                    try:
                        position, job = work.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        replies[position] = self._rollout(request, url, job, written)
                    except _Deadline:
                        stop.set()
                        return

            clients = self._solo_clients or self.clients_for(ticket.params)
            workers = [server for server in servers.items() for _ in range(clients)]
            with ThreadPoolExecutor(len(workers)) as threads:
                list(threads.map(client, workers))
            if self.clock_expired(deadline) or any(reply is None for reply in replies):
                raise InfraError("the parent did not complete all samples on the full fresh draw")
            if any((server := self._solo_servers.get(gpu)) is None or not server.alive() for gpu in servers):
                raise InfraError("a parent vLLM server died during confirmation")
            codes = self._grade(request.task_ids, jobs, replies, request)
            return tuple("".join(codes["parent", sample, index] for index in range(len(ticket.draw.task_ids)))
                         for sample in range(ticket.params.null_samples))
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.capture = capture
            try:
                log_phase(
                    self.config.work_dir, "parent_eval", round_id=ticket.round_id, n_gpus=len(servers),
                    total=len(jobs), finished=sum(reply is not None for reply in replies),
                    wall_s=time.monotonic() - started, serve_s=served - started,
                    deadline_left_s=deadline - time.time() if deadline else None, error=error,
                    rollout_timeout_s=rollout_timeout(self.settings, ticket.params),
                )
            except Exception:  # noqa: BLE001 - an operator log cannot change the outcome
                pass

    @staticmethod
    def clock_expired(deadline: int) -> bool:
        return bool(deadline and time.time() >= deadline)

    def _reset_grader(self) -> None:
        """Discard every worker after a failure; the next round starts clean."""
        reset = getattr(self.grader, "reset", None)
        if reset is not None:
            reset()
        else:
            closer = getattr(self.grader, "close", None)
            if closer is not None:
                closer()
        self._grader_failure = False

    def clients_for(self, params: Params) -> int:
        """The serving parameter, unless a caller supplies a local test override."""
        return params.max_num_seqs if self.settings.clients_per_server is None else self.settings.clients_per_server

    def solo_client_budget(self, n_gpus: int, max_clients: int) -> int:
        """Raise NOFILE before solo starts, then share the reachable socket room.

        The reserve covers grader pipes, log/store files, and the process's
        existing descriptors. Each server also has an admin allowance for
        health and LoRA loads that must not compete with rollout sockets.
        """
        if n_gpus < 1:
            raise ContractError("solo evaluation needs at least one GPU")
        admin = n_gpus * self.settings.admin_sockets_per_server
        room = self.room(n_gpus * max_clients + admin, admin + self.settings.spare_files)
        if room < admin + n_gpus:
            raise InfraError(f"the open file limit leaves {room} descriptors for solo evaluation; {admin + n_gpus} are needed for one client and admin calls per GPU")
        return max(1, min(max_clients, (room - admin) // n_gpus))

    def _grade_batch(self, jobs: Sequence[tuple[Any, str, bool]]) -> list[Any]:
        """One pool caller at a time, even with independent solo GPU workers."""
        with self._grader_lock:
            if self._grader_failure:
                self._reset_grader()
            try:
                grades = self.grader.grade_many(jobs)
            except BaseException:
                self._grader_failure = True
                raise
            if len(grades) != len(jobs):
                self._grader_failure = True
                raise InfraError("the grader returned a wrong number of grades")
            return grades

    def _prepare(self, request: EvalRequest) -> tuple[list[str], int, int]:
        params = request.params
        if params.eval_merged:
            raise InfraError("eval_merged requires the solo merged-model evaluator; streaming and block LoRA serving are refused")
        check_pins(self.config.image_digest, params)
        if any(lora.head_version_id != request.head.version_id for lora in request.loras):
            raise ContractError("a LoRA of this look was trained on another head")
        models = [NULL_MODEL, *(lora.lora_hash for lora in request.loras)]
        table = lora_table(params, request.batches)
        if len(set(models)) != len(models) or len(request.loras) > table:
            raise ContractError("the LoRAs of a look must be distinct and inside the LoRA table of its round")
        clients = params.n_gpus * self.clients_for(params)
        room = self.room(clients, self.settings.spare_files)
        if room < clients:
            raise InfraError(f"the open file limit of this process has room for {room} sockets; a look holds {clients}. Raise the limit (ulimit -n) and start run again")
        self._serve(request.head, params, table)
        fresh = [(lora.lora_hash, str(self.resident.tree(lora.prefix, lora.lora_hash))) for lora in request.loras if lora.lora_hash not in self._loaded]

        def load(url: str) -> None:
            cards = self._call(url + "/v1/models", None, 60.0).get("data")
            held = {card.get("id") for card in cards if isinstance(card, dict)} if isinstance(cards, list) else set()
            for name, path in fresh:
                if name not in held:
                    self._call(url + "/v1/load_lora_adapter", {"lora_name": name, "lora_path": path}, 600.0)

        with ThreadPoolExecutor(len(self._urls)) as threads:
            list(threads.map(load, self._urls))
        self._loaded.update(name for name, _ in fresh)
        return models, table, clients

    def _rollout(self, request: EvalRequest, url: str, job: tuple[str, int, int], written: list[tuple[int, float]]) -> tuple[str, bool] | None:
        model, sample, index = job
        failures = getattr(self, "_rollout_failures", None)
        if failures is None:
            self._rollout_failures = failures = {}
        task = request.task_ids[index]
        body = chat_body(model, self.pool.task(task).messages(), rollout_seed(request.round_seed, task, sample), request.params)
        for attempt in range(self.settings.retries + 1):
            if attempt:  # Dec 11 2026: short backoff between the published tries so a briefly saturated engine can recover
                pause = min(30.0, 5.0 * (2 ** (attempt - 1)))
                if request.deadline:
                    pause = min(pause, max(0.0, request.deadline - time.time() - 1.0))
                time.sleep(pause)
            budget = rollout_timeout(self.settings, request.params)
            if request.deadline:
                budget = min(budget, request.deadline - time.time())
                if budget <= 0:
                    raise _Deadline()
            try:
                with (getattr(self, "_inflight", {}).get(url) or contextlib.nullcontext()):
                    sent = time.monotonic()
                    if request.deadline:
                        budget = min(budget, request.deadline - time.time())
                        if budget <= 0:
                            raise _Deadline()
                    reply = self.http(url + "/v1/chat/completions", body, budget)
                result = read_reply(reply)
                usage = reply.get("usage")
                reason = "length" if result[1] else "stop"  # read_reply already validated the finish reason

                tokens = int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0
                written.append((tokens, time.monotonic() - sent))
                if self.capture is not None:
                    try:
                        result = self.capture.reply(request, job, result[0], result[1], tokens, reason)
                    except Exception as exc:  # noqa: BLE001 - metadata capture is never a failed model request
                        print(f"public rollout reply capture failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                return result
            except _Deadline:
                raise
            except HttpError as exc:
                with self._solo_lock:
                    self._rollout_failures.setdefault(job, Counter())["http"] += 1
                print(f"rollout try {attempt + 1} failed: model {model[:12]}, sample {sample}, task index {index}: HTTP {exc.status}", file=sys.stderr, flush=True)
                if exc.status < 500:
                    return None
            except _Cancelled:
                return None
            except TimeoutError as exc:
                # Check the wall clock first: a request whose socket timeout and
                # the round deadline race still follows the existing _Deadline path.
                if self.clock_expired(request.deadline):
                    raise _Deadline() from exc
                with self._solo_lock:
                    self._rollout_failures.setdefault(job, Counter())["timeout"] += 1
                error = RolloutTimeout(f"rollout timed out without a complete sample: model {model[:12]}, sample {sample}, task index {index}; retrying would substitute a different sample")
                print(f"rollout infrastructure failure: {error}: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)
                raise error from exc
            except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
                if model in getattr(self.http, "_cancelled", set()):
                    return None
                with self._solo_lock:
                    self._rollout_failures.setdefault(job, Counter())["http"] += 1
                print(f"rollout try {attempt + 1} failed: model {model[:12]}, sample {sample}, task index {index}: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)
        return None

    def _cut(self, request: EvalRequest, started: float, served: float, models: list[str], table: int, written: list[tuple[int, float]], jobs: int, finished: int) -> InfraError:
        cut = {"serve_s": served - started, "generate_s": time.monotonic() - served, "wall_s": time.monotonic() - started}
        cut.update(models=len(models), tasks=len(request.task_ids), rollouts=jobs, finished=finished, reply_cap=request.params.max_output_tokens, max_loras=table, open_files_limit=resource.getrlimit(resource.RLIMIT_NOFILE)[0])
        try:
            log_phase(self.config.work_dir, "eval_cut", round_id=request.round_id, look=request.look, n_gpus=len(self._urls), **cut, **execution_facts(request, self.settings), **written_facts(written))
        except Exception:  # noqa: BLE001 - an operator log cannot change the outcome
            pass
        return InfraError("the round's time limit passed during this chunk; an unfinished chunk is not scored")

    def evaluate(self, request: EvalRequest) -> EvalChunk:
        """The original block seam: generation, then one grading call."""
        started, written = time.monotonic(), []
        models, table, clients = self._prepare(request)
        params, tasks = request.params, request.task_ids
        served = time.monotonic()
        jobs = [(model, sample, index) for model in models for sample in range(samples_for_model(params, model)) for index in range(len(tasks))]
        deadline_hit = False

        def rollout(job: tuple[str, int, int]) -> tuple[str, bool] | None:
            nonlocal deadline_hit
            try:
                return self._rollout(request, self._urls[job[2] % len(self._urls)], job, written)
            except _Deadline:
                deadline_hit = True
                return None

        with ThreadPoolExecutor(clients) as threads:
            replies = list(threads.map(rollout, jobs))
        if not all(server.alive() for server in self._servers):
            self.close()
            raise InfraError("a vLLM server died during the look; nothing of it can be scored")
        if deadline_hit:
            raise self._cut(request, started, served, models, table, written, len(jobs), sum(reply is not None for reply in replies))
        generated = time.monotonic()
        codes = self._grade(tasks, jobs, replies, request)
        outcomes = {model: tuple("".join(codes[model, sample, index] for index in range(len(tasks))) for sample in range(samples_for_model(params, model))) for model in models}
        times = {"serve_s": served - started, "generate_s": generated - served, "grade_s": time.monotonic() - generated, "wall_s": time.monotonic() - started}
        counts = {"models": len(models), "tasks": len(tasks), "rollouts": len(jobs), "capped": sum(code == CAP for code in codes.values()), "n_gpus": len(self._urls), "max_loras": table, "open_files_limit": resource.getrlimit(resource.RLIMIT_NOFILE)[0]}
        log_phase(self.config.work_dir, "eval", round_id=request.round_id, look=request.look, **times, **counts, **execution_facts(request, self.settings), **written_facts(written))
        return EvalChunk(look=request.look, task_ids=tasks, outcomes=outcomes, image_digest=self.config.image_digest)

    def solo_worker(self, ticket, trained, deadline, gpu):
        from .solo import SoloWorker

        return SoloWorker(self, ticket, trained, deadline, gpu)

    def build_merged(self, round_id: str, head: HeadVersion, lora, params: Params, gpu: int):
        """Build one candidate's base after training, using the install arithmetic.

        A fixed-order build runs in a spawned child: its CUDA context must not
        remain in the controller and trip the next free-GPU check.
        """
        import shutil

        from .. import layout
        from .merged import candidate_fold_settings, candidate_in_child

        if not params.eval_merged:
            raise InfraError("a merged candidate can only be built with eval_merged")
        kernel, threads = candidate_fold_settings()
        base_dir = self.fold_input(self.resident.tree(layout.public_base_prefix(head.base_hash), head.base_hash), head)
        master_dir = self.resident.tree(layout.public_master_prefix(head.base_fp32_master_digest), head.base_fp32_master_digest)
        lora_dir = self.resident.tree(lora.prefix, lora.lora_hash)
        out = self.config.work_dir / "merged-candidates" / round_id / lora.lora_hash
        need = sum(file.stat().st_size for file in base_dir.rglob("*") if file.is_file())
        with self._merged_lock:
            reserved = self._merged_reserved.get(round_id, 0)
            self._merged_reserved[round_id] = reserved + need
        try:
            return candidate_in_child(
                master_dir, base_dir, lora_dir, lora.rank, out, kernel=kernel,
                device=f"cuda:{gpu}" if kernel == "fixed-order-v1" else "cpu",
                threads=threads, reserved=reserved,
            )
        except InfraError:
            raise
        except Exception as exc:
            raise InfraError(f"merged candidate build failed: {type(exc).__name__}: {exc}") from exc
        finally:
            with self._merged_lock:
                self._merged_reserved[round_id] -= need
            if not out.is_dir():
                shutil.rmtree(out, ignore_errors=True)

    def cleanup_merged(self, round_id: str) -> None:
        """Merged bases are round-local inputs; their hashes remain in the result."""
        import shutil

        shutil.rmtree(self.config.work_dir / "merged-candidates" / round_id, ignore_errors=True)
        with self._merged_lock:
            self._merged_reserved.pop(round_id, None)

    def _load_one(self, gpu: int, lora) -> None:
        """Load one adapter on one solo server, once per server lifetime."""
        if getattr(self, "_solo_models", {}).get(gpu, NULL_MODEL) != NULL_MODEL:
            raise InfraError("a runtime LoRA cannot be loaded on a merged-model server")
        if lora.lora_hash in self._solo_loaded.get(gpu, set()):
            return
        with self._solo_lock:
            if lora.lora_hash in self._solo_loaded.setdefault(gpu, set()):
                return
            url = self._solo_urls[gpu]
            path = str(self.resident.tree(lora.prefix, lora.lora_hash))
            self._call(url + "/v1/load_lora_adapter", {"lora_name": lora.lora_hash, "lora_path": path}, 600.0)
            self._solo_loaded[gpu].add(lora.lora_hash)

    def stream(
        self,
        request: EvalRequest,
        results: Callable[[str, int, int, str], None],
        eliminated: Callable[[str], bool] | None = None,
        done: Callable[[], bool] | None = None,
    ) -> int:
        """Stream every task, grade in order, and return completed blocks.

        There is one continuously fed queue per server, not a limit on queued
        work. A result callback runs only after every earlier result of that
        model has been graded. The return is the common completed-block
        prefix before the deadline, or before all live models finished.
        """
        with self._stream_lock:
            return self._stream(request, results, eliminated or (lambda model: False), done or (lambda: False))

    def _stream(self, request: EvalRequest, results: Callable[[str, int, int, str], None], eliminated: Callable[[str], bool], done: Callable[[], bool]) -> int:
        started, written = time.monotonic(), []
        models, table, clients = self._prepare(request)
        if hasattr(self.http, "reset"):
            self.http.reset()  # type: ignore[attr-defined]
        params, tasks = request.params, request.task_ids
        queues = [queue.Queue() for _ in self._urls]
        replies: queue.Queue[tuple[str, object]] = queue.Queue()
        stop = threading.Event()
        cut = threading.Event()
        dropped = {model for model in models if eliminated(model)}
        jobs = [(model, sample, index) for model in models if model not in dropped for sample in range(samples_for_model(params, model)) for index in range(len(tasks))]
        unfinished = set(jobs)
        for gpu, target in enumerate(queues):
            for job in jobs:
                if job[2] % len(queues) == gpu:
                    target.put(job)

        def cancel(model: str) -> None:
            if model not in dropped:
                dropped.add(model)
                if hasattr(self.http, "cancel"):
                    self.http.cancel(model)  # type: ignore[attr-defined]

        for model in tuple(dropped):
            if hasattr(self.http, "cancel"):
                self.http.cancel(model)  # type: ignore[attr-defined]

        def worker(gpu: int) -> None:
            try:
                while not stop.is_set():
                    try:
                        job = queues[gpu].get_nowait()
                    except queue.Empty:
                        return
                    model, sample, index = job
                    if eliminated(model) or (done() and model == NULL_MODEL):
                        cancel(model)
                        unfinished.discard(job)
                        replies.put(("reply", (gpu, (model, sample, index, None))))
                        continue
                    try:
                        reply = self._rollout(request, self._urls[gpu], job, written)
                        replies.put(("reply", (gpu, (model, sample, index, reply))))
                    except _Deadline:
                        unfinished.discard(job)
                        replies.put(("reply", (gpu, (model, sample, index, None))))
                        stop.set()
                        cut.set()
                        return
                    except Exception as exc:  # noqa: BLE001 - a request thread may never silently lose a job
                        failures.append(exc)
                        stop.set()
                        replies.put(("reply", (gpu, (model, sample, index, None))))
                        return
                    if eliminated(model):
                        cancel(model)
            finally:
                replies.put(("exit", gpu))

        failures: list[Exception] = []
        pending = set(jobs)
        next_result = {(model, sample): 0 for model in models for sample in range(samples_for_model(params, model))}
        ordered: dict[tuple[str, int, int], tuple[str, bool] | None] = {}
        codes: dict[tuple[str, int, int], str] = {}
        cancelled: set[tuple[str, int, int]] = set()
        served = time.monotonic()
        # A server has its own clients_per_server threads. Its own queue is
        # shared by those threads; no task waits for an unrelated GPU's tail.
        threads = [
            threading.Thread(target=worker, args=(gpu,), name=f"eval-gpu-{gpu}-{client}", daemon=True)
            for gpu in range(len(queues))
            for client in range(self.clients_for(params))
        ]
        for thread in threads:
            thread.start()
        completed_workers = 0
        common = 0
        # A cancelled job needs no grade. Each worker announces its own exit
        # through the reply queue, so cancellation never leaves a lost waiter.
        deadline_hit = False
        finished = 0
        while completed_workers < len(threads):
            if done():
                stop.set()
                cancel(NULL_MODEL)
            for model in models:
                if eliminated(model):
                    cancel(model)
            kind, item = replies.get()
            if kind == "exit":
                completed_workers += 1
                continue
            if failures:
                # Drain worker exits, but never grade the None placeholder of
                # a failed request (especially a non-retryable rollout timeout).
                continue
            gpu, result = item
            model, sample, index, reply = result
            job = (model, sample, index)
            if model in dropped or eliminated(model) or (done() and model == NULL_MODEL):
                cancel(model)
                cancelled.add(job)
                pending.discard(job)
                unfinished.discard(job)
                continue
            pending.discard(job)
            unfinished.discard(job)
            if request.deadline and time.time() >= request.deadline and (unfinished or ordered):
                deadline_hit = True
                cut.set()
                stop.set()
            finished += reply is not None
            ordered[job] = reply
            key = (model, sample)
            while (model, sample, next_result[key]) in ordered:
                current = (model, sample, next_result[key])
                outcome = self._grade(tasks, [current], [ordered.pop(current)], request)[current]
                results(model, sample, current[2], outcome)
                if done():
                    stop.set()
                if eliminated(model):
                    cancel(model)
                    # The decision is made from the exact look prefix. Any
                    # later result for this model is now discarded.
                    for later in tuple(ordered):
                        if later[0] == model:
                            ordered.pop(later)
                            cancelled.add(later)
                    break
                codes[current] = outcome
                next_result[key] += 1
            common = self._common_prefix(codes, dropped, models, len(tasks), params.eval_chunk_tasks, params)
            if common == len(tasks) or (not unfinished and not ordered):
                # Cancelled jobs no longer constrain the shared prefix.
                # Other live models continue to fill every server.
                stop.set()
        stop.set()
        for thread in threads:
            thread.join()
        if not all(server.alive() for server in self._servers):
            self.close()
            raise InfraError("a vLLM server died during the stream; nothing of it can be scored")
        if failures:
            raise InfraError(f"a request worker failed: {failures[0]}") from failures[0]
        stopped_deadline = cut.is_set() or bool(request.deadline and time.time() >= request.deadline and (unfinished or ordered or deadline_hit))
        if stopped_deadline:
            # Complete blocks remain valid; the unfinished tail is discarded.
            # Log the cutoff for the operator without changing those codes.
            self._cut(request, started, served, models, table, written, len(jobs), finished)
        for model in models:
            for sample in range(samples_for_model(params, model)):
                if eliminated(model) or model in dropped:
                    continue
                for index in range(common):
                    if (model, sample, index) not in codes:
                        raise InfraError("the stream ended with a gap in a live model's completed prefix")
        counts = {"models": len(models), "tasks": len(tasks), "rollouts": len(jobs), "finished": finished, "completed_prefix": common, "cancelled": len(cancelled), "n_gpus": len(self._urls), "max_loras": table, "open_files_limit": resource.getrlimit(resource.RLIMIT_NOFILE)[0]}
        log_phase(self.config.work_dir, "eval_stream", round_id=request.round_id, wall_s=time.monotonic() - started, generate_s=time.monotonic() - served, serve_s=served - started, **counts, **execution_facts(request, self.settings), **written_facts(written))
        return common

    @staticmethod
    def _common_prefix(codes: dict[tuple[str, int, int], str], dropped: set[str], models: list[str], tasks: int, block: int, params: Params) -> int:
        live = [model for model in models if model not in dropped]
        prefix = 0
        for index in range(tasks):
            if all((model, sample, index) in codes for model in live for sample in range(samples_for_model(params, model))):
                prefix = index + 1
            else:
                break
        return prefix // block * block

    def _wait_one_gpu_free(self, gpu: int) -> None:
        """Wait for this GPU only, never for another GPU's active trainer."""
        def report() -> str:
            lines = [line for line in nvidia_smi().splitlines() if line.strip()]
            for line in lines:
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == gpu:
                    return line
            return "not-readable, not-readable"  # fail closed when this GPU is absent

        wait_gpus_free(self.settings.free_limit_mib, self.settings.free_timeout_s, report=report, sleep=self.sleep)

    def _limit_rollouts(self, url: str, configured: int) -> None:
        """Admission follows the live engine; bad metrics fail open."""
        if not hasattr(self, "_inflight"):
            self._inflight = {}
        self._inflight[url] = AdaptiveInFlight(url, configured, lambda: self.http(url + "/metrics", None, 5.0))
        self._inflight[url]._refresh()

    def _serve_one(self, head: HeadVersion, params: Params, table: int, gpu: int, model: str = NULL_MODEL, base_dir: Path | None = None) -> str:
        """Start or reuse exactly one GPU's server for one model, independent of its peers."""
        if model != NULL_MODEL and not params.eval_merged:
            raise ContractError("a candidate needs its own model directory in eval_merged mode")
        if params.eval_merged and model != NULL_MODEL and base_dir is None:
            raise InfraError("a merged candidate server needs its tested base directory")
        with self._solo_lock:
            start_lock = self._solo_start_locks.setdefault(gpu, threading.Lock())
        with start_lock:
            return self._start_one(head, params, table, gpu, model, base_dir)

    def _start_one(self, head: HeadVersion, params: Params, table: int, gpu: int, model: str = NULL_MODEL, base_dir: Path | None = None) -> str:
        """One GPU startup, without blocking startup or loading on its peers."""
        print(f"rollout timeout: {rollout_facts(self.settings, params)['rollout_timeout_s']} s (execution-only)", file=sys.stderr, flush=True)
        clients = self._solo_clients if self._solo_clients is not None else self.clients_for(params)
        with self._solo_lock:
            base_dir = base_dir or resident_head(self.resident, head)
            base_key = str(base_dir)
            models = getattr(self, "_solo_models", {})
            existing = self._solo_servers.get(gpu)
            if existing is not None and existing.alive() and self._head is not None and self._head.version_id == head.version_id and self._table == table and self._solo_server_clients.get(gpu) == clients and models.get(gpu, NULL_MODEL) == model and self._solo_base_dirs.get(gpu) == base_key:
                return self._solo_urls[gpu]
            self._solo_servers.pop(gpu, None)
            self._solo_server_clients.pop(gpu, None)
            self._solo_urls.pop(gpu, None)
            self._solo_base_dirs.pop(gpu, None)
            self._solo_loaded.pop(gpu, None)
            models.pop(gpu, None)
        if existing is not None:
            existing.stop()
        base_dir = base_dir or getattr(self, "fold_input", unchanged)(resident_head(self.resident, head), head)
        self._wait_one_gpu_free(gpu)
        logs = self.config.work_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        port = self.settings.first_port + gpu
        argv = server_argv(str(base_dir), port, params, clients, table, model_name=model, merged=params.eval_merged)
        # Spawning and the health wait are slow: never hold the shared Solo
        # lock while another GPU can start, load an adapter, or claim work.
        server = self.spawn(argv, server_env(gpu, self.config.work_dir), logs / f"vllm-{gpu}.log")
        url = f"http://127.0.0.1:{port}"
        with self._solo_lock:
            # A concurrent caller for this GPU may have installed a server
            # while this one was spawning. Never let the stale process win.
            if gpu in self._solo_servers:
                server.stop()
                existing = self._solo_servers[gpu]
                if existing.alive() and self._head is not None and self._head.version_id == head.version_id and self._table == table and self._solo_server_clients.get(gpu) == clients and getattr(self, "_solo_models", {}).get(gpu, NULL_MODEL) == model and self._solo_base_dirs.get(gpu) == base_key:
                    return self._solo_urls[gpu]
                self._solo_servers.pop(gpu, None)
                self._solo_server_clients.pop(gpu, None)
                self._solo_urls.pop(gpu, None)
                self._solo_base_dirs.pop(gpu, None)
                self._solo_loaded.pop(gpu, None)
                getattr(self, "_solo_models", {}).pop(gpu, None)
                existing.stop()
            self._head, self._table = head, table
            self._solo_servers[gpu] = server
            self._solo_server_clients[gpu] = clients
            self._solo_urls[gpu] = url
            self._solo_loaded[gpu] = set()
            models[gpu] = model
            self._solo_models = models
            self._solo_base_dirs[gpu] = base_key
        waited = 0.0
        while True:
            try:
                self.http(url + "/health", None, 10.0)
                self._limit_rollouts(url, clients)
                return url
            except (OSError, HttpError):
                if not server.alive() or waited >= self.settings.start_timeout_s:
                    server.stop()
                    with self._solo_lock:
                        if self._solo_servers.get(gpu) is server:
                            self._solo_servers.pop(gpu, None)
                            self._solo_server_clients.pop(gpu, None)
                            self._solo_urls.pop(gpu, None)
                            self._solo_base_dirs.pop(gpu, None)
                            self._solo_loaded.pop(gpu, None)
                            getattr(self, "_solo_models", {}).pop(gpu, None)
                    raise InfraError(f"the vLLM server at {url} did not start") from None
                self.sleep(5.0)
                waited += 5.0

    def close_one(self, gpu: int) -> None:
        with self._solo_lock:
            server = self._solo_servers.pop(gpu, None)
            url = self._solo_urls.pop(gpu, None)
            if url is not None:
                getattr(self, "_inflight", {}).pop(url, None)
            self._solo_server_clients.pop(gpu, None)
            self._solo_urls.pop(gpu, None)
            self._solo_base_dirs.pop(gpu, None)
            self._solo_loaded.pop(gpu, None)
            getattr(self, "_solo_models", {}).pop(gpu, None)
        if server is not None:
            server.stop()

    def close(self) -> None:
        servers, self._servers, self._urls, self._loaded = self._servers, [], [], set()
        getattr(self, "_inflight", {}).clear()
        head, self._head = self._head, None
        keep = {
            identity
            for item in (self._round_head, self._confirming_parent, head)
            if item is not None
            for identity in (item.base_hash, item.base_fp32_master_digest)
        }
        if self.capture is not None:
            self.capture.close()
        errors = []
        for group in (servers, list(self._solo_servers.values())):
            try:
                stop_all(group)
            except Exception as exc:  # noqa: BLE001 - release the other resources too
                errors.append(exc)
        self._solo_servers, self._solo_server_clients, self._solo_urls, self._solo_loaded = {}, {}, {}, {}
        self._solo_models = {}
        self._solo_base_dirs = {}
        self._solo_start_locks = {}
        self._solo_clients = None
        self._solo_scheduler = None
        try:
            self._reset_grader()
        except Exception as exc:  # noqa: BLE001 - a cache cleanup failure cannot mask this one
            errors.append(exc)
        if keep:
            try:
                self.resident.prune(keep)
            except Exception as exc:  # noqa: BLE001 - every close path is attempted
                errors.append(exc)
        if errors:
            raise InfraError(f"evaluator cleanup failed: {errors[0]}") from errors[0]

    def measure_kl(self, ticket, entries, null_outcomes, tested):
        from ..types import SCORED
        from .kl import KLRunner

        started = time.monotonic()
        try:
            return KLRunner(self.config, self.resident).measure(ticket, entries, null_outcomes, tested)
        except Exception as exc:  # a KL infrastructure fault is never a round crash or a win
            return {"entries": {entry.queue_pos: {"error": f"{type(exc).__name__}: {exc}"} for entry in entries if entry.status == SCORED},
                    "null": None, "wall_s": time.monotonic() - started}

    def _grade(self, tasks: Sequence[str], jobs: list, replies: list, request: EvalRequest | None = None) -> dict[tuple[str, int, int], str]:
        codes = {job: ERROR if reply is None else CAP for job, reply in zip(jobs, replies)}
        ended = [(job, reply[0]) for job, reply in zip(jobs, replies) if reply is not None and not reply[1]]
        recorded: dict[tuple[str, int, int], Any] = {}
        for _ in range(self.settings.grade_tries):
            try:
                grades = self._grade_batch([(self.pool.task(tasks[job[2]]), text, False) for job, text in ended])
            except Exception as exc:  # noqa: BLE001
                raise InfraError(f"the grader failed: {exc}") from exc
            if len(grades) != len(ended):
                raise InfraError("the grader returned a wrong number of grades")
            for (job, _), grade in zip(ended, grades):
                codes[job] = grade.code if grade.code in (PASS, FAIL, ERROR) else ERROR
                recorded[job] = grade
            ended = [item for item, grade in zip(ended, grades) if box_fault(grade)]
            if not ended:
                if self.capture is not None and request is not None:
                    try:
                        with self._grade_lock:
                            for job, reply in zip(jobs, replies):
                                self.capture.graded(request, job, reply, codes[job], recorded.get(job))
                    except Exception as exc:  # noqa: BLE001 - a data-export side effect never changes a score
                        print(f"public rollout capture failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                return codes
        raise InfraError(f"a grader worker died on {len(ended)} replies in every one of {self.settings.grade_tries} tries; the look is not scored")

    def _serve(self, head: HeadVersion, params: Params, table: int) -> None:
        if params.eval_merged:
            raise InfraError("eval_merged requires solo per-candidate servers; shared runtime-LoRA serving is refused")
        if self._head is not None and self._head.version_id == head.version_id and self._table == table:
            if all(server.alive() for server in self._servers):
                return
        self.close()
        base_dir = getattr(self, "fold_input", unchanged)(resident_head(self.resident, head), head)
        self.gpus_free(self.settings.free_limit_mib, self.settings.free_timeout_s)
        logs = self.config.work_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self._head, self._table = head, table
        for gpu in range(params.n_gpus):
            port = self.settings.first_port + gpu
            argv = server_argv(str(base_dir), port, params, self.clients_for(params), table)
            self._servers.append(self.spawn(argv, server_env(gpu, self.config.work_dir), logs / f"vllm-{gpu}.log"))
            self._urls.append(f"http://127.0.0.1:{port}")
        waited = 0.0
        for server, url in zip(self._servers, self._urls):
            while True:
                try:
                    self.http(url + "/health", None, 10.0)
                    self._limit_rollouts(url, self.clients_for(params))
                    break
                except (OSError, HttpError):
                    if not server.alive() or waited >= self.settings.start_timeout_s:
                        self.close()
                        raise InfraError(f"the vLLM server at {url} did not start") from None
                    self.sleep(5.0)
                    waited += 5.0

    def _call(self, url: str, body: dict | None, timeout_s: float) -> dict:
        try:
            return self.http(url, body, timeout_s)
        except (OSError, HttpError) as exc:
            raise InfraError(f"{url} failed: {exc}") from exc
