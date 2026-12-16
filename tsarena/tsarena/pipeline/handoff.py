"""Fast vLLM king weight handoff + non-blocking async R2 crown publisher.

Implements and benchmarks three paths for installing a newly merged king base
into running multi-LoRA vLLM servers:
  (i)   ``cold_restart``: stop vLLM, clear compile caches, restart on new dir.
  (ii)  ``warm_restart``: stop vLLM, keep persistent torch.compile / Inductor /
        vLLM CUDA-graph caches, restart on new dir.
  (iii) ``sleep_reload``: ``POST /sleep?level=2`` (frees GPU VRAM so GPU merge
        can run while vLLM sleeps) -> ``POST /wake_up?tags=weights`` ->
        ``POST /collective_rpc`` (``TsarenaWeightReloader.reload_weights_from_dir``)
        -> ``POST /wake_up?tags=kv_cache``, preserving CUDA graphs and LoRA slots.

Also provides ``AsyncCrownPublisher`` to move R2 artifact upload + crown
journal writes off the epoch critical path onto a durable background worker.

CLI: ``python -m tsarena.pipeline.handoff --base DIR --new-base DIR [--methods all]``
or ``run_pod.py bench-swap ...``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_SWAP_CACHE_DIR = Path("/root/ts/cache/swap-bench")
VALID_SWAP_METHODS = ("cold_restart", "warm_restart", "sleep_reload")


# ---- vLLM worker extension for in-place weight reload from a safetensors dir ----


class TsarenaWeightReloader:
    """vLLM worker extension (``--worker-extension-cls tsarena.pipeline.handoff.TsarenaWeightReloader``).

    Invoked via ``POST /collective_rpc`` with
    ``{"method": "reload_weights_from_dir", "args": ["/path/to/new_base"]}``.
    Streams safetensors shards from disk directly into ``model_runner.model.load_weights(...)``
    after ``/wake_up?tags=weights``, keeping compiled graphs and LoRA slots intact.
    """

    def reload_weights_from_dir(self, new_model_dir: str) -> dict[str, Any]:
        import torch
        from safetensors import safe_open

        t0 = time.perf_counter()
        model_path = Path(new_model_dir)
        shards = sorted(model_path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no .safetensors shards in {model_path}")

        # Update model_config pointer if present on worker / model_runner
        for owner in (self, getattr(self, "model_runner", None)):
            mc = getattr(owner, "model_config", None)
            if mc is not None and hasattr(mc, "model"):
                mc.model = str(model_path)

        loaded = 0

        def _weight_iter():
            nonlocal loaded
            for shard in shards:
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for name in f.keys():
                        loaded += 1
                        yield name, f.get_tensor(name)

        model = self.model_runner.model  # type: ignore[attr-defined]
        model.load_weights(_weight_iter())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {
            "ok": True,
            "model_dir": str(model_path),
            "shards": len(shards),
            "tensors_loaded": loaded,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }


# ---- HTTP helpers (stdlib-only, zero external deps) ----


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def wait_vllm_ready(base_url: str, *, timeout_s: float = 600.0, poll_s: float = 0.5) -> float:
    """Poll ``GET <base_url>/health`` until HTTP 200; returns elapsed seconds."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            code, _ = _http_request(health_url, method="GET", timeout=5.0)
            if code == 200:
                return time.perf_counter() - t0
            last_err = f"HTTP {code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(poll_s)
    raise TimeoutError(f"vLLM at {health_url} did not become ready within {timeout_s}s (last={last_err})")


def probe_vllm_completion(base_url: str, model_name: str = "base", *, timeout_s: float = 60.0) -> float:
    """Send one 1-token completion probe and return latency in seconds."""
    t0 = time.perf_counter()
    code, raw = _http_request(
        f"{base_url.rstrip('/')}/v1/completions",
        method="POST",
        body={"model": model_name, "prompt": "1+1=", "max_tokens": 2, "temperature": 0.0},
        timeout=timeout_s,
    )
    if code != 200:
        raise RuntimeError(f"completion probe failed HTTP {code}: {raw.decode('utf-8', 'replace')[:200]}")
    return time.perf_counter() - t0


# ---- vLLM process launcher / handle ----


@dataclasses.dataclass
class VllmServerHandle:
    """Tracks a managed vLLM server process and its launch parameters."""

    port: int
    gpu: int
    model_dir: Path
    model_name: str = "base"
    max_loras: int = 9
    max_lora_rank: int = 64
    mem_frac: float = 0.85
    kv_cache_dtype: str = "fp8"
    max_model_len: int = 32768
    extra_args: tuple[str, ...] = ()
    proc: subprocess.Popen | None = None
    log_path: Path | None = None
    _log_fp: Any = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def build_vllm_swap_argv(
    handle: VllmServerHandle,
    model_dir: Path,
    *,
    enable_sleep_mode: bool = False,
    worker_extension: bool = False,
) -> list[str]:
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_dir),
        "--served-model-name",
        handle.model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(handle.port),
        "--gpu-memory-utilization",
        str(handle.mem_frac),
        "--max-model-len",
        str(handle.max_model_len),
        "--enable-lora",
        "--max-loras",
        str(handle.max_loras),
        "--max-lora-rank",
        str(handle.max_lora_rank),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
    ]
    if handle.kv_cache_dtype:
        argv += ["--kv-cache-dtype", handle.kv_cache_dtype]
    if enable_sleep_mode:
        argv.append("--enable-sleep-mode")
    if worker_extension:
        argv += ["--worker-extension-cls", "tsarena.pipeline.handoff.TsarenaWeightReloader"]
    argv.extend(handle.extra_args)
    return argv


def build_vllm_swap_env(
    gpu: int,
    cache_dir: Path,
    *,
    dev_mode: bool = False,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    if dev_mode:
        env["VLLM_SERVER_DEV_MODE"] = "1"
    for key, sub in (
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
    ):
        d = Path(cache_dir) / f"gpu{gpu}" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    # Ensure tsarena is importable for TsarenaWeightReloader
    tsarena_root = str(Path(__file__).resolve().parents[2])
    cur_pp = env.get("PYTHONPATH", "")
    if tsarena_root not in cur_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{tsarena_root}{os.pathsep}{cur_pp}" if cur_pp else tsarena_root
    return env


def start_vllm_server(
    handle: VllmServerHandle,
    model_dir: Path,
    cache_dir: Path,
    *,
    enable_sleep_mode: bool = False,
    worker_extension: bool = False,
    log_path: Path | None = None,
    ready_timeout_s: float = 600.0,
) -> float:
    """Launch vLLM and wait for ``/health``; returns startup seconds."""
    argv = build_vllm_swap_argv(
        handle,
        model_dir,
        enable_sleep_mode=enable_sleep_mode,
        worker_extension=worker_extension,
    )
    env = build_vllm_swap_env(handle.gpu, cache_dir, dev_mode=enable_sleep_mode)
    t0 = time.perf_counter()
    fp = open(log_path, "ab") if log_path is not None else subprocess.DEVNULL
    handle._log_fp = fp if log_path is not None else None
    handle.log_path = log_path
    handle.model_dir = Path(model_dir)
    handle.proc = subprocess.Popen(
        argv,
        env=env,
        stdout=fp,
        stderr=subprocess.STDOUT if log_path is not None else subprocess.DEVNULL,
        start_new_session=True,
    )
    wait_vllm_ready(handle.base_url, timeout_s=ready_timeout_s)
    return time.perf_counter() - t0


def stop_vllm_server(handle: VllmServerHandle, *, timeout_s: float = 30.0) -> float:
    """Gracefully stop vLLM server process group; returns stop seconds."""
    t0 = time.perf_counter()
    proc = handle.proc
    handle.proc = None
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait(timeout=10.0)
    if handle._log_fp is not None:
        try:
            handle._log_fp.close()
        except OSError:
            pass
        handle._log_fp = None
    return time.perf_counter() - t0


# ---- Three swap paths ----


@dataclasses.dataclass(frozen=True)
class SwapResult:
    method: str
    ok: bool
    supported: bool
    total_s: float
    phases: dict[str, float]
    lora_slots_preserved: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "ok": self.ok,
            "supported": self.supported,
            "total_s": round(self.total_s, 4),
            "phases": {k: round(v, 4) for k, v in self.phases.items()},
            "lora_slots_preserved": self.lora_slots_preserved,
            "error": self.error,
        }


def swap_cold_restart(
    handle: VllmServerHandle,
    new_model_dir: Path,
    *,
    work_dir: Path,
    probe: bool = True,
    ready_timeout_s: float = 600.0,
) -> SwapResult:
    """Path (i): stop vLLM, wipe/fresh compile caches, cold-start on ``new_model_dir``."""
    t0 = time.perf_counter()
    fresh_cache = Path(work_dir) / f"cold-cache-{int(time.time() * 1000)}"
    try:
        stop_s = stop_vllm_server(handle)
        start_s = start_vllm_server(
            handle,
            Path(new_model_dir),
            fresh_cache,
            enable_sleep_mode=False,
            worker_extension=False,
            log_path=Path(work_dir) / "vllm-cold.log",
            ready_timeout_s=ready_timeout_s,
        )
        probe_s = probe_vllm_completion(handle.base_url, handle.model_name) if probe else 0.0
        total_s = time.perf_counter() - t0
        return SwapResult(
            method="cold_restart",
            ok=True,
            supported=True,
            total_s=total_s,
            phases={"stop_s": stop_s, "start_ready_s": start_s, "probe_s": probe_s},
            lora_slots_preserved=False,
        )
    except Exception as exc:
        return SwapResult(
            method="cold_restart",
            ok=False,
            supported=True,
            total_s=time.perf_counter() - t0,
            phases={},
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        shutil.rmtree(fresh_cache, ignore_errors=True)


def swap_warm_restart(
    handle: VllmServerHandle,
    new_model_dir: Path,
    *,
    cache_dir: Path,
    work_dir: Path,
    enable_sleep_mode: bool = False,
    worker_extension: bool = False,
    probe: bool = True,
    ready_timeout_s: float = 600.0,
) -> SwapResult:
    """Path (ii): stop vLLM, keep persistent torch.compile/Inductor/vLLM caches, restart."""
    t0 = time.perf_counter()
    try:
        stop_s = stop_vllm_server(handle)
        start_s = start_vllm_server(
            handle,
            Path(new_model_dir),
            Path(cache_dir),
            enable_sleep_mode=enable_sleep_mode,
            worker_extension=worker_extension,
            log_path=Path(work_dir) / "vllm-warm.log",
            ready_timeout_s=ready_timeout_s,
        )
        probe_s = probe_vllm_completion(handle.base_url, handle.model_name) if probe else 0.0
        total_s = time.perf_counter() - t0
        return SwapResult(
            method="warm_restart",
            ok=True,
            supported=True,
            total_s=total_s,
            phases={"stop_s": stop_s, "start_ready_s": start_s, "probe_s": probe_s},
            lora_slots_preserved=False,
        )
    except Exception as exc:
        return SwapResult(
            method="warm_restart",
            ok=False,
            supported=True,
            total_s=time.perf_counter() - t0,
            phases={},
            error=f"{type(exc).__name__}: {exc}",
        )


def swap_sleep_reload(
    handle: VllmServerHandle,
    new_model_dir: Path,
    *,
    while_sleeping: Callable[[], Any] | None = None,
    reload_method: str = "reload_weights_from_dir",
    probe: bool = True,
    http_timeout_s: float = 120.0,
) -> SwapResult:
    """Path (iii): ``sleep(level=2)`` -> optional GPU work -> ``wake_up(weights)`` -> ``collective_rpc`` -> ``wake_up(kv_cache)``."""
    t0 = time.perf_counter()
    base_url = handle.base_url.rstrip("/")
    phases: dict[str, float] = {}
    try:
        # 1. Sleep level=2 (releases weight + KV VRAM on GPU)
        ts = time.perf_counter()
        code, raw = _http_request(f"{base_url}/sleep?level=2", method="POST", timeout=http_timeout_s)
        phases["sleep_s"] = time.perf_counter() - ts
        if code in (404, 405, 501):
            return SwapResult(
                method="sleep_reload",
                ok=False,
                supported=False,
                total_s=time.perf_counter() - t0,
                phases=phases,
                error=f"/sleep unsupported (HTTP {code}): start vLLM with --enable-sleep-mode and VLLM_SERVER_DEV_MODE=1",
            )
        if code != 200:
            raise RuntimeError(f"/sleep?level=2 failed HTTP {code}: {raw.decode('utf-8', 'replace')[:200]}")

        # 2. Optional overlapped GPU work while vLLM is sleeping (e.g., GPU LoRA merge)
        if while_sleeping is not None:
            tw = time.perf_counter()
            while_sleeping()
            phases["while_sleeping_s"] = time.perf_counter() - tw
        else:
            phases["while_sleeping_s"] = 0.0

        # 3. Wake up weights buffer only
        tw_w = time.perf_counter()
        code, raw = _http_request(f"{base_url}/wake_up?tags=weights", method="POST", timeout=http_timeout_s)
        phases["wake_weights_s"] = time.perf_counter() - tw_w
        if code != 200:
            raise RuntimeError(f"/wake_up?tags=weights failed HTTP {code}: {raw.decode('utf-8', 'replace')[:200]}")

        # 4. Reload weights in-place from new_model_dir via collective_rpc
        tl = time.perf_counter()
        code, raw = _http_request(
            f"{base_url}/collective_rpc",
            method="POST",
            body={"method": reload_method, "args": [str(Path(new_model_dir))]},
            timeout=http_timeout_s,
        )
        phases["load_weights_s"] = time.perf_counter() - tl
        if code in (404, 405, 501):
            return SwapResult(
                method="sleep_reload",
                ok=False,
                supported=False,
                total_s=time.perf_counter() - t0,
                phases=phases,
                error=f"/collective_rpc unsupported (HTTP {code})",
            )
        if code != 200:
            raise RuntimeError(f"/collective_rpc {reload_method} failed HTTP {code}: {raw.decode('utf-8', 'replace')[:200]}")

        # 5. Wake up KV cache
        tw_kv = time.perf_counter()
        code, raw = _http_request(f"{base_url}/wake_up?tags=kv_cache", method="POST", timeout=http_timeout_s)
        phases["wake_kv_s"] = time.perf_counter() - tw_kv
        if code != 200:
            raise RuntimeError(f"/wake_up?tags=kv_cache failed HTTP {code}: {raw.decode('utf-8', 'replace')[:200]}")

        handle.model_dir = Path(new_model_dir)
        phases["probe_s"] = probe_vllm_completion(base_url, handle.model_name) if probe else 0.0
        total_s = time.perf_counter() - t0
        return SwapResult(
            method="sleep_reload",
            ok=True,
            supported=True,
            total_s=total_s,
            phases=phases,
            lora_slots_preserved=True,
        )
    except Exception as exc:
        return SwapResult(
            method="sleep_reload",
            ok=False,
            supported=True,
            total_s=time.perf_counter() - t0,
            phases=phases,
            error=f"{type(exc).__name__}: {exc}",
        )


def swap_king(
    handle: VllmServerHandle,
    new_model_dir: Path,
    *,
    method: str = "auto",
    cache_dir: Path = DEFAULT_SWAP_CACHE_DIR,
    work_dir: Path | None = None,
    while_sleeping: Callable[[], Any] | None = None,
    probe: bool = True,
) -> SwapResult:
    """Install ``new_model_dir`` into a running vLLM server using ``method`` (``auto`` tries ``sleep_reload`` then ``warm_restart``)."""
    wd = Path(work_dir) if work_dir is not None else Path(tempfile.gettempdir()) / "tsarena-swap"
    wd.mkdir(parents=True, exist_ok=True)
    if method == "cold_restart":
        return swap_cold_restart(handle, new_model_dir, work_dir=wd, probe=probe)
    if method == "warm_restart":
        return swap_warm_restart(handle, new_model_dir, cache_dir=cache_dir, work_dir=wd, probe=probe)
    if method == "sleep_reload":
        return swap_sleep_reload(handle, new_model_dir, while_sleeping=while_sleeping, probe=probe)
    if method == "auto":
        res = swap_sleep_reload(handle, new_model_dir, while_sleeping=while_sleeping, probe=probe)
        if res.ok:
            return res
        return swap_warm_restart(handle, new_model_dir, cache_dir=cache_dir, work_dir=wd, probe=probe)
    raise ValueError(f"unknown swap method {method!r}")


# ---- Async background R2 upload / crown journal publisher ----


@dataclasses.dataclass(frozen=True)
class CrownArtifact:
    """Crown artifacts to publish asynchronously off the epoch critical path."""

    epoch_id: str
    base_hash: str
    base_dir: Path
    lora_dir: Path | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class PublishTicket:
    """Handle for a background crown publish job."""

    epoch_id: str
    base_hash: str
    intent_path: Path
    done_path: Path
    submitted_at: float
    status: str = "pending"  # pending | uploading | done | failed
    attempts: int = 0
    elapsed_s: float = 0.0
    upload_result: Any = None
    error: str | None = None
    _future: Future | None = dataclasses.field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "base_hash": self.base_hash,
            "status": self.status,
            "attempts": self.attempts,
            "elapsed_s": round(self.elapsed_s, 4),
            "intent_path": str(self.intent_path),
            "done_path": str(self.done_path),
            "error": self.error,
        }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class AsyncCrownPublisher:
    """Moves R2 upload + crown journal writes off the epoch critical path.

    ``submit(artifact)`` atomically writes a durable local publish intent and
    returns a ``PublishTicket`` immediately (< 1 ms), allowing the next epoch
    to start while R2 shard uploads (~487 s in old prod) run in the background.
    """

    def __init__(
        self,
        journal_dir: str | Path,
        *,
        upload_fn: Callable[[CrownArtifact], Any],
        journal_fn: Callable[[CrownArtifact, Any], Any] | None = None,
        max_workers: int = 2,
        max_retries: int = 3,
        retry_backoff_s: float = 1.0,
    ):
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self._upload_fn = upload_fn
        self._journal_fn = journal_fn
        self._max_retries = max(1, int(max_retries))
        self._retry_backoff_s = float(retry_backoff_s)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="crown-pub")
        self._lock = threading.Lock()
        self._tickets: dict[str, PublishTicket] = {}

    def submit(self, artifact: CrownArtifact) -> PublishTicket:
        """Persist durable intent and enqueue background R2 upload + journal append."""
        intent_path = self.journal_dir / f"publish-intent-{artifact.epoch_id}.json"
        done_path = self.journal_dir / f"publish-done-{artifact.epoch_id}.json"
        _atomic_write_json(
            intent_path,
            {
                "epoch_id": artifact.epoch_id,
                "base_hash": artifact.base_hash,
                "base_dir": str(artifact.base_dir),
                "lora_dir": str(artifact.lora_dir) if artifact.lora_dir else None,
                "metadata": artifact.metadata,
                "submitted_at": time.time(),
            },
        )
        ticket = PublishTicket(
            epoch_id=artifact.epoch_id,
            base_hash=artifact.base_hash,
            intent_path=intent_path,
            done_path=done_path,
            submitted_at=time.perf_counter(),
        )
        with self._lock:
            self._tickets[artifact.epoch_id] = ticket
        ticket._future = self._pool.submit(self._run_job, artifact, ticket)
        return ticket

    def _run_job(self, artifact: CrownArtifact, ticket: PublishTicket) -> PublishTicket:
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            with self._lock:
                ticket.status = "uploading"
                ticket.attempts = attempt
            try:
                upload_res = self._upload_fn(artifact)
                if self._journal_fn is not None:
                    self._journal_fn(artifact, upload_res)
                elapsed = time.perf_counter() - t0
                with self._lock:
                    ticket.status = "done"
                    ticket.elapsed_s = elapsed
                    ticket.upload_result = upload_res
                    ticket.error = None
                _atomic_write_json(
                    ticket.done_path,
                    {
                        "epoch_id": artifact.epoch_id,
                        "base_hash": artifact.base_hash,
                        "status": "done",
                        "attempts": attempt,
                        "elapsed_s": round(elapsed, 4),
                        "completed_at": time.time(),
                    },
                )
                return ticket
            except Exception as exc:  # noqa: BLE001 - isolate background upload failures
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(self._retry_backoff_s * (2 ** (attempt - 1)))
        elapsed = time.perf_counter() - t0
        with self._lock:
            ticket.status = "failed"
            ticket.elapsed_s = elapsed
            ticket.error = f"{type(last_exc).__name__}: {last_exc}"
        return ticket

    def wait(self, ticket: PublishTicket, *, timeout: float | None = None) -> PublishTicket:
        if ticket._future is not None:
            ticket._future.result(timeout=timeout)
        return ticket

    def status(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: v.to_dict() for k, v in sorted(self._tickets.items())}

    def pending_intents(self) -> list[Path]:
        """Return durable intents that do not yet have a matching ``publish-done-*.json``."""
        out: list[Path] = []
        for p in sorted(self.journal_dir.glob("publish-intent-*.json")):
            epoch_id = p.stem[len("publish-intent-") :]
            if not (self.journal_dir / f"publish-done-{epoch_id}.json").exists():
                out.append(p)
        return out

    def shutdown(self, *, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


# ---- CLI: bench-swap ----


def build_parser(prog: str = "python -m tsarena.pipeline.handoff") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="Benchmark vLLM king weight swap paths (cold, warm, sleep+reload).")
    p.add_argument("--base", type=Path, required=True, help="Initial king base model directory.")
    p.add_argument("--new-base", type=Path, required=True, help="New merged king base model directory.")
    p.add_argument("--gpu", type=int, default=0, help="GPU index to run vLLM on (default: 0).")
    p.add_argument("--port", type=int, default=8120, help="vLLM HTTP port (default: 8120).")
    p.add_argument(
        "--methods",
        default="all",
        help="Comma-separated methods: cold_restart,warm_restart,sleep_reload or 'all' (default: all).",
    )
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_SWAP_CACHE_DIR, help="Persistent compile cache dir for warm/sleep.")
    p.add_argument("--work-dir", type=Path, default=None, help="Temp work/log dir (default: mkdtemp).")
    p.add_argument("--max-loras", type=int, default=9)
    p.add_argument("--max-lora-rank", type=int, default=64)
    p.add_argument("--mem-frac", type=float, default=0.85)
    p.add_argument("--kv-cache-dtype", default="fp8")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--vllm-extra", default="")
    p.add_argument("--no-probe", action="store_true", help="Skip 1-token completion probe after swap.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON results.")
    return p


def run_bench_swap(args: argparse.Namespace) -> dict[str, Any]:
    raw_methods = str(args.methods).strip().lower()
    if raw_methods == "all":
        methods = list(VALID_SWAP_METHODS)
    else:
        aliases = {"cold": "cold_restart", "warm": "warm_restart", "sleep": "sleep_reload"}
        methods = [aliases.get(m.strip(), m.strip()) for m in raw_methods.split(",") if m.strip()]
        for m in methods:
            if m not in VALID_SWAP_METHODS:
                raise ValueError(f"unknown swap method {m!r}; expected one of {VALID_SWAP_METHODS}")

    wd = Path(args.work_dir) if args.work_dir is not None else Path(tempfile.mkdtemp(prefix="tsarena-bench-swap-"))
    wd.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    handle = VllmServerHandle(
        port=int(args.port),
        gpu=int(args.gpu),
        model_dir=Path(args.base),
        max_loras=int(args.max_loras),
        max_lora_rank=int(args.max_lora_rank),
        mem_frac=float(args.mem_frac),
        kv_cache_dtype=str(args.kv_cache_dtype),
        max_model_len=int(args.max_model_len),
        extra_args=tuple(shlex.split(args.vllm_extra)) if args.vllm_extra else (),
    )
    probe = not bool(args.no_probe)
    results: dict[str, dict[str, Any]] = {}

    try:
        for m in methods:
            if m == "cold_restart":
                res = swap_cold_restart(handle, args.new_base, work_dir=wd, probe=probe)
            elif m == "warm_restart":
                # Ensure persistent cache is populated from base first if no server running
                if handle.proc is None:
                    start_vllm_server(
                        handle,
                        args.base,
                        cache_dir,
                        enable_sleep_mode=False,
                        worker_extension=False,
                        log_path=wd / "vllm-warm-pre.log",
                    )
                res = swap_warm_restart(handle, args.new_base, cache_dir=cache_dir, work_dir=wd, probe=probe)
            else:  # sleep_reload
                stop_vllm_server(handle)
                start_vllm_server(
                    handle,
                    args.base,
                    cache_dir,
                    enable_sleep_mode=True,
                    worker_extension=True,
                    log_path=wd / "vllm-sleep.log",
                )
                res = swap_sleep_reload(handle, args.new_base, probe=probe)
            results[m] = res.to_dict()
    finally:
        stop_vllm_server(handle)

    summary_s = {m: (r["total_s"] if r["ok"] else None) for m, r in results.items()}
    return {
        "base": str(args.base),
        "new_base": str(args.new_base),
        "gpu": int(args.gpu),
        "port": int(args.port),
        "cache_dir": str(cache_dir),
        "summary_s": summary_s,
        "results": results,
    }


def main(argv: Sequence[str] | None = None, *, prog: str = "python -m tsarena.pipeline.handoff") -> int:
    a = build_parser(prog=prog).parse_args(argv)
    payload = run_bench_swap(a)
    if a.json_out is not None:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
