"""vLLM OpenAI server pool with /tmp staging, Qwen4-35B-A3B flags, and warm LoRA hot-swapping.

Live pod constraints handled here:
- ``/root`` is ``fuse.gocryptfs`` so the ``vllm/vllm-openai:qwen4`` docker shim
  only sees ``/tmp``. Both the base model and LoRA adapters are staged into
  ``/tmp/sn120_sync_stage/`` (using hardlinks/copies when on different filesystems).
- MTP is disabled because it fails during LoRA profiling on Qwen4-35B-A3B.
- ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`` is enabled so servers stay warm across
  rounds when the king head is unchanged, hot-swapping LoRAs via
  ``/v1/load_lora_adapter`` and ``/v1/unload_lora_adapter``.
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import resource
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..types import NULL_MODEL
from .config import DEFAULT_FP32_MASTER_DIGEST, VllmServeConfig


def ensure_fd_limit(needed_fds: int, *, min_target: int = 65536) -> tuple[int, int]:
    """Raise soft ``RLIMIT_NOFILE`` up to ``min(hard, max(needed_fds, min_target))``.

    Prevents ``URLError: [Errno 24] Too many open files`` at high concurrency
    (e.g. 512-768 concurrent requests/GPU across 8 GPUs). Returns ``(soft, hard)``.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return (soft, hard)
    wanted = max(needed_fds, min_target)
    target = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    if target > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            soft = target
        except (OSError, ValueError):
            pass
    return (soft, hard)


class KeepAliveHttpPool:
    """Thread-safe HTTP/1.1 keep-alive connection pool for one local vLLM server.

    Eliminates per-request TCP connection churn and FD exhaustion compared to
    ``urllib.request.urlopen``.
    """

    def __init__(self, host: str, port: int, *, max_connections: int = 1024) -> None:
        self.host = host
        self.port = port
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=max(1, max_connections))

    def _borrow(self, timeout_s: float) -> http.client.HTTPConnection:
        try:
            conn = self._pool.get_nowait()
            conn.timeout = timeout_s
            # http.client only applies ``timeout`` when the socket is created, so a reused
            # keep-alive connection kept the timeout of whoever opened it (for example the
            # 3 s /metrics poller). Apply this request's timeout to the live socket.
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout_s)
                except OSError:
                    pass
            return conn
        except queue.Empty:
            return http.client.HTTPConnection(self.host, self.port, timeout=timeout_s)

    def _return(self, conn: http.client.HTTPConnection) -> None:
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except OSError:
                pass

    def request_json(
        self,
        path: str,
        body: dict[str, Any] | None,
        timeout_s: float,
    ) -> dict[str, Any]:
        payload = None if body is None else json.dumps(body).encode("utf-8")
        method = "POST" if payload is not None else "GET"
        headers = {"Connection": "keep-alive"}
        if payload is not None:
            headers["Content-Type"] = "application/json"

        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._borrow(timeout_s)
            try:
                conn.request(method, path, body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                will_close = resp.will_close
                if will_close:
                    conn.close()
                else:
                    self._return(conn)
                if status >= 400:
                    raise urllib.error.HTTPError(
                        f"http://{self.host}:{self.port}{path}",
                        status,
                        resp.reason,
                        resp.headers,
                        None,
                    )
                if not raw:
                    return {}
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError) as exc:
                try:
                    conn.close()
                except OSError:
                    pass
                last_exc = exc
                if attempt == 0:
                    continue
                raise
            except Exception:
                try:
                    conn.close()
                except OSError:
                    pass
                raise
        assert last_exc is not None
        raise last_exc

    def request_text(self, path: str, timeout_s: float = 3.0) -> str:
        conn = self._borrow(timeout_s)
        try:
            conn.request("GET", path, headers={"Connection": "keep-alive"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.will_close:
                conn.close()
            else:
                self._return(conn)
            return raw.decode("utf-8", errors="replace")
        except Exception:
            try:
                conn.close()
            except OSError:
                pass
            raise

    def close_all(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except OSError:
                pass


def _http_json(url: str, body: dict[str, Any] | None, timeout_s: float) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - local vLLM server
        raw = resp.read()
    if not raw:
        return {}
    parsed = json.loads(raw.decode("utf-8"))
    return parsed if isinstance(parsed, dict) else {}


def stage_directory(src: Path, dst: Path) -> Path:
    """Stage ``src`` into ``dst`` (typically under ``/tmp`` for docker visibility).

    Idempotent: if ``dst`` already has a ``.stage_complete`` marker matching
    ``src``, returns immediately without re-copying 107 GiB base weights.
    """
    marker = dst / ".stage_complete"
    src_resolved = str(src.resolve())
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == src_resolved:
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    tmp_dst.mkdir(parents=True, exist_ok=True)

    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = tmp_dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)

    (tmp_dst / ".stage_complete").write_text(src_resolved, encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp_dst.rename(dst)
    return dst


def build_vllm_argv(
    *,
    staged_base_dir: Path,
    port: int,
    cfg: VllmServeConfig,
    max_loras: int,
    initial_loras: Mapping[str, Path] | None = None,
) -> list[str]:
    """Build exact vLLM OpenAI API server command matching live Qwen4-35B-A3B flags."""
    argv = [
        cfg.python_bin,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(staged_base_dir),
        "--served-model-name",
        NULL_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        cfg.dtype,
        "--kv-cache-dtype",
        cfg.kv_cache_dtype,
        "--max-model-len",
        str(cfg.max_model_len),
        "--max-num-seqs",
        str(cfg.max_num_seqs),
        "--gpu-memory-utilization",
        f"{cfg.gpu_memory_utilization:.2f}",
        "--enable-lora",
        "--max-lora-rank",
        str(cfg.max_lora_rank),
        "--max-loras",
        str(max(1, max_loras)),
        "--reasoning-parser",
        cfg.reasoning_parser,
        "--tool-call-parser",
        cfg.tool_call_parser,
        "--attention-config.indexer_kv_dtype",
        cfg.indexer_kv_dtype,
        "--scheduling-policy",
        cfg.scheduling_policy,
        "--limit-mm-per-prompt",
        cfg.limit_mm_per_prompt,
    ]
    if cfg.max_num_batched_tokens is not None:
        argv.extend(["--max-num-batched-tokens", str(cfg.max_num_batched_tokens)])
    if cfg.enable_chunked_prefill:
        argv.append("--enable-chunked-prefill")
    if cfg.enable_prefix_caching:
        argv.append("--enable-prefix-caching")
    if cfg.enable_auto_tool_choice:
        argv.append("--enable-auto-tool-choice")
    if cfg.trust_remote_code:
        argv.append("--trust-remote-code")
    if cfg.cudagraph_capture_sizes:
        argv.append("--cudagraph-capture-sizes")
        argv.extend(str(s) for s in cfg.cudagraph_capture_sizes)
    if initial_loras:
        argv.append("--lora-modules")
        for name, path in sorted(initial_loras.items()):
            argv.append(f"{name}={path}")
    return argv


@dataclass
class VllmServerHandle:
    gpu_id: int
    port: int
    url: str
    head_version_id: str
    max_loras: int
    process: subprocess.Popen[bytes] | None = None
    loaded_loras: set[str] = field(default_factory=set)
    log_path: Path | None = None

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None


class ServerPoolProtocol(Protocol):
    """Seam between the scheduler/server and real or fake vLLM pools."""

    def ensure_ready(
        self,
        *,
        head_version_id: str,
        base_model_dir: Path,
        gpu_loras: Mapping[int, Mapping[str, Path]],
        max_loras_per_gpu: int,
    ) -> dict[str, float]:
        """Start or warm-reuse servers and hot-swap LoRAs. Returns phase timings."""
        ...

    def server_urls(self) -> dict[int, str]: ...

    def chat_completion(self, gpu_id: int, body: dict[str, Any], timeout_s: float) -> dict[str, Any]: ...

    def fetch_metrics(self, gpu_id: int) -> str: ...

    def shutdown(self) -> None: ...


class VllmPool:
    """Manages one vLLM server per GPU with warm LoRA hot-swapping, pipelined
    per-GPU prewarm during training, and pooled keep-alive HTTP connections.
    """

    def __init__(self, cfg: VllmServeConfig, log_dir: Path) -> None:
        self.cfg = cfg
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._handles: dict[int, VllmServerHandle] = {}
        self._http_pools: dict[int, KeepAliveHttpPool] = {}
        self._prewarm_futures: dict[int, Future[VllmServerHandle]] = {}
        self._prewarm_executor = ThreadPoolExecutor(max_workers=16, thread_name_prefix="vllm-prewarm")
        self._lock = threading.Lock()

    def _get_http_pool(self, gpu_id: int) -> KeepAliveHttpPool:
        with self._lock:
            pool = self._http_pools.get(gpu_id)
            if pool is None:
                port = self._handles[gpu_id].port
                pool = KeepAliveHttpPool("127.0.0.1", port, max_connections=max(1024, self.cfg.max_num_seqs + 64))
                self._http_pools[gpu_id] = pool
            return pool

    def server_urls(self) -> dict[int, str]:
        with self._lock:
            return {gpu: h.url for gpu, h in sorted(self._handles.items())}

    def prewarm_gpu_async(
        self,
        *,
        gpu_id: int,
        head_version_id: str,
        base_model_dir: Path,
        max_loras: int,
    ) -> None:
        """Start vLLM on ``gpu_id`` in the background while other GPUs finish training.

        No-op if ``gpu_id`` already has a compatible warm server or pending prewarm.
        """
        if base_model_dir.name == DEFAULT_FP32_MASTER_DIGEST or "fp32" in base_model_dir.name.lower():
            raise ValueError(
                f"refusing to serve fp32 master directory {base_model_dir}; "
                "serving must use the bf16 base checkpoint"
            )
        with self._lock:
            h = self._handles.get(gpu_id)
            if (
                h is not None
                and h.alive()
                and h.head_version_id == head_version_id
                and h.max_loras >= max_loras
            ):
                return
            if gpu_id in self._prewarm_futures:
                return
            stage_root = Path(self.cfg.stage_dir)

            def _do_prewarm() -> VllmServerHandle:
                staged_base = stage_directory(base_model_dir, stage_root / "base" / head_version_id)
                return self._start_server(
                    gpu_id=gpu_id,
                    head_version_id=head_version_id,
                    staged_base_dir=staged_base,
                    max_loras=max(1, max_loras),
                    initial_loras=None,
                )

            self._prewarm_futures[gpu_id] = self._prewarm_executor.submit(_do_prewarm)

    def _collect_prewarms(self) -> None:
        with self._lock:
            pending = dict(self._prewarm_futures)
            self._prewarm_futures.clear()
        first_error: BaseException | None = None
        for gpu_id, fut in pending.items():
            try:
                handle = fut.result()
            except BaseException as exc:  # noqa: BLE001 - keep collecting the other prewarms
                if first_error is None:
                    first_error = exc
                continue
            with self._lock:
                self._handles[gpu_id] = handle
        if first_error is not None:
            raise first_error

    def release_all(self) -> None:
        """Stop every server this pool owns, including prewarms still starting in the background.

        Prewarmed servers that were never collected into ``_handles`` (for example when the
        round failed before ``ensure_ready``) otherwise keep their ports and GPU memory, and
        the next start on that GPU silently talks to the stale base-only server.
        """
        try:
            self._collect_prewarms()
        except Exception:  # noqa: BLE001
            pass
        for gpu_id in list(self._handles.keys()):
            try:
                self._stop_server(gpu_id)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _port_in_use(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            return sock.connect_ex(("127.0.0.1", port)) == 0

    def _free_stale_port(self, gpu_id: int, port: int) -> None:
        """Stop an untracked SN120 vLLM container still listening on this GPU's port."""
        if not self._port_in_use(port):
            return
        try:
            names = subprocess.run(
                ["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=30
            ).stdout.split()
        except Exception:  # noqa: BLE001
            names = []
        stopped = []
        for name in names:
            if not name.startswith("sn120-vllm-"):
                continue
            try:
                args = subprocess.run(
                    ["docker", "inspect", name, "--format", "{{json .Args}}"],
                    capture_output=True, text=True, timeout=30,
                ).stdout
            except Exception:  # noqa: BLE001
                continue
            compact = "".join(args.split())
            if f'"--port","{port}"' in compact or f'"--port={port}"' in compact:
                subprocess.run(["docker", "stop", "-t", "20", name], capture_output=True, timeout=60)
                stopped.append(name)
        deadline = time.monotonic() + 90.0
        while self._port_in_use(port) and time.monotonic() < deadline:
            time.sleep(1.0)
        if self._port_in_use(port):
            raise RuntimeError(f"port {port} for GPU {gpu_id} is still in use by an untracked process")
        if stopped:
            print(json.dumps({"event": "stopped_stale_vllm", "gpu": gpu_id, "port": port, "containers": stopped}), flush=True)

    def _wait_ready(self, handle: VllmServerHandle) -> None:
        deadline = time.monotonic() + self.cfg.start_timeout_s
        while time.monotonic() < deadline:
            if not handle.alive():
                raise RuntimeError(f"vLLM server on GPU {handle.gpu_id} exited prematurely (rc={handle.process.returncode if handle.process else '?'})")
            try:
                _http_json(f"{handle.url}/v1/models", None, 5.0)
                return
            except Exception:  # noqa: BLE001
                time.sleep(1.0)
        raise TimeoutError(f"vLLM server on GPU {handle.gpu_id} did not become ready within {self.cfg.start_timeout_s}s")

    def _start_server(
        self,
        *,
        gpu_id: int,
        head_version_id: str,
        staged_base_dir: Path,
        max_loras: int,
        initial_loras: Mapping[str, Path] | None = None,
    ) -> VllmServerHandle:
        port = self.cfg.first_port + gpu_id
        url = f"http://127.0.0.1:{port}"
        argv = build_vllm_argv(
            staged_base_dir=staged_base_dir,
            port=port,
            cfg=self.cfg,
            max_loras=max_loras,
            initial_loras=initial_loras,
        )
        self._free_stale_port(gpu_id, port)
        env = os.environ.copy()
        # Docker shim forwards CUDA_VISIBLE_DEVICES to the container for this single GPU.
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        if self.cfg.allow_runtime_lora_updating:
            env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
        env["VLLM_NO_USAGE_STATS"] = "1"
        env["DO_NOT_TRACK"] = "1"
        env["HF_HUB_OFFLINE"] = "1"

        log_path = self.log_dir / f"vllm_gpu{gpu_id}.log"
        log_fh = log_path.open("ab")
        proc = subprocess.Popen(argv, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
        handle = VllmServerHandle(
            gpu_id=gpu_id,
            port=port,
            url=url,
            head_version_id=head_version_id,
            max_loras=max_loras,
            process=proc,
            loaded_loras=set(initial_loras.keys()) if initial_loras else set(),
            log_path=log_path,
        )
        self._wait_ready(handle)
        if initial_loras:
            self._verify_served_loras(handle, set(initial_loras))
        return handle

    def _verify_served_loras(self, handle: VllmServerHandle, expected: set[str]) -> None:
        """Fail closed if the server answering on this port does not serve the requested LoRAs."""
        if not handle.alive():
            raise RuntimeError(f"vLLM server on GPU {handle.gpu_id} exited during startup")
        models = _http_json(f"{handle.url}/v1/models", None, 10.0)
        served = {str(m.get("id")) for m in (models.get("data") or []) if isinstance(m, dict)}
        missing = sorted(expected - served)
        if missing:
            raise RuntimeError(
                f"vLLM server on GPU {handle.gpu_id} ({handle.url}) is not serving LoRAs {missing}; served={sorted(served)}"
            )

    def _stop_server(self, gpu_id: int) -> None:
        # Only ever terminates processes spawned by this VllmPool instance.
        hp = self._http_pools.pop(gpu_id, None)
        if hp is not None:
            hp.close_all()
        handle = self._handles.pop(gpu_id, None)
        if handle is None or handle.process is None:
            return
        if handle.alive():
            handle.process.terminate()
            try:
                handle.process.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                handle.process.kill()
                handle.process.wait(timeout=10.0)

    def _sync_loras_or_restart(
        self,
        *,
        gpu_id: int,
        head_version_id: str,
        staged_base_dir: Path,
        max_loras: int,
        desired_staged: Mapping[str, Path],
    ) -> bool:
        """Hot-swap LoRAs via runtime API; if unavailable or disabled, fall back to restarting
        this GPU's server with ``--lora-modules``. Returns True if restarted.
        """
        handle = self._handles[gpu_id]
        desired_names = set(desired_staged.keys())
        if handle.loaded_loras == desired_names:
            return False

        if not self.cfg.allow_runtime_lora_updating:
            self._stop_server(gpu_id)
            self._handles[gpu_id] = self._start_server(
                gpu_id=gpu_id,
                head_version_id=head_version_id,
                staged_base_dir=staged_base_dir,
                max_loras=max_loras,
                initial_loras=desired_staged,
            )
            return True

        try:
            for stale in sorted(handle.loaded_loras - desired_names):
                _http_json(f"{handle.url}/v1/unload_lora_adapter", {"lora_name": stale}, 60.0)
                handle.loaded_loras.discard(stale)

            for name in sorted(desired_names - handle.loaded_loras):
                path = desired_staged[name]
                _http_json(
                    f"{handle.url}/v1/load_lora_adapter",
                    {"lora_name": name, "lora_path": str(path)},
                    300.0,
                )
                handle.loaded_loras.add(name)
            self._verify_served_loras(handle, desired_names)
            return False
        except Exception:  # noqa: BLE001 - runtime LoRA API unavailable -> fall back to restart with --lora-modules
            self._stop_server(gpu_id)
            self._handles[gpu_id] = self._start_server(
                gpu_id=gpu_id,
                head_version_id=head_version_id,
                staged_base_dir=staged_base_dir,
                max_loras=max_loras,
                initial_loras=desired_staged,
            )
            return True

    def ensure_ready(
        self,
        *,
        head_version_id: str,
        base_model_dir: Path,
        gpu_loras: Mapping[int, Mapping[str, Path]],
        max_loras_per_gpu: int,
    ) -> dict[str, float]:
        if base_model_dir.name == DEFAULT_FP32_MASTER_DIGEST or "fp32" in base_model_dir.name.lower():
            raise ValueError(
                f"refusing to serve fp32 master directory {base_model_dir}; "
                "serving must use the bf16 base checkpoint"
            )
        # Collect any servers that were prewarmed asynchronously during training.
        self._collect_prewarms()
        stage_root = Path(self.cfg.stage_dir)
        t0 = time.monotonic()
        staged_base = stage_directory(base_model_dir, stage_root / "base" / head_version_id)

        # Stage all unique LoRA adapters into /tmp once.
        staged_loras_by_name: dict[str, Path] = {}
        for loras in gpu_loras.values():
            for name, src_path in loras.items():
                if name not in staged_loras_by_name:
                    staged_loras_by_name[name] = stage_directory(src_path, stage_root / "loras" / name)
        t_stage = time.monotonic()

        needed_gpus = sorted(gpu_loras.keys())
        to_start: list[int] = []
        warm_gpus: list[int] = []
        for gpu_id in list(self._handles.keys()):
            if gpu_id not in gpu_loras:
                self._stop_server(gpu_id)

        for gpu_id in needed_gpus:
            h = self._handles.get(gpu_id)
            can_reuse = (
                self.cfg.keep_warm_between_rounds
                and h is not None
                and h.alive()
                and h.head_version_id == head_version_id
                and h.max_loras >= max_loras_per_gpu
            )
            if not can_reuse:
                self._stop_server(gpu_id)
                to_start.append(gpu_id)
            else:
                warm_gpus.append(gpu_id)

        if to_start:
            with ThreadPoolExecutor(max_workers=len(to_start)) as pool:
                futures = {
                    g: pool.submit(
                        self._start_server,
                        gpu_id=g,
                        head_version_id=head_version_id,
                        staged_base_dir=staged_base,
                        max_loras=max(max_loras_per_gpu, 1),
                        initial_loras={name: staged_loras_by_name[name] for name in gpu_loras[g]},
                    )
                    for g in to_start
                }
            # Record every server that did start, even if a sibling GPU failed, so the
            # failure path can stop it instead of leaking an untracked server on its port.
            start_error: BaseException | None = None
            for g, fut in futures.items():
                try:
                    self._handles[g] = fut.result()
                except BaseException as exc:  # noqa: BLE001
                    if start_error is None:
                        start_error = exc
            if start_error is not None:
                raise start_error
        t_serve = time.monotonic()

        # Hot-swap LoRAs on warm GPUs (with automatic fallback to restart if runtime API is disabled).
        fallback_restarts = 0
        if warm_gpus:
            def _swap_gpu(gpu_id: int) -> bool:
                desired = {name: staged_loras_by_name[name] for name in gpu_loras[gpu_id]}
                return self._sync_loras_or_restart(
                    gpu_id=gpu_id,
                    head_version_id=head_version_id,
                    staged_base_dir=staged_base,
                    max_loras=max(max_loras_per_gpu, 1),
                    desired_staged=desired,
                )

            with ThreadPoolExecutor(max_workers=len(warm_gpus)) as pool:
                restarted_flags = list(pool.map(_swap_gpu, warm_gpus))
            fallback_restarts = sum(1 for r in restarted_flags if r)
        t_lora = time.monotonic()

        return {
            "stage_s": t_stage - t0,
            "server_start_s": t_serve - t_stage,
            "lora_load_s": t_lora - t_serve,
            "warm_reused_gpus": float(len(warm_gpus) - fallback_restarts),
            "cold_started_gpus": float(len(to_start) + fallback_restarts),
        }

    def chat_completion(self, gpu_id: int, body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        return self._get_http_pool(gpu_id).request_json("/v1/chat/completions", body, timeout_s)

    def fetch_metrics(self, gpu_id: int) -> str:
        return self._get_http_pool(gpu_id).request_text("/metrics", timeout_s=3.0)

    def shutdown(self) -> None:
        try:
            self._collect_prewarms()
        except Exception:  # noqa: BLE001
            pass
        for gpu_id in list(self._handles.keys()):
            self._stop_server(gpu_id)
        self._prewarm_executor.shutdown(wait=False)


class FakeVllmPool:
    """In-memory deterministic fake vLLM pool for CPU unit tests and layout simulations.

    Supports simulating:
    - per-model pass rates (with paired task difficulty correlation)
    - heterogeneous per-model or per-task latencies (to test straggler tail removal in Layout B!)
    - KV cache utilization & preemption responses (to test adaptive concurrency control)
    - warm vs cold startup timings
    """

    def __init__(
        self,
        *,
        n_gpus: int = 8,
        model_pass_rates: Mapping[str, float] | None = None,
        model_latency_s: Mapping[str, float] | None = None,
        base_latency_s: float = 0.0005,
        tokens_per_rollout: int = 1000,
        cold_start_s: float = 0.01,
        lora_swap_s: float = 0.002,
        keep_warm: bool = True,
        kv_usage_fn: Callable[[int, int], tuple[float, float]] | None = None,
    ) -> None:
        self.n_gpus = n_gpus
        self.model_pass_rates = dict(model_pass_rates or {})
        self.model_latency_s = dict(model_latency_s or {})
        self.base_latency_s = base_latency_s
        self.tokens_per_rollout = tokens_per_rollout
        self.cold_start_s = cold_start_s
        self.lora_swap_s = lora_swap_s
        self.keep_warm = keep_warm
        self.kv_usage_fn = kv_usage_fn

        self._lock = threading.Lock()
        self._active_head: str | None = None
        self._gpu_loras: dict[int, set[str]] = {}
        self._in_flight: dict[int, int] = {g: 0 for g in range(n_gpus)}
        self._preemptions: dict[int, float] = {g: 0.0 for g in range(n_gpus)}
        self._gen_tokens: dict[int, float] = {g: 0.0 for g in range(n_gpus)}
        self.requests_seen: list[tuple[int, str, int]] = []
        self.cold_starts: int = 0
        self.warm_reuses: int = 0
        self.prewarmed_gpus: set[int] = set()

    def prewarm_gpu_async(
        self,
        *,
        gpu_id: int,
        head_version_id: str,
        base_model_dir: Path,
        max_loras: int,
    ) -> None:
        _ = (base_model_dir, max_loras)
        with self._lock:
            self._active_head = head_version_id
            self.prewarmed_gpus.add(gpu_id)
            self._gpu_loras.setdefault(gpu_id, set())

    def ensure_ready(
        self,
        *,
        head_version_id: str,
        base_model_dir: Path,
        gpu_loras: Mapping[int, Mapping[str, Path]],
        max_loras_per_gpu: int,
    ) -> dict[str, float]:
        _ = (base_model_dir, max_loras_per_gpu)
        t0 = time.monotonic()
        warm = self.keep_warm and self._active_head == head_version_id and bool(self._gpu_loras)
        if warm:
            self.warm_reuses += 1
            start_s = 0.0
        else:
            self.cold_starts += 1
            if self.cold_start_s > 0:
                time.sleep(self.cold_start_s)
            start_s = time.monotonic() - t0
            self._active_head = head_version_id

        t_lora0 = time.monotonic()
        if self.lora_swap_s > 0:
            time.sleep(self.lora_swap_s)
        self._gpu_loras = {g: set(loras.keys()) for g, loras in gpu_loras.items()}
        lora_s = time.monotonic() - t_lora0
        return {
            "stage_s": 0.0,
            "server_start_s": start_s,
            "lora_load_s": lora_s,
            "warm_reused_gpus": float(len(gpu_loras) if warm else 0),
            "cold_started_gpus": float(0 if warm else len(gpu_loras)),
        }

    def server_urls(self) -> dict[int, str]:
        return {g: f"http://fake-vllm:{8200 + g}" for g in sorted(self._gpu_loras)}

    def chat_completion(self, gpu_id: int, body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        _ = timeout_s
        model = str(body["model"])
        seed = int(body.get("seed", 0))
        if model != NULL_MODEL and model not in self._gpu_loras.get(gpu_id, set()):
            raise RuntimeError(f"LoRA {model!r} not loaded on GPU {gpu_id}")

        with self._lock:
            self._in_flight[gpu_id] = self._in_flight.get(gpu_id, 0) + 1
            self.requests_seen.append((gpu_id, model, seed))
        try:
            lat = self.model_latency_s.get(model, self.base_latency_s)
            if lat > 0:
                time.sleep(lat)
            # Extract expected answer from SyntheticCatalog prompt "Compute i + (i+1)..."
            prompt = str(body["messages"][-1]["content"])
            ans = self._solve_synthetic_prompt(prompt)
            # Paired outcome: share task difficulty component via hash(seed) so king & LoRAs correlate.
            p_pass = self.model_pass_rates.get(model, 0.5)
            u = ((seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)) / float(1 << 64)
            correct = u < p_pass
            out_ans = ans if correct else f"{ans}_wrong"
            with self._lock:
                self._gen_tokens[gpu_id] = self._gen_tokens.get(gpu_id, 0.0) + self.tokens_per_rollout
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "step by step",
                            "content": f"Therefore the answer is \\boxed{{{out_ans}}}.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": self.tokens_per_rollout},
            }
        finally:
            with self._lock:
                self._in_flight[gpu_id] = max(0, self._in_flight.get(gpu_id, 1) - 1)

    @staticmethod
    def _solve_synthetic_prompt(prompt: str) -> str:
        # Matches SyntheticCatalog: "Compute <i> + <i+1>."
        if prompt.startswith("Compute "):
            parts = prompt.split()
            try:
                return str(int(parts[1]) + int(parts[3].rstrip(".")))
            except (IndexError, ValueError):
                pass
        return "42"

    def fetch_metrics(self, gpu_id: int) -> str:
        with self._lock:
            running = self._in_flight.get(gpu_id, 0)
            preempt = self._preemptions.get(gpu_id, 0.0)
            gen_tok = self._gen_tokens.get(gpu_id, 0.0)
        if self.kv_usage_fn is not None:
            kv, extra_preempt = self.kv_usage_fn(gpu_id, running)
            if extra_preempt > 0:
                with self._lock:
                    self._preemptions[gpu_id] = self._preemptions.get(gpu_id, 0.0) + extra_preempt
                    preempt = self._preemptions[gpu_id]
        else:
            kv = min(0.95, running / 512.0 * 0.72)
        return (
            f"vllm:kv_cache_usage_perc {kv:.4f}\n"
            f"vllm:num_requests_running {running}\n"
            f"vllm:num_requests_waiting 0\n"
            f"vllm:num_preemptions_total {preempt:.1f}\n"
            f"vllm:generation_tokens_total {gen_tok:.1f}\n"
        )

    def shutdown(self) -> None:
        self._gpu_loras.clear()
        self._active_head = None
