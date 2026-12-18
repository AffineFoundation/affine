"""Generic VerifiersBridgeAdapter for running pinned Prime Intellect ``verifiers`` envs.

Architecture:
  - Untrusted Hub package code is NEVER imported, unpacked, or pip-installed in
    the orchestrator/validator process.
  - All env code executes inside an isolated worker process (``ContainerTransport``
    with hardened ``docker run --network=none`` in production, or
    ``SubprocessTransport`` with clean env for unit tests using our own mock envs).
  - Orchestrator <-> worker communicate over newline-delimited JSON-RPC 2.0 on
    stdin/stdout, including reverse-RPC ``judge`` requests answered by tsarena's
    ``JudgePool``.
  - Implements tsarena's ``EnvAdapter`` protocol (``rollout`` / ``grade``) so any
    pinned Tier 1 Hub env plugs directly into ``EpochController`` and
    ``MockSubnetOrchestrator`` with zero per-env code.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from .base import (
    EvalContext,
    Grade,
    PolicyClientProtocol,
    Rollout,
    TaskSpec,
)
from .fleet_protocol import (
    SandboxFleetError,
    SandboxLost,
    classify_container_lost_error,
)
from .judge_redirect import (
    JudgeCircuitOpenError,
    JudgeError,
    JudgePoolRedirectHandler,
    JudgeRedirectConfig,
    assert_clean_worker_env,
    sanitize_worker_env,
)
from .policy import ensure_chat_policy

EXPECTED_PROTOCOL_VERSION = "1.0"
DEFAULT_MAX_LINE_BYTES = 8 * 1024 * 1024  # 8 MiB per JSON-RPC frame
WORKER_SCRIPT_PATH = Path(__file__).with_name("verifiers_worker.py")


# --------------------------------------------------------------------------- Typed errors
class VerifiersBridgeError(Exception):
    """Base error for VerifiersBridgeAdapter transport and protocol failures."""


class WorkerTimeoutError(VerifiersBridgeError):
    """Raised when a worker JSON-RPC call exceeds its per-call timeout."""


class WorkerCrashedError(VerifiersBridgeError):
    """Raised when the worker process/container exits unexpectedly."""


class WorkerProtocolError(VerifiersBridgeError):
    """Raised on malformed JSON, oversized frames, version mismatch, or RPC error."""


# Excluded Prime Hub envs known to fail pre-launch qualification:
# - primeintellect/deepscaler-math: 12/12 plain-string task payload failure.
EXCLUDED_ENV_SLUGS: frozenset[str] = frozenset({"primeintellect/deepscaler-math"})


# --------------------------------------------------------------------------- Spec
@dataclass(frozen=True)
class VerifiersEnvSpec:
    """Pinned specification for a Prime Intellect ``verifiers`` Hub environment."""

    package: str
    version: str = "latest"
    verifiers_pin: str = "0.1.14"
    loader_mode: str = "auto"  # "legacy" | "v1" | "auto"
    hf_datasets: tuple[str, ...] = ()
    extra_pip: tuple[str, ...] = ()
    resource_lane: str = "cpu"
    env_args: Mapping[str, Any] = field(default_factory=dict)
    env_id: str | None = None
    image: str | None = None
    image_digest: str | None = None
    max_turns: int = 10
    max_tokens: int = 1024
    call_timeout_s: float = 30.0
    eval_split: bool = True
    family_name: str | None = None
    allow_excluded: bool = False

    def __post_init__(self) -> None:
        slug = str(self.package).strip().lower()
        if not self.allow_excluded and slug in EXCLUDED_ENV_SLUGS:
            raise ValueError(
                f"Environment {self.package!r} is excluded from SN120 "
                "(12/12 plain-string task payload failure); pass allow_excluded=True to override."
            )

    @property
    def resolved_env_id(self) -> str:
        return self.env_id or self.package

    @property
    def resolved_family(self) -> str:
        if self.family_name:
            return self.family_name
        short = self.package.split("/")[-1].replace("-", "_")
        return f"verifiers_{short}"

    def normalized_dict(self) -> dict[str, Any]:
        """Deterministic JSON-serializable representation for content-addressed hashing."""
        return {
            "package": str(self.package),
            "version": str(self.version),
            "verifiers_pin": str(self.verifiers_pin),
            "loader_mode": str(self.loader_mode).lower(),
            "hf_datasets": list(self.hf_datasets),
            "extra_pip": list(self.extra_pip),
            "resource_lane": str(self.resource_lane),
            "env_args": _canonicalize(self.env_args),
            "env_id": self.env_id,
            "eval_split": bool(self.eval_split),
        }


def _canonicalize(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- Transport protocol & stdio JSON-RPC
ReverseRPCHandler = Callable[[str, Mapping[str, Any]], Awaitable[Any]]


class WorkerTransport(Protocol):
    """Pluggable lifecycle + JSON-RPC transport to an isolated worker."""

    @property
    def is_alive(self) -> bool: ...

    async def start(self) -> None: ...

    async def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
        reverse_rpc_handler: ReverseRPCHandler | None = None,
    ) -> dict[str, Any]: ...

    async def close(self) -> None: ...


class _StdioProcessTransport:
    """Base newline-delimited JSON-RPC 2.0 transport over an async subprocess."""

    def __init__(
        self,
        *,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        container_mode: bool = False,
        container_id: str = "",
        pod_id: str = "local-docker",
    ) -> None:
        self._max_line_bytes = int(max_line_bytes)
        self._container_mode = container_mode
        self._container_id = container_id
        self._pod_id = pod_id
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._stderr_task: asyncio.Task[None] | None = None
        self._req_seq = 0
        self._call_lock = asyncio.Lock()

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_tail)

    async def _spawn_process(self) -> asyncio.subprocess.Process:
        raise NotImplementedError

    async def start(self) -> None:
        if self.is_alive:
            return
        self._stderr_tail.clear()
        self._proc = await self._spawn_process()
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                self._stderr_tail.append(line.decode("utf-8", errors="replace").rstrip("\n"))
        except Exception:
            pass

    async def _write_json(self, payload: Mapping[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise self._classify_crash("worker stdin unavailable")
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            proc.stdin.write(raw)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise self._classify_crash(f"write failed: {exc}") from exc

    async def _read_line_bounded(self, timeout_s: float) -> bytes:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise self._classify_crash("worker stdout unavailable")

        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerTimeoutError(f"worker call timed out after {timeout_s}s")
            try:
                chunk = await asyncio.wait_for(
                    proc.stdout.readuntil(b"\n"),
                    timeout=remaining,
                )
            except asyncio.LimitOverrunError as exc:
                raise WorkerProtocolError(
                    f"worker output frame exceeded limit ({self._max_line_bytes} bytes)"
                ) from exc
            except asyncio.IncompleteReadError as exc:
                if exc.partial:
                    buf.extend(exc.partial)
                if not buf:
                    await self._wait_short_exit()
                    raise self._classify_crash("worker closed stdout unexpectedly") from exc
                break
            except asyncio.TimeoutError as exc:
                raise WorkerTimeoutError(f"worker call timed out after {timeout_s}s") from exc

            buf.extend(chunk)
            if len(buf) > self._max_line_bytes:
                raise WorkerProtocolError(
                    f"worker output frame ({len(buf)} bytes) exceeded cap ({self._max_line_bytes})"
                )
            if buf.endswith(b"\n"):
                break
        return bytes(buf)

    async def _wait_short_exit(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass

    def _classify_crash(self, detail: str) -> Exception:
        rc = self._proc.returncode if self._proc is not None else None
        stderr = self.stderr_tail
        if self._container_mode:
            lost_reason = classify_container_lost_error(stderr, exit_code=rc)
            if lost_reason is not None or rc in (137, 143, 125):
                return SandboxLost(
                    self._pod_id,
                    self._container_id or "verifiers-worker",
                    reason=lost_reason or f"container_exited_{rc}",
                )
        msg = f"{detail} (exit_code={rc})"
        if stderr:
            msg += f" stderr={stderr[-400:]}"
        return WorkerCrashedError(msg)

    async def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
        reverse_rpc_handler: ReverseRPCHandler | None = None,
    ) -> dict[str, Any]:
        async with self._call_lock:
            if not self.is_alive:
                await self.start()

            self._req_seq += 1
            req_id = f"req_{self._req_seq}"
            await self._write_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": dict(params or {}),
                }
            )

            deadline = time.monotonic() + timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerTimeoutError(f"worker RPC {method!r} timed out after {timeout_s}s")

                raw = await self._read_line_bounded(remaining)
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise WorkerProtocolError(f"malformed JSON from worker: {exc}: {text[:160]!r}") from exc
                if not isinstance(msg, Mapping):
                    raise WorkerProtocolError(f"expected JSON object from worker, got {type(msg).__name__}")

                # Reverse-RPC request from worker -> orchestrator (e.g. "judge")
                if "method" in msg:
                    rev_id = msg.get("id")
                    rev_method = str(msg["method"])
                    rev_params = msg.get("params") or {}
                    if reverse_rpc_handler is None:
                        await self._write_json(
                            {
                                "jsonrpc": "2.0",
                                "id": rev_id,
                                "error": {
                                    "code": -32601,
                                    "message": f"No reverse-RPC handler configured for {rev_method!r}",
                                },
                            }
                        )
                        continue
                    try:
                        rev_result = await reverse_rpc_handler(rev_method, rev_params)
                        await self._write_json(
                            {"jsonrpc": "2.0", "id": rev_id, "result": rev_result}
                        )
                    except Exception as exc:
                        await self._write_json(
                            {
                                "jsonrpc": "2.0",
                                "id": rev_id,
                                "error": {
                                    "code": -32001,
                                    "message": f"{type(exc).__name__}: {exc}",
                                },
                            }
                        )
                    continue

                if msg.get("id") != req_id:
                    continue

                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    emsg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                    raise WorkerProtocolError(f"worker error in {method}: {emsg}")

                result = msg.get("result")
                if not isinstance(result, Mapping):
                    return {"value": result}
                return dict(result)

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.write(
                        (json.dumps({"jsonrpc": "2.0", "id": "close", "method": "close", "params": {}}) + "\n").encode("utf-8")
                    )
                    await proc.stdin.drain()
                    proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass
            # Allow event loop to finalize subprocess pipe transports cleanly
            await asyncio.sleep(0)
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except BaseException:
                pass
        self._stderr_task = None


class SubprocessTransport(_StdioProcessTransport):
    """Isolated local subprocess transport for CPU unit tests (clean env, temp cwd)."""

    def __init__(
        self,
        *,
        python_bin: str | None = None,
        worker_script: Path | str = WORKER_SCRIPT_PATH,
        extra_pythonpath: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    ) -> None:
        super().__init__(max_line_bytes=max_line_bytes, container_mode=False)
        self.python_bin = python_bin or sys.executable
        self.worker_script = str(worker_script)
        self.extra_pythonpath = [str(p) for p in extra_pythonpath]
        self.extra_env = dict(extra_env or {})
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def build_env(self) -> dict[str, str]:
        env = sanitize_worker_env(self.extra_env, offline_hf=True)
        # Preserve minimal PATH for python binary resolution only
        env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        if self.extra_pythonpath:
            env["PYTHONPATH"] = os.pathsep.join(self.extra_pythonpath)
        assert_clean_worker_env(env)
        return env

    async def _spawn_process(self) -> asyncio.subprocess.Process:
        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="tsarena_vf_worker_")
        env = self.build_env()
        return await asyncio.create_subprocess_exec(
            self.python_bin,
            self.worker_script,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self._tmpdir.name,
            env=env,
            limit=self._max_line_bytes + 4096,
        )

    async def close(self) -> None:
        await super().close()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


@dataclass(frozen=True)
class ContainerHardeningConfig:
    """Hardened ``docker run`` security limits for untrusted Hub env containers."""

    docker_bin: str = "docker"
    network: str = "none"
    pids_limit: int = 256
    memory: str = "2g"
    cpus: str = "2"
    read_only: bool = True
    tmpfs_size: str = "512m"
    user: str | None = "1000:1000"
    labels: Mapping[str, str] = field(default_factory=lambda: {"tsarena.verifiers_bridge": "1"})
    worker_entrypoint: tuple[str, ...] = ("python3", "/opt/tsarena/verifiers_worker.py")


class ContainerTransport(_StdioProcessTransport):
    """Hardened ``docker run --network=none`` transport for untrusted Prime Hub images."""

    def __init__(
        self,
        image: str,
        *,
        hardening: ContainerHardeningConfig | None = None,
        extra_env: Mapping[str, str] | None = None,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    ) -> None:
        cid = f"tsarena-vf-{uuid.uuid4().hex[:12]}"
        super().__init__(
            max_line_bytes=max_line_bytes,
            container_mode=True,
            container_id=cid,
            pod_id="local-docker",
        )
        self.image = image
        self.hardening = hardening or ContainerHardeningConfig()
        self.extra_env = dict(extra_env or {})

    def build_docker_argv(self) -> list[str]:
        h = self.hardening
        worker_env = sanitize_worker_env(self.extra_env, offline_hf=True)
        assert_clean_worker_env(worker_env)

        argv = [
            h.docker_bin,
            "run",
            "-i",
            "--rm",
            "--name",
            self._container_id,
            f"--network={h.network}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--pids-limit={int(h.pids_limit)}",
            f"--memory={h.memory}",
            f"--cpus={h.cpus}",
        ]
        if h.read_only:
            argv.append("--read-only")
            argv.extend(["--tmpfs", f"/tmp:rw,nosuid,size={h.tmpfs_size}"])
        if h.user:
            argv.extend(["--user", h.user])
        for k, v in sorted(h.labels.items()):
            argv.extend(["--label", f"{k}={v}"])
        for k, v in sorted(worker_env.items()):
            argv.extend(["-e", f"{k}={v}"])
        argv.append(self.image)
        argv.extend(h.worker_entrypoint)
        return argv

    async def _spawn_process(self) -> asyncio.subprocess.Process:
        argv = self.build_docker_argv()
        # Pass minimal host env only so docker CLI finds DOCKER_HOST/PATH, never into container
        cli_env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")
        }
        return await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=cli_env,
            limit=self._max_line_bytes + 4096,
        )

    async def close(self) -> None:
        await super().close()
        # Best-effort force remove in case docker run lingered after kill
        try:
            p = await asyncio.create_subprocess_exec(
                self.hardening.docker_bin,
                "rm",
                "-f",
                self._container_id,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(p.wait(), timeout=5.0)
        except Exception:
            pass


# --------------------------------------------------------------------------- Adapter
class VerifiersBridgeAdapter:
    """Generic ``EnvAdapter`` running any pinned ``verifiers`` env over JSON-RPC."""

    def __init__(
        self,
        spec: VerifiersEnvSpec,
        *,
        transport_factory: Callable[[], WorkerTransport] | None = None,
        judge_redirect_config: JudgeRedirectConfig | None = None,
        call_timeout_s: float | None = None,
    ) -> None:
        self.spec = spec
        self.family = spec.resolved_family
        self._transport_factory = transport_factory or self._default_transport_factory
        self._judge_redirect_config = judge_redirect_config or JudgeRedirectConfig()
        self._call_timeout_s = float(call_timeout_s or spec.call_timeout_s)
        self._transport: WorkerTransport | None = None
        self._init_info: dict[str, Any] | None = None
        self._lifecycle_lock = asyncio.Lock()

    def _default_transport_factory(self) -> WorkerTransport:
        if self.spec.image:
            return ContainerTransport(self.spec.image)
        raise ValueError(
            "VerifiersBridgeAdapter requires spec.image (for ContainerTransport) "
            "or an explicit transport_factory"
        )

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": self.spec.max_tokens * max(1, min(self.spec.max_turns, 4)),
            "sandbox_needed": bool(self.spec.image),
            "judge_calls": 0,
            "cpu_s": 2.0,
            "resource_lane": self.spec.resource_lane,
        }

    def image_requirements(self, task: TaskSpec) -> list[str]:
        if task.images:
            return list(task.images)
        if self.spec.image:
            return [self.spec.image]
        return []

    async def _ensure_worker_ready(
        self,
        *,
        reverse_rpc_handler: ReverseRPCHandler | None = None,
        force_restart: bool = False,
    ) -> dict[str, Any]:
        async with self._lifecycle_lock:
            if force_restart and self._transport is not None:
                await self._transport.close()
                self._transport = None
                self._init_info = None

            if self._transport is not None and self._transport.is_alive and self._init_info is not None:
                return self._init_info

            if self._transport is not None:
                await self._transport.close()
            self._transport = self._transport_factory()
            await self._transport.start()
            info = await self._transport.call(
                "init",
                {
                    "env_id": self.spec.resolved_env_id,
                    "package": self.spec.package,
                    "env_args": dict(self.spec.env_args),
                    "loader_mode": self.spec.loader_mode,
                    "eval_split": self.spec.eval_split,
                    "max_turns": self.spec.max_turns,
                },
                timeout_s=max(self._call_timeout_s, 60.0),
                reverse_rpc_handler=reverse_rpc_handler,
            )
            proto = str(info.get("protocol_version", ""))
            if proto != EXPECTED_PROTOCOL_VERSION:
                raise WorkerProtocolError(
                    f"Protocol version mismatch: expected {EXPECTED_PROTOCOL_VERSION!r}, got {proto!r}"
                )
            self._init_info = dict(info)
            return self._init_info

    async def list_tasks(self, *, offset: int = 0, limit: int = 100) -> dict[str, Any]:
        await self._ensure_worker_ready()
        assert self._transport is not None
        return await self._transport.call(
            "list_tasks",
            {"offset": offset, "limit": limit},
            timeout_s=self._call_timeout_s,
        )

    async def close(self) -> None:
        async with self._lifecycle_lock:
            if self._transport is not None:
                await self._transport.close()
                self._transport = None
                self._init_info = None

    def _build_reverse_rpc_handler(
        self,
        ctx: EvalContext,
        task_id: str,
    ) -> ReverseRPCHandler:
        judge_handler: JudgePoolRedirectHandler | None = None
        if ctx.judge_pool is not None:
            judge_handler = JudgePoolRedirectHandler(
                ctx.judge_pool,
                config=self._judge_redirect_config,
            )

        async def _handler(method: str, params: Mapping[str, Any]) -> Any:
            if method == "judge":
                if judge_handler is None:
                    raise JudgeError("No judge_pool configured on EvalContext")
                return await judge_handler.handle_judge_rpc(
                    params,
                    task_id=task_id,
                    seat_id=ctx.seat_id,
                    env_id=self.spec.resolved_env_id,
                )
            raise WorkerProtocolError(f"Unsupported reverse-RPC method: {method!r}")

        return _handler

    async def rollout(
        self,
        task: TaskSpec,
        policy_client: PolicyClientProtocol,
        ctx: EvalContext,
    ) -> Rollout:
        chat_policy = ensure_chat_policy(policy_client)
        rollout_key = f"{ctx.epoch_id}:{ctx.seat_id}:{task.task_id}"
        task_index = int(task.metadata.get("task_index", 0))
        seed = task.metadata.get("seed")
        max_tokens = int(task.metadata.get("max_tokens", self.spec.max_tokens))
        reverse_handler = self._build_reverse_rpc_handler(ctx, task.task_id)

        retries = 0
        last_error: str | None = None
        t_start = time.monotonic()

        for attempt in range(ctx.max_restart_retries + 1):
            if attempt > 0:
                retries += 1
            try:
                init_info = await self._ensure_worker_ready(
                    reverse_rpc_handler=reverse_handler,
                    force_restart=(attempt > 0),
                )
                assert self._transport is not None

                expose_oracle = bool(task.metadata.get("expose_oracle_info", False))
                t_reset = time.monotonic()
                reset_res = await self._transport.call(
                    "reset",
                    {
                        "task_index": task_index,
                        "seed": seed,
                        "rollout_id": f"{rollout_key}:a{attempt}",
                        "include_oracle_info": expose_oracle,
                    },
                    timeout_s=self._call_timeout_s,
                    reverse_rpc_handler=reverse_handler,
                )
                reset_s = time.monotonic() - t_reset

                worker_rollout_id = str(reset_res["rollout_id"])
                messages: list[dict[str, Any]] = list(reset_res.get("messages") or [])
                tools: list[dict[str, Any]] = list(reset_res.get("tools") or [])
                reset_info: dict[str, Any] = dict(reset_res.get("info") or {})
                max_turns = int(
                    task.metadata.get(
                        "max_turns",
                        reset_res.get("max_turns") or self.spec.max_turns,
                    )
                )

                turns = 0
                tokens_used = 0
                policy_latency_s = 0.0
                env_step_s = 0.0
                engine_id = ""
                tool_calls_total = 0
                finish_reasons: list[str] = []
                command_log: list[str] = []
                last_assistant_text = ""

                for turn in range(max(1, max_turns)):
                    policy_meta: dict[str, Any] = {
                        "task_id": task.task_id,
                        "task_index": task_index,
                        "env_id": self.spec.resolved_env_id,
                        "turn": turn,
                        "max_turns": max_turns,
                    }
                    if expose_oracle:
                        policy_meta["oracle_answer"] = reset_info.get("oracle_answer")
                        policy_meta["oracle_info"] = reset_info.get("oracle_info")

                    resp = await chat_policy.generate_chat(
                        ctx.seat_id,
                        messages,
                        rollout_id=rollout_key,
                        family=self.family,
                        turn=turn,
                        max_tokens=max_tokens,
                        tools=tools if tools else None,
                        tool_choice="auto" if tools else None,
                        metadata=policy_meta,
                    )
                    turns += 1
                    tokens_used += int(resp.tokens)
                    policy_latency_s += float(resp.latency_s)
                    if resp.engine_id:
                        engine_id = resp.engine_id
                    finish_reasons.append(resp.finish_reason)
                    last_assistant_text = resp.text

                    norm_tcs = [tc.to_dict() for tc in resp.parsed_tool_calls()]
                    tool_calls_total += len(norm_tcs)
                    for tc in norm_tcs:
                        command_log.append(f"tool:{tc['name']}({tc['arguments'][:120]})")

                    asst_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": resp.text,
                    }
                    if norm_tcs:
                        asst_msg["tool_calls"] = norm_tcs
                    messages.append(asst_msg)

                    t_step = time.monotonic()
                    step_res = await self._transport.call(
                        "step",
                        {
                            "rollout_id": worker_rollout_id,
                            "assistant_message": asst_msg,
                        },
                        timeout_s=self._call_timeout_s,
                        reverse_rpc_handler=reverse_handler,
                    )
                    env_step_s += time.monotonic() - t_step

                    new_msgs = list(step_res.get("messages") or [])
                    messages.extend(new_msgs)
                    if bool(step_res.get("done", False)):
                        break

                t_score = time.monotonic()
                score_res = await self._transport.call(
                    "score",
                    {"rollout_id": worker_rollout_id},
                    timeout_s=self._call_timeout_s,
                    reverse_rpc_handler=reverse_handler,
                )
                score_s = time.monotonic() - t_score

                raw_reward = float(score_res.get("reward", 0.0) or 0.0)
                norm_reward = max(0.0, min(1.0, raw_reward))
                metrics = dict(score_res.get("metrics") or {})

                return Rollout(
                    task_id=task.task_id,
                    family=self.family,
                    seat_id=ctx.seat_id,
                    output=last_assistant_text,
                    turns=turns,
                    command_log=command_log,
                    status="ok",
                    tokens_used=tokens_used,
                    latency_s=time.monotonic() - t_start,
                    engine_id=engine_id,
                    retries=retries,
                    metadata={
                        "raw_reward": raw_reward,
                        "normalized_reward": norm_reward,
                        "metrics": metrics,
                        "turns": turns,
                        "tool_calls_count": tool_calls_total,
                        "finish_reasons": finish_reasons,
                        "timings": {
                            "reset_s": round(reset_s, 6),
                            "policy_s": round(policy_latency_s, 6),
                            "env_step_s": round(env_step_s, 6),
                            "score_s": round(score_s, 6),
                            "total_s": round(time.monotonic() - t_start, 6),
                        },
                        "verifiers_version": init_info.get("verifiers_version", "unknown"),
                        "loader_mode": init_info.get("loader_mode", self.spec.loader_mode),
                        "env_class": init_info.get("env_class", ""),
                        "env_id": self.spec.resolved_env_id,
                        "env_version": self.spec.version,
                        "image_digest": self.spec.image_digest,
                        "task_index": task_index,
                    },
                )

            except (SandboxLost, SandboxFleetError, WorkerCrashedError, WorkerTimeoutError) as exc:
                last_error = f"{type(exc).__name__}:{exc}"
                await self.close()
                continue
            except (JudgeCircuitOpenError, JudgeError) as exc:
                last_error = f"{type(exc).__name__}:{exc}"
                break
            except WorkerProtocolError as exc:
                # If the worker reported a judge circuit/error over RPC, classify as infra_error
                last_error = f"{type(exc).__name__}:{exc}"
                await self.close()
                if "JudgeCircuitOpenError" in str(exc) or "JudgeError" in str(exc):
                    break
                continue

        return Rollout(
            task_id=task.task_id,
            family=self.family,
            seat_id=ctx.seat_id,
            output="",
            turns=0,
            status="infra_error",
            latency_s=time.monotonic() - t_start,
            retries=retries,
            error=last_error or "verifiers_bridge_failed",
            metadata={
                "env_id": self.spec.resolved_env_id,
                "env_version": self.spec.version,
                "image_digest": self.spec.image_digest,
            },
        )

    async def grade(
        self,
        task: TaskSpec,
        rollout: Rollout,
        ctx: EvalContext,
    ) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
                details={
                    "reason": rollout.error or f"rollout_status_{rollout.status}",
                    "env_id": self.spec.resolved_env_id,
                },
            )

        raw_score = rollout.metadata.get("normalized_reward")
        if raw_score is None:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error",
                details={"reason": "missing_worker_score"},
            )

        score = max(0.0, min(1.0, float(raw_score)))
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=score,
            status="ok",
            details={
                "raw_reward": rollout.metadata.get("raw_reward", score),
                "metrics": dict(rollout.metadata.get("metrics") or {}),
                "verifiers_version": rollout.metadata.get("verifiers_version"),
                "loader_mode": rollout.metadata.get("loader_mode"),
                "env_id": self.spec.resolved_env_id,
                "env_version": self.spec.version,
                "image_digest": self.spec.image_digest,
                "turns": rollout.turns,
                "tool_calls_count": rollout.metadata.get("tool_calls_count", 0),
            },
        )


__all__ = [
    "ContainerHardeningConfig",
    "ContainerTransport",
    "EXPECTED_PROTOCOL_VERSION",
    "SubprocessTransport",
    "VerifiersBridgeAdapter",
    "VerifiersBridgeError",
    "VerifiersEnvSpec",
    "WORKER_SCRIPT_PATH",
    "WorkerCrashedError",
    "WorkerProtocolError",
    "WorkerTimeoutError",
    "WorkerTransport",
]
