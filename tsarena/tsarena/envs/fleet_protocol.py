"""Structural protocol matching AFF-221's SandboxFleetClient.

Defines local mirrors of the handle, exec result, and exception types so
``tsarena.envs`` and ``tsarena.mock_subnet`` do not import ``sandbox_fleet``
directly while remaining 100% drop-in compatible with the real client.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    AsyncContextManager,
    Callable,
    Mapping,
    Protocol,
    Sequence,
    runtime_checkable,
)


class SandboxFleetError(Exception):
    """Base exception for sandbox fleet routing and client operations."""


class SandboxLost(SandboxFleetError):
    """Raised when an acquired sandbox's pod died/evicted or its container vanished."""

    def __init__(
        self,
        pod_id: str,
        container_id: str,
        reason: str = "pod_lost",
        *,
        fault_id: str | None = None,
    ) -> None:
        super().__init__(f"sandbox lost on pod={pod_id} container={container_id}: {reason}")
        self.pod_id = pod_id
        self.container_id = container_id
        self.reason = reason
        self.fault_id = fault_id


class PreemptedError(SandboxFleetError):
    """Raised when a low-priority sandbox lease was preempted for a high-priority eval."""

    def __init__(
        self,
        handle_id: str,
        reason: str = "preempted_for_eval",
        *,
        fault_id: str | None = None,
    ) -> None:
        super().__init__(f"sandbox handle {handle_id} preempted: {reason}")
        self.handle_id = handle_id
        self.reason = reason
        self.fault_id = fault_id


class AcquireTimeoutError(SandboxFleetError):
    """Raised when acquiring a sandbox times out waiting in the backpressure queue."""


_CONTAINER_LOST_PATTERNS: tuple[tuple[str, str], ...] = (
    ("is not running", "container_not_running"),
    ("no such container", "no_such_container"),
    ("is restarting", "container_restarting"),
    ("cannot exec in a stopped", "container_stopped"),
    ("container is dead", "container_dead"),
    ("container not found", "no_such_container"),
)


def classify_container_lost_error(
    message: str,
    exit_code: int | None = None,
    *,
    timed_out: bool = False,
) -> str | None:
    """Return a canonical ``SandboxLost`` reason if a docker exec/CLI error indicates a dead container."""
    low = (message or "").lower()
    for needle, reason in _CONTAINER_LOST_PATTERNS:
        if needle in low:
            return reason
    if not timed_out and exit_code == 137:
        return "container_killed_sigkill"
    return None


@dataclass(frozen=True)
class ExecResult:
    """Result of executing a command inside a sandbox container."""

    stdout: str
    stderr: str
    exit_code: int
    duration_s: float
    timed_out: bool = False
    truncated: bool = False
    fault_id: str | None = None


@dataclass
class SandboxHandle:
    """Lease handle for an acquired sandbox container."""

    handle_id: str
    pod_id: str
    container_id: str
    image: str
    task_id: str
    priority: str
    lease_id: str
    created_at: float
    preempted: bool = False
    released: bool = False
    on_preempt: Callable[[SandboxHandle], Any] | None = None
    warm_hit: bool = False


@runtime_checkable
class SandboxFleetProtocol(Protocol):
    """Async sandbox fleet client protocol matching AFF-221 ``SandboxFleetClient``."""

    async def acquire(
        self,
        image: str,
        task_id: str,
        *,
        priority: str = "eval",
        timeout: float = 60.0,
        on_preempt: Callable[[SandboxHandle], Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> SandboxHandle: ...

    async def exec(
        self,
        handle: SandboxHandle,
        cmd: Sequence[str] | str,
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> ExecResult: ...

    async def release(self, handle: SandboxHandle) -> None: ...

    def sandbox(
        self,
        image: str,
        task_id: str,
        *,
        priority: str = "eval",
        timeout: float = 60.0,
        on_preempt: Callable[[SandboxHandle], Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> AsyncContextManager[SandboxHandle]: ...

    async def ensure_capacity(
        self,
        target_containers: int,
        *,
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]: ...

    def status(self) -> dict[str, Any]: ...


@runtime_checkable
class FleetManifestProtocol(Protocol):
    """Optional manifest & lookahead pre-create extension checked via ``hasattr``."""

    async def push_manifest(
        self,
        epoch_id: int | str,
        required_now: Sequence[str],
        required_next: Sequence[str],
    ) -> dict[str, Any]: ...

    async def pre_create(
        self,
        image: str,
        n: int,
        *,
        lane: str = "grading",
    ) -> int: ...
