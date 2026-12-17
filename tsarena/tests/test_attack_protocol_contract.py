"""Attack Suite 5: Frozen AFF-221 (bb/tsarena-sandbox-fleet@3d1e8bdb) protocol contract diff & shim tests."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from tsarena.envs.fleet_protocol import (
    AcquireTimeoutError,
    ExecResult,
    FleetManifestProtocol,
    PreemptedError,
    SandboxFleetError,
    SandboxFleetProtocol,
    SandboxHandle,
    SandboxLost,
)
from tsarena.envs.fleet_shim import SandboxFleetManifestShim
from tsarena.mock_subnet.mock_fleet import MockSandboxFleet

# Frozen parameter specification copied directly from bb/tsarena-sandbox-fleet@3d1e8bdb
# client.py & router.py (without importing sandbox_fleet).
# Each entry: (param_name, kind_name, has_default, default_value)
_NO_DEFAULT = object()

AFF221_CLIENT_SIGNATURES: dict[str, list[tuple[str, str, bool, Any]]] = {
    "acquire": [
        ("image", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("task_id", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("priority", "KEYWORD_ONLY", True, "eval"),
        ("timeout", "KEYWORD_ONLY", True, 60.0),
        ("on_preempt", "KEYWORD_ONLY", True, None),
        ("resources", "KEYWORD_ONLY", True, None),
    ],
    "exec": [
        ("handle", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("cmd", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("timeout", "KEYWORD_ONLY", True, 60.0),
        ("env", "KEYWORD_ONLY", True, None),
        ("workdir", "KEYWORD_ONLY", True, None),
        ("stdin", "KEYWORD_ONLY", True, None),
        ("max_output_bytes", "KEYWORD_ONLY", True, 1_048_576),
    ],
    "release": [
        ("handle", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
    ],
    "sandbox": [
        ("image", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("task_id", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("priority", "KEYWORD_ONLY", True, "eval"),
        ("timeout", "KEYWORD_ONLY", True, 60.0),
        ("on_preempt", "KEYWORD_ONLY", True, None),
        ("resources", "KEYWORD_ONLY", True, None),
    ],
    "ensure_capacity": [
        ("target_containers", "POSITIONAL_OR_KEYWORD", False, _NO_DEFAULT),
        ("images", "KEYWORD_ONLY", True, None),
    ],
    "status": [],
}

AFF221_SANDBOX_HANDLE_FIELDS: list[tuple[str, bool, Any]] = [
    ("handle_id", False, _NO_DEFAULT),
    ("pod_id", False, _NO_DEFAULT),
    ("container_id", False, _NO_DEFAULT),
    ("image", False, _NO_DEFAULT),
    ("task_id", False, _NO_DEFAULT),
    ("priority", False, _NO_DEFAULT),
    ("lease_id", False, _NO_DEFAULT),
    ("created_at", False, _NO_DEFAULT),
    ("preempted", True, False),
    ("released", True, False),
    ("on_preempt", True, None),
    ("warm_hit", True, False),
]

AFF221_EXEC_RESULT_CORE_FIELDS: list[tuple[str, bool, Any]] = [
    ("stdout", False, _NO_DEFAULT),
    ("stderr", False, _NO_DEFAULT),
    ("exit_code", False, _NO_DEFAULT),
    ("duration_s", False, _NO_DEFAULT),
    ("timed_out", True, False),
    ("truncated", True, False),
]


def _extract_params(fn: Any) -> list[tuple[str, str, bool, Any]]:
    sig = inspect.signature(fn)
    out = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        has_def = p.default is not inspect.Parameter.empty
        out.append((name, p.kind.name, has_def, p.default if has_def else _NO_DEFAULT))
    return out


def test_aff221_exact_signature_contract_on_protocol_and_mock_fleet() -> None:
    """Every method name, parameter order, kw-only-ness, and default must match AFF-221@3d1e8bdb exactly."""
    for target_cls in (SandboxFleetProtocol, MockSandboxFleet, SandboxFleetManifestShim):
        for method_name, expected in AFF221_CLIENT_SIGNATURES.items():
            method = getattr(target_cls, method_name)
            actual = _extract_params(method)
            assert actual == expected, (
                f"Signature drift in {target_cls.__name__}.{method_name}:\n"
                f"  expected={expected}\n  actual  ={actual}"
            )


def test_aff221_dataclasses_and_exceptions_contract() -> None:
    """SandboxHandle, ExecResult, and all 4 exception constructors match AFF-221@3d1e8bdb."""
    handle_fields = [
        (f.name, f.default is not dataclasses.MISSING, f.default if f.default is not dataclasses.MISSING else _NO_DEFAULT)
        for f in dataclasses.fields(SandboxHandle)
    ]
    assert handle_fields == AFF221_SANDBOX_HANDLE_FIELDS

    exec_fields = [
        (f.name, f.default is not dataclasses.MISSING, f.default if f.default is not dataclasses.MISSING else _NO_DEFAULT)
        for f in dataclasses.fields(ExecResult)
    ]
    # All 6 core AFF-221 fields must match in exact order & defaults (optional extra kw fields allowed after)
    assert exec_fields[: len(AFF221_EXEC_RESULT_CORE_FIELDS)] == AFF221_EXEC_RESULT_CORE_FIELDS

    # Exception hierarchy & positional constructor args
    assert issubclass(SandboxLost, SandboxFleetError)
    assert issubclass(PreemptedError, SandboxFleetError)
    assert issubclass(AcquireTimeoutError, SandboxFleetError)

    e_lost = SandboxLost("pod-1", "ctr-1")
    assert e_lost.pod_id == "pod-1" and e_lost.container_id == "ctr-1" and e_lost.reason == "pod_lost"

    e_pre = PreemptedError("h-1")
    assert e_pre.handle_id == "h-1" and e_pre.reason == "preempted_for_eval"

    e_to = AcquireTimeoutError("timeout")
    assert isinstance(e_to, SandboxFleetError)


def test_manifest_shim_against_aff221_real_client_fake() -> None:
    """Test SandboxFleetManifestShim against a fake implementing exact AFF-221 apply_manifest/commit_manifest/schedule_warm."""

    @dataclass
    class _FakeManifestApplyResult:
        plan: Any
        pod_results: dict[str, dict[str, Any]]
        total_delta_pulled: int
        total_evicted: int

    class _FakeAFF221Client:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        async def acquire(
            self,
            image: str,
            task_id: str,
            *,
            priority: str = "eval",
            timeout: float = 60.0,
            on_preempt: Callable[[SandboxHandle], Any] | None = None,
            resources: Mapping[str, Any] | None = None,
        ) -> SandboxHandle:
            self.calls.append(("acquire", image))
            return SandboxHandle("h1", "p1", "c1", image, task_id, priority, "l1", 0.0, on_preempt=on_preempt)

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
        ) -> ExecResult:
            self.calls.append(("exec", cmd))
            return ExecResult("ok", "", 0, 0.01)

        async def release(self, handle: SandboxHandle) -> None:
            self.calls.append(("release", handle.handle_id))
            handle.released = True

        @asynccontextmanager
        async def sandbox(
            self,
            image: str,
            task_id: str,
            *,
            priority: str = "eval",
            timeout: float = 60.0,
            on_preempt: Callable[[SandboxHandle], Any] | None = None,
            resources: Mapping[str, Any] | None = None,
        ) -> AsyncIterator[SandboxHandle]:
            h = await self.acquire(image, task_id, priority=priority, timeout=timeout, on_preempt=on_preempt, resources=resources)
            try:
                yield h
            finally:
                await self.release(h)

        async def ensure_capacity(
            self,
            target_containers: int,
            *,
            images: Sequence[str] | None = None,
        ) -> dict[str, Any]:
            return {"target_containers": target_containers}

        def status(self) -> dict[str, Any]:
            return {"live_containers": 0}

        async def apply_manifest(
            self,
            current_images: Sequence[str],
            next_images: Sequence[str],
            player_counts: Mapping[str, int] | None = None,
            *,
            planner_cfg: Any = None,
            pre_pull_next: bool = True,
            gc_if_low_disk: bool = True,
        ) -> _FakeManifestApplyResult:
            self.calls.append(("apply_manifest", (list(current_images), list(next_images))))
            return _FakeManifestApplyResult(plan=None, pod_results={}, total_delta_pulled=3, total_evicted=1)

        async def commit_manifest(self, *, gc: bool = True) -> dict[str, dict[str, Any]]:
            self.calls.append(("commit_manifest", gc))
            return {}

        async def schedule_warm(
            self, demand: Mapping[str, int], *, deadline: float | None = 120.0
        ) -> dict[str, dict[str, Any]]:
            self.calls.append(("schedule_warm", dict(demand)))
            return {"pod-0": {"scheduled": sum(demand.values())}}

    async def _run() -> None:
        fake = _FakeAFF221Client()
        shim = SandboxFleetManifestShim(fake)
        assert isinstance(shim, SandboxFleetProtocol)
        assert isinstance(shim, FleetManifestProtocol)

        r1 = await shim.push_manifest(1, ["img-a"], ["img-b"])
        assert r1 == {"epoch_id": 1, "pulled": 3, "evicted": 1, "required_now": 1, "required_next": 1}

        # Epoch 2 push must commit epoch 1 first, then apply epoch 2
        r2 = await shim.push_manifest(2, ["img-b"], ["img-c"])
        assert r2["epoch_id"] == 2
        assert ("commit_manifest", True) in fake.calls

        warmed = await shim.pre_create("img-b", 4, lane="grading")
        assert warmed == 4
        assert ("schedule_warm", {"img-b": 4}) in fake.calls

        async with shim.sandbox("img-b", "t1") as h:
            res = await shim.exec(h, "echo hi")
            assert res.exit_code == 0

    asyncio.run(_run())
