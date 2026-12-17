"""Tests for SandboxFleetProtocol, FleetManifestProtocol, and EnvRegistry."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from tsarena.envs import (
    ENV_REGISTRY,
    EnvAdapter,
    EnvRegistry,
    ExecResult,
    FleetManifestProtocol,
    SandboxFleetProtocol,
    SandboxHandle,
    TaskSpec,
)


class _MinimalFleet:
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
        return SandboxHandle(
            handle_id="h1",
            pod_id="p1",
            container_id="c1",
            image=image,
            task_id=task_id,
            priority=priority,
            lease_id="l1",
            created_at=0.0,
            on_preempt=on_preempt,
        )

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
        return ExecResult(stdout="ok", stderr="", exit_code=0, duration_s=0.01)

    async def release(self, handle: SandboxHandle) -> None:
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
        h = await self.acquire(
            image, task_id, priority=priority, timeout=timeout, on_preempt=on_preempt, resources=resources
        )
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


class _ManifestFleet(_MinimalFleet):
    async def push_manifest(
        self,
        epoch_id: int | str,
        required_now: Sequence[str],
        required_next: Sequence[str],
    ) -> dict[str, Any]:
        return {"epoch_id": epoch_id}

    async def pre_create(self, image: str, n: int, *, lane: str = "grading") -> int:
        return n


def test_sandbox_fleet_protocol_structural_check() -> None:
    fleet = _MinimalFleet()
    assert isinstance(fleet, SandboxFleetProtocol)
    assert not isinstance(fleet, FleetManifestProtocol)

    mfleet = _ManifestFleet()
    assert isinstance(mfleet, SandboxFleetProtocol)
    assert isinstance(mfleet, FleetManifestProtocol)


def test_builtin_env_registry_discovery() -> None:
    families = ENV_REGISTRY.families()
    expected = {
        "swe",
        "terminal",
        "primerl",
        "math",
        "code",
        "ifeval",
        "llm_judge",
        "structured_output",
        "tool_use",
    }
    assert expected.issubset(set(families))
    for fam in expected:
        adapter = ENV_REGISTRY.create(fam)
        assert isinstance(adapter, EnvAdapter)
        prof = adapter.resource_profile()
        assert {"gpu_tokens_est", "sandbox_needed", "judge_calls", "cpu_s"}.issubset(prof.keys())
        imgs = adapter.image_requirements(TaskSpec(task_id="t1", family=fam, prompt="hi"))
        assert isinstance(imgs, list)


def test_custom_registry_registration() -> None:
    reg = EnvRegistry()

    @reg.register("custom_family")
    class _CustomEnv:
        family = "custom_family"

        async def rollout(self, task, policy_client, ctx):
            raise NotImplementedError

        async def grade(self, task, rollout, ctx):
            raise NotImplementedError

        def resource_profile(self):
            return {"gpu_tokens_est": 100, "sandbox_needed": False, "judge_calls": 0, "cpu_s": 0.01}

        def image_requirements(self, task):
            return []

    assert reg.has("custom_family")
    assert isinstance(reg.create("custom_family"), EnvAdapter)
