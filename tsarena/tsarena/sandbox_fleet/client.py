"""Async SandboxFleetClient for eval boxes (high priority) and generator (low priority)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from .manifest import (
    EpochManifest,
    ManifestApplyResult,
    apply_manifest as _apply_manifest,
    commit_manifest as _commit_manifest,
    schedule_lookahead_warm as _schedule_lookahead_warm,
)
from .planner import PlannerConfig
from .provisioner import FleetProvisioner, PodRecord
from .router import (
    AcquireTimeoutError,
    ExecResult,
    FleetRouter,
    PreemptedError,
    SandboxFleetError,
    SandboxHandle,
    SandboxLost,
    pod_image_shards,
)


class SandboxFleetClient:
    """High-level async client over ``FleetRouter`` and optional ``FleetProvisioner``."""

    def __init__(
        self,
        router: FleetRouter,
        *,
        provisioner: FleetProvisioner | None = None,
    ) -> None:
        self.router = router
        self.provisioner = provisioner

    def start(self) -> None:
        self.router.start()

    async def close(self) -> None:
        await self.router.close()

    def register_pod_record(self, pod: PodRecord) -> None:
        """Register a provisioned ``PodRecord`` into the live router."""
        self.router.register_pod(
            pod.pod_id,
            pod.endpoint,
            name=pod.name,
            huid=pod.huid,
            max_containers=max(1, pod.estimated_capacity or 1024),
            active_exec_cap=max(1, int(max(1, pod.cpu_count) * 0.9)),
            total_ram_gb=pod.ram_gb or 256.0,
            free_ram_gb=max(0.0, (pod.ram_gb or 256.0) * 0.85),
            disk_free_gb=pod.disk_gb or 200.0,
            cached_images=pod.cached_images,
        )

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
        return await self.router.acquire(
            image,
            task_id,
            priority=priority,
            timeout=timeout,
            on_preempt=on_preempt,
            resources=resources,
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
        return await self.router.exec(
            handle,
            cmd,
            timeout=timeout,
            env=env,
            workdir=workdir,
            stdin=stdin,
            max_output_bytes=max_output_bytes,
        )

    async def release(self, handle: SandboxHandle) -> None:
        await self.router.release(handle)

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
        """Async context manager that acquires a sandbox and guarantees release."""
        handle = await self.acquire(
            image,
            task_id,
            priority=priority,
            timeout=timeout,
            on_preempt=on_preempt,
            resources=resources,
        )
        try:
            yield handle
        finally:
            await self.release(handle)

    async def ensure_capacity(
        self,
        target_containers: int,
        *,
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Scale up via provisioner if needed and pre-warm ``images`` across HRW replicas."""
        added_pods: list[str] = []
        current_cap = self.router.total_capacity()
        if current_cap < target_containers and self.provisioner is not None:
            def _on_ready(pod: PodRecord) -> None:
                self.register_pod_record(pod)
                added_pods.append(pod.pod_id)

            await self.provisioner.scale_up(
                target_containers=target_containers,
                images=images,
                on_pod_ready=_on_ready,
            )

        warmed_pods = 0
        if images:
            healthy = self.router.healthy_pods()
            pod_ids = [p.pod_id for p in healthy]
            shards = pod_image_shards(
                images, pod_ids, replicas=self.router.config.image_replicas
            )
            pull_coros = []
            for slot in healthy:
                missing = [img for img in shards.get(slot.pod_id, []) if img not in slot.cached_images]
                if missing:
                    warmed_pods += 1
                    pull_coros.append(self._pull_and_update(slot.pod_id, slot.endpoint, missing))
            if pull_coros:
                await asyncio.gather(*pull_coros, return_exceptions=True)

        return {
            "target_containers": target_containers,
            "total_capacity": self.router.total_capacity(),
            "added_pods": added_pods,
            "warmed_pods": warmed_pods,
        }

    async def _pull_and_update(
        self, pod_id: str, endpoint: str, images: Sequence[str]
    ) -> None:
        res = await self.router.transport.pull_images(pod_id, endpoint, images)
        results = res.get("results") or res
        slot = self.router._pods.get(pod_id)
        if slot is None:
            return
        for img, info in results.items():
            if isinstance(info, Mapping) and info.get("ok"):
                slot.cached_images.add(img)

    def status(self) -> dict[str, Any]:
        st = self.router.status()
        if self.provisioner is not None:
            st["hourly_usd"] = round(self.provisioner.current_hourly_usd(), 4)
        return st

    async def apply_manifest(
        self,
        current_images: Sequence[str],
        next_images: Sequence[str],
        player_counts: Mapping[str, int] | None = None,
        *,
        planner_cfg: PlannerConfig | None = None,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> ManifestApplyResult:
        return await _apply_manifest(
            self.router,
            current_images,
            next_images,
            player_counts,
            planner_cfg=planner_cfg,
            pre_pull_next=pre_pull_next,
            gc_if_low_disk=gc_if_low_disk,
        )

    async def commit_manifest(
        self, *, gc: bool = True, force: bool = False
    ) -> dict[str, dict[str, Any]]:
        return await _commit_manifest(self.router, gc=gc, force=force)

    async def schedule_warm(
        self, demand: Mapping[str, int], *, deadline: float | None = 120.0
    ) -> dict[str, dict[str, Any]]:
        return await _schedule_lookahead_warm(self.router, demand, deadline=deadline)
