"""Concrete adapter shim bridging FleetManifestProtocol to AFF-221's SandboxFleetClient.

Does NOT import ``tsarena.sandbox_fleet`` directly so the two branches remain
decoupled until merged. Duck-types against AFF-221's exact methods:
  - ``apply_manifest(current_images, next_images, player_counts=None, *, planner_cfg=None, pre_pull_next=True, gc_if_low_disk=True)``
  - ``commit_manifest(*, gc=True)``
  - ``schedule_warm(demand, *, deadline=120.0)``
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from .fleet_protocol import ExecResult, SandboxHandle


class SandboxFleetManifestShim:
    """Adapter wrapping a real AFF-221 ``SandboxFleetClient`` to satisfy both
    ``SandboxFleetProtocol`` and ``FleetManifestProtocol``.
    """

    def __init__(self, client: Any, *, warm_deadline_s: float = 120.0) -> None:
        self._client = client
        self._warm_deadline_s = warm_deadline_s
        self._last_epoch_id: int | str | None = None

    # --- SandboxFleetProtocol forwarding ---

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
        return await self._client.acquire(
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
        return await self._client.exec(
            handle,
            cmd,
            timeout=timeout,
            env=env,
            workdir=workdir,
            stdin=stdin,
            max_output_bytes=max_output_bytes,
        )

    async def release(self, handle: SandboxHandle) -> None:
        await self._client.release(handle)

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
        async with self._client.sandbox(
            image,
            task_id,
            priority=priority,
            timeout=timeout,
            on_preempt=on_preempt,
            resources=resources,
        ) as handle:
            yield handle

    async def ensure_capacity(
        self,
        target_containers: int,
        *,
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return await self._client.ensure_capacity(target_containers, images=images)

    def status(self) -> dict[str, Any]:
        return self._client.status()

    # --- FleetManifestProtocol translation to AFF-221 real API ---

    async def push_manifest(
        self,
        epoch_id: int | str,
        required_now: Sequence[str],
        required_next: Sequence[str],
    ) -> dict[str, Any]:
        evicted_commit = 0
        if self._last_epoch_id is not None and self._last_epoch_id != epoch_id:
            if hasattr(self._client, "commit_manifest"):
                commit_res = await self._client.commit_manifest(gc=True)
                if isinstance(commit_res, Mapping):
                    evicted_commit = sum(
                        len(info.get("evicted_images") or ())
                        for info in commit_res.values()
                        if isinstance(info, Mapping)
                    )
        res = await self._client.apply_manifest(
            required_now,
            required_next,
            pre_pull_next=True,
            gc_if_low_disk=True,
        )
        self._last_epoch_id = epoch_id
        return {
            "epoch_id": epoch_id,
            "pulled": int(getattr(res, "total_delta_pulled", 0)),
            "evicted": int(getattr(res, "total_evicted", 0)) + evicted_commit,
            "required_now": len(required_now),
            "required_next": len(required_next),
        }

    async def pre_create(
        self,
        image: str,
        n: int,
        *,
        lane: str = "grading",
    ) -> int:
        if n <= 0:
            return 0
        res = await self._client.schedule_warm({image: int(n)}, deadline=self._warm_deadline_s)
        if isinstance(res, Mapping):
            if not res:
                return 0
            created_total = 0
            has_created_dict = False
            scheduled_total = 0
            has_scheduled = False
            for info in res.values():
                if not isinstance(info, Mapping):
                    continue
                created_map = info.get("created")
                if isinstance(created_map, Mapping):
                    has_created_dict = True
                    created_total += int(created_map.get(image, 0))
                elif "scheduled" in info:
                    has_scheduled = True
                    scheduled_total += int(info.get("scheduled", 0))
            if has_created_dict:
                return created_total
            if has_scheduled:
                return scheduled_total
        return int(n)
