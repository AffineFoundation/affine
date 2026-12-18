"""Multi-host image-affinity router & burst-aware scheduler for the sandbox fleet (AFF-221).

Key capabilities:
  - Consistent hashing (Rendezvous / HRW) mapping images -> R replica pods (default R=2)
    so pod additions/removals move only ~1/N images.
  - Cached-first placement with cold-pull fallback only when all cached replicas are
    saturated, tracking cold-pull events.
  - Burst-aware least-loaded selection scoring live/capacity, active_execs/exec_cap,
    and RAM headroom from latest ``/health``, with optimistic local cap enforcement.
  - Priority backpressure queue (``eval`` high > ``gen`` low), configurable preemption
    of ``gen`` leases when ``eval`` is waiting on a full fleet, and autoscale callbacks
    with hysteresis + cooldown for both scale-up and sustained-idle scale-down.
  - Fault tolerance: health loop (SUSPECT after k failures, EVICTED after n), failover
    to replicas on create failure, lease heartbeats, and typed ``SandboxLost`` errors on
    dead pods so eval loops retry cleanly without crashing.
"""

from __future__ import annotations

import asyncio
import enum
import hashlib
import heapq
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Sequence

from ..envs.fleet_protocol import (
    AcquireTimeoutError,
    PreemptedError,
    SandboxFleetError,
    SandboxLost,
    classify_container_lost_error,
)
from .planner import PodDiskState
from .transport import PodTransport, TransportError

log = logging.getLogger("sandbox_fleet.router")


# --------------------------------------------------------------------------- HRW consistent hashing
def _hrw_weight(image: str, pod_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{image}|{pod_id}".encode("utf-8")).digest()[:8], "big")


def hrw_rank_pods(image: str, pod_ids: Sequence[str]) -> list[str]:
    """Deterministic Rendezvous (HRW) ordering of ``pod_ids`` for ``image``."""
    return sorted(pod_ids, key=lambda pid: (-_hrw_weight(image, pid), pid))


def assign_image_replicas(
    images: Sequence[str], pod_ids: Sequence[str], replicas: int = 2
) -> dict[str, list[str]]:
    """Map each image to its top ``replicas`` HRW replica pod IDs."""
    unique_pods = list(dict.fromkeys(pod_ids))
    r = max(1, min(replicas, len(unique_pods))) if unique_pods else 0
    return {
        img: (hrw_rank_pods(img, unique_pods)[:r] if r > 0 else [])
        for img in dict.fromkeys(images)
    }


def pod_image_shards(
    images: Sequence[str], pod_ids: Sequence[str], replicas: int = 2
) -> dict[str, list[str]]:
    """Invert ``assign_image_replicas`` -> per-pod list of images to pre-pull."""
    shards: dict[str, list[str]] = {pid: [] for pid in pod_ids}
    mapping = assign_image_replicas(images, pod_ids, replicas=replicas)
    for img, reps in mapping.items():
        for pid in reps:
            shards[pid].append(img)
    return shards


# --------------------------------------------------------------------------- data models
class PodHealthStatus(str, enum.Enum):
    HEALTHY = "HEALTHY"
    SUSPECT = "SUSPECT"
    EVICTED = "EVICTED"
    DRAINING = "DRAINING"


PRIORITY_RANKS: dict[str, int] = {
    "eval": 0,
    "high": 0,
    "gen": 1,
    "low": 1,
}


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int
    duration_s: float
    timed_out: bool = False
    truncated: bool = False


@dataclass
class SandboxHandle:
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


@dataclass
class PodSlot:
    pod_id: str
    endpoint: str  # internal only — never exposed in status()
    name: str = ""
    huid: str = ""
    status: PodHealthStatus = PodHealthStatus.HEALTHY
    max_containers: int = 1024
    active_exec_cap: int = 32
    total_ram_gb: float = 256.0
    free_ram_gb: float = 200.0
    disk_free_gb: float = 200.0
    live_containers: int = 0
    pending_creates: int = 0
    active_execs: int = 0
    exec_queue_depth: int = 0
    cached_images: set[str] = field(default_factory=set)
    warm_containers_by_image: dict[str, int] = field(default_factory=dict)
    required_now: set[str] = field(default_factory=set)
    required_next: set[str] = field(default_factory=set)
    evictable_images: set[str] = field(default_factory=set)
    consecutive_failures: int = 0
    last_health_at: float = 0.0
    draining: bool = False

    @property
    def effective_live(self) -> int:
        return self.live_containers + self.pending_creates

    @property
    def active_exec_headroom(self) -> float:
        cap = max(1, self.active_exec_cap)
        return max(0.0, (cap - self.active_execs - self.exec_queue_depth) / cap)

    @property
    def live_container_headroom(self) -> float:
        cap = max(1, self.max_containers)
        return max(0.0, (cap - self.effective_live) / cap)

    def warm_ready_for(self, image: str) -> int:
        return int(self.warm_containers_by_image.get(image, 0))

    def public_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "name": self.name or self.pod_id,
            "huid": self.huid,
            "status": self.status.value,
            "live_containers": self.live_containers,
            "pending_creates": self.pending_creates,
            "max_containers": self.max_containers,
            "active_execs": self.active_execs,
            "active_exec_cap": self.active_exec_cap,
            "exec_queue_depth": self.exec_queue_depth,
            "free_ram_gb": round(self.free_ram_gb, 2),
            "total_ram_gb": round(self.total_ram_gb, 2),
            "disk_free_gb": round(self.disk_free_gb, 2),
            "cached_images_count": len(self.cached_images),
            "warm_containers_total": sum(self.warm_containers_by_image.values()),
            "consecutive_failures": self.consecutive_failures,
        }


class FleetCatalog:
    """Live fleet image catalog built from pod ``/health`` heartbeats."""

    def __init__(self, pods: Mapping[str, PodSlot]) -> None:
        self._pods = pods

    def pods_with_image(self, image: str, *, healthy_only: bool = True) -> list[PodSlot]:
        out: list[PodSlot] = []
        for slot in self._pods.values():
            if healthy_only and (slot.status != PodHealthStatus.HEALTHY or slot.draining):
                continue
            if image in slot.cached_images:
                out.append(slot)
        return out

    def pods_with_warm(self, image: str, *, healthy_only: bool = True) -> list[PodSlot]:
        return [
            s
            for s in self.pods_with_image(image, healthy_only=healthy_only)
            if s.warm_ready_for(image) > 0
        ]

    def image_to_pods(self, *, healthy_only: bool = True) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for slot in sorted(self._pods.values(), key=lambda s: s.pod_id):
            if healthy_only and (slot.status != PodHealthStatus.HEALTHY or slot.draining):
                continue
            for img in sorted(slot.cached_images):
                mapping.setdefault(img, []).append(slot.pod_id)
        return mapping

    def snapshot(self) -> dict[str, Any]:
        return {
            "images": self.image_to_pods(healthy_only=True),
            "warm_by_pod": {
                pid: dict(slot.warm_containers_by_image)
                for pid, slot in sorted(self._pods.items())
                if slot.warm_containers_by_image
            },
        }


@dataclass(frozen=True)
class RouterConfig:
    image_replicas: int = 2
    health_interval_s: float = 5.0
    heartbeat_interval_s: float = 60.0
    suspect_after_failures: int = 2
    evict_after_failures: int = 4
    ram_headroom_gb: float = 16.0
    ram_headroom_frac: float = 0.10
    w_live: float = 0.45
    w_exec: float = 0.35
    w_ram: float = 0.20
    preemption_enabled: bool = True
    scale_up_queue_depth: int = 4
    scale_up_wait_s: float = 5.0
    scale_up_cooldown_s: float = 60.0
    scale_down_util_threshold: float = 0.15
    scale_down_idle_s: float = 300.0
    scale_down_cooldown_s: float = 120.0
    autoscale_step_containers: int = 512


@dataclass(order=True)
class _Waiter:
    priority_rank: int
    seq: int
    enqueued_at: float = field(compare=False)
    event: asyncio.Event = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


# --------------------------------------------------------------------------- FleetRouter
class FleetRouter:
    """Multi-host image-affinity router, health monitor, backpressure queue, and preemptor."""

    def __init__(
        self,
        transport: PodTransport,
        config: RouterConfig | None = None,
        *,
        on_scale_up: Callable[[int], Awaitable[Any] | Any] | None = None,
        on_scale_down: Callable[[list[str]], Awaitable[Any] | Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.transport = transport
        self.config = config or RouterConfig()
        self._on_scale_up = on_scale_up
        self._on_scale_down = on_scale_down
        self._clock = clock

        self._pods: dict[str, PodSlot] = {}
        self.catalog = FleetCatalog(self._pods)
        self._handles: dict[str, SandboxHandle] = {}
        self._waiters: list[_Waiter] = []
        self._waiter_seq: int = 0

        # Telemetry & autoscale state
        self.cold_pull_events: int = 0
        self.preemption_events: int = 0
        self.failover_events: int = 0
        self.scale_up_triggers: int = 0
        self.scale_down_triggers: int = 0
        self._last_scale_up_at: float = -1e9
        self._last_scale_down_at: float = -1e9
        self._idle_since: float | None = None

        self._health_task: asyncio.Task[None] | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None

    # ---- pod registry ----
    def register_pod(
        self,
        pod_id: str,
        endpoint: str,
        *,
        name: str = "",
        huid: str = "",
        max_containers: int = 1024,
        active_exec_cap: int = 32,
        total_ram_gb: float = 256.0,
        free_ram_gb: float = 200.0,
        disk_free_gb: float = 200.0,
        cached_images: Sequence[str] = (),
    ) -> PodSlot:
        slot = PodSlot(
            pod_id=pod_id,
            endpoint=endpoint,
            name=name or pod_id,
            huid=huid,
            status=PodHealthStatus.HEALTHY,
            max_containers=max_containers,
            active_exec_cap=max(1, active_exec_cap),
            total_ram_gb=total_ram_gb,
            free_ram_gb=free_ram_gb,
            disk_free_gb=disk_free_gb,
            cached_images=set(cached_images),
            last_health_at=self._clock(),
        )
        self._pods[pod_id] = slot
        self._wake_waiters()
        return slot

    def mark_draining(self, pod_id: str) -> None:
        slot = self._pods.get(pod_id)
        if slot is not None:
            slot.draining = True
            slot.status = PodHealthStatus.DRAINING

    def unregister_pod(self, pod_id: str) -> None:
        self._pods.pop(pod_id, None)

    def healthy_pods(self) -> list[PodSlot]:
        return [
            p
            for p in self._pods.values()
            if p.status == PodHealthStatus.HEALTHY and not p.draining
        ]

    def total_capacity(self) -> int:
        return sum(p.max_containers for p in self.healthy_pods())

    def pod_disk_states(self) -> list[PodDiskState]:
        return [
            PodDiskState(
                pod_id=p.pod_id,
                cached_images=frozenset(p.cached_images),
                disk_free_gb=p.disk_free_gb,
                active_exec_cap=p.active_exec_cap,
                live_containers=p.live_containers,
                max_containers=p.max_containers,
            )
            for p in self.healthy_pods()
        ]

    # ---- background loops ----
    def start(self) -> None:
        if self._health_task is None:
            self._health_task = asyncio.create_task(self._health_loop())
        if self._heartbeat_task is None:
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def close(self) -> None:
        for task in (self._health_task, self._heartbeat_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._health_task = None
        self._heartbeat_task = None

    async def _health_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.health_interval_s)
            try:
                await self.poll_all_health()
            except Exception:
                log.exception("error in router health loop")

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.heartbeat_interval_s)
            try:
                await self.heartbeat_all_leases()
            except Exception:
                log.exception("error in router heartbeat loop")

    async def poll_pod_health(self, pod_id: str) -> bool:
        slot = self._pods.get(pod_id)
        if slot is None or slot.status == PodHealthStatus.EVICTED:
            return False
        try:
            h = await self.transport.health(slot.pod_id, slot.endpoint)
            slot.consecutive_failures = 0
            slot.last_health_at = self._clock()
            slot.free_ram_gb = float(h.get("free_ram_gb", slot.free_ram_gb))
            slot.total_ram_gb = float(h.get("total_ram_gb", slot.total_ram_gb))
            slot.disk_free_gb = float(h.get("disk_free_gb", slot.disk_free_gb))
            slot.max_containers = int(h.get("max_containers", slot.max_containers))
            slot.active_exec_cap = max(1, int(h.get("active_exec_cap", slot.active_exec_cap)))
            slot.live_containers = int(h.get("live_containers", slot.live_containers))
            slot.active_execs = int(h.get("active_execs", slot.active_execs))
            slot.exec_queue_depth = int(h.get("exec_queue_depth", 0))
            slot.cached_images = set(h.get("cached_images") or [])
            warm_map = h.get("warm_containers_by_image")
            if isinstance(warm_map, Mapping):
                slot.warm_containers_by_image = {
                    str(k): int(v) for k, v in warm_map.items() if int(v) > 0
                }
            img_classes = h.get("image_classes")
            if isinstance(img_classes, Mapping):
                slot.required_now = set(img_classes.get("required_now") or [])
                slot.required_next = set(img_classes.get("required_next") or [])
                slot.evictable_images = set(img_classes.get("evictable") or [])
            slot.draining = bool(h.get("draining", slot.draining))
            if slot.draining:
                slot.status = PodHealthStatus.DRAINING
            else:
                slot.status = PodHealthStatus.HEALTHY
            self._wake_waiters()
            return True
        except Exception:
            self._record_pod_failure(slot)
            return False

    def _record_pod_failure(self, slot: PodSlot) -> None:
        slot.consecutive_failures += 1
        if slot.consecutive_failures >= self.config.evict_after_failures:
            slot.status = PodHealthStatus.EVICTED
        elif slot.consecutive_failures >= self.config.suspect_after_failures:
            if slot.status == PodHealthStatus.HEALTHY:
                slot.status = PodHealthStatus.SUSPECT

    async def poll_all_health(self) -> dict[str, bool]:
        pod_ids = [
            pid for pid, p in self._pods.items() if p.status != PodHealthStatus.EVICTED
        ]
        results = await asyncio.gather(*(self.poll_pod_health(pid) for pid in pod_ids))
        await self._maybe_trigger_scale_down()
        return dict(zip(pod_ids, results))

    async def heartbeat_all_leases(self) -> int:
        sent = 0
        for handle in list(self._handles.values()):
            if handle.released or handle.preempted:
                continue
            slot = self._pods.get(handle.pod_id)
            if slot is None or slot.status == PodHealthStatus.EVICTED:
                continue
            try:
                await self.transport.heartbeat_container(
                    slot.pod_id, slot.endpoint, handle.container_id
                )
                sent += 1
            except TransportError as exc:
                if exc.connection_error:
                    self._record_pod_failure(slot)
        return sent

    # ---- placement & scoring ----
    def _can_admit(self, slot: PodSlot) -> bool:
        if slot.status != PodHealthStatus.HEALTHY or slot.draining:
            return False
        if slot.effective_live >= slot.max_containers:
            return False
        ram_floor = max(
            self.config.ram_headroom_gb,
            slot.total_ram_gb * self.config.ram_headroom_frac,
        )
        if slot.total_ram_gb > 0 and slot.free_ram_gb < ram_floor:
            return False
        return True

    def _load_score(self, slot: PodSlot) -> float:
        live_ratio = slot.effective_live / max(1, slot.max_containers)
        exec_ratio = (slot.active_execs + slot.exec_queue_depth) / max(1, slot.active_exec_cap)
        ram_used_ratio = (
            max(0.0, 1.0 - (slot.free_ram_gb / slot.total_ram_gb))
            if slot.total_ram_gb > 0
            else 0.0
        )
        return (
            self.config.w_live * live_ratio
            + self.config.w_exec * exec_ratio
            + self.config.w_ram * ram_used_ratio
        )

    def _select_candidates(self, image: str) -> tuple[list[PodSlot], set[str]]:
        """Cache-first, load-aware candidate ordering; HRW is tie-break / cold-pod hint.

        1. Any healthy admissible pod that has ``image`` cached, ranked by:
           (warm_ready > 0, active_exec_headroom, live_container_headroom, -load_score, hrw_tie).
        2. Cold fallback: remaining healthy admissible pods ranked by headroom + HRW hint.
        """
        admissible = [p for p in self._pods.values() if self._can_admit(p)]
        if not admissible:
            return [], set()

        cached: list[PodSlot] = []
        cold: list[PodSlot] = []
        for slot in admissible:
            if image in slot.cached_images:
                cached.append(slot)
            else:
                cold.append(slot)

        def _cached_key(s: PodSlot) -> tuple[Any, ...]:
            return (
                -(1 if s.warm_ready_for(image) > 0 else 0),
                -round(s.active_exec_headroom, 6),
                -round(s.live_container_headroom, 6),
                round(self._load_score(s), 6),
                -_hrw_weight(image, s.pod_id),
                s.pod_id,
            )

        def _cold_key(s: PodSlot) -> tuple[Any, ...]:
            return (
                -round(s.active_exec_headroom, 6),
                -round(s.live_container_headroom, 6),
                round(self._load_score(s), 6),
                -_hrw_weight(image, s.pod_id),
                s.pod_id,
            )

        cached.sort(key=_cached_key)
        cold.sort(key=_cold_key)

        cold_ids = {s.pod_id for s in cold}
        return cached + cold, cold_ids

    # ---- preemption & autoscale ----
    async def _try_preempt_gen(self) -> bool:
        if not self.config.preemption_enabled:
            return False
        gen_handles = [
            h
            for h in self._handles.values()
            if not h.released
            and not h.preempted
            and PRIORITY_RANKS.get(h.priority, 1) > 0
        ]
        if not gen_handles:
            return False
        # Preempt the newest gen lease (least wasted work)
        victim = max(gen_handles, key=lambda h: h.created_at)
        victim.preempted = True
        self.preemption_events += 1
        if victim.on_preempt is not None:
            try:
                maybe = victim.on_preempt(victim)
                if asyncio.iscoroutine(maybe) or isinstance(maybe, Awaitable):
                    await maybe
            except Exception:
                log.warning("on_preempt callback failed for handle %s", victim.handle_id)

        self._handles.pop(victim.handle_id, None)
        slot = self._pods.get(victim.pod_id)
        if slot is not None:
            try:
                await self.transport.delete_container(
                    slot.pod_id, slot.endpoint, victim.container_id
                )
            except Exception:
                pass
            slot.live_containers = max(0, slot.live_containers - 1)
        self._wake_waiters()
        return True

    def _active_waiters(self) -> list[_Waiter]:
        return [w for w in self._waiters if not w.cancelled]

    async def _maybe_trigger_scale_up(self) -> None:
        if self._on_scale_up is None:
            return
        now = self._clock()
        if now - self._last_scale_up_at < self.config.scale_up_cooldown_s:
            return
        active = self._active_waiters()
        if not active:
            return
        oldest_wait = max(now - w.enqueued_at for w in active)
        if (
            len(active) >= self.config.scale_up_queue_depth
            or oldest_wait >= self.config.scale_up_wait_s
        ):
            self._last_scale_up_at = now
            self.scale_up_triggers += 1
            needed = max(len(active), self.config.autoscale_step_containers)
            maybe = self._on_scale_up(needed)
            if asyncio.iscoroutine(maybe) or isinstance(maybe, Awaitable):
                await maybe

    async def _maybe_trigger_scale_down(self) -> None:
        if self._on_scale_down is None:
            return
        healthy = self.healthy_pods()
        if len(healthy) <= 1 or self._active_waiters():
            self._idle_since = None
            return
        total_cap = sum(p.max_containers for p in healthy)
        total_live = sum(p.effective_live for p in healthy)
        util = total_live / max(1, total_cap)
        now = self._clock()
        if util > self.config.scale_down_util_threshold:
            self._idle_since = None
            return
        if self._idle_since is None:
            self._idle_since = now
            return
        if (now - self._idle_since) < self.config.scale_down_idle_s:
            return
        if (now - self._last_scale_down_at) < self.config.scale_down_cooldown_s:
            return
        # Suggest the least-loaded pod for scale-down
        candidate = min(healthy, key=lambda p: (p.effective_live, p.pod_id))
        self._last_scale_down_at = now
        self._idle_since = None
        self.scale_down_triggers += 1
        maybe = self._on_scale_down([candidate.pod_id])
        if asyncio.iscoroutine(maybe) or isinstance(maybe, Awaitable):
            await maybe

    def _wake_waiters(self) -> None:
        # Clean cancelled entries from heap front
        while self._waiters and self._waiters[0].cancelled:
            heapq.heappop(self._waiters)
        if self._waiters:
            self._waiters[0].event.set()

    # ---- core acquire / exec / release ----
    async def _try_place(
        self,
        image: str,
        task_id: str,
        priority: str,
        on_preempt: Callable[[SandboxHandle], Any] | None,
        resources: Mapping[str, Any] | None,
    ) -> SandboxHandle | None:
        candidates, cold_ids = self._select_candidates(image)
        if not candidates:
            return None

        tried = 0
        image_not_found_count = 0
        for slot in candidates:
            if not self._can_admit(slot):
                continue
            slot.pending_creates += 1
            try:
                res = await self.transport.create_container(
                    slot.pod_id,
                    slot.endpoint,
                    image,
                    task_id=task_id,
                    resources=resources,
                )
            except TransportError as exc:
                slot.pending_creates = max(0, slot.pending_creates - 1)
                tried += 1
                if exc.connection_error:
                    self._record_pod_failure(slot)
                elif exc.status == 429:
                    # Pod is saturated; update local estimate if needed
                    if exc.reason == "max_containers_reached":
                        slot.live_containers = slot.max_containers
                elif exc.reason == "image_not_found":
                    image_not_found_count += 1
                if tried < len(candidates):
                    self.failover_events += 1
                continue
            except Exception:
                slot.pending_creates = max(0, slot.pending_creates - 1)
                self._record_pod_failure(slot)
                tried += 1
                if tried < len(candidates):
                    self.failover_events += 1
                continue

            slot.pending_creates = max(0, slot.pending_creates - 1)
            slot.live_containers += 1
            slot.cached_images.add(image)
            warm_hit = bool(res.get("warm_hit", False))
            if warm_hit:
                cur_warm = slot.warm_containers_by_image.get(image, 0)
                if cur_warm > 1:
                    slot.warm_containers_by_image[image] = cur_warm - 1
                else:
                    slot.warm_containers_by_image.pop(image, None)
            if slot.pod_id in cold_ids:
                self.cold_pull_events += 1

            handle = SandboxHandle(
                handle_id=f"hdl-{uuid.uuid4().hex[:12]}",
                pod_id=slot.pod_id,
                container_id=str(res["container_id"]),
                image=image,
                task_id=task_id,
                priority=priority,
                lease_id=str(res.get("lease_id") or ""),
                created_at=self._clock(),
                warm_hit=warm_hit,
                on_preempt=on_preempt,
            )
            self._handles[handle.handle_id] = handle
            return handle

        if tried > 0 and image_not_found_count == tried:
            raise SandboxFleetError(f"image_not_found on all candidate pods: {image}")
        return None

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
        """Acquire a sandbox container with image affinity, backpressure, and preemption."""
        prio_rank = PRIORITY_RANKS.get(priority, 1)

        # Fast path when no higher-priority waiter is ahead of us
        if not self._waiters or prio_rank < self._waiters[0].priority_rank:
            handle = await self._try_place(image, task_id, priority, on_preempt, resources)
            if handle is not None:
                return handle
            if prio_rank == 0:
                if await self._try_preempt_gen():
                    handle = await self._try_place(
                        image, task_id, priority, on_preempt, resources
                    )
                    if handle is not None:
                        return handle

        # Enter priority wait queue (use monotonic wall clock for asyncio timeout)
        deadline = time.monotonic() + timeout
        self._waiter_seq += 1
        waiter = _Waiter(
            priority_rank=prio_rank,
            seq=self._waiter_seq,
            enqueued_at=self._clock(),
            event=asyncio.Event(),
        )
        heapq.heappush(self._waiters, waiter)
        try:
            await self._maybe_trigger_scale_up()
            while True:
                # Only attempt placement if we are at the head of the priority queue
                while self._waiters and self._waiters[0].cancelled:
                    heapq.heappop(self._waiters)
                if self._waiters and self._waiters[0] is waiter:
                    handle = await self._try_place(
                        image, task_id, priority, on_preempt, resources
                    )
                    if handle is not None:
                        heapq.heappop(self._waiters)
                        self._wake_waiters()
                        return handle
                    if prio_rank == 0 and await self._try_preempt_gen():
                        handle = await self._try_place(
                            image, task_id, priority, on_preempt, resources
                        )
                        if handle is not None:
                            heapq.heappop(self._waiters)
                            self._wake_waiters()
                            return handle

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AcquireTimeoutError(
                        f"timed out after {timeout}s acquiring sandbox for {image} (priority={priority})"
                    )
                waiter.event.clear()
                wait_slice = min(remaining, max(0.05, min(0.5, self.config.scale_up_wait_s)))
                try:
                    await asyncio.wait_for(waiter.event.wait(), timeout=wait_slice)
                except asyncio.TimeoutError:
                    await self._maybe_trigger_scale_up()
        finally:
            waiter.cancelled = True
            self._wake_waiters()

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
        if handle.preempted:
            raise PreemptedError(handle.handle_id)
        if handle.released:
            raise SandboxLost(handle.pod_id, handle.container_id, "handle_already_released")
        slot = self._pods.get(handle.pod_id)
        if slot is None or slot.status == PodHealthStatus.EVICTED:
            raise SandboxLost(handle.pod_id, handle.container_id, "pod_evicted")

        slot.active_execs += 1
        max_busy_retries = 20
        deadline = time.monotonic() + max(0.0, float(timeout))
        base_backoff_s = 0.1
        max_backoff_s = 2.0
        try:
            for attempt in range(max_busy_retries + 1):
                try:
                    res = await self.transport.exec_container(
                        slot.pod_id,
                        slot.endpoint,
                        handle.container_id,
                        cmd,
                        timeout=timeout,
                        env=env,
                        workdir=workdir,
                        stdin=stdin,
                        max_output_bytes=max_output_bytes,
                    )
                    break
                except TransportError as exc:
                    if exc.status == 429 and attempt < max_busy_retries:
                        remaining = deadline - time.monotonic()
                        if remaining > 0.0:
                            delay = min(max_backoff_s, base_backoff_s * (2 ** attempt))
                            delay = delay * random.uniform(0.75, 1.25)
                            await asyncio.sleep(min(delay, remaining))
                            continue
                    lost_reason = classify_container_lost_error(
                        f"{exc.reason or ''} {exc}"
                    )
                    if exc.connection_error or exc.status == 404 or lost_reason is not None:
                        if exc.connection_error:
                            self._record_pod_failure(slot)
                        raise SandboxLost(
                            handle.pod_id,
                            handle.container_id,
                            reason=lost_reason or exc.reason or "pod_unreachable",
                        ) from exc
                    raise SandboxFleetError(str(exc)) from exc
        finally:
            slot.active_execs = max(0, slot.active_execs - 1)

        if handle.preempted:
            raise PreemptedError(handle.handle_id)

        stderr = str(res.get("stderr", ""))
        exit_code = int(res.get("exit_code", -1))
        timed_out = bool(res.get("timed_out", False))
        lost_reason = classify_container_lost_error(
            stderr,
            exit_code=exit_code,
            timed_out=timed_out,
        )
        if lost_reason is not None:
            raise SandboxLost(
                handle.pod_id,
                handle.container_id,
                reason=lost_reason,
            )

        return ExecResult(
            stdout=str(res.get("stdout", "")),
            stderr=stderr,
            exit_code=exit_code,
            duration_s=float(res.get("duration_s", 0.0)),
            timed_out=timed_out,
            truncated=bool(res.get("truncated", False)),
        )

    async def release(self, handle: SandboxHandle) -> None:
        if handle.released:
            return
        handle.released = True
        self._handles.pop(handle.handle_id, None)
        slot = self._pods.get(handle.pod_id)
        if slot is not None and not handle.preempted:
            try:
                await self.transport.delete_container(
                    slot.pod_id, slot.endpoint, handle.container_id
                )
            except Exception:
                pass
            slot.live_containers = max(0, slot.live_containers - 1)
        self._wake_waiters()

    def status(self) -> dict[str, Any]:
        """Redacted fleet router status (never includes endpoints, tokens, IPs, or ports)."""
        healthy = self.healthy_pods()
        return {
            "pods": [p.public_dict() for p in sorted(self._pods.values(), key=lambda x: x.pod_id)],
            "healthy_pods": len(healthy),
            "total_pods": len(self._pods),
            "total_capacity": sum(p.max_containers for p in healthy),
            "live_containers": sum(p.live_containers for p in self._pods.values()),
            "active_leases": len(self._handles),
            "queue_depth": len(self._active_waiters()),
            "cold_pull_events": self.cold_pull_events,
            "preemption_events": self.preemption_events,
            "failover_events": self.failover_events,
            "scale_up_triggers": self.scale_up_triggers,
            "scale_down_triggers": self.scale_down_triggers,
        }
