"""Simulated multi-pod sandbox fleet implementing SandboxFleetProtocol + FleetManifestProtocol."""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from ..envs.fleet_protocol import (
    AcquireTimeoutError,
    ExecResult,
    PreemptedError,
    SandboxHandle,
    SandboxLost,
)
from .chaos import FaultInjector
from .clock import SimClock


def create_rate_per_s(live_containers: int) -> float:
    """Measured container create-rate curve: ~15.5/s at <=128 live -> ~5.3/s at >=2048 live."""
    if live_containers <= 128:
        return 15.5
    if live_containers >= 2048:
        return 5.3
    frac = (live_containers - 128) / (2048 - 128)
    return 15.5 - frac * (15.5 - 5.3)


def _hrw_rank(image: str, pod_ids: Sequence[str]) -> list[str]:
    def _w(pid: str) -> int:
        return int.from_bytes(hashlib.sha256(f"{image}|{pid}".encode("utf-8")).digest()[:8], "big")

    return sorted(pod_ids, key=lambda pid: (-_w(pid), pid))


@dataclass
class MockSandboxPod:
    """Single simulated sandbox host pod."""

    pod_id: str
    role: str = "eval"  # "eval" | "grading"
    max_containers: int = 64
    active_exec_cap: int = 16
    healthy: bool = True
    disk_full: bool = False
    cached_images: set[str] = field(default_factory=set)
    warm_containers: dict[str, int] = field(default_factory=dict)
    live_containers: int = 0
    active_execs: int = 0
    required_now: set[str] = field(default_factory=set)
    required_next: set[str] = field(default_factory=set)
    evictable_images: set[str] = field(default_factory=set)
    recover_at: float = -1.0

    @property
    def container_headroom(self) -> float:
        return max(0.0, (self.max_containers - self.live_containers) / max(1, self.max_containers))

    @property
    def exec_headroom(self) -> float:
        return max(0.0, (self.active_exec_cap - self.active_execs) / max(1, self.active_exec_cap))

    def warm_for(self, image: str) -> int:
        return int(self.warm_containers.get(image, 0))


class MockSandboxFleet:
    """In-process multi-pod mock sandbox fleet with cache-first routing, GC, preemption, and chaos."""

    def __init__(
        self,
        *,
        num_eval_pods: int = 3,
        num_grading_pods: int = 2,
        pod_max_containers: int = 64,
        pod_exec_cap: int = 16,
        image_replicas: int = 2,
        clock: SimClock | None = None,
        fault_injector: FaultInjector | None = None,
        pod_recovery_s: float = 15.0,
        perturber: Any = None,
    ) -> None:
        self.clock = clock or SimClock()
        self.fault_injector = fault_injector
        self.perturber = perturber
        self.cancel_outcome: Callable[[], str] | None = None
        self.image_replicas = max(1, image_replicas)
        self.pod_recovery_s = pod_recovery_s

        self.pods: dict[str, MockSandboxPod] = {}
        for i in range(num_eval_pods):
            pid = f"eval-pod-{i}"
            self.pods[pid] = MockSandboxPod(
                pod_id=pid,
                role="eval",
                max_containers=pod_max_containers,
                active_exec_cap=pod_exec_cap,
            )
        for i in range(num_grading_pods):
            pid = f"grade-pod-{i}"
            self.pods[pid] = MockSandboxPod(
                pod_id=pid,
                role="grading",
                max_containers=pod_max_containers,
                active_exec_cap=pod_exec_cap,
            )

        self._seq: int = 0
        self._active_handles: dict[str, SandboxHandle] = {}
        self._handle_pod_map: dict[str, str] = {}
        self._lost_handles: set[str] = set()
        self.catalog_snapshot: dict[str, list[str]] = {}  # image -> pod_ids
        self.catalog_heartbeats: int = 0

        # Telemetry & accounting
        self.acquired_total: int = 0
        self.released_total: int = 0
        self.peak_live_containers: int = 0
        self.cache_hits: int = 0
        self.warm_hits: int = 0
        self.cold_pulls: int = 0
        self.preemptions: int = 0
        self.gc_evictions: int = 0
        self.pod_kills: int = 0
        self.pre_created_total: int = 0
        self.manifests_applied: int = 0
        self.acquire_wait_polls: int = 0
        self._waiter_seq: int = 0
        self._waiters: dict[str, list[tuple[int, int, asyncio.Event]]] = {"eval": [], "grading": []}
        self._active_waiter_seqs: dict[str, set[int]] = {"eval": set(), "grading": set()}
        self._granted_waiter: dict[str, int | None] = {"eval": None, "grading": None}

    @staticmethod
    def _priority_rank(priority: str) -> int:
        return 0 if priority in ("eval", "high", "grading") else 1

    @staticmethod
    def _role_for_priority(priority: str) -> str:
        return "grading" if priority == "grading" else "eval"

    def _notify_slot_freed(self, role: str) -> None:
        heap = self._waiters.get(role)
        active = self._active_waiter_seqs.get(role)
        if not heap or active is None:
            return
        while heap:
            prio, wseq, ev = heapq.heappop(heap)
            if wseq in active:
                self._granted_waiter[role] = wseq
                ev.set()
                return

    def _refresh_pod_recoveries(self) -> None:
        now = self.clock.now
        for pod in self.pods.values():
            if not pod.healthy and pod.recover_at >= 0.0 and now >= pod.recover_at:
                pod.healthy = True
                pod.recover_at = -1.0
                pod.live_containers = 0
                pod.active_execs = 0
                pod.warm_containers.clear()

    def sync_catalog(self) -> dict[str, list[str]]:
        """Heartbeat sync building the fleet image catalog from all healthy pods."""
        self._refresh_pod_recoveries()
        cat: dict[str, list[str]] = {}
        for pod in self.pods.values():
            if not pod.healthy:
                continue
            for img in sorted(pod.cached_images):
                cat.setdefault(img, []).append(pod.pod_id)
        self.catalog_snapshot = cat
        self.catalog_heartbeats += 1
        return cat

    def _candidate_pods(self, priority: str) -> list[MockSandboxPod]:
        self._refresh_pod_recoveries()
        want_role = "grading" if priority == "grading" else "eval"
        primary = [p for p in self.pods.values() if p.healthy and p.role == want_role]
        if primary:
            return primary
        return [p for p in self.pods.values() if p.healthy]

    def _select_pod(self, image: str, priority: str) -> tuple[MockSandboxPod | None, bool, bool]:
        """Cache-first pod selection: cached+warm+headroom -> cached+headroom -> cold fallback."""
        candidates = self._candidate_pods(priority)
        with_space = [p for p in candidates if p.live_containers < p.max_containers]
        if not with_space:
            return None, False, False

        # 1. Cached + warm container ready + exec headroom
        warm_cached = [
            p for p in with_space if image in p.cached_images and p.warm_for(image) > 0
        ]
        if warm_cached:
            best = max(warm_cached, key=lambda p: (p.exec_headroom, p.container_headroom, p.warm_for(image), p.pod_id))
            return best, True, True

        # 2. Cached + capacity headroom
        cached = [p for p in with_space if image in p.cached_images]
        if cached:
            best = max(cached, key=lambda p: (p.exec_headroom, p.container_headroom, p.pod_id))
            return best, True, False

        # 3. Cold fallback: prefer HRW-ranked least-loaded pod that is NOT disk_full
        cold_eligible = [p for p in with_space if not p.disk_full]
        if not cold_eligible:
            return None, False, False
        ranked = {pid: idx for idx, pid in enumerate(_hrw_rank(image, [p.pod_id for p in cold_eligible]))}
        best = max(cold_eligible, key=lambda p: (p.container_headroom, p.exec_headroom, -ranked[p.pod_id]))
        return best, False, False

    def _try_preempt_generator(self) -> SandboxHandle | None:
        """Preempt one live low-priority generator handle to free capacity for eval."""
        gen_handles = [
            h
            for h in self._active_handles.values()
            if h.priority in ("generator", "gen", "low") and not h.preempted and not h.released
        ]
        if not gen_handles:
            return None
        victim = gen_handles[0]
        victim.preempted = True
        self.preemptions += 1
        pod = self.pods.get(victim.pod_id)
        if pod is not None and pod.live_containers > 0:
            pod.live_containers -= 1
        if victim.on_preempt is not None:
            try:
                victim.on_preempt(victim)
            except Exception:
                pass
        return victim

    def kill_pod(self, pod_id: str, *, reason: str = "injected_pod_kill") -> int:
        """Simulate abrupt pod loss; active handles on that pod will raise ``SandboxLost``."""
        pod = self.pods.get(pod_id)
        if pod is None:
            return 0
        pod.healthy = False
        pod.recover_at = self.clock.now + self.pod_recovery_s
        pod.warm_containers.clear()
        self.pod_kills += 1
        affected = 0
        for hid, h in list(self._active_handles.items()):
            if h.pod_id == pod_id and not h.released:
                self._lost_handles.add(hid)
                affected += 1
        pod.live_containers = 0
        pod.active_execs = 0
        return affected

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
        deadline = self.clock.now + max(0.01, timeout)
        backoff = 0.5
        max_backoff = 8.0
        role = self._role_for_priority(priority)
        prio_rank = self._priority_rank(priority)
        self._waiter_seq += 1
        arrival_seq = self._waiter_seq
        my_wseq: int | None = None
        my_ev: asyncio.Event | None = None
        try:
            while True:
                if self.perturber is not None:
                    await self.perturber.perturb("fleet.acquire.loop")

                # Respect priority-FIFO handoff token: if another waiter was granted the next slot
                # (or a higher-priority waiter is queued ahead of us), do not steal the slot!
                granted = self._granted_waiter.get(role)
                can_try = (granted is None) or (my_wseq is not None and granted == my_wseq)
                if can_try and my_wseq is None and self._waiters[role]:
                    # Peek highest-priority live waiter
                    while self._waiters[role] and self._waiters[role][0][1] not in self._active_waiter_seqs[role]:
                        heapq.heappop(self._waiters[role])
                    if self._waiters[role] and self._waiters[role][0][0] <= prio_rank:
                        can_try = False

                pod = None
                cache_hit = False
                warm_hit = False
                if can_try:
                    pod, cache_hit, warm_hit = self._select_pod(image, priority)
                    if pod is None:
                        cands = self._candidate_pods(priority)
                        with_space = [p for p in cands if p.live_containers < p.max_containers]
                        if with_space and all(p.disk_full and image not in p.cached_images for p in with_space):
                            raise SandboxLost("fleet", "none", "disk_full_cannot_pull")
                    if pod is None and priority in ("eval", "high"):
                        victim = self._try_preempt_generator()
                        if victim is not None:
                            pod, cache_hit, warm_hit = self._select_pod(image, priority)

                if pod is not None:
                    if my_wseq is not None and self._granted_waiter.get(role) == my_wseq:
                        self._granted_waiter[role] = None
                    if my_wseq is not None:
                        self._active_waiter_seqs[role].discard(my_wseq)
                        my_wseq = None
                    if warm_hit:
                        pod.warm_containers[image] = max(0, pod.warm_for(image) - 1)
                        self.warm_hits += 1
                        self.cache_hits += 1
                        create_delay = 0.02
                    elif cache_hit:
                        self.cache_hits += 1
                        rate = create_rate_per_s(pod.live_containers)
                        create_delay = 1.0 / rate
                    else:
                        self.cold_pulls += 1
                        pod.cached_images.add(image)
                        rate = create_rate_per_s(pod.live_containers)
                        create_delay = 1.5 + (1.0 / rate)

                    pod.live_containers += 1
                    self._seq += 1
                    hid = f"h-{self._seq}"
                    cid = f"c-{pod.pod_id}-{self._seq}"
                    handle = SandboxHandle(
                        handle_id=hid,
                        pod_id=pod.pod_id,
                        container_id=cid,
                        image=image,
                        task_id=task_id,
                        priority=priority,
                        lease_id=f"lease-{self._seq}",
                        created_at=self.clock.now,
                        on_preempt=on_preempt,
                    )
                    self._active_handles[hid] = handle
                    self._handle_pod_map[hid] = pod.pod_id
                    self.acquired_total += 1
                    live_now = len(self._active_handles)
                    if live_now > self.peak_live_containers:
                        self.peak_live_containers = live_now
                    try:
                        await self.clock.sleep(create_delay)
                    except BaseException:
                        await self.release(handle)
                        raise
                    return handle

                if self.clock.now >= deadline:
                    raise AcquireTimeoutError(
                        f"timed out acquiring {image} for task={task_id} priority={priority}"
                    )

                self.acquire_wait_polls += 1
                if my_wseq is None:
                    my_wseq = arrival_seq
                    my_ev = asyncio.Event()
                    self._active_waiter_seqs[role].add(my_wseq)
                    heapq.heappush(self._waiters[role], (prio_rank, my_wseq, my_ev))
                else:
                    assert my_ev is not None
                    if my_ev.is_set():
                        # Re-enqueue if we woke up during a blackout (still no healthy pod)
                        my_ev.clear()
                        heapq.heappush(self._waiters[role], (prio_rank, my_wseq, my_ev))

                remaining = max(0.01, deadline - self.clock.now)
                sleep_s = min(backoff, remaining)
                sleep_task = asyncio.create_task(self.clock.sleep(sleep_s))
                ev_task = asyncio.create_task(my_ev.wait())
                try:
                    done, pending = await asyncio.wait(
                        {sleep_task, ev_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p_task in pending:
                        p_task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    if ev_task in done:
                        backoff = 0.5
                    else:
                        backoff = min(max_backoff, backoff * 2.0)
                except asyncio.CancelledError:
                    for t in (sleep_task, ev_task):
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(sleep_task, ev_task, return_exceptions=True)
                    raise
        finally:
            if my_wseq is not None:
                self._active_waiter_seqs[role].discard(my_wseq)
                if self._granted_waiter.get(role) == my_wseq:
                    self._granted_waiter[role] = None
                    self._notify_slot_freed(role)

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
            raise PreemptedError(handle.handle_id, "preempted_for_eval")
        if handle.released:
            raise SandboxLost(handle.pod_id, handle.container_id, "already_released")
        if handle.handle_id in self._lost_handles:
            raise SandboxLost(handle.pod_id, handle.container_id, "pod_lost")

        if self.perturber is not None:
            await self.perturber.perturb("fleet.exec.before")

        pod = self.pods.get(handle.pod_id)
        if pod is None or not pod.healthy:
            self._lost_handles.add(handle.handle_id)
            raise SandboxLost(handle.pod_id, handle.container_id, "pod_unhealthy")

        # Fault injection hooks (1:1 fault_id propagation)
        if self.fault_injector is not None and handle.priority in ("eval", "grading"):
            kill_fault = (
                "sandbox_pod_kill_grading"
                if handle.priority == "grading"
                else "sandbox_pod_kill_rollout"
            )
            kill_fid = self.fault_injector.maybe_inject(kill_fault)
            if kill_fid is not None:
                # Only kill the whole pod if another pod of same role is healthy;
                # otherwise kill just this container so the fleet stays recoverable.
                peers = [
                    p
                    for p in self.pods.values()
                    if p.healthy and p.role == pod.role and p.pod_id != pod.pod_id
                ]
                if peers:
                    self.kill_pod(pod.pod_id, reason=kill_fault)
                else:
                    self._lost_handles.add(handle.handle_id)
                    self.pod_kills += 1
                raise SandboxLost(handle.pod_id, handle.container_id, kill_fault, fault_id=kill_fid)

            oom_fid = self.fault_injector.maybe_inject("container_oom")
            if oom_fid is not None:
                try:
                    await self.clock.sleep(0.05)
                except asyncio.CancelledError:
                    outcome = self.cancel_outcome() if self.cancel_outcome is not None else "trimmed"
                    self.fault_injector.resolve(oom_fid, outcome)
                    raise
                return ExecResult(
                    stdout="",
                    stderr="Killed (OOM)",
                    exit_code=137,
                    duration_s=0.05,
                    timed_out=False,
                    fault_id=oom_fid,
                )

            hang_fid = self.fault_injector.maybe_inject("container_hang")
            if hang_fid is not None:
                try:
                    await self.clock.sleep(min(timeout, 1.0))
                except asyncio.CancelledError:
                    outcome = self.cancel_outcome() if self.cancel_outcome is not None else "trimmed"
                    self.fault_injector.resolve(hang_fid, outcome)
                    raise
                return ExecResult(
                    stdout="",
                    stderr="command timed out",
                    exit_code=124,
                    duration_s=min(timeout, 1.0),
                    timed_out=True,
                    fault_id=hang_fid,
                )

        pod.active_execs += 1
        try:
            dur = 0.25 if handle.priority == "grading" else 0.15
            await self.clock.sleep(dur)
            if handle.preempted:
                raise PreemptedError(handle.handle_id, "preempted_during_exec")
            if handle.handle_id in self._lost_handles or not pod.healthy:
                raise SandboxLost(handle.pod_id, handle.container_id, "pod_lost_during_exec")

            cmd_str = cmd if isinstance(cmd, str) else " ".join(cmd)
            if env and env.get("TSARENA_GRADE") == "1" and stdin:
                try:
                    spec = json.loads(stdin)
                except Exception:
                    spec = {}
                nonce = str(spec.get("nonce") or "")
                expected_tok = str(spec.get("expected") or "")
                output_tok = str(spec.get("output") or spec.get("candidate_output") or "")
                passed = bool(expected_tok) and expected_tok in output_tok
                verdict = {"status": "ok", "ok": passed, "score": 1.0 if passed else 0.0}
                raw_out = f"TSARENA_VERDICT:{nonce}:{json.dumps(verdict, separators=(',', ':'))}"
                exit_code = 0
            elif cmd_str.startswith("grade:"):
                # Legacy direct exec path for low-level mock fleet tests
                expected_tok = ""
                output_tok = ""
                if ":expected=" in cmd_str and ":output=" in cmd_str:
                    _, rest = cmd_str.split(":expected=", 1)
                    expected_tok, output_tok = rest.split(":output=", 1)
                passed = bool(expected_tok) and expected_tok in output_tok
                raw_out = "GRADE_PASS" if passed else "GRADE_FAIL"
                exit_code = 0 if passed else 1
            elif cmd_str.startswith("echo "):
                raw_out = cmd_str[5:]
                exit_code = 0
            else:
                raw_out = f"OK:{cmd_str}"
                exit_code = 0

            cap = max(1, int(max_output_bytes))
            encoded = raw_out.encode("utf-8")
            truncated = len(encoded) > cap
            if truncated:
                raw_out = encoded[:cap].decode("utf-8", errors="ignore")
            return ExecResult(
                stdout=raw_out,
                stderr="",
                exit_code=exit_code,
                duration_s=dur,
                truncated=truncated,
            )
        finally:
            pod.active_execs = max(0, pod.active_execs - 1)

    async def release(self, handle: SandboxHandle) -> None:
        if handle.released:
            return
        if self.perturber is not None:
            await self.perturber.perturb("fleet.release.before")
        if handle.released:
            return
        handle.released = True
        was_active = self._active_handles.pop(handle.handle_id, None)
        self._handle_pod_map.pop(handle.handle_id, None)
        was_lost = handle.handle_id in self._lost_handles
        self._lost_handles.discard(handle.handle_id)
        if was_active is not None:
            self.released_total += 1
            if not handle.preempted and not was_lost:
                pod = self.pods.get(handle.pod_id)
                if pod is not None and pod.live_containers > 0:
                    pod.live_containers -= 1
                    self._notify_slot_freed(pod.role)
                else:
                    self._notify_slot_freed(self._role_for_priority(handle.priority))
            else:
                self._notify_slot_freed(self._role_for_priority(handle.priority))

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
        self._refresh_pod_recoveries()
        pulled = 0
        if images:
            res = await self.push_manifest("ensure_capacity", images, ())
            pulled = int(res.get("pulled", 0))
        total_cap = sum(p.max_containers for p in self.pods.values() if p.healthy)
        return {
            "target_containers": target_containers,
            "total_capacity": total_cap,
            "added_pods": [],
            "warmed_pods": pulled,
        }

    # --- Optional FleetManifestProtocol methods ---

    async def push_manifest(
        self,
        epoch_id: int | str,
        required_now: Sequence[str],
        required_next: Sequence[str],
    ) -> dict[str, Any]:
        """Minimum-movement delta pre-pull for required_now/required_next + retired-image GC."""
        self._refresh_pod_recoveries()
        req_now = set(required_now)
        req_next = set(required_next)
        keep_set = req_now | req_next
        pulled = 0
        evicted = 0

        for role in ("eval", "grading"):
            if self.perturber is not None:
                await self.perturber.perturb("fleet.push_manifest.role")
            role_pods = [p for p in self.pods.values() if p.healthy and p.role == role]
            if not role_pods:
                continue
            pod_ids = [p.pod_id for p in role_pods]
            replicas = min(self.image_replicas, len(role_pods))

            # Minimum-movement placement: keep existing cached pods first, then fill
            # missing replicas in HRW order.
            for img in sorted(keep_set):
                already = [p for p in role_pods if img in p.cached_images]
                need = replicas - len(already)
                if need > 0:
                    ranked = _hrw_rank(img, pod_ids)
                    for pid in ranked:
                        pod = self.pods[pid]
                        if img not in pod.cached_images and not pod.disk_full:
                            pod.cached_images.add(img)
                            pulled += 1
                            need -= 1
                            if need == 0:
                                break

            # Active images currently held by live containers cannot be GC'd yet
            in_use_by_pod: dict[str, set[str]] = {}
            for h in self._active_handles.values():
                in_use_by_pod.setdefault(h.pod_id, set()).add(h.image)

            for pod in role_pods:
                pod.required_now = set(req_now)
                pod.required_next = set(req_next)
                in_use = in_use_by_pod.get(pod.pod_id, set())
                evictable = (pod.cached_images - keep_set) - in_use
                pod.evictable_images = set(evictable)
                for img in sorted(evictable):
                    pod.cached_images.discard(img)
                    pod.warm_containers.pop(img, None)
                    evicted += 1

        self.gc_evictions += evicted
        self.manifests_applied += 1
        self.sync_catalog()
        return {
            "epoch_id": epoch_id,
            "pulled": pulled,
            "evicted": evicted,
            "required_now": len(req_now),
            "required_next": len(req_next),
        }

    async def pre_create(
        self,
        image: str,
        n: int,
        *,
        lane: str = "grading",
    ) -> int:
        """Lookahead warm pre-creation on target lane pods using the degraded create-rate curve."""
        self._refresh_pod_recoveries()
        target_role = "grading" if lane == "grading" else "eval"
        pods = [p for p in self.pods.values() if p.healthy and p.role == target_role]
        if not pods or n <= 0:
            return 0
        # Prefer pods that already cache the image
        cached = [p for p in pods if image in p.cached_images]
        chosen = cached or pods
        created = 0
        for i in range(n):
            pod = chosen[i % len(chosen)]
            if pod.disk_full and image not in pod.cached_images:
                continue
            if pod.live_containers + sum(pod.warm_containers.values()) >= pod.max_containers:
                continue
            if self.perturber is not None:
                await self.perturber.perturb("fleet.pre_create.step")
            pod.cached_images.add(image)
            rate = create_rate_per_s(pod.live_containers + sum(pod.warm_containers.values()))
            await self.clock.sleep(1.0 / rate)
            pod.warm_containers[image] = pod.warm_for(image) + 1
            created += 1
        self.pre_created_total += created
        return created

    def status(self) -> dict[str, Any]:
        self._refresh_pod_recoveries()
        live_active = len(self._active_handles)
        total_acq = max(1, self.acquired_total)
        return {
            "live_containers": live_active,
            "leaked_containers": live_active,
            "peak_live_containers": self.peak_live_containers,
            "acquired_total": self.acquired_total,
            "released_total": self.released_total,
            "cache_hits": self.cache_hits,
            "warm_hits": self.warm_hits,
            "cold_pulls": self.cold_pulls,
            "cache_hit_rate": round(self.cache_hits / total_acq, 6) if self.acquired_total else 0.0,
            "warm_hit_rate": round(self.warm_hits / total_acq, 6) if self.acquired_total else 0.0,
            "preemptions": self.preemptions,
            "gc_evictions": self.gc_evictions,
            "pod_kills": self.pod_kills,
            "pre_created_total": self.pre_created_total,
            "manifests_applied": self.manifests_applied,
            "catalog_heartbeats": self.catalog_heartbeats,
            "pods": {
                pid: {
                    "role": p.role,
                    "healthy": p.healthy,
                    "live_containers": p.live_containers,
                    "max_containers": p.max_containers,
                    "cached_images": len(p.cached_images),
                    "warm_containers": sum(p.warm_containers.values()),
                }
                for pid, p in sorted(self.pods.items())
            },
        }
