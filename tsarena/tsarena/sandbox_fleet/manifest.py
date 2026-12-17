"""Manifest-driven pod image tracking, delta pre-pull, GC, and lookahead warm pre-creation.

Provides:
  - ``EpochTask`` / ``EpochManifest``: epoch id, tasks -> image digest -> player count,
    with helpers to derive per-image demand.
  - ``ManifestController`` and ``apply_manifest(...)``: computes a minimum-movement
    per-pod plan via ``plan_epoch_images``, pushes ``POST /images/manifest`` to every
    healthy pod (triggering delta-only pre-pull of ``required_next`` and low-disk GC),
    commits transitions via ``POST /images/commit`` (promoting ``next -> now`` and
    GCing retired evictable images), and schedules lookahead single-use warm containers
    via ``POST /warm``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .planner import EpochPlan, PlannerConfig, plan_epoch_images
from .router import FleetRouter, PodSlot


@dataclass(frozen=True)
class EpochTask:
    """Single task entry in an epoch manifest."""

    task_id: str
    image: str
    player_count: int = 1


@dataclass(frozen=True)
class EpochManifest:
    """Epoch-level task/image demand specification."""

    epoch_id: str
    tasks: tuple[EpochTask, ...] = ()
    image_players: Mapping[str, int] = field(default_factory=dict)

    def per_image_demand(self) -> dict[str, int]:
        """Aggregate total player demand per unique image digest/name."""
        demand: dict[str, int] = {}
        for task in self.tasks:
            demand[task.image] = demand.get(task.image, 0) + max(0, int(task.player_count))
        for img, cnt in self.image_players.items():
            demand[img] = max(demand.get(img, 0), max(0, int(cnt)))
        return demand

    def images(self) -> list[str]:
        return sorted(self.per_image_demand().keys())

    @classmethod
    def from_tasks(cls, epoch_id: str, tasks: Sequence[EpochTask]) -> EpochManifest:
        return cls(epoch_id=epoch_id, tasks=tuple(tasks))

    @classmethod
    def from_image_counts(
        cls, epoch_id: str, image_counts: Mapping[str, int]
    ) -> EpochManifest:
        return cls(epoch_id=epoch_id, image_players=dict(image_counts))


@dataclass
class ManifestApplyResult:
    plan: EpochPlan
    pod_results: dict[str, dict[str, Any]]
    total_delta_pulled: int
    total_evicted: int


async def apply_manifest(
    router: FleetRouter,
    current_images: Sequence[str],
    next_images: Sequence[str],
    player_counts: Mapping[str, int] | None = None,
    *,
    planner_cfg: PlannerConfig | None = None,
    pre_pull_next: bool = True,
    gc_if_low_disk: bool = True,
) -> ManifestApplyResult:
    """Plan per-pod required_now/required_next/evictable sets and apply them to all healthy pods."""
    healthy = router.healthy_pods()
    disk_states = router.pod_disk_states()
    plan = plan_epoch_images(
        disk_states,
        current_images,
        next_images,
        player_counts=player_counts,
        cfg=planner_cfg,
    )

    pod_results: dict[str, dict[str, Any]] = {}

    async def _push(slot: PodSlot) -> None:
        req_now = sorted(plan.pod_required_now.get(slot.pod_id, ()))
        req_next = sorted(plan.pod_required_next.get(slot.pod_id, ()))
        res = await router.transport.set_image_manifest(
            slot.pod_id,
            slot.endpoint,
            req_now,
            req_next,
            pre_pull_next=pre_pull_next,
            gc_if_low_disk=gc_if_low_disk,
        )
        pod_results[slot.pod_id] = res
        await router.poll_pod_health(slot.pod_id)

    await asyncio.gather(*(_push(slot) for slot in healthy))

    total_delta = sum(len(r.get("delta_pulled") or ()) for r in pod_results.values())
    total_evicted = sum(len(r.get("evicted_images") or ()) for r in pod_results.values())
    return ManifestApplyResult(
        plan=plan,
        pod_results=pod_results,
        total_delta_pulled=total_delta,
        total_evicted=total_evicted,
    )


async def commit_manifest(
    router: FleetRouter, *, gc: bool = True, force: bool = False
) -> dict[str, dict[str, Any]]:
    """Promote required_next -> required_now on every healthy pod and optionally GC retired images.

    Safety guard (G19): if no healthy pod has any ``required_next`` images and
    ``force=False``, committing is skipped so an empty next set does not evict
    every unused image across the fleet.
    """
    healthy = router.healthy_pods()
    any_next = any(bool(slot.required_next) for slot in healthy)
    if not any_next and not force:
        return {
            slot.pod_id: {
                "image_classes": {
                    "required_now": sorted(slot.required_now),
                    "required_next": sorted(slot.required_next),
                    "evictable": sorted(slot.evictable_images),
                },
                "evicted_images": [],
                "skipped_empty_next": True,
            }
            for slot in healthy
        }

    results: dict[str, dict[str, Any]] = {}

    async def _commit(slot: PodSlot) -> None:
        # Once the fleet-wide next manifest is confirmed non-empty (or force=True),
        # pods whose next shard is empty are legitimately retiring old images.
        res = await router.transport.commit_image_manifest(
            slot.pod_id, slot.endpoint, gc=gc, force=True
        )
        results[slot.pod_id] = res
        await router.poll_pod_health(slot.pod_id)

    await asyncio.gather(*(_commit(slot) for slot in healthy))
    return results


async def schedule_lookahead_warm(
    router: FleetRouter,
    demand: Mapping[str, int],
    *,
    deadline: float | None = 120.0,
) -> dict[str, dict[str, Any]]:
    """Distribute lookahead warm-container pre-creation across cached healthy pods.

    For each ``(image, total_count)`` in ``demand``, splits ``total_count`` across
    healthy pods that already hold ``image`` cached (or all healthy pods if none
    cached yet), weighted by live container headroom, and sends ``POST /warm``.
    """
    per_pod_demand: dict[str, dict[str, int]] = {}
    healthy = router.healthy_pods()
    if not healthy:
        return {}

    for image, raw_count in demand.items():
        count = max(0, int(raw_count))
        holders = router.catalog.pods_with_image(image, healthy_only=True)
        targets = holders if holders else healthy
        if not targets:
            continue

        if count == 0:
            for slot in targets:
                per_pod_demand.setdefault(slot.pod_id, {})[image] = 0
            continue

        # Sort targets by headroom descending so remainder goes to least-loaded pods
        targets_sorted = sorted(
            targets,
            key=lambda s: (-s.active_exec_headroom, -s.live_container_headroom, s.pod_id),
        )
        base = count // len(targets_sorted)
        rem = count % len(targets_sorted)
        for idx, slot in enumerate(targets_sorted):
            share = base + (1 if idx < rem else 0)
            if share > 0:
                per_pod_demand.setdefault(slot.pod_id, {})[image] = share

    results: dict[str, dict[str, Any]] = {}
    pod_by_id = {s.pod_id: s for s in healthy}

    async def _warm_pod(pid: str, pod_demand: Mapping[str, int]) -> None:
        slot = pod_by_id[pid]
        res = await router.transport.schedule_warm(
            slot.pod_id, slot.endpoint, pod_demand, deadline=deadline
        )
        results[pid] = res
        await router.poll_pod_health(pid)

    await asyncio.gather(*(_warm_pod(pid, d) for pid, d in per_pod_demand.items()))
    return results


class ManifestController:
    """Stateful controller helper for epoch manifest transitions and lookahead warming."""

    def __init__(
        self, router: FleetRouter, *, planner_cfg: PlannerConfig | None = None
    ) -> None:
        self.router = router
        self.planner_cfg = planner_cfg or PlannerConfig()
        self.current_manifest: EpochManifest | None = None
        self.next_manifest: EpochManifest | None = None

    async def apply_epoch_transition(
        self,
        current: EpochManifest | None,
        next_manifest: EpochManifest,
        *,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> ManifestApplyResult:
        cur_imgs = current.images() if current is not None else []
        next_demand = next_manifest.per_image_demand()
        res = await apply_manifest(
            self.router,
            cur_imgs,
            list(next_demand.keys()),
            next_demand,
            planner_cfg=self.planner_cfg,
            pre_pull_next=pre_pull_next,
            gc_if_low_disk=gc_if_low_disk,
        )
        self.current_manifest = current
        self.next_manifest = next_manifest
        return res

    async def commit(self, *, gc: bool = True, force: bool = False) -> dict[str, dict[str, Any]]:
        res = await commit_manifest(self.router, gc=gc, force=force)
        if self.next_manifest is not None:
            self.current_manifest = self.next_manifest
            self.next_manifest = None
        return res

    async def warm_upcoming(
        self, demand: Mapping[str, int], *, deadline: float | None = 120.0
    ) -> dict[str, dict[str, Any]]:
        return await schedule_lookahead_warm(self.router, demand, deadline=deadline)
