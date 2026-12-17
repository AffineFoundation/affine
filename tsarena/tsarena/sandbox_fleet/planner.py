"""Minimum-movement epoch image planner with hot-image replication & repo-layer co-location.

Design goals (AFF-221):
  1. Minimum movement: keep images pinned to pods that already hold them on disk
     when transitioning epochs or after scale-up / pod join.
  2. Repo-layer co-location: parse repo prefix from image name/tag (configurable regex)
     and prefer co-locating images from the same repo on the same pod(s) to maximize
     Docker base-layer reuse, accounting a reduced marginal disk/bandwidth cost.
  3. Hot-image replication: scale replica count above ``min_replicas`` when expected
     demand (``player_count * per_player_concurrency``) exceeds one pod's exec budget.
  4. Bounded disk: emit per-pod ``required_now``, ``required_next``, and ``evictable``
     image sets plus an exact ``movement_count`` (number of new pulls required).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

# Matches SWE-bench and standard container image repo prefixes:
#   swebench/django_django-1234:latest -> django
#   sweb.eval.x86_64.sympy__sympy-123:latest -> sympy
#   ghcr.io/org/scikit-learn_scikit-learn-99:v1 -> scikit-learn
DEFAULT_REPO_REGEX = r"(?:^|[/.])(?:sweb\.eval\.[^.]+\.)?(?P<repo>[a-zA-Z0-9-]+?)(?:__|[_-])"


def extract_repo_prefix(
    image: str, pattern: str | re.Pattern[str] = DEFAULT_REPO_REGEX
) -> str:
    """Extract a normalized repo family prefix from an image name/tag."""
    compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
    # Strip digest/tag suffix for cleaner matching on the image name
    base = image.split("@", 1)[0].split(":", 1)[0]
    m = compiled.search(base)
    if m:
        if "repo" in m.groupdict() and m.group("repo"):
            return m.group("repo").lower()
        if m.lastindex and m.group(1):
            return m.group(1).lower()
    # Fallback: last path segment before tag
    seg = base.rsplit("/", 1)[-1]
    return seg.lower()


def _hrw_tie(image: str, pod_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{image}|{pod_id}".encode("utf-8")).digest()[:8], "big"
    )


@dataclass(frozen=True)
class PlannerConfig:
    """Configuration for minimum-movement epoch image planning."""

    min_replicas: int = 1
    max_replicas_per_image: int = 8
    image_size_gb: float = 2.0  # measured: 8 SWE-bench images = 15.89 GB (~2.0 GB each)
    same_repo_marginal_factor: float = 0.25  # shared base-layer reuse discount
    disk_floor_gb: float = 20.0
    per_player_concurrency: float = 0.15  # measured 15% burst active fraction
    repo_regex: str = DEFAULT_REPO_REGEX


@dataclass(frozen=True)
class PodDiskState:
    """Snapshot of a pod's disk, cached images, and execution capacity for planning."""

    pod_id: str
    cached_images: frozenset[str] = field(default_factory=frozenset)
    disk_free_gb: float = 200.0
    active_exec_cap: int = 32
    live_containers: int = 0
    max_containers: int = 1024


@dataclass(frozen=True)
class EpochPlan:
    """Per-pod image classification plan and placement telemetry."""

    pod_required_now: dict[str, set[str]]
    pod_required_next: dict[str, set[str]]
    pod_evictable: dict[str, set[str]]
    image_to_pods: dict[str, list[str]]
    movement_count: int
    replicated_hot_images: dict[str, int]
    repo_colocated_placements: int


def compute_desired_replicas(
    player_count: int,
    pod_exec_budget: int,
    num_pods: int,
    cfg: PlannerConfig,
) -> int:
    """Determine how many pod replicas an image needs given expected concurrent exec demand."""
    if num_pods <= 0:
        return 0
    expected_execs = max(0.0, float(player_count) * cfg.per_player_concurrency)
    budget = max(1, int(pod_exec_budget))
    demand_replicas = max(1, math.ceil(expected_execs / budget))
    desired = max(cfg.min_replicas, demand_replicas)
    return min(num_pods, cfg.max_replicas_per_image, desired)


def plan_epoch_images(
    pods: Sequence[PodDiskState],
    current_images: Sequence[str],
    next_images: Sequence[str],
    *,
    player_counts: Mapping[str, int] | None = None,
    cfg: PlannerConfig | None = None,
) -> EpochPlan:
    """Compute a minimum-movement, repo-colocated, demand-replicated image plan across pods."""
    c = cfg or PlannerConfig()
    counts = player_counts or {}
    pod_list = sorted(pods, key=lambda p: p.pod_id)
    if not pod_list:
        return EpochPlan(
            pod_required_now={},
            pod_required_next={},
            pod_evictable={},
            image_to_pods={},
            movement_count=0,
            replicated_hot_images={},
            repo_colocated_placements=0,
        )

    pod_by_id = {p.pod_id: p for p in pod_list}
    pod_ids = [p.pod_id for p in pod_list]
    req_now: dict[str, set[str]] = {pid: set() for pid in pod_ids}
    req_next: dict[str, set[str]] = {pid: set() for pid in pod_ids}
    projected_disk: dict[str, float] = {p.pod_id: p.disk_free_gb for p in pod_list}
    assigned_load: dict[str, int] = {p.pod_id: 0 for p in pod_list}

    # Track repo prefixes present (cached or newly assigned) on each pod
    pod_repos: dict[str, set[str]] = {
        p.pod_id: {extract_repo_prefix(img, c.repo_regex) for img in p.cached_images}
        for p in pod_list
    }

    # 1. Pin current_images to pods that already hold them on disk (or assign if missing)
    for img in dict.fromkeys(current_images):
        holders = [p.pod_id for p in pod_list if img in p.cached_images]
        if holders:
            for pid in holders:
                req_now[pid].add(img)
        else:
            # Cold current image: place on best HRW/headroom pod
            best = max(
                pod_list,
                key=lambda p: (
                    projected_disk[p.pod_id] >= c.disk_floor_gb + c.image_size_gb,
                    projected_disk[p.pod_id],
                    _hrw_tie(img, p.pod_id),
                ),
            )
            req_now[best.pod_id].add(img)

    # Median pod exec cap for demand-based hot-image replication
    exec_caps = sorted(max(1, p.active_exec_cap) for p in pod_list)
    median_exec_cap = exec_caps[len(exec_caps) // 2]

    image_to_pods: dict[str, list[str]] = {}
    replicated_hot: dict[str, int] = {}
    movement_count = 0
    repo_colocated = 0

    # 2. Place next_images: sort hot / high-demand images first so they get first pick of headroom
    unique_next = list(dict.fromkeys(next_images))
    unique_next.sort(key=lambda img: (-int(counts.get(img, 0)), img))

    for img in unique_next:
        repo = extract_repo_prefix(img, c.repo_regex)
        pcount = int(counts.get(img, 0))
        desired_r = compute_desired_replicas(pcount, median_exec_cap, len(pod_list), c)
        if desired_r > c.min_replicas:
            replicated_hot[img] = desired_r

        # Phase A: Keep existing cached copies pinned (0 movement!)
        existing_holders = [p.pod_id for p in pod_list if img in p.cached_images]
        # If more pods already hold it than desired_r, keep the ones with best disk/load headroom
        existing_holders.sort(
            key=lambda pid: (
                -projected_disk[pid],
                assigned_load[pid],
                -_hrw_tie(img, pid),
                pid,
            )
        )
        chosen: list[str] = existing_holders[:desired_r]
        for pid in chosen:
            req_next[pid].add(img)
            assigned_load[pid] += 1
            pod_repos[pid].add(repo)

        # Phase B: Place genuinely new replicas where needed
        while len(chosen) < desired_r:
            remaining = [pid for pid in pod_ids if pid not in chosen]
            if not remaining:
                break

            def _candidate_key(pid: str) -> tuple[Any, ...]:
                same_repo = repo in pod_repos[pid]
                marginal_gb = (
                    c.image_size_gb * c.same_repo_marginal_factor
                    if same_repo
                    else c.image_size_gb
                )
                fits_disk = (projected_disk[pid] - marginal_gb) >= c.disk_floor_gb
                load_headroom = (
                    pod_by_id[pid].max_containers - pod_by_id[pid].live_containers
                ) / max(1, pod_by_id[pid].max_containers)
                # Prefer: fits disk > same-repo co-location > lower assigned count > more free disk > HRW tie-break
                return (
                    1 if fits_disk else 0,
                    1 if same_repo else 0,
                    -assigned_load[pid],
                    round(projected_disk[pid] - marginal_gb, 3),
                    round(load_headroom, 4),
                    _hrw_tie(img, pid),
                    pid,
                )

            best_pid = max(remaining, key=_candidate_key)
            same_repo = repo in pod_repos[best_pid]
            marginal_gb = (
                c.image_size_gb * c.same_repo_marginal_factor
                if same_repo
                else c.image_size_gb
            )
            chosen.append(best_pid)
            req_next[best_pid].add(img)
            assigned_load[best_pid] += 1
            projected_disk[best_pid] = max(0.0, projected_disk[best_pid] - marginal_gb)
            pod_repos[best_pid].add(repo)
            movement_count += 1
            if same_repo:
                repo_colocated += 1

        image_to_pods[img] = chosen

    # 3. Compute evictable sets per pod (cached on disk, needed by neither now nor next)
    evictable: dict[str, set[str]] = {}
    for p in pod_list:
        evictable[p.pod_id] = set(p.cached_images) - req_now[p.pod_id] - req_next[p.pod_id]

    return EpochPlan(
        pod_required_now=req_now,
        pod_required_next=req_next,
        pod_evictable=evictable,
        image_to_pods=image_to_pods,
        movement_count=movement_count,
        replicated_hot_images=replicated_hot,
        repo_colocated_placements=repo_colocated,
    )
