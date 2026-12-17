"""Fast on-the-fly Lium sandbox pod provisioner (AFF-221).

Responsibilities:
  - ``rank_nodes(nodes, cfg)``: filter DinD + non-denylisted GPUs + minimum specs,
    estimate per-pod container capacity and $/1k sandbox-hours, and score with
    configurable normalized weights + deterministic tie-breaks.
  - ``FleetProvisioner``:
      * Concurrent bounded rentals with automatic fall-through on "node taken" / errors.
      * Hard global ``max_pods`` and ``max_hourly_usd`` caps (enforced atomically).
      * Parallel bootstrap pipeline:
          RENTING -> BOOTING -> WARMING -> READY -> DRAINING -> REMOVED / FAILED
      * Pipelined readiness: a pod becomes READY as soon as its first shard images
        are cached, while remaining shard images continue warming in the background.
      * Per-pod timing telemetry (rent, boot, health, warm, total_ready).
      * Graceful ``scale_down`` / ``teardown_all`` and ``reconcile`` against ``lium ps``.
      * Atomic JSON fleet state file for crash/restart resumption without leaking pods.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import hashlib
import json
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from .lium import AccessProvider, LiumAdapter, LiumCLIError, TunnelHandle

log = logging.getLogger("sandbox_fleet.provisioner")

DEFAULT_DAEMON_SCRIPT = Path(__file__).parent / "daemon.py"
DEFAULT_BOOTSTRAP_SCRIPT = Path(__file__).parent / "bootstrap_pod.sh"
REMOTE_WORK_DIR = "/opt/sandbox_fleet"


# --------------------------------------------------------------------------- pod state & models
class PodState(str, enum.Enum):
    RENTING = "RENTING"
    BOOTING = "BOOTING"
    WARMING = "WARMING"
    READY = "READY"
    DRAINING = "DRAINING"
    REMOVED = "REMOVED"
    FAILED = "FAILED"


ACTIVE_STATES = frozenset(
    {PodState.RENTING, PodState.BOOTING, PodState.WARMING, PodState.READY, PodState.DRAINING}
)


@dataclass
class PodTimings:
    rent_s: float = 0.0
    boot_s: float = 0.0
    health_s: float = 0.0
    warm_s: float = 0.0
    total_ready_s: float = 0.0


@dataclass
class PodRecord:
    pod_id: str
    name: str
    huid: str = ""
    node_id: str = ""
    gpu_type: str = ""
    gpu_count: int = 0
    price_per_hour: float = 0.0
    ram_gb: float = 0.0
    cpu_count: int = 0
    disk_gb: float = 0.0
    estimated_capacity: int = 0
    state: PodState = PodState.RENTING
    endpoint: str = ""  # internal only — never logged or included in public_dict()
    cached_images: list[str] = field(default_factory=list)
    assigned_images: list[str] = field(default_factory=list)
    timings: PodTimings = field(default_factory=PodTimings)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    error: str = ""

    def public_dict(self) -> dict[str, Any]:
        """Redacted status view: never exposes endpoint, IP, hostname, port, or tokens."""
        return {
            "pod_id": self.pod_id,
            "name": self.name,
            "huid": self.huid,
            "gpu_type": self.gpu_type,
            "gpu_count": self.gpu_count,
            "price_per_hour": round(self.price_per_hour, 4),
            "ram_gb": round(self.ram_gb, 1),
            "cpu_count": self.cpu_count,
            "disk_gb": round(self.disk_gb, 1),
            "estimated_capacity": self.estimated_capacity,
            "state": self.state.value,
            "cached_images_count": len(self.cached_images),
            "assigned_images_count": len(self.assigned_images),
            "timings": dataclasses.asdict(self.timings),
            "error": self.error,
        }

    def to_state_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["state"] = self.state.value
        return d

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any]) -> PodRecord:
        timings_raw = data.get("timings") or {}
        return cls(
            pod_id=str(data["pod_id"]),
            name=str(data["name"]),
            huid=str(data.get("huid", "")),
            node_id=str(data.get("node_id", "")),
            gpu_type=str(data.get("gpu_type", "")),
            gpu_count=int(data.get("gpu_count", 0)),
            price_per_hour=float(data.get("price_per_hour", 0.0)),
            ram_gb=float(data.get("ram_gb", 0.0)),
            cpu_count=int(data.get("cpu_count", 0)),
            disk_gb=float(data.get("disk_gb", 0.0)),
            estimated_capacity=int(data.get("estimated_capacity", 0)),
            state=PodState(str(data.get("state", PodState.FAILED.value))),
            endpoint=str(data.get("endpoint", "")),
            cached_images=list(data.get("cached_images") or []),
            assigned_images=list(data.get("assigned_images") or []),
            timings=PodTimings(
                rent_s=float(timings_raw.get("rent_s", 0.0)),
                boot_s=float(timings_raw.get("boot_s", 0.0)),
                health_s=float(timings_raw.get("health_s", 0.0)),
                warm_s=float(timings_raw.get("warm_s", 0.0)),
                total_ready_s=float(timings_raw.get("total_ready_s", 0.0)),
            ),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            error=str(data.get("error", "")),
        )


# --------------------------------------------------------------------------- config & ranking
@dataclass(frozen=True)
class ProvisionerConfig:
    """Configuration for node ranking, rental caps, and parallel bootstrap."""

    fleet_name: str = "swe"
    name_prefix: str = "sbx-swe"
    require_dind: bool = True
    gpu_denylist: tuple[str, ...] = ("B300",)
    min_ram_gb: float = 32.0
    min_cpu_count: int = 8
    min_disk_gb: float = 100.0
    min_download_mbps: float = 100.0

    # Capacity estimation defaults (AFF-220 measured/conservative)
    max_containers_per_pod: int = 1024
    ram_per_container_mb: float = 23.0  # measured upper bound 11-23 MB MemAvailable
    ram_headroom_gb: float = 16.0
    ram_headroom_frac: float = 0.10
    burst_active_frac: float = 0.15  # 15% concurrently active during burst
    active_exec_vcpu_ratio: float = 0.90  # ~0.9 * vCPU active-exec cap
    disk_floor_gb: float = 20.0
    estimated_image_cache_gb: float = 20.0  # 8 SWE-bench images = 15.89 GB measured
    container_rw_layer_mb: float = 50.0  # conservative RW overlay estimate per container

    # Composite ranking weights (normalized across filtered candidates)
    w_ram_per_usd: float = 0.40
    w_cpu_per_usd: float = 0.35
    w_disk: float = 0.10
    w_download: float = 0.15

    # Rental & budget guardrails
    pod_ttl: str = "3h"
    pod_budget_usd: float | None = None
    pod_up_timeout_s: int | None = 180
    max_pods: int = 16
    max_hourly_usd: float = 25.0
    rent_concurrency: int = 4
    bootstrap_concurrency: int = 4

    # Bootstrap & warming
    daemon_port: int = 8780
    daemon_runtime: str = "runc"
    ps_poll_interval_s: float = 2.0
    ps_ready_timeout_s: float = 180.0
    health_poll_interval_s: float = 1.0
    health_timeout_s: float = 60.0
    image_pull_concurrency: int = 4
    image_replicas: int = 2
    first_shard_ready_count: int = 1


@dataclass(frozen=True)
class CapacityEstimate:
    ram_cap: int
    cpu_cap: int
    disk_cap: int
    capacity: int
    cost_per_1k_sandbox_hours: float


@dataclass(frozen=True)
class RankedNode:
    node_id: str
    huid: str
    config: str
    gpu_type: str
    gpu_count: int
    price_per_hour: float
    ram_gb: float
    cpu_count: int
    disk_gb: float
    download_mbps: float
    upload_mbps: float
    docker_in_docker: bool
    tier: str
    country_code: str
    ram_per_usd: float
    cpu_per_usd: float
    capacity: CapacityEstimate
    score: float
    raw: Mapping[str, Any]


def estimate_node_capacity(node: Mapping[str, Any], cfg: ProvisionerConfig) -> CapacityEstimate:
    """Estimate live sandbox container capacity and $/1k sandbox-hours for a Lium node."""
    ram_gb = float(node.get("ram_gb") or 0.0)
    cpu_count = int(node.get("cpu_count") or 0)
    disk_gb = float(node.get("disk_gb") or 0.0)
    price = float(node.get("price_per_hour") or 0.0)

    ram_reserve = max(cfg.ram_headroom_gb, ram_gb * cfg.ram_headroom_frac)
    usable_ram_mb = max(0.0, (ram_gb - ram_reserve) * 1024.0)
    ram_cap = int(usable_ram_mb // max(1.0, cfg.ram_per_container_mb))

    active_exec_cap = max(0.0, cpu_count * cfg.active_exec_vcpu_ratio)
    cpu_cap = int(active_exec_cap / max(0.01, cfg.burst_active_frac))

    usable_disk_mb = max(0.0, (disk_gb - cfg.disk_floor_gb - cfg.estimated_image_cache_gb) * 1024.0)
    disk_cap = int(usable_disk_mb // max(1.0, cfg.container_rw_layer_mb))

    capacity = min(cfg.max_containers_per_pod, ram_cap, cpu_cap, disk_cap)
    cost_per_1k = (price / capacity) * 1000.0 if capacity > 0 and price > 0 else math.inf
    return CapacityEstimate(
        ram_cap=ram_cap,
        cpu_cap=cpu_cap,
        disk_cap=disk_cap,
        capacity=capacity,
        cost_per_1k_sandbox_hours=cost_per_1k,
    )


def _is_denylisted(gpu_type: str, config_str: str, denylist: Sequence[str]) -> bool:
    gt = gpu_type.upper()
    cf = config_str.upper()
    for item in denylist:
        tok = item.strip().upper()
        if not tok:
            continue
        if tok == gt or tok in gt or tok in cf:
            return True
    return False


def _minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return [1.0 for _ in values]
    span = hi - lo
    return [(v - lo) / span for v in values]


def rank_nodes(
    nodes: Sequence[Mapping[str, Any]],
    cfg: ProvisionerConfig | None = None,
) -> list[RankedNode]:
    """Filter and rank Lium nodes by composite sandbox cost-efficiency score.

    Excludes non-DinD nodes (when ``require_dind=True``), B300 and any GPU in
    ``gpu_denylist``, nodes below minimum RAM/CPU/disk/download thresholds, and
    nodes with zero estimated container capacity. Deterministic tie-breaks.
    """
    c = cfg or ProvisionerConfig()
    eligible: list[tuple[Mapping[str, Any], CapacityEstimate, float, float]] = []

    for node in nodes:
        if c.require_dind and not bool(node.get("docker_in_docker", False)):
            continue
        gpu_type = str(node.get("gpu_type") or "")
        config_str = str(node.get("config") or "")
        if _is_denylisted(gpu_type, config_str, c.gpu_denylist):
            continue

        price = float(node.get("price_per_hour") or 0.0)
        ram_gb = float(node.get("ram_gb") or 0.0)
        cpu_count = int(node.get("cpu_count") or 0)
        disk_gb = float(node.get("disk_gb") or 0.0)
        dl = float(node.get("download_mbps") or 0.0)
        if price <= 0.0:
            continue
        if (
            ram_gb < c.min_ram_gb
            or cpu_count < c.min_cpu_count
            or disk_gb < c.min_disk_gb
            or dl < c.min_download_mbps
        ):
            continue

        cap = estimate_node_capacity(node, c)
        if cap.capacity <= 0:
            continue
        eligible.append((node, cap, ram_gb / price, cpu_count / price))

    if not eligible:
        return []

    n_ram = _minmax([x[2] for x in eligible])
    n_cpu = _minmax([x[3] for x in eligible])
    n_disk = _minmax([float(x[0].get("disk_gb") or 0.0) for x in eligible])
    n_dl = _minmax([float(x[0].get("download_mbps") or 0.0) for x in eligible])

    w_sum = max(1e-9, c.w_ram_per_usd + c.w_cpu_per_usd + c.w_disk + c.w_download)
    ranked: list[RankedNode] = []
    for idx, (node, cap, ram_per_usd, cpu_per_usd) in enumerate(eligible):
        score = (
            c.w_ram_per_usd * n_ram[idx]
            + c.w_cpu_per_usd * n_cpu[idx]
            + c.w_disk * n_disk[idx]
            + c.w_download * n_dl[idx]
        ) / w_sum
        ranked.append(
            RankedNode(
                node_id=str(node.get("id") or ""),
                huid=str(node.get("huid") or ""),
                config=str(node.get("config") or ""),
                gpu_type=str(node.get("gpu_type") or ""),
                gpu_count=int(node.get("gpu_count") or 0),
                price_per_hour=float(node.get("price_per_hour") or 0.0),
                ram_gb=float(node.get("ram_gb") or 0.0),
                cpu_count=int(node.get("cpu_count") or 0),
                disk_gb=float(node.get("disk_gb") or 0.0),
                download_mbps=float(node.get("download_mbps") or 0.0),
                upload_mbps=float(node.get("upload_mbps") or 0.0),
                docker_in_docker=bool(node.get("docker_in_docker", False)),
                tier=str(node.get("tier") or ""),
                country_code=str(node.get("country_code") or ""),
                ram_per_usd=ram_per_usd,
                cpu_per_usd=cpu_per_usd,
                capacity=cap,
                score=round(score, 6),
                raw=node,
            )
        )

    ranked.sort(
        key=lambda r: (
            -r.score,
            r.price_per_hour,
            -r.ram_gb,
            -r.cpu_count,
            r.node_id,
        )
    )
    return ranked


# --------------------------------------------------------------------------- HRW shard helper
def _hrw_score(image: str, pod_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{image}|{pod_id}".encode("utf-8")).digest()[:8], "big")


def default_pod_image_shards(
    images: Sequence[str], pod_ids: Sequence[str], replicas: int = 2
) -> dict[str, list[str]]:
    """Assign each image to its top ``replicas`` pods by HRW consistent hashing."""
    shards: dict[str, list[str]] = {pid: [] for pid in pod_ids}
    if not pod_ids:
        return shards
    r = max(1, min(replicas, len(pod_ids)))
    for img in dict.fromkeys(images):
        ordered = sorted(pod_ids, key=lambda pid: (-_hrw_score(img, pid), pid))
        for pid in ordered[:r]:
            shards[pid].append(img)
    return shards


# --------------------------------------------------------------------------- persistent state
class FleetStateStore:
    """Atomic JSON persistence for fleet pod records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, PodRecord]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        pods_raw = data.get("pods") or {}
        return {pid: PodRecord.from_state_dict(rec) for pid, rec in pods_raw.items()}

    def save(self, pods: Mapping[str, PodRecord], *, seq: int = 0) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "seq": seq,
            "pods": {pid: rec.to_state_dict() for pid, rec in sorted(pods.items())},
        }
        raw = json.dumps(payload, indent=2, sort_keys=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".fleet-state-", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def load_seq(self) -> int:
        if not self.path.exists():
            return 0
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return int(data.get("seq", 0))


# --------------------------------------------------------------------------- transport protocol
class DaemonProbeTransport(Protocol):
    async def health(self, pod_id: str, endpoint: str) -> dict[str, Any]: ...

    async def pull_images(
        self, pod_id: str, endpoint: str, images: Sequence[str], *, concurrency: int = 4
    ) -> dict[str, Any]: ...

    async def drain(
        self, pod_id: str, endpoint: str, *, wait: bool = False, timeout: float = 30.0
    ) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- FleetProvisioner
@dataclass
class ScaleUpResult:
    planned_nodes: list[RankedNode]
    ready_pods: list[PodRecord]
    failed_pods: list[PodRecord]
    dry_run: bool = False


@dataclass
class ReconcileReport:
    adopted: list[str]
    removed_strays: list[str]
    marked_vanished: list[str]
    strays_found: list[str]


class FleetProvisioner:
    """Rents, bootstraps, warms, drains, and reconciles Lium sandbox pods."""

    def __init__(
        self,
        lium: LiumAdapter,
        access: AccessProvider,
        transport: DaemonProbeTransport,
        *,
        token: str,
        config: ProvisionerConfig | None = None,
        state_path: str | Path | None = None,
        daemon_script: str | Path = DEFAULT_DAEMON_SCRIPT,
        bootstrap_script: str | Path = DEFAULT_BOOTSTRAP_SCRIPT,
        shard_fn: Callable[[Sequence[str], Sequence[str], int], dict[str, list[str]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.lium = lium
        self.access = access
        self.transport = transport
        self._token = token
        self.config = config or ProvisionerConfig()
        self.state_store = FleetStateStore(state_path) if state_path is not None else None
        self.daemon_script = Path(daemon_script)
        self.bootstrap_script = Path(bootstrap_script)
        self._shard_fn = shard_fn or default_pod_image_shards
        self._clock = clock

        self._pods: dict[str, PodRecord] = {}
        self._tunnels: dict[str, TunnelHandle] = {}
        self._bg_warm_tasks: list[asyncio.Task[Any]] = []
        self._seq: int = 0
        self._budget_lock = asyncio.Lock()

        if self.state_store is not None:
            self._pods = self.state_store.load()
            self._seq = self.state_store.load_seq()

    @property
    def pods(self) -> dict[str, PodRecord]:
        return dict(self._pods)

    def active_pods(self) -> list[PodRecord]:
        return [p for p in self._pods.values() if p.state in ACTIVE_STATES]

    def ready_pods(self) -> list[PodRecord]:
        return [p for p in self._pods.values() if p.state == PodState.READY]

    def current_hourly_usd(self) -> float:
        return sum(p.price_per_hour for p in self.active_pods())

    def current_estimated_capacity(self) -> int:
        return sum(p.estimated_capacity for p in self.active_pods() if p.state != PodState.DRAINING)

    def _persist(self) -> None:
        if self.state_store is not None:
            self.state_store.save(self._pods, seq=self._seq)

    def _next_pod_name(self) -> str:
        self._seq += 1
        return f"{self.config.name_prefix}-{self._seq}"

    def _set_state(self, pod: PodRecord, state: PodState, *, error: str = "") -> None:
        pod.state = state
        pod.updated_at = time.time()
        if error:
            pod.error = error
        self._persist()

    async def scale_up(
        self,
        *,
        delta_pods: int | None = None,
        target_containers: int | None = None,
        images: Sequence[str] | None = None,
        on_pod_ready: Callable[[PodRecord], Awaitable[None] | None] | None = None,
        dry_run: bool = False,
    ) -> ScaleUpResult:
        """Rent and bootstrap new pods concurrently within max_pods / max_hourly_usd caps."""
        if delta_pods is None and target_containers is None:
            raise ValueError("specify delta_pods or target_containers")

        nodes = await self.lium.ls()
        ranked = rank_nodes(nodes, self.config)
        used_node_ids = {p.node_id for p in self.active_pods() if p.node_id}
        candidates = [r for r in ranked if r.node_id not in used_node_ids]

        # Compute how many pods we want to add, respecting caps
        existing_active = self.active_pods()
        remaining_pod_slots = max(0, self.config.max_pods - len(existing_active))
        remaining_budget = max(0.0, self.config.max_hourly_usd - self.current_hourly_usd())

        if delta_pods is not None:
            want_pods = min(max(0, int(delta_pods)), remaining_pod_slots)
            want_containers = 0
        else:
            existing_cap = self.current_estimated_capacity()
            want_containers = max(0, int(target_containers or 0) - existing_cap)
            want_pods = remaining_pod_slots if want_containers > 0 else 0

        if want_pods == 0 or not candidates:
            return ScaleUpResult(planned_nodes=[], ready_pods=[], failed_pods=[], dry_run=dry_run)

        # Dry-run selection preview (strictly enforces max_pods and max_hourly_usd)
        if dry_run:
            planned: list[RankedNode] = []
            budget_left = remaining_budget
            cap_added = 0
            for cand in candidates:
                if len(planned) >= want_pods:
                    break
                if cand.price_per_hour > budget_left + 1e-9:
                    continue
                planned.append(cand)
                budget_left -= cand.price_per_hour
                cap_added += cand.capacity.capacity
                if target_containers is not None and cap_added >= want_containers:
                    break
            return ScaleUpResult(
                planned_nodes=planned, ready_pods=[], failed_pods=[], dry_run=True
            )

        # Live concurrent rental with fall-through queue
        cand_iter = iter(candidates)
        rent_sem = asyncio.Semaphore(max(1, self.config.rent_concurrency))
        boot_sem = asyncio.Semaphore(max(1, self.config.bootstrap_concurrency))

        ready_pods: list[PodRecord] = []
        failed_pods: list[PodRecord] = []
        planned_nodes: list[RankedNode] = []
        added_capacity = 0
        rented_count = 0
        exhausted = False

        async def _claim_next_candidate() -> tuple[RankedNode, PodRecord] | None:
            nonlocal exhausted
            async with self._budget_lock:
                if len(self.active_pods()) >= self.config.max_pods:
                    return None
                if delta_pods is not None and rented_count >= want_pods:
                    return None
                if target_containers is not None and added_capacity >= want_containers:
                    return None

                cur_spend = self.current_hourly_usd()
                while True:
                    try:
                        cand = next(cand_iter)
                    except StopIteration:
                        exhausted = True
                        return None
                    if cur_spend + cand.price_per_hour > self.config.max_hourly_usd + 1e-9:
                        continue
                    pod_name = self._next_pod_name()
                    pod = PodRecord(
                        pod_id=pod_name,
                        name=pod_name,
                        huid=cand.huid,
                        node_id=cand.node_id,
                        gpu_type=cand.gpu_type,
                        gpu_count=cand.gpu_count,
                        price_per_hour=cand.price_per_hour,
                        ram_gb=cand.ram_gb,
                        cpu_count=cand.cpu_count,
                        disk_gb=cand.disk_gb,
                        estimated_capacity=cand.capacity.capacity,
                        state=PodState.RENTING,
                    )
                    self._pods[pod.pod_id] = pod
                    self._persist()
                    return cand, pod

        async def _worker() -> None:
            nonlocal added_capacity, rented_count
            while True:
                claimed = await _claim_next_candidate()
                if claimed is None:
                    return
                cand, pod = claimed
                t_start = self._clock()
                try:
                    async with rent_sem:
                        t_rent = self._clock()
                        up_info = await self.lium.up(
                            cand.node_id,
                            name=pod.name,
                            ttl=self.config.pod_ttl,
                            timeout=self.config.pod_up_timeout_s,
                            budget=self.config.pod_budget_usd,
                        )
                        pod.timings.rent_s = round(self._clock() - t_rent, 4)
                        if up_info.get("huid"):
                            pod.huid = str(up_info["huid"])
                except Exception as exc:
                    # Node taken or transient rent error -> mark failed and fall through to next candidate!
                    self._set_state(pod, PodState.FAILED, error=f"rent_failed: {exc}")
                    failed_pods.append(pod)
                    continue

                async with self._budget_lock:
                    rented_count += 1
                    added_capacity += cand.capacity.capacity
                    planned_nodes.append(cand)

                # Bootstrap + warm this pod in parallel with other pods
                ok = await self._bootstrap_and_warm_pod(
                    pod,
                    images=images or (),
                    boot_sem=boot_sem,
                    t_start=t_start,
                    on_pod_ready=on_pod_ready,
                )
                if ok:
                    ready_pods.append(pod)
                else:
                    failed_pods.append(pod)

        num_workers = max(1, min(self.config.rent_concurrency, want_pods))
        await asyncio.gather(*(_worker() for _ in range(num_workers)))
        return ScaleUpResult(
            planned_nodes=planned_nodes,
            ready_pods=ready_pods,
            failed_pods=failed_pods,
            dry_run=False,
        )

    async def _wait_for_pod_running(self, pod_name: str) -> dict[str, Any]:
        deadline = self._clock() + self.config.ps_ready_timeout_s
        while True:
            rows = await self.lium.ps()
            for row in rows:
                if row.get("name") == pod_name or row.get("huid") == pod_name:
                    status = str(row.get("status") or row.get("state") or "").lower()
                    if status in ("running", "ready", "active", ""):
                        return row
                    if status in ("failed", "error", "terminated"):
                        raise LiumCLIError(f"pod {pod_name} entered terminal status {status}")
            if self._clock() >= deadline:
                raise LiumCLIError(f"timed out waiting for pod {pod_name} in lium ps")
            await asyncio.sleep(self.config.ps_poll_interval_s)

    async def _wait_for_health(self, pod: PodRecord) -> dict[str, Any]:
        deadline = self._clock() + self.config.health_timeout_s
        last_err: Exception | None = None
        while True:
            try:
                return await self.transport.health(pod.pod_id, pod.endpoint)
            except Exception as exc:
                last_err = exc
            if self._clock() >= deadline:
                raise RuntimeError(f"daemon health check timed out for {pod.name}: {last_err}")
            await asyncio.sleep(self.config.health_poll_interval_s)

    async def _bootstrap_and_warm_pod(
        self,
        pod: PodRecord,
        *,
        images: Sequence[str],
        boot_sem: asyncio.Semaphore,
        t_start: float,
        on_pod_ready: Callable[[PodRecord], Awaitable[None] | None] | None,
    ) -> bool:
        try:
            async with boot_sem:
                self._set_state(pod, PodState.BOOTING)
                t_boot = self._clock()
                ps_row = await self._wait_for_pod_running(pod.name)
                if ps_row.get("huid") and not pod.huid:
                    pod.huid = str(ps_row["huid"])

                # Copy daemon + bootstrap script and start daemon with token via stdin (never in argv)
                await self.lium.exec(pod.name, f"mkdir -p {REMOTE_WORK_DIR}")
                await self.lium.scp(
                    pod.name, str(self.daemon_script), f"{REMOTE_WORK_DIR}/daemon.py"
                )
                await self.lium.scp(
                    pod.name, str(self.bootstrap_script), f"{REMOTE_WORK_DIR}/bootstrap_pod.sh"
                )
                await self.lium.exec(
                    pod.name,
                    (
                        f"bash {REMOTE_WORK_DIR}/bootstrap_pod.sh --token-stdin "
                        f"--port {self.config.daemon_port} "
                        f"--runtime {self.config.daemon_runtime} "
                        f"--max-containers {self.config.max_containers_per_pod}"
                    ),
                    stdin=self._token,
                )
                tunnel = await self.access.open(pod.name, self.config.daemon_port)
                self._tunnels[pod.pod_id] = tunnel
                pod.endpoint = tunnel.endpoint
                pod.timings.boot_s = round(self._clock() - t_boot, 4)

                t_health = self._clock()
                health = await self._wait_for_health(pod)
                pod.timings.health_s = round(self._clock() - t_health, 4)
                pod.cached_images = list(health.get("cached_images") or [])

            # Warming phase with pipelined readiness
            self._set_state(pod, PodState.WARMING)
            t_warm = self._clock()
            shard: list[str] = []
            if images:
                all_ids = sorted(
                    {p.pod_id for p in self.active_pods()} | {pod.pod_id}
                )
                shards = self._shard_fn(images, all_ids, self.config.image_replicas)
                shard = list(shards.get(pod.pod_id) or [])
                pod.assigned_images = list(shard)

            initial_n = min(len(shard), max(0, self.config.first_shard_ready_count))
            initial_imgs = shard[:initial_n]
            remaining_imgs = shard[initial_n:]

            if initial_imgs:
                pull_res = await self.transport.pull_images(
                    pod.pod_id,
                    pod.endpoint,
                    initial_imgs,
                    concurrency=self.config.image_pull_concurrency,
                )
                results = pull_res.get("results") or pull_res
                for img, info in results.items():
                    if isinstance(info, Mapping) and info.get("ok"):
                        if img not in pod.cached_images:
                            pod.cached_images.append(img)

            pod.timings.warm_s = round(self._clock() - t_warm, 4)
            pod.timings.total_ready_s = round(self._clock() - t_start, 4)
            self._set_state(pod, PodState.READY)

            if on_pod_ready is not None:
                maybe = on_pod_ready(pod)
                if asyncio.iscoroutine(maybe) or isinstance(maybe, Awaitable):
                    await maybe

            # Pipeline remaining shard images in the background while pod is already READY
            if remaining_imgs:
                task = asyncio.create_task(self._warm_remaining(pod, remaining_imgs))
                self._bg_warm_tasks.append(task)

            return True
        except Exception as exc:
            self._set_state(pod, PodState.FAILED, error=f"bootstrap_failed: {exc}")
            tunnel = self._tunnels.pop(pod.pod_id, None)
            if tunnel is not None:
                await tunnel.close()
            return False

    async def _warm_remaining(self, pod: PodRecord, images: Sequence[str]) -> None:
        try:
            pull_res = await self.transport.pull_images(
                pod.pod_id,
                pod.endpoint,
                images,
                concurrency=self.config.image_pull_concurrency,
            )
            results = pull_res.get("results") or pull_res
            for img, info in results.items():
                if isinstance(info, Mapping) and info.get("ok"):
                    if img not in pod.cached_images:
                        pod.cached_images.append(img)
            self._persist()
        except Exception:
            log.warning("background warming failed on pod %s", pod.name)

    async def wait_background_warming(self) -> None:
        if self._bg_warm_tasks:
            await asyncio.gather(*self._bg_warm_tasks, return_exceptions=True)
            self._bg_warm_tasks.clear()

    async def scale_down(
        self,
        pod_ids: Sequence[str],
        *,
        drain_deadline_s: float = 30.0,
        on_draining: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> list[str]:
        """Gracefully drain pods, close tunnels, and remove via ``lium rm --yes``."""
        removed: list[str] = []

        async def _remove_one(pid: str) -> None:
            pod = self._pods.get(pid)
            if pod is None or pod.state == PodState.REMOVED:
                return
            self._set_state(pod, PodState.DRAINING)
            if on_draining is not None:
                maybe = on_draining(pid)
                if asyncio.iscoroutine(maybe) or isinstance(maybe, Awaitable):
                    await maybe
            if pod.endpoint:
                try:
                    await self.transport.drain(
                        pod.pod_id, pod.endpoint, wait=True, timeout=drain_deadline_s
                    )
                except Exception:
                    pass
            tunnel = self._tunnels.pop(pid, None)
            if tunnel is not None:
                await tunnel.close()
            try:
                await self.lium.rm(pod.name)
            except Exception as exc:
                log.warning("lium rm %s failed: %s", pod.name, exc)
            self._set_state(pod, PodState.REMOVED)
            removed.append(pid)

        await asyncio.gather(*(_remove_one(pid) for pid in pod_ids))
        return removed

    async def teardown_all(
        self,
        *,
        drain_deadline_s: float = 30.0,
        on_draining: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> list[str]:
        active_ids = [p.pod_id for p in self.active_pods()]
        return await self.scale_down(
            active_ids, drain_deadline_s=drain_deadline_s, on_draining=on_draining
        )

    async def reconcile(
        self,
        *,
        adopt: bool = False,
        remove_strays: bool = False,
        dry_run: bool = False,
    ) -> ReconcileReport:
        """Compare live ``lium ps`` pods matching our prefix against persisted fleet state."""
        live_rows = await self.lium.ps()
        prefix = f"{self.config.name_prefix}-"
        live_by_name: dict[str, dict[str, Any]] = {}
        for row in live_rows:
            name = str(row.get("name") or "")
            if name.startswith(prefix):
                live_by_name[name] = row

        adopted: list[str] = []
        removed_strays: list[str] = []
        marked_vanished: list[str] = []
        strays_found: list[str] = []

        # Detect pods in state that disappeared from lium ps
        for pod in list(self.active_pods()):
            if pod.name not in live_by_name:
                marked_vanished.append(pod.pod_id)
                if not dry_run:
                    self._set_state(pod, PodState.REMOVED, error="vanished_from_lium_ps")

        # Detect stray pods in lium ps not tracked as active in state
        known_active_names = {p.name for p in self.active_pods()}
        for name, row in sorted(live_by_name.items()):
            if name in known_active_names:
                continue
            strays_found.append(name)
            if dry_run:
                continue
            if adopt:
                pod = PodRecord(
                    pod_id=name,
                    name=name,
                    huid=str(row.get("huid") or ""),
                    node_id=str(row.get("node_id") or ""),
                    gpu_type=str(row.get("gpu_type") or ""),
                    gpu_count=int(row.get("gpu_count") or 0),
                    price_per_hour=float(row.get("price_per_hour") or 0.0),
                    ram_gb=float(row.get("ram_gb") or 0.0),
                    cpu_count=int(row.get("cpu_count") or 0),
                    disk_gb=float(row.get("disk_gb") or 0.0),
                    state=PodState.BOOTING,
                )
                self._pods[pod.pod_id] = pod
                adopted.append(name)
            elif remove_strays:
                await self.lium.rm(name)
                removed_strays.append(name)

        if not dry_run:
            self._persist()

        return ReconcileReport(
            adopted=adopted,
            removed_strays=removed_strays,
            marked_vanished=marked_vanished,
            strays_found=strays_found,
        )
