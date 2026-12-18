"""Comprehensive CPU-only mocked test suite for tsarena.sandbox_fleet (AFF-221).

Covers:
  - Node ranking & capacity estimation (B300 / denylist / non-DinD excluded, scoring, caps)
  - Parallel provisioner (concurrency, fall-through on node taken, hard caps, pipelining,
    timings, atomic state resume, scale_down, teardown_all, reconcile)
  - Daemon ContainerManager (hardened runc flags, pluggable runsc, overrides, create/exec/
    timeout-kill/truncation/delete/drain, admission 429, exec semaphore/queue, parallel pull
    dedupe, startup & lease reaper, warm pool single-use, lookahead warm + deadline cleanup,
    manifest delta pre-pull + retired-image GC + in-use protection + disk-threshold trigger)
  - Auth rejection (401) & HTTP dispatcher (+ aiohttp test client skipped if unavailable)
  - Cache-first routing via FleetCatalog (cached non-HRW preferred over uncached HRW primary,
    warm_ready > exec_headroom > live_headroom, saturation fallback to cold pod)
  - HRW consistent hashing stability (~1/N movement on add/remove)
  - Minimum-movement epoch planner (pod join, epoch transition, hot-image replication,
    repo-prefix co-location with reduced marginal disk cost)
  - Backpressure priority lanes (eval > gen), preemption, autoscale hysteresis/cooldown,
    health SUSPECT/EVICTED, failover, SandboxLost, lease heartbeats
  - CLI subcommands (rank, up --dry-run, status, scale, down, reconcile) & secret redaction
  - Simulated E2E: 3 fake pods, 2 eval + 1 gen clients running ~1,000 sandboxes over 8 images
    concurrently with one pod killed mid-run
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from tsarena.sandbox_fleet import (
    AcquireTimeoutError,
    AdmissionDeniedError,
    ContainerManager,
    ContainerSecurityConfig,
    DaemonConfig,
    EpochManifest,
    EpochTask,
    FleetProvisioner,
    FleetRouter,
    InMemoryDaemonTransport,
    ManifestController,
    PlannerConfig,
    PodDiskState,
    PodHealthStatus,
    PodState,
    PreemptedError,
    ProvisionerConfig,
    RouterConfig,
    SandboxFleetClient,
    SandboxLost,
    apply_manifest,
    assign_image_replicas,
    commit_manifest,
    estimate_node_capacity,
    extract_repo_prefix,
    hrw_rank_pods,
    plan_epoch_images,
    rank_nodes,
    redact_text,
    schedule_lookahead_warm,
)
from tsarena.sandbox_fleet.cli import run_cli_async
from tsarena.sandbox_fleet.daemon import (
    DaemonHTTPDispatcher,
    HostMetrics,
    ResourceOverrideError,
    SubprocessOutput,
    build_docker_run_argv,
    create_aiohttp_app,
)
from tsarena.sandbox_fleet.lium import CommandResult, LiumCLIError, TunnelHandle


# --------------------------------------------------------------------------- fakes
class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


class FakeProbe:
    def __init__(
        self,
        *,
        total_ram_gb: float = 256.0,
        free_ram_gb: float = 200.0,
        vcpu_count: int = 32,
        disk_free_gb: float = 200.0,
        load_avg: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.total_ram_gb = total_ram_gb
        self.free_ram_gb = free_ram_gb
        self.vcpu_count = vcpu_count
        self.disk_free_gb = disk_free_gb
        self.load_avg = load_avg

    def sample(self, disk_path: str = "/") -> HostMetrics:
        return HostMetrics(
            total_ram_gb=self.total_ram_gb,
            free_ram_gb=self.free_ram_gb,
            load_avg=self.load_avg,
            vcpu_count=self.vcpu_count,
            disk_free_gb=self.disk_free_gb,
        )


class FakeDocker:
    """In-memory mock of DockerAdapter; records all calls and never invokes real docker."""

    def __init__(
        self,
        *,
        initial_images: Sequence[str] = (),
        initial_orphans: Sequence[str] = (),
        pull_delay_s: float = 0.0,
        exec_delay_s: float = 0.0,
    ) -> None:
        self.images: set[str] = set(initial_images)
        self.containers: dict[str, dict[str, Any]] = {
            cid: {"image": "orphan:latest", "labels": {"sandbox_fleet": "1"}}
            for cid in initial_orphans
        }
        self.pull_calls: list[str] = []
        self.remove_image_calls: list[str] = []
        self.remove_container_calls: list[str] = []
        self.create_calls: list[dict[str, Any]] = []
        self.exec_calls: list[tuple[str, Any]] = []
        self.pull_delay_s = pull_delay_s
        self.exec_delay_s = exec_delay_s
        self._seq = 0

    async def create_and_start(
        self,
        image: str,
        *,
        name: str,
        labels: Mapping[str, str],
        security: ContainerSecurityConfig,
        memory_mb: int,
        cpus: float,
        pids_limit: int,
    ) -> str:
        self._seq += 1
        cid = f"cid-{self._seq}-{name}"
        self.containers[cid] = {
            "image": image,
            "name": name,
            "labels": dict(labels),
            "security": security,
            "memory_mb": memory_mb,
            "cpus": cpus,
            "pids_limit": pids_limit,
        }
        self.images.add(image)
        self.create_calls.append(self.containers[cid])
        return cid

    async def exec_in_container(
        self,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> SubprocessOutput:
        self.exec_calls.append((container_id, cmd))
        cmd_str = cmd if isinstance(cmd, str) else " ".join(cmd)
        if "SLEEP_FOREVER" in cmd_str:
            await asyncio.sleep(min(timeout, 0.02))
            return SubprocessOutput(
                stdout="",
                stderr="killed on timeout",
                exit_code=-1,
                duration_s=timeout,
                timed_out=True,
                truncated=False,
            )
        if self.exec_delay_s > 0:
            await asyncio.sleep(self.exec_delay_s)
        if "BIG_OUTPUT" in cmd_str:
            raw = "x" * (max_output_bytes + 500)
            return SubprocessOutput(
                stdout=raw[:max_output_bytes],
                stderr="",
                exit_code=0,
                duration_s=0.001,
                timed_out=False,
                truncated=True,
            )
        return SubprocessOutput(
            stdout=f"ok:{cmd_str}",
            stderr="",
            exit_code=0,
            duration_s=0.001,
            timed_out=False,
            truncated=False,
        )

    async def remove_container(self, container_id: str, *, force: bool = True) -> None:
        self.remove_container_calls.append(container_id)
        self.containers.pop(container_id, None)

    async def pull_image(self, image: str, *, timeout: float = 600.0) -> None:
        self.pull_calls.append(image)
        if self.pull_delay_s > 0:
            await asyncio.sleep(self.pull_delay_s)
        self.images.add(image)

    async def remove_image(self, image: str) -> None:
        self.remove_image_calls.append(image)
        self.images.discard(image)

    async def list_images(self) -> list[str]:
        return sorted(self.images)

    async def list_managed_containers(self, *, label: str = "sandbox_fleet=1") -> list[str]:
        return sorted(self.containers.keys())


class FakeLiumCLI:
    """In-memory mock of LiumAdapter; never calls real lium."""

    def __init__(
        self,
        nodes: Sequence[Mapping[str, Any]],
        *,
        taken_node_ids: Sequence[str] = (),
        initial_ps: Sequence[Mapping[str, Any]] = (),
        up_delay_s: float = 0.0,
    ) -> None:
        self.nodes = [dict(n) for n in nodes]
        self.taken_node_ids = set(taken_node_ids)
        self.active_ps: dict[str, dict[str, Any]] = {
            str(r["name"]): dict(r) for r in initial_ps
        }
        self.up_calls: list[tuple[str, str]] = []
        self.rm_calls: list[str] = []
        self.scp_calls: list[tuple[str, str, str]] = []
        self.exec_calls: list[tuple[str, str]] = []
        self.up_delay_s = up_delay_s
        self.active_up_concurrency = 0
        self.max_up_concurrency = 0

    async def ls(self) -> list[dict[str, Any]]:
        return [dict(n) for n in self.nodes]

    async def up(
        self,
        node_id: str,
        *,
        name: str,
        ttl: str = "3h",
        timeout: int | None = None,
        budget: float | None = None,
    ) -> dict[str, Any]:
        self.up_calls.append((node_id, name))
        self.active_up_concurrency += 1
        self.max_up_concurrency = max(self.max_up_concurrency, self.active_up_concurrency)
        try:
            if self.up_delay_s > 0:
                await asyncio.sleep(self.up_delay_s)
            if node_id in self.taken_node_ids:
                raise LiumCLIError(f"node {node_id} already taken", exit_code=1, stderr="node taken")
            node = next((n for n in self.nodes if str(n["id"]) == str(node_id)), {})
            row = {
                "name": name,
                "huid": f"huid-{name}",
                "node_id": node_id,
                "status": "running",
                "gpu_type": node.get("gpu_type", "RTX3080"),
                "gpu_count": node.get("gpu_count", 1),
                "price_per_hour": node.get("price_per_hour", 0.5),
                "ram_gb": node.get("ram_gb", 256),
                "cpu_count": node.get("cpu_count", 32),
                "disk_gb": node.get("disk_gb", 500),
            }
            self.active_ps[name] = row
            return row
        finally:
            self.active_up_concurrency -= 1

    async def ps(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self.active_ps.values()]

    async def rm(self, name: str) -> dict[str, Any]:
        self.rm_calls.append(name)
        self.active_ps.pop(name, None)
        return {"name": name, "removed": True}

    async def exec(self, target: str, cmd: str, *, stdin: str | None = None) -> CommandResult:
        self.exec_calls.append((target, cmd))
        return CommandResult(stdout="ok", stderr="", exit_code=0)

    async def scp(self, target: str, src: str, dst: str) -> CommandResult:
        self.scp_calls.append((target, src, dst))
        return CommandResult(stdout="ok", stderr="", exit_code=0)

    async def describe(self, pod: str) -> dict[str, Any]:
        return {"pod": pod, "host": "10.0.0.99", "ports": {"8780": 18780}}

    async def record(self, pod: str) -> dict[str, Any]:
        return {"pod": pod, "cost_usd": 0.12}

    async def start_port_forward(self, target: str, local_port: int, remote_port: int) -> Any:
        raise NotImplementedError("tests use FakeAccessProvider")


class FakeAccessProvider:
    def __init__(
        self,
        transport: InMemoryDaemonTransport,
        *,
        pull_delay_s: float = 0.0,
    ) -> None:
        self.transport = transport
        self.pull_delay_s = pull_delay_s
        self.closed_pods: list[str] = []

    async def open(self, pod_name: str, remote_port: int) -> TunnelHandle:
        if pod_name not in self.transport.managers:
            docker = FakeDocker(pull_delay_s=self.pull_delay_s)
            mgr = ContainerManager(docker=docker, probe=FakeProbe())
            self.transport.add_pod(pod_name, mgr)

        async def _close() -> None:
            self.closed_pods.append(pod_name)

        return TunnelHandle(
            pod_name=pod_name,
            endpoint=f"http://127.0.0.1:19999/{pod_name}",
            close_fn=_close,
        )


def _sample_lium_nodes() -> list[dict[str, Any]]:
    return [
        # Excluded: B300 reserved for evals
        {
            "id": "node-b300",
            "huid": "b300-box",
            "config": "8xB300",
            "gpu_type": "B300",
            "gpu_count": 8,
            "available_gpu_count": 8,
            "price_per_hour": 10.0,
            "price_per_gpu_hour": 1.25,
            "ram_gb": 1024,
            "cpu_count": 128,
            "disk_gb": 2000,
            "download_mbps": 5000,
            "upload_mbps": 5000,
            "docker_in_docker": True,
            "tier": "enterprise",
            "country_code": "US",
            "available_ports": 10,
        },
        # Excluded: docker_in_docker=False
        {
            "id": "node-nodind",
            "huid": "no-dind",
            "config": "4xRTX3080",
            "gpu_type": "RTX3080",
            "gpu_count": 4,
            "price_per_hour": 0.4,
            "ram_gb": 256,
            "cpu_count": 64,
            "disk_gb": 1000,
            "download_mbps": 1000,
            "upload_mbps": 1000,
            "docker_in_docker": False,
        },
        # Excluded: RAM below min_ram_gb
        {
            "id": "node-tiny",
            "huid": "tiny-ram",
            "config": "1xRTX3060",
            "gpu_type": "RTX3060",
            "gpu_count": 1,
            "price_per_hour": 0.1,
            "ram_gb": 16,
            "cpu_count": 16,
            "disk_gb": 500,
            "download_mbps": 1000,
            "docker_in_docker": True,
        },
        # Top candidate: cheap high RAM + high vCPU + fast download
        {
            "id": "node-best",
            "huid": "best-3090",
            "config": "2xRTX3090",
            "gpu_type": "RTX3090",
            "gpu_count": 2,
            "price_per_hour": 0.50,
            "ram_gb": 256,
            "cpu_count": 64,
            "disk_gb": 1000,
            "download_mbps": 2000,
            "upload_mbps": 1000,
            "docker_in_docker": True,
            "tier": "community",
            "country_code": "DE",
        },
        # Second candidate
        {
            "id": "node-mid",
            "huid": "mid-3080",
            "config": "4xRTX3080",
            "gpu_type": "RTX3080",
            "gpu_count": 4,
            "price_per_hour": 0.80,
            "ram_gb": 256,
            "cpu_count": 48,
            "disk_gb": 800,
            "download_mbps": 1200,
            "upload_mbps": 800,
            "docker_in_docker": True,
            "tier": "community",
            "country_code": "US",
        },
        # Third candidate (more expensive)
        {
            "id": "node-exp",
            "huid": "exp-a6000",
            "config": "2xA6000",
            "gpu_type": "A6000",
            "gpu_count": 2,
            "price_per_hour": 2.00,
            "ram_gb": 128,
            "cpu_count": 32,
            "disk_gb": 500,
            "download_mbps": 500,
            "upload_mbps": 500,
            "docker_in_docker": True,
            "tier": "secure",
            "country_code": "US",
        },
    ]


# --------------------------------------------------------------------------- 1. Ranking tests
def test_rank_nodes_excludes_b300_non_dind_and_low_specs() -> None:
    cfg = ProvisionerConfig(gpu_denylist=("B300", "A6000"))
    ranked = rank_nodes(_sample_lium_nodes(), cfg)
    ids = [r.node_id for r in ranked]
    assert "node-b300" not in ids
    assert "node-nodind" not in ids
    assert "node-tiny" not in ids
    assert "node-exp" not in ids  # custom denylist
    assert ids == ["node-best", "node-mid"]


def test_rank_nodes_capacity_estimate_and_deterministic_tie_break() -> None:
    cfg = ProvisionerConfig()
    node = _sample_lium_nodes()[3]  # 256GB RAM, 64 vCPU, 1000GB disk, $0.50/h
    est = estimate_node_capacity(node, cfg)
    # cpu_cap = int(64 * 0.90 / 0.15) = 384; ram_cap ~ 10256; disk_cap ~ 19660
    assert est.cpu_cap == 384
    assert est.capacity == 384
    assert est.cost_per_1k_sandbox_hours == pytest.approx((0.50 / 384) * 1000.0)

    # Identical nodes tie-break deterministically by node_id
    dup_a = dict(node, id="node-b")
    dup_b = dict(node, id="node-a")
    ranked = rank_nodes([dup_a, dup_b], cfg)
    assert [r.node_id for r in ranked] == ["node-a", "node-b"]


# --------------------------------------------------------------------------- 2. Provisioner tests
def test_provisioner_parallel_scale_up_fallthrough_caps_pipelining_and_resume(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        nodes = [
            {
                "id": f"n-{i}",
                "huid": f"h-{i}",
                "config": "2xRTX3090",
                "gpu_type": "RTX3090",
                "gpu_count": 2,
                "price_per_hour": 0.50,
                "ram_gb": 256,
                "cpu_count": 64,
                "disk_gb": 1000,
                "download_mbps": 2000 - i * 50,
                "docker_in_docker": True,
            }
            for i in range(6)
        ]
        # n-0 is taken -> provisioner must fall through to next candidates
        lium = FakeLiumCLI(nodes, taken_node_ids=["n-0"], up_delay_s=0.01)
        transport = InMemoryDaemonTransport()
        access = FakeAccessProvider(transport, pull_delay_s=0.01)
        state_file = tmp_path / "fleet.json"

        cfg = ProvisionerConfig(
            max_pods=3,
            max_hourly_usd=1.10,  # allows at most 2 pods at $0.50/h!
            rent_concurrency=2,
            bootstrap_concurrency=2,
            ps_poll_interval_s=0.005,
            health_poll_interval_s=0.005,
            first_shard_ready_count=1,
        )
        ready_events: list[str] = []

        prov = FleetProvisioner(
            lium,
            access,
            transport,
            token="super-secret-token",
            config=cfg,
            state_path=state_file,
        )
        res = await prov.scale_up(
            delta_pods=4,
            images=["img/a:1", "img/b:1", "img/c:1", "img/d:1"],
            on_pod_ready=lambda p: ready_events.append(p.pod_id),
        )
        # Budget cap ($1.10) limits active pods to 2 (at $0.50/h = $1.00/h)
        assert len(res.ready_pods) == 2
        assert prov.current_hourly_usd() <= cfg.max_hourly_usd + 1e-9
        assert len(prov.active_pods()) <= cfg.max_pods
        assert lium.max_up_concurrency <= cfg.rent_concurrency
        assert len(ready_events) == 2
        # n-0 failed and was fallen through
        assert any(p.state == PodState.FAILED and p.node_id == "n-0" for p in res.failed_pods)
        for pod in res.ready_pods:
            assert pod.state == PodState.READY
            assert pod.timings.total_ready_s >= 0.0
            # Pipelined readiness: became ready after first shard
            assert len(pod.cached_images) >= 1

        await prov.wait_background_warming()

        # Restart resume from atomic JSON state file
        prov2 = FleetProvisioner(
            lium,
            access,
            transport,
            token="super-secret-token",
            config=cfg,
            state_path=state_file,
        )
        assert len(prov2.ready_pods()) == 2

        # Reconcile: add a stray pod with our prefix and test adopt vs remove
        lium.active_ps["sbx-swe-999"] = {"name": "sbx-swe-999", "huid": "stray-1", "status": "running"}
        rep_dry = await prov2.reconcile(remove_strays=True, dry_run=True)
        assert rep_dry.strays_found == ["sbx-swe-999"]
        assert "sbx-swe-999" in lium.active_ps

        rep_rm = await prov2.reconcile(remove_strays=True)
        assert rep_rm.removed_strays == ["sbx-swe-999"]
        assert "sbx-swe-999" not in lium.active_ps

        # Reconcile adopt
        lium.active_ps["sbx-swe-888"] = {"name": "sbx-swe-888", "huid": "stray-2", "status": "running"}
        rep_adopt = await prov2.reconcile(adopt=True)
        assert rep_adopt.adopted == ["sbx-swe-888"]
        assert "sbx-swe-888" in prov2.pods

        # Teardown all
        removed = await prov2.teardown_all(drain_deadline_s=1.0)
        assert len(removed) == 3
        assert len(prov2.active_pods()) == 0

    asyncio.run(_run())


# --------------------------------------------------------------------------- 3. Daemon tests
def test_daemon_security_flags_and_pluggable_runtime() -> None:
    sec = ContainerSecurityConfig()
    argv = build_docker_run_argv(
        "docker",
        "swebench/django_1:latest",
        name="sbx-1",
        labels={"sandbox_fleet": "1"},
        security=sec,
        memory_mb=2048,
        cpus=1.0,
        pids_limit=256,
    )
    assert "--runtime" in argv and argv[argv.index("--runtime") + 1] == "runc"
    assert "--network=none" in argv
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges" in argv
    assert "--pids-limit=256" in argv
    assert "--memory=2g" in argv
    assert "--cpus=1" in argv

    sec_gvisor = ContainerSecurityConfig(runtime="runsc")
    argv2 = build_docker_run_argv(
        "docker",
        "img:1",
        name="sbx-2",
        labels={},
        security=sec_gvisor,
        memory_mb=1024,
        cpus=0.5,
        pids_limit=128,
    )
    assert argv2[argv2.index("--runtime") + 1] == "runsc"


def test_daemon_container_lifecycle_admission_reaper_pull_dedupe_and_warm_pool() -> None:
    async def _run() -> None:
        clock = FakeClock(1000.0)
        probe = FakeProbe(total_ram_gb=256.0, free_ram_gb=200.0, vcpu_count=8, disk_free_gb=100.0)
        docker = FakeDocker(initial_orphans=["old-orphan-1"], pull_delay_s=0.01)
        cfg = DaemonConfig(
            max_containers=2,
            ram_headroom_gb=16.0,
            disk_floor_gb=10.0,
            active_exec_cap=2,
            lease_ttl_s=30.0,
        )
        mgr = ContainerManager(docker=docker, config=cfg, probe=probe, clock=clock)

        # Startup reaps leftover orphans
        st = await mgr.startup(start_reaper=False)
        assert st["reaped_orphans"] == 1
        assert "old-orphan-1" in docker.remove_container_calls

        # Parallel pull deduplicates in-flight pulls for same image
        res_a, res_b = await asyncio.gather(
            mgr.pull_images(["img/a:1", "img/b:1"]),
            mgr.pull_images(["img/a:1"]),
        )
        assert res_a["img/a:1"]["ok"] and res_b["img/a:1"]["ok"]
        assert docker.pull_calls.count("img/a:1") == 1

        # Resource override exceeding bounds fails
        with pytest.raises(ResourceOverrideError):
            await mgr.create_container("img/a:1", resources={"memory_mb": 99999})

        # Warm pool instant handoff (single-use)
        warmed = await mgr.ensure_warm_pool("img/a:1", 1)
        assert warmed == 1
        c1 = await mgr.create_container("img/a:1", task_id="t1")
        assert c1["warm_hit"] is True

        # Exec normal, timeout-kill, output truncation
        out = await mgr.exec_container(c1["container_id"], ["echo", "hi"])
        assert out["exit_code"] == 0 and "echo hi" in out["stdout"]

        out_to = await mgr.exec_container(c1["container_id"], "SLEEP_FOREVER", timeout=0.01)
        assert out_to["timed_out"] is True and out_to["exit_code"] == -1

        out_trunc = await mgr.exec_container(
            c1["container_id"], "BIG_OUTPUT", max_output_bytes=64
        )
        assert out_trunc["truncated"] is True and len(out_trunc["stdout"]) == 64

        # Second container fills max_containers=2
        c2 = await mgr.create_container("img/b:1", task_id="t2")
        assert c2["warm_hit"] is False

        # Third container refused with AdmissionDeniedError (429)
        with pytest.raises(AdmissionDeniedError) as exc_max:
            await mgr.create_container("img/a:1", task_id="t3")
        assert exc_max.value.reason == "max_containers_reached"

        # Delete c2 (single-use: removed, not returned to warm pool)
        await mgr.delete_container(c2["container_id"])
        assert c2["container_id"] in docker.remove_container_calls

        # RAM headroom admission 429
        probe.free_ram_gb = 10.0
        with pytest.raises(AdmissionDeniedError) as exc_ram:
            await mgr.create_container("img/a:1")
        assert exc_ram.value.reason == "ram_headroom_low"
        probe.free_ram_gb = 200.0

        # Disk floor admission 429
        probe.disk_free_gb = 5.0
        with pytest.raises(AdmissionDeniedError) as exc_disk:
            await mgr.create_container("img/a:1")
        assert exc_disk.value.reason == "disk_floor_low"
        probe.disk_free_gb = 100.0

        # Heartbeat keeps c1 alive, then lease expiry reaps it
        clock.advance(20.0)
        mgr.heartbeat_container(c1["container_id"])
        clock.advance(20.0)
        assert await mgr.reap_expired_leases() == []
        clock.advance(15.0)
        reaped = await mgr.reap_expired_leases()
        assert reaped == [c1["container_id"]]

        # Drain refuses new creates
        await mgr.drain()
        with pytest.raises(AdmissionDeniedError) as exc_drain:
            await mgr.create_container("img/a:1")
        assert exc_drain.value.reason == "draining"

    asyncio.run(_run())


def test_daemon_http_auth_and_status_codes() -> None:
    async def _run() -> None:
        mgr = ContainerManager(docker=FakeDocker(), probe=FakeProbe())
        disp = DaemonHTTPDispatcher(mgr, token="tok-secret-123")

        # Missing / wrong auth -> 401
        code, _ = await disp.handle("GET", "/health", {})
        assert code == 401
        code, _ = await disp.handle("GET", "/health", {"Authorization": "Bearer wrong"})
        assert code == 401

        hdr = {"Authorization": "Bearer tok-secret-123"}
        code, body = await disp.handle("GET", "/health", hdr)
        assert code == 200 and body["version"]

        # Create + exec + delete via HTTP dispatcher
        code, created = await disp.handle(
            "POST", "/containers/create", hdr, json.dumps({"image": "img:1", "task_id": "t1"}).encode()
        )
        assert code == 200
        cid = created["container_id"]

        code, ex = await disp.handle(
            "POST", f"/containers/{cid}/exec", hdr, json.dumps({"cmd": "ls"}).encode()
        )
        assert code == 200 and ex["exit_code"] == 0

        code, _ = await disp.handle("DELETE", f"/containers/{cid}", hdr)
        assert code == 200

        # Unknown container -> 404
        code, _ = await disp.handle("DELETE", "/containers/nonexistent", hdr)
        assert code == 404

    asyncio.run(_run())


def test_daemon_aiohttp_layer_when_installed() -> None:
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer  # type: ignore[import-not-found]

    async def _run() -> None:
        mgr = ContainerManager(docker=FakeDocker(), probe=FakeProbe())
        app = create_aiohttp_app(mgr, token="aio-secret")
        async with TestClient(TestServer(app)) as client:
            r401 = await client.get("/health")
            assert r401.status == 401
            r200 = await client.get("/health", headers={"Authorization": "Bearer aio-secret"})
            assert r200.status == 200

    asyncio.run(_run())


# --------------------------------------------------------------------------- 4. Manifest, GC & Lookahead Warm tests (Part A)
def test_manifest_delta_prepull_and_retired_image_gc_and_disk_trigger() -> None:
    async def _run() -> None:
        probe = FakeProbe(disk_free_gb=100.0)
        docker = FakeDocker(initial_images=["img/old:1", "img/keep:1"])
        cfg = DaemonConfig(image_gc_disk_threshold_gb=30.0)
        mgr = ContainerManager(docker=docker, config=cfg, probe=probe)
        await mgr.startup(start_reaper=False)

        # Create a live container using img/old:1 so it's in-use
        c_live = await mgr.create_container("img/old:1", task_id="active-task")

        # Apply manifest: keep img/keep:1, add img/new:1 (delta should ONLY pull img/new:1!)
        res = await mgr.set_image_manifest(
            required_now=["img/keep:1"],
            required_next=["img/keep:1", "img/new:1"],
            pre_pull_next=True,
        )
        assert res["delta_pulled"] == ["img/new:1"]
        assert docker.pull_calls == ["img/new:1"]
        # img/old:1 has a live container -> MUST NOT be classified evictable or removed!
        assert "img/old:1" not in res["image_classes"]["evictable"]
        assert "img/old:1" not in docker.remove_image_calls

        # Once the live container finishes, img/old:1 becomes evictable
        await mgr.delete_container(c_live["container_id"])
        assert "img/old:1" in mgr.image_inventory()["evictable"]

        # Low-disk trigger automatically GCs evictable img/old:1 without touching required sets
        probe.disk_free_gb = 15.0
        res2 = await mgr.set_image_manifest(
            required_now=["img/keep:1"],
            required_next=["img/keep:1", "img/new:1"],
            pre_pull_next=True,
            gc_if_low_disk=True,
        )
        assert "img/old:1" in res2["evicted_images"]
        assert "img/old:1" in docker.remove_image_calls
        assert "img/keep:1" in docker.images
        assert "img/new:1" in docker.images

        # Commit promotes next -> now and GCs any retired image
        probe.disk_free_gb = 100.0
        await mgr.set_image_manifest(
            required_now=["img/keep:1", "img/new:1"],
            required_next=["img/new:1"],
            pre_pull_next=False,
        )
        commit_res = await mgr.commit_image_manifest(gc=True)
        assert commit_res["image_classes"]["required_now"] == ["img/new:1"]
        assert commit_res["image_classes"]["required_next"] == []
        assert "img/keep:1" in commit_res["evicted_images"]
        assert "img/keep:1" not in docker.images

    asyncio.run(_run())


def test_lookahead_warm_precreation_single_use_and_surplus_cleanup() -> None:
    async def _run() -> None:
        clock = FakeClock(2000.0)
        docker = FakeDocker(initial_images=["swebench/django_1:latest"])
        mgr = ContainerManager(docker=docker, probe=FakeProbe(), clock=clock)
        await mgr.startup(start_reaper=False)

        # Pre-create exact N=3 warm containers with 60s deadline
        w_res = await mgr.schedule_warm({"swebench/django_1:latest": 3}, deadline=60.0)
        assert w_res["created"]["swebench/django_1:latest"] == 3
        assert w_res["warm_ready"]["swebench/django_1:latest"] == 3
        assert mgr.health()["warm_containers_by_image"] == {"swebench/django_1:latest": 3}

        # Consume 1 warm container -> single-use (removed on delete, NOT returned to warm pool)
        c1 = await mgr.create_container("swebench/django_1:latest", task_id="t1")
        assert c1["warm_hit"] is True
        assert mgr.health()["warm_containers_by_image"] == {"swebench/django_1:latest": 2}
        await mgr.delete_container(c1["container_id"])
        assert mgr.health()["warm_containers_by_image"] == {"swebench/django_1:latest": 2}

        # Advance past deadline -> surplus 2 warm containers cleaned by reaper
        clock.advance(65.0)
        reaped = await mgr.reap_expired_leases()
        assert len(reaped) == 2
        assert mgr.health()["warm_containers_by_image"] == {}

    asyncio.run(_run())


def test_epoch_manifest_controller_flow() -> None:
    async def _run() -> None:
        m1 = ContainerManager(docker=FakeDocker(initial_images=["swebench/django_1:v1"]), probe=FakeProbe())
        m2 = ContainerManager(docker=FakeDocker(initial_images=["swebench/sympy_1:v1"]), probe=FakeProbe())
        await m1.startup(start_reaper=False)
        await m2.startup(start_reaper=False)

        transport = InMemoryDaemonTransport({"pod-1": m1, "pod-2": m2})
        router = FleetRouter(transport)
        router.register_pod("pod-1", "mem://pod-1")
        router.register_pod("pod-2", "mem://pod-2")
        await router.poll_all_health()

        cur = EpochManifest.from_tasks("e1", [
            EpochTask("t1", "swebench/django_1:v1", player_count=8),
            EpochTask("t2", "swebench/sympy_1:v1", player_count=8),
        ])
        nxt = EpochManifest.from_tasks("e2", [
            EpochTask("t1", "swebench/django_1:v1", player_count=8),
            EpochTask("t3", "swebench/django_2:v1", player_count=8),
        ])
        assert nxt.per_image_demand() == {"swebench/django_1:v1": 8, "swebench/django_2:v1": 8}

        ctrl = ManifestController(router, planner_cfg=PlannerConfig(min_replicas=1))
        apply_res = await ctrl.apply_epoch_transition(cur, nxt)
        # django_1 stayed pinned on pod-1 (0 movement); django_2 co-located on pod-1 (1 pull)
        assert apply_res.plan.movement_count == 1
        assert apply_res.total_delta_pulled == 1
        assert "swebench/django_2:v1" in m1.health()["cached_images"]

        # Lookahead warm across cached pods
        warm_res = await ctrl.warm_upcoming({"swebench/django_2:v1": 2}, deadline=120.0)
        assert sum(r["warm_ready"].get("swebench/django_2:v1", 0) for r in warm_res.values()) == 2

        # Commit retires sympy_1 from pod-2
        commit_res = await ctrl.commit(gc=True)
        assert "swebench/sympy_1:v1" in commit_res["pod-2"]["evicted_images"]

    asyncio.run(_run())


# --------------------------------------------------------------------------- 5. Planner & Cache-first Routing tests (Part B)
def test_planner_minimum_movement_on_pod_join_and_epoch_change() -> None:
    pods_before = [
        PodDiskState("pod-1", frozenset({"swebench/django_1:v1", "swebench/django_2:v1"}), disk_free_gb=150.0, active_exec_cap=32),
        PodDiskState("pod-2", frozenset({"swebench/sympy_1:v1", "swebench/sympy_2:v1"}), disk_free_gb=150.0, active_exec_cap=32),
    ]
    imgs = [
        "swebench/django_1:v1",
        "swebench/django_2:v1",
        "swebench/sympy_1:v1",
        "swebench/sympy_2:v1",
    ]
    # Pod-3 joins with empty disk -> existing images MUST stay pinned (0 movement!)
    pods_after_join = pods_before + [
        PodDiskState("pod-3", frozenset(), disk_free_gb=200.0, active_exec_cap=32)
    ]
    plan_join = plan_epoch_images(
        pods_after_join, imgs, imgs, cfg=PlannerConfig(min_replicas=1)
    )
    assert plan_join.movement_count == 0
    assert plan_join.pod_required_next["pod-1"] == {"swebench/django_1:v1", "swebench/django_2:v1"}
    assert plan_join.pod_required_next["pod-2"] == {"swebench/sympy_1:v1", "swebench/sympy_2:v1"}
    assert plan_join.pod_required_next["pod-3"] == set()

    # Epoch change: keep 2 images, retire 2, add 1 brand-new image -> movement_count == 1
    next_imgs = ["swebench/django_1:v1", "swebench/sympy_1:v1", "swebench/flask_1:v1"]
    plan_epoch = plan_epoch_images(
        pods_after_join, imgs, next_imgs, cfg=PlannerConfig(min_replicas=1)
    )
    assert plan_epoch.movement_count == 1
    assert "swebench/django_1:v1" in plan_epoch.pod_required_next["pod-1"]
    assert "swebench/sympy_1:v1" in plan_epoch.pod_required_next["pod-2"]
    assert "swebench/flask_1:v1" in plan_epoch.pod_required_next["pod-3"]  # placed on empty pod-3


def test_planner_hot_image_replication_and_repo_colocation() -> None:
    assert extract_repo_prefix("swebench/django_django-1234:latest") == "django"
    assert extract_repo_prefix("sweb.eval.x86_64.sympy__sympy-999:latest") == "sympy"

    # Repo co-location: pod-1 already has django_1, pod-2 has sympy_1.
    # New django_2 should co-locate on pod-1 even if pod-2 has slightly more free disk.
    pods = [
        PodDiskState("pod-1", frozenset({"swebench/django_1:v1"}), disk_free_gb=100.0, active_exec_cap=16),
        PodDiskState("pod-2", frozenset({"swebench/sympy_1:v1"}), disk_free_gb=120.0, active_exec_cap=16),
        PodDiskState("pod-3", frozenset(), disk_free_gb=120.0, active_exec_cap=16),
    ]
    plan = plan_epoch_images(
        pods,
        ["swebench/django_1:v1", "swebench/sympy_1:v1"],
        ["swebench/django_1:v1", "swebench/django_2:v1", "swebench/sympy_1:v1", "swebench/sympy_2:v1"],
        player_counts={"swebench/django_1:v1": 10, "swebench/django_2:v1": 10},
        cfg=PlannerConfig(min_replicas=1, per_player_concurrency=0.15),
    )
    assert "swebench/django_2:v1" in plan.pod_required_next["pod-1"]
    assert "swebench/sympy_2:v1" in plan.pod_required_next["pod-2"]
    assert plan.repo_colocated_placements == 2

    # Hot-image replication: 300 players * 0.15 = 45 active execs > pod exec_cap=16 -> ceil(45/16) = 3 replicas!
    hot_plan = plan_epoch_images(
        pods,
        [],
        ["swebench/hot_1:v1"],
        player_counts={"swebench/hot_1:v1": 300},
        cfg=PlannerConfig(min_replicas=1, per_player_concurrency=0.15),
    )
    assert hot_plan.replicated_hot_images["swebench/hot_1:v1"] == 3
    assert len(hot_plan.image_to_pods["swebench/hot_1:v1"]) == 3


def test_hrw_stability_and_cache_first_routing_and_saturation_fallback() -> None:
    # HRW stability: adding 1 pod to 10 pods moves ~1/11 (~9%) of images
    imgs = [f"repo/img-{i}:v1" for i in range(200)]
    pods10 = [f"pod-{i}" for i in range(10)]
    pods11 = pods10 + ["pod-10"]
    m10 = assign_image_replicas(imgs, pods10, replicas=2)
    m11 = assign_image_replicas(imgs, pods11, replicas=2)
    moved = sum(1 for img in imgs if set(m10[img]) != set(m11[img]))
    assert moved < 60  # expected ~36 out of 200 (~18% for R=2)

    # Cache-first routing: prefer a cached NON-HRW pod over an uncached HRW primary!
    async def _run() -> None:
        image = "swebench/django_99:v1"
        ordered = hrw_rank_pods(image, ["pod-a", "pod-b", "pod-c"])
        hrw_primary = ordered[0]
        non_hrw = ordered[-1]

        # Only non_hrw has the image cached!
        managers = {
            pid: ContainerManager(
                docker=FakeDocker(initial_images=[image] if pid == non_hrw else []),
                config=DaemonConfig(max_containers=1),
                probe=FakeProbe(vcpu_count=16),
            )
            for pid in ("pod-a", "pod-b", "pod-c")
        }
        for m in managers.values():
            await m.startup(start_reaper=False)

        transport = InMemoryDaemonTransport(managers)
        router = FleetRouter(transport)
        for pid in ("pod-a", "pod-b", "pod-c"):
            router.register_pod(pid, f"mem://{pid}", max_containers=1)
        await router.poll_all_health()

        # Acquisition 1 MUST go to cached non_hrw pod (0 cold pulls), NOT uncached hrw_primary
        h1 = await router.acquire(image, "task-1")
        assert h1.pod_id == non_hrw
        assert router.cold_pull_events == 0

        # Acquisition 2: non_hrw is now saturated (max_containers=1) -> falls back to cold pod
        h2 = await router.acquire(image, "task-2")
        assert h2.pod_id != non_hrw
        assert router.cold_pull_events == 1

        # Verify warm_ready preference among two cached pods
        await router.release(h1)
        await router.release(h2)
        await managers[hrw_primary].pull_images([image])
        await managers[hrw_primary].ensure_warm_pool(image, 1)
        await router.poll_all_health()
        h3 = await router.acquire(image, "task-3")
        assert h3.pod_id == hrw_primary  # had warm_ready=1!
        await router.release(h3)

    asyncio.run(_run())


# --------------------------------------------------------------------------- 6. Backpressure, Priority, Preemption, Autoscale & Failover
def test_priority_lanes_preemption_and_disabled_preemption() -> None:
    async def _run() -> None:
        m1 = ContainerManager(docker=FakeDocker(), config=DaemonConfig(max_containers=1), probe=FakeProbe())
        transport = InMemoryDaemonTransport({"pod-1": m1})
        router = FleetRouter(transport, RouterConfig(preemption_enabled=True))
        router.register_pod("pod-1", "mem://pod-1", max_containers=1)

        preempted_ids: list[str] = []
        gen_h = await router.acquire(
            "img:1",
            "gen-task",
            priority="gen",
            on_preempt=lambda h: preempted_ids.append(h.handle_id),
        )
        # Eval acquires on full fleet -> preempts gen immediately
        eval_h = await router.acquire("img:1", "eval-task", priority="eval", timeout=2.0)
        assert gen_h.preempted is True
        assert preempted_ids == [gen_h.handle_id]
        assert router.preemption_events == 1
        with pytest.raises(PreemptedError):
            await router.exec(gen_h, "echo hi")

        await router.release(eval_h)

        # Now test with preemption_enabled=False -> eval waits and times out if gen doesn't release
        router_nop = FleetRouter(transport, RouterConfig(preemption_enabled=False))
        router_nop.register_pod("pod-1", "mem://pod-1", max_containers=1)
        gen_h2 = await router_nop.acquire("img:1", "gen-2", priority="gen")
        with pytest.raises(AcquireTimeoutError):
            await router_nop.acquire("img:1", "eval-2", priority="eval", timeout=0.05)
        assert gen_h2.preempted is False
        await router_nop.release(gen_h2)

    asyncio.run(_run())


def test_autoscale_hysteresis_cooldown_and_failover_and_sandbox_lost() -> None:
    async def _run() -> None:
        clock = FakeClock(5000.0)
        m1 = ContainerManager(docker=FakeDocker(), config=DaemonConfig(max_containers=1), probe=FakeProbe())
        m2 = ContainerManager(docker=FakeDocker(), config=DaemonConfig(max_containers=2), probe=FakeProbe())
        transport = InMemoryDaemonTransport({"pod-1": m1, "pod-2": m2})

        scale_up_calls: list[int] = []
        scale_down_calls: list[list[str]] = []
        router = FleetRouter(
            transport,
            RouterConfig(
                suspect_after_failures=2,
                evict_after_failures=4,
                preemption_enabled=False,
                scale_up_queue_depth=1,
                scale_up_wait_s=0.05,
                scale_up_cooldown_s=60.0,
                scale_down_util_threshold=0.20,
                scale_down_idle_s=30.0,
                scale_down_cooldown_s=60.0,
            ),
            on_scale_up=lambda n: scale_up_calls.append(n),
            on_scale_down=lambda pids: scale_down_calls.append(pids),
            clock=clock,
        )
        router.register_pod("pod-1", "mem://pod-1", max_containers=1)

        # Fill pod-1 and trigger backpressure -> autoscale callback fires once, cooldown blocks second
        h1 = await router.acquire("img:1", "t1")
        with pytest.raises(AcquireTimeoutError):
            await router.acquire("img:1", "t2", timeout=0.06)
        assert len(scale_up_calls) == 1
        with pytest.raises(AcquireTimeoutError):
            await router.acquire("img:1", "t3", timeout=0.06)
        assert len(scale_up_calls) == 1  # cooldown held!

        # Register pod-2; kill pod-1 -> existing handle on pod-1 raises SandboxLost!
        router.register_pod("pod-2", "mem://pod-2", max_containers=2)
        transport.kill_pod("pod-1")
        with pytest.raises(SandboxLost) as exc_lost:
            await router.exec(h1, "echo hi")
        assert exc_lost.value.pod_id == "pod-1"

        # Health loop transitions pod-1: SUSPECT at k=2 failures, EVICTED at n=4
        # (exec already recorded 1 failure)
        await router.poll_pod_health("pod-1")
        assert router._pods["pod-1"].status == PodHealthStatus.SUSPECT
        await router.poll_pod_health("pod-1")
        await router.poll_pod_health("pod-1")
        assert router._pods["pod-1"].status == PodHealthStatus.EVICTED

        # New acquisition fails over cleanly to healthy pod-2
        h2 = await router.acquire("img:1", "t4")
        assert h2.pod_id == "pod-2"
        await router.release(h2)

        # Sustained idle scale-down suggestion with hysteresis
        transport.revive_pod("pod-1")
        await m1.delete_container(h1.container_id)
        router.register_pod("pod-1", "mem://pod-1", max_containers=2)
        await router.poll_all_health()
        assert scale_down_calls == []
        clock.advance(35.0)
        await router.poll_all_health()
        assert len(scale_down_calls) == 1

    asyncio.run(_run())


# --------------------------------------------------------------------------- 7. CLI & Secret Redaction tests
def test_cli_subcommands_dry_run_and_secret_redaction(tmp_path: Path) -> None:
    async def _run() -> None:
        lium = FakeLiumCLI(_sample_lium_nodes())
        transport = InMemoryDaemonTransport()
        access = FakeAccessProvider(transport)
        state_file = tmp_path / "cli_state.json"
        secret_tok = "tok-never-print-me-999"

        # 1. rank (read-only)
        buf = io.StringIO()
        rc = await run_cli_async(
            ["--json", "rank", "--top", "5"],
            lium=lium,
            access=access,
            transport=transport,
            token=secret_tok,
            stdout=buf,
        )
        assert rc == 0
        rank_out = json.loads(buf.getvalue())
        assert rank_out["candidates"][0]["node_id"] == "node-best"
        assert lium.up_calls == []

        # 2. up --dry-run MUST NOT call lium up
        buf = io.StringIO()
        rc = await run_cli_async(
            ["--state-file", str(state_file), "--json", "up", "--pods", "2", "--dry-run"],
            lium=lium,
            access=access,
            transport=transport,
            token=secret_tok,
            stdout=buf,
        )
        assert rc == 0
        assert lium.up_calls == []
        dry_out = json.loads(buf.getvalue())
        assert dry_out["dry_run"] is True and len(dry_out["planned_nodes"]) == 2

        # 3. live up + status redaction check (no token, IP, hostname, or port!)
        buf = io.StringIO()
        rc = await run_cli_async(
            ["--state-file", str(state_file), "--json", "up", "--pods", "1"],
            lium=lium,
            access=access,
            transport=transport,
            token=secret_tok,
            stdout=buf,
        )
        assert rc == 0 and len(lium.up_calls) == 1

        buf_st = io.StringIO()
        rc = await run_cli_async(
            ["--state-file", str(state_file), "status"],
            lium=lium,
            access=access,
            transport=transport,
            token=secret_tok,
            stdout=buf_st,
        )
        assert rc == 0
        status_text = buf_st.getvalue()
        assert secret_tok not in status_text
        assert "127.0.0.1" not in status_text
        assert "19999" not in status_text
        assert "sbx-swe-1" in status_text

        # Explicit redaction helper check
        redacted = redact_text(
            f"Authorization: Bearer {secret_tok} at http://10.20.30.40:8780/health",
            secrets=[secret_tok],
        )
        assert secret_tok not in redacted
        assert "10.20.30.40" not in redacted
        assert "8780" not in redacted

        # 4. down --all
        buf_dn = io.StringIO()
        rc = await run_cli_async(
            ["--state-file", str(state_file), "--json", "down", "--all"],
            lium=lium,
            access=access,
            transport=transport,
            token=secret_tok,
            stdout=buf_dn,
        )
        assert rc == 0
        assert len(json.loads(buf_dn.getvalue())["removed"]) == 1

    asyncio.run(_run())


# --------------------------------------------------------------------------- 8. Simulated E2E (~1,000 sandboxes, 3 pods, 1 killed mid-run)
def test_e2e_simulated_fleet_1000_sandboxes_with_pod_kill_and_preemption() -> None:
    """3 fake pods, 2 eval clients + 1 gen client running ~1,000 sandboxes over 8 images,
    with 1 pod killed mid-run. Asserts no crash, all eval tasks finish, gen preempted when needed.
    """
    async def _run() -> None:
        images = [f"swebench/repo{i % 4}_task{i}:v1" for i in range(8)]
        managers = {
            f"pod-{i}": ContainerManager(
                docker=FakeDocker(initial_images=images),
                config=DaemonConfig(max_containers=16, active_exec_cap=16),
                probe=FakeProbe(vcpu_count=16, free_ram_gb=200.0, total_ram_gb=256.0),
            )
            for i in range(3)
        }
        for m in managers.values():
            await m.startup(start_reaper=False)

        transport = InMemoryDaemonTransport(managers)
        router = FleetRouter(
            transport,
            RouterConfig(
                preemption_enabled=True,
                suspect_after_failures=1,
                evict_after_failures=2,
            ),
        )
        for pid in managers:
            router.register_pod(pid, f"mem://{pid}", max_containers=16, active_exec_cap=16)
        await router.poll_all_health()

        eval_client_1 = SandboxFleetClient(router)
        eval_client_2 = SandboxFleetClient(router)
        gen_client = SandboxFleetClient(router)

        eval_completed = 0
        eval_retried_on_loss = 0
        gen_completed = 0
        gen_preempted = 0
        killed_pod_flag = False

        async def _run_eval_task(client: SandboxFleetClient, idx: int) -> None:
            nonlocal eval_completed, eval_retried_on_loss, killed_pod_flag
            img = images[idx % len(images)]
            for _attempt in range(5):
                try:
                    async with client.sandbox(
                        img, f"eval-{idx}", priority="eval", timeout=15.0
                    ) as h:
                        # Kill pod-1 mid-run!
                        if idx == 200 and not killed_pod_flag:
                            killed_pod_flag = True
                            transport.kill_pod("pod-1")
                            await router.poll_pod_health("pod-1")
                            await router.poll_pod_health("pod-1")
                        await asyncio.sleep(0.001)
                        res = await client.exec(h, ["pytest", "-q"])
                        assert res.exit_code == 0
                        eval_completed += 1
                        return
                except SandboxLost:
                    eval_retried_on_loss += 1
            raise AssertionError(f"eval task {idx} failed after retries")

        async def _run_gen_task(idx: int) -> None:
            nonlocal gen_completed, gen_preempted
            img = images[idx % len(images)]
            try:
                async with gen_client.sandbox(
                    img, f"gen-{idx}", priority="gen", timeout=15.0
                ) as h:
                    await asyncio.sleep(0.005)
                    res = await gen_client.exec(h, "echo gen")
                    assert res.exit_code == 0
                    gen_completed += 1
            except (PreemptedError, SandboxLost, AcquireTimeoutError):
                gen_preempted += 1

        # Bounded concurrency workers running 800 eval tasks + 200 gen tasks = 1,000 sandboxes
        eval_sem = asyncio.Semaphore(36)
        gen_sem = asyncio.Semaphore(24)

        async def _guarded_eval(client: SandboxFleetClient, i: int) -> None:
            async with eval_sem:
                await _run_eval_task(client, i)

        async def _guarded_gen(i: int) -> None:
            async with gen_sem:
                await _run_gen_task(i)

        tasks = (
            [_guarded_gen(i) for i in range(200)]
            + [_guarded_eval(eval_client_1, i) for i in range(400)]
            + [_guarded_eval(eval_client_2, i) for i in range(400, 800)]
        )
        await asyncio.gather(*tasks)

        assert killed_pod_flag is True
        assert router._pods["pod-1"].status == PodHealthStatus.EVICTED
        assert eval_completed == 800
        assert gen_completed + gen_preempted == 200
        # Fleet saturated (48 slots -> 32 after pod-1 dies < 36+24=60 concurrent) -> gen preempted
        assert router.preemption_events > 0 and gen_preempted > 0
        # No leaked leases left behind
        assert router.status()["active_leases"] == 0

    asyncio.run(_run())


def test_router_exec_widened_429_backoff_recovers_from_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    from tsarena.envs.fleet_protocol import SandboxFleetError
    from tsarena.sandbox_fleet.transport import TransportError

    async def _run() -> None:
        sleeps: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

        m1 = ContainerManager(docker=FakeDocker(initial_images=["img/a:1"]), probe=FakeProbe())
        await m1.startup(start_reaper=False)
        transport = InMemoryDaemonTransport({"pod-1": m1})
        router = FleetRouter(transport)
        router.register_pod("pod-1", "mem://pod-1", max_containers=8, active_exec_cap=4)
        await router.poll_pod_health("pod-1")

        handle = await router.acquire("img/a:1", "task-429", priority="eval")
        calls = {"n": 0}
        orig_exec = transport.exec_container

        async def _flaky_exec(pod_id: str, endpoint: str, container_id: str, cmd: Any, **kw: Any) -> dict[str, Any]:
            calls["n"] += 1
            if calls["n"] <= 6:
                raise TransportError("exec_queue_full", status=429, reason="exec_queue_full")
            return await orig_exec(pod_id, endpoint, container_id, cmd, **kw)

        monkeypatch.setattr(transport, "exec_container", _flaky_exec)

        res = await router.exec(handle, ["echo", "ok"], timeout=30.0)
        assert res.exit_code == 0
        assert calls["n"] == 7
        assert len(sleeps) == 6
        assert all(0.0 < s <= 2.5 for s in sleeps)

        # Deadline exhaustion still raises SandboxFleetError
        async def _always_429(pod_id: str, endpoint: str, container_id: str, cmd: Any, **kw: Any) -> dict[str, Any]:
            raise TransportError("exec_queue_full", status=429, reason="exec_queue_full")

        monkeypatch.setattr(transport, "exec_container", _always_429)
        with pytest.raises(SandboxFleetError, match="exec_queue_full"):
            await router.exec(handle, ["echo", "fail"], timeout=0.0)

        await router.release(handle)

    asyncio.run(_run())
