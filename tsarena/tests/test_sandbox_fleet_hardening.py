"""Hardening & burst-concurrency tests for tsarena.sandbox_fleet (AFF-228: G6, G7, G16, G18, G19, G20)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from tsarena.sandbox_fleet.daemon import (
    AdmissionDeniedError,
    ContainerManager,
    ContainerSecurityConfig,
    DaemonConfig,
    DaemonError,
    DaemonHTTPDispatcher,
    HostMetrics,
    ImageNotFoundError,
    StdlibAsyncHTTPServer,
    SubprocessOutput,
    build_docker_run_argv,
)
from tsarena.sandbox_fleet.manifest import apply_manifest, commit_manifest, schedule_lookahead_warm
from tsarena.sandbox_fleet.router import FleetRouter, RouterConfig, SandboxFleetError
from tsarena.sandbox_fleet.transport import InMemoryDaemonTransport, StdlibHTTPTransport


class _FakeProbe:
    def __init__(self, *, free_ram_gb: float = 200.0, disk_free_gb: float = 150.0, vcpu_count: int = 32) -> None:
        self.free_ram_gb = free_ram_gb
        self.disk_free_gb = disk_free_gb
        self.vcpu_count = vcpu_count

    def sample(self, disk_path: str = "/") -> HostMetrics:
        return HostMetrics(
            total_ram_gb=256.0,
            free_ram_gb=self.free_ram_gb,
            load_avg=(0.5, 0.5, 0.5),
            vcpu_count=self.vcpu_count,
            disk_free_gb=self.disk_free_gb,
        )


class _FakeDocker:
    def __init__(
        self,
        *,
        initial_images: Sequence[str] = (),
        fail_missing_image: bool = False,
        fail_pull_images: Sequence[str] = (),
        create_delay_s: float = 0.0,
        exec_delay_s: float = 0.0,
    ) -> None:
        self.images: set[str] = set(initial_images)
        self.fail_missing_image = fail_missing_image
        self.fail_pull_images: set[str] = set(fail_pull_images)
        self.create_delay_s = create_delay_s
        self.exec_delay_s = exec_delay_s
        self.containers: dict[str, str] = {}
        self.pull_calls: list[str] = []
        self.remove_image_calls: list[str] = []
        self._seq = 0
        self.active_execs = 0
        self.max_observed_execs = 0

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
        if self.create_delay_s > 0:
            await asyncio.sleep(self.create_delay_s)
        if self.fail_missing_image and image not in self.images:
            raise DaemonError(f"Unable to find image '{image}' locally: no such image")
        self._seq += 1
        cid = f"cid-{self._seq:04d}"
        self.containers[cid] = image
        self.images.add(image)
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
        self.active_execs += 1
        if self.active_execs > self.max_observed_execs:
            self.max_observed_execs = self.active_execs
        try:
            if self.exec_delay_s > 0:
                await asyncio.sleep(self.exec_delay_s)
            cmd_s = cmd if isinstance(cmd, str) else " ".join(cmd)
            return SubprocessOutput(stdout=f"OK:{cmd_s}", stderr="", exit_code=0, duration_s=self.exec_delay_s)
        finally:
            self.active_execs -= 1

    async def remove_container(self, container_id: str, *, force: bool = True) -> None:
        self.containers.pop(container_id, None)

    async def pull_image(self, image: str, *, timeout: float = 600.0) -> None:
        self.pull_calls.append(image)
        if image in self.fail_pull_images:
            raise DaemonError(f"pull access denied for {image}")
        self.images.add(image)

    async def remove_image(self, image: str) -> None:
        self.remove_image_calls.append(image)
        self.images.discard(image)

    async def list_images(self) -> list[str]:
        return sorted(self.images)

    async def list_managed_containers(self, *, label: str = "sandbox_fleet=1") -> list[str]:
        return list(self.containers.keys())


# --------------------------------------------------------------------------- G6: ENTRYPOINT override
def test_g6_docker_run_overrides_entrypoint_for_idle_containers() -> None:
    """Images with custom ENTRYPOINT (e.g. duckdb) stay alive via --entrypoint sleep ... infinity."""
    argv = build_docker_run_argv(
        "docker",
        "duckdb/duckdb:latest",
        name="sbx-duckdb-1",
        labels={"sandbox_fleet": "1"},
        security=ContainerSecurityConfig(),
        memory_mb=2048,
        cpus=1.0,
        pids_limit=256,
    )
    assert "--entrypoint" in argv
    ep_idx = argv.index("--entrypoint")
    assert argv[ep_idx + 1] == "sleep"
    img_idx = argv.index("duckdb/duckdb:latest")
    assert ep_idx < img_idx, "--entrypoint must precede the image name"
    assert argv[img_idx + 1 :] == ["infinity"]


# --------------------------------------------------------------------------- G7: Playwright Python Dockerfile spec
def test_g7_playwright_python_dockerfile_and_readme_spec() -> None:
    """Validate self-contained Playwright Python Dockerfile + README for --network=none + --no-sandbox."""
    img_dir = Path(__file__).resolve().parents[1] / "tsarena" / "sandbox_fleet" / "images" / "playwright-python"
    dockerfile = img_dir / "Dockerfile"
    readme = img_dir / "README.md"
    assert dockerfile.exists(), f"missing {dockerfile}"
    assert readme.exists(), f"missing {readme}"

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM " in df_text
    assert "playwright" in df_text
    assert "playwright install chromium" in df_text
    assert "--no-sandbox" in df_text
    assert "sleep" in df_text

    rm_text = readme.read_text(encoding="utf-8")
    assert "--network=none" in rm_text
    assert "--no-sandbox" in rm_text


# --------------------------------------------------------------------------- G16: SandboxHandle.warm_hit + warm_ready accounting
def test_g16_sandbox_handle_warm_hit_and_concurrent_warm_accounting() -> None:
    """SandboxHandle exposes warm_hit: bool, and concurrent schedule_warm never corrupts warm_ready."""

    async def _run() -> None:
        docker = _FakeDocker(initial_images=["ubuntu:24.04"], create_delay_s=0.01)
        mgr = ContainerManager(docker=docker, probe=_FakeProbe())
        await mgr.startup(start_reaper=False)

        # Two concurrent schedule_warm(4) calls must serialize cleanly and yield warm_ready == 4
        r1, r2 = await asyncio.gather(
            mgr.schedule_warm({"ubuntu:24.04": 4}, deadline=60.0),
            mgr.schedule_warm({"ubuntu:24.04": 4}, deadline=60.0),
        )
        total_created = r1["created"]["ubuntu:24.04"] + r2["created"]["ubuntu:24.04"]
        assert total_created == 4
        assert mgr.health()["warm_containers_by_image"] == {"ubuntu:24.04": 4}

        # Wire router + InMemoryDaemonTransport and verify SandboxHandle.warm_hit
        transport = InMemoryDaemonTransport({"pod-1": mgr})
        router = FleetRouter(transport, config=RouterConfig(health_interval_s=999.0))
        router.register_pod("pod-1", "http://192.0.2.10:8780", cached_images={"ubuntu:24.04"})
        await router.poll_pod_health("pod-1")

        # First 4 acquires should be warm hits (warm_hit=True)
        handles = [await router.acquire("ubuntu:24.04", f"t-{i}") for i in range(4)]
        assert all(h.warm_hit is True for h in handles)
        assert mgr.health()["warm_containers_by_image"] == {}

        # 5th acquire is a cold create (warm_hit=False)
        h5 = await router.acquire("ubuntu:24.04", "t-5")
        assert h5.warm_hit is False

        for h in handles + [h5]:
            await router.release(h)

    asyncio.run(_run())


# --------------------------------------------------------------------------- G18: set_image_manifest pulls required_now + fast-fail on missing image
def test_g18_set_image_manifest_pulls_required_now_and_missing_image_fails_fast() -> None:
    """Cold pod given required_now pulls it immediately; truly missing image fails fast instead of waiting acquire timeout."""

    async def _run() -> None:
        # 1. Cold pod with empty cache receives required_now=["img/a:1"], required_next=["img/b:1"]
        docker = _FakeDocker(initial_images=[])
        mgr = ContainerManager(docker=docker, probe=_FakeProbe())
        await mgr.startup(start_reaper=False)

        res = await mgr.set_image_manifest(
            required_now=["img/a:1"],
            required_next=["img/b:1"],
            pre_pull_next=True,
        )
        assert sorted(res["delta_pulled"]) == ["img/a:1", "img/b:1"]
        assert "img/a:1" in docker.images
        assert "img/b:1" in docker.images

        # 2. Missing image that cannot be found fails fast (well under 10s acquire timeout)
        docker_strict = _FakeDocker(initial_images=["img/ok:1"], fail_missing_image=True)
        mgr_strict = ContainerManager(docker=docker_strict, probe=_FakeProbe())
        await mgr_strict.startup(start_reaper=False)
        transport = InMemoryDaemonTransport({"pod-strict": mgr_strict})
        router = FleetRouter(transport, config=RouterConfig(health_interval_s=999.0))
        router.register_pod("pod-strict", "http://192.0.2.11:8780", cached_images={"img/ok:1"})

        t0 = time.monotonic()
        with pytest.raises(SandboxFleetError, match="image_not_found"):
            await router.acquire("img/nonexistent:999", "t-missing", timeout=10.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"expected fast fail, took {elapsed:.2f}s"

    asyncio.run(_run())


# --------------------------------------------------------------------------- G19: commit_manifest(gc=True) empty next guard
def test_g19_commit_manifest_empty_next_does_not_evict_unless_forced() -> None:
    """commit_manifest(gc=True) with empty required_next must NOT evict unused images unless force=True."""

    async def _run() -> None:
        docker = _FakeDocker(initial_images=["img/a:1", "img/b:1"])
        mgr = ContainerManager(docker=docker, probe=_FakeProbe())
        await mgr.startup(start_reaper=False)

        await mgr.set_image_manifest(required_now=["img/a:1"], required_next=[], pre_pull_next=False)

        # Safe default (force=False): must NOT wipe required_now or evict images
        res_safe = await mgr.commit_image_manifest(gc=True)
        assert res_safe.get("skipped_empty_next") is True
        assert res_safe["evicted_images"] == []
        assert "img/a:1" in docker.images
        assert "img/b:1" in docker.images
        assert mgr.image_inventory()["required_now"] == ["img/a:1"]

        # Explicit force=True: commits empty next set and GCs unused images
        res_forced = await mgr.commit_image_manifest(gc=True, force=True)
        assert sorted(res_forced["evicted_images"]) == ["img/a:1", "img/b:1"]
        assert docker.images == set()

    asyncio.run(_run())


# --------------------------------------------------------------------------- G20 & Burst concurrency: 40-way & 100-way parallel exec + explicit 429 backpressure
def test_burst_concurrency_40_and_100_way_stdlib_http_daemon() -> None:
    """40-way and 100-way parallel exec bursts over StdlibAsyncHTTPServer + StdlibHTTPTransport all succeed cleanly."""

    async def _run() -> None:
        token = "test-burst-token-123456"
        docker = _FakeDocker(initial_images=["ubuntu:24.04"], exec_delay_s=0.015)
        cfg = DaemonConfig(
            host="127.0.0.1",
            port=0,
            active_exec_cap=16,
            max_exec_queue_depth=256,
        )
        mgr = ContainerManager(docker=docker, config=cfg, probe=_FakeProbe())
        await mgr.startup(start_reaper=False)
        dispatcher = DaemonHTTPDispatcher(mgr, token)
        server = StdlibAsyncHTTPServer(dispatcher, "127.0.0.1", 0)
        port = await server.start()
        endpoint = f"http://127.0.0.1:{port}"
        transport = StdlibHTTPTransport(token, timeout_s=30.0, max_workers=64, max_retries=2, base_backoff_s=0.02)

        try:
            router = FleetRouter(transport, config=RouterConfig(health_interval_s=999.0))
            router.register_pod("pod-local", endpoint, cached_images={"ubuntu:24.04"}, active_exec_cap=16)

            handle = await router.acquire("ubuntu:24.04", "burst-task")

            # 40-way parallel exec burst
            res40 = await asyncio.gather(
                *(router.exec(handle, f"echo burst40-{i}") for i in range(40))
            )
            assert len(res40) == 40
            assert all(r.exit_code == 0 and f"burst40-{i}" in r.stdout for i, r in enumerate(res40))

            # 100-way parallel exec burst
            res100 = await asyncio.gather(
                *(router.exec(handle, f"echo burst100-{i}") for i in range(100))
            )
            assert len(res100) == 100
            assert all(r.exit_code == 0 and f"burst100-{i}" in r.stdout for i, r in enumerate(res100))
            # Bounded concurrency respected on the daemon
            assert docker.max_observed_execs <= 16

            await router.release(handle)
        finally:
            await transport.close()
            await server.close()

    asyncio.run(_run())


def test_burst_backpressure_explicit_429_when_exec_queue_full() -> None:
    """When exec queue exceeds max_exec_queue_depth, daemon returns explicit HTTP 429 (never silent collapse)."""

    async def _run() -> None:
        docker = _FakeDocker(initial_images=["ubuntu:24.04"], exec_delay_s=0.1)
        cfg = DaemonConfig(active_exec_cap=2, max_exec_queue_depth=3)
        mgr = ContainerManager(docker=docker, config=cfg, probe=_FakeProbe())
        await mgr.startup(start_reaper=False)
        c = await mgr.create_container("ubuntu:24.04", task_id="bp-1")
        cid = c["container_id"]

        # Launch 20 concurrent execs when cap=2 + max_queue=3 -> excess must raise explicit AdmissionDeniedError(exec_queue_full)
        outcomes = await asyncio.gather(
            *(mgr.exec_container(cid, f"echo {i}") for i in range(20)),
            return_exceptions=True,
        )
        ok_count = sum(1 for o in outcomes if isinstance(o, dict) and o.get("exit_code") == 0)
        busy_count = sum(
            1 for o in outcomes if isinstance(o, AdmissionDeniedError) and o.reason == "exec_queue_full"
        )
        other_errors = [
            o for o in outcomes
            if not (isinstance(o, dict) and o.get("exit_code") == 0)
            and not (isinstance(o, AdmissionDeniedError) and o.reason == "exec_queue_full")
        ]
        assert ok_count >= 2
        assert busy_count >= 1
        assert other_errors == []
        # Queue depth returns cleanly to 0 after burst drains
        assert mgr.health()["exec_queue_depth"] == 0
        assert mgr.health()["active_execs"] == 0

    asyncio.run(_run())
