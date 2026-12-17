#!/usr/bin/env python3
"""Standalone per-pod sandbox daemon for the multi-host Lium SWE sandbox fleet.

Single-file runnable (``python -m tsarena.tsarena.sandbox_fleet.daemon`` or
``python3 daemon.py``) with zero required third-party dependencies so it can be
``scp``'d directly onto a rented Lium pod and started via ``bootstrap_pod.sh``.
Uses ``aiohttp`` when installed, falling back to a lightweight stdlib asyncio
HTTP/1.1 server otherwise.

Default container runtime is hardened ``runc`` (gVisor ``runsc`` fails inside
Lium's sysbox DinD due to nested procfs/mount restrictions, AFF-220):
    --network=none --cap-drop=ALL --security-opt=no-new-privileges
    --pids-limit=256 --memory=2g --cpus=1
Every flag is configurable and ``runtime`` is pluggable.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hmac
import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

DAEMON_VERSION = "0.1.0"
MANAGED_LABEL_KEY = "sandbox_fleet"
MANAGED_LABEL_VALUE = "1"
LEASE_LABEL_KEY = "sandbox_fleet.lease_id"
TASK_LABEL_KEY = "sandbox_fleet.task_id"
WARM_LABEL_KEY = "sandbox_fleet.warm"

log = logging.getLogger("sandbox_fleet.daemon")


# --------------------------------------------------------------------------- exceptions
class DaemonError(Exception):
    """Base error for sandbox daemon operations."""


class AdmissionDeniedError(DaemonError):
    """Raised when a container create is refused by admission control (HTTP 429)."""

    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


class ContainerNotFoundError(DaemonError):
    """Raised when a requested container ID is unknown (HTTP 404)."""


class ResourceOverrideError(DaemonError):
    """Raised when requested resource overrides exceed allowed bounds (HTTP 400)."""


class ImageNotFoundError(DaemonError):
    """Raised when a requested image is not cached and cannot be pulled (HTTP 404)."""


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class ContainerSecurityConfig:
    """Hardened container runtime flags (all configurable, runtime pluggable)."""

    runtime: str = "runc"
    network: str = "none"
    cap_drop: tuple[str, ...] = ("ALL",)
    security_opts: tuple[str, ...] = ("no-new-privileges",)
    pids_limit: int = 256
    memory_mb: int = 2048
    cpus: float = 1.0
    max_pids_limit: int = 512
    max_memory_mb: int = 4096
    max_cpus: float = 2.0
    readonly_rootfs: bool = False
    extra_flags: tuple[str, ...] = ()

    def resolve_resources(
        self, overrides: Mapping[str, Any] | None = None
    ) -> tuple[int, float, int]:
        """Validate optional resource overrides against configured upper bounds."""
        memory_mb = self.memory_mb
        cpus = self.cpus
        pids_limit = self.pids_limit
        if overrides:
            if "memory_mb" in overrides and overrides["memory_mb"] is not None:
                memory_mb = int(overrides["memory_mb"])
                if memory_mb <= 0 or memory_mb > self.max_memory_mb:
                    raise ResourceOverrideError(
                        f"memory_mb={memory_mb} outside (0, {self.max_memory_mb}]"
                    )
            if "cpus" in overrides and overrides["cpus"] is not None:
                cpus = float(overrides["cpus"])
                if cpus <= 0 or cpus > self.max_cpus:
                    raise ResourceOverrideError(
                        f"cpus={cpus} outside (0, {self.max_cpus}]"
                    )
            if "pids_limit" in overrides and overrides["pids_limit"] is not None:
                pids_limit = int(overrides["pids_limit"])
                if pids_limit <= 0 or pids_limit > self.max_pids_limit:
                    raise ResourceOverrideError(
                        f"pids_limit={pids_limit} outside (0, {self.max_pids_limit}]"
                    )
        return memory_mb, cpus, pids_limit


@dataclass
class DaemonConfig:
    """Configuration for a single pod sandbox daemon."""

    host: str = "127.0.0.1"
    port: int = 8780
    max_containers: int = 1024
    ram_headroom_gb: float = 16.0
    ram_headroom_frac: float = 0.10
    disk_floor_gb: float = 10.0
    active_exec_vcpu_ratio: float = 0.90
    active_exec_cap: int | None = None
    max_exec_queue_depth: int | None = None
    auto_pull_on_create: bool = False
    lease_ttl_s: float = 300.0
    reap_interval_s: float = 15.0
    pull_concurrency: int = 4
    default_exec_timeout_s: float = 60.0
    max_output_bytes: int = 1_048_576
    disk_path: str = "/"
    image_gc_disk_threshold_gb: float = 30.0
    warm_pool_per_image: dict[str, int] = field(default_factory=dict)
    security: ContainerSecurityConfig = field(default_factory=ContainerSecurityConfig)


# --------------------------------------------------------------------------- system probe
@dataclass(frozen=True)
class HostMetrics:
    total_ram_gb: float
    free_ram_gb: float
    load_avg: tuple[float, float, float]
    vcpu_count: int
    disk_free_gb: float


class SystemProbe(Protocol):
    def sample(self, disk_path: str = "/") -> HostMetrics: ...


class DefaultSystemProbe:
    """Reads host RAM (/proc/meminfo), load avg, vCPU count, and disk free."""

    def sample(self, disk_path: str = "/") -> HostMetrics:
        total_kb = 0
        avail_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
        except OSError:
            total_kb = 64 * 1024 * 1024
            avail_kb = 32 * 1024 * 1024

        try:
            load = os.getloadavg()
        except OSError:
            load = (0.0, 0.0, 0.0)

        vcpus = max(1, os.cpu_count() or 1)
        try:
            usage = shutil.disk_usage(disk_path)
            disk_free_gb = usage.free / (1024**3)
        except OSError:
            disk_free_gb = 100.0

        return HostMetrics(
            total_ram_gb=total_kb / (1024**2),
            free_ram_gb=avail_kb / (1024**2),
            load_avg=(float(load[0]), float(load[1]), float(load[2])),
            vcpu_count=vcpus,
            disk_free_gb=float(disk_free_gb),
        )


# --------------------------------------------------------------------------- Docker CLI adapter
@dataclass(frozen=True)
class SubprocessOutput:
    stdout: str
    stderr: str
    exit_code: int
    duration_s: float
    timed_out: bool = False
    truncated: bool = False


class DockerAdapter(Protocol):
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
    ) -> str: ...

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
    ) -> SubprocessOutput: ...

    async def remove_container(self, container_id: str, *, force: bool = True) -> None: ...

    async def pull_image(self, image: str, *, timeout: float = 600.0) -> None: ...

    async def remove_image(self, image: str) -> None: ...

    async def list_images(self) -> list[str]: ...

    async def list_managed_containers(self, *, label: str = "sandbox_fleet=1") -> list[str]: ...


def _format_memory_flag(memory_mb: int) -> str:
    if memory_mb % 1024 == 0:
        return f"{memory_mb // 1024}g"
    return f"{memory_mb}m"


def _truncate_bytes(data: bytes, max_bytes: int) -> tuple[str, bool]:
    if max_bytes > 0 and len(data) > max_bytes:
        return data[:max_bytes].decode("utf-8", errors="replace"), True
    return data.decode("utf-8", errors="replace"), False


def build_docker_run_argv(
    docker_bin: str,
    image: str,
    *,
    name: str,
    labels: Mapping[str, str],
    security: ContainerSecurityConfig,
    memory_mb: int,
    cpus: float,
    pids_limit: int,
) -> list[str]:
    """Build hardened ``docker run -d`` argv list (no shell)."""
    argv = [docker_bin, "run", "-d", "--name", name]
    if security.runtime:
        argv.extend(["--runtime", security.runtime])
    if security.network:
        argv.append(f"--network={security.network}")
    for cap in security.cap_drop:
        argv.append(f"--cap-drop={cap}")
    for opt in security.security_opts:
        argv.append(f"--security-opt={opt}")
    argv.append(f"--pids-limit={pids_limit}")
    argv.append(f"--memory={_format_memory_flag(memory_mb)}")
    cpus_str = str(int(cpus)) if float(cpus).is_integer() else f"{cpus:g}"
    argv.append(f"--cpus={cpus_str}")
    if security.readonly_rootfs:
        argv.append("--read-only")
    for flag in security.extra_flags:
        argv.append(flag)
    for k, v in sorted(labels.items()):
        argv.extend(["--label", f"{k}={v}"])
    # Override any image ENTRYPOINT (e.g. duckdb) so idle containers stay alive (G6)
    argv.extend(["--entrypoint", "sleep"])
    argv.append(image)
    argv.append("infinity")
    return argv


def build_docker_exec_argv(
    docker_bin: str,
    container_id: str,
    cmd: Sequence[str] | str,
    *,
    env: Mapping[str, str] | None = None,
    workdir: str | None = None,
    has_stdin: bool = False,
) -> list[str]:
    """Build ``docker exec`` argv list (never uses host shell=True)."""
    argv = [docker_bin, "exec"]
    if has_stdin:
        argv.append("-i")
    if workdir:
        argv.extend(["-w", workdir])
    if env:
        for k, v in sorted(env.items()):
            argv.extend(["-e", f"{k}={v}"])
    argv.append(container_id)
    if isinstance(cmd, str):
        argv.extend(["/bin/sh", "-c", cmd])
    else:
        argv.extend(str(part) for part in cmd)
    return argv


class DockerCLI:
    """Async subprocess adapter for Docker CLI (strictly argv lists, no shell=True)."""

    def __init__(self, docker_bin: str = "docker") -> None:
        self.docker_bin = docker_bin

    async def _run_argv(
        self,
        argv: Sequence[str],
        *,
        stdin: str | None = None,
        timeout: float | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> SubprocessOutput:
        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdin_bytes = stdin.encode("utf-8") if stdin is not None else None
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes), timeout=timeout
            )
            exit_code = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            except asyncio.TimeoutError:
                stdout_b, stderr_b = b"", b""
            exit_code = -1

        duration_s = time.monotonic() - t0
        stdout_s, t_out = _truncate_bytes(stdout_b, max_output_bytes)
        stderr_s, t_err = _truncate_bytes(stderr_b, max_output_bytes)
        return SubprocessOutput(
            stdout=stdout_s,
            stderr=stderr_s,
            exit_code=exit_code,
            duration_s=duration_s,
            timed_out=timed_out,
            truncated=t_out or t_err,
        )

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
        argv = build_docker_run_argv(
            self.docker_bin,
            image,
            name=name,
            labels=labels,
            security=security,
            memory_mb=memory_mb,
            cpus=cpus,
            pids_limit=pids_limit,
        )
        res = await self._run_argv(argv, timeout=120.0)
        if res.timed_out or res.exit_code != 0:
            raise DaemonError(f"docker run failed (rc={res.exit_code}): {res.stderr.strip()}")
        cid = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else name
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
        argv = build_docker_exec_argv(
            self.docker_bin,
            container_id,
            cmd,
            env=env,
            workdir=workdir,
            has_stdin=stdin is not None,
        )
        return await self._run_argv(
            argv,
            stdin=stdin,
            timeout=timeout,
            max_output_bytes=max_output_bytes,
        )

    async def remove_container(self, container_id: str, *, force: bool = True) -> None:
        argv = [self.docker_bin, "rm"]
        if force:
            argv.append("-f")
        argv.append(container_id)
        await self._run_argv(argv, timeout=30.0)

    async def pull_image(self, image: str, *, timeout: float = 600.0) -> None:
        res = await self._run_argv([self.docker_bin, "pull", image], timeout=timeout)
        if res.timed_out or res.exit_code != 0:
            raise DaemonError(f"docker pull {image} failed: {res.stderr.strip()}")

    async def remove_image(self, image: str) -> None:
        res = await self._run_argv([self.docker_bin, "rmi", image], timeout=60.0)
        if res.timed_out or res.exit_code != 0:
            raise DaemonError(f"docker rmi {image} failed: {res.stderr.strip()}")

    async def list_images(self) -> list[str]:
        res = await self._run_argv(
            [self.docker_bin, "images", "--format", "{{.Repository}}:{{.Tag}}"],
            timeout=30.0,
        )
        if res.exit_code != 0:
            return []
        images = [
            line.strip()
            for line in res.stdout.splitlines()
            if line.strip() and "<none>" not in line
        ]
        return sorted(set(images))

    async def list_managed_containers(self, *, label: str = "sandbox_fleet=1") -> list[str]:
        res = await self._run_argv(
            [self.docker_bin, "ps", "-aq", "--filter", f"label={label}"],
            timeout=30.0,
        )
        if res.exit_code != 0:
            return []
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]


# --------------------------------------------------------------------------- ContainerManager
@dataclass
class ContainerRecord:
    container_id: str
    image: str
    task_id: str
    lease_id: str
    labels: dict[str, str]
    created_at: float
    last_heartbeat: float
    memory_mb: int
    cpus: float
    pids_limit: int
    active_execs: int = 0
    is_warm: bool = False
    warm_deadline: float | None = None


class ContainerManager:
    """Core async container lifecycle manager (plain Python, testable without HTTP)."""

    def __init__(
        self,
        docker: DockerAdapter,
        config: DaemonConfig | None = None,
        probe: SystemProbe | None = None,
        clock: Any = None,
    ) -> None:
        self.docker = docker
        self.config = config or DaemonConfig()
        self.probe = probe or DefaultSystemProbe()
        self._clock = clock or time.monotonic

        metrics = self.probe.sample(self.config.disk_path)
        self._exec_cap = (
            int(self.config.active_exec_cap)
            if self.config.active_exec_cap is not None
            else max(1, int(metrics.vcpu_count * self.config.active_exec_vcpu_ratio))
        )
        self._max_exec_queue_depth = (
            int(self.config.max_exec_queue_depth)
            if self.config.max_exec_queue_depth is not None
            else max(64, self._exec_cap * 8)
        )
        self._exec_sem = asyncio.Semaphore(self._exec_cap)
        self._pull_sem = asyncio.Semaphore(max(1, self.config.pull_concurrency))

        self._containers: dict[str, ContainerRecord] = {}
        self._warm_pool: dict[str, list[ContainerRecord]] = {}
        self._warm_locks: dict[str, asyncio.Lock] = {}
        self._cached_images: set[str] = set()
        self._required_now: set[str] = set()
        self._required_next: set[str] = set()
        self._inflight_pulls: dict[str, asyncio.Task[dict[str, Any]]] = {}

        self._draining: bool = False
        self._active_execs: int = 0
        self._exec_queue_depth: int = 0
        self._drain_event = asyncio.Event()
        self._drain_event.set()
        self._reaper_task: asyncio.Task[None] | None = None

    @property
    def draining(self) -> bool:
        return self._draining

    @property
    def active_exec_cap(self) -> int:
        return self._exec_cap

    async def startup(self, *, start_reaper: bool = True) -> dict[str, Any]:
        """Reap leftovers from a previous daemon, refresh cached images, warm pool, start reaper."""
        reaped = await self.reap_startup_orphans()
        await self.refresh_cached_images()
        warmed = 0
        for image, count in self.config.warm_pool_per_image.items():
            if count > 0:
                warmed += await self.ensure_warm_pool(image, count)
        if start_reaper and self._reaper_task is None:
            self._reaper_task = asyncio.create_task(self._reaper_loop())
        return {"reaped_orphans": len(reaped), "warmed": warmed}

    async def shutdown(self) -> None:
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            try:
                await self._reaper_task
            except asyncio.CancelledError:
                pass
            self._reaper_task = None

    async def refresh_cached_images(self) -> list[str]:
        imgs = await self.docker.list_images()
        self._cached_images.update(imgs)
        return sorted(self._cached_images)

    def _total_live_and_warm(self) -> int:
        warm_count = sum(len(v) for v in self._warm_pool.values())
        return len(self._containers) + warm_count

    def _check_admission(self, *, allow_warm_handoff: bool = False) -> None:
        if self._draining:
            raise AdmissionDeniedError("draining")
        metrics = self.probe.sample(self.config.disk_path)
        live_count = len(self._containers) if allow_warm_handoff else self._total_live_and_warm()
        if live_count >= self.config.max_containers:
            raise AdmissionDeniedError(
                "max_containers_reached",
                {"live": live_count, "max_containers": self.config.max_containers},
            )
        ram_floor = max(
            self.config.ram_headroom_gb,
            metrics.total_ram_gb * self.config.ram_headroom_frac,
        )
        if metrics.free_ram_gb < ram_floor:
            raise AdmissionDeniedError(
                "ram_headroom_low",
                {"free_ram_gb": round(metrics.free_ram_gb, 3), "ram_floor_gb": round(ram_floor, 3)},
            )
        if metrics.disk_free_gb < self.config.disk_floor_gb:
            raise AdmissionDeniedError(
                "disk_floor_low",
                {
                    "disk_free_gb": round(metrics.disk_free_gb, 3),
                    "disk_floor_gb": self.config.disk_floor_gb,
                },
            )

    def _image_in_use(self, image: str) -> bool:
        if any(c.image == image for c in self._containers.values()):
            return True
        if self._warm_pool.get(image):
            return True
        return False

    def image_inventory(self) -> dict[str, list[str]]:
        """Classify cached/tracked images into required_now, required_next, evictable."""
        evictable = sorted(
            img
            for img in self._cached_images
            if img not in self._required_now
            and img not in self._required_next
            and not self._image_in_use(img)
        )
        return {
            "required_now": sorted(self._required_now),
            "required_next": sorted(self._required_next),
            "evictable": evictable,
        }

    def health(self) -> dict[str, Any]:
        metrics = self.probe.sample(self.config.disk_path)
        live = len(self._containers)
        busy = sum(1 for c in self._containers.values() if c.active_execs > 0)
        idle = max(0, live - busy)
        warm_by_image = {
            img: len(pool) for img, pool in sorted(self._warm_pool.items()) if pool
        }
        warm = sum(warm_by_image.values())
        return {
            "version": DAEMON_VERSION,
            "free_ram_gb": round(metrics.free_ram_gb, 3),
            "total_ram_gb": round(metrics.total_ram_gb, 3),
            "load_avg": list(metrics.load_avg),
            "vcpu_count": metrics.vcpu_count,
            "disk_free_gb": round(metrics.disk_free_gb, 3),
            "live_containers": live,
            "idle_containers": idle,
            "warm_containers": warm,
            "warm_containers_by_image": warm_by_image,
            "active_execs": self._active_execs,
            "active_exec_cap": self._exec_cap,
            "exec_queue_depth": self._exec_queue_depth,
            "max_containers": self.config.max_containers,
            "cached_images": sorted(self._cached_images),
            "image_classes": self.image_inventory(),
            "draining": self._draining,
        }

    async def _pull_one(self, image: str) -> dict[str, Any]:
        if image in self._cached_images:
            return {"image": image, "ok": True, "cached": True, "error": None, "duration_s": 0.0}
        t0 = self._clock()
        async with self._pull_sem:
            if image in self._cached_images:
                return {"image": image, "ok": True, "cached": True, "error": None, "duration_s": 0.0}
            try:
                await self.docker.pull_image(image)
                self._cached_images.add(image)
                return {
                    "image": image,
                    "ok": True,
                    "cached": False,
                    "error": None,
                    "duration_s": round(self._clock() - t0, 4),
                }
            except Exception as exc:
                return {
                    "image": image,
                    "ok": False,
                    "cached": False,
                    "error": str(exc),
                    "duration_s": round(self._clock() - t0, 4),
                }

    async def pull_images(
        self, images: Sequence[str], *, concurrency: int | None = None
    ) -> dict[str, dict[str, Any]]:
        """Pull images in parallel, deduplicating any in-flight pulls for the same image."""
        unique = list(dict.fromkeys(images))
        if concurrency is not None and concurrency > 0 and concurrency != self.config.pull_concurrency:
            self._pull_sem = asyncio.Semaphore(concurrency)

        tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        for img in unique:
            existing = self._inflight_pulls.get(img)
            if existing is not None and not existing.done():
                tasks[img] = existing
            else:
                task = asyncio.create_task(self._pull_one(img))
                self._inflight_pulls[img] = task
                tasks[img] = task

        results: dict[str, dict[str, Any]] = {}
        gathered = await asyncio.gather(*tasks.values(), return_exceptions=True)
        for img, res in zip(tasks.keys(), gathered):
            if self._inflight_pulls.get(img) is tasks[img]:
                self._inflight_pulls.pop(img, None)
            if isinstance(res, Exception):
                results[img] = {
                    "image": img,
                    "ok": False,
                    "cached": False,
                    "error": str(res),
                    "duration_s": 0.0,
                }
            else:
                results[img] = res
        return results

    async def gc_evictable_images(self, *, force: bool = False) -> list[str]:
        """Remove evictable images (not in required_now/required_next and not in use)."""
        metrics = self.probe.sample(self.config.disk_path)
        if not force and metrics.disk_free_gb >= self.config.image_gc_disk_threshold_gb:
            return []
        evictable = self.image_inventory()["evictable"]
        removed: list[str] = []
        for img in evictable:
            if self._image_in_use(img):
                continue
            try:
                await self.docker.remove_image(img)
                self._cached_images.discard(img)
                removed.append(img)
            except Exception as exc:
                log.warning("failed to GC image %s: %s", img, exc)
        return removed

    async def set_image_manifest(
        self,
        required_now: Sequence[str],
        required_next: Sequence[str],
        *,
        pre_pull_now: bool = True,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> dict[str, Any]:
        """Update pod's required_now/required_next sets, pull missing required_now & required_next, and GC if low disk."""
        self._required_now = set(required_now)
        self._required_next = set(required_next)

        evicted: list[str] = []
        if gc_if_low_disk:
            evicted = await self.gc_evictable_images(force=False)

        missing_now = [img for img in sorted(self._required_now) if img not in self._cached_images]
        missing_next = [
            img
            for img in sorted(self._required_next)
            if img not in self._cached_images and img not in self._required_now
        ]
        delta: list[str] = []
        if pre_pull_now:
            delta.extend(missing_now)
        if pre_pull_next:
            delta.extend(missing_next)

        pull_results: dict[str, dict[str, Any]] = {}
        if delta:
            pull_results = await self.pull_images(delta)

        return {
            "image_classes": self.image_inventory(),
            "delta_pulled": delta,
            "pull_results": pull_results,
            "evicted_images": evicted,
        }

    async def commit_image_manifest(
        self, *, gc: bool = True, force: bool = False
    ) -> dict[str, Any]:
        """Promote required_next -> required_now and optionally GC retired evictable images.

        Safety guard (G19): committing an empty ``required_next`` set is a no-op
        unless ``force=True`` is explicitly passed, preventing accidental eviction
        of all unused images on a pod.
        """
        if not self._required_next and not force:
            return {
                "image_classes": self.image_inventory(),
                "evicted_images": [],
                "skipped_empty_next": True,
            }
        self._required_now = set(self._required_next)
        self._required_next = set()
        evicted = await self.gc_evictable_images(force=True) if gc else []
        return {
            "image_classes": self.image_inventory(),
            "evicted_images": evicted,
        }

    async def ensure_warm_pool(
        self, image: str, count: int, *, deadline: float | None = None
    ) -> int:
        """Pre-create up to ``count`` idle single-use warm containers for ``image``."""
        target = max(0, int(count))
        lock = self._warm_locks.setdefault(image, asyncio.Lock())
        async with lock:
            pool = self._warm_pool.setdefault(image, [])
            warm_deadline: float | None = None
            if deadline is not None:
                if deadline > 1_000_000_000.0:
                    warm_deadline = self._clock() + max(0.0, deadline - time.time())
                else:
                    warm_deadline = self._clock() + max(0.0, float(deadline))

            # Trim surplus warm containers immediately if demand shrank
            while len(pool) > target:
                rec = pool.pop()
                try:
                    await self.docker.remove_container(rec.container_id, force=True)
                except Exception:
                    pass
            if not pool and target <= 0:
                self._warm_pool.pop(image, None)
                return 0

            # Update deadline on existing warm containers for this image
            if warm_deadline is not None:
                for rec in pool:
                    rec.warm_deadline = warm_deadline

            to_create = max(0, target - len(pool))
            created = 0
            for _ in range(to_create):
                try:
                    self._check_admission(allow_warm_handoff=False)
                except AdmissionDeniedError:
                    break
                now = self._clock()
                lease_id = f"warm-{uuid.uuid4().hex[:12]}"
                name = f"sbx-{lease_id}"
                labels = {
                    MANAGED_LABEL_KEY: MANAGED_LABEL_VALUE,
                    LEASE_LABEL_KEY: lease_id,
                    WARM_LABEL_KEY: "1",
                }
                mem, cpus, pids = self.config.security.resolve_resources(None)
                cid = await self.docker.create_and_start(
                    image,
                    name=name,
                    labels=labels,
                    security=self.config.security,
                    memory_mb=mem,
                    cpus=cpus,
                    pids_limit=pids,
                )
                self._cached_images.add(image)
                if deadline is not None:
                    if deadline > 1_000_000_000.0:
                        warm_deadline = self._clock() + max(0.0, deadline - time.time())
                    else:
                        warm_deadline = self._clock() + max(0.0, float(deadline))
                # Always re-fetch live list from _warm_pool so we never append to a detached list
                self._warm_pool.setdefault(image, []).append(
                    ContainerRecord(
                        container_id=cid,
                        image=image,
                        task_id="",
                        lease_id=lease_id,
                        labels=labels,
                        created_at=now,
                        last_heartbeat=now,
                        memory_mb=mem,
                        cpus=cpus,
                        pids_limit=pids,
                        is_warm=True,
                        warm_deadline=warm_deadline,
                    )
                )
                created += 1
            return created

    async def schedule_warm(
        self, demand: Mapping[str, int], *, deadline: float | None = None
    ) -> dict[str, Any]:
        """Schedule-aware lookahead warm pre-creation for ``{image: count}`` with deadline."""
        created_by_image: dict[str, int] = {}
        ready_by_image: dict[str, int] = {}
        for image, count in demand.items():
            created = await self.ensure_warm_pool(image, int(count), deadline=deadline)
            created_by_image[image] = created
            ready_by_image[image] = len(self._warm_pool.get(image, ()))
        return {
            "created": created_by_image,
            "warm_ready": ready_by_image,
        }

    async def create_container(
        self,
        image: str,
        *,
        task_id: str = "",
        labels: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create (or hand out from warm pool) a hardened container with lease tracking."""
        mem, cpus, pids = self.config.security.resolve_resources(resources)
        default_resources = (
            mem == self.config.security.memory_mb
            and cpus == self.config.security.cpus
            and pids == self.config.security.pids_limit
        )

        # Fast path: hand out a pre-warmed container if available & default resources match
        warm_list = self._warm_pool.get(image)
        if warm_list and default_resources and not labels:
            self._check_admission(allow_warm_handoff=True)
            rec = warm_list.pop(0)
            now = self._clock()
            rec.is_warm = False
            rec.task_id = task_id
            rec.lease_id = f"lease-{uuid.uuid4().hex[:12]}"
            rec.last_heartbeat = now
            self._containers[rec.container_id] = rec
            self._drain_event.clear()
            return {
                "container_id": rec.container_id,
                "image": rec.image,
                "task_id": rec.task_id,
                "lease_id": rec.lease_id,
                "warm_hit": True,
            }

        self._check_admission(allow_warm_handoff=False)
        lease_id = f"lease-{uuid.uuid4().hex[:12]}"
        name = f"sbx-{lease_id}"
        merged_labels: dict[str, str] = dict(labels or {})
        merged_labels[MANAGED_LABEL_KEY] = MANAGED_LABEL_VALUE
        merged_labels[LEASE_LABEL_KEY] = lease_id
        if task_id:
            merged_labels[TASK_LABEL_KEY] = task_id

        if image not in self._cached_images and self.config.auto_pull_on_create:
            pull_res = await self.pull_images([image])
            info = pull_res.get(image) or {}
            if not info.get("ok"):
                raise ImageNotFoundError(f"failed to pull missing image {image}: {info.get('error')}")

        try:
            cid = await self.docker.create_and_start(
                image,
                name=name,
                labels=merged_labels,
                security=self.config.security,
                memory_mb=mem,
                cpus=cpus,
                pids_limit=pids,
            )
        except DaemonError as exc:
            msg = str(exc).lower()
            if "no such image" in msg or "unable to find image" in msg or "not found" in msg:
                raise ImageNotFoundError(str(exc)) from exc
            raise
        now = self._clock()
        self._cached_images.add(image)
        self._containers[cid] = ContainerRecord(
            container_id=cid,
            image=image,
            task_id=task_id,
            lease_id=lease_id,
            labels=merged_labels,
            created_at=now,
            last_heartbeat=now,
            memory_mb=mem,
            cpus=cpus,
            pids_limit=pids,
            is_warm=False,
        )
        self._drain_event.clear()
        return {
            "container_id": cid,
            "image": image,
            "task_id": task_id,
            "lease_id": lease_id,
            "warm_hit": False,
        }

    async def exec_container(
        self,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int | None = None,
    ) -> dict[str, Any]:
        rec = self._containers.get(container_id)
        if rec is None:
            raise ContainerNotFoundError(f"unknown container: {container_id}")

        effective_timeout = (
            float(timeout) if timeout is not None else self.config.default_exec_timeout_s
        )
        effective_max_bytes = (
            int(max_output_bytes)
            if max_output_bytes is not None
            else self.config.max_output_bytes
        )

        if self._exec_queue_depth >= self._max_exec_queue_depth:
            raise AdmissionDeniedError(
                "exec_queue_full",
                {
                    "exec_queue_depth": self._exec_queue_depth,
                    "max_exec_queue_depth": self._max_exec_queue_depth,
                },
            )

        self._exec_queue_depth += 1
        dequeued = False
        try:
            async with self._exec_sem:
                self._exec_queue_depth = max(0, self._exec_queue_depth - 1)
                dequeued = True
                if container_id not in self._containers:
                    raise ContainerNotFoundError(f"container removed while queued: {container_id}")
                rec.last_heartbeat = self._clock()
                rec.active_execs += 1
                self._active_execs += 1
                try:
                    out = await self.docker.exec_in_container(
                        container_id,
                        cmd,
                        timeout=effective_timeout,
                        env=env,
                        workdir=workdir,
                        stdin=stdin,
                        max_output_bytes=effective_max_bytes,
                    )
                finally:
                    rec.active_execs = max(0, rec.active_execs - 1)
                    self._active_execs = max(0, self._active_execs - 1)
                    rec.last_heartbeat = self._clock()
        finally:
            if not dequeued:
                self._exec_queue_depth = max(0, self._exec_queue_depth - 1)

        return {
            "stdout": out.stdout,
            "stderr": out.stderr,
            "exit_code": out.exit_code,
            "duration_s": round(out.duration_s, 4),
            "timed_out": out.timed_out,
            "truncated": out.truncated,
        }

    def heartbeat_container(self, container_id: str) -> dict[str, Any]:
        rec = self._containers.get(container_id)
        if rec is None:
            raise ContainerNotFoundError(f"unknown container: {container_id}")
        rec.last_heartbeat = self._clock()
        return {"container_id": container_id, "lease_id": rec.lease_id, "ok": True}

    async def delete_container(self, container_id: str) -> dict[str, Any]:
        rec = self._containers.pop(container_id, None)
        if rec is None:
            raise ContainerNotFoundError(f"unknown container: {container_id}")
        try:
            await self.docker.remove_container(container_id, force=True)
        finally:
            if not self._containers:
                self._drain_event.set()
        return {"container_id": container_id, "deleted": True}

    async def drain(self, *, wait: bool = False, timeout: float = 60.0) -> dict[str, Any]:
        """Stop accepting new creates; remove warm pool; optionally wait for live containers."""
        self._draining = True
        # Clean up idle warm-pool containers immediately
        warm_removed = 0
        for pool in list(self._warm_pool.values()):
            while pool:
                rec = pool.pop()
                try:
                    await self.docker.remove_container(rec.container_id, force=True)
                except Exception:
                    pass
                warm_removed += 1
        self._warm_pool.clear()

        if not self._containers:
            self._drain_event.set()
        elif wait:
            try:
                await asyncio.wait_for(self._drain_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

        return {
            "draining": True,
            "live_containers": len(self._containers),
            "warm_removed": warm_removed,
            "drained": len(self._containers) == 0,
        }

    async def reap_startup_orphans(self) -> list[str]:
        """Remove any leftover sandbox_fleet=1 containers from a previous daemon."""
        ids = await self.docker.list_managed_containers(
            label=f"{MANAGED_LABEL_KEY}={MANAGED_LABEL_VALUE}"
        )
        reaped: list[str] = []
        for cid in ids:
            if cid not in self._containers:
                try:
                    await self.docker.remove_container(cid, force=True)
                    reaped.append(cid)
                except Exception:
                    log.warning("failed to reap startup orphan %s", cid)
        return reaped

    async def reap_expired_leases(self, *, now: float | None = None) -> list[str]:
        """Remove live containers whose lease heartbeat has expired."""
        t_now = self._clock() if now is None else now
        expired = [
            cid
            for cid, rec in list(self._containers.items())
            if rec.active_execs == 0 and (t_now - rec.last_heartbeat) > self.config.lease_ttl_s
        ]
        reaped: list[str] = []
        for cid in expired:
            self._containers.pop(cid, None)
            try:
                await self.docker.remove_container(cid, force=True)
                reaped.append(cid)
            except Exception:
                log.warning("failed to reap expired container %s", cid)
        if not self._containers:
            self._drain_event.set()
        # Also clean up expired surplus warm containers whose deadline passed
        for img in list(self._warm_pool.keys()):
            pool = self._warm_pool[img]
            kept: list[ContainerRecord] = []
            for rec in pool:
                if rec.warm_deadline is not None and t_now >= rec.warm_deadline:
                    try:
                        await self.docker.remove_container(rec.container_id, force=True)
                        reaped.append(rec.container_id)
                    except Exception:
                        log.warning("failed to reap expired warm container %s", rec.container_id)
                else:
                    kept.append(rec)
            if kept:
                self._warm_pool[img] = kept
            else:
                self._warm_pool.pop(img, None)
        return reaped

    async def _reaper_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.reap_interval_s)
            try:
                await self.reap_expired_leases()
            except Exception:
                log.exception("error in lease reaper loop")


# --------------------------------------------------------------------------- HTTP dispatcher
class DaemonHTTPDispatcher:
    """Framework-agnostic HTTP/JSON dispatcher with constant-time Bearer token auth."""

    def __init__(self, manager: ContainerManager, token: str) -> None:
        if not token:
            raise ValueError("daemon requires a non-empty auth token")
        self.manager = manager
        self._token = token

    def _check_auth(self, headers: Mapping[str, str]) -> bool:
        auth = ""
        for k, v in headers.items():
            if k.lower() == "authorization":
                auth = v
                break
        if not auth.startswith("Bearer "):
            return False
        presented = auth[7:].strip()
        return hmac.compare_digest(presented.encode("utf-8"), self._token.encode("utf-8"))

    async def handle(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        if not self._check_auth(headers):
            return 401, {"error": "unauthorized"}

        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        method_u = method.upper()

        payload: dict[str, Any] = {}
        if body_bytes:
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
                if not isinstance(parsed, dict):
                    return 400, {"error": "json_object_required"}
                payload = parsed
            except (UnicodeDecodeError, json.JSONDecodeError):
                return 400, {"error": "invalid_json"}

        try:
            if method_u == "GET" and clean_path == "/health":
                return 200, self.manager.health()

            if method_u == "POST" and clean_path == "/images/pull":
                images = payload.get("images")
                if not isinstance(images, list) or not all(isinstance(x, str) for x in images):
                    return 400, {"error": "images_list_required"}
                conc = payload.get("concurrency")
                res = await self.manager.pull_images(
                    images, concurrency=int(conc) if conc is not None else None
                )
                return 200, {"results": res}

            if method_u == "POST" and clean_path == "/images/manifest":
                req_now = payload.get("required_now", [])
                req_next = payload.get("required_next", [])
                if not isinstance(req_now, list) or not isinstance(req_next, list):
                    return 400, {"error": "required_now_and_required_next_lists_required"}
                res = await self.manager.set_image_manifest(
                    req_now,
                    req_next,
                    pre_pull_now=bool(payload.get("pre_pull_now", True)),
                    pre_pull_next=bool(payload.get("pre_pull_next", True)),
                    gc_if_low_disk=bool(payload.get("gc_if_low_disk", True)),
                )
                return 200, res

            if method_u == "POST" and clean_path == "/images/commit":
                res = await self.manager.commit_image_manifest(
                    gc=bool(payload.get("gc", True)),
                    force=bool(payload.get("force", False)),
                )
                return 200, res

            if method_u == "POST" and clean_path == "/warm":
                deadline = payload.get("deadline")
                if isinstance(payload.get("demand"), dict):
                    demand = {str(k): int(v) for k, v in payload["demand"].items()}
                else:
                    demand = {
                        str(k): int(v)
                        for k, v in payload.items()
                        if k != "deadline" and isinstance(v, (int, float))
                    }
                if not demand:
                    return 400, {"error": "warm_demand_required"}
                res = await self.manager.schedule_warm(
                    demand,
                    deadline=float(deadline) if deadline is not None else None,
                )
                return 200, res

            if method_u == "POST" and clean_path == "/containers/create":
                image = payload.get("image")
                if not isinstance(image, str) or not image:
                    return 400, {"error": "image_required"}
                res = await self.manager.create_container(
                    image,
                    task_id=str(payload.get("task_id", "")),
                    labels=payload.get("labels"),
                    resources=payload.get("resources"),
                )
                return 200, res

            if method_u == "POST" and clean_path == "/drain":
                res = await self.manager.drain(
                    wait=bool(payload.get("wait", False)),
                    timeout=float(payload.get("timeout", 60.0)),
                )
                return 200, res

            parts = [p for p in clean_path.split("/") if p]
            if len(parts) == 3 and parts[0] == "containers" and parts[2] == "exec" and method_u == "POST":
                cid = parts[1]
                cmd = payload.get("cmd")
                if cmd is None or (not isinstance(cmd, (str, list))):
                    return 400, {"error": "cmd_required"}
                res = await self.manager.exec_container(
                    cid,
                    cmd,
                    timeout=payload.get("timeout"),
                    env=payload.get("env"),
                    workdir=payload.get("workdir"),
                    stdin=payload.get("stdin"),
                    max_output_bytes=payload.get("max_output_bytes"),
                )
                return 200, res

            if len(parts) == 3 and parts[0] == "containers" and parts[2] == "heartbeat" and method_u == "POST":
                cid = parts[1]
                return 200, self.manager.heartbeat_container(cid)

            if len(parts) == 2 and parts[0] == "containers" and method_u == "DELETE":
                cid = parts[1]
                return 200, await self.manager.delete_container(cid)

            return 404, {"error": "not_found"}

        except AdmissionDeniedError as exc:
            return 429, {"error": "admission_denied", "reason": exc.reason, "details": exc.details}
        except ImageNotFoundError as exc:
            return 404, {"error": "image_not_found", "reason": "image_not_found", "detail": str(exc)}
        except ContainerNotFoundError as exc:
            return 404, {"error": "container_not_found", "detail": str(exc)}
        except ResourceOverrideError as exc:
            return 400, {"error": "invalid_resources", "detail": str(exc)}
        except DaemonError as exc:
            return 500, {"error": "daemon_error", "detail": str(exc)}


# --------------------------------------------------------------------------- aiohttp & stdlib HTTP servers
def create_aiohttp_app(manager: ContainerManager, token: str) -> Any:
    """Build an aiohttp.web.Application backed by ``DaemonHTTPDispatcher``."""
    from aiohttp import web  # type: ignore[import-not-found]

    dispatcher = DaemonHTTPDispatcher(manager, token)

    async def _handle(request: Any) -> Any:
        body = await request.read()
        status, data = await dispatcher.handle(
            request.method, request.path, request.headers, body
        )
        return web.json_response(data, status=status)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", _handle)
    return app


class StdlibAsyncHTTPServer:
    """Minimal asyncio HTTP/1.1 JSON server used when aiohttp is not installed."""

    def __init__(self, dispatcher: DaemonHTTPDispatcher, host: str, port: int) -> None:
        self.dispatcher = dispatcher
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> int:
        self._server = await asyncio.start_server(
            self._handle_client,
            self.host,
            self.port,
            backlog=512,
            limit=4 * 1024 * 1024,
        )
        sock = self._server.sockets[0]
        return int(sock.getsockname()[1])

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ", 2)
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=30.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("latin-1").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip()] = v.strip()
            content_length = int(headers.get("Content-Length", headers.get("content-length", "0")) or "0")
            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=60.0) if content_length > 0 else b""
            status, data = await self.dispatcher.handle(method, path, headers, body)
            raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
            reason = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found", 429: "Too Many Requests", 500: "Internal Server Error"}.get(status, "OK")
            resp = (
                f"HTTP/1.1 {status} {reason}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(raw)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("latin-1") + raw
            writer.write(resp)
            await writer.drain()
        except Exception as exc:
            try:
                raw = json.dumps({"error": "internal_server_error", "detail": type(exc).__name__}).encode("utf-8")
                resp = (
                    f"HTTP/1.1 500 Internal Server Error\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(raw)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("latin-1") + raw
                writer.write(resp)
                await writer.drain()
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# --------------------------------------------------------------------------- token loading & CLI
def load_token(token_file: str | None = None, env_var: str = "SANDBOX_FLEET_TOKEN") -> str:
    """Load auth token from file path or env var; never logs the token."""
    if token_file:
        text = Path(token_file).read_text(encoding="utf-8").strip()
        if text:
            return text
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    raise ValueError(f"missing auth token: set {env_var} or pass --token-file")


async def run_daemon(config: DaemonConfig, token: str) -> None:
    docker = DockerCLI()
    manager = ContainerManager(docker=docker, config=config)
    await manager.startup(start_reaper=True)
    try:
        try:
            from aiohttp import web  # type: ignore[import-not-found]

            app = create_aiohttp_app(manager, token)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, host=config.host, port=config.port)
            await site.start()
            log.info("sandbox daemon (aiohttp) listening on port %d", config.port)
            await asyncio.Event().wait()
        except ImportError:
            dispatcher = DaemonHTTPDispatcher(manager, token)
            server = StdlibAsyncHTTPServer(dispatcher, config.host, config.port)
            bound_port = await server.start()
            log.info("sandbox daemon (stdlib) listening on port %d", bound_port)
            await server.serve_forever()
    finally:
        await manager.shutdown()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-pod SWE sandbox daemon (AFF-221)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--token-file", default=None)
    p.add_argument("--runtime", default="runc")
    p.add_argument("--max-containers", type=int, default=1024)
    p.add_argument("--ram-headroom-gb", type=float, default=16.0)
    p.add_argument("--disk-floor-gb", type=float, default=10.0)
    p.add_argument("--active-exec-cap", type=int, default=None)
    p.add_argument("--lease-ttl", type=float, default=300.0)
    p.add_argument("--pull-concurrency", type=int, default=4)
    p.add_argument("--memory-mb", type=int, default=2048)
    p.add_argument("--cpus", type=float, default=1.0)
    p.add_argument("--pids-limit", type=int, default=256)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    token = load_token(args.token_file)
    sec = ContainerSecurityConfig(
        runtime=args.runtime,
        memory_mb=args.memory_mb,
        cpus=args.cpus,
        pids_limit=args.pids_limit,
    )
    cfg = DaemonConfig(
        host=args.host,
        port=args.port,
        max_containers=args.max_containers,
        ram_headroom_gb=args.ram_headroom_gb,
        disk_floor_gb=args.disk_floor_gb,
        active_exec_cap=args.active_exec_cap,
        lease_ttl_s=args.lease_ttl,
        pull_concurrency=args.pull_concurrency,
        security=sec,
    )
    try:
        asyncio.run(run_daemon(cfg, token))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
