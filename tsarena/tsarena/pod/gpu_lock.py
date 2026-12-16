"""Exclusive per-GPU flock (/tmp/tsarena-gpu-<g>.lock) and foreign compute-app preflight."""

from __future__ import annotations

import asyncio
import fcntl
import os
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, Iterable, Sequence

LOCK_DIR = Path("/tmp")
DEFAULT_GPU_WAIT_S = 600.0


def lock_path(gpu: int, lock_dir: Path = LOCK_DIR) -> Path:
    return Path(lock_dir) / f"tsarena-gpu-{int(gpu)}.lock"


def _is_descendant(pid: int, ancestor_pid: int) -> bool:
    """Return True if ``pid`` is ``ancestor_pid`` or a descendant of it (Linux /proc)."""
    cur = pid
    seen: set[int] = set()
    while cur > 1 and cur not in seen:
        if cur == ancestor_pid:
            return True
        seen.add(cur)
        try:
            stat = Path(f"/proc/{cur}/stat").read_text(encoding="utf-8", errors="replace")
            # Fields after last ')' are: state ppid ...
            rest = stat.rsplit(")", 1)[1].split()
            cur = int(rest[1])
        except Exception:
            return False
    return cur == ancestor_pid


def parse_gpu_uuids(text: str) -> dict[str, int]:
    """Parse ``nvidia-smi --query-gpu=index,uuid --format=csv,noheader`` -> {uuid: index}."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            with suppress(ValueError):
                out[parts[1]] = int(parts[0])
    return out


def parse_compute_apps(text: str, uuid_to_gpu: dict[str, int]) -> dict[int, list[dict]]:
    """Parse ``nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits``."""
    out: dict[int, list[dict]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpu = uuid_to_gpu.get(parts[0])
        if gpu is None:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        out.setdefault(gpu, []).append(
            {"pid": pid, "name": parts[2], "used_mib": parts[3]}
        )
    return out


def query_compute_apps() -> dict[int, list[dict]]:
    """Query active CUDA compute processes per GPU via nvidia-smi. Returns {} if unavailable."""
    try:
        r_gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        if r_gpu.returncode != 0:
            return {}
        uuid_to_gpu = parse_gpu_uuids(r_gpu.stdout.decode("utf-8", errors="replace"))
        if not uuid_to_gpu:
            return {}
        r_apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        if r_apps.returncode != 0:
            return {}
        return parse_compute_apps(r_apps.stdout.decode("utf-8", errors="replace"), uuid_to_gpu)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return {}


def foreign_apps_on_gpu(
    gpu: int,
    apps_by_gpu: dict[int, list[dict]],
    *,
    owner_pid: int | None = None,
    allowed_pids: Iterable[int] = (),
) -> list[dict]:
    """Filter compute apps on ``gpu`` to those not belonging to this process tree."""
    owner = os.getpid() if owner_pid is None else owner_pid
    allowed = set(allowed_pids)
    foreign = []
    for app in apps_by_gpu.get(gpu, ()):
        pid = int(app["pid"])
        if pid in allowed or _is_descendant(pid, owner):
            continue
        foreign.append(app)
    return foreign


class GpuLockPool:
    """Holds exclusive flock(/tmp/tsarena-gpu-<g>.lock) for the life of a run + runs preflight."""

    def __init__(
        self,
        *,
        wait_s: float = DEFAULT_GPU_WAIT_S,
        poll_s: float = 2.0,
        lock_dir: Path = LOCK_DIR,
        query_fn: Callable[[], dict[int, list[dict]]] = query_compute_apps,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.wait_s = max(0.0, float(wait_s))
        self.poll_s = max(0.05, float(poll_s))
        self.lock_dir = Path(lock_dir)
        self.query_fn = query_fn
        self.log_fn = log_fn
        self._fds: dict[int, int] = {}
        self._lock = asyncio.Lock()

    def _try_flock_all(self, gpus: Sequence[int]) -> tuple[bool, int | None]:
        newly: list[tuple[int, int]] = []
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        for g in sorted(set(gpus)):
            if g in self._fds:
                continue
            p = lock_path(g, self.lock_dir)
            fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                for _, old_fd in newly:
                    with suppress(OSError):
                        fcntl.flock(old_fd, fcntl.LOCK_UN)
                        os.close(old_fd)
                return False, g
            with suppress(OSError):
                os.ftruncate(fd, 0)
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            newly.append((g, fd))
        for g, fd in newly:
            self._fds[g] = fd
        return True, None

    async def acquire(self, gpus: Sequence[int], *, allowed_pids: Iterable[int] = ()) -> None:
        """Acquire exclusive flocks for ``gpus`` and verify no foreign CUDA compute apps are present."""
        target = sorted(set(int(g) for g in gpus))
        deadline = time.monotonic() + self.wait_s
        last_log = 0.0

        # 1) Exclusive flock acquisition (wait up to wait_s if another tsarena job holds the lock)
        while True:
            async with self._lock:
                ok, busy_gpu = self._try_flock_all(target)
            if ok:
                break
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError(
                    f"GPU {busy_gpu} lock {lock_path(busy_gpu, self.lock_dir)} held by another process "
                    f"after waiting {self.wait_s:.0f}s"
                )
            if self.log_fn and now - last_log >= 15.0:
                self.log_fn(
                    f"gpu preflight waiting for lock gpu={busy_gpu} "
                    f"remaining={deadline - now:.0f}s"
                )
                last_log = now
            await asyncio.sleep(min(self.poll_s, max(0.05, deadline - now)))

        # 2) Foreign nvidia-smi compute-app check
        last_log = 0.0
        while True:
            apps = await asyncio.to_thread(self.query_fn)
            foreign_map = {
                g: foreign_apps_on_gpu(g, apps, allowed_pids=allowed_pids)
                for g in target
            }
            foreign_map = {g: f for g, f in foreign_map.items() if f}
            if not foreign_map:
                return
            now = time.monotonic()
            if now >= deadline:
                detail = ", ".join(
                    f"gpu{g}=" + ";".join(f"{a['name']}(pid={a['pid']},{a['used_mib']}MiB)" for a in lst)
                    for g, lst in sorted(foreign_map.items())
                )
                raise RuntimeError(
                    f"GPU preflight failed: foreign compute process(es) still running after "
                    f"{self.wait_s:.0f}s: {detail}"
                )
            if self.log_fn and now - last_log >= 15.0:
                self.log_fn(
                    f"gpu preflight waiting for foreign compute apps gpus={sorted(foreign_map)} "
                    f"remaining={deadline - now:.0f}s detail={foreign_map}"
                )
                last_log = now
            await asyncio.sleep(min(self.poll_s, max(0.05, deadline - now)))

    def release_all(self) -> None:
        for fd in self._fds.values():
            with suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
        self._fds.clear()
