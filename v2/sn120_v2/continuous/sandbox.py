"""The sandbox for one seat's training process (``jail``, ``docker``; ``none`` for tests only).

``plan`` is a pure function of its inputs: the argv, environment, mounts,
devices and limits of one run. Unit tests assert it directly. ``launch``
turns a plan into a running process and a handle that the timed trainer
polls and kills. Nothing of the validator's environment is passed on: the
child environment is built from ``ENV_ALLOWLIST`` only.

Runtime faults (a cgroup that cannot be created, a mount that fails before
the miner's code starts, a docker daemon error, a pin mismatch) raise
``InfraError`` or are reported by ``Handle.setup_failed``: they are never
charged to the miner.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from ..errors import ConfigError, InfraError

# In-sandbox locations of the contract.
MODEL, IN, OUT, TMP, RUN, LIB = "/model", "/in", "/out", "/tmp", "/run/affine", "/opt/affine/lib"
ENV_ALLOWLIST = ("PATH", "HOME", "TMPDIR", "AFFINE_SEED", "AFFINE_IN", "AFFINE_OUT", "AFFINE_MODEL",
                 "AFFINE_DEADLINE_FILE", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                 "HF_DATASETS_OFFLINE", "PYTHONHASHSEED", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                 "OMP_NUM_THREADS", "TRITON_CACHE_DIR")
# Host paths that must never be visible in a sandbox, whatever the configuration says.
FORBIDDEN_NAMES = ("docker.sock", "secrets", ".bittensor", ".ssh", ".aws", ".config", "wallets", ".netrc", ".git-credentials")
SETUP_FAILED = 121  # jail: exit code of a setup failure before exec (also reported on the status pipe)
DOCKER_RUNTIME_CODES = (125, 126, 127)
SYSTEM_RO = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/ld.so.conf",
             "/etc/ld.so.conf.d", "/etc/alternatives")


@dataclasses.dataclass(frozen=True)
class Mount:
    source: str
    target: str
    read_only: bool = True
    kind: str = "bind"  # bind | tmpfs | proc | dev
    size: int = 0


@dataclasses.dataclass(frozen=True)
class Spec:
    """Everything one run needs. Host paths are absolute."""
    backend: str
    name: str  # unique per run: container / cgroup name
    gpu: int
    seed: int
    argv: tuple[str, ...]  # arguments after the pinned python
    cwd: str  # inside the sandbox
    model_dir: str
    in_dir: str
    out_dir: str
    run_dir: str
    tmp_dir: str  # backend none only: a host directory for /tmp
    root_dir: str  # jail: an empty host directory for the new root
    lib_dir: str  # host directory holding the sn120_v2 package (read-only, for the recipe entry)
    python: str  # pinned interpreter (jail/none: host path; docker: inside the image)
    python_roots: tuple[str, ...]  # jail: interpreter + venv trees bound read-only
    cpus: int
    mem_bytes: int
    disk_bytes: int
    pids: int
    uid: int = 65534
    image: str = ""
    cgroup_parent: str = "/sys/fs/cgroup/affine-seats"
    docker_bin: str = "docker"
    forbidden: tuple[str, ...] = ()  # host directories that must not be visible (state dir, secrets dir)
    extra_devices: tuple[str, ...] = ()  # tests only


@dataclasses.dataclass(frozen=True)
class Plan:
    backend: str
    argv: tuple[str, ...]
    env: dict
    mounts: tuple[Mount, ...]
    devices: tuple[str, ...]
    limits: dict
    network: str
    cgroup: str
    uid: int
    cwd: str
    root: str = ""  # jail: the host directory that becomes the new root (a tmpfs is mounted on it)
    exec_argv: tuple[str, ...] = ()  # jail: what pid 2 executes inside the new root

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)


def sandbox_env(spec: Spec) -> dict:
    """The complete child environment: fixed values only, nothing copied from the validator."""
    inside = spec.backend != "none"
    paths = (MODEL, IN, OUT, TMP, RUN) if inside else (spec.model_dir, spec.in_dir, spec.out_dir, spec.tmp_dir, spec.run_dir)
    model, in_dir, out, tmp, run = paths
    python_bin = str(Path(spec.python).parent) if spec.backend != "docker" else "/usr/local/bin"
    env = {
        "PATH": f"{python_bin}:/usr/local/bin:/usr/bin:/bin",
        "HOME": tmp, "TMPDIR": tmp,
        "AFFINE_SEED": str(int(spec.seed)),
        "AFFINE_IN": in_dir, "AFFINE_OUT": out, "AFFINE_MODEL": model,
        "AFFINE_DEADLINE_FILE": f"{run}/deadline",
        # In jail/docker the one visible GPU is index 0; without isolation (tests) it is the host index.
        "CUDA_VISIBLE_DEVICES": "0" if inside else str(spec.gpu),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": LIB if inside else spec.lib_dir,
        "OMP_NUM_THREADS": str(spec.cpus),
        "TRITON_CACHE_DIR": f"{tmp}/triton",
    }
    assert set(env) <= set(ENV_ALLOWLIST)
    return env


def _check_sources(spec: Spec, mounts: Sequence[Mount]) -> None:
    allowed_under = {os.path.realpath(p) for p in (spec.in_dir, spec.out_dir, spec.run_dir, spec.model_dir, spec.lib_dir)}
    for mount in mounts:
        if mount.kind != "bind":
            continue
        source = os.path.realpath(mount.source)
        parts = Path(source).parts
        if any(name in parts for name in FORBIDDEN_NAMES):
            raise ConfigError(f"sandbox mount source {mount.source} is a forbidden path")
        for bad in spec.forbidden:
            bad = os.path.realpath(bad)
            inside = source == bad or source.startswith(bad.rstrip("/") + "/")
            if inside and source not in allowed_under:
                raise ConfigError(f"sandbox mount source {mount.source} is inside a forbidden directory")
        if source in ("/", "/root", "/home", "/etc", "/var", "/proc", "/sys", "/dev", "/run"):
            raise ConfigError(f"sandbox mount source {mount.source} exposes the host")


def gpu_devices(gpu: int) -> tuple[str, ...]:
    return (f"/dev/nvidia{gpu}", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")


def plan(spec: Spec) -> Plan:
    """Pure: the run of ``spec`` as argv, environment, mounts, devices and limits."""
    env = sandbox_env(spec)
    limits = {"cpus": spec.cpus, "mem_bytes": spec.mem_bytes, "swap_bytes": 0, "pids": spec.pids,
              "disk_bytes": spec.disk_bytes, "tmp_bytes": spec.disk_bytes}
    devices = gpu_devices(spec.gpu) + ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random") + tuple(spec.extra_devices)
    core = (Mount(spec.model_dir, MODEL), Mount(spec.in_dir, IN), Mount(spec.out_dir, OUT, read_only=False),
            Mount(spec.run_dir, RUN), Mount(spec.lib_dir, LIB))
    if spec.backend == "none":
        argv = (spec.python, "-s", *spec.argv)
        return Plan("none", argv, env, (), (), limits, "host", "", os.getuid(), spec.cwd)
    if spec.backend == "docker":
        if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", spec.image):
            raise ConfigError("docker needs a pinned image@sha256 reference")
        mounts = core + (Mount("", TMP, read_only=False, kind="tmpfs", size=spec.disk_bytes),)
        _check_sources(spec, mounts)
        argv = [spec.docker_bin, "run", "--rm", "--name", spec.name, "--network", "none",
                "--gpus", f"device={spec.gpu}", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--user", f"{spec.uid}:{spec.uid}",
                "--pids-limit", str(spec.pids), "--memory", str(spec.mem_bytes), "--memory-swap", str(spec.mem_bytes),
                "--cpus", str(spec.cpus), "--ipc", "private", "--init",
                "--tmpfs", f"{TMP}:rw,nosuid,nodev,size={spec.disk_bytes},mode=1777"]
        for mount in core:
            argv += ["-v", f"{mount.source}:{mount.target}:{'ro' if mount.read_only else 'rw'}"]
        # Values are passed by name only: docker reads them from its own environment (set to this allowlist).
        for key in sorted(env):
            argv += ["-e", key]
        argv += ["-w", spec.cwd, spec.image, spec.python, "-s", *spec.argv]
        return Plan("docker", tuple(argv), env, mounts, gpu_devices(spec.gpu), limits, "none", "", spec.uid, spec.cwd)
    if spec.backend != "jail":
        raise ConfigError(f"unknown sandbox backend {spec.backend}")
    system = tuple(Mount(path, path) for path in SYSTEM_RO if os.path.lexists(path))
    roots = tuple(Mount(path, path) for path in dict.fromkeys(os.path.realpath(p) for p in spec.python_roots))
    mounts = (system + roots + core
              + (Mount("", TMP, read_only=False, kind="tmpfs", size=spec.disk_bytes),
                 Mount("", "/proc", kind="proc"), Mount("", "/sys", kind="sysfs"), Mount("", "/dev", kind="dev")))
    _check_sources(spec, mounts)
    cgroup = f"{spec.cgroup_parent.rstrip('/')}/{spec.name}"
    argv = (sys.executable, "-s", "-m", "sn120_v2.continuous.jail")  # trusted setup; the plan goes on stdin
    return Plan("jail", argv, env, mounts, devices, limits, "none", cgroup, spec.uid, spec.cwd,
                root=spec.root_dir, exec_argv=(spec.python, "-s", *spec.argv))


# ---------------------------------------------------------------- running

class LogSink:
    """Head and tail of a byte stream, at most ``cap`` bytes in total; notes how much was cut."""

    def __init__(self, path: Path, cap: int):
        self.path, self.cap = Path(path), cap
        self.head_cap = cap // 2
        self.tail_cap = cap - self.head_cap
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "wb")
        self.head = 0
        self.tail = bytearray()
        self.total = 0

    def write(self, data: bytes) -> None:
        self.total += len(data)
        if self.head < self.head_cap:
            take = data[: self.head_cap - self.head]
            self.handle.write(take)
            self.head += len(take)
            data = data[len(take):]
        if data:
            self.tail += data
            if len(self.tail) > self.tail_cap:
                del self.tail[: len(self.tail) - self.tail_cap]

    def close(self) -> dict:
        if self.handle.closed:
            return self.facts()
        cut = self.total - self.head - len(self.tail)
        if cut > 0:
            self.handle.write(f"\n[... {cut} bytes truncated by the validator ...]\n".encode())
        self.handle.write(bytes(self.tail))
        self.handle.close()
        return self.facts()

    def facts(self) -> dict:
        return {"log_bytes": self.total, "log_truncated": self.total > self.cap}


class Handle:
    """One running sandbox. ``poll`` returns the exit status or None."""

    def __init__(self, proc: subprocess.Popen, plan: Plan, sink: LogSink | None, status_fd: int | None = None,
                 cgroup: str = "", docker_bin: str = "docker", name: str = ""):
        self.proc, self.plan, self.sink, self.cgroup = proc, plan, sink, cgroup
        self.docker_bin, self.name = docker_bin, name
        self.status = b""
        self._threads = []
        if proc.stdout is not None:
            self._threads.append(threading.Thread(target=self._pump, daemon=True))
        if status_fd is not None:
            self._threads.append(threading.Thread(target=self._status, args=(status_fd,), daemon=True))
        for thread in self._threads:
            thread.start()

    @property
    def pid(self) -> int:
        return self.proc.pid

    def _pump(self) -> None:
        for chunk in iter(lambda: self.proc.stdout.read1(65536), b""):
            if self.sink is not None:
                self.sink.write(chunk)

    def _status(self, fd: int) -> None:
        with os.fdopen(fd, "rb") as handle:
            self.status = handle.read(4096)

    def poll(self) -> int | None:
        return self.proc.poll()

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None

    def setup_failed(self, code: int | None) -> bool:
        """Did the sandbox runtime fail before the entrypoint ran? Only validator-owned signals count."""
        if self.plan.backend == "jail":
            # The setup writes b"E" just before exec and b"F..." on failure; the miner never holds this pipe.
            return not self.status.startswith(b"E") or b"F" in self.status
        if self.plan.backend == "docker":
            return code in DOCKER_RUNTIME_CODES
        return False

    def oom_kills(self) -> int:
        if not self.cgroup:
            return 0
        try:
            for line in Path(self.cgroup, "memory.events").read_text().splitlines():
                key, _, value = line.partition(" ")
                if key == "oom_kill":
                    return int(value)
        except (OSError, ValueError):
            return 0
        return 0

    def signal_all(self, sig: int) -> None:
        if self.plan.backend == "docker" and self.name:
            subprocess.run([self.docker_bin, "kill", "--signal", signal.Signals(sig).name, self.name],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False)
        if self.cgroup and sig == signal.SIGKILL:
            try:
                Path(self.cgroup, "cgroup.kill").write_text("1")
            except OSError:
                pass
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def kill(self, grace_s: float) -> int | None:
        """SIGTERM to the whole group, ``grace_s``, then SIGKILL and the cgroup / container."""
        if self.poll() is None:
            self.signal_all(signal.SIGTERM)
            if self.wait(grace_s) is None:
                self.signal_all(signal.SIGKILL)
                self.wait(30)
        # Anything left in the cgroup (a process that left the group) is killed too.
        if self.cgroup:
            self.signal_all(signal.SIGKILL)
        return self.poll()

    def finish(self) -> dict:
        for thread in self._threads:
            thread.join(timeout=10)
        facts = self.sink.close() if self.sink is not None else {}
        if self.cgroup:
            for _ in range(50):
                try:
                    os.rmdir(self.cgroup)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.1)
        return facts


def _cgroup(plan: Plan) -> None:
    """Create the seat cgroup with its limits. Any failure is ours (``InfraError``)."""
    path = Path(plan.cgroup)
    try:
        for parent in (path.parent.parent, path.parent):
            controls = parent / "cgroup.subtree_control"
            if parent != path.parent.parent:
                parent.mkdir(exist_ok=True)
            enabled = set(controls.read_text().split()) if controls.exists() else set()
            missing = [name for name in ("cpu", "memory", "pids") if name not in enabled]
            if missing:
                controls.write_text(" ".join(f"+{name}" for name in missing))
        path.mkdir()
        limits = plan.limits
        (path / "cpu.max").write_text(f"{int(limits['cpus']) * 100000} 100000")
        (path / "memory.max").write_text(str(int(limits["mem_bytes"])))
        (path / "memory.swap.max").write_text("0")
        (path / "pids.max").write_text(str(int(limits["pids"])))
    except OSError as exc:
        raise InfraError(f"the seat cgroup could not be created ({type(exc).__name__})") from exc


def launch(plan: Plan, sink: LogSink | None) -> Handle:
    """Start one planned run. A runtime that cannot start raises ``InfraError``."""
    common = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        if plan.backend == "none":
            proc = subprocess.Popen(list(plan.argv), env=dict(plan.env), cwd=plan.cwd, **common)
            return Handle(proc, plan, sink)
        if plan.backend == "docker":
            # docker reads the -e names from its own environment: exactly the allowlisted values, plus its own PATH.
            env = dict(plan.env)
            proc = subprocess.Popen(list(plan.argv), env=env, **common)
            return Handle(proc, plan, sink, docker_bin=plan.argv[0], name=plan.argv[plan.argv.index("--name") + 1])
        _cgroup(plan)
        read, write = os.pipe()
        os.set_inheritable(write, True)
        env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
               "AFFINE_JAIL_STATUS_FD": str(write), "AFFINE_JAIL_PLAN": plan.to_json()}
        proc = subprocess.Popen(list(plan.argv), env=env, pass_fds=(write,), **common)
        os.close(write)
        return Handle(proc, plan, sink, status_fd=read, cgroup=plan.cgroup)
    except OSError as exc:
        raise InfraError(f"the {plan.backend} sandbox did not start ({type(exc).__name__})") from exc


# ---------------------------------------------------------------- pins and probes

Runner = Callable[..., subprocess.CompletedProcess]


def _run(argv, timeout, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env, check=False)


def verify_pins(config, params, *, gpu: int, image_digest: str, run: Runner = _run,
                installed: Callable[[], str] | None = None, code: Callable[[], str] | None = None,
                torch_version: Callable[[], str] | None = None) -> dict:
    """Check the pinned runtime before a run. Any mismatch is ``InfraError`` (never a miner fail). Returns the pins to journal."""
    pins = {"backend": config.sandbox_backend}
    if config.sandbox_backend == "docker":
        result = run([shutil.which("docker") or "docker", "image", "inspect", "--format", "{{json .RepoDigests}}", config.pinned_image], 60)
        repo, digest = config.pinned_image.split("@", 1)
        try:
            known = json.loads(result.stdout or "null") or []
        except ValueError:
            known = []
        if result.returncode != 0 or not any(str(item).endswith("@" + digest) for item in known):
            raise InfraError("the pinned sandbox image is not present with its digest")
        pins["image"] = config.pinned_image
    else:
        from ..gpu.plan import code_digest, install_digest
        actual_install = (installed or install_digest)()
        allowed = (config.pinned_install_digest,) if config.pinned_install_digest else tuple(params.recipe.image_digests) or (image_digest,)
        if actual_install not in allowed:
            raise InfraError("the sandbox python install differs from its pin")
        actual_code = (code or code_digest)()
        wanted_code = config.pinned_code_digest or params.recipe.code_digest
        if wanted_code and actual_code != wanted_code:
            raise InfraError("the training code differs from its pin")
        pins.update(install_digest=actual_install, code_digest=actual_code)
        try:
            from importlib import metadata
            version = (torch_version or (lambda: metadata.version("torch")))()
        except Exception:
            version = ""
        if config.pinned_torch and version != config.pinned_torch:
            raise InfraError("the sandbox torch version differs from its pin")
        pins["torch"] = version
    driver = ""
    if config.pinned_cuda_driver or config.sandbox_backend != "none":
        try:
            result = run(["nvidia-smi", "-i", str(gpu), "--query-gpu=driver_version", "--format=csv,noheader"], 60)
            driver = result.stdout.strip() if result.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            driver = ""
    if config.pinned_cuda_driver and driver != config.pinned_cuda_driver:
        raise InfraError("the CUDA driver differs from its pin")
    pins["cuda_driver"] = driver
    return pins




def docker_daemon_ok(docker_bin: str = "docker", timeout_s: float = 15.0, *, run: Runner = _run) -> tuple[bool, dict]:
    """Trusted check that the docker daemon itself is reachable. Used with exit codes 125–127."""
    facts = {"docker_bin": docker_bin}
    try:
        info = run([docker_bin, "info"], timeout_s)
        facts["docker_info_code"] = info.returncode
        return info.returncode == 0, facts
    except (OSError, subprocess.TimeoutExpired) as exc:
        facts["error"] = type(exc).__name__
        return False, facts


PROBE_CODE = (
    "import torch\n"
    "assert torch.cuda.is_available() and torch.cuda.device_count() == 1\n"
    "x = torch.randn(1024, 1024, device='cuda')\n"
    "y = (x @ x).sum().item()\n"
    "assert y == y\n"
    "torch.cuda.synchronize()\n"
    "print(torch.cuda.get_device_name(0))\n"
)


def gpu_probe(gpu: int, timeout_s: float = 120.0, *, python: str = sys.executable, run: Runner = _run) -> tuple[bool, dict]:
    """Trusted health check of one GPU outside the sandbox: nvidia-smi on that index and a fresh CUDA alloc + matmul."""
    facts = {"gpu": gpu}
    try:
        smi = run(["nvidia-smi", "-i", str(gpu), "--query-gpu=index,name,driver_version,memory.used",
                   "--format=csv,noheader"], timeout_s)
        facts["smi_code"] = smi.returncode
        if smi.returncode != 0:
            return False, facts
        facts["smi"] = smi.stdout.strip()[:200]
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": str(gpu), "HOME": "/tmp"}
        torch_run = run([python, "-s", "-c", PROBE_CODE], timeout_s, env=env)
        facts["torch_code"] = torch_run.returncode
        if torch_run.returncode != 0:
            return False, facts
        facts["gpu_class"] = torch_run.stdout.strip().splitlines()[-1][:100] if torch_run.stdout.strip() else ""
        return True, facts
    except (OSError, subprocess.TimeoutExpired) as exc:
        facts["error"] = type(exc).__name__
        return False, facts
