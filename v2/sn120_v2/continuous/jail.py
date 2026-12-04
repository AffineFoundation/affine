"""The ``jail`` sandbox: trusted setup between the validator and one miner process.

Run by ``sandbox.launch`` as ``python -m sn120_v2.continuous.jail`` with the
plan in ``AFFINE_JAIL_PLAN`` (JSON of ``sandbox.Plan``) and a status pipe in
``AFFINE_JAIL_STATUS_FD``. Linux only; needs root in the initial user
namespace (the validator's GPU boxes run as root).

1. Join the seat cgroup (limits were written by ``sandbox._cgroup``).
2. ``unshare`` mount, pid, net, ipc and uts namespaces; fork pid 1 (a tiny init).
3. Build a new root on tmpfs: read-only binds of the system libraries and
   the pinned python, ``/model`` ``/in`` ro, ``/out`` rw, ``/run/affine`` ro,
   tmpfs ``/tmp``, a new ``/proc``, read-only ``/sys``, and a ``/dev`` that
   holds only the seat's GPU nodes and null/zero/random/urandom.
   ``pivot_root`` into it and detach the old root. Only ``lo`` exists.
4. Fork the miner (pid 2): drop every capability from the bounding set,
   ``setgroups([])``, uid/gid 65534, ``no_new_privs``, then ``execve``.

The status pipe is written by this code only: ``F<step>`` on a setup
failure, ``E`` immediately before ``execve``. The miner never holds it
(close-on-exec), so it cannot fake a runtime failure.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import os
import signal
import socket
import struct
import sys

SETUP_FAILED = 121
CLONE_NEWNS, CLONE_NEWUTS, CLONE_NEWIPC, CLONE_NEWPID, CLONE_NEWNET = 0x20000, 0x4000000, 0x8000000, 0x20000000, 0x40000000
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = 1, 2, 4, 8, 32, 4096, 16384, 1 << 18
MNT_DETACH = 2
PR_SET_NO_NEW_PRIVS, PR_CAPBSET_DROP, PR_SET_PDEATHSIG = 38, 24, 1
SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1

_libc = ctypes.CDLL(None, use_errno=True)


class SetupError(Exception):
    pass


def _check(result: int, step: str) -> int:
    if result != 0:
        code = ctypes.get_errno()
        raise SetupError(f"{step}: {errno.errorcode.get(code, code)}")
    return result


def _mount(source, target, fstype, flags, data=None, step="mount"):
    _check(_libc.mount(source and source.encode(), target.encode(), fstype and fstype.encode(), ctypes.c_ulong(flags),
                       data and data.encode()), f"{step} {target}")


def _bind(source: str, target: str, read_only: bool, dev: bool = False) -> None:
    if os.path.isdir(source):
        os.makedirs(target, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not os.path.exists(target):
            open(target, "wb").close()
    _mount(source, target, None, MS_BIND | MS_REC, step="bind")
    flags = MS_BIND | MS_REMOUNT | MS_NOSUID | (0 if dev else MS_NODEV) | (MS_RDONLY if read_only else 0)
    _mount(None, target, None, flags, step="remount")


def _lo_up() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        request = struct.pack("16sH14x", b"lo", 0)
        flags = struct.unpack("16sH14x", fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, request))[1]
        fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, struct.pack("16sH14x", b"lo", flags | IFF_UP))


def build_root(plan: dict) -> None:
    root = plan["root"]
    _mount(None, "/", None, MS_REC | MS_PRIVATE, step="private")
    _mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "size=16m,mode=0755", step="root")
    for mount in plan["mounts"]:
        target = root + mount["target"]
        kind = mount["kind"]
        if kind == "bind":
            _bind(mount["source"], target, mount["read_only"])
        elif kind == "tmpfs":
            os.makedirs(target, exist_ok=True)
            _mount("tmpfs", target, "tmpfs", MS_NOSUID | MS_NODEV, f"size={int(mount['size'])},mode=1777", step="tmpfs")
        elif kind == "proc":
            os.makedirs(target, exist_ok=True)
            _mount("proc", target, "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC, step="proc")
        elif kind == "sysfs":
            os.makedirs(target, exist_ok=True)
            _mount("sysfs", target, "sysfs", MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_RDONLY, step="sysfs")
        elif kind == "dev":
            os.makedirs(target, exist_ok=True)
            _mount("tmpfs", target, "tmpfs", MS_NOSUID | MS_NOEXEC, "size=1m,mode=0755", step="dev")
            for device in plan["devices"]:
                if os.path.exists(device):  # a missing nvidia-uvm-tools is not an error; a missing GPU fails the probe
                    _bind(device, root + device, read_only=False, dev=True)
            os.makedirs(target + "/shm", exist_ok=True)
            _mount("tmpfs", target + "/shm", "tmpfs", MS_NOSUID | MS_NODEV, f"size={min(int(plan['limits']['mem_bytes']) // 4, 64 << 30)},mode=1777", step="shm")
            for name, link in (("fd", "/proc/self/fd"), ("stdin", "/proc/self/fd/0"), ("stdout", "/proc/self/fd/1"), ("stderr", "/proc/self/fd/2")):
                os.symlink(link, f"{target}/{name}")
        else:
            raise SetupError(f"unknown mount kind {kind}")
    os.makedirs(root + "/etc", exist_ok=True)
    uid = int(plan["uid"])
    with open(root + "/etc/passwd", "w") as handle:
        handle.write(f"root:x:0:0:root:/nonexistent:/usr/sbin/nologin\naffine:x:{uid}:{uid}:affine:/tmp:/usr/sbin/nologin\n")
    with open(root + "/etc/group", "w") as handle:
        handle.write(f"root:x:0:\naffine:x:{uid}:\n")
    with open(root + "/etc/hosts", "w") as handle:
        handle.write("127.0.0.1 localhost\n::1 localhost\n")
    old = root + "/.oldroot"
    os.makedirs(old, exist_ok=True)
    _check(_libc.syscall(155 if os.uname().machine == "x86_64" else 41, root.encode(), old.encode()), "pivot_root")
    os.chdir("/")
    _check(_libc.umount2(b"/.oldroot", MNT_DETACH), "umount old root")
    os.rmdir("/.oldroot")
    _mount(None, "/", None, MS_REMOUNT | MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV, step="root ro")
    socket.sethostname("affine-seat")
    _lo_up()


def drop_privileges(uid: int) -> None:
    for cap in range(64):
        if _libc.prctl(PR_CAPBSET_DROP, cap, 0, 0, 0) != 0 and ctypes.get_errno() != errno.EINVAL:
            raise SetupError("capability bounding set")
    os.setgroups([])
    os.setresgid(uid, uid, uid)
    os.setresuid(uid, uid, uid)
    _check(_libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "no_new_privs")
    if os.geteuid() == 0 or os.getuid() == 0:
        raise SetupError("still root")
    # After setup: the miner cannot mount, ptrace, unshare, setns, bpf, ...
    from .seccomp import apply as apply_seccomp
    try:
        apply_seccomp()
    except RuntimeError as exc:
        raise SetupError(f"seccomp: {exc}") from exc


def _write(fd: int, data: bytes) -> None:
    try:
        os.write(fd, data)
    except OSError:
        pass


def init(plan: dict, status_fd: int) -> int:
    """pid 1 of the seat: build the root, start the miner, forward signals, reap everything, exit with the miner's code."""
    try:
        build_root(plan)
    except (SetupError, OSError) as exc:
        _write(status_fd, f"F{str(exc)[:200]}".encode())
        return SETUP_FAILED
    child = os.fork()
    if child == 0:
        try:
            os.chdir(plan["cwd"])
            drop_privileges(int(plan["uid"]))
            os.set_inheritable(status_fd, False)
            _write(status_fd, b"E")
            os.execve(plan["exec_argv"][0], plan["exec_argv"], plan["env"])
        except BaseException as exc:  # noqa: BLE001 - any failure before exec is setup
            _write(status_fd, f"F{type(exc).__name__}".encode())
            os._exit(SETUP_FAILED)
    os.close(status_fd)

    def forward(sig, _frame):
        try:
            os.kill(-1, sig)  # every process of this pid namespace
        except ProcessLookupError:
            pass
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    code = None
    while True:
        try:
            pid, status = os.wait()
        except ChildProcessError:
            break
        except InterruptedError:
            continue
        if pid == child:
            code = os.waitstatus_to_exitcode(status)
            code = 128 - code if code < 0 else code
            try:
                os.kill(-1, signal.SIGKILL)  # the miner is gone: nothing of it may keep running
            except ProcessLookupError:
                pass
    return SETUP_FAILED if code is None else code


def main() -> int:
    status_fd = int(os.environ["AFFINE_JAIL_STATUS_FD"])
    try:
        plan = json.loads(os.environ["AFFINE_JAIL_PLAN"])
        if plan.get("cgroup"):
            with open(os.path.join(plan["cgroup"], "cgroup.procs"), "w") as handle:
                handle.write(str(os.getpid()))
        _check(_libc.unshare(CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS), "unshare")
    except (SetupError, OSError, KeyError, ValueError) as exc:
        _write(status_fd, f"F{str(exc)[:200]}".encode())
        return SETUP_FAILED
    pid = os.fork()
    if pid == 0:
        _libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        os._exit(init(plan, status_fd))
    os.close(status_fd)

    def forward(sig, _frame):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    while True:
        try:
            _, status = os.waitpid(pid, 0)
            break
        except InterruptedError:
            continue
    code = os.waitstatus_to_exitcode(status)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main())
