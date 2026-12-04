"""Seccomp filter for the jail backend.

Default-deny: a syscall not on the allowlist returns EPERM. The allowlist is
the union of what CPython, PyTorch, CUDA and NCCL use on a training seat.
Dangerous management calls (mount, ptrace, bpf, unshare, setns, kexec, keyctl,
perf_event_open, module load, and similar) are not on the allowlist.

Applied after the trusted jail setup and privilege drop, immediately before
exec, so unshare/mount/setns remain available to the setup and are blocked
for the miner. The docker backend keeps Docker's default seccomp profile
and ``no-new-privileges``; it does not load this filter.

gVisor (or Kata) is a later option if a kernel exploit in this filter's
surface needs a userspace kernel; see SANDBOX_RISKS.md.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
from collections.abc import Iterable

# Names the miner must never be able to issue. Tests assert these are absent
# from the allowlist. Unknown names on an architecture are ignored at load.
DENIED = frozenset((
    "mount", "umount", "umount2", "pivot_root", "swapon", "swapoff",
    "mount_setattr", "move_mount", "fsopen", "fsconfig", "fsmount", "fspick", "open_tree",
    "ptrace", "process_vm_readv", "process_vm_writev", "kcmp",
    "kexec_load", "kexec_file_load",
    "bpf",
    "unshare", "setns",
    "keyctl", "add_key", "request_key",
    "perf_event_open",
    "init_module", "finit_module", "delete_module", "create_module", "query_module", "get_kernel_syms",
    "reboot", "sethostname", "setdomainname",
    "ioperm", "iopl",
    "acct", "syslog",
    "settimeofday", "clock_settime", "clock_settime64", "clock_adjtime", "clock_adjtime64", "adjtimex",
    "userfaultfd",
    "io_uring_setup", "io_uring_enter", "io_uring_register",
    "open_by_handle_at", "name_to_handle_at",
    "pidfd_getfd",
    "lookup_dcookie", "nfsservctl", "quotactl", "quotactl_fd",
    "fanotify_init", "fanotify_mark",
    "capset",
    "personality", "uselib", "_sysctl",
    "vm86", "vm86old",
    "landlock_create_ruleset", "landlock_add_rule", "landlock_restrict_self",
    "bpf",
))

# CPython + PyTorch + CUDA + NCCL on a single training GPU, plus ordinary file
# and thread syscalls. Socket calls stay: NCCL and the runtime use them on lo
# inside the net namespace, which has no route off the box.
ALLOWED = frozenset((
    "read", "write", "close", "close_range", "open", "openat", "openat2", "creat",
    "stat", "fstat", "lstat", "newfstatat", "statx", "statfs", "fstatfs",
    "lseek", "mmap", "mprotect", "munmap", "brk", "mremap", "msync", "madvise", "mincore",
    "fadvise64", "fallocate",
    "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "rt_sigpending", "rt_sigtimedwait",
    "rt_sigqueueinfo", "rt_tgsigqueueinfo", "sigaltstack", "signalfd", "signalfd4",
    "ioctl",
    "pread64", "pwrite64", "preadv", "pwritev", "preadv2", "pwritev2", "readv", "writev",
    "access", "faccessat", "faccessat2",
    "pipe", "pipe2", "select", "pselect6", "poll", "ppoll",
    "epoll_create", "epoll_create1", "epoll_ctl", "epoll_wait", "epoll_pwait", "epoll_pwait2",
    "eventfd", "eventfd2", "timerfd_create", "timerfd_settime", "timerfd_gettime",
    "sched_yield",
    "dup", "dup2", "dup3",
    "pause", "nanosleep", "clock_nanosleep", "clock_nanosleep_time64",
    "clock_gettime", "clock_gettime64", "clock_getres", "clock_getres_time64",
    "gettimeofday", "time", "times",
    "getitimer", "setitimer", "alarm",
    "getpid", "getppid", "gettid", "getuid", "geteuid", "getgid", "getegid", "getgroups",
    "getpgid", "getpgrp", "getsid", "getpriority", "setpriority",
    "setpgid", "setsid",
    "uname", "sysinfo", "getcwd", "chdir", "fchdir",
    "getrlimit", "setrlimit", "prlimit64", "getrusage",
    "umask",
    "fcntl", "fcntl64", "flock", "fsync", "fdatasync", "sync", "sync_file_range",
    "truncate", "ftruncate",
    "getdents", "getdents64",
    "rename", "renameat", "renameat2", "mkdir", "mkdirat", "rmdir",
    "link", "linkat", "unlink", "unlinkat", "symlink", "symlinkat", "readlink", "readlinkat",
    "chmod", "fchmod", "fchmodat", "fchmodat2",
    "chown", "fchown", "lchown", "fchownat",
    "utime", "utimes", "utimensat", "futimesat",
    "copy_file_range", "splice", "tee", "vmsplice", "sendfile", "sendfile64",
    "clone", "clone3", "fork", "vfork", "execve", "execveat",
    "exit", "exit_group",
    "wait4", "waitid", "waitpid",
    "kill", "tgkill", "tkill", "rt_sigsuspend",
    "futex", "futex_time64", "futex_waitv", "set_robust_list", "get_robust_list", "set_tid_address",
    "rseq", "restart_syscall",
    "prctl", "arch_prctl",
    "capget",
    "socket", "socketpair", "connect", "accept", "accept4", "bind", "listen", "shutdown",
    "sendto", "recvfrom", "sendmsg", "recvmsg", "sendmmsg", "recvmmsg", "recvmmsg_time64",
    "getsockname", "getpeername", "setsockopt", "getsockopt",
    "shmget", "shmat", "shmctl", "shmdt",
    "semget", "semop", "semctl", "semtimedop", "semtimedop_time64",
    "msgget", "msgsnd", "msgrcv", "msgctl",
    "memfd_create", "mlock", "mlock2", "mlockall", "munlock", "munlockall",
    "membarrier", "getcpu",
    "get_mempolicy", "set_mempolicy", "mbind", "migrate_pages",
    "getrandom",
    "sched_setparam", "sched_getparam", "sched_setscheduler", "sched_getscheduler",
    "sched_get_priority_max", "sched_get_priority_min", "sched_rr_get_interval",
    "sched_setaffinity", "sched_getaffinity", "sched_setattr", "sched_getattr",
    "fadvise64_64",
    "ioctl_fs",  # ignored if unresolved
    "stat64", "lstat64", "fstat64", "fcntl64", "mmap2", "fstatat64",
    "newselect",
    "timer_create", "timer_settime", "timer_gettime", "timer_getoverrun", "timer_delete",
    "pidfd_open", "pidfd_send_signal",
    "process_madvise", "process_mrelease",
))

assert DENIED.isdisjoint(ALLOWED), sorted(DENIED & ALLOWED)

SCMP_ACT_ALLOW = 0x7FFF0000
SCMP_ACT_ERRNO_BASE = 0x00050000


def _action_errno(code: int = errno.EPERM) -> int:
    return SCMP_ACT_ERRNO_BASE | (code & 0xFFFF)


def _lib():
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("libseccomp is not installed")
    lib = ctypes.CDLL(name, use_errno=True)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    return lib


def resolve_name(name: str, lib=None) -> int | None:
    """The syscall number for ``name`` on this architecture, or None if it does not exist."""
    lib = lib or _lib()
    number = lib.seccomp_syscall_resolve_name(name.encode())
    return None if number < 0 else int(number)


def denied_on_this_arch(lib=None) -> tuple[str, ...]:
    lib = lib or _lib()
    return tuple(name for name in sorted(DENIED) if resolve_name(name, lib) is not None)


def allow_on_this_arch(lib=None) -> tuple[str, ...]:
    lib = lib or _lib()
    return tuple(name for name in sorted(ALLOWED) if resolve_name(name, lib) is not None)


def apply(allow: Iterable[str] | None = None) -> list[str]:
    """Load the default-deny filter in this process. Returns the allowed names that resolved.

    Raises RuntimeError if libseccomp is missing or the kernel rejects the filter.
    """
    lib = _lib()
    ctx = lib.seccomp_init(_action_errno(errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    loaded = []
    try:
        for name in (allow if allow is not None else ALLOWED):
            number = resolve_name(name, lib)
            if number is None:
                continue
            if lib.seccomp_rule_add(ctx, SCMP_ACT_ALLOW, number, 0) != 0:
                err = ctypes.get_errno()
                raise RuntimeError(f"seccomp_rule_add {name}: {err}")
            loaded.append(name)
        if lib.seccomp_load(ctx) != 0:
            err = ctypes.get_errno()
            raise RuntimeError(f"seccomp_load: {err}")
    finally:
        lib.seccomp_release(ctx)
    return loaded
