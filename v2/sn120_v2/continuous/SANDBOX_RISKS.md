# Sandbox risks and residual exposure

Miner training code runs with one GPU for up to an hour on a validator box.
This file lists what the sandbox (`sandbox.py`, `jail.py`) protects against,
and what it does not.

## What is enforced

- **No secrets reach the child.** The environment is built from a fixed
  allowlist (`sandbox.ENV_ALLOWLIST`) with fixed values. Nothing is copied
  from the validator's environment. Docker gets `-e NAME` by name only, so no
  value appears on a command line. A CPU test runs a real child with dummy
  secret variables set and checks that they are absent.
- **No host secrets are mounted.** A mount source is refused if:
  - it contains `docker.sock`, `.ssh`, `.bittensor`, `wallets`, `.aws`,
    `.config`, `secrets`, `.netrc` or `.git-credentials`;
  - it is inside the run's state directory, except the seat's own
    directories, the model and the lib copy;
  - it is `/`, `/root`, `/home`, `/etc`, `/var`, `/proc`, `/sys`, `/dev` or
    `/run`.
- **No network.**
  - jail: a new network namespace with only `lo`.
  - docker: `--network none`.
- **No privilege.**
  - uid/gid 65534; every capability dropped from the bounding set;
    `setgroups([])`; `no_new_privs`.
  - docker: `--cap-drop ALL`, `--security-opt no-new-privileges`, and a
    read-only root.
- **Read-only inputs.** The model, bundle, run dir, lib and system paths are
  bind-mounted read-only with nosuid/nodev. Only `/out` and the `/tmp` tmpfs
  are writable.
- **One GPU.**
  - jail: `/dev` is a fresh tmpfs holding only that GPU's
    `/dev/nvidia<N>`, `nvidiactl`, `nvidia-uvm` and the null/zero/random
    nodes.
  - docker: `--gpus device=N`.
- **Limits.** A cgroup v2 per seat with `cpu.max`, `memory.max`,
  `memory.swap.max=0` and `pids.max`; the docker equivalents. `/out` is
  measured every 5 s against `sandbox_disk_bytes`.
- **Nothing outlives the seat.**
  - At the deadline the validator sends SIGTERM to the process group,
    waits `kill_grace_s`, sends SIGKILL, then writes `cgroup.kill` (or runs
    `docker kill`).
  - The jail's init is pid 1 of its own pid namespace, so every process in it
    dies with it.
  - A seat directory is deleted after every run.
- **The miner cannot forge an infra verdict.**
  - jail: setup failures are reported on a status pipe that only the trusted
    setup holds (close-on-exec before `execve`).
  - docker: the runtime codes 125/126/127 count as infra only if the miner
    never wrote `READY` and left no checkpoint.
  - A failed trusted GPU probe counts as infra, which re-queues the batch.
- **Untrusted output is parsed, never executed.**
  - Checkpoints are read with `O_NOFOLLOW`, regular files only and size caps.
  - `safetensors` headers are parsed by hand; no pickle is loaded.
  - Shapes are checked against the base model, and every value must be
    finite.
  - The files are re-encoded before any upload, fold or serve.
- **Pins.**
  - jail: install digest, code digest, torch version and CUDA driver.
  - docker: the image `repo@sha256` digest.
  - A mismatch is `InfraError`, never a miner fail. The pins are journaled
    with every seat.

## Residual risks (known, not mitigated here)

1. **Seccomp is a default-deny allowlist, not a userspace kernel.** The jail
   loads a libseccomp filter after setup and privilege drop (mount, ptrace,
   bpf, unshare, setns, kexec, keyctl, perf_event_open, module load and similar
   return EPERM). The allowlist is sized for CPython, PyTorch, CUDA and NCCL.
   A kernel exploit in an allowed syscall still escapes the jail. A torch or
   CUDA upgrade may need a new allowed syscall; a miss looks like a miner
   crash (EPERM) rather than infra.
   Docker keeps Docker's default seccomp profile plus `no-new-privileges`
   (the plan never passes `seccomp=unconfined`).
   Later option: gVisor or Kata, if this filter's kernel surface needs a
   userspace kernel.
2. **The GPU driver is shared attack surface.** The miner talks to the
   NVIDIA kernel driver through `/dev/nvidia*` ioctls. A driver bug can affect
   the host or other GPUs. GPU memory is not scrubbed between seats beyond
   what the driver does on context teardown.
3. **The GPU timing side channel and contention.** Other GPUs on the box run
   king and seat inference. PCIe and NVLink bandwidth, the host page cache
   and memory bandwidth are shared, so a seat can slow its neighbours.
4. **The jail needs root.** The validator's GPU boxes run as root. The jail is
   not built for unprivileged user namespaces, so the CI server (uid 1001, no
   userns) cannot run its smoke test, which skips there. Qualify the jail on
   the target box before relying on it.
5. **Python environment exposure.** The jail binds the validator's own venv
   read-only. A miner can read every installed package, including the
   validator's sources (also provided on purpose in `/opt/affine/lib`), but no
   configuration or credentials. Anything secret placed inside the venv tree
   would be visible.
6. **Disk accounting is polled.** `/out` is measured every 5 s, so a burst
   can exceed `sandbox_disk_bytes` for up to one interval. Size the volume
   holding the state directory with headroom. `/tmp` is a size-capped tmpfs,
   but tmpfs pages count against host memory, and the cgroup memory limit
   covers them only partially.
7. **Clock granularity.** `READY` is detected at the poll interval (1 s). The
   clock can therefore start up to one interval late, which gives the miner
   up to about one extra second.
8. **Docker exit codes 125–127** are infra only when the trusted GPU probe or
   `docker info` also reports a fault. A healthy daemon and GPU make them a
   miner fail, so they cannot buy a free retry by themselves. A miner who
   can also take the GPU down still gets a re-queue, at most
   `max_infra_requeues` (2) times; the next infra-classed end fails the batch.
9. **No pre-flight canary.** The validator does not run a known-good job
   before each seat. Runtime drift is caught by the pins and the
   post-failure probe only.
10. **Prompt exclusion is best effort.** Only prompts in the declared `data`
    files with the listed field names are mapped to pool tasks. A miner who
    hides training prompts elsewhere (for example inside code) avoids the
    exclusion. The draw would then count for that seat; the recite gate and
    the statistical test are the remaining defence.
