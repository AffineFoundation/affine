"""Plan or launch one independent liquid runner lease-loop per visible GPU.

The default wrapper invokes the existing runner with one leased job file and
an isolated work directory. An operator can supply an external lease-loop
that writes subsequent job files into that same directory.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..errors import ConfigError, InfraError


@dataclass(frozen=True)
class RunnerProcess:
    gpu: int
    argv: tuple[str, ...]
    work: Path
    log: Path
    cuda_visible_devices: str


def parse_gpu_count(output: str) -> int:
    """Count only real nvidia-smi -L GPU rows, not MIG children or warnings."""
    return sum(bool(re.match(r"^GPU \d+:", line.strip())) for line in output.splitlines())


def runner_plan(gpu_count: int, work_root: str | Path, log_root: str | Path, *,
                python: str = sys.executable, lease_loop: str | Path | None = None) -> list[RunnerProcess]:
    """Pure process plan: no directories, GPU queries or subprocesses."""
    if gpu_count < 1:
        raise ConfigError("nvidia-smi -L reported no GPUs")
    work_root, log_root = Path(work_root), Path(log_root)
    plan = []
    for gpu in range(gpu_count):
        work, log = work_root, log_root / f"gpu-{gpu}.log"
        # All workers share the coordinator inbox/outbox root; worker_id selects
        # the GPU-specific directory. Their work directories remain isolated.
        argv = ((str(lease_loop), str(work / f"gpu-{gpu}"), str(log)) if lease_loop is not None else
                (python, "-m", "sn120_v2.liquid.worker", "--root", str(work), "--poll-s", "30"))
        plan.append(RunnerProcess(gpu, argv, work, log, str(gpu)))
    return plan


def detect_gpus(*, command: Callable = subprocess.run) -> int:
    result = command(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise InfraError("nvidia-smi -L failed")
    return parse_gpu_count(result.stdout)


def bootstrap(work_root: str | Path, log_root: str | Path, *, command: Callable = subprocess.run,
              spawn: Callable = subprocess.Popen, python: str = sys.executable,
              lease_loop: str | Path | None = None) -> list[RunnerProcess]:
    """The only spawning entry point; tests inject both command and spawn."""
    plan = runner_plan(detect_gpus(command=command), work_root, log_root,
                       python=python, lease_loop=lease_loop)
    for item in plan:
        item.work.mkdir(parents=True, exist_ok=True)
        (item.work / f"gpu-{item.gpu}").mkdir(parents=True, exist_ok=True)
        item.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = item.cuda_visible_devices
        env["SN120_LIQUID_WORKER"] = f"{os.environ.get('SN120_LIQUID_POD_ID', 'local-pod')}:{item.gpu}"
        with item.log.open("ab") as output:
            spawn(list(item.argv), env=env, stdout=output, stderr=subprocess.STDOUT,
                  stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    return plan


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.bootstrap", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        command = commands.add_parser(name)
        command.add_argument("--work", required=True)
        command.add_argument("--log", required=True)
        if name == "plan":
            command.add_argument("--gpus", type=int, required=True)
        command.add_argument("--lease-loop")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "plan":
        plan = runner_plan(args.gpus, args.work, args.log, lease_loop=args.lease_loop)
    else:
        plan = bootstrap(args.work, args.log, lease_loop=args.lease_loop)
    for item in plan:
        print(f"GPU {item.gpu}: CUDA_VISIBLE_DEVICES={item.cuda_visible_devices} work={item.work} log={item.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
