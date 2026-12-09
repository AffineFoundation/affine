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
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..errors import ConfigError, InfraError
from ..gpu.procs import kill_on_parent_death
from .worker import reap_gpu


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
                (python, "-m", "sn120_v2.liquid.worker", "--root", str(work), "--poll-s", "30",
                 "--pool-timeout-s", "900"))
        plan.append(RunnerProcess(gpu, argv, work, log, str(gpu)))
    return plan


def detect_gpus(*, command: Callable = subprocess.run) -> int:
    result = command(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise InfraError("nvidia-smi -L failed")
    return parse_gpu_count(result.stdout)


def bootstrap(work_root: str | Path, log_root: str | Path, *, command: Callable = subprocess.run,
              spawn: Callable = subprocess.Popen, python: str = sys.executable,
              lease_loop: str | Path | None = None, gpu: int | None = None, gpu_count: int | None = None,
              reap: Callable = reap_gpu) -> list[RunnerProcess]:
    """The only spawning entry point; tests inject both command and spawn."""
    plan = runner_plan(detect_gpus(command=command) if gpu_count is None else gpu_count, work_root, log_root,
                       python=python, lease_loop=lease_loop)
    if gpu is not None:
        if gpu < 0 or gpu >= len(plan):
            raise ConfigError("selected liquid GPU is outside nvidia-smi -L")
        plan = [plan[gpu]]
    for item in plan:
        reap(item.gpu)
        item.work.mkdir(parents=True, exist_ok=True)
        (item.work / f"gpu-{item.gpu}").mkdir(parents=True, exist_ok=True)
        item.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = item.cuda_visible_devices
        env["SN120_LIQUID_PHYSICAL_GPU"] = item.cuda_visible_devices
        env["SN120_LIQUID_SHARED"] = os.environ.get("SN120_LIQUID_SHARED", str(item.work / "shared"))
        env["SN120_LIQUID_WORKER"] = f"{os.environ.get('SN120_LIQUID_POD_ID', 'local-pod')}:{item.gpu}"
        with item.log.open("ab") as output:
            process = spawn(list(item.argv), env=env, stdout=output, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True,
                            preexec_fn=kill_on_parent_death)
        # Record the exact child PID, not a shell or pattern-matched process.
        (item.work / f"gpu-{item.gpu}" / "worker.pid").write_text(f"{process.pid}\n", encoding="ascii")
    return plan


def wipe(work: Path, shared: Path) -> list[str]:
    """Pod-local lifecycle only: remove private and shared data, print paths only."""
    remaining = []
    for root in (work, shared):
        root = root.resolve()
        if root == Path(root.anchor) or not root.is_dir():
            continue
        shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        remaining.extend(str(path.relative_to(root)) for path in sorted(root.rglob("*")))
    return remaining


def prewarm_compile_cache(contract, shared: str | Path, *, spawn=None, sleep=time.sleep,
                          memory_reader=None, http=None, settings=None) -> None:
    """Start one real production engine, then stop it before any seat starts.

    No tasks, request bodies, trainer or grader are constructed. The shared
    verified bf16 directory also leaves its files in the kernel page cache.
    Physical device zero is selected explicitly for this once-per-node job.
    """
    from types import SimpleNamespace
    from ..gpu.evaluator import ServeSettings
    from ..gpu.plan import BoxConfig
    from ..gpu.procs import Child
    from .vgpu import VGpuEvaluator
    from .schema import VGpuLayout

    shared = Path(shared)
    model_dir = shared / "cache" / contract.head.base_hash
    if not model_dir.is_dir():
        raise ConfigError("compile prewarm needs the verified shared base directory")
    evaluator = VGpuEvaluator(
        store=None,
        config=BoxConfig(shared / "prewarm", ""),
        pool=None,
        grader=None,
        spawn=Child if spawn is None else spawn,
        http=http,
        settings=ServeSettings(first_port=18700) if settings is None else settings,
        sleep=sleep,
        vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)),
        **({} if memory_reader is None else {"memory_reader": memory_reader}),
    )
    evaluator.capture = None
    evaluator._liquid_job = SimpleNamespace(execution_role="challenger")
    previous_gpu = os.environ.get("SN120_LIQUID_PHYSICAL_GPU")
    os.environ["SN120_LIQUID_PHYSICAL_GPU"] = "0"
    evaluator.physical = 0
    evaluator.visible_gpus = [0]
    try:
        evaluator._start_one(contract.head, contract.params, 0, 0, base_dir=model_dir)
    finally:
        # _start_one already cleans up failed starts; this handles success too.
        evaluator.close_one(0)
        if previous_gpu is None:
            os.environ.pop("SN120_LIQUID_PHYSICAL_GPU", None)
        else:
            os.environ["SN120_LIQUID_PHYSICAL_GPU"] = previous_gpu


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.bootstrap", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        command = commands.add_parser(name)
        command.add_argument("--work", required=True)
        command.add_argument("--log", required=True)
        command.add_argument("--pod-id", default=os.environ.get("SN120_LIQUID_POD_ID", ""))
        command.add_argument("--shared", default=os.environ.get("SN120_LIQUID_SHARED", ""))
        command.add_argument("--gpu", type=int)
        command.add_argument("--expected-gpus", type=int)
        if name == "plan":
            command.add_argument("--gpus", type=int, required=True)
        command.add_argument("--lease-loop")
    prefetch = commands.add_parser("prefetch")
    prefetch.add_argument("--contract", required=True)
    prefetch.add_argument("--shared", required=True)
    prefetch.add_argument("--prewarm", action="store_true", help="compile once on GPU 0 after verified prefetch")
    wipe_cmd = commands.add_parser("wipe")
    wipe_cmd.add_argument("--work", required=True)
    wipe_cmd.add_argument("--shared", required=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "prefetch":
        from ..replicate import Contract, fetch
        contract = Contract.load(args.contract)
        shared = Path(args.shared).resolve()
        shared.mkdir(parents=True, exist_ok=True)
        source = shared / "cache" / contract.head.base_hash
        master = shared / "cache" / contract.head.base_fp32_master_digest
        report = fetch(contract, shared, source_dir=source if source.is_dir() else None,
                       master_dir=master if master.is_dir() else None)
        print(f"verified base={report['base_dir']} files={report['base_files']}")
        if "master_dir" in report:
            print(f"verified master={report['master_dir']} files={report['master_files']}")
        if args.prewarm:
            prewarm_compile_cache(contract, shared)
            print("compile cache prewarm complete; temporary engine stopped")
        return 0
    if args.command == "wipe":
        for name in wipe(Path(args.work), Path(args.shared)):
            print(f"remaining: {name}")
        return 0
    if args.command == "plan":
        plan = runner_plan(args.gpus, args.work, args.log, lease_loop=args.lease_loop)
    elif args.pod_id:
        os.environ["SN120_LIQUID_POD_ID"] = args.pod_id
        os.environ["SN120_LIQUID_SHARED"] = args.shared or str(Path(args.work) / "shared")
        count = detect_gpus()
        if args.expected_gpus is not None and count != args.expected_gpus:
            raise ConfigError("liquid pod GPU count differs from the requested smoke plan")
        plan = bootstrap(args.work, args.log, gpu=args.gpu, gpu_count=count)
    else:
        plan = bootstrap(args.work, args.log, lease_loop=args.lease_loop)
    for item in plan:
        print(f"GPU {item.gpu}: CUDA_VISIBLE_DEVICES={item.cuda_visible_devices} work={item.work} log={item.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
