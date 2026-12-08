"""Liquid-only vGPU wrappers around prod's server spawn and memory checks."""
from __future__ import annotations

import functools
import subprocess
import time
from pathlib import Path
from typing import Callable, Sequence

from ..errors import ConfigError, InfraError
from ..gpu import evaluator as prod_evaluator
from ..gpu.procs import nvidia_smi
from ..params import Params
from .schema import VGpuLayout


def with_memory_share(argv: Sequence[str], share: float) -> list[str]:
    """Add or replace vLLM's memory share without editing prod's argv builder."""
    if not 0 < share <= 1:
        raise ConfigError("vGPU memory share must be in (0,1]")
    args = list(argv)
    flag = "--gpu-memory-utilization"
    if flag in args:
        index = args.index(flag)
        if index + 1 >= len(args):
            raise ConfigError("vLLM memory-utilization flag has no value")
        args[index + 1] = str(share)
    else:
        args.extend((flag, str(share)))
    return args


def gpu_name(device: int = 0, *, run=subprocess.run) -> str:
    """Read the visible GPU's name for records, never for admission or pooling."""
    try:
        result = run(["nvidia-smi", f"--id={device}", "--query-gpu=name", "--format=csv,noheader"],
                     capture_output=True, text=True, timeout=30, check=True)
    except Exception as exc:
        raise InfraError("cannot read liquid GPU name") from exc
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(names) != 1:
        raise InfraError("liquid GPU name query must identify exactly one visible GPU")
    return names[0]


def driver_memory(device: int, *, run=subprocess.run) -> tuple[int, int]:
    try:
        result = run(["nvidia-smi", f"--id={device}", "--query-gpu=memory.used,memory.total",
                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60, check=True)
        used, total = (int(value.strip()) for value in result.stdout.strip().split(","))
    except Exception as exc:
        raise InfraError(f"cannot read liquid physical GPU {device} memory") from exc
    if total <= 0 or used < 0:
        raise InfraError("nvidia-smi returned invalid GPU memory values")
    return used, total


def check_slot_memory(layout: VGpuLayout, slot: int, params: Params, *, read: Callable[[int], tuple[int, int]] = driver_memory) -> None:
    """Require room for this slot's budget; another liquid slot is expected.

    Params contains no physical-memory size. The driver supplies both values;
    this function never logs the hardware identifier or other driver output.
    """
    if not 0 <= slot < layout.slots:
        raise ConfigError(f"unknown liquid slot {slot}")
    used, total = read(layout.device)
    budget = int(total * layout.shares[slot])
    if used > total - budget:
        raise InfraError(f"liquid slot {slot} needs a {budget} MiB memory budget; {used}/{total} MiB is already used")


class VGpuEvaluator(prod_evaluator.VllmEvaluator):
    """Prod evaluator with logical server slots mapped to one physical GPU.

    SoloWorker passes the slot explicitly to prod's methods. Prod uses that
    index for the port, per-server maps and locks. Only memory, spawn argv,
    physical CUDA selection and cache location differ here.
    """

    def __init__(self, *args, vgpu: VGpuLayout, memory_reader=driver_memory, **kwargs):
        super().__init__(*args, **kwargs)
        self.vgpu = vgpu
        self.memory_reader = memory_reader
        if vgpu.slots == 1:
            # Ordinary replicate behavior: prod's all-free wait, not a slot check.
            self.gpus_free = functools.partial(prod_evaluator.wait_gpus_free, report=functools.partial(self._gpu_report, 1))
        else:
            self.gpus_free = self._liquid_gpus_free

    def _gpu_report(self, count: int) -> str:
        return "\n".join(nvidia_smi().splitlines()[:count])

    def _liquid_gpus_free(self, _limit: int, timeout: float) -> None:
        # Non-solo one-slot LoRA serving only. The normal merged path uses
        # prod's per-slot _start_one below instead of this aggregate check.
        for slot in range(self.vgpu.slots):
            self._wait_slot(slot, self._liquid_params, timeout)

    def _wait_slot(self, slot: int, params: Params, timeout: float) -> None:
        deadline = time.monotonic() + min(timeout, self.vgpu.free_timeout_s)
        while True:
            try:
                check_slot_memory(self.vgpu, slot, params, read=self.memory_reader)
                return
            except InfraError:
                if time.monotonic() >= deadline:
                    raise
                self.sleep(min(5.0, max(0.0, deadline - time.monotonic())))

    def _wait_one_gpu_free(self, gpu: int) -> None:
        if self.vgpu.slots == 1:
            return super()._wait_one_gpu_free(gpu)
        self._wait_slot(gpu, self._liquid_params, self.settings.free_timeout_s)

    def build_merged(self, round_id, head, lora, params, gpu):
        # Logical slot 0 is the physical training card; never address cuda:1.
        return super().build_merged(round_id, head, lora, params, self.vgpu.device)

    def _start_one(self, head, params, table, gpu, model=prod_evaluator.NULL_MODEL, base_dir=None):
        """Thin wrapper: prod owns startup, reuse, health and model switching."""
        self._liquid_params = params
        slot = gpu  # always explicit from SoloWorker; no thread-shared slot mode
        if slot >= self.vgpu.slots:
            raise ConfigError(f"liquid slot {slot} is outside its layout")
        if self.vgpu.slots == 1:
            return super()._start_one(head, params, table, slot, model=model, base_dir=base_dir)
        original_spawn = self.spawn
        try:
            self.spawn = lambda argv, env, log: original_spawn(
                with_memory_share(argv, self.vgpu.shares[slot]),
                prod_evaluator.server_env(self.vgpu.device, self.config.work_dir / f"slot{slot}"),
                log.with_name(f"vllm-slot{slot}.log"),
            )
            return super()._start_one(head, params, table, slot, model=model, base_dir=base_dir)
        finally:
            self.spawn = original_spawn
