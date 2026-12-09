"""Liquid-only vGPU wrappers around prod's server spawn and memory checks."""
from __future__ import annotations

import dataclasses
import functools
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence

from ..errors import ConfigError, InfraError
from ..gpu import evaluator as prod_evaluator
from ..gpu.resident import resident_head
from ..gpu.procs import nvidia_smi
from ..params import Params
from .schema import VGpuLayout

CHALLENGER_MEMORY_UTILIZATION = 0.92
CHALLENGER_MAX_NUM_SEQS = 1024


def replace_argv(argv: Sequence[str], flag: str, value: str) -> list[str]:
    """Replace one separated vLLM option, or append it when absent."""
    args = list(argv)
    if flag in args:
        index = args.index(flag)
        if index + 1 >= len(args):
            raise ConfigError(f"vLLM {flag} has no value")
        args[index + 1] = value
    else:
        args.extend((flag, value))
    return args


def challenger_server_argv(argv: Sequence[str]) -> list[str]:
    """Execution-only one-engine challenger tuning; prod and king argv stay separate."""
    args = replace_argv(argv, "--gpu-memory-utilization", str(CHALLENGER_MEMORY_UTILIZATION))
    args = replace_argv(args, "--max-num-seqs", str(CHALLENGER_MAX_NUM_SEQS))
    args = replace_argv(args, "--compilation-config", '{"max_cudagraph_capture_size":1024}')
    return [*args, "--no-enable-prefix-caching", "--scheduling-policy=priority"]


def physical_gpu(environ: Mapping[str, str] | None = None) -> int:
    """Resolve the host index; logical slots remain zero inside each child."""
    env = os.environ if environ is None else environ
    value = env.get("SN120_LIQUID_PHYSICAL_GPU", env.get("CUDA_VISIBLE_DEVICES", "0"))
    if not value.isdecimal():
        raise ConfigError("liquid worker needs one physical GPU index")
    return int(value)


def physical_env(env: Mapping[str, str] | None = None, *, environ: Mapping[str, str] | None = None,
                 devices: Sequence[int] | None = None) -> dict[str, str]:
    """Prod helpers set logical device zero; restore the host-visible indices last."""
    result = dict(os.environ if env is None else env)
    selected = (physical_gpu(environ),) if devices is None else devices
    result["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected))
    return result


def serve_settings(settings, physical: int, *, port_stride: int = 16):
    if port_stride < 2:
        raise ConfigError("liquid port stride must leave room for two logical slots")
    first_port = settings.first_port + port_stride * physical
    if dataclasses.is_dataclass(settings):
        return dataclasses.replace(settings, first_port=first_port)
    import copy
    clone = copy.copy(settings)
    clone.first_port = first_port
    return clone


def with_memory_share(argv: Sequence[str], share: float) -> list[str]:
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


def model_architecture(base_dir: str | Path) -> str:
    """Read only the public model architecture, never an evaluation payload."""
    import json
    config = json.loads((Path(base_dir) / "config.json").read_text(encoding="utf-8"))
    architectures = config.get("architectures")
    if (not isinstance(architectures, list) or len(architectures) != 1
            or not isinstance(architectures[0], str) or not architectures[0]
            or not architectures[0].replace("_", "").replace("-", "").isalnum()):
        raise ConfigError("liquid model config needs one safe architecture name")
    return architectures[0]


def liquid_engine_env(env: Mapping[str, str], shared: str | Path | None = None, *,
                      model_dir: str | Path, vllm_version: str = "") -> dict[str, str]:
    """One node-wide cache per vLLM version and public model architecture."""
    root = os.environ.get("SN120_LIQUID_SHARED", "") if shared is None else str(shared)
    if not root:
        raise ConfigError("liquid engines need a node-wide compilation cache root")
    import importlib.metadata
    version = vllm_version or importlib.metadata.version("vllm")
    if not version or "/" in version:
        raise ConfigError("liquid vLLM version must be a safe cache path component")
    cache = Path(root) / "compile-cache" / version / model_architecture(model_dir)
    result = dict(env)
    names = {"VLLM_CACHE_ROOT": "vllm", "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "inductor"}
    for key, name in names.items():
        (cache / name).mkdir(parents=True, exist_ok=True)
        result[key] = str(cache / name)
    return result


def gpu_name(device: int | None = None, *, run=None) -> str:
    """Read the visible GPU's name for records, never for admission or pooling."""
    if callable(device) and run is None:
        # Backward-compatible injection: gpu_name(fake_run).
        device, run = None, device
    run = run or subprocess.run
    device = physical_gpu() if device is None else device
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
        self.physical = physical_gpu()
        self.settings = serve_settings(self.settings, self.physical)
        self.memory_reader = memory_reader
        self.visible_gpus = [self.physical]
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
            self._wait_slot(slot, getattr(self, "_liquid_params", None), timeout)

    def _wait_slot(self, slot: int, params: Params, timeout: float) -> None:
        deadline = time.monotonic() + min(timeout, self.vgpu.free_timeout_s)
        while True:
            try:
                check_slot_memory(self.vgpu, slot, params, read=lambda _device: self.memory_reader(self.physical))
                return
            except InfraError:
                if time.monotonic() >= deadline:
                    raise
                self.sleep(min(5.0, max(0.0, deadline - time.monotonic())))

    def _wait_one_gpu_free(self, gpu: int) -> None:
        self._wait_slot(gpu, getattr(self, "_liquid_params", None), self.settings.free_timeout_s)

    def build_merged(self, round_id, head, lora, params, gpu):
        # candidate_in_child spawns a new interpreter and inherits this mapping.
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, getattr(self, "visible_gpus", [self.physical])))
        try:
            return super().build_merged(round_id, head, lora, params, 0)
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous

    def _rollout(self, request, url, job, written):
        # Position in the secret schedule is execution metadata only. Lower
        # vLLM priority values run first; no prompt, seed or parameter changes.
        priorities = getattr(self, "_liquid_priorities", None)
        if priorities is None:
            return super()._rollout(request, url, job, written)
        original_body = prod_evaluator.chat_body
        def body(model, messages, seed, params):
            result = original_body(model, messages, seed, params)
            result["priority"] = priorities[job[2]]
            return result
        prod_evaluator.chat_body = body
        try:
            with self._liquid_priority_lock:
                return super()._rollout(request, url, job, written)
        finally:
            prod_evaluator.chat_body = original_body

    def _start_one(self, head, params, table, gpu, model=prod_evaluator.NULL_MODEL, base_dir=None):
        """Thin wrapper: prod owns startup, reuse, health and model switching."""
        self._liquid_params = params
        self._liquid_priority_lock = threading.Lock()
        slot = gpu  # always explicit from SoloWorker; no thread-shared slot mode
        if slot >= self.vgpu.slots:
            raise ConfigError(f"liquid slot {slot} is outside its layout")
        job = getattr(self, "_liquid_job", None)
        challenger = (getattr(job, "execution_role", "gate") == "challenger"
                      and self.vgpu == VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))
        original_spawn = self.spawn
        original_clients = self._solo_clients
        if challenger:
            self._solo_clients = CHALLENGER_MAX_NUM_SEQS
        try:
            if challenger:
                argv_for = challenger_server_argv
            else:
                argv_for = lambda argv: [*with_memory_share(argv, self.vgpu.shares[slot]),
                                         "--no-enable-prefix-caching", "--scheduling-policy=priority"]
            verified_base = base_dir or resident_head(self.resident, head)
            self.spawn = lambda argv, env, log: original_spawn(
                argv_for(argv),
                liquid_engine_env(physical_env(prod_evaluator.server_env(slot, self.config.work_dir / f"slot{slot}")),
                                  model_dir=verified_base),
                log.with_name(f"vllm-slot{slot}.log"),
            )
            return super()._start_one(head, params, table, slot, model=model, base_dir=base_dir)
        finally:
            self._solo_clients = original_clients
            self.spawn = original_spawn
