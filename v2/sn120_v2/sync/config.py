"""Configuration dataclasses for the shadow synchronous parallel eval server."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Default live Qwen4-35B-A3B king head constants (shadow read-only defaults).
DEFAULT_KING_HEAD_VERSION = "1cde121726b82ae2d2e96d5ab4d7445649272862b20f31b5089eed3cb193b57f"
DEFAULT_BASE_HASH = "788e24b506cf6abb7dacb892b331fcb3c22b60294a32f721a2d356c70614b8ac"
DEFAULT_FP32_MASTER_DIGEST = "3195f6ea2bc60ad5ceba1159ee9803d366c9f18b3ea5fa860deb06d56108f37c"
DEFAULT_CACHE_ROOT = "/root/liq/fleet/shared/cache"
DEFAULT_RESERVE_DIR = "/root/liq/reserve-live"
DEFAULT_STAGE_DIR = "/tmp/sn120_sync_stage"
DEFAULT_VLLM_PYTHON = "/root/liq/venv/bin/python"

LAYOUT_STATIC = "static_per_gpu"       # Layout A: 1 model per GPU, static task split
LAYOUT_SHARED = "shared_multilora"     # Layout B: multi-LoRA on all GPUs + 1 shared work-stealing queue
LAYOUT_HYBRID = "hybrid"               # Hybrid: G GPU groups, each serving a subset of LoRAs + king
VALID_LAYOUTS = (LAYOUT_STATIC, LAYOUT_SHARED, LAYOUT_HYBRID)

QUEUE_TASK_MAJOR = "task_major"        # All models for task 0, then task 1, ... (prefix-cache friendly)
QUEUE_MODEL_MAJOR = "model_major"      # All tasks for model 0, then model 1, ...
QUEUE_INTERLEAVED = "interleaved"      # Interleave king with challengers per task
VALID_QUEUE_ORDERS = (QUEUE_TASK_MAJOR, QUEUE_MODEL_MAJOR, QUEUE_INTERLEAVED)


@dataclass(frozen=True)
class ScoringConfig:
    """Single-pass winner-take-all convex scoring & exponential decay parameters."""

    z: float = 1.5
    p: float = 1.5
    half_life_hours: float = 12.0
    burn_uid: int = 0
    min_paired_tasks: int = 2

    def __post_init__(self) -> None:
        if self.z < 0:
            raise ValueError("z must be >= 0")
        if self.p <= 0:
            raise ValueError("p must be > 0")
        if self.half_life_hours <= 0:
            raise ValueError("half_life_hours must be > 0")
        if self.min_paired_tasks < 2:
            raise ValueError("min_paired_tasks must be >= 2")


@dataclass(frozen=True)
class VllmServeConfig:
    """vLLM serving flags matching the live Qwen4-35B-A3B 8xB300 deployment."""

    python_bin: str = DEFAULT_VLLM_PYTHON
    stage_dir: str = DEFAULT_STAGE_DIR
    first_port: int = 8200
    dtype: str = "bfloat16"
    kv_cache_dtype: str = "nvfp4"
    max_model_len: int = 69632
    max_output_tokens: int = 65536
    max_num_seqs: int = 512
    max_lora_rank: int = 16
    max_loras: int = 8
    gpu_memory_utilization: float = 0.90
    reasoning_parser: str = "qwen4"
    tool_call_parser: str = "qwen4"
    indexer_kv_dtype: str = "fp8"
    scheduling_policy: str = "priority"
    enable_prefix_caching: bool = True
    enable_auto_tool_choice: bool = True
    trust_remote_code: bool = True
    # MTP is intentionally disabled because it fails during LoRA profiling on Qwen4.
    cudagraph_capture_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512)
    start_timeout_s: float = 600.0
    request_timeout_s: float = 1800.0
    request_retries: int = 2
    keep_warm_between_rounds: bool = True
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20


@dataclass(frozen=True)
class SyncConfig:
    """Top-level configuration for a shadow synchronous eval server."""

    work_dir: Path
    cache_root: Path = Path(DEFAULT_CACHE_ROOT)
    reserve_dir: Path = Path(DEFAULT_RESERVE_DIR)
    king_head_version: str = DEFAULT_KING_HEAD_VERSION
    base_hash: str = DEFAULT_BASE_HASH
    fp32_master_digest: str = DEFAULT_FP32_MASTER_DIGEST

    # Round shape
    n_gpus: int = 8
    max_candidates: int = 7
    n_tasks: int = 1000
    samples_per_task: int = 1
    eval_budget_s: float | None = None  # None = run all n_tasks; >0 = wall-clock cap (e.g. 5400s)
    train_timeout_s: float = 1800.0
    lora_rank: int = 8

    # Scheduler & throughput tuning
    layout: str = LAYOUT_SHARED
    hybrid_groups: int = 2
    queue_order: str = QUEUE_TASK_MAJOR
    client_concurrency_per_gpu: int = 512
    adaptive_concurrency: bool = False
    min_concurrency_per_gpu: int = 64
    max_concurrency_per_gpu: int = 640
    kv_high_water: float = 0.88
    kv_low_water: float = 0.75
    metrics_poll_interval_s: float = 5.0

    # Promotion & shadow safety
    promotion_mode: str = "plan_only"  # "plan_only" or "fold"
    skip_train: bool = False
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    vllm: VllmServeConfig = field(default_factory=VllmServeConfig)

    def __post_init__(self) -> None:
        if self.n_gpus < 1:
            raise ValueError("n_gpus must be >= 1")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if self.n_tasks < 1:
            raise ValueError("n_tasks must be >= 1")
        if self.samples_per_task < 1:
            raise ValueError("samples_per_task must be >= 1")
        if self.layout not in VALID_LAYOUTS:
            raise ValueError(f"layout must be one of {VALID_LAYOUTS}, got {self.layout!r}")
        if self.queue_order not in VALID_QUEUE_ORDERS:
            raise ValueError(f"queue_order must be one of {VALID_QUEUE_ORDERS}, got {self.queue_order!r}")
        if self.hybrid_groups < 1:
            raise ValueError("hybrid_groups must be >= 1")
        if self.promotion_mode not in ("plan_only", "fold"):
            raise ValueError("promotion_mode must be 'plan_only' or 'fold'")

    @property
    def base_model_dir(self) -> Path:
        return self.cache_root / self.base_hash

    @property
    def fp32_master_dir(self) -> Path:
        return self.cache_root / self.fp32_master_digest

    def to_dict(self) -> dict[str, Any]:
        raw = dataclasses.asdict(self)
        for key in ("work_dir", "cache_root", "reserve_dir"):
            raw[key] = str(raw[key])
        return raw

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)
