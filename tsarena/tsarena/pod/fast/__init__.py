"""Single-GPU training speed monkeypatches/wrappers for tsarena (A/B-testable behind flags).

All patches live here under ``tsarena/tsarena/pod/fast/`` and are applied in
memory by ``train_wrap.py`` without editing ``v2/``. Every optimization is
disabled by default so baseline vs flagged runs can be A/B-tested cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .attention import AttentionStatus, VALID_ATTN_BACKENDS, install_attention, parse_attn_backend, probe_attention_backends
from .bucketing import BucketStats, bucket_length, enumerate_buckets, install_bucketing, parse_bucket_spec
from .caches import AutotuneDiskCache, DEFAULT_SHARED_CACHE_DIR, apply_cache_env, build_shared_cache_env, install_autotune_disk_cache
from .fusion import FusionStatus, VALID_FUSION_MODES, install_fusion, parse_fusion_mode, probe_liger_support
from .linear_attn import (
    LinearAttnStatus,
    VALID_LINEAR_ATTN_MODES,
    install_linear_attn,
    parse_linear_attn_mode,
    probe_linear_attn_kernels,
)
from .recompute import (
    RecomputeStatus,
    VALID_RECOMPUTE_MODES,
    VALID_SELECTIVE_MODES,
    install_recompute,
    parse_recompute_mode,
    parse_selective_mode,
)
from .varlen_pack import (
    DEFAULT_VARLEN_MAX_TOKENS,
    VarlenPackStatus,
    build_doc_causal_mask,
    build_varlen_inputs,
    install_varlen_pack,
    pack_varlen_bins,
    probe_varlen_support,
)

ENV_BUCKET = "TSARENA_FAST_BUCKET"
ENV_BUCKET_MASK = "TSARENA_FAST_BUCKET_MASK"
ENV_SHARED_CACHE = "TSARENA_FAST_SHARED_CACHE"
ENV_CACHE_DIR = "TSARENA_FAST_CACHE_DIR"
ENV_FUSION = "TSARENA_FAST_FUSION"
ENV_ATTN = "TSARENA_FAST_ATTN"
ENV_LINEAR_ATTN = "TSARENA_FAST_LINEAR_ATTN"
ENV_RECOMPUTE = "TSARENA_FAST_RECOMPUTE"
ENV_RECOMPUTE_SELECTIVE = "TSARENA_FAST_RECOMPUTE_SELECTIVE"
ENV_VARLEN_PACK = "TSARENA_FAST_VARLEN_PACK"
ENV_VARLEN_MAX_TOKENS = "TSARENA_FAST_VARLEN_MAX_TOKENS"


@dataclass(frozen=True)
class FastConfig:
    """Configuration for single-GPU training fast-path flags."""

    bucket: str | None = None
    bucket_mask: str = "causal"
    shared_cache: bool = False
    cache_dir: Path = DEFAULT_SHARED_CACHE_DIR
    fusion: str = "off"
    attn: str = "off"
    linear_attn: str = "off"
    recompute: str = "on"
    recompute_selective: str = "auto"
    varlen_pack: bool = False
    varlen_max_tokens: int = DEFAULT_VARLEN_MAX_TOKENS

    def is_enabled(self) -> bool:
        return bool(
            self.bucket is not None
            or self.shared_cache
            or self.fusion != "off"
            or self.attn != "off"
            or self.linear_attn != "off"
            or self.recompute != "on"
            or self.varlen_pack
        )

    def to_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.bucket is not None:
            env[ENV_BUCKET] = self.bucket
            env[ENV_BUCKET_MASK] = self.bucket_mask
        if self.shared_cache:
            env[ENV_SHARED_CACHE] = "1"
            env[ENV_CACHE_DIR] = str(self.cache_dir)
            env.update(build_shared_cache_env(self.cache_dir))
        if self.fusion != "off":
            env[ENV_FUSION] = self.fusion
        if self.attn != "off":
            env[ENV_ATTN] = self.attn
        if self.linear_attn != "off":
            env[ENV_LINEAR_ATTN] = self.linear_attn
        if self.recompute != "on":
            env[ENV_RECOMPUTE] = self.recompute
            env[ENV_RECOMPUTE_SELECTIVE] = self.recompute_selective
        if self.varlen_pack:
            env[ENV_VARLEN_PACK] = "1"
            env[ENV_VARLEN_MAX_TOKENS] = str(self.varlen_max_tokens)
        return env

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket or "off",
            "bucket_mask": self.bucket_mask,
            "shared_cache": self.shared_cache,
            "cache_dir": str(self.cache_dir),
            "fusion": self.fusion,
            "attn": self.attn,
            "linear_attn": self.linear_attn,
            "recompute": self.recompute,
            "recompute_selective": self.recompute_selective,
            "varlen_pack": self.varlen_pack,
            "varlen_max_tokens": self.varlen_max_tokens,
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "FastConfig":
        src = os.environ if env is None else env
        bucket = parse_bucket_spec(src.get(ENV_BUCKET))
        bucket_mask = (src.get(ENV_BUCKET_MASK) or "causal").strip().lower()
        if bucket_mask not in ("causal", "explicit"):
            raise ValueError(f"invalid {ENV_BUCKET_MASK}: {bucket_mask!r}")
        shared_cache = (src.get(ENV_SHARED_CACHE) or "").strip().lower() in ("1", "true", "yes", "on")
        raw_cache_dir = src.get(ENV_CACHE_DIR)
        cache_dir = Path(raw_cache_dir) if raw_cache_dir else DEFAULT_SHARED_CACHE_DIR
        fusion = parse_fusion_mode(src.get(ENV_FUSION))
        attn = parse_attn_backend(src.get(ENV_ATTN))
        linear_attn = parse_linear_attn_mode(src.get(ENV_LINEAR_ATTN))
        recompute = parse_recompute_mode(src.get(ENV_RECOMPUTE))
        recompute_selective = parse_selective_mode(src.get(ENV_RECOMPUTE_SELECTIVE))
        varlen_pack = (src.get(ENV_VARLEN_PACK) or "").strip().lower() in ("1", "true", "yes", "on")
        raw_vl_max = src.get(ENV_VARLEN_MAX_TOKENS)
        varlen_max_tokens = int(raw_vl_max) if raw_vl_max else DEFAULT_VARLEN_MAX_TOKENS
        return cls(
            bucket=bucket,
            bucket_mask=bucket_mask,
            shared_cache=shared_cache,
            cache_dir=cache_dir,
            fusion=fusion,
            attn=attn,
            linear_attn=linear_attn,
            recompute=recompute,
            recompute_selective=recompute_selective,
            varlen_pack=varlen_pack,
            varlen_max_tokens=varlen_max_tokens,
        )

    @classmethod
    def from_args(cls, args: Any) -> "FastConfig":
        bucket = parse_bucket_spec(getattr(args, "fast_bucket", None))
        bucket_mask = getattr(args, "fast_bucket_mask", "causal") or "causal"
        shared_cache = bool(getattr(args, "fast_shared_cache", False))
        raw_cache_dir = getattr(args, "fast_cache_dir", None)
        cache_dir = Path(raw_cache_dir) if raw_cache_dir else DEFAULT_SHARED_CACHE_DIR
        fusion = parse_fusion_mode(getattr(args, "fast_fusion", "off"))
        attn = parse_attn_backend(getattr(args, "fast_attn", "off"))
        linear_attn = parse_linear_attn_mode(getattr(args, "fast_linear_attn", "off"))
        recompute = parse_recompute_mode(getattr(args, "recompute", getattr(args, "fast_recompute", "on")))
        recompute_selective = parse_selective_mode(getattr(args, "recompute_selective", "auto"))
        varlen_pack = bool(getattr(args, "fast_varlen_pack", False))
        varlen_max_tokens = int(getattr(args, "fast_varlen_max_tokens", DEFAULT_VARLEN_MAX_TOKENS))
        return cls(
            bucket=bucket,
            bucket_mask=bucket_mask,
            shared_cache=shared_cache,
            cache_dir=cache_dir,
            fusion=fusion,
            attn=attn,
            linear_attn=linear_attn,
            recompute=recompute,
            recompute_selective=recompute_selective,
            varlen_pack=varlen_pack,
            varlen_max_tokens=varlen_max_tokens,
        )


def add_fast_args(parser: argparse.ArgumentParser) -> None:
    """Register all single-GPU fast-training CLI flags on an argparse parser."""
    parser.add_argument(
        "--fast-bucket",
        default="off",
        help="Length bucketing spec: off (default), 2048, 4096, step:N, geom, geom:2048:1.25, or list:...",
    )
    parser.add_argument(
        "--fast-bucket-mask",
        choices=["causal", "explicit"],
        default="causal",
        help="Padding mask mode when --fast-bucket is active (default: causal, preserves Flash/cuDNN is_causal=True).",
    )
    parser.add_argument(
        "--fast-shared-cache",
        action="store_true",
        help="Enable shared local NVMe Triton/FLA/Inductor + disk-backed Triton Autotuner cache across processes.",
    )
    parser.add_argument(
        "--fast-cache-dir",
        type=Path,
        default=DEFAULT_SHARED_CACHE_DIR,
        help=f"Shared NVMe cache directory for --fast-shared-cache (default: {DEFAULT_SHARED_CACHE_DIR}).",
    )
    parser.add_argument(
        "--fast-fusion",
        choices=list(VALID_FUSION_MODES),
        default="off",
        help="Elementwise kernel fusion: off (default), auto (liger -> compile-blocks), liger, compile-blocks, compile-all.",
    )
    parser.add_argument(
        "--fast-attn",
        default="off",
        help=f"Force full-attention backend: {', '.join(VALID_ATTN_BACKENDS)} (default: off).",
    )
    parser.add_argument(
        "--fast-linear-attn",
        choices=list(VALID_LINEAR_ATTN_MODES),
        default="off",
        help="Linear-attention (GatedDeltaNet) backend: off (default), fla (force FLA Triton + causal_conv1d), torch, auto.",
    )
    parser.add_argument(
        "--recompute",
        "--fast-recompute",
        dest="recompute",
        choices=list(VALID_RECOMPUTE_MODES),
        default="on",
        help="Activation recompute (gradient checkpointing): on (default, stock Replay), auto (empirical budget + selective), off.",
    )
    parser.add_argument(
        "--recompute-selective",
        choices=list(VALID_SELECTIVE_MODES),
        default="auto",
        help="Selective checkpointing policy when --recompute auto: auto (budget-proportional layers), none, full-attn, linear-attn.",
    )
    parser.add_argument(
        "--fast-varlen-pack",
        action="store_true",
        help="Pack short rows into one varlen document-masked micro-batch (cu_seqlens/doc-mask; default: off).",
    )
    parser.add_argument(
        "--fast-varlen-max-tokens",
        type=int,
        default=DEFAULT_VARLEN_MAX_TOKENS,
        help=f"Max concatenated tokens per varlen micro-batch (default: {DEFAULT_VARLEN_MAX_TOKENS}).",
    )


@dataclass
class FastRuntime:
    """Holds live diagnostics/stats for installed fast patches."""

    config: FastConfig
    autotune_cache: AutotuneDiskCache | None = None
    attention_status: AttentionStatus | None = None
    linear_attn_status: LinearAttnStatus | None = None
    fusion_status: FusionStatus | None = None
    recompute_status: RecomputeStatus | None = None
    varlen_pack_status: VarlenPackStatus | None = None
    bucket_stats: BucketStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "autotune_cache": self.autotune_cache.to_dict() if self.autotune_cache else None,
            "attention": self.attention_status.to_dict() if self.attention_status else None,
            "linear_attn": self.linear_attn_status.to_dict() if self.linear_attn_status else None,
            "fusion": self.fusion_status.to_dict() if self.fusion_status else None,
            "recompute": self.recompute_status.to_dict() if self.recompute_status else None,
            "varlen_pack": self.varlen_pack_status.to_dict() if self.varlen_pack_status else None,
            "bucketing": self.bucket_stats.to_dict() if self.bucket_stats else None,
        }

    def write_meta(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def apply_fast_patches(
    config: FastConfig,
    train_job_mod: Any,
    packing_mod: Any | None = None,
    staged_mod: Any | None = None,
    *,
    compile_backend: str = "inductor",
    compile_fn: Any = None,
    recompute_budget_bytes: int | None = None,
    lm_head_chunk: int | None = None,
) -> FastRuntime:
    """Install all enabled fast patches in safe composition order (before train_wrap telemetry).

    Order:
    1. Shared NVMe cache env + disk-backed Triton/FLA Autotuner cache.
    2. Attention backend (``load_head``, ``Replica.hidden``, ``hidden_batch``, ``Replay.backward``).
    3. Elementwise fusion (``add_lora``, fused chunked ``lm_head -> logprob``, ``token_scores``).
    4. Adaptive recompute (``keep_one_graph``, ``Replica.hidden``, ``hidden_batch``).
    5. Length bucketing (outermost on ``Replica.hidden`` / ``hidden_batch`` so padding wraps
       recompute and attention, while ``train_wrap`` wraps outside bucketing to count real tokens).
    """
    rt = FastRuntime(config=config)
    if not config.is_enabled():
        return rt

    if config.shared_cache:
        apply_cache_env(config.cache_dir)
        rt.autotune_cache = install_autotune_disk_cache(config.cache_dir)

    if config.attn != "off":
        rt.attention_status = install_attention(
            train_job_mod,
            packing_mod=packing_mod,
            backend=config.attn,
        )

    if config.linear_attn != "off":
        rt.linear_attn_status = install_linear_attn(
            train_job_mod,
            mode=config.linear_attn,
        )

    if config.fusion != "off":
        fusion_kwargs: dict[str, Any] = {
            "packing_mod": packing_mod,
            "staged_mod": staged_mod,
            "mode": config.fusion,
            "compile_backend": compile_backend,
            "compile_fn": compile_fn,
        }
        if lm_head_chunk is not None:
            fusion_kwargs["lm_head_chunk"] = lm_head_chunk
        rt.fusion_status = install_fusion(train_job_mod, **fusion_kwargs)

    if config.recompute != "on":
        rt.recompute_status = install_recompute(
            train_job_mod,
            packing_mod=packing_mod,
            mode=config.recompute,
            selective=config.recompute_selective,
            budget_bytes=recompute_budget_bytes,
        )

    if config.varlen_pack:
        rt.varlen_pack_status = install_varlen_pack(
            train_job_mod,
            packing_mod=packing_mod,
            max_tokens=config.varlen_max_tokens,
        )

    if config.bucket is not None:
        rt.bucket_stats = install_bucketing(
            train_job_mod,
            packing_mod=packing_mod,
            spec=config.bucket,
            mask_mode=config.bucket_mask,
        )

    return rt


__all__ = [
    "AttentionStatus",
    "AutotuneDiskCache",
    "BucketStats",
    "DEFAULT_SHARED_CACHE_DIR",
    "FastConfig",
    "FastRuntime",
    "FusionStatus",
    "RecomputeStatus",
    "VALID_ATTN_BACKENDS",
    "VALID_FUSION_MODES",
    "VALID_RECOMPUTE_MODES",
    "add_fast_args",
    "apply_cache_env",
    "apply_fast_patches",
    "bucket_length",
    "build_shared_cache_env",
    "enumerate_buckets",
    "install_attention",
    "install_autotune_disk_cache",
    "install_bucketing",
    "install_fusion",
    "install_recompute",
    "parse_attn_backend",
    "parse_bucket_spec",
    "parse_fusion_mode",
    "parse_recompute_mode",
    "probe_attention_backends",
    "probe_liger_support",
]
