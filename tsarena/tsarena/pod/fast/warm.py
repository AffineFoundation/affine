"""Pre-warm all length buckets once at node boot into shared local NVMe caches.

Populates ``TRITON_CACHE_DIR``, ``TORCHINDUCTOR_CACHE_DIR``, ``FLA_CACHE_DIR``,
and the disk-backed Triton/FLA ``Autotuner`` cache for every bucket length so
the first training pass of a fresh process hits cached kernels/plans at
repeated-pass speed.

Usage:
    python -m tsarena.pod.fast.warm \\
      --base /root/liq/fleet/shared/cache/<base_hash> \\
      --fast-bucket 2048 --min-len 2048 --max-len 45056 \\
      --fast-cache-dir /root/ts/cache/fast-shared \\
      --fast-fusion auto --fast-attn auto
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from . import (
    DEFAULT_SHARED_CACHE_DIR,
    FastConfig,
    VALID_ATTN_BACKENDS,
    VALID_FUSION_MODES,
    apply_cache_env,
    apply_fast_patches,
    enumerate_buckets,
    parse_attn_backend,
    parse_bucket_spec,
    parse_fusion_mode,
)

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def resolve_warm_buckets(
    *,
    bucket_spec: str | None,
    buckets_csv: str | None = None,
    min_len: int = 2048,
    max_len: int = 45056,
) -> list[int]:
    """Return sorted distinct bucket lengths to pre-warm."""
    if buckets_csv:
        vals = sorted({int(x.strip()) for x in buckets_csv.split(",") if x.strip()})
        if not vals or vals[0] < 1:
            raise ValueError(f"invalid --buckets: {buckets_csv!r}")
        return vals
    spec = parse_bucket_spec(bucket_spec)
    if spec is None:
        raise ValueError("warm requires either --fast-bucket <spec> or --buckets <csv>")
    return enumerate_buckets(spec, min_len=min_len, max_len=max_len)


def _cuda_sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize(device)


def warm_buckets(
    *,
    base_dir: Path | str,
    buckets: Sequence[int],
    fast_config: FastConfig,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    rank: int = 16,
    alpha: int = 32,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    train_job_mod: Any | None = None,
    packing_mod: Any | None = None,
    compile_backend: str = "inductor",
    compile_fn: Any = None,
    moe_lora_targets: str = "attn+experts",
) -> dict[str, Any]:
    """Load the model once and run no_grad + forward/backward for every bucket length."""
    if fast_config.shared_cache:
        apply_cache_env(fast_config.cache_dir)

    import torch

    if train_job_mod is None:
        from sn120_v2.gpu import train_job as train_job_mod
    if packing_mod is None:
        try:
            from sn120_v2.gpu import packing as packing_mod
        except ImportError:
            packing_mod = None

    from tsarena.moe_lora import install_moe_train_patches

    install_moe_train_patches(train_job_mod, moe_lora_targets=moe_lora_targets)

    rt = apply_fast_patches(
        fast_config,
        train_job_mod,
        packing_mod=packing_mod,
        compile_backend=compile_backend,
        compile_fn=compile_fn,
    )

    if hasattr(train_job_mod, "one_thread_in_the_tuner"):
        train_job_mod.one_thread_in_the_tuner()

    class _WarmRecipe:
        pass

    recipe = _WarmRecipe()
    recipe.rank = int(rank)
    recipe.alpha = int(alpha)
    recipe.target_modules = tuple(target_modules)
    recipe.pack = 0

    t_load0 = time.monotonic()
    replica = train_job_mod.Replica(str(base_dir), device, dtype, recipe, 0)
    _cuda_sync(device)
    load_s = round(time.monotonic() - t_load0, 3)

    per_bucket: list[dict[str, Any]] = []
    t_all0 = time.monotonic()
    for length in sorted({int(b) for b in buckets}):
        ids = [1] * length

        # 1) Warm score_old (no_grad forward).
        _cuda_sync(device)
        t0 = time.monotonic()
        with torch.no_grad():
            _ = replica.hidden(ids)
        _cuda_sync(device)
        score_s = round(time.monotonic() - t0, 3)

        # 2) Warm train_rows (forward + Replay backward).
        _cuda_sync(device)
        t1 = time.monotonic()
        out = replica.hidden(ids)
        out.float().square().sum().backward()
        for w in replica.weights:
            w.grad = None
        _cuda_sync(device)
        train_s = round(time.monotonic() - t1, 3)

        per_bucket.append(
            {
                "length": length,
                "score_old_s": score_s,
                "train_s": train_s,
            }
        )

    total_warm_s = round(time.monotonic() - t_all0, 3)
    return {
        "base_dir": str(base_dir),
        "device": device,
        "dtype": dtype,
        "load_s": load_s,
        "total_warm_s": total_warm_s,
        "buckets": per_bucket,
        "fast": rt.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tsarena.pod.fast.warm")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--code", type=Path, default=Path("/root/ts/code"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--fast-bucket", default="2048")
    parser.add_argument("--fast-bucket-mask", choices=["causal", "explicit"], default="causal")
    parser.add_argument("--buckets", help="Explicit comma-separated bucket lengths (overrides --fast-bucket enumeration).")
    parser.add_argument("--min-len", type=int, default=2048)
    parser.add_argument("--max-len", type=int, default=45056)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--fast-cache-dir", type=Path, default=DEFAULT_SHARED_CACHE_DIR)
    parser.add_argument("--fast-fusion", choices=list(VALID_FUSION_MODES), default="off")
    parser.add_argument("--fast-attn", default="off", help=f"Attention backend: {', '.join(VALID_ATTN_BACKENDS)}")
    parser.add_argument(
        "--moe-lora-targets",
        choices=["attn", "attn+experts"],
        default="attn+experts",
        help="MoE LoRA target set: attn or attn+experts (no-op for 9B dense).",
    )
    parser.add_argument("--out", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    a = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    # Apply cache env BEFORE importing torch/triton/fla.
    apply_cache_env(a.fast_cache_dir)

    buckets = resolve_warm_buckets(
        bucket_spec=a.fast_bucket,
        buckets_csv=a.buckets,
        min_len=a.min_len,
        max_len=a.max_len,
    )
    cfg = FastConfig(
        bucket=parse_bucket_spec(a.fast_bucket),
        bucket_mask=a.fast_bucket_mask,
        shared_cache=True,
        cache_dir=a.fast_cache_dir,
        fusion=parse_fusion_mode(a.fast_fusion),
        attn=parse_attn_backend(a.fast_attn),
    )
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = warm_buckets(
        base_dir=a.base,
        buckets=buckets,
        fast_config=cfg,
        device=device,
        dtype=a.dtype,
        rank=a.rank,
        alpha=a.alpha,
        moe_lora_targets=a.moe_lora_targets,
    )
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == "__main__":
    main()
