"""Standalone single-GPU PyTorch profiler for v2 GRPO LoRA training.

Usage (on pod):
    python profile_train.py \\
      --batch SEATDIR --base DIR --contract mining.json \\
      --code DIR --gpu 0 --rows 4 --out DIR

Builds the job via ``run_pod.make_job``, encodes rows like ``train_job``,
constructs one ``Replica`` on ``--gpu``, warms up Triton/CUDA handles, and
measures both unprofiled wall time and ``torch.profiler`` (CPU + CUDA,
``record_shapes=False``) breakdowns for:
  (a) ``score_old`` on the selected rows
  (b) one ``train_rows`` call on the same rows

Outputs under ``--out``:
  - ``profile.txt``: runtime/kernel diagnostics + top-40 key_averages tables
    sorted by self CUDA time for (a) and (b)
  - ``trace_score_old.json`` and ``trace_train_rows.json``: Chrome traces
  - ``summary.json``: tokens/s, TF32/attention/FLA/causal_conv1d diagnostics,
    per-component CUDA time shares, and idle/gap time
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Sequence

COMPONENTS = (
    "lm_head",
    "token_scores",
    "attention",
    "linear_attention",
    "dense_gemm",
    "lora_gemm",
    "elementwise",
    "memcpy",
    "other",
)

SCOPE_LM_HEAD = "tsarena::lm_head"
SCOPE_TOKEN_SCORES = "tsarena::token_scores"
SCOPE_LORA_GEMM = "tsarena::lora_gemm"
SCOPE_LINEAR_ATTN = "tsarena::linear_attention"

_MEMCPY_PATTERNS = (
    "memcpy",
    "memset",
    "cudamemcpy",
    "cudamemset",
)

_LINEAR_ATTN_PATTERNS = (
    "chunk_gated_delta",
    "gated_delta",
    "fused_recurrent_gated_delta",
    "causal_conv1d",
    "l2norm_fwd",
    "l2norm_bwd",
    "solve_tril",
    "recompute_w_u",
    "prepare_wy",
    "chunk_scaled_dot_kkt",
    "chunk_local_cumsum",
    "fused_gdn_gating",
    "fused_rms_norm_gated",
    "chunk_fwd_h",
    "chunk_bwd_dh",
    "chunk_fwd_o",
    "chunk_bwd_dqkwg",
    "chunk_bwd_dv",
    "fla::",
    "fla_",
)

_ATTENTION_PATTERNS = (
    "flash_fwd",
    "flash_bwd",
    "flash_att",
    "flashattention",
    "pytorch_flash",
    "fmha",
    "sdpa",
    "scaled_dot_product",
    "efficient_attention",
    "cutlassf",
    "cutlassb",
    "cudnn_generated_fort_native_sdpa",
)

_TOKEN_SCORES_PATTERNS = (
    "topk",
    "radix_sort",
    "deviceradixsort",
    "devicesegmentedradixsort",
    "bitonic_sort",
    "aten::sort",
    "softmax",
    "log_softmax",
    "cumsum",
    "devicescan",
    "inclusive_scan",
    "logsumexp",
    "aten::gather",
    "gather_kernel",
)

_GEMM_OP_PATTERNS = (
    "aten::mm",
    "aten::addmm",
    "aten::bmm",
    "aten::linear",
    "aten::matmul",
    "mmbackward",
    "addmmbackward",
    "bmmbackward",
)

_GEMM_KERNEL_PATTERNS = (
    "gemm",
    "nvjet",
    "cutlass",
    "cublas",
    "xmma",
    "splitk",
    "tcgen05",
    "sgemm",
    "hgemm",
    "dgemm",
    "bf16gemm",
    "cublaslt",
    "wgrad",
    "dgrad",
)

_ELEMENTWISE_PATTERNS = (
    "elementwise",
    "reduce_kernel",
    "rms_norm",
    "layer_norm",
    "norm_kernel",
    "silu",
    "gelu",
    "rotary",
    "rope",
    "catarray",
    "masked_fill",
    "index_",
    "scatter",
    "aten::to",
    "aten::_to_copy",
    "aten::copy_",
    "aten::mul",
    "aten::add",
    "aten::sub",
    "aten::div",
    "aten::exp",
    "aten::clamp",
    "aten::maximum",
    "aten::pow",
    "aten::sqrt",
    "aten::sum",
    "aten::mean",
    "aten::where",
    "aten::cat",
    "aten::fill",
    "copy_kernel",
    "cast",
    "fill_kernel",
)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def _setup_code_path(code_dir: Path) -> None:
    paths = [str(code_dir / "v2"), str(code_dir / "tsarena")]
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    merged = paths + [p for p in parts if p not in paths]
    os.environ["PYTHONPATH"] = os.pathsep.join(merged)


def _matches_any(text: str, patterns: Sequence[str]) -> bool:
    return any(p in text for p in patterns)


def _is_gemm(kernel_low: str, op_low: str) -> bool:
    return _matches_any(op_low, _GEMM_OP_PATTERNS) or _matches_any(kernel_low, _GEMM_KERNEL_PATTERNS)


def classify_kernel(kernel_name: str, cpu_op_name: str = "", scopes: Sequence[str] = ()) -> str:
    """Classify one CUDA kernel execution into a named component bucket."""
    k = (kernel_name or "").lower()
    op = (cpu_op_name or "").lower()
    scope_set = set(scopes)

    if _matches_any(k, _MEMCPY_PATTERNS):
        return "memcpy"
    if SCOPE_LM_HEAD in scope_set:
        return "lm_head"
    if SCOPE_LORA_GEMM in scope_set:
        return "lora_gemm" if _is_gemm(k, op) else "elementwise"
    if SCOPE_TOKEN_SCORES in scope_set:
        return "token_scores"
    if SCOPE_LINEAR_ATTN in scope_set or _matches_any(k, _LINEAR_ATTN_PATTERNS) or _matches_any(op, _LINEAR_ATTN_PATTERNS):
        return "linear_attention"
    if _matches_any(k, _ATTENTION_PATTERNS) or _matches_any(op, _ATTENTION_PATTERNS):
        return "attention"
    if _matches_any(k, _TOKEN_SCORES_PATTERNS) or _matches_any(op, _TOKEN_SCORES_PATTERNS):
        return "token_scores"
    if _is_gemm(k, op):
        return "dense_gemm"
    if _matches_any(k, _ELEMENTWISE_PATTERNS) or _matches_any(op, _ELEMENTWISE_PATTERNS):
        return "elementwise"
    return "other"


def _self_cuda_us(evt: Any) -> float:
    for attr in ("self_device_time_total", "self_cuda_time_total"):
        val = getattr(evt, attr, None)
        if val is not None:
            return float(val)
    return 0.0


def _cuda_total_us(evt: Any) -> float:
    for attr in ("device_time_total", "cuda_time_total"):
        val = getattr(evt, attr, None)
        if val is not None:
            return float(val)
    return 0.0


def _is_cuda_event(evt: Any) -> bool:
    dev = getattr(evt, "device_type", None)
    if dev is None:
        return False
    name = getattr(dev, "name", str(dev)).upper()
    return "CUDA" in name


def _ancestor_scopes(evt: Any) -> tuple[str, ...]:
    scopes: list[str] = []
    cur = evt
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = getattr(cur, "name", "") or ""
        if name.startswith("tsarena::"):
            scopes.append(name)
        cur = getattr(cur, "cpu_parent", None)
    return tuple(scopes)


def _format_key_averages_table(key_avgs: Any, row_limit: int = 40) -> str:
    for sort_key in ("self_device_time_total", "self_cuda_time_total"):
        try:
            return key_avgs.table(sort_by=sort_key, row_limit=row_limit)
        except Exception:
            continue
    return key_avgs.table(row_limit=row_limit)


def summarize_profiler(
    prof: Any,
    wall_s: float,
    total_tokens: int,
    output_tokens: int,
    trained_tokens: int | None = None,
    row_limit: int = 40,
) -> tuple[dict[str, Any], str]:
    """Summarize a finished torch.profiler.profile object into component shares + top table."""
    key_avgs = prof.key_averages()
    table_str = _format_key_averages_table(key_avgs, row_limit=row_limit)

    cuda_avgs = [e for e in key_avgs if _is_cuda_event(e)]
    cpu_avgs = [e for e in key_avgs if not _is_cuda_event(e)]

    scope_us: dict[str, float] = {}
    for e in cpu_avgs:
        name = getattr(e, "key", None) or getattr(e, "name", "") or ""
        if name.startswith("tsarena::"):
            scope_us[name] = scope_us.get(name, 0.0) + _cuda_total_us(e)

    total_cuda_from_avgs_us = sum(_self_cuda_us(e) for e in cuda_avgs)
    if total_cuda_from_avgs_us <= 0.0:
        total_cuda_from_avgs_us = sum(_self_cuda_us(e) for e in cpu_avgs)

    buckets_us: dict[str, float] = {k: 0.0 for k in COMPONENTS}
    attribution_mode = "key_averages"

    # Prefer event-tree attribution so GEMMs launched inside tsarena::lm_head /
    # tsarena::lora_gemm / tsarena::token_scores are attributed directly.
    raw_events = None
    try:
        raw_events = prof.events()
    except Exception:
        raw_events = None

    tree_buckets: dict[str, float] = {k: 0.0 for k in COMPONENTS}
    tree_total_us = 0.0
    if raw_events:
        for evt in raw_events:
            if _is_cuda_event(evt):
                continue
            kernels = getattr(evt, "kernels", None) or ()
            if not kernels:
                continue
            scopes = _ancestor_scopes(evt)
            op_name = getattr(evt, "name", "") or ""
            for k in kernels:
                dur = float(getattr(k, "duration", 0.0) or 0.0)
                if dur <= 0.0:
                    continue
                bucket = classify_kernel(getattr(k, "name", "") or "", op_name, scopes)
                tree_buckets[bucket] += dur
                tree_total_us += dur

    use_tree = (
        tree_total_us > 0.0
        and (
            total_cuda_from_avgs_us <= 0.0
            or 0.90 <= (tree_total_us / total_cuda_from_avgs_us) <= 1.10
        )
    )
    if use_tree:
        buckets_us = tree_buckets
        total_cuda_us = tree_total_us
        attribution_mode = "event_tree"
    else:
        source = cuda_avgs if cuda_avgs else cpu_avgs
        for e in source:
            dur = _self_cuda_us(e)
            if dur <= 0.0:
                continue
            name = getattr(e, "key", None) or getattr(e, "name", "") or ""
            bucket = classify_kernel(name, "" if cuda_avgs else name)
            buckets_us[bucket] += dur
        total_cuda_us = sum(buckets_us.values())
        # Carve out lm_head and lora_gemm from dense_gemm using scope totals if available.
        for scope_key, bucket_key in ((SCOPE_LM_HEAD, "lm_head"), (SCOPE_LORA_GEMM, "lora_gemm")):
            scoped = scope_us.get(scope_key, 0.0)
            if scoped > 0.0 and buckets_us[bucket_key] == 0.0:
                take = min(scoped, buckets_us["dense_gemm"])
                buckets_us["dense_gemm"] -= take
                buckets_us[bucket_key] += take

    total_cuda_s = total_cuda_us / 1e6
    idle_gap_s = max(0.0, wall_s - total_cuda_s)
    wall_denom = wall_s if wall_s > 0 else 1e-12
    cuda_denom = total_cuda_s if total_cuda_s > 0 else 1e-12

    components: dict[str, dict[str, float]] = {}
    for comp in COMPONENTS:
        comp_s = buckets_us[comp] / 1e6
        components[comp] = {
            "time_ms": round(comp_s * 1e3, 3),
            "share_of_wall": round(comp_s / wall_denom, 6),
            "share_of_cuda": round(comp_s / cuda_denom, 6) if total_cuda_s > 0 else 0.0,
        }
    components["idle_gap"] = {
        "time_ms": round(idle_gap_s * 1e3, 3),
        "share_of_wall": round(idle_gap_s / wall_denom, 6),
        "share_of_cuda": 0.0,
    }

    sorted_avgs = sorted(key_avgs, key=_self_cuda_us, reverse=True)[:row_limit]
    top_ops = [
        {
            "name": getattr(e, "key", None) or getattr(e, "name", ""),
            "device_type": str(getattr(e, "device_type", "")),
            "count": int(getattr(e, "count", 0)),
            "self_cuda_ms": round(_self_cuda_us(e) / 1e3, 3),
            "cuda_total_ms": round(_cuda_total_us(e) / 1e3, 3),
            "self_cpu_ms": round(float(getattr(e, "self_cpu_time_total", 0.0) or 0.0) / 1e3, 3),
        }
        for e in sorted_avgs
    ]

    summary: dict[str, Any] = {
        "wall_s": round(wall_s, 4),
        "total_cuda_kernel_s": round(total_cuda_s, 4),
        "idle_gap_s": round(idle_gap_s, 4),
        "idle_gap_share": round(idle_gap_s / wall_denom, 6),
        "attribution_mode": attribution_mode,
        "total_tokens": int(total_tokens),
        "output_tokens": int(output_tokens),
        "tokens_s": round(total_tokens / wall_denom, 2),
        "output_tokens_s": round(output_tokens / wall_denom, 2),
        "components": components,
        "scopes_cuda_ms": {k: round(v / 1e3, 3) for k, v in sorted(scope_us.items())},
        "top_ops": top_ops,
    }
    if trained_tokens is not None:
        summary["trained_tokens"] = int(trained_tokens)
        summary["trained_tokens_s"] = round(trained_tokens / wall_denom, 2)
    return summary, table_str


class KernelInstrumentation:
    """Wrap FLA chunk_gated_delta_rule and causal_conv1d functions with call counters."""

    _TARGET_SPECS = (
        ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
        ("fla.ops.gated_delta_rule.chunk", "chunk_gated_delta_rule"),
        ("fla.ops.gated_delta_rule", "fused_recurrent_gated_delta_rule"),
        ("causal_conv1d", "causal_conv1d_fn"),
        ("causal_conv1d", "causal_conv1d_update"),
        ("causal_conv1d.causal_conv1d_interface", "causal_conv1d_fn"),
        ("causal_conv1d.causal_conv1d_interface", "causal_conv1d_update"),
    )

    _MODEL_ATTRS = (
        "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "torch_causal_conv1d_update",
    )

    def __init__(self, profiler_record_fn: Callable[[str], Any] | None = None) -> None:
        self._record_fn = profiler_record_fn
        self.counts: Counter[str] = Counter()
        self.imports: dict[str, dict[str, Any]] = {}
        self.resolved_bindings: dict[str, list[str]] = {}
        self._wrapped_by_id: dict[int, Callable[..., Any]] = {}

    def _classify_fn(self, attr_name: str, fn: Callable[..., Any]) -> str:
        mod = (getattr(fn, "__module__", "") or "").lower()
        qual = (getattr(fn, "__qualname__", "") or getattr(fn, "__name__", "") or "").lower()
        if "conv1d" in attr_name or "conv1d" in qual:
            if mod.startswith("causal_conv1d"):
                return "causal_conv1d_update" if "update" in attr_name or "update" in qual else "causal_conv1d_fn"
            return "torch_fallback_causal_conv1d"
        if mod.startswith("fla"):
            if "recurrent" in attr_name or "recurrent" in qual:
                return "fla_fused_recurrent_gated_delta_rule"
            return "fla_chunk_gated_delta_rule"
        return "torch_fallback_gated_delta_rule"

    def _wrap_fn(self, attr_name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        if getattr(fn, "_tsarena_prof_wrapped", False):
            return fn
        orig_id = id(fn)
        if orig_id in self._wrapped_by_id:
            return self._wrapped_by_id[orig_id]
        bucket = self._classify_fn(attr_name, fn)
        record_fn = self._record_fn
        counts = self.counts

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            counts[bucket] += 1
            ctx = record_fn(SCOPE_LINEAR_ATTN) if record_fn is not None else nullcontext()
            with ctx:
                return fn(*args, **kwargs)

        wrapped._tsarena_prof_wrapped = True  # type: ignore[attr-defined]
        wrapped._tsarena_prof_orig = fn  # type: ignore[attr-defined]
        self._wrapped_by_id[orig_id] = wrapped
        return wrapped

    def wrap_imports(self) -> None:
        """Import and wrap fla and causal_conv1d before transformers loads the model."""
        for pkg in ("fla", "causal_conv1d"):
            try:
                mod = importlib.import_module(pkg)
                self.imports[pkg] = {"available": True, "version": getattr(mod, "__version__", "unknown")}
            except Exception as exc:
                self.imports[pkg] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

        for mod_name, attr in self._TARGET_SPECS:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
            fn = getattr(mod, attr, None)
            if callable(fn):
                setattr(mod, attr, self._wrap_fn(attr, fn))

    def wrap_model(self, model: Any) -> None:
        """Inspect and wrap loaded transformers model modules and instance bindings."""
        # 1. Wrap module-level references in loaded transformers.models.* modules.
        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not mod_name.startswith("transformers.models."):
                continue
            for attr in self._MODEL_ATTRS:
                fn = getattr(mod, attr, None)
                if callable(fn):
                    setattr(mod, attr, self._wrap_fn(attr, fn))

        # 2. Inspect and wrap instance-level bindings on decoder modules.
        bindings: dict[str, set[str]] = {}
        for submod in model.modules():
            for attr in self._MODEL_ATTRS:
                if attr not in getattr(submod, "__dict__", {}):
                    continue
                fn = submod.__dict__[attr]
                if not callable(fn):
                    if fn is None:
                        bindings.setdefault(attr, set()).add("None")
                    continue
                orig = getattr(fn, "_tsarena_prof_orig", fn)
                desc = f"{getattr(orig, '__module__', '?')}.{getattr(orig, '__qualname__', getattr(orig, '__name__', '?'))}"
                bindings.setdefault(attr, set()).add(desc)
                submod.__dict__[attr] = self._wrap_fn(attr, fn)

        self.resolved_bindings = {k: sorted(v) for k, v in sorted(bindings.items())}

    def reset(self) -> None:
        self.counts.clear()

    def snapshot(self) -> dict[str, Any]:
        c = dict(self.counts)
        return {
            "counts": c,
            "fla_chunk_gated_delta_rule_used": c.get("fla_chunk_gated_delta_rule", 0) > 0,
            "fla_fused_recurrent_gated_delta_rule_used": c.get("fla_fused_recurrent_gated_delta_rule", 0) > 0,
            "causal_conv1d_used": (c.get("causal_conv1d_fn", 0) + c.get("causal_conv1d_update", 0)) > 0,
            "torch_fallback_gated_delta_rule_used": c.get("torch_fallback_gated_delta_rule", 0) > 0,
            "torch_fallback_causal_conv1d_used": c.get("torch_fallback_causal_conv1d", 0) > 0,
        }


def install_profiler_scopes(replica: Any, train_job_mod: Any, packing_mod: Any, torch_mod: Any) -> Callable[[], None]:
    """Wrap lm_head, token_scores, and LoraLinear with torch.profiler.record_function."""
    record_fn = torch_mod.profiler.record_function
    head = replica.model.get_output_embeddings()
    orig_head_forward = head.forward
    orig_token_scores = train_job_mod.token_scores
    orig_packing_token_scores = getattr(packing_mod, "token_scores", None)
    orig_lora_forward = train_job_mod.LoraLinear.forward
    bwd_stack: list[Any] = []
    hook_handles: list[Any] = []

    @functools.wraps(orig_head_forward)
    def wrapped_head_forward(*args: Any, **kwargs: Any) -> Any:
        with record_fn(SCOPE_LM_HEAD):
            return orig_head_forward(*args, **kwargs)

    @functools.wraps(orig_token_scores)
    def wrapped_token_scores(*args: Any, **kwargs: Any) -> Any:
        with record_fn(SCOPE_TOKEN_SCORES):
            return orig_token_scores(*args, **kwargs)

    @functools.wraps(orig_lora_forward)
    def wrapped_lora_forward(self: Any, x: Any) -> Any:
        with record_fn(SCOPE_LORA_GEMM):
            low = torch_mod.nn.functional.linear(
                torch_mod.nn.functional.linear(x, self.lora_A.to(x.dtype)),
                self.lora_B.to(x.dtype),
            )
        return self.base(x) + low * self.scale

    def _head_bwd_pre(_mod: Any, _grad_output: Any) -> None:
        ctx = record_fn(SCOPE_LM_HEAD)
        ctx.__enter__()
        bwd_stack.append(ctx)

    def _head_bwd_post(_mod: Any, _grad_input: Any, _grad_output: Any) -> None:
        if bwd_stack:
            ctx = bwd_stack.pop()
            ctx.__exit__(None, None, None)

    head.forward = wrapped_head_forward
    train_job_mod.token_scores = wrapped_token_scores
    if orig_packing_token_scores is not None:
        packing_mod.token_scores = wrapped_token_scores
    train_job_mod.LoraLinear.forward = wrapped_lora_forward
    try:
        hook_handles.append(head.register_full_backward_pre_hook(_head_bwd_pre))
        hook_handles.append(head.register_full_backward_hook(_head_bwd_post))
    except Exception:
        pass

    def restore() -> None:
        head.forward = orig_head_forward
        train_job_mod.token_scores = orig_token_scores
        if orig_packing_token_scores is not None:
            packing_mod.token_scores = orig_packing_token_scores
        train_job_mod.LoraLinear.forward = orig_lora_forward
        for h in hook_handles:
            h.remove()
        while bwd_stack:
            ctx = bwd_stack.pop()
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass

    return restore


def inspect_runtime_config(model: Any, torch_mod: Any, transformers_mod: Any) -> dict[str, Any]:
    """Report TF32 settings, attention implementation, SDPA flags, and device info."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None

    def _attn_fields(c: Any) -> dict[str, Any]:
        if c is None:
            return {}
        return {
            "_attn_implementation": getattr(c, "_attn_implementation", None),
            "attn_implementation": getattr(c, "attn_implementation", None),
            "model_type": getattr(c, "model_type", None),
            "vocab_size": getattr(c, "vocab_size", None),
        }

    sdpa = {}
    for flag in (
        "flash_sdp_enabled",
        "mem_efficient_sdp_enabled",
        "math_sdp_enabled",
        "cudnn_sdp_enabled",
    ):
        fn = getattr(torch_mod.backends.cuda, flag, None)
        if callable(fn):
            try:
                sdpa[flag] = bool(fn())
            except Exception:
                sdpa[flag] = None

    matmul_cfg = {
        "cuda_matmul_allow_tf32": bool(torch_mod.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch_mod.backends.cudnn.allow_tf32),
        "allow_bf16_reduced_precision_reduction": getattr(
            torch_mod.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None
        ),
        "allow_fp16_reduced_precision_reduction": getattr(
            torch_mod.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None
        ),
        "float32_matmul_precision": (
            torch_mod.get_float32_matmul_precision()
            if hasattr(torch_mod, "get_float32_matmul_precision")
            else None
        ),
    }

    gpu_info: dict[str, Any] = {"cuda_available": bool(torch_mod.cuda.is_available())}
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        gpu_info.update(
            device_name=torch_mod.cuda.get_device_name(0),
            total_memory_gib=round(props.total_memory / (1024**3), 2),
            capability=f"{props.major}.{props.minor}",
            cuda_version=torch_mod.version.cuda,
        )

    return {
        "torch_version": torch_mod.__version__,
        "transformers_version": transformers_mod.__version__,
        "gpu": gpu_info,
        "matmul_precision": matmul_cfg,
        "attention_implementation": {
            "top_config": _attn_fields(cfg),
            "text_config": _attn_fields(text_cfg),
            "effective": (
                getattr(text_cfg, "_attn_implementation", None)
                or getattr(cfg, "_attn_implementation", None)
            ),
            "sdpa_backends": sdpa,
        },
    }


def select_rows(
    job: dict[str, Any],
    tokenizer: Any,
    n_rows: int,
    encode_fn: Callable[..., tuple[list[dict[str, Any]], int]],
    recipe_cls: Any,
    stage_index: int = 0,
) -> tuple[list[dict[str, Any]], Any, dict[str, Any]]:
    """Encode job rows like train_job and return the top n_rows active rows (longest first)."""
    if "stages" in job:
        stages = job["stages"]
        if not stages:
            raise ValueError("staged job has no stages")
        chosen_idx = min(stage_index, len(stages) - 1)
        stage = stages[chosen_idx]
        recipe = recipe_cls.from_dict(stage["recipe"])
        rows, dropped = encode_fn(tokenizer, stage["rows"], recipe)
        active = sorted(
            (r for r in rows if r.get("kind", "grpo") == "grpo" and r["advantage"] != 0),
            key=lambda r: -len(r["tokens"]),
        )
        if not active:
            active = sorted(
                (r for r in rows if r["advantage"] != 0),
                key=lambda r: -len(r["tokens"]),
            )
        source_meta = {"staged": True, "stage_index": chosen_idx, "total_stages": len(stages)}
    else:
        recipe = recipe_cls.from_dict(job["recipe"])
        rows, dropped = encode_fn(tokenizer, job["rows"], recipe)
        active = sorted((r for r in rows if r["advantage"] != 0), key=lambda r: -len(r["tokens"]))
        source_meta = {"staged": False}

    if not active:
        raise ValueError("no active rows with nonzero advantage available to profile")
    selected = active[:n_rows]
    meta = {
        **source_meta,
        "total_encoded_rows": len(rows),
        "dropped_rows": dropped,
        "active_rows": len(active),
        "selected_rows": len(selected),
        "row_lengths": [
            {
                "prompt_tokens": len(r["prompt_ids"]),
                "output_tokens": len(r["tokens"]),
                "total_tokens": len(r["prompt_ids"]) + len(r["tokens"]),
                "advantage": r["advantage"],
                "capped": bool(r["capped"]),
            }
            for r in selected
        ],
    }
    return selected, recipe, meta


def _fresh_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in r.items() if k not in ("old", "mask", "count")}
        for r in rows
    ]


def _zero_grads(replica: Any) -> None:
    for w in replica.weights:
        w.grad = None


def _format_profile_txt(summary: dict[str, Any], table_score_old: str, table_train_rows: str) -> str:
    lines: list[str] = []
    rt = summary["runtime"]
    lines.append("=== TSARENA TRAINING PROFILER ===")
    lines.append(f"seat: {summary['seat']}")
    lines.append(f"gpu: {summary['gpu']} ({rt['gpu'].get('device_name', 'unknown')}, {rt['gpu'].get('total_memory_gib', '?')} GiB)")
    lines.append(f"torch: {rt['torch_version']}  transformers: {rt['transformers_version']}  cuda: {rt['gpu'].get('cuda_version')}")
    lines.append(f"matmul_precision: {json.dumps(rt['matmul_precision'])}")
    lines.append(f"attention_implementation: {json.dumps(rt['attention_implementation'])}")
    lines.append(f"kernel_imports: {json.dumps(summary['kernels']['imports'])}")
    lines.append(f"kernel_bindings: {json.dumps(summary['kernels']['resolved_bindings'])}")
    lines.append(
        f"rows: {summary['rows']['selected_rows']}/{summary['rows']['active_rows']} active "
        f"(total_tokens={summary['total_tokens']}, output_tokens={summary['output_tokens']}, pack={summary['pack']})"
    )
    lines.append(f"row_total_tokens: {[r['total_tokens'] for r in summary['rows']['row_lengths']]}")
    lines.append("")

    for label in ("score_old", "train_rows"):
        unp = (summary.get("unprofiled") or {}).get(label)
        pro = (summary.get("profiled") or {}).get(label)
        kern = (summary.get("kernels") or {}).get(label)
        if not unp and not pro and not kern:
            continue
        lines.append(f"--- {label} ---")
        if unp:
            lines.append(
                f"unprofiled: wall={unp['wall_s']:.3f}s  tokens/s={unp['tokens_s']:.1f}  "
                f"output_tokens/s={unp['output_tokens_s']:.1f}"
            )
        if pro:
            lines.append(
                f"profiled:   wall={pro['wall_s']:.3f}s  tokens/s={pro['tokens_s']:.1f}  "
                f"cuda_kernel={pro['total_cuda_kernel_s']:.3f}s  idle_gap={pro['idle_gap_s']:.3f}s "
                f"({pro['idle_gap_share'] * 100:.1f}% wall)  mode={pro['attribution_mode']}"
            )
        if kern:
            lines.append(
                f"kernels:    fla_chunk_gdr={kern['fla_chunk_gated_delta_rule_used']} "
                f"causal_conv1d={kern['causal_conv1d_used']} counts={json.dumps(kern['counts'])}"
            )
        if pro:
            lines.append("component shares (wall% / cuda% / ms):")
            for comp in (*COMPONENTS, "idle_gap"):
                c = pro["components"][comp]
                lines.append(
                    f"  {comp:18s}  wall={c['share_of_wall'] * 100:5.1f}%  "
                    f"cuda={c['share_of_cuda'] * 100:5.1f}%  time={c['time_ms']:9.2f} ms"
                )
        lines.append("")

    if summary.get("flop_count"):
        fc = summary["flop_count"]
        lines.append("=== FLOP COUNT VALIDATION (FlopCounterMode vs budget.py, causal attention) ===")
        for label in ("score_old", "train_rows"):
            rec = fc[label]
            method = rec.get("method", "flop_counter_mode")
            lines.append(
                f"--- {label} [{method}] ---\n"
                f"  measured_raw={rec['measured_flop_counter_flops']/1e12:.3f} TF  "
                f"triton_analytic={rec['analytical_triton_flops']/1e12:.3f} TF  "
                f"raw+triton={rec['measured_plus_triton_flops']/1e12:.3f} TF (ratio_raw={rec['ratio_to_budget_raw']:.3f})  "
                f"causal+triton={rec['measured_plus_triton_causal_flops']/1e12:.3f} TF  "
                f"budget_pred={rec['predicted_budget_flops']/1e12:.3f} TF (ratio_causal={rec['ratio_to_budget_causal']:.3f})"
            )
            if rec.get("fallback_reason"):
                lines.append(f"  fallback_reason: {rec['fallback_reason']}")
            table = rec.get("component_table")
            if table:
                lines.append(f"  {'component':<24s} {'measured_TF':>12s} {'predicted_TF':>13s} {'ratio':>8s}")
                for row in table:
                    r_str = f"{row['ratio']:.3f}" if row["ratio"] is not None else "n/a"
                    lines.append(
                        f"  {row['component']:<24s} {row['measured_tflops']:>12.3f} "
                        f"{row['predicted_tflops']:>13.3f} {r_str:>8s}"
                    )
        lines.append("")

    if table_score_old:
        lines.append("=== TOP 40 OPS BY SELF CUDA TIME: (a) score_old ===")
        lines.append(table_score_old)
        lines.append("")
    if table_train_rows:
        lines.append("=== TOP 40 OPS BY SELF CUDA TIME: (b) train_rows ===")
        lines.append(table_train_rows)
        lines.append("")
    return "\n".join(lines)


_SDPA_OP_SUBSTRINGS = (
    "scaled_dot_product",
    "flash_attention",
    "efficient_attention",
    "cudnn_attention",
)


def _is_sdpa_op(op_name: str) -> bool:
    low = (op_name or "").lower()
    return any(s in low for s in _SDPA_OP_SUBSTRINGS)


def _extract_fc_components(flop_counts: dict[str, dict[Any, Any]] | None) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Extract per-component and top-op FLOPs from FlopCounterMode.flop_counts."""
    comps = {"dense_matmul": 0.0, "lm_head": 0.0, "attention_quadratic": 0.0, "lora": 0.0}
    if not flop_counts:
        return comps, []

    global_ops = flop_counts.get("Global") or {}
    op_totals: Counter[str] = Counter()
    total_all = 0.0
    for op, val in global_ops.items():
        name = str(op)
        f = float(val or 0.0)
        if f <= 0.0:
            continue
        op_totals[name] += f
        total_all += f
        if _is_sdpa_op(name):
            comps["attention_quadratic"] += f

    # Attribute lm_head and LoRA from module keys when present.
    mod_totals: dict[str, float] = {}
    for mod_name, ops in flop_counts.items():
        if mod_name == "Global" or not isinstance(ops, dict):
            continue
        mod_totals[mod_name] = sum(float(v or 0.0) for v in ops.values())

    for mod_name, val in mod_totals.items():
        low = mod_name.lower()
        if low.endswith("lm_head") or ".lm_head" in low:
            comps["lm_head"] += val

    # For LoraLinear modules: child "<path>.base" holds base linear FLOPs; parent minus base = LoRA FLOPs.
    for mod_name, val in mod_totals.items():
        if mod_name.endswith(".base"):
            parent = mod_name[: -len(".base")]
            if parent in mod_totals:
                diff = max(0.0, mod_totals[parent] - val)
                comps["lora"] += diff

    comps["dense_matmul"] = max(
        0.0, total_all - comps["attention_quadratic"] - comps["lm_head"] - comps["lora"]
    )
    top_ops = [
        {"op": op, "flops": float(f), "tflops": round(float(f) / 1e12, 4)}
        for op, f in op_totals.most_common(15)
    ]
    return comps, top_ops


def build_flop_count_comparison(
    spec: Any,
    row_pairs: Sequence[tuple[int, int]],
    recipe: Any,
    measured_score_flops: float,
    measured_train_flops: float,
    *,
    custom_triton_used: bool = True,
    score_method: str = "flop_counter_mode",
    train_method: str = "op_dispatch_flop_counter",
    train_fallback_reason: str | None = None,
    score_components: dict[str, float] | None = None,
    train_components: dict[str, float] | None = None,
    score_top_ops: list[dict[str, Any]] | None = None,
    train_top_ops: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare FlopCounterMode measurements against budget.py analytical FLOPs.

    PyTorch FlopCounterMode / flop_registry counts SDPA as full (non-causal) L^2,
    which is 2x causal attention. We report both raw (non-causal) and causal-adjusted
    measured totals; budget.py uses causal attention as the proxy for real GPU cost.
    """
    from tsarena.budget import estimate_lora_params, linear_attn_kernel_flops, pass_flops

    p_lora = estimate_lora_params(spec, recipe)
    seq_lengths = [L for L, _ in row_pairs]

    pred_score = pass_flops(spec, row_pairs, p_lora=p_lora, mode="score_old")
    pred_train = pass_flops(spec, row_pairs, p_lora=p_lora, mode="train", include_remat=True)
    pred_train_no_remat = pass_flops(spec, row_pairs, p_lora=p_lora, mode="train", include_remat=False)

    triton_score = linear_attn_kernel_flops(spec, seq_lengths, backward=False) if custom_triton_used else 0.0
    triton_train = linear_attn_kernel_flops(spec, seq_lengths, backward=True, remat=True) if custom_triton_used else 0.0

    def _entry(
        measured: float,
        triton_f: float,
        pred_budget: dict[str, float],
        pred_no_remat: dict[str, float],
        method: str,
        meas_comps: dict[str, float] | None,
        top_ops: list[dict[str, Any]] | None,
        fallback_reason: str | None = None,
    ) -> dict[str, Any]:
        mc = dict(meas_comps or {})
        attn_raw = float(mc.get("attention_quadratic", 0.0))
        # PyTorch FlopCounterMode counts SDPA as non-causal (2x causal) when raw ~ 2 * predicted_causal.
        pred_attn = float(pred_budget["full_attn_flops"])
        if attn_raw > 0.0 and pred_attn > 0.0 and (attn_raw / pred_attn) > 1.4:
            attn_causal = attn_raw / 2.0
        else:
            attn_causal = attn_raw

        combined_raw = float(measured) + float(triton_f)
        combined_causal = (float(measured) - attn_raw + attn_causal) + float(triton_f)
        b_f = float(pred_budget["total_flops"])
        nr_f = float(pred_no_remat["total_flops"])

        def _row(name: str, meas_val: float, pred_val: float) -> dict[str, Any]:
            return {
                "component": name,
                "measured_flops": float(meas_val),
                "predicted_flops": float(pred_val),
                "measured_tflops": round(float(meas_val) / 1e12, 4),
                "predicted_tflops": round(float(pred_val) / 1e12, 4),
                "ratio": round(float(meas_val) / float(pred_val), 4) if pred_val > 0 else None,
            }

        component_table = [
            _row("dense_matmul", mc.get("dense_matmul", 0.0), pred_budget["dense_matmul_flops"]),
            _row("lm_head", mc.get("lm_head", 0.0), pred_budget["lm_head_flops"]),
            _row("attention_raw", attn_raw, pred_attn),
            _row("attention_causal", attn_causal, pred_attn),
            _row("lora", mc.get("lora", 0.0), pred_budget["lora_flops"]),
            _row("fla_conv_analytic", triton_f, pred_budget["triton_linear_attn_flops"]),
            _row("TOTAL_causal+triton", combined_causal, b_f),
        ]

        rec: dict[str, Any] = {
            "method": method,
            "measured_flop_counter_flops": float(measured),
            "attention_measured_raw_flops": attn_raw,
            "attention_measured_causal_flops": attn_causal,
            "analytical_triton_flops": float(triton_f),
            "measured_plus_triton_flops": combined_raw,
            "measured_plus_triton_causal_flops": combined_causal,
            "predicted_budget_flops": b_f,
            "predicted_no_remat_flops": nr_f,
            "predicted_breakdown": {
                "dense_matmul_flops": pred_budget["dense_matmul_flops"],
                "decoder_flops": pred_budget["decoder_flops"],
                "lm_head_flops": pred_budget["lm_head_flops"],
                "lora_flops": pred_budget["lora_flops"],
                "full_attn_flops": pred_attn,
                "triton_linear_attn_flops": pred_budget["triton_linear_attn_flops"],
                "remat_extra_flops": pred_budget["remat_extra_flops"],
            },
            "measured_components": {
                "dense_matmul": mc.get("dense_matmul", 0.0),
                "lm_head": mc.get("lm_head", 0.0),
                "attention_raw": attn_raw,
                "attention_causal": attn_causal,
                "lora": mc.get("lora", 0.0),
                "fla_conv_analytic": float(triton_f),
            },
            "component_table": component_table,
            "top_ops_by_flops": list(top_ops or []),
            "ratio_measured_to_budget": round(float(measured) / b_f, 4) if b_f > 0 else 0.0,
            "ratio_to_budget_raw": round(combined_raw / b_f, 4) if b_f > 0 else 0.0,
            "ratio_to_budget_causal": round(combined_causal / b_f, 4) if b_f > 0 else 0.0,
            "ratio_to_budget": round(combined_causal / b_f, 4) if b_f > 0 else 0.0,
        }
        if fallback_reason:
            rec["fallback_reason"] = fallback_reason
        return rec

    return {
        "active_params": int(spec.active_params),
        "p_lora": int(p_lora),
        "custom_triton_used": bool(custom_triton_used),
        "attention_convention": "causal",
        "score_old": _entry(
            measured_score_flops,
            triton_score,
            pred_score,
            pred_score,
            score_method,
            score_components,
            score_top_ops,
        ),
        "train_rows": _entry(
            measured_train_flops,
            triton_train,
            pred_train,
            pred_train_no_remat,
            train_method,
            train_components,
            train_top_ops,
            train_fallback_reason,
        ),
    }


def _classify_dispatched_op(
    op_name: str,
    arg_shapes: Sequence[Any],
    out_shapes: Any,
    vocab_size: int,
    lora_rank: int,
) -> str:
    if _is_sdpa_op(op_name):
        return "attention_quadratic"
    dims: set[int] = set()

    def _collect(x: Any) -> None:
        if isinstance(x, (tuple, list)):
            if x and all(isinstance(d, int) for d in x):
                dims.update(int(d) for d in x)
            else:
                for item in x:
                    _collect(item)

    _collect(arg_shapes)
    _collect(out_shapes)
    if vocab_size > 0 and vocab_size in dims:
        return "lm_head"
    if lora_rank > 0 and lora_rank in dims:
        return "lora"
    return "dense_matmul"


def _make_op_only_flop_counter(torch_mod: Any, *, vocab_size: int = 0, lora_rank: int = 0) -> Any:
    """Pure op-level TorchDispatchMode using torch.utils.flop_counter.flop_registry.

    Properly initializes ``TorchDispatchMode`` (calling ``super().__init__()``)
    and registers ZERO ``nn.Module`` hooks, avoiding PyTorch's
    ``_will_engine_execute_node`` RuntimeError when ``train_job.Replay.backward``
    invokes ``torch.autograd.grad()``.
    """
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_map
    from torch.utils.flop_counter import flop_registry

    tensor_cls = getattr(torch_mod, "Tensor", ())

    def _to_shape(x: Any) -> Any:
        if tensor_cls and isinstance(x, tensor_cls):
            return tuple(x.shape)
        return x

    class _OpFlopCounter(TorchDispatchMode):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.op_flops: Counter[str] = Counter()
            self.component_flops: dict[str, float] = {
                "dense_matmul": 0.0,
                "lm_head": 0.0,
                "attention_quadratic": 0.0,
                "lora": 0.0,
            }

        def get_total_flops(self) -> float:
            return float(sum(self.op_flops.values()))

        def get_top_ops(self, limit: int = 15) -> list[dict[str, Any]]:
            return [
                {"op": op, "flops": float(f), "tflops": round(float(f) / 1e12, 4)}
                for op, f in self.op_flops.most_common(limit)
            ]

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            packet = getattr(func, "_overloadpacket", func)
            flop_fn = flop_registry.get(packet) or flop_registry.get(func)
            if flop_fn is not None:
                args_shapes = tree_map(_to_shape, args)
                kwargs_shapes = tree_map(_to_shape, kwargs)
                out_shapes = tree_map(_to_shape, out)
                flops = 0
                try:
                    flops = flop_fn(*args_shapes, out_val=out_shapes, **kwargs_shapes)
                except TypeError:
                    out_tuple = out_shapes if isinstance(out_shapes, (tuple, list)) else (out_shapes,)
                    try:
                        flops = flop_fn(args_shapes, out_tuple)
                    except TypeError:
                        flops = 0
                if flops:
                    op_name = str(packet)
                    fval = float(flops)
                    self.op_flops[op_name] += fval
                    comp = _classify_dispatched_op(op_name, args_shapes, out_shapes, vocab_size, lora_rank)
                    self.component_flops[comp] += fval
            return out

    return _OpFlopCounter()


def _profiler_flops_and_ops(prof: Any) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
    op_totals: Counter[str] = Counter()
    comps = {"dense_matmul": 0.0, "lm_head": 0.0, "attention_quadratic": 0.0, "lora": 0.0}
    total = 0.0
    for e in prof.key_averages():
        if _is_cuda_event(e):
            continue
        f = float(getattr(e, "flops", 0) or 0)
        if f <= 0.0:
            continue
        name = getattr(e, "key", None) or getattr(e, "name", "") or ""
        op_totals[name] += f
        total += f
        if _is_sdpa_op(name):
            comps["attention_quadratic"] += f
        else:
            comps["dense_matmul"] += f
    top_ops = [
        {"op": op, "flops": float(f), "tflops": round(float(f) / 1e12, 4)}
        for op, f in op_totals.most_common(15)
    ]
    return total, comps, top_ops


def _run_flop_counter_validation(
    replica: Any,
    selected: Sequence[dict[str, Any]],
    recipe: Any,
    base_dir: Path,
    score_fn: Callable[..., Any],
    train_fn: Callable[..., Any],
    torch_mod: Any,
    *,
    custom_triton_used: bool | None = None,
    kern_inst: KernelInstrumentation | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    from torch.utils.flop_counter import FlopCounterMode
    from tsarena.budget import load_model_spec

    spec = load_model_spec(base_dir)
    row_pairs = [(len(r["prompt_ids"]) + len(r["tokens"]), len(r["tokens"])) for r in selected]
    fc_rows = _fresh_rows(selected)
    lora_rank = int(getattr(recipe, "rank", 0) or 0)

    # (a) score_old: standard FlopCounterMode (proven working on B300, no backward).
    if kern_inst is not None:
        kern_inst.reset()
    torch_mod.cuda.synchronize()
    with FlopCounterMode(display=False) as fc_score:
        score_fn(replica, fc_rows)
        torch_mod.cuda.synchronize()
    measured_score = float(fc_score.get_total_flops())
    score_comps, score_top_ops = _extract_fc_components(getattr(fc_score, "flop_counts", None))
    kern_score = kern_inst.snapshot() if kern_inst is not None else None

    # (b) train_rows: op-level TorchDispatchMode using flop_registry directly (zero module hooks,
    #     safe with Replay.backward's torch.autograd.grad), falling back to torch.profiler(with_flops=True).
    if kern_inst is not None:
        kern_inst.reset()
    train_method = "op_dispatch_flop_counter"
    fallback_reason: str | None = None
    measured_train = 0.0
    train_comps: dict[str, float] = {}
    train_top_ops: list[dict[str, Any]] = []
    try:
        torch_mod.cuda.synchronize()
        with _make_op_only_flop_counter(torch_mod, vocab_size=spec.vocab_size, lora_rank=lora_rank) as fc_train:
            train_fn(replica, fc_rows, len(fc_rows))
            torch_mod.cuda.synchronize()
        measured_train = float(fc_train.get_total_flops())
        train_comps = dict(fc_train.component_flops)
        train_top_ops = fc_train.get_top_ops(15)
        if measured_train <= 0.0:
            raise RuntimeError("op_dispatch_flop_counter returned 0 FLOPs")
    except Exception as exc:
        fallback_reason = f"{type(exc).__name__}: {exc}"
        _log(f"flop_count train_rows op-dispatch failed ({fallback_reason}); falling back to torch.profiler(with_flops=True)")
        _zero_grads(replica)
        if kern_inst is not None:
            kern_inst.reset()
        train_method = "torch_profiler_with_flops"
        activities = [torch_mod.profiler.ProfilerActivity.CPU, torch_mod.profiler.ProfilerActivity.CUDA]
        torch_mod.cuda.synchronize()
        with torch_mod.profiler.profile(activities=activities, record_shapes=True, with_flops=True) as prof_fc:
            train_fn(replica, fc_rows, len(fc_rows))
            torch_mod.cuda.synchronize()
        measured_train, train_comps, train_top_ops = _profiler_flops_and_ops(prof_fc)

    kern_train = kern_inst.snapshot() if kern_inst is not None else None
    _zero_grads(replica)
    del fc_rows

    if custom_triton_used is None and kern_score is not None and kern_train is not None:
        custom_triton_used = bool(
            kern_score["fla_chunk_gated_delta_rule_used"]
            or kern_train["fla_chunk_gated_delta_rule_used"]
            or kern_score["causal_conv1d_used"]
            or kern_train["causal_conv1d_used"]
        )

    report = build_flop_count_comparison(
        spec,
        row_pairs,
        recipe,
        measured_score,
        measured_train,
        custom_triton_used=bool(custom_triton_used),
        score_method="flop_counter_mode",
        train_method=train_method,
        train_fallback_reason=fallback_reason,
        score_components=score_comps,
        train_components=train_comps,
        score_top_ops=score_top_ops,
        train_top_ops=train_top_ops,
    )
    return report, kern_score, kern_train


def run_profile(args: argparse.Namespace) -> dict[str, Any]:
    # Isolate to the requested GPU before importing torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    _setup_code_path(args.code)

    import torch
    import transformers
    from sn120_v2.gpu import packing, train_job
    from sn120_v2.params import Recipe
    from tsarena.hparams import contract
    from tsarena.pod.run_pod import make_job

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this host")

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    _log(f"building job seat={args.batch.name} gpu={args.gpu} rows={args.rows}")
    params = contract(args.contract)
    job, _ = make_job(args.batch, args.base, params, args.seed, pack=args.pack)

    _log("tokenizing and selecting active rows")
    tokenizer = transformers.AutoTokenizer.from_pretrained(job["base_dir"], local_files_only=True)
    selected, recipe, row_meta = select_rows(
        job, tokenizer, args.rows, train_job.encode, Recipe, stage_index=args.stage
    )
    total_tokens = sum(len(r["prompt_ids"]) + len(r["tokens"]) for r in selected)
    output_tokens = sum(len(r["tokens"]) for r in selected)
    _log(
        f"selected {len(selected)} rows total_tokens={total_tokens} output_tokens={output_tokens} "
        f"lengths={[r['total_tokens'] for r in row_meta['row_lengths']]}"
    )

    # Instrument FLA / causal_conv1d before loading the model so imports are wrapped.
    kern_inst = KernelInstrumentation(profiler_record_fn=torch.profiler.record_function)
    kern_inst.wrap_imports()

    torch.manual_seed(job["seed"])
    train_job.one_thread_in_the_tuner()
    t_load0 = time.monotonic()
    replica = train_job.Replica(job["base_dir"], device, job["dtype"], recipe, job["seed"])
    load_s = time.monotonic() - t_load0
    kern_inst.wrap_model(replica.model)
    runtime_info = inspect_runtime_config(replica.model, torch, transformers)
    _log(
        f"loaded Replica in {load_s:.1f}s attn={runtime_info['attention_implementation']['effective']!r} "
        f"tf32={runtime_info['matmul_precision']['cuda_matmul_allow_tf32']}"
    )

    t_warm0 = time.monotonic()
    warm_ids = (selected[0]["prompt_ids"] + selected[0]["tokens"])[: train_job.WARM_UP_TOKENS]
    replica.warm_up(warm_ids)
    torch.cuda.synchronize()
    warm_s = time.monotonic() - t_warm0
    _log(f"warm_up done in {warm_s:.2f}s")

    score_fn = packing.score_old if getattr(recipe, "pack", 0) else train_job.score_old
    train_fn = packing.train_rows if getattr(recipe, "pack", 0) else (lambda rep, rows, n: rep.train_rows(rows, n))

    unprofiled_section: dict[str, Any] = {}
    profiled_section: dict[str, Any] = {}
    table_score = ""
    table_train = ""
    kern_score: dict[str, Any] | None = None
    kern_train: dict[str, Any] | None = None

    if not getattr(args, "skip_timing", False):
        # 1. Clean unprofiled timing pass (no torch.profiler overhead, TF32 unchanged).
        unprof_rows = _fresh_rows(selected)
        kern_inst.reset()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        score_fn(replica, unprof_rows)
        torch.cuda.synchronize()
        unp_score_s = time.monotonic() - t0
        _log(f"unprofiled score_old: {unp_score_s:.3f}s ({total_tokens / max(unp_score_s, 1e-9):.1f} tok/s)")

        torch.cuda.synchronize()
        t0 = time.monotonic()
        unp_loss, unp_trained = train_fn(replica, unprof_rows, len(unprof_rows))
        torch.cuda.synchronize()
        unp_train_s = time.monotonic() - t0
        _zero_grads(replica)
        del unprof_rows
        _log(
            f"unprofiled train_rows: {unp_train_s:.3f}s ({total_tokens / max(unp_train_s, 1e-9):.1f} tok/s) "
            f"trained_tokens={unp_trained} loss={unp_loss:.4f}"
        )
        unprofiled_section = {
            "score_old": {
                "wall_s": round(unp_score_s, 4),
                "total_tokens": total_tokens,
                "output_tokens": output_tokens,
                "tokens_s": round(total_tokens / max(unp_score_s, 1e-12), 2),
                "output_tokens_s": round(output_tokens / max(unp_score_s, 1e-12), 2),
            },
            "train_rows": {
                "wall_s": round(unp_train_s, 4),
                "total_tokens": total_tokens,
                "output_tokens": output_tokens,
                "trained_tokens": int(unp_trained),
                "loss": round(float(unp_loss), 6),
                "tokens_s": round(total_tokens / max(unp_train_s, 1e-12), 2),
                "output_tokens_s": round(output_tokens / max(unp_train_s, 1e-12), 2),
                "trained_tokens_s": round(int(unp_trained) / max(unp_train_s, 1e-12), 2),
            },
        }

        # 2. Profiled passes with torch.profiler (CPU + CUDA, record_shapes=False).
        restore_scopes = install_profiler_scopes(replica, train_job, packing, torch)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        try:
            # (a) score_old
            prof_rows = _fresh_rows(selected)
            kern_inst.reset()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.monotonic()
            with torch.profiler.profile(activities=activities, record_shapes=False) as prof_score:
                score_fn(replica, prof_rows)
                torch.cuda.synchronize()
            prof_score_s = time.monotonic() - t0
            peak_mem_score = int(torch.cuda.max_memory_allocated())
            kern_score = kern_inst.snapshot()
            score_summary, table_score = summarize_profiler(
                prof_score, prof_score_s, total_tokens, output_tokens
            )
            score_summary["peak_memory_bytes"] = peak_mem_score
            score_summary["peak_memory_gib"] = round(peak_mem_score / (1024**3), 3)
            trace_score_path = args.out / "trace_score_old.json"
            try:
                prof_score.export_chrome_trace(str(trace_score_path))
                score_summary["chrome_trace"] = trace_score_path.name
            except Exception as exc:
                score_summary["chrome_trace_error"] = f"{type(exc).__name__}: {exc}"
            _log(
                f"profiled score_old: {prof_score_s:.3f}s ({score_summary['tokens_s']:.1f} tok/s) "
                f"cuda={score_summary['total_cuda_kernel_s']:.3f}s idle={score_summary['idle_gap_share']*100:.1f}%"
            )

            # (b) train_rows
            kern_inst.reset()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.monotonic()
            with torch.profiler.profile(activities=activities, record_shapes=False) as prof_train:
                prof_loss, prof_trained = train_fn(replica, prof_rows, len(prof_rows))
                torch.cuda.synchronize()
            prof_train_s = time.monotonic() - t0
            peak_mem_train = int(torch.cuda.max_memory_allocated())
            kern_train = kern_inst.snapshot()
            _zero_grads(replica)
            train_summary, table_train = summarize_profiler(
                prof_train, prof_train_s, total_tokens, output_tokens, trained_tokens=prof_trained
            )
            train_summary["loss"] = round(float(prof_loss), 6)
            train_summary["peak_memory_bytes"] = peak_mem_train
            train_summary["peak_memory_gib"] = round(peak_mem_train / (1024**3), 3)
            trace_train_path = args.out / "trace_train_rows.json"
            try:
                prof_train.export_chrome_trace(str(trace_train_path))
                train_summary["chrome_trace"] = trace_train_path.name
            except Exception as exc:
                train_summary["chrome_trace_error"] = f"{type(exc).__name__}: {exc}"
            _log(
                f"profiled train_rows: {prof_train_s:.3f}s ({train_summary['tokens_s']:.1f} tok/s) "
                f"cuda={train_summary['total_cuda_kernel_s']:.3f}s idle={train_summary['idle_gap_share']*100:.1f}%"
            )
            profiled_section = {
                "score_old": score_summary,
                "train_rows": train_summary,
            }
        finally:
            restore_scopes()
    else:
        _log("skipping timing and torch.profiler passes (--skip-timing)")

    custom_triton_used: bool | None = None
    if kern_score is not None and kern_train is not None:
        custom_triton_used = bool(
            kern_score["fla_chunk_gated_delta_rule_used"]
            or kern_train["fla_chunk_gated_delta_rule_used"]
            or kern_score["causal_conv1d_used"]
            or kern_train["causal_conv1d_used"]
        )

    flop_count_report = None
    if getattr(args, "flop_count", False):
        _log("running FLOP count validation over score_old and one train_rows update")
        flop_count_report, fc_kern_score, fc_kern_train = _run_flop_counter_validation(
            replica,
            selected,
            recipe,
            args.base,
            score_fn,
            train_fn,
            torch,
            custom_triton_used=custom_triton_used,
            kern_inst=kern_inst if kern_score is None else None,
        )
        if kern_score is None:
            kern_score = fc_kern_score
        if kern_train is None:
            kern_train = fc_kern_train
        _log(
            f"flop_count score_old [{flop_count_report['score_old']['method']}]: "
            f"causal+triton={flop_count_report['score_old']['measured_plus_triton_causal_flops']/1e12:.2f} TF "
            f"(raw+triton={flop_count_report['score_old']['measured_plus_triton_flops']/1e12:.2f} TF) "
            f"vs budget={flop_count_report['score_old']['predicted_budget_flops']/1e12:.2f} TF "
            f"(ratio_causal={flop_count_report['score_old']['ratio_to_budget_causal']:.3f})"
        )
        _log(
            f"flop_count train_rows [{flop_count_report['train_rows']['method']}]: "
            f"causal+triton={flop_count_report['train_rows']['measured_plus_triton_causal_flops']/1e12:.2f} TF "
            f"(raw+triton={flop_count_report['train_rows']['measured_plus_triton_flops']/1e12:.2f} TF) "
            f"vs budget={flop_count_report['train_rows']['predicted_budget_flops']/1e12:.2f} TF "
            f"(ratio_causal={flop_count_report['train_rows']['ratio_to_budget_causal']:.3f})"
        )
        for label in ("score_old", "train_rows"):
            _log(f"component breakdown ({label}):")
            for row in flop_count_report[label]["component_table"]:
                r_str = f"{row['ratio']:.3f}" if row["ratio"] is not None else "n/a"
                _log(
                    f"  {row['component']:<22s} meas={row['measured_tflops']:8.3f} TF  "
                    f"pred={row['predicted_tflops']:8.3f} TF  ratio={r_str}"
                )

    empty_kern = {
        "counts": {},
        "fla_chunk_gated_delta_rule_used": False,
        "fla_fused_recurrent_gated_delta_rule_used": False,
        "causal_conv1d_used": False,
        "torch_fallback_gated_delta_rule_used": False,
        "torch_fallback_causal_conv1d_used": False,
    }
    ks = kern_score or empty_kern
    kt = kern_train or empty_kern

    summary: dict[str, Any] = {
        "seat": args.batch.name,
        "base_dir": str(args.base),
        "contract": str(args.contract),
        "gpu": int(args.gpu),
        "seed": int(args.seed),
        "pack": int(getattr(recipe, "pack", 0)),
        "skip_timing": bool(getattr(args, "skip_timing", False)),
        "logit_chunk": int(train_job.LOGIT_CHUNK),
        "load_s": round(load_s, 3),
        "warm_up_s": round(warm_s, 3),
        "total_tokens": total_tokens,
        "output_tokens": output_tokens,
        "rows": row_meta,
        "runtime": runtime_info,
        "kernels": {
            "imports": kern_inst.imports,
            "resolved_bindings": kern_inst.resolved_bindings,
            "score_old": ks,
            "train_rows": kt,
            "fla_chunk_gated_delta_rule_used": bool(
                ks["fla_chunk_gated_delta_rule_used"] or kt["fla_chunk_gated_delta_rule_used"]
            ),
            "causal_conv1d_used": bool(ks["causal_conv1d_used"] or kt["causal_conv1d_used"]),
        },
        "unprofiled": unprofiled_section,
        "profiled": profiled_section,
        **({"flop_count": flop_count_report} if flop_count_report is not None else {}),
    }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "profile.txt").write_text(
        _format_profile_txt(summary, table_score, table_train), encoding="utf-8"
    )
    _log(f"wrote {args.out / 'summary.json'} and {args.out / 'profile.txt'}")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile v2 GRPO LoRA training on one GPU.")
    parser.add_argument("--batch", type=Path, required=True, help="Seat directory containing seat.json and batch.json")
    parser.add_argument("--base", type=Path, required=True, help="Base model directory")
    parser.add_argument("--contract", type=Path, required=True, help="Contract JSON (mining.json)")
    parser.add_argument("--code", type=Path, default=Path("/root/ts/code"), help="Code root containing v2/ and tsarena/")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index to profile on")
    parser.add_argument("--rows", type=int, default=4, help="Number of active rows to profile")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for profile.txt, traces, summary.json")
    parser.add_argument("--seed", type=int, default=0, help="Job seed (default 0)")
    parser.add_argument("--pack", type=int, choices=[0, 1], default=None, help="Optional pack override (0 or 1)")
    parser.add_argument("--stage", type=int, default=0, help="Stage index for v4 staged batches (default 0)")
    parser.add_argument(
        "--flop-count",
        action="store_true",
        help="Run FlopCounterMode over score_old and one train_rows update and compare with budget.py",
    )
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="Skip unprofiled timing and torch.profiler trace passes (useful with --flop-count)",
    )
    args = parser.parse_args(argv)
    if args.rows < 1:
        parser.error("--rows must be >= 1")
    if args.gpu < 0:
        parser.error("--gpu must be >= 0")
    if args.stage < 0:
        parser.error("--stage must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_profile(args)


if __name__ == "__main__":
    main()
