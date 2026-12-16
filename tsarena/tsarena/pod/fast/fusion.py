"""Elementwise kernel fusions for single-GPU training (Liger / regional torch.compile).

Targets the ~29% elementwise kernel share (RMSNorm, SwiGLU, RoPE, residual/cast
ops, and chunked lm_head logprob scoring) without breaking ``Replay`` gradient
checkpointing, FLA linear-attention Triton kernels, or ``LoraLinear`` parameter
paths.

Modes (``--fast-fusion`` / ``TSARENA_FAST_FUSION``):
- ``off``: disabled (default).
- ``auto``: try Liger kernels for the loaded model architecture (e.g. Qwen3.5);
  fall back to ``compile-blocks`` if Liger is unavailable or unsupported.
- ``liger``: require Liger kernels (raise if unavailable or unsupported).
- ``compile-blocks``: regional ``torch.compile(..., dynamic=False)`` on MLP and
  norm submodules inside decoder layers (paired with length bucketing so each
  bucket compiles once and hits Inductor cache).
- ``compile-all``: ``compile-blocks`` plus ``torch.compile(..., dynamic=False)``
  on ``token_scores`` (chunked lm_head logprob/support computation).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, Callable

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

VALID_FUSION_MODES = ("off", "auto", "liger", "compile-blocks", "compile-all")
MLP_ATTR_NAMES = ("mlp", "feed_forward")
NORM_ATTR_NAMES = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "norm",
)


def parse_fusion_mode(mode: str | None) -> str:
    if mode is None:
        return "off"
    m = str(mode).strip().lower()
    if not m or m in ("none", "0", "false"):
        return "off"
    if m not in VALID_FUSION_MODES:
        raise ValueError(f"invalid fusion mode {mode!r}; expected one of {VALID_FUSION_MODES}")
    return m


def probe_liger_support(model_type: str = "qwen3_5") -> dict[str, Any]:
    """Inspect whether liger_kernel is installed and supports ``model_type``."""
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "model_type": model_type,
        "has_model_patcher": False,
        "has_instance_patcher": False,
        "has_swiglu_fn": False,
        "has_fused_linear_ce": False,
    }
    try:
        import liger_kernel
        from liger_kernel import transformers as liger_tf

        info["installed"] = True
        info["version"] = str(getattr(liger_kernel, "__version__", "unknown"))
        patcher_name = f"apply_liger_kernel_to_{model_type}"
        info["has_model_patcher"] = hasattr(liger_tf, patcher_name)
        info["has_instance_patcher"] = hasattr(liger_tf, "apply_liger_kernel_to_instance")
        try:
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction  # noqa: F401

            info["has_swiglu_fn"] = True
        except Exception:
            pass
        info["has_fused_linear_ce"] = hasattr(liger_tf, "LigerFusedLinearCrossEntropyLoss")
    except ImportError:
        pass
    return info


@dataclass
class FusionStatus:
    """Records what fusion strategy was actually applied at runtime."""

    requested: str
    applied: str = "off"
    liger_info: dict[str, Any] = field(default_factory=dict)
    compiled_mlps: int = 0
    compiled_norms: int = 0
    compiled_token_scores: bool = False
    liger_swiglu_mlps: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "applied": self.applied,
            "liger_info": self.liger_info,
            "compiled_mlps": self.compiled_mlps,
            "compiled_norms": self.compiled_norms,
            "compiled_token_scores": self.compiled_token_scores,
            "liger_swiglu_mlps": self.liger_swiglu_mlps,
            "notes": list(self.notes),
        }


def _decoder_blocks(model: torch.nn.Module, layers: dict[str, Any]) -> list[torch.nn.Module]:
    """Find decoder blocks using the same ModuleList-with-LoRA rule as ``v2.keep_one_graph``."""
    lora_ids = {id(layer) for layer in layers.values()}
    blocks: list[torch.nn.Module] = []
    for stack in model.modules():
        if not isinstance(stack, torch.nn.ModuleList):
            continue
        if lora_ids and not any(id(mod) in lora_ids for mod in stack.modules()):
            continue
        blocks.extend(list(stack))
    return blocks


def _is_norm_module(name: str, mod: torch.nn.Module) -> bool:
    if name in NORM_ATTR_NAMES:
        return True
    cls_name = type(mod).__name__.lower()
    return "rmsnorm" in cls_name or "layernorm" in cls_name


def _try_apply_liger_to_model(model: torch.nn.Module, layers: dict[str, Any], status: FusionStatus) -> bool:
    """Apply Liger kernels to a loaded model instance if supported.

    Prefers official Liger per-architecture patchers (which know exact RMSNorm
    offset/casting semantics for Qwen3.5) and also supports architecture-agnostic
    Liger SwiGLU fusion on MLP blocks while preserving ``LoraLinear`` children.
    """
    model_type = str(getattr(getattr(model, "config", None), "model_type", "qwen3_5") or "qwen3_5")
    info = probe_liger_support(model_type)
    status.liger_info = info
    if not info["installed"]:
        status.notes.append("liger_kernel not installed")
        return False

    applied_any = False
    try:
        from liger_kernel import transformers as liger_tf

        patcher = getattr(liger_tf, f"apply_liger_kernel_to_{model_type}", None)
        if patcher is not None:
            patcher(model=model)
            applied_any = True
            status.notes.append(f"applied liger_tf.apply_liger_kernel_to_{model_type}")
        elif hasattr(liger_tf, "apply_liger_kernel_to_instance"):
            try:
                liger_tf.apply_liger_kernel_to_instance(model=model)
                applied_any = True
                status.notes.append("applied liger_tf.apply_liger_kernel_to_instance")
            except Exception as exc:
                status.notes.append(f"liger instance patcher unsupported for {model_type}: {exc}")
    except Exception as exc:
        status.notes.append(f"liger model patcher failed: {exc}")

    # Fallback/supplement: SwiGLU MLP fusion via LigerSiLUMulFunction preserves LoraLinear on gate/up/down_proj.
    if not applied_any and info["has_swiglu_fn"]:
        try:
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction

            count = 0
            for block in _decoder_blocks(model, layers):
                for attr in MLP_ATTR_NAMES:
                    mlp = getattr(block, attr, None)
                    if (
                        mlp is not None
                        and hasattr(mlp, "gate_proj")
                        and hasattr(mlp, "up_proj")
                        and hasattr(mlp, "down_proj")
                    ):
                        def _make_swiglu_fwd(m):
                            def swiglu_forward(x: torch.Tensor) -> torch.Tensor:
                                return m.down_proj(
                                    LigerSiLUMulFunction.apply(m.gate_proj(x), m.up_proj(x))
                                )

                            return swiglu_forward

                        mlp.forward = _make_swiglu_fwd(mlp)
                        count += 1
            if count > 0:
                status.liger_swiglu_mlps = count
                applied_any = True
                status.notes.append(f"applied LigerSiLUMulFunction to {count} MLP blocks")
        except Exception as exc:
            status.notes.append(f"liger swiglu patch failed: {exc}")

    return applied_any


def _apply_regional_compile(
    model: torch.nn.Module,
    layers: dict[str, Any],
    status: FusionStatus,
    *,
    compile_fn: Callable[..., Any] | None = None,
    backend: str = "inductor",
) -> tuple[int, int]:
    """Wrap MLP and RMSNorm submodule forwards inside decoder layers with ``torch.compile(dynamic=False)``."""
    compiler = compile_fn or (lambda fn: torch.compile(fn, dynamic=False, backend=backend))
    compiled_mlps = 0
    compiled_norms = 0
    seen: set[int] = set()

    for block in _decoder_blocks(model, layers):
        for name, child in block.named_children():
            if id(child) in seen:
                continue
            if name in MLP_ATTR_NAMES:
                child.forward = compiler(child.forward)
                seen.add(id(child))
                compiled_mlps += 1
            elif _is_norm_module(name, child):
                child.forward = compiler(child.forward)
                seen.add(id(child))
                compiled_norms += 1

    # Also compile final model norm if present on base_model.
    base = getattr(model, "base_model", model)
    for name in ("norm", "final_layernorm"):
        norm_mod = getattr(base, name, None)
        if norm_mod is not None and id(norm_mod) not in seen:
            norm_mod.forward = compiler(norm_mod.forward)
            seen.add(id(norm_mod))
            compiled_norms += 1

    status.compiled_mlps += compiled_mlps
    status.compiled_norms += compiled_norms
    return compiled_mlps, compiled_norms


def install_fusion(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    staged_mod: Any | None = None,
    *,
    mode: str = "auto",
    compile_backend: str = "inductor",
    compile_fn: Callable[..., Any] | None = None,
) -> FusionStatus:
    """Monkeypatch ``train_job.add_lora`` (and optionally ``token_scores``) for elementwise fusion."""
    norm_mode = parse_fusion_mode(mode)
    status = FusionStatus(requested=norm_mode)
    if norm_mode == "off":
        return status

    orig_add_lora = getattr(train_job_mod, "add_lora", None)
    if orig_add_lora is not None:

        @functools.wraps(orig_add_lora)
        def fused_add_lora(model: torch.nn.Module, recipe: Any, seed: int):
            layers = orig_add_lora(model, recipe, seed)
            if norm_mode in ("liger", "auto"):
                ok = _try_apply_liger_to_model(model, layers, status)
                if ok:
                    status.applied = "liger"
                    # If only SwiGLU was patched by Liger (no full model patcher), also compile norms in auto mode.
                    if norm_mode == "auto" and not status.liger_info.get("has_model_patcher"):
                        status.applied = "liger+compile-norms"
                    return layers
                if norm_mode == "liger":
                    raise RuntimeError(
                        f"Liger kernel fusion requested (--fast-fusion liger) but unavailable/unsupported: "
                        f"{status.notes}"
                    )
                # auto mode falls back to regional torch.compile on MLP/norm blocks.
                status.notes.append("falling back from liger to compile-blocks")

            _apply_regional_compile(
                model,
                layers,
                status,
                compile_fn=compile_fn,
                backend=compile_backend,
            )
            status.applied = "compile-all" if norm_mode == "compile-all" else "compile-blocks"
            return layers

        train_job_mod.add_lora = fused_add_lora

    if norm_mode == "compile-all" and hasattr(train_job_mod, "token_scores"):
        compiler = compile_fn or (lambda fn: torch.compile(fn, dynamic=False, backend=compile_backend))
        compiled_ts = compiler(train_job_mod.token_scores)
        train_job_mod.token_scores = compiled_ts
        if packing_mod is not None and hasattr(packing_mod, "token_scores"):
            packing_mod.token_scores = compiled_ts
        if staged_mod is not None and hasattr(staged_mod, "token_scores"):
            staged_mod.token_scores = compiled_ts
        status.compiled_token_scores = True

    return status
