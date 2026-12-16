"""Elementwise kernel fusions + chunked fused lm_head->logprob for single-GPU training.

Targets the ~29% elementwise kernel share (RMSNorm, SwiGLU, RoPE, residual/cast
ops) and the 8-11% lm_head+token_scores share without breaking ``Replay``
gradient checkpointing, FLA linear-attention Triton kernels, or ``LoraLinear``
parameter paths.

Works both:
- WITH ``liger_kernel`` installed (safe install that will not touch torch:
  ``pip install --no-deps liger-kernel``), and
- WITHOUT ``liger_kernel`` (e.g. ``/root/liq/venv`` with torch 2.13+cu130) using
  built-in Triton SwiGLU kernels (on CUDA) + regional ``torch.compile`` on
  MLP/RMSNorm/token_scores + chunked fused ``lm_head -> logprob`` that never
  materialises full ``[T, V]`` logits for either ``score_old`` or ``train``.

Modes (``--fast-fusion`` / ``TSARENA_FAST_FUSION``):
- ``off``: disabled (default).
- ``auto``: try Liger kernels if installed; otherwise use built-in Triton SwiGLU
  (on CUDA) + regional ``torch.compile`` on norms/MLPs/token_scores + chunked
  fused ``lm_head -> logprob``.
- ``liger``: require Liger kernels (raise if unavailable or unsupported).
- ``triton``: force built-in Triton SwiGLU + regional compile + chunked fused lm_head.
- ``compile-blocks``: regional ``torch.compile(..., dynamic=False)`` on MLP and
  norm submodules + chunked fused ``lm_head -> logprob``.
- ``compile-all``: ``compile-blocks`` plus ``torch.compile(..., dynamic=False)``
  on ``token_scores``.
"""

from __future__ import annotations

import functools
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

VALID_FUSION_MODES = ("off", "auto", "liger", "triton", "compile-blocks", "compile-all")
DEFAULT_LM_HEAD_CHUNK = 512  # 512 * 248k * 4B ~= 508 MiB peak logits (never full [T, 248k])
RECOMMENDED_LIGER_INSTALL = "pip install --no-deps liger-kernel"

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


def _has_triton_cuda() -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401

        return True
    except ImportError:
        return False


def probe_liger_support(model_type: str = "qwen3_5") -> dict[str, Any]:
    """Inspect whether liger_kernel is installed and supports ``model_type``."""
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "model_type": model_type,
        "has_model_patcher": False,
        "has_instance_patcher": False,
        "has_swiglu_fn": False,
        "has_rmsnorm_fn": False,
        "has_rope_fn": False,
        "has_fused_linear_ce": False,
        "has_triton_cuda": _has_triton_cuda(),
        "recommended_install": RECOMMENDED_LIGER_INSTALL,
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
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction  # noqa: F401

            info["has_rmsnorm_fn"] = True
        except Exception:
            pass
        try:
            from liger_kernel.ops.rope import LigerRopeFunction  # noqa: F401

            info["has_rope_fn"] = True
        except Exception:
            pass
        info["has_fused_linear_ce"] = hasattr(liger_tf, "LigerFusedLinearCrossEntropyLoss")
    except ImportError:
        pass
    return info


@dataclass
class FusionStatus:
    """Records what fusion strategy was applied and which kernels actually executed."""

    requested: str
    applied: str = "off"
    active: bool = False
    liger_info: dict[str, Any] = field(default_factory=dict)
    compiled_mlps: int = 0
    compiled_norms: int = 0
    compiled_token_scores: bool = False
    liger_swiglu_mlps: int = 0
    triton_swiglu_mlps: int = 0
    lm_head_chunk_size: int = DEFAULT_LM_HEAD_CHUNK
    lm_head_max_chunk_seen: int = 0
    kernels_ran: Counter = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_kernel(self, name: str, count: int = 1) -> None:
        with self._lock:
            self.kernels_ran[name] += count

    def record_lm_head_chunk(self, chunk_len: int) -> None:
        with self._lock:
            if chunk_len > self.lm_head_max_chunk_seen:
                self.lm_head_max_chunk_seen = int(chunk_len)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requested": self.requested,
                "applied": self.applied,
                "active": self.active,
                "liger_info": self.liger_info,
                "compiled_mlps": self.compiled_mlps,
                "compiled_norms": self.compiled_norms,
                "compiled_token_scores": self.compiled_token_scores,
                "liger_swiglu_mlps": self.liger_swiglu_mlps,
                "triton_swiglu_mlps": self.triton_swiglu_mlps,
                "lm_head_chunk_size": self.lm_head_chunk_size,
                "lm_head_max_chunk_seen": self.lm_head_max_chunk_seen,
                "kernels_ran": dict(sorted(self.kernels_ran.items())),
                "notes": list(self.notes),
            }


# ---- built-in Triton fused SwiGLU (silu(gate) * up) ----

_TRITON_KERNELS_LOADED = False
_triton_swiglu_fwd_kernel = None
_triton_swiglu_bwd_kernel = None


def _ensure_triton_swiglu():
    global _TRITON_KERNELS_LOADED, _triton_swiglu_fwd_kernel, _triton_swiglu_bwd_kernel
    if _TRITON_KERNELS_LOADED:
        return _triton_swiglu_fwd_kernel, _triton_swiglu_bwd_kernel
    import triton
    import triton.language as tl

    @triton.jit
    def _swiglu_fwd(g_ptr, u_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _swiglu_bwd(dout_ptr, g_ptr, u_ptr, dg_ptr, du_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dout * silu_g
        dg = dout * u * (sig * (1.0 + g * (1.0 - sig)))
        tl.store(dg_ptr + offs, dg, mask=mask)
        tl.store(du_ptr + offs, du, mask=mask)

    _triton_swiglu_fwd_kernel = _swiglu_fwd
    _triton_swiglu_bwd_kernel = _swiglu_bwd
    _TRITON_KERNELS_LOADED = True
    return _triton_swiglu_fwd_kernel, _triton_swiglu_bwd_kernel


class _TritonSiLUMulFunction(torch.autograd.Function if torch is not None else object):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        if n > 0:
            import triton

            fwd_k, _ = _ensure_triton_swiglu()
            grid = (triton.cdiv(n, 1024),)
            fwd_k[grid](g, u, out, n, BLOCK=1024)
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        dout = grad_out.contiguous()
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        n = g.numel()
        if n > 0:
            import triton

            _, bwd_k = _ensure_triton_swiglu()
            grid = (triton.cdiv(n, 1024),)
            bwd_k[grid](dout, g, u, dg, du, n, BLOCK=1024)
        return dg, du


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
    """Apply Liger kernels to a loaded model instance if installed and supported."""
    model_type = str(getattr(getattr(model, "config", None), "model_type", "qwen3_5") or "qwen3_5")
    info = probe_liger_support(model_type)
    status.liger_info = info
    if not info["installed"]:
        status.notes.append(f"liger_kernel not installed ({RECOMMENDED_LIGER_INSTALL})")
        return False

    applied_any = False
    try:
        from liger_kernel import transformers as liger_tf

        patcher = getattr(liger_tf, f"apply_liger_kernel_to_{model_type}", None)
        if patcher is not None:
            patcher(model=model)
            applied_any = True
            status.record_kernel(f"liger_{model_type}")
            status.notes.append(f"applied liger_tf.apply_liger_kernel_to_{model_type}")
        elif hasattr(liger_tf, "apply_liger_kernel_to_instance"):
            try:
                liger_tf.apply_liger_kernel_to_instance(model=model)
                applied_any = True
                status.record_kernel("liger_instance")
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
                                status.record_kernel("liger_swiglu")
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


def _apply_triton_swiglu(model: torch.nn.Module, layers: dict[str, Any], status: FusionStatus) -> int:
    """Patch MLP blocks with built-in Triton fused SiLU*Mul (works without liger_kernel on CUDA)."""
    if not _has_triton_cuda():
        return 0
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

                def _make_triton_fwd(m):
                    def triton_swiglu_forward(x: torch.Tensor) -> torch.Tensor:
                        if x.is_cuda:
                            status.record_kernel("triton_swiglu")
                            return m.down_proj(_TritonSiLUMulFunction.apply(m.gate_proj(x), m.up_proj(x)))
                        return m.down_proj(torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x))

                    return triton_swiglu_forward

                mlp.forward = _make_triton_fwd(mlp)
                count += 1
    if count > 0:
        status.triton_swiglu_mlps = count
        status.notes.append(f"applied built-in Triton SiLU*Mul to {count} MLP blocks")
    return count


def _apply_regional_compile(
    model: torch.nn.Module,
    layers: dict[str, Any],
    status: FusionStatus,
    *,
    compile_fn: Callable[..., Any] | None = None,
    backend: str = "inductor",
    compile_mlps: bool = True,
    compile_norms: bool = True,
) -> tuple[int, int]:
    """Wrap MLP and RMSNorm submodule forwards inside decoder layers with ``torch.compile(dynamic=False)``."""
    compiler = compile_fn or (lambda fn: torch.compile(fn, dynamic=False, backend=backend))
    n_mlps = 0
    n_norms = 0
    seen: set[int] = set()

    def _tracked(compiled_fn, kernel_name: str):
        @functools.wraps(compiled_fn)
        def wrapped(*args, **kwargs):
            status.record_kernel(kernel_name)
            return compiled_fn(*args, **kwargs)

        return wrapped

    for block in _decoder_blocks(model, layers):
        for name, child in block.named_children():
            if id(child) in seen:
                continue
            if compile_mlps and name in MLP_ATTR_NAMES:
                child.forward = _tracked(compiler(child.forward), "compiled_mlp")
                seen.add(id(child))
                n_mlps += 1
            elif compile_norms and _is_norm_module(name, child):
                child.forward = _tracked(compiler(child.forward), "compiled_norm")
                seen.add(id(child))
                n_norms += 1

    if compile_norms:
        base = getattr(model, "base_model", model)
        for name in ("norm", "final_layernorm"):
            norm_mod = getattr(base, name, None)
            if norm_mod is not None and id(norm_mod) not in seen:
                norm_mod.forward = _tracked(compiler(norm_mod.forward), "compiled_norm")
                seen.add(id(norm_mod))
                n_norms += 1

    status.compiled_mlps += n_mlps
    status.compiled_norms += n_norms
    return n_mlps, n_norms


# ---- chunked fused lm_head -> logprob (never materialises full [T, V] logits) ----


def chunked_lm_head_scores(
    head: torch.nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    recipe: Any,
    token_scores_fn: Callable[..., Any],
    *,
    chunk_size: int = DEFAULT_LM_HEAD_CHUNK,
    status: FusionStatus | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """No-grad chunked ``lm_head -> (log_p, log_q, inside)`` that never allocates full ``[T, V]`` logits."""
    n = int(targets.shape[0])
    if n == 0:
        empty_f = torch.empty(0, dtype=torch.float32, device=hidden.device)
        empty_b = torch.empty(0, dtype=torch.bool, device=hidden.device)
        return empty_f, empty_f, empty_b
    cs = max(1, int(chunk_size))
    log_p_out = torch.empty(n, dtype=torch.float32, device=hidden.device)
    log_q_out = torch.empty(n, dtype=torch.float32, device=hidden.device)
    inside_out = torch.empty(n, dtype=torch.bool, device=hidden.device)
    for i in range(0, n, cs):
        j = min(n, i + cs)
        if status is not None:
            status.record_lm_head_chunk(j - i)
        lp, lq, ins = token_scores_fn(head(hidden[i:j]), targets[i:j], recipe)
        log_p_out[i:j] = lp
        log_q_out[i:j] = lq
        inside_out[i:j] = ins
    if status is not None:
        status.record_kernel("fused_lm_head_score_old")
    return log_p_out, log_q_out, inside_out


def chunked_lm_head_ppo_backward(
    head: torch.nn.Module,
    leaf: torch.Tensor,
    targets: torch.Tensor,
    old: torch.Tensor,
    mask: torch.Tensor,
    advantage: float,
    count: int,
    n_rows: int,
    recipe: Any,
    token_scores_fn: Callable[..., Any],
    ppo_loss_fn: Callable[..., Any],
    *,
    chunk_size: int = DEFAULT_LM_HEAD_CHUNK,
    status: FusionStatus | None = None,
) -> float:
    """Chunked ``lm_head -> PPO loss -> backward`` into ``leaf.grad`` without keeping ``[T, V]`` logits."""
    n = int(targets.shape[0])
    cs = max(1, int(chunk_size))
    denom = float(count * n_rows)
    total_loss = 0.0
    for i in range(0, n, cs):
        j = min(n, i + cs)
        if status is not None:
            status.record_lm_head_chunk(j - i)
        _, log_q, inside = token_scores_fn(head(leaf[i:j]), targets[i:j], recipe)
        tok_loss = ppo_loss_fn(log_q, old[i:j], advantage, recipe)
        part = (tok_loss * (mask[i:j] & inside)).sum() / denom
        part.backward()
        total_loss += float(part.detach())
    if status is not None:
        status.record_kernel("fused_lm_head_train")
    return total_loss


def _install_fused_lm_head(
    train_job_mod: Any,
    packing_mod: Any | None,
    staged_mod: Any | None,
    status: FusionStatus,
    chunk_size: int,
) -> None:
    """Patch score_old / train_rows / packing / staged to use small-chunk lm_head -> logprob."""
    cs = max(1, int(chunk_size))
    status.lm_head_chunk_size = cs
    if hasattr(train_job_mod, "LOGIT_CHUNK"):
        train_job_mod.LOGIT_CHUNK = cs
    if staged_mod is not None and hasattr(staged_mod, "LOGIT_CHUNK"):
        staged_mod.LOGIT_CHUNK = cs

    from sn120_v2.gpu.batch import derail_keep

    # Patch train_job.score_old
    if hasattr(train_job_mod, "score_old"):

        @torch.no_grad()
        def fused_score_old(replica: Any, rows: Sequence[dict]) -> None:
            head = replica.model.get_output_embeddings()
            ts_fn = train_job_mod.token_scores
            for row in rows:
                targets = torch.tensor(row["tokens"], device=replica.device)
                hidden = replica.hidden(row["prompt_ids"] + row["tokens"])[0, len(row["prompt_ids"]) - 1 : -1]
                log_p, row["old"], mask = chunked_lm_head_scores(
                    head, hidden, targets, replica.recipe, ts_fn, chunk_size=cs, status=status
                )
                if row["capped"] and row["advantage"] < 0:
                    recipe = replica.recipe
                    mask[derail_keep(log_p.tolist(), recipe.derail_window, recipe.derail_threshold, recipe.derail_tail) :] = False
                row["mask"], row["count"] = mask, int(mask.sum())

        train_job_mod.score_old = fused_score_old

    # Patch Replica.train_rows
    replica_cls = getattr(train_job_mod, "Replica", None)
    if replica_cls is not None and hasattr(replica_cls, "train_rows"):

        def fused_train_rows(self, rows: Sequence[dict], n_rows: int) -> tuple[float, int]:
            head, loss, trained = self.model.get_output_embeddings(), 0.0, 0
            ts_fn = train_job_mod.token_scores
            ppo_fn = train_job_mod.ppo_loss
            for row in rows:
                targets = torch.tensor(row["tokens"], device=self.device)
                hidden = self.hidden(row["prompt_ids"] + row["tokens"])[0, len(row["prompt_ids"]) - 1 : -1]
                leaf = hidden.detach().requires_grad_(True)
                if "old" not in row:
                    with torch.no_grad():
                        log_p, row["old"], mask = chunked_lm_head_scores(
                            head, leaf, targets, self.recipe, ts_fn, chunk_size=cs, status=status
                        )
                    if row["capped"] and row["advantage"] < 0:
                        recipe = self.recipe
                        mask[derail_keep(log_p.tolist(), recipe.derail_window, recipe.derail_threshold, recipe.derail_tail) :] = False
                    row["mask"], row["count"] = mask, int(mask.sum())
                if not row["count"]:
                    continue
                loss += chunked_lm_head_ppo_backward(
                    head,
                    leaf,
                    targets,
                    row["old"],
                    row["mask"],
                    row["advantage"],
                    row["count"],
                    n_rows,
                    self.recipe,
                    ts_fn,
                    ppo_fn,
                    chunk_size=cs,
                    status=status,
                )
                hidden.backward(leaf.grad)
                trained += row["count"]
            return loss, trained

        replica_cls.train_rows = fused_train_rows

    # Patch packing.first_pass if available
    if packing_mod is not None and hasattr(packing_mod, "first_pass"):

        def fused_first_pass(replica: Any, row: dict, leaf: torch.Tensor, targets: torch.Tensor) -> None:
            head, recipe = replica.model.get_output_embeddings(), replica.recipe
            with torch.no_grad():
                log_p, row["old"], mask = chunked_lm_head_scores(
                    head, leaf, targets, recipe, train_job_mod.token_scores, chunk_size=cs, status=status
                )
            if row["capped"] and row["advantage"] < 0:
                mask[derail_keep(log_p.tolist(), recipe.derail_window, recipe.derail_threshold, recipe.derail_tail) :] = False
            row["mask"], row["count"] = mask, int(mask.sum())

        packing_mod.first_pass = fused_first_pass


def install_fusion(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    staged_mod: Any | None = None,
    *,
    mode: str = "auto",
    compile_backend: str = "inductor",
    compile_fn: Callable[..., Any] | None = None,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
) -> FusionStatus:
    """Monkeypatch ``train_job.add_lora``, ``token_scores``, and chunked ``lm_head`` for fusion."""
    norm_mode = parse_fusion_mode(mode)
    status = FusionStatus(requested=norm_mode, lm_head_chunk_size=lm_head_chunk)
    if norm_mode == "off":
        return status

    status.active = True
    _install_fused_lm_head(train_job_mod, packing_mod, staged_mod, status, chunk_size=lm_head_chunk)

    orig_add_lora = getattr(train_job_mod, "add_lora", None)
    if orig_add_lora is not None:

        @functools.wraps(orig_add_lora)
        def fused_add_lora(model: torch.nn.Module, recipe: Any, seed: int):
            layers = orig_add_lora(model, recipe, seed)
            # PersistentModelCache reuses the same base model across jobs; avoid double-wrapping children.
            if getattr(model, "_tsarena_fused_mode", None) == norm_mode:
                status.notes.append("reused fused model from persistent cache")
                return layers

            if norm_mode in ("liger", "auto"):
                ok = _try_apply_liger_to_model(model, layers, status)
                if ok:
                    if norm_mode == "auto" and not status.liger_info.get("has_model_patcher"):
                        _apply_regional_compile(
                            model,
                            layers,
                            status,
                            compile_fn=compile_fn,
                            backend=compile_backend,
                            compile_mlps=False,
                            compile_norms=True,
                        )
                        status.applied = "liger+compile-norms+fused-lm-head"
                    else:
                        status.applied = "liger+fused-lm-head"
                    model._tsarena_fused_mode = norm_mode
                    return layers
                if norm_mode == "liger":
                    raise RuntimeError(
                        f"Liger kernel fusion requested (--fast-fusion liger) but unavailable/unsupported: "
                        f"{status.notes}"
                    )
                status.notes.append("liger unavailable; using triton/compile fallback")

            if norm_mode in ("auto", "triton") and _has_triton_cuda():
                n_triton = _apply_triton_swiglu(model, layers, status)
                _apply_regional_compile(
                    model,
                    layers,
                    status,
                    compile_fn=compile_fn,
                    backend=compile_backend,
                    compile_mlps=(n_triton == 0),
                    compile_norms=True,
                )
                status.applied = "triton-swiglu+compile-norms+fused-lm-head"
            else:
                _apply_regional_compile(
                    model,
                    layers,
                    status,
                    compile_fn=compile_fn,
                    backend=compile_backend,
                )
                status.applied = (
                    "compile-all+fused-lm-head" if norm_mode == "compile-all" else "compile-blocks+fused-lm-head"
                )
            model._tsarena_fused_mode = norm_mode
            return layers

        train_job_mod.add_lora = fused_add_lora

    if norm_mode in ("compile-all", "auto", "triton") and hasattr(train_job_mod, "token_scores"):
        orig_ts = train_job_mod.token_scores
        compiler = compile_fn or (lambda fn: torch.compile(fn, dynamic=False, backend=compile_backend))
        compiled_ts = compiler(orig_ts)

        @functools.wraps(orig_ts)
        def tracked_ts(*args, **kwargs):
            status.record_kernel("compiled_token_scores")
            return compiled_ts(*args, **kwargs)

        train_job_mod.token_scores = tracked_ts
        if packing_mod is not None and hasattr(packing_mod, "token_scores"):
            packing_mod.token_scores = tracked_ts
        if staged_mod is not None and hasattr(staged_mod, "token_scores"):
            staged_mod.token_scores = tracked_ts
        status.compiled_token_scores = True

    return status
