"""FLA Triton linear-attention kernel activation for Qwen3.5 (``--fast-linear-attn``).

Why transformers can silently fall back to pure-torch ``torch_chunk_gated_delta_rule``:
1. ``transformers`` >= 5.19 wraps ``torch_chunk_gated_delta_rule``,
   ``torch_recurrent_gated_delta_rule``, ``causal_conv1d_fn``, and
   ``causal_conv1d_update`` via ``@use_kernel_func_from_hub_with_fallback`` or
   module-level ``is_fast_path_available`` checks.
2. If any import fails, if ``causal_conv1d`` is missing/mismatched while ``fla``
   is installed, or if ``use_kernel_func_from_hub_with_fallback`` fails to
   resolve ``fla.ops.gated_delta_rule``, transformers silently falls back to
   pure-PyTorch ``torch_chunk_gated_delta_rule`` on all 24/32 linear-attention
   layers.

Modes (``--fast-linear-attn`` / ``TSARENA_FAST_LINEAR_ATTN``):
- ``off`` (default): leave transformers' default dispatch untouched.
- ``fla``: explicitly bind ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``,
  ``fused_recurrent_gated_delta_rule``, and ``causal_conv1d`` onto both the
  loaded ``transformers.models.qwen3_5.modeling_qwen3_5`` module and every
  linear-attention submodule instance; fail loudly if ``fla`` cannot be
  imported on CUDA.
- ``torch``: force pure-PyTorch reference path (useful for A/B parity checks).
- ``auto``: use ``fla`` when importable on CUDA, else fall back to ``torch``.

Records the exact kernel that ran and call counts in ``fast_meta["linear_attn"]``.
"""

from __future__ import annotations

import argparse
import copy
import functools
import importlib
import inspect
import json
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

VALID_LINEAR_ATTN_MODES = ("off", "fla", "torch", "auto")

_CHUNK_ATTRS = ("torch_chunk_gated_delta_rule", "chunk_gated_delta_rule")
_RECURRENT_ATTRS = (
    "torch_recurrent_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "recurrent_gated_delta_rule",
)
_CONV_FN_ATTRS = ("causal_conv1d_fn",)
_CONV_UPD_ATTRS = ("causal_conv1d_update", "torch_causal_conv1d_update")


def parse_linear_attn_mode(mode: str | None) -> str:
    if mode is None:
        return "off"
    m = str(mode).strip().lower()
    if not m or m in ("none", "0", "false"):
        return "off"
    if m not in VALID_LINEAR_ATTN_MODES:
        raise ValueError(f"invalid linear_attn mode {mode!r}; expected one of {VALID_LINEAR_ATTN_MODES}")
    return m


def _import_attr(module_names: Sequence[str], attr: str) -> tuple[Callable[..., Any] | None, str | None, str | None]:
    last_err: str | None = None
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr, None)
            if callable(fn):
                return fn, f"{mod_name}.{attr}", None
            last_err = f"{mod_name} has no callable {attr}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    return None, None, last_err


def probe_linear_attn_kernels() -> dict[str, Any]:
    """Probe availability of FLA and causal_conv1d kernels and record exact import diagnostics."""
    info: dict[str, Any] = {
        "fla_available": False,
        "fla_version": None,
        "fla_chunk_path": None,
        "fla_recurrent_path": None,
        "fla_error": None,
        "causal_conv1d_available": False,
        "causal_conv1d_version": None,
        "causal_conv1d_fn_path": None,
        "causal_conv1d_update_path": None,
        "causal_conv1d_error": None,
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
    }

    try:
        fla_mod = importlib.import_module("fla")
        info["fla_version"] = str(getattr(fla_mod, "__version__", "unknown"))
    except Exception as exc:
        info["fla_error"] = f"{type(exc).__name__}: {exc}"

    chunk_fn, chunk_path, chunk_err = _import_attr(
        ("fla.ops.gated_delta_rule", "fla.ops.gated_delta_rule.chunk"),
        "chunk_gated_delta_rule",
    )
    rec_fn, rec_path, rec_err = _import_attr(
        ("fla.ops.gated_delta_rule", "fla.ops.gated_delta_rule.fused_recurrent"),
        "fused_recurrent_gated_delta_rule",
    )
    info["fla_chunk_path"] = chunk_path
    info["fla_recurrent_path"] = rec_path
    info["fla_available"] = chunk_fn is not None
    if not info["fla_available"] and info["fla_error"] is None:
        info["fla_error"] = chunk_err or rec_err

    try:
        c1d_mod = importlib.import_module("causal_conv1d")
        info["causal_conv1d_version"] = str(getattr(c1d_mod, "__version__", "unknown"))
    except Exception as exc:
        info["causal_conv1d_error"] = f"{type(exc).__name__}: {exc}"

    c1d_fn, c1d_fn_path, c1d_fn_err = _import_attr(
        ("causal_conv1d", "causal_conv1d.causal_conv1d_interface"),
        "causal_conv1d_fn",
    )
    c1d_upd, c1d_upd_path, c1d_upd_err = _import_attr(
        ("causal_conv1d", "causal_conv1d.causal_conv1d_interface"),
        "causal_conv1d_update",
    )
    info["causal_conv1d_fn_path"] = c1d_fn_path
    info["causal_conv1d_update_path"] = c1d_upd_path
    info["causal_conv1d_available"] = c1d_fn is not None
    if not info["causal_conv1d_available"] and info["causal_conv1d_error"] is None:
        info["causal_conv1d_error"] = c1d_fn_err or c1d_upd_err

    return info


@dataclass
class LinearAttnStatus:
    """Thread-safe telemetry recording which linear-attention kernels were bound and actually ran."""

    requested: str
    applied: str = "off"
    active: bool = False
    probe: dict[str, Any] = field(default_factory=dict)
    orig_bindings: dict[str, str] = field(default_factory=dict)
    patched_modules: list[str] = field(default_factory=list)
    patched_instances: int = 0
    kernels_ran: Counter = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_kernel(self, name: str) -> None:
        with self._lock:
            self.kernels_ran[name] += 1

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requested": self.requested,
                "applied": self.applied,
                "active": self.active,
                "probe": dict(self.probe),
                "orig_bindings": dict(sorted(self.orig_bindings.items())),
                "patched_modules": list(self.patched_modules),
                "patched_instances": self.patched_instances,
                "kernels_ran": dict(sorted(self.kernels_ran.items())),
                "notes": list(self.notes),
            }


def _filter_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _first_tensor_device_type(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    if torch is None:
        return None
    for v in (*args, *kwargs.values()):
        if isinstance(v, torch.Tensor):
            return v.device.type
    return None


def _unwrap_torch_fallback(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Peel transformers hub_kernels decorator(s) to recover the underlying pure-torch function."""
    cur = fn
    seen: set[int] = set()
    while hasattr(cur, "__wrapped__") and id(cur) not in seen:
        seen.add(id(cur))
        nxt = cur.__wrapped__
        if not callable(nxt):
            break
        cur = nxt
    return cur


def _make_dispatch_wrapper(
    *,
    mode: str,
    fast_fn: Callable[..., Any] | None,
    torch_fn: Callable[..., Any],
    fast_label: str,
    torch_label: str,
    status: LinearAttnStatus,
    require_cuda_for_fast: bool = True,
) -> Callable[..., Any]:
    """Create a tracked wrapper that dispatches to ``fast_fn`` or ``torch_fn`` and records what ran."""
    fast_params = None
    if fast_fn is not None:
        try:
            sig = inspect.signature(fast_fn)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                fast_params = frozenset(sig.parameters)
        except (TypeError, ValueError):
            fast_params = None

    @functools.wraps(torch_fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        dev_type = _first_tensor_device_type(args, kwargs)
        can_use_fast = (
            mode in ("fla", "auto")
            and fast_fn is not None
            and (not require_cuda_for_fast or dev_type == "cuda")
        )
        if can_use_fast:
            status.record_kernel(fast_label)
            call_kw = {k: v for k, v in kwargs.items() if k in fast_params} if fast_params is not None else kwargs
            return fast_fn(*args, **call_kw)
        status.record_kernel(torch_label)
        return torch_fn(*args, **_filter_kwargs(torch_fn, kwargs))

    wrapped._tsarena_linear_attn_wrapped = True  # type: ignore[attr-defined]
    wrapped._tsarena_linear_attn_mode = mode  # type: ignore[attr-defined]
    wrapped._tsarena_orig_fn = torch_fn  # type: ignore[attr-defined]
    return wrapped


def _candidate_modeling_modules(model: Any | None = None) -> list[Any]:
    mods: list[Any] = []
    seen: set[int] = set()
    for name, mod in list(sys.modules.items()):
        if mod is None or name.startswith("torch._classes") or name == "torch.classes":
            continue
        md = getattr(mod, "__dict__", None)
        if not isinstance(md, dict):
            continue
        if (
            name.startswith("transformers.models.qwen3_5")
            or name.startswith("transformers.models.qwen3_next")
            or "torch_chunk_gated_delta_rule" in md
            or "Qwen3_5GatedDeltaNet" in md
        ):
            if id(mod) not in seen:
                seen.add(id(mod))
                mods.append(mod)
    if model is not None:
        m_mod = sys.modules.get(type(model).__module__)
        if m_mod is not None and id(m_mod) not in seen:
            seen.add(id(m_mod))
            mods.append(m_mod)
        for sub in model.modules():
            s_mod = sys.modules.get(type(sub).__module__)
            if s_mod is not None and id(s_mod) not in seen:
                smd = getattr(s_mod, "__dict__", {})
                if isinstance(smd, dict) and any(a in smd for a in (*_CHUNK_ATTRS, *_RECURRENT_ATTRS)):
                    seen.add(id(s_mod))
                    mods.append(s_mod)
    return mods


def patch_linear_attn_on_model(
    model: Any,
    status: LinearAttnStatus,
    *,
    mode: str,
    fla_chunk_fn: Callable[..., Any] | None = None,
    fla_recurrent_fn: Callable[..., Any] | None = None,
    conv1d_fn: Callable[..., Any] | None = None,
    conv1d_update_fn: Callable[..., Any] | None = None,
    require_cuda_for_fast: bool = True,
) -> None:
    """Bind FLA / causal_conv1d (or pure-torch) onto transformers modeling modules and model instances."""
    if fla_chunk_fn is None:
        fla_chunk_fn, _, _ = _import_attr(
            ("fla.ops.gated_delta_rule", "fla.ops.gated_delta_rule.chunk"),
            "chunk_gated_delta_rule",
        )
    if fla_recurrent_fn is None:
        fla_recurrent_fn, _, _ = _import_attr(
            ("fla.ops.gated_delta_rule", "fla.ops.gated_delta_rule.fused_recurrent"),
            "fused_recurrent_gated_delta_rule",
        )
    if conv1d_fn is None:
        conv1d_fn, _, _ = _import_attr(
            ("causal_conv1d", "causal_conv1d.causal_conv1d_interface"),
            "causal_conv1d_fn",
        )
    if conv1d_update_fn is None:
        conv1d_update_fn, _, _ = _import_attr(
            ("causal_conv1d", "causal_conv1d.causal_conv1d_interface"),
            "causal_conv1d_update",
        )

    if mode == "fla" and fla_chunk_fn is None:
        raise RuntimeError(
            f"--fast-linear-attn fla requested, but fla.ops.gated_delta_rule.chunk_gated_delta_rule "
            f"could not be imported: {status.probe.get('fla_error')}"
        )

    # 1. Patch module-level bindings in transformers modeling modules
    for mod in _candidate_modeling_modules(model):
        mod_name = getattr(mod, "__name__", str(mod))
        patched_this = False
        for attr_group, fast_fn, fast_lbl, torch_lbl in (
            (_CHUNK_ATTRS, fla_chunk_fn, "fla_chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"),
            (_RECURRENT_ATTRS, fla_recurrent_fn, "fla_fused_recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
            (_CONV_FN_ATTRS, conv1d_fn, "causal_conv1d_fn", "torch_causal_conv1d_fn"),
            (_CONV_UPD_ATTRS, conv1d_update_fn, "causal_conv1d_update", "torch_causal_conv1d_update"),
        ):
            for attr in attr_group:
                cur = getattr(mod, attr, None)
                if not callable(cur):
                    continue
                orig_raw = getattr(cur, "_tsarena_orig_fn", None) or _unwrap_torch_fallback(cur)
                status.orig_bindings.setdefault(
                    f"{mod_name}.{attr}",
                    f"{getattr(cur, '__module__', '?')}.{getattr(cur, '__qualname__', getattr(cur, '__name__', '?'))}",
                )
                wrapped = _make_dispatch_wrapper(
                    mode=mode,
                    fast_fn=fast_fn,
                    torch_fn=orig_raw,
                    fast_label=fast_lbl,
                    torch_label=torch_lbl,
                    status=status,
                    require_cuda_for_fast=require_cuda_for_fast,
                )
                setattr(mod, attr, wrapped)
                patched_this = True

        # Older transformers (< 5.20) gate fast path on module-level is_fast_path_available
        md = getattr(mod, "__dict__", {})
        if isinstance(md, dict) and "is_fast_path_available" in md:
            status.orig_bindings.setdefault(
                f"{mod_name}.is_fast_path_available", str(md["is_fast_path_available"])
            )
            if mode in ("fla", "auto") and fla_chunk_fn is not None:
                setattr(mod, "is_fast_path_available", True)
                patched_this = True
            elif mode == "torch":
                setattr(mod, "is_fast_path_available", False)
                patched_this = True

        if patched_this and mod_name not in status.patched_modules:
            status.patched_modules.append(mod_name)

    # 2. Patch instance-level bindings (some transformers versions bind self.chunk_gated_delta_rule in __init__)
    inst_count = 0
    for sub in model.modules():
        sub_dict = getattr(sub, "__dict__", {})
        touched = False
        for attr_group, fast_fn, fast_lbl, torch_lbl in (
            (_CHUNK_ATTRS, fla_chunk_fn, "fla_chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"),
            (_RECURRENT_ATTRS, fla_recurrent_fn, "fla_fused_recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
            (_CONV_FN_ATTRS, conv1d_fn, "causal_conv1d_fn", "torch_causal_conv1d_fn"),
            (_CONV_UPD_ATTRS, conv1d_update_fn, "causal_conv1d_update", "torch_causal_conv1d_update"),
        ):
            for attr in attr_group:
                if attr not in sub_dict:
                    continue
                cur = sub_dict[attr]
                if not callable(cur):
                    continue
                orig_raw = getattr(cur, "_tsarena_orig_fn", None) or _unwrap_torch_fallback(cur)
                status.orig_bindings.setdefault(
                    f"instance.{type(sub).__name__}.{attr}",
                    f"{getattr(cur, '__module__', '?')}.{getattr(cur, '__qualname__', getattr(cur, '__name__', '?'))}",
                )
                sub_dict[attr] = _make_dispatch_wrapper(
                    mode=mode,
                    fast_fn=fast_fn,
                    torch_fn=orig_raw,
                    fast_label=fast_lbl,
                    torch_label=torch_lbl,
                    status=status,
                    require_cuda_for_fast=require_cuda_for_fast,
                )
                touched = True
        if touched:
            inst_count += 1

    status.patched_instances += inst_count
    status.active = True
    if mode == "torch":
        status.applied = "torch"
    elif fla_chunk_fn is not None:
        c1d_tag = "+causal_conv1d" if conv1d_fn is not None else "+torch_conv1d"
        status.applied = f"fla{c1d_tag}"
    else:
        status.applied = "torch_fallback"


def install_linear_attn(
    train_job_mod: Any,
    *,
    mode: str = "fla",
    fla_chunk_fn: Callable[..., Any] | None = None,
    fla_recurrent_fn: Callable[..., Any] | None = None,
    conv1d_fn: Callable[..., Any] | None = None,
    conv1d_update_fn: Callable[..., Any] | None = None,
    require_cuda_for_fast: bool = True,
) -> LinearAttnStatus:
    """Monkeypatch ``train_job.load_head`` to activate FLA linear-attention kernels on loaded models."""
    norm_mode = parse_linear_attn_mode(mode)
    probe = probe_linear_attn_kernels()
    status = LinearAttnStatus(requested=norm_mode, probe=probe)
    if norm_mode == "off":
        return status

    if norm_mode == "fla" and fla_chunk_fn is None and not probe["fla_available"]:
        raise RuntimeError(
            f"--fast-linear-attn fla requested, but fla.ops.gated_delta_rule.chunk_gated_delta_rule "
            f"is unavailable: {probe.get('fla_error')}"
        )

    orig_load_head = getattr(train_job_mod, "load_head", None)
    if orig_load_head is not None:

        @functools.wraps(orig_load_head)
        def linear_attn_load_head(base_dir: str, dtype: str):
            model = orig_load_head(base_dir, dtype)
            patch_linear_attn_on_model(
                model,
                status,
                mode=norm_mode,
                fla_chunk_fn=fla_chunk_fn,
                fla_recurrent_fn=fla_recurrent_fn,
                conv1d_fn=conv1d_fn,
                conv1d_update_fn=conv1d_update_fn,
                require_cuda_for_fast=require_cuda_for_fast,
            )
            return model

        train_job_mod.load_head = linear_attn_load_head

    return status


# ---- GPU parity & speed benchmark CLI: bench-linear-attn ----


def _run_parity_bench(args: argparse.Namespace) -> dict[str, Any]:
    import transformers

    from sn120_v2.gpu import train_job
    from sn120_v2.params import Recipe
    from tsarena.hparams import contract
    from tsarena.pod.run_pod import make_job

    params = contract(args.contract)
    job, recipe_obj = make_job(args.seat, args.base, params, args.seed)
    recipe = Recipe.from_dict(job["recipe"]) if isinstance(job.get("recipe"), dict) else recipe_obj
    tok = transformers.AutoTokenizer.from_pretrained(str(args.base), local_files_only=True)
    raw_rows = job.get("rows") or (job.get("stages") or [{}])[0].get("rows") or []
    encoded, _ = train_job.encode(tok, raw_rows, recipe)
    encoded = sorted(encoded, key=lambda r: -(len(r["prompt_ids"]) + len(r["tokens"])))[: int(args.rows)]
    if not encoded:
        raise RuntimeError("no active rows found in seat batch")
    total_tokens = sum(len(r["prompt_ids"]) + len(r["tokens"]) for r in encoded)

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dtype = job.get("dtype", "bfloat16")
    train_job.one_thread_in_the_tuner()

    def _run_mode(mode_name: str):
        model = train_job.load_head(str(args.base), dtype).to(device).eval().requires_grad_(False)
        st = LinearAttnStatus(requested=mode_name, probe=probe_linear_attn_kernels())
        patch_linear_attn_on_model(model, st, mode=mode_name)
        layers = train_job.add_lora(model, recipe, args.seed)
        weights = [w for layer in layers.values() for w in (layer.lora_A, layer.lora_B)]
        train_job.keep_one_graph(model, layers)

        rep = object.__new__(train_job.Replica)
        rep.model, rep.device, rep.recipe, rep.layers, rep.weights = model, device, recipe, layers, weights

        rows_copy = copy.deepcopy(encoded)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        train_job.score_old(rep, rows_copy)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        score_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        loss, trained = rep.train_rows(rows_copy, len(rows_copy))
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        train_s = time.perf_counter() - t1

        old_lps = [r["old"].detach().float().cpu() for r in rows_copy]
        grads = {
            k: (v.lora_A.grad.detach().float().cpu(), v.lora_B.grad.detach().float().cpu())
            for k, v in layers.items()
            if v.lora_A.grad is not None and v.lora_B.grad is not None
        }
        del model, rep, layers, weights
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "score_s": round(score_s, 4),
            "train_s": round(train_s, 4),
            "score_tok_s": round(total_tokens / score_s, 1) if score_s > 0 else 0.0,
            "train_tok_s": round(total_tokens / train_s, 1) if train_s > 0 else 0.0,
            "loss": loss,
            "trained_tokens": trained,
            "old_lps": old_lps,
            "grads": grads,
            "linear_attn_meta": st.to_dict(),
        }

    ref = _run_mode("torch")
    fla = _run_mode("fla")

    lp_diffs = [(a - b).abs() for a, b in zip(fla["old_lps"], ref["old_lps"])]
    max_lp_diff = max(float(d.max()) for d in lp_diffs) if lp_diffs else 0.0
    mean_lp_diff = float(torch.cat(lp_diffs).mean()) if lp_diffs else 0.0

    max_grad_a_diff = 0.0
    max_grad_b_diff = 0.0
    for k, (ga, gb) in fla["grads"].items():
        if k in ref["grads"]:
            rga, rgb = ref["grads"][k]
            max_grad_a_diff = max(max_grad_a_diff, float((ga - rga).abs().max()))
            max_grad_b_diff = max(max_grad_b_diff, float((gb - rgb).abs().max()))

    return {
        "rows": len(encoded),
        "total_tokens": total_tokens,
        "row_lengths": [len(r["prompt_ids"]) + len(r["tokens"]) for r in encoded],
        "torch": {k: v for k, v in ref.items() if k not in ("old_lps", "grads")},
        "fla": {k: v for k, v in fla.items() if k not in ("old_lps", "grads")},
        "parity": {
            "loss_abs_diff": round(abs(fla["loss"] - ref["loss"]), 8),
            "logprob_max_abs_diff": round(max_lp_diff, 8),
            "logprob_mean_abs_diff": round(mean_lp_diff, 8),
            "grad_A_max_abs_diff": round(max_grad_a_diff, 8),
            "grad_B_max_abs_diff": round(max_grad_b_diff, 8),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m tsarena.pod.fast.linear_attn",
        description="A/B parity & speed bench for --fast-linear-attn fla vs pure-torch on real rows.",
    )
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--seat", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--rows", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json-out", type=Path, default=None)
    a = p.parse_args(argv)
    payload = _run_parity_bench(a)
    if a.json_out is not None:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
