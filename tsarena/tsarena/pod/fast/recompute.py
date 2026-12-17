"""Adaptive + selective activation-recompute control (``--recompute on|auto|off``).

Stock ``v2/sn120_v2/gpu/train_job.py`` wraps every decoder layer in ``Replay``
(full activation checkpointing), which runs each decoder layer's forward twice
during training.

Modes (``--recompute`` / ``--fast-recompute`` / ``TSARENA_FAST_RECOMPUTE``):
- ``on`` (default): exact stock ``Replay`` gradient checkpointing (unchanged).
- ``off``: skip ``Replay`` on all layers (with per-call OOM fallback to ``Replay``).
- ``auto``: measure actual per-layer activation memory empirically on CUDA on
  the first call per bucket ``(B, T)`` (falling back to analytic estimate before
  measurement) and skip ``Replay`` on as many layers as fit the VRAM budget
  (all layers on B300 288 GB, or selective subset on B200 183 GB), with per-call
  OOM fallback.

Selective modes (``--recompute-selective`` / ``TSARENA_FAST_RECOMPUTE_SELECTIVE``):
- ``auto`` (default when ``--recompute auto``): budget-proportional — skip
  recompute on ``k = min(n_layers, budget // bytes_per_layer)`` layers and
  checkpoint only the remaining ``n_layers - k`` layers.
- ``none``: all-or-nothing per call.
- ``full-attn``: checkpoint only full-attention blocks; skip recompute on
  linear-attention blocks.
- ``linear-attn``: checkpoint only linear-attention blocks; skip recompute on
  full-attention blocks.
"""

from __future__ import annotations

import functools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

VALID_RECOMPUTE_MODES = ("on", "auto", "off")
VALID_SELECTIVE_MODES = ("auto", "none", "full-attn", "linear-attn")
DEFAULT_SAFETY_FRACTION = 0.72
DEFAULT_RESERVE_BYTES = 16 * 1024**3  # headroom for logits, optimizer, CUDA workspace

_TLS = threading.local()


def parse_recompute_mode(mode: str | None) -> str:
    if mode is None:
        return "on"
    m = str(mode).strip().lower()
    if not m or m in ("1", "true", "default"):
        return "on"
    if m in ("0", "false", "none"):
        return "off"
    if m not in VALID_RECOMPUTE_MODES:
        raise ValueError(f"invalid recompute mode {mode!r}; expected one of {VALID_RECOMPUTE_MODES}")
    return m


def parse_selective_mode(mode: str | None) -> str:
    if mode is None:
        return "auto"
    m = str(mode).strip().lower()
    if not m:
        return "auto"
    if m not in VALID_SELECTIVE_MODES:
        raise ValueError(f"invalid recompute_selective mode {mode!r}; expected one of {VALID_SELECTIVE_MODES}")
    return m


def _is_oom_error(exc: BaseException) -> bool:
    if torch is not None and hasattr(torch, "cuda") and hasattr(torch.cuda, "OutOfMemoryError"):
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _model_layer_count(model: Any) -> int:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    if n_layers <= 0:
        for m in model.modules():
            if isinstance(m, torch.nn.ModuleList) and len(m) > n_layers:
                n_layers = len(m)
    return max(1, n_layers)


def estimate_activation_bytes_per_layer(
    model: Any,
    batch_size: int,
    seq_len: int,
    *,
    dtype_bytes: int = 2,
) -> int:
    """Analytic per-layer saved activation bytes when skipping gradient checkpointing."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    hidden = int(getattr(text_cfg, "hidden_size", 0) or 0) or 4096
    inter = int(getattr(text_cfg, "intermediate_size", 0) or 0) or (hidden * 3)
    per_tok = (10 * hidden + 3 * inter) * max(1, int(dtype_bytes))
    return max(1, int(batch_size)) * max(1, int(seq_len)) * per_tok


def estimate_activation_bytes(
    model: Any,
    batch_size: int,
    seq_len: int,
    *,
    dtype_bytes: int = 2,
) -> int:
    """Analytic total saved forward activation bytes across all decoder layers."""
    return _model_layer_count(model) * estimate_activation_bytes_per_layer(
        model, batch_size, seq_len, dtype_bytes=dtype_bytes
    )


def available_activation_budget_bytes(
    device: str | Any,
    *,
    budget_bytes: int | None = None,
    safety_fraction: float = DEFAULT_SAFETY_FRACTION,
) -> int:
    """Return byte budget available for saved activations on ``device``."""
    if budget_bytes is not None:
        return max(0, int(budget_bytes))
    if torch is None:
        return 0
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 1024**3
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    usable = max(0, int(free_bytes) - min(DEFAULT_RESERVE_BYTES, int(total_bytes) // 8))
    return int(usable * safety_fraction)


def _is_linear_attn_block(block: Any) -> bool:
    if getattr(block, "layer_type", None) == "linear_attention":
        return True
    if hasattr(block, "linear_attn"):
        return True
    for name, mod in block.named_children():
        low_n = name.lower()
        low_c = type(mod).__name__.lower()
        if any(tag in low_n or tag in low_c for tag in ("linear_attn", "gated_delta", "deltanet")):
            return True
    return False


@dataclass
class RecomputeStatus:
    """Thread-safe telemetry for adaptive & selective recompute decisions."""

    mode: str = "on"
    selective: str = "auto"
    budget_bytes_override: int | None = None
    calls_recompute_on: int = 0
    calls_recompute_off: int = 0
    calls_recompute_selective: int = 0
    layer_calls_recompute_on: int = 0
    layer_calls_recompute_off: int = 0
    oom_fallbacks: int = 0
    oom_shapes: set[tuple[int, int]] = field(default_factory=set)
    measured_bucket_bytes_per_layer: dict[str, int] = field(default_factory=dict)
    empirical_bytes_per_layer_per_token: float | None = None
    decisions: dict[str, str] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_call(
        self,
        batch_size: int,
        seq_len: int,
        n_off: int,
        n_total: int,
        *,
        oom: bool = False,
    ) -> None:
        key = f"{batch_size}x{seq_len}"
        with self._lock:
            if oom:
                self.oom_fallbacks += 1
                self.oom_shapes.add((batch_size, seq_len))
                self.decisions[key] = "oom_fallback"
                self.calls_recompute_on += 1
            elif n_off <= 0:
                self.calls_recompute_on += 1
                self.decisions[key] = "on"
            elif n_off >= n_total:
                self.calls_recompute_off += 1
                self.decisions[key] = "off"
            else:
                self.calls_recompute_selective += 1
                self.decisions[key] = f"selective({n_off}/{n_total} off)"

    def record_layer(self, used_recompute: bool) -> None:
        with self._lock:
            if used_recompute:
                self.layer_calls_recompute_on += 1
            else:
                self.layer_calls_recompute_off += 1

    def record_empirical_layer_bytes(self, batch_size: int, seq_len: int, layer_bytes: int) -> None:
        if layer_bytes <= 0:
            return
        key = f"{batch_size}x{seq_len}"
        toks = max(1, int(batch_size) * int(seq_len))
        bpt = layer_bytes / toks
        with self._lock:
            prev = self.measured_bucket_bytes_per_layer.get(key)
            self.measured_bucket_bytes_per_layer[key] = max(prev, layer_bytes) if prev is not None else layer_bytes
            if self.empirical_bytes_per_layer_per_token is None:
                self.empirical_bytes_per_layer_per_token = bpt
            else:
                # Keep conservative upper-bound EMA so we don't underestimate peak
                self.empirical_bytes_per_layer_per_token = max(self.empirical_bytes_per_layer_per_token, bpt)

    def bytes_per_layer_for(self, model: Any, batch_size: int, seq_len: int) -> int:
        key = f"{batch_size}x{seq_len}"
        with self._lock:
            if key in self.measured_bucket_bytes_per_layer:
                return self.measured_bucket_bytes_per_layer[key]
            if self.empirical_bytes_per_layer_per_token is not None:
                return int(self.empirical_bytes_per_layer_per_token * max(1, batch_size * seq_len))
        return estimate_activation_bytes_per_layer(model, batch_size, seq_len)

    def is_oom_shape(self, batch_size: int, seq_len: int) -> bool:
        with self._lock:
            return (batch_size, seq_len) in self.oom_shapes

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            tot_layers = self.layer_calls_recompute_on + self.layer_calls_recompute_off
            unckpt_frac = round(self.layer_calls_recompute_off / tot_layers, 4) if tot_layers > 0 else 0.0
            return {
                "mode": self.mode,
                "selective": self.selective,
                "active": self.mode != "on",
                "budget_bytes_override": self.budget_bytes_override,
                "calls_recompute_on": self.calls_recompute_on,
                "calls_recompute_off": self.calls_recompute_off,
                "calls_recompute_selective": self.calls_recompute_selective,
                "layer_calls_recompute_on": self.layer_calls_recompute_on,
                "layer_calls_recompute_off": self.layer_calls_recompute_off,
                "uncheckpointed_fraction": unckpt_frac,
                "oom_fallbacks": self.oom_fallbacks,
                "oom_shapes": [f"{b}x{t}" for b, t in sorted(self.oom_shapes)],
                "empirical_bytes_per_layer_per_token": (
                    round(self.empirical_bytes_per_layer_per_token, 2)
                    if self.empirical_bytes_per_layer_per_token is not None
                    else None
                ),
                "measured_bucket_bytes_per_layer": dict(sorted(self.measured_bucket_bytes_per_layer.items())),
                "decisions": dict(sorted(self.decisions.items())),
            }


def _plan_uncheckpointed_layers(
    status: RecomputeStatus,
    model: Any,
    batch_size: int,
    seq_len: int,
    device: str | Any,
) -> tuple[int, str]:
    """Return ``(max_uncheckpointed_layers, selective_kind)`` for this forward call."""
    n_layers = _model_layer_count(model)
    if status.mode == "on" or status.is_oom_shape(batch_size, seq_len):
        return 0, "none"
    if status.mode == "off":
        return n_layers, "none"

    # mode == "auto"
    if status.selective in ("full-attn", "linear-attn"):
        return n_layers, status.selective

    budget = available_activation_budget_bytes(device, budget_bytes=status.budget_bytes_override)
    bpl = max(1, status.bytes_per_layer_for(model, batch_size, seq_len))
    fit_layers = int(budget // bpl)
    if status.selective == "none":
        return (n_layers if fit_layers >= n_layers else 0), "none"
    # selective == "auto": skip recompute on up to min(n_layers, fit_layers) layers
    return max(0, min(n_layers, fit_layers)), "budget"


def _adaptive_replayed(
    block: Any,
    layer_idx: int,
    is_linear: bool,
    train_job_mod: Any,
    status: RecomputeStatus,
    mem_probe_fn: Callable[[], int] | None = None,
):
    forward = block.forward
    lora_cls = getattr(train_job_mod, "LoraLinear", None)
    weights = []
    for m in block.modules():
        if lora_cls is not None and isinstance(m, lora_cls):
            weights.extend((m.lora_A, m.lora_B))
        elif hasattr(m, "lora_parameters"):
            weights.extend(m.lora_parameters())
    replay_cls = getattr(train_job_mod, "Replay", None)

    @functools.wraps(forward)
    def replayed(hidden_states, *args, **kwargs):
        if kwargs.get("past_key_values") is not None:
            raise RuntimeError("the training job runs the head without a cache")
        if not torch.is_grad_enabled() or not (weights or hidden_states.requires_grad):
            return forward(hidden_states, *args, **kwargs)

        plan = getattr(_TLS, "plan", None)
        if plan is None or replay_cls is None:
            return forward(hidden_states, *args, **kwargs)

        max_off: int = plan["max_off"]
        sel_kind: str = plan["sel_kind"]
        probe_needed: bool = plan["probe_needed"] and layer_idx == 0

        if sel_kind == "full-attn":
            skip_this = is_linear
        elif sel_kind == "linear-attn":
            skip_this = not is_linear
        else:
            skip_this = (layer_idx < max_off) or probe_needed

        if skip_this:
            plan["layers_off"] += 1
            status.record_layer(used_recompute=False)
            if probe_needed:
                plan["probe_needed"] = False
                dev = hidden_states.device
                before = mem_probe_fn() if mem_probe_fn is not None else (
                    torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
                )
                out = forward(hidden_states, *args, **kwargs)
                after = mem_probe_fn() if mem_probe_fn is not None else (
                    torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
                )
                delta = int(after - before)
                if delta > 0:
                    b_sz, s_len = plan["batch_size"], plan["seq_len"]
                    status.record_empirical_layer_bytes(b_sz, s_len, delta)
                    # Immediately recalibrate remaining layers of THIS forward pass using empirical delta!
                    if sel_kind == "budget":
                        budget = available_activation_budget_bytes(dev, budget_bytes=status.budget_bytes_override)
                        plan["max_off"] = max(1, min(plan["n_layers"], int(budget // delta)))
                return out
            return forward(hidden_states, *args, **kwargs)

        plan["layers_on"] += 1
        status.record_layer(used_recompute=True)
        return replay_cls.apply(lambda hidden: forward(hidden, *args, **kwargs), hidden_states, *weights)

    return replayed


def install_recompute(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    *,
    mode: str = "auto",
    selective: str = "auto",
    budget_bytes: int | None = None,
    mem_probe_fn: Callable[[], int] | None = None,
) -> RecomputeStatus:
    """Monkeypatch ``keep_one_graph``, ``Replica.hidden``, and ``packing.hidden_batch`` for adaptive/selective recompute."""
    norm_mode = parse_recompute_mode(mode)
    norm_sel = parse_selective_mode(selective)
    status = RecomputeStatus(mode=norm_mode, selective=norm_sel, budget_bytes_override=budget_bytes)
    if norm_mode == "on":
        return status

    orig_keep = getattr(train_job_mod, "keep_one_graph", None)
    if orig_keep is not None:

        @functools.wraps(orig_keep)
        def adaptive_keep_one_graph(model: Any, layers: dict[str, Any]) -> int:
            lora_ids = {id(layer) for layer in layers.values()}
            count = 0
            for stack in model.modules():
                if not isinstance(stack, torch.nn.ModuleList) or not any(id(m) in lora_ids for m in stack.modules()):
                    continue
                for idx, block in enumerate(stack):
                    block.forward = _adaptive_replayed(
                        block,
                        idx,
                        _is_linear_attn_block(block),
                        train_job_mod,
                        status,
                        mem_probe_fn=mem_probe_fn,
                    )
                    count += 1
            return count

        train_job_mod.keep_one_graph = adaptive_keep_one_graph

    def _run_with_policy(model: Any, device: Any, batch_size: int, seq_len: int, fn):
        if not torch.is_grad_enabled():
            return fn()
        n_layers = _model_layer_count(model)
        max_off, sel_kind = _plan_uncheckpointed_layers(status, model, batch_size, seq_len, device)
        key = f"{batch_size}x{seq_len}"
        can_probe = (
            status.mode == "auto"
            and sel_kind == "budget"
            and not status.is_oom_shape(batch_size, seq_len)
            and key not in status.measured_bucket_bytes_per_layer
            and (mem_probe_fn is not None or (torch.device(device).type == "cuda" and torch.cuda.is_available()))
        )
        prev_plan = getattr(_TLS, "plan", None)
        plan = {
            "max_off": max_off,
            "sel_kind": sel_kind,
            "n_layers": n_layers,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "probe_needed": can_probe,
            "layers_off": 0,
            "layers_on": 0,
        }
        _TLS.plan = plan
        try:
            out = fn()
            status.record_call(batch_size, seq_len, plan["layers_off"], n_layers)
            return out
        except Exception as exc:
            if (plan["layers_off"] > 0 or max_off > 0 or can_probe) and _is_oom_error(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _TLS.plan = {
                    "max_off": 0,
                    "sel_kind": "none",
                    "n_layers": n_layers,
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "probe_needed": False,
                    "layers_off": 0,
                    "layers_on": 0,
                }
                status.record_call(batch_size, seq_len, 0, n_layers, oom=True)
                return fn()
            raise
        finally:
            _TLS.plan = prev_plan

    replica_cls = getattr(train_job_mod, "Replica", None)
    if replica_cls is not None and hasattr(replica_cls, "hidden"):
        orig_hidden = replica_cls.hidden

        @functools.wraps(orig_hidden)
        def recompute_hidden(self, ids: Sequence[int]):
            return _run_with_policy(self.model, self.device, 1, len(ids), lambda: orig_hidden(self, ids))

        replica_cls.hidden = recompute_hidden

    if packing_mod is not None and hasattr(packing_mod, "hidden_batch"):
        orig_hidden_batch = packing_mod.hidden_batch

        @functools.wraps(orig_hidden_batch)
        def recompute_hidden_batch(replica: Any, rows: Sequence[Sequence[int]]):
            width = max((len(r) for r in rows), default=0)
            return _run_with_policy(
                replica.model,
                replica.device,
                len(rows),
                width,
                lambda: orig_hidden_batch(replica, rows),
            )

        packing_mod.hidden_batch = recompute_hidden_batch

    return status
