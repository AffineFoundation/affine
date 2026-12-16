"""Adaptive activation-recompute control (``--recompute auto|on|off``).

Stock ``v2/sn120_v2/gpu/train_job.py`` wraps every decoder layer in ``Replay``
(full activation checkpointing), which runs each decoder layer's forward twice
during training (~3.5x slower than ``score_old``) even when B300 288 GiB VRAM
only peaks at 35-57 GiB.

Modes (``--recompute`` / ``--fast-recompute`` / ``TSARENA_FAST_RECOMPUTE``):
- ``on`` (default): exact stock ``Replay`` gradient checkpointing (unchanged).
- ``off``: skip ``Replay`` (keep autograd activations); still falls back to
  ``Replay`` on CUDA OOM for a given ``(batch_size, seq_len)`` shape.
- ``auto``: estimate activation memory for ``(batch_size, seq_len)`` against
  the GPU memory budget; skip ``Replay`` when it fits, keep ``Replay`` when it
  exceeds the budget, and fall back per call on OOM.
"""

from __future__ import annotations

import functools
import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

VALID_RECOMPUTE_MODES = ("on", "auto", "off")
DEFAULT_SAFETY_FRACTION = 0.72
DEFAULT_RESERVE_BYTES = 16 * 1024**3  # leave headroom for logits, optimizer, CUDA workspace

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


def _is_oom_error(exc: BaseException) -> bool:
    if torch is not None and hasattr(torch, "cuda") and hasattr(torch.cuda, "OutOfMemoryError"):
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def estimate_activation_bytes(
    model: Any,
    batch_size: int,
    seq_len: int,
    *,
    dtype_bytes: int = 2,
) -> int:
    """Estimate saved forward activation bytes when skipping gradient checkpointing.

    Accounts for per-layer attention/linear-attn projections, norms, residuals,
    and SwiGLU MLP intermediates:
      ``n_layers * B * T * (10 * H + 3 * I) * dtype_bytes``
    plus a small safety overhead for attention LSE / conv states.
    """
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    hidden = int(getattr(text_cfg, "hidden_size", 0) or 0)
    inter = int(getattr(text_cfg, "intermediate_size", 0) or 0)

    if n_layers <= 0:
        for m in model.modules():
            if isinstance(m, torch.nn.ModuleList) and len(m) > n_layers:
                n_layers = len(m)
        n_layers = max(1, n_layers)
    if hidden <= 0:
        hidden = 4096
    if inter <= 0:
        inter = hidden * 3

    per_tok_per_layer = (10 * hidden + 3 * inter) * max(1, int(dtype_bytes))
    return int(n_layers) * max(1, int(batch_size)) * max(1, int(seq_len)) * per_tok_per_layer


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
        # On CPU (unit tests / dry checks), default to a generous 1 GiB budget unless overridden.
        return 1024**3
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    usable = max(0, int(free_bytes) - min(DEFAULT_RESERVE_BYTES, int(total_bytes) // 8))
    return int(usable * safety_fraction)


@dataclass
class RecomputeStatus:
    """Thread-safe telemetry for adaptive recompute decisions."""

    mode: str = "on"
    budget_bytes_override: int | None = None
    calls_recompute_on: int = 0
    calls_recompute_off: int = 0
    oom_fallbacks: int = 0
    oom_shapes: set[tuple[int, int]] = field(default_factory=set)
    decisions: dict[str, str] = field(default_factory=dict)  # "BxT" -> "on"|"off"|"oom_fallback"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, batch_size: int, seq_len: int, used_recompute: bool, *, oom: bool = False) -> None:
        key = f"{batch_size}x{seq_len}"
        with self._lock:
            if oom:
                self.oom_fallbacks += 1
                self.oom_shapes.add((batch_size, seq_len))
                self.decisions[key] = "oom_fallback"
                self.calls_recompute_on += 1
            elif used_recompute:
                self.calls_recompute_on += 1
                self.decisions.setdefault(key, "on")
            else:
                self.calls_recompute_off += 1
                self.decisions[key] = "off"

    def is_oom_shape(self, batch_size: int, seq_len: int) -> bool:
        with self._lock:
            return (batch_size, seq_len) in self.oom_shapes

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "active": self.mode != "on",
                "budget_bytes_override": self.budget_bytes_override,
                "calls_recompute_on": self.calls_recompute_on,
                "calls_recompute_off": self.calls_recompute_off,
                "oom_fallbacks": self.oom_fallbacks,
                "oom_shapes": [f"{b}x{t}" for b, t in sorted(self.oom_shapes)],
                "decisions": dict(sorted(self.decisions.items())),
            }


def _should_skip_recompute(
    status: RecomputeStatus,
    model: Any,
    batch_size: int,
    seq_len: int,
    device: str | Any,
) -> bool:
    if status.mode == "on":
        return False
    if status.is_oom_shape(batch_size, seq_len):
        return False
    if status.mode == "off":
        return True
    # mode == "auto"
    est = estimate_activation_bytes(model, batch_size, seq_len)
    budget = available_activation_budget_bytes(device, budget_bytes=status.budget_bytes_override)
    return est <= budget


def _adaptive_replayed(block: Any, train_job_mod: Any):
    forward = block.forward
    lora_cls = getattr(train_job_mod, "LoraLinear", None)
    weights = (
        [w for m in block.modules() if isinstance(m, lora_cls) for w in (m.lora_A, m.lora_B)]
        if lora_cls is not None
        else []
    )
    replay_cls = getattr(train_job_mod, "Replay", None)

    @functools.wraps(forward)
    def replayed(hidden_states, *args, **kwargs):
        if kwargs.get("past_key_values") is not None:
            raise RuntimeError("the training job runs the head without a cache")
        if not torch.is_grad_enabled() or not (weights or hidden_states.requires_grad):
            return forward(hidden_states, *args, **kwargs)
        if getattr(_TLS, "skip_recompute", False) or replay_cls is None:
            return forward(hidden_states, *args, **kwargs)
        return replay_cls.apply(lambda hidden: forward(hidden, *args, **kwargs), hidden_states, *weights)

    return replayed


def install_recompute(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    *,
    mode: str = "auto",
    budget_bytes: int | None = None,
) -> RecomputeStatus:
    """Monkeypatch ``keep_one_graph``, ``Replica.hidden``, and ``packing.hidden_batch`` for adaptive recompute."""
    norm_mode = parse_recompute_mode(mode)
    status = RecomputeStatus(mode=norm_mode, budget_bytes_override=budget_bytes)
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
                for block in stack:
                    block.forward = _adaptive_replayed(block, train_job_mod)
                    count += 1
            return count

        train_job_mod.keep_one_graph = adaptive_keep_one_graph

    def _run_with_policy(model: Any, device: Any, batch_size: int, seq_len: int, fn):
        if not torch.is_grad_enabled():
            return fn()
        skip = _should_skip_recompute(status, model, batch_size, seq_len, device)
        prev = getattr(_TLS, "skip_recompute", False)
        _TLS.skip_recompute = skip
        try:
            out = fn()
            status.record(batch_size, seq_len, used_recompute=not skip)
            return out
        except Exception as exc:
            if skip and _is_oom_error(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _TLS.skip_recompute = False
                status.record(batch_size, seq_len, used_recompute=True, oom=True)
                return fn()
            raise
        finally:
            _TLS.skip_recompute = prev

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
