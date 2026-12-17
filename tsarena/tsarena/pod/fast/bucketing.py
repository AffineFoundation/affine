"""Length bucketing for single-GPU training: pad sequences to fixed bucket sizes.

Right-pads every sequence to a deterministic bucket length so Triton/FLA
autotune tables, cuDNN/SDPA execution plans, and Inductor graphs hit cached
entries across rows of varying length.

Correctness invariant for causal models (Qwen3.5 hybrid: causal SDPA + causal
conv1d + causal gated delta rule + per-token RMSNorm/MLP):
- Real tokens sit at positions ``0 .. orig_len - 1``; padding sits strictly at
  ``orig_len .. bucket_len - 1``.
- Real tokens only attend to earlier real tokens, never to padding.
- Output hidden states are sliced to ``[:, :orig_len, :]`` immediately on
  return, so padding tokens are excluded from ``lm_head``, logprobs, and loss,
  and receive strictly zero gradient in backward (contributing zero gradient to
  earlier real tokens).
- In default ``mask_mode="causal"``, no 4D attention mask is materialized,
  preserving FlashAttention / cuDNN ``is_causal=True`` fast paths (matching
  ``v2/sn120_v2/gpu/packing.py``). ``mask_mode="explicit"`` is also supported
  for models or tests requiring an explicit 2D ``attention_mask``.
"""

from __future__ import annotations

import functools
import math
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

DEFAULT_PAD_ID = 0
DEFAULT_GEOM_BASE = 2048
DEFAULT_GEOM_RATIO = 1.25
DEFAULT_GEOM_ALIGN = 256
DEFAULT_LIST_STEP = 2048


def parse_bucket_spec(spec: str | None) -> str | None:
    """Normalize a bucket spec string, returning None when bucketing is disabled."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if not s or s in ("off", "none", "0", "false"):
        return None
    # Validate eagerly so invalid CLI flags fail fast.
    _ = bucket_length(1, s)
    return s


def bucket_length(seq_len: int, spec: str) -> int:
    """Return the bucketed length (>= max(1, seq_len)) for ``spec``.

    Supported specs:
    - ``"2048"`` or ``"step:2048"``: round up to a multiple of N.
    - ``"geom"`` or ``"geom:2048:1.25"`` or ``"geom:2048:1.25:256"``:
      geometric progression starting at ``base`` with multiplier ``ratio``,
      each step rounded up to a multiple of ``align``.
    - ``"list:2048,4096,8192,..."``: smallest listed bucket >= ``seq_len``
      (above max listed bucket, rounds up to a multiple of 2048).
    """
    n = max(1, int(seq_len))
    s = str(spec).strip().lower()
    if s.isdigit():
        step = int(s)
        if step < 1:
            raise ValueError(f"bucket step must be >= 1, got {spec!r}")
        return ((n + step - 1) // step) * step

    if s.startswith("step:"):
        step = int(s.split(":", 1)[1])
        if step < 1:
            raise ValueError(f"bucket step must be >= 1, got {spec!r}")
        return ((n + step - 1) // step) * step

    if s == "geom" or s.startswith("geom:"):
        parts = s.split(":")[1:]
        base = int(parts[0]) if len(parts) >= 1 and parts[0] else DEFAULT_GEOM_BASE
        ratio = float(parts[1]) if len(parts) >= 2 and parts[1] else DEFAULT_GEOM_RATIO
        align = int(parts[2]) if len(parts) >= 3 and parts[2] else DEFAULT_GEOM_ALIGN
        if base < 1 or align < 1 or not math.isfinite(ratio) or ratio <= 1.0:
            raise ValueError(f"invalid geometric bucket spec: {spec!r}")
        b = base
        while b < n:
            nxt = int(math.ceil(b * ratio))
            nxt = ((nxt + align - 1) // align) * align
            b = max(b + align, nxt)
        return b

    if s.startswith("list:"):
        raw = [p.strip() for p in s.split(":", 1)[1].split(",") if p.strip()]
        if not raw:
            raise ValueError(f"empty bucket list spec: {spec!r}")
        buckets = sorted({int(p) for p in raw})
        if buckets[0] < 1:
            raise ValueError(f"bucket sizes must be >= 1, got {spec!r}")
        for b in buckets:
            if b >= n:
                return b
        return ((n + DEFAULT_LIST_STEP - 1) // DEFAULT_LIST_STEP) * DEFAULT_LIST_STEP

    raise ValueError(f"unsupported bucket spec: {spec!r}")


def enumerate_buckets(spec: str, min_len: int = 2048, max_len: int = 65536) -> list[int]:
    """Return sorted distinct bucket lengths covering ``[min_len, max_len]``."""
    lo = max(1, int(min_len))
    hi = max(lo, int(max_len))
    out: list[int] = []
    seen: set[int] = set()
    cur = lo
    while cur <= hi:
        b = bucket_length(cur, spec)
        if b not in seen:
            seen.add(b)
            out.append(b)
        cur = b + 1
    return out


@dataclass
class BucketStats:
    """Thread-safe counters for bucket hits, misses, and padding overhead."""

    spec: str
    mask_mode: str = "causal"
    calls: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    histogram: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, real_toks: int, bucket_len: int, batch_size: int = 1) -> None:
        with self._lock:
            self.calls += 1
            self.real_tokens += int(real_toks)
            self.padded_tokens += int(bucket_len) * int(batch_size)
            self.histogram[int(bucket_len)] += 1

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            overhead = (
                round((self.padded_tokens - self.real_tokens) / self.real_tokens, 4)
                if self.real_tokens > 0
                else 0.0
            )
            return {
                "spec": self.spec,
                "mask_mode": self.mask_mode,
                "calls": self.calls,
                "unique_buckets": len(self.histogram),
                "real_tokens": self.real_tokens,
                "padded_tokens": self.padded_tokens,
                "pad_overhead_frac": overhead,
                "histogram": {str(k): v for k, v in sorted(self.histogram.items())},
            }


def install_bucketing(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    *,
    spec: str,
    pad_id: int = DEFAULT_PAD_ID,
    mask_mode: str = "causal",
    stats: BucketStats | None = None,
) -> BucketStats:
    """Monkeypatch ``Replica.hidden`` and ``packing.hidden_batch`` to pad to buckets."""
    norm_spec = parse_bucket_spec(spec)
    if norm_spec is None:
        raise ValueError(f"install_bucketing called with disabled spec: {spec!r}")
    if mask_mode not in ("causal", "explicit"):
        raise ValueError(f"invalid bucket mask_mode: {mask_mode!r}")

    st = stats if stats is not None else BucketStats(spec=norm_spec, mask_mode=mask_mode)

    replica_cls = getattr(train_job_mod, "Replica", None)
    if replica_cls is not None and hasattr(replica_cls, "hidden"):
        orig_hidden = replica_cls.hidden

        @functools.wraps(orig_hidden)
        def bucketed_hidden(self, ids: Sequence[int]) -> torch.Tensor:
            orig_len = len(ids)
            target_len = bucket_length(orig_len, norm_spec)
            st.record(orig_len, target_len, batch_size=1)
            if target_len == orig_len:
                return orig_hidden(self, ids)
            padded = list(ids) + [pad_id] * (target_len - orig_len)
            if mask_mode == "explicit":
                input_ids = torch.tensor([padded], device=self.device)
                attn_mask = torch.zeros((1, target_len), dtype=torch.long, device=self.device)
                attn_mask[0, :orig_len] = 1
                out = self.model.base_model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                ).last_hidden_state
            else:
                out = orig_hidden(self, padded)
            return out[:, :orig_len, :]

        replica_cls.hidden = bucketed_hidden

    if packing_mod is not None and hasattr(packing_mod, "hidden_batch"):
        orig_hidden_batch = packing_mod.hidden_batch

        @functools.wraps(orig_hidden_batch)
        def bucketed_hidden_batch(replica: Any, rows: Sequence[Sequence[int]]) -> torch.Tensor:
            orig_width = max(len(ids) for ids in rows)
            target_width = bucket_length(orig_width, norm_spec)
            st.record(sum(len(ids) for ids in rows), target_width, batch_size=len(rows))
            if target_width == orig_width:
                return orig_hidden_batch(replica, rows)
            padded_rows = [list(ids) + [pad_id] * (target_width - len(ids)) for ids in rows]
            if mask_mode == "explicit":
                input_ids = torch.tensor(padded_rows, device=replica.device)
                attn_mask = torch.zeros((len(rows), target_width), dtype=torch.long, device=replica.device)
                for b, ids in enumerate(rows):
                    attn_mask[b, : len(ids)] = 1
                out = replica.model.base_model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                ).last_hidden_state
            else:
                out = orig_hidden_batch(replica, padded_rows)
            return out[:, :orig_width, :]

        packing_mod.hidden_batch = bucketed_hidden_batch

    return st
