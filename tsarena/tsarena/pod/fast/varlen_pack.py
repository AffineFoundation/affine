"""Varlen / document-masked sequence packing (``--fast-varlen-pack``, default OFF).

Packs multiple short rows into a single ``[1, sum(L_i)]`` micro-batch call with:
- per-document ``position_ids`` (resetting to 0 at every row boundary),
- ``cu_seqlens`` (int32 cumulative lengths) for FLA linear-attention & FlashAttn2,
- 4D block-diagonal causal ``attention_mask`` for SDPA / eager full attention.

Safety invariant: if the model contains linear-attention layers (e.g. Qwen3.5
GatedDeltaNet) and the runtime does not expose ``cu_seqlens`` support in FLA /
``causal_conv1d``, automatically falls back to standard per-row execution so
recurrent/conv state can never leak across document boundaries.
"""

from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

DEFAULT_VARLEN_MAX_TOKENS = 16384


def pack_varlen_bins(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """First-Fit-Decreasing bin packing of row indices with zero padding tokens."""
    cap = max(1, int(max_tokens))
    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    bins: list[list[int]] = []
    totals: list[int] = []
    for idx in order:
        ln = int(lengths[idx])
        placed = False
        for b_i, cur in enumerate(totals):
            if cur + ln <= cap:
                bins[b_i].append(idx)
                totals[b_i] = cur + ln
                placed = True
                break
        if not placed:
            bins.append([idx])
            totals.append(ln)
    return bins


def build_doc_causal_mask(
    doc_lengths: Sequence[int],
    *,
    dtype: Any,
    device: Any,
) -> "torch.Tensor":
    """4D additive block-diagonal causal mask ``[1, 1, T, T]`` (0 allowed, -inf blocked)."""
    total = sum(int(x) for x in doc_lengths)
    doc_ids = torch.empty(total, dtype=torch.long, device=device)
    pos = torch.empty(total, dtype=torch.long, device=device)
    at = 0
    for d, ln in enumerate(doc_lengths):
        ln_i = int(ln)
        doc_ids[at : at + ln_i] = d
        pos[at : at + ln_i] = torch.arange(ln_i, device=device)
        at += ln_i
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    causal = pos[:, None] >= pos[None, :]
    allowed = same_doc & causal
    neg_inf = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    mask = torch.full((1, 1, total, total), neg_inf, dtype=dtype, device=device)
    mask[0, 0].masked_fill_(allowed, 0.0)
    return mask


@dataclass(frozen=True)
class VarlenBatch:
    input_ids: Any  # [1, T] long
    position_ids: Any  # [1, T] long
    cu_seqlens: Any  # [N+1] int32
    max_seqlen: int
    doc_offsets: tuple[tuple[int, int], ...]  # (start, length) per doc


def build_varlen_inputs(seqs: Sequence[Sequence[int]], device: Any) -> VarlenBatch:
    """Concatenate variable-length token sequences into a single 1D packed batch."""
    flat_ids: list[int] = []
    flat_pos: list[int] = []
    cu = [0]
    offsets: list[tuple[int, int]] = []
    max_len = 0
    for s in seqs:
        ln = len(s)
        offsets.append((len(flat_ids), ln))
        flat_ids.extend(int(x) for x in s)
        flat_pos.extend(range(ln))
        cu.append(len(flat_ids))
        if ln > max_len:
            max_len = ln
    return VarlenBatch(
        input_ids=torch.tensor([flat_ids], dtype=torch.long, device=device),
        position_ids=torch.tensor([flat_pos], dtype=torch.long, device=device),
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=device),
        max_seqlen=max_len,
        doc_offsets=tuple(offsets),
    )


def _has_linear_attention_layers(model: Any) -> bool:
    for name, mod in model.named_modules():
        low_n = name.lower()
        low_c = type(mod).__name__.lower()
        if any(tag in low_n or tag in low_c for tag in ("linear_attn", "gated_delta", "deltanet", "mamba")):
            return True
    return False


def _fla_supports_cu_seqlens() -> bool:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        sig = inspect.signature(chunk_gated_delta_rule)
        return "cu_seqlens" in sig.parameters
    except Exception:
        return False


def _base_model_has_explicit_param(base_model: Any, param: str) -> bool:
    try:
        sig = inspect.signature(base_model.forward)
        return param in sig.parameters
    except Exception:
        return False


def _base_model_accepts_kwarg(base_model: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(base_model.forward)
        if kwarg in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except Exception:
        return False


def probe_varlen_support(model: Any) -> dict[str, Any]:
    """Determine whether varlen document-masked packing is exact for ``model``."""
    has_lin = _has_linear_attention_layers(model)
    base = getattr(model, "base_model", model)
    accepts_pos = _base_model_accepts_kwarg(base, "position_ids")
    explicit_cu_param = _base_model_has_explicit_param(base, "cu_seqlens")
    accepts_cu = _base_model_accepts_kwarg(base, "cu_seqlens")
    # Transformers Qwen3.5 expects `cu_seq_lens_q` in **kwargs (and pops it into `cu_seqlens=...`);
    # passing `cu_seqlens` directly causes `got multiple values for keyword argument 'cu_seqlens'`.
    cu_kwarg_name = "cu_seqlens" if explicit_cu_param else "cu_seq_lens_q"
    explicit_cu = bool(getattr(model, "_supports_varlen_cu_seqlens", False))
    fla_cu = _fla_supports_cu_seqlens()

    if not has_lin:
        return {
            "supported": True,
            "mode": "doc_mask",
            "has_linear_attn": False,
            "accepts_position_ids": accepts_pos,
            "accepts_cu_seqlens": accepts_cu,
            "cu_kwarg_name": cu_kwarg_name,
            "fla_cu_seqlens": fla_cu,
            "fallback_reason": None,
        }

    if explicit_cu or (fla_cu and accepts_cu):
        return {
            "supported": True,
            "mode": "fla_cu_seqlens",
            "has_linear_attn": True,
            "accepts_position_ids": accepts_pos,
            "accepts_cu_seqlens": accepts_cu,
            "cu_kwarg_name": cu_kwarg_name,
            "fla_cu_seqlens": fla_cu or explicit_cu,
            "fallback_reason": None,
        }

    return {
        "supported": False,
        "mode": "fallback_unpacked",
        "has_linear_attn": True,
        "accepts_position_ids": accepts_pos,
        "accepts_cu_seqlens": accepts_cu,
        "cu_kwarg_name": cu_kwarg_name,
        "fla_cu_seqlens": fla_cu,
        "fallback_reason": "linear_attn_without_cu_seqlens_wiring",
    }


@dataclass
class VarlenPackStatus:
    """Thread-safe telemetry for varlen document-masked packing."""

    enabled: bool = True
    max_tokens: int = DEFAULT_VARLEN_MAX_TOKENS
    mode: str = "unprobed"
    supported: bool = False
    fallback_reason: str | None = None
    micro_batches: int = 0
    packed_micro_batches: int = 0  # bins with >= 2 rows
    rows_total: int = 0
    fallback_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_probe(self, info: dict[str, Any]) -> None:
        with self._lock:
            self.mode = str(info["mode"])
            self.supported = bool(info["supported"])
            self.fallback_reason = info.get("fallback_reason")

    def record_bin(self, n_rows: int, *, fallback: bool = False) -> None:
        with self._lock:
            self.micro_batches += 1
            self.rows_total += int(n_rows)
            if fallback:
                self.fallback_calls += 1
            elif n_rows >= 2:
                self.packed_micro_batches += 1

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            avg = round(self.rows_total / self.micro_batches, 3) if self.micro_batches > 0 else 0.0
            return {
                "enabled": self.enabled,
                "max_tokens": self.max_tokens,
                "mode": self.mode,
                "supported": self.supported,
                "fallback_reason": self.fallback_reason,
                "micro_batches": self.micro_batches,
                "packed_micro_batches": self.packed_micro_batches,
                "rows_total": self.rows_total,
                "avg_rows_per_batch": avg,
                "fallback_calls": self.fallback_calls,
            }


def hidden_varlen(
    replica: Any,
    seqs: Sequence[Sequence[int]],
    status: VarlenPackStatus,
) -> tuple["torch.Tensor", tuple[tuple[int, int], ...]]:
    """Run one varlen-packed forward pass for ``seqs`` returning ``([1, T, H], doc_offsets)``."""
    vb = build_varlen_inputs(seqs, device=replica.device)
    base = replica.model.base_model
    info = probe_varlen_support(replica.model)
    status.record_probe(info)

    # Determine model compute dtype from first parameter
    first_param = next(base.parameters(), None)
    model_dtype = first_param.dtype if first_param is not None else torch.float32
    doc_mask = build_doc_causal_mask([len(s) for s in seqs], dtype=model_dtype, device=replica.device)

    kwargs: dict[str, Any] = {
        "input_ids": vb.input_ids,
        "attention_mask": doc_mask,
        "use_cache": False,
    }
    if info["accepts_position_ids"]:
        kwargs["position_ids"] = vb.position_ids
    if info["mode"] == "fla_cu_seqlens" and info["accepts_cu_seqlens"]:
        cu_key = info.get("cu_kwarg_name", "cu_seq_lens_q")
        kwargs[cu_key] = vb.cu_seqlens
        if cu_key == "cu_seq_lens_q":
            kwargs["cu_seq_lens_k"] = vb.cu_seqlens
            kwargs["max_length_q"] = vb.max_seqlen
            kwargs["max_length_k"] = vb.max_seqlen

    out = base(**kwargs).last_hidden_state
    return out, vb.doc_offsets


def install_varlen_pack(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    *,
    max_tokens: int = DEFAULT_VARLEN_MAX_TOKENS,
) -> VarlenPackStatus:
    """Monkeypatch ``score_old`` and ``Replica.train_rows`` for varlen document-masked packing."""
    status = VarlenPackStatus(enabled=True, max_tokens=max(1, int(max_tokens)))
    from sn120_v2.gpu.batch import derail_keep

    orig_score_old = getattr(train_job_mod, "score_old", None)
    replica_cls = getattr(train_job_mod, "Replica", None)
    orig_train_rows = getattr(replica_cls, "train_rows", None) if replica_cls is not None else None

    @torch.no_grad()
    def varlen_score_old(replica: Any, rows: Sequence[dict]) -> None:
        info = probe_varlen_support(replica.model)
        status.record_probe(info)
        if not info["supported"]:
            status.record_bin(len(rows), fallback=True)
            if orig_score_old is not None:
                orig_score_old(replica, rows)
            return

        head = replica.model.get_output_embeddings()
        ts_fn = train_job_mod.token_scores
        chunk = int(getattr(train_job_mod, "LOGIT_CHUNK", 2048))
        lengths = [len(r["prompt_ids"]) + len(r["tokens"]) for r in rows]
        for idxs in pack_varlen_bins(lengths, status.max_tokens):
            batch = [rows[i] for i in idxs]
            status.record_bin(len(batch))
            if len(batch) == 1:
                if orig_score_old is not None:
                    orig_score_old(replica, batch)
                continue
            seqs = [r["prompt_ids"] + r["tokens"] for r in batch]
            hidden, offsets = hidden_varlen(replica, seqs, status)
            for row, (doc_start, _) in zip(batch, offsets):
                start = doc_start + len(row["prompt_ids"]) - 1
                n = len(row["tokens"])
                targets = torch.tensor(row["tokens"], device=replica.device)
                h_row = hidden[0, start : start + n]
                parts = [ts_fn(head(h_row[i : i + chunk]), targets[i : i + chunk], replica.recipe) for i in range(0, n, chunk)]
                log_p, row["old"], mask = (torch.cat(part) for part in zip(*parts))
                if row["capped"] and row["advantage"] < 0:
                    rec = replica.recipe
                    mask[derail_keep(log_p.tolist(), rec.derail_window, rec.derail_threshold, rec.derail_tail) :] = False
                row["mask"], row["count"] = mask, int(mask.sum())

    if orig_score_old is not None:
        train_job_mod.score_old = varlen_score_old
        if packing_mod is not None and hasattr(packing_mod, "score_old"):
            packing_mod.score_old = varlen_score_old

    if replica_cls is not None and orig_train_rows is not None:

        def varlen_train_rows(self, rows: Sequence[dict], n_rows: int) -> tuple[float, int]:
            info = probe_varlen_support(self.model)
            status.record_probe(info)
            if not info["supported"]:
                status.record_bin(len(rows), fallback=True)
                return orig_train_rows(self, rows, n_rows)

            head = self.model.get_output_embeddings()
            ts_fn = train_job_mod.token_scores
            ppo_fn = train_job_mod.ppo_loss
            chunk = int(getattr(train_job_mod, "LOGIT_CHUNK", 2048))
            lengths = [len(r["prompt_ids"]) + len(r["tokens"]) for r in rows]
            loss, trained = 0.0, 0
            for idxs in pack_varlen_bins(lengths, status.max_tokens):
                batch = [rows[i] for i in idxs]
                status.record_bin(len(batch))
                if len(batch) == 1:
                    l_one, t_one = orig_train_rows(self, batch, n_rows)
                    loss += l_one
                    trained += t_one
                    continue
                seqs = [r["prompt_ids"] + r["tokens"] for r in batch]
                hidden, offsets = hidden_varlen(self, seqs, status)
                grad = None
                for row, (doc_start, _) in zip(batch, offsets):
                    start = doc_start + len(row["prompt_ids"]) - 1
                    n = len(row["tokens"])
                    targets = torch.tensor(row["tokens"], device=self.device)
                    leaf = hidden[0, start : start + n].detach().requires_grad_(True)
                    if "old" not in row:
                        with torch.no_grad():
                            parts = [ts_fn(head(leaf[i : i + chunk]), targets[i : i + chunk], self.recipe) for i in range(0, n, chunk)]
                        log_p, row["old"], mask = (torch.cat(part) for part in zip(*parts))
                        if row["capped"] and row["advantage"] < 0:
                            rec = self.recipe
                            mask[derail_keep(log_p.tolist(), rec.derail_window, rec.derail_threshold, rec.derail_tail) :] = False
                        row["mask"], row["count"] = mask, int(mask.sum())
                    if not row["count"]:
                        continue
                    for i in range(0, n, chunk):
                        _, log_q, inside = ts_fn(head(leaf[i : i + chunk]), targets[i : i + chunk], self.recipe)
                        token_loss = ppo_fn(log_q, row["old"][i : i + chunk], row["advantage"], self.recipe)
                        part = (token_loss * (row["mask"][i : i + chunk] & inside)).sum() / (row["count"] * n_rows)
                        part.backward()
                        loss += float(part.detach())
                    if grad is None:
                        grad = torch.zeros_like(hidden)
                    grad[0, start : start + n] = leaf.grad
                    trained += row["count"]
                if grad is not None:
                    hidden.backward(grad)
            return loss, trained

        replica_cls.train_rows = varlen_train_rows

    return status
