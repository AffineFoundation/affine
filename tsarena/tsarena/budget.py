"""NOT THE VALIDATOR'S ADMISSION CHECK. For the SN120 FLOP cap (qwen4-35b-a3b-v1,
270,000,000,000,000,000 FLOPs) use the official checker, which vendors the
validator's own flop_budget.py unchanged:

  python -m sn120_flop_check check batch.json --tokenizer <qwen4 tokenizer dir>

This older estimator undercounts Qwen4-35B-A3B batches (its MoE pass
multipliers omit the 2 FLOPs per multiply-accumulate, and it counts attention
differently), so a batch it reports under the cap can still be rejected by the
validator with "rejected by FLOP check".

Per-batch training compute budget (Jacob's rule) at intake.

Computes exact analytical FLOPs for a staged seat batch from:
  - the base model's ``config.json`` (and ``*.safetensors`` headers if present),
    handling Qwen3.5 hybrid linear-attention (Gated DeltaNet) + full-attention
    layers and excluding embedding/vision weights while including ``lm_head``
  - the exact pass multipliers that ``v2/sn120_v2/gpu/train_job.py`` and
    ``staged.py`` execute per stage (GRPO vs SFT, ``steps``, ``minibatches``)

Miner-facing unit:
  ``weighted_tokens = flops / (6 * P)``
where ``P`` is the active non-embedding text parameter count of the base model
(including ``lm_head``).

CLI:
  python -m tsarena.budget --batches DIR --base DIR [--contract FILE]
                           [--flops-per-s F --target-min M] [--budget B]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

OVER_BUDGET_REASON = "over_compute_budget"
GDN_CHUNK_SIZE = 64

_EXCLUDE_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "vision_model.",
    "multi_modal_projector.",
    "mm_projector.",
)

_EMBED_SUBSTRINGS = (
    "embed_tokens",
    "word_embeddings",
    ".wte.",
    ".wpe.",
)


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """Architecture and active parameter counts of a base model."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    n_full_attn: int
    n_linear_attn: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    p_decoder_weights: int
    p_linear_attn_eq: int
    p_lm_head: int
    param_source: str  # "safetensors" | "config"
    is_moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    p_router: int = 0

    @property
    def p_decoder(self) -> int:
        return self.p_decoder_weights + self.p_linear_attn_eq

    @property
    def active_params(self) -> int:
        """Active text parameters P (excluding embeddings, including lm_head + linear-attn P-eq)."""
        return self.p_decoder + self.p_lm_head

    @property
    def active_weight_params(self) -> int:
        """Active non-embedding weight parameters (excluding linear-attn kernel P-eq)."""
        return self.p_decoder_weights + self.p_lm_head

    @property
    def full_attn_quad_coeff(self) -> int:
        """n_full_attn * n_heads * head_dim (forward causal attention FLOPs = 2 * coeff * L^2)."""
        return self.n_full_attn * self.num_attention_heads * self.head_dim


def _safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"truncated safetensors header: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header


def _count_params_from_safetensors(base_dir: Path, hidden_size: int, vocab_size: int, tie_embeddings: bool) -> tuple[int, int] | None:
    """Read safetensors JSON headers (no tensor data) to count exact active text params."""
    index_path = base_dir / "model.safetensors.index.json"
    shard_paths: list[Path] = []
    if index_path.exists():
        index_doc = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_doc.get("weight_map") or {}
        seen = sorted(set(weight_map.values()))
        shard_paths = [base_dir / name for name in seen if (base_dir / name).exists()]
        if len(shard_paths) != len(seen):
            return None
    else:
        shard_paths = sorted(base_dir.glob("*.safetensors"))
    if not shard_paths:
        return None

    decoder_params = 0
    lm_head_params = 0
    seen_names: set[str] = set()
    for shard in shard_paths:
        try:
            header = _safetensors_header(shard)
        except Exception:
            return None
        for name, meta in header.items():
            if name == "__metadata__" or name in seen_names or not isinstance(meta, dict):
                continue
            seen_names.add(name)
            shape = meta.get("shape") or []
            if not shape:
                continue
            numel = 1
            for dim in shape:
                numel *= int(dim)
            low = name.lower()
            if any(low.startswith(pref) for pref in _EXCLUDE_PREFIXES):
                continue
            if "lm_head" in low:
                lm_head_params += numel
                continue
            if any(sub in low for sub in _EMBED_SUBSTRINGS):
                continue
            # Count 2D+ matmul/conv weights (exclude 1D norms/biases for matmul FLOPs).
            if len(shape) >= 2:
                decoder_params += numel

    if lm_head_params == 0 and tie_embeddings:
        lm_head_params = hidden_size * vocab_size
    if decoder_params <= 0:
        return None
    return decoder_params, lm_head_params


def _linear_attn_fwd_flops_per_token(
    n_linear_attn: int,
    k_heads: int,
    k_dim: int,
    v_heads: int,
    v_dim: int,
    conv_k: int,
    chunk_size: int = GDN_CHUNK_SIZE,
) -> float:
    """Analytical forward FLOPs per token for custom Gated DeltaNet + causal_conv1d kernels."""
    if n_linear_attn <= 0:
        return 0.0
    d_k = k_heads * k_dim
    d_v = v_heads * v_dim
    # Per value head: state S is [k_dim, v_dim]:
    #   retrieve (S@k) + update (S += k@(v-S@k)^T) + read (S^T@q) = 6 * k_dim * v_dim
    #   intra-chunk causal matmuls (k^Tk, q^Tk, (q^Tk)@v) ~ 2 * C * (k_dim + v_dim)
    gdn_per_layer = v_heads * (6 * k_dim * v_dim + 2 * chunk_size * (k_dim + v_dim))
    # Depthwise causal conv1d over qkv channels (2*d_k + d_v) with kernel size conv_k.
    conv_per_layer = 2 * (2 * d_k + d_v) * conv_k
    return float(n_linear_attn * (gdn_per_layer + conv_per_layer))


def load_model_spec(base_dir: Path | str) -> ModelSpec:
    """Load base model architecture and active parameter counts from base_dir."""
    base = Path(base_dir)
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    def _get(key: str, default: Any = None) -> Any:
        if key in tcfg and tcfg[key] is not None:
            return tcfg[key]
        if key in cfg and cfg[key] is not None:
            return cfg[key]
        return default

    h = int(_get("hidden_size"))
    num_experts = int(_get("num_experts") or _get("num_local_experts") or 0)
    num_experts_per_tok = int(_get("num_experts_per_tok") or 0)
    moe_inter = int(_get("moe_intermediate_size") or 0)
    shared_inter = int(_get("shared_expert_intermediate_size") or moe_inter or 0)
    model_type = str(_get("model_type") or cfg.get("model_type") or "").lower()
    is_moe = num_experts > 1 or ("moe" in model_type and num_experts > 0)
    inter = int(_get("intermediate_size") or moe_inter or shared_inter)
    n_layers = int(_get("num_hidden_layers"))
    n_heads = int(_get("num_attention_heads"))
    n_kv_heads = int(_get("num_key_value_heads", n_heads))
    head_dim = int(_get("head_dim") or (h // n_heads))
    vocab = int(_get("vocab_size"))
    tie_emb = bool(_get("tie_word_embeddings", False))

    layer_types = _get("layer_types")
    full_interval = _get("full_attention_interval")
    if isinstance(layer_types, list) and layer_types:
        n_full = sum(1 for t in layer_types if "full" in str(t).lower())
        n_linear = sum(
            1
            for t in layer_types
            if any(tok in str(t).lower() for tok in ("linear", "delta", "mamba", "recurrent"))
        )
        if n_full + n_linear < len(layer_types):
            n_full += len(layer_types) - (n_full + n_linear)
    elif full_interval is not None and int(full_interval) > 0:
        n_full = n_layers // int(full_interval)
        n_linear = n_layers - n_full
    else:
        n_full = n_layers
        n_linear = 0

    k_heads = int(_get("linear_num_key_heads", n_heads))
    k_dim = int(_get("linear_key_head_dim", head_dim))
    v_heads = int(_get("linear_num_value_heads", n_heads))
    v_dim = int(_get("linear_value_head_dim", head_dim))
    conv_k = int(_get("linear_conv_kernel_dim", 4))

    lin_fwd_per_tok = _linear_attn_fwd_flops_per_token(n_linear, k_heads, k_dim, v_heads, v_dim, conv_k)
    p_linear_eq = int(round(lin_fwd_per_tok / 2.0))

    p_router = 0
    if is_moe:
        # MoE safetensors store all E experts; derive exact active P_active from config.
        d_q = n_heads * head_dim
        d_kv = n_kv_heads * head_dim
        q_mult = 2 if _get("attn_output_gate", False) else 1
        full_attn_params = h * (q_mult * d_q + 2 * d_kv) + d_q * h

        d_k = k_heads * k_dim
        d_v = v_heads * v_dim
        lin_attn_params = (
            h * (2 * d_k + d_v)  # in_proj_qkv
            + h * d_v            # in_proj_z
            + h * (2 * v_heads)  # in_proj_a + in_proj_b
            + d_v * h            # out_proj
            + (2 * d_k + d_v) * conv_k  # causal conv1d
        )
        router_per_layer = h * num_experts
        shared_per_layer = 3 * h * shared_inter
        routed_active_per_layer = num_experts_per_tok * 3 * h * moe_inter
        mlp_active_per_layer = router_per_layer + shared_per_layer + routed_active_per_layer
        p_router = n_layers * router_per_layer
        p_dec_weights = (
            n_full * (full_attn_params + mlp_active_per_layer)
            + n_linear * (lin_attn_params + mlp_active_per_layer)
        )
        p_lm = h * vocab
        source = "config_moe"
    else:
        st_counts = _count_params_from_safetensors(base, h, vocab, tie_emb)
        if st_counts is not None:
            p_dec_weights, p_lm = st_counts
            source = "safetensors"
        else:
            d_q = n_heads * head_dim
            d_kv = n_kv_heads * head_dim
            q_mult = 2 if _get("attn_output_gate", False) else 1
            full_layer_params = h * (q_mult * d_q + 2 * d_kv) + d_q * h + 3 * h * inter

            d_k = k_heads * k_dim
            d_v = v_heads * v_dim
            lin_layer_params = (
                h * (2 * d_k + d_v)  # in_proj_qkv
                + h * d_v            # in_proj_z
                + h * (2 * v_heads)  # in_proj_a + in_proj_b
                + d_v * h            # out_proj
                + (2 * d_k + d_v) * conv_k  # causal conv1d
                + 3 * h * inter      # SwiGLU MLP
            )
            p_dec_weights = n_full * full_layer_params + n_linear * lin_layer_params
            p_lm = h * vocab
            source = "config"

    return ModelSpec(
        hidden_size=h,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
        n_full_attn=n_full,
        n_linear_attn=n_linear,
        linear_num_key_heads=k_heads,
        linear_key_head_dim=k_dim,
        linear_num_value_heads=v_heads,
        linear_value_head_dim=v_dim,
        linear_conv_kernel_dim=conv_k,
        p_decoder_weights=int(p_dec_weights),
        p_linear_attn_eq=int(p_linear_eq),
        p_lm_head=int(p_lm),
        param_source=source,
        is_moe=is_moe,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        p_router=int(p_router),
    )


def estimate_lora_params(spec: ModelSpec, recipe: Any) -> int:
    """Estimate trainable LoRA parameter count sum(r * (in_f + out_f)) across target_modules."""
    rank = int(getattr(recipe, "rank", 0) or 0)
    targets = tuple(getattr(recipe, "target_modules", ()) or ())
    if rank <= 0 or not targets:
        return 0

    h = spec.hidden_size
    inter = spec.intermediate_size
    d_q = spec.num_attention_heads * spec.head_dim
    d_kv = spec.num_key_value_heads * spec.head_dim
    d_k = spec.linear_num_key_heads * spec.linear_key_head_dim
    d_v = spec.linear_num_value_heads * spec.linear_value_head_dim

    full_shapes = {
        "q_proj": (h, d_q),
        "k_proj": (h, d_kv),
        "v_proj": (h, d_kv),
        "o_proj": (d_q, h),
    }
    lin_shapes = {
        "in_proj_qkv": (h, 2 * d_k + d_v),
        "in_proj_z": (h, d_v),
        "out_proj": (d_v, h),
    }
    mlp_inter = spec.shared_expert_intermediate_size if spec.is_moe else inter
    mlp_shapes = {
        "gate_proj": (h, mlp_inter),
        "up_proj": (h, mlp_inter),
        "down_proj": (mlp_inter, h),
    }

    total = 0
    for name in targets:
        if name in full_shapes:
            inf, outf = full_shapes[name]
            total += spec.n_full_attn * rank * (inf + outf)
        elif name in lin_shapes:
            inf, outf = lin_shapes[name]
            total += spec.n_linear_attn * rank * (inf + outf)
        elif name in mlp_shapes:
            inf, outf = mlp_shapes[name]
            total += spec.num_hidden_layers * rank * (inf + outf)

    # For MoE models, add active (top-k) routed expert LoRA params per token unless
    # target_parameters is explicitly empty (attention-only mode).
    if spec.is_moe and spec.num_experts_per_tok > 0 and spec.moe_intermediate_size > 0:
        target_params = getattr(recipe, "target_parameters", None)
        moe_mode = getattr(recipe, "moe_lora_targets", "attn+experts")
        include_experts = (target_params is None and moe_mode != "attn") or bool(target_params)
        if include_experts:
            mi = spec.moe_intermediate_size
            per_expert_lora = rank * ((h + 2 * mi) + (mi + h))
            total += spec.num_hidden_layers * spec.num_experts_per_tok * per_expert_lora
    return int(total)


def linear_attn_kernel_flops(spec: ModelSpec, seq_lengths: Sequence[int], *, backward: bool = False, remat: bool = False) -> float:
    """Analytical FLOPs of custom FLA gated-delta + causal_conv1d kernels (missed by FlopCounterMode)."""
    total_tok = sum(int(L) for L in seq_lengths)
    fwd = 2.0 * spec.p_linear_attn_eq * total_tok
    if not backward:
        return fwd
    # Forward (1x) + backward (1x activation-grad, ~2x fwd -> 3x if remat, 2x without remat).
    return fwd * (3.0 if remat else 2.0)


def pass_flops(
    spec: ModelSpec,
    row_pairs: Sequence[tuple[int, int]],
    *,
    p_lora: int = 0,
    mode: str = "score_old",
    include_remat: bool = True,
) -> dict[str, float]:
    """Compute causal FLOPs for one pass over rows [(total_len, output_len), ...].

    Matches ``v2/sn120_v2/gpu/train_job.py`` (where ``keep_one_graph`` wraps 100%
    of decoder layers in ``Replay`` gradient checkpointing, while ``lm_head``
    runs outside ``Replay`` in ``LOGIT_CHUNK`` chunks):

    mode:
      - "score_old": forward-only pass (no Replay, no backward)
                     2*P_dec*L + 2*P_lm*T_out + 2*P_lora*L + 2*A_quad*L^2
      - "train":     frozen-base forward + Replay recompute + backward activation-grad
                     6*P_dec*L + 4*P_lm*T_out + 8*P_lora*L + 9*A_quad*L^2
                     (with ``include_remat=False``: 4*P_dec*L + 4*P_lm*T_out + 6*P_lora*L + 7*A_quad*L^2)
    """
    total_L = sum(L for L, _ in row_pairs)
    total_out = sum(T for _, T in row_pairs)
    sq_sum = sum(L * L for L, _ in row_pairs)
    a_quad = spec.full_attn_quad_coeff

    if spec.is_moe:
        # MoE analytical budget:
        #   score_old: 2 * P_active * tokens + attention (full-attn layers only) + router + active expert LoRA
        #   train:     4 * P_active * tokens + attention (full-attn layers only) + router + active expert LoRA
        # Note: spec.p_decoder includes spec.p_router; split out router_f explicitly so
        # total_flops = decoder_f + router_f + lm_f + lora_f + attn_f without double counting.
        p_non_router_dec = max(0, spec.p_decoder - spec.p_router)
        if mode == "score_old":
            decoder_f = 2.0 * p_non_router_dec * total_L
            router_f = 2.0 * spec.p_router * total_L
            lm_f = 2.0 * spec.p_lm_head * total_out
            lora_f = 2.0 * p_lora * total_L
            attn_f = 2.0 * a_quad * sq_sum
            triton_f = 2.0 * spec.p_linear_attn_eq * total_L
            remat_f = 0.0
        elif mode == "train":
            decoder_f = 4.0 * p_non_router_dec * total_L
            router_f = 4.0 * spec.p_router * total_L
            lm_f = 4.0 * spec.p_lm_head * total_out
            lora_f = 6.0 * p_lora * total_L
            attn_f = 7.0 * a_quad * sq_sum
            triton_f = 4.0 * spec.p_linear_attn_eq * total_L
            remat_f = 0.0
        else:
            raise ValueError(f"unknown mode: {mode}")
        total = decoder_f + router_f + lm_f + lora_f + attn_f
        return {
            "total_flops": total,
            "decoder_flops": decoder_f + router_f,
            "router_flops": router_f,
            "dense_matmul_flops": (decoder_f + router_f) - triton_f,
            "lm_head_flops": lm_f,
            "lora_flops": lora_f,
            "full_attn_flops": attn_f,
            "triton_linear_attn_flops": triton_f,
            "remat_extra_flops": remat_f,
            "tokens": total_L,
            "output_tokens": total_out,
            "seq_len_sq_sum": sq_sum,
        }

    if mode == "score_old":
        decoder_f = 2.0 * spec.p_decoder * total_L
        lm_f = 2.0 * spec.p_lm_head * total_out
        lora_f = 2.0 * p_lora * total_L
        attn_f = 2.0 * a_quad * sq_sum
        triton_f = 2.0 * spec.p_linear_attn_eq * total_L
        remat_f = 0.0
    elif mode == "train":
        if include_remat:
            # 100% of decoder layers are wrapped in Replay (2 fwd + 2 recompute + 2 bwd dX = 6*P_dec).
            # lm_head is outside Replay (2 fwd + 2 bwd dX = 4*P_lm).
            # LoRA: 2 fwd + 2 recompute + 4 bwd (dX, dA, dB) = 8*P_lora.
            # Causal full-attention: 2 fwd + 2 recompute + 5 bwd (2.5x fwd) = 9*A_quad*L^2.
            decoder_f = 6.0 * spec.p_decoder * total_L
            lm_f = 4.0 * spec.p_lm_head * total_out
            lora_f = 8.0 * p_lora * total_L
            attn_f = 9.0 * a_quad * sq_sum
            triton_f = 6.0 * spec.p_linear_attn_eq * total_L
            remat_f = 2.0 * spec.p_decoder * total_L + 2.0 * p_lora * total_L + 2.0 * a_quad * sq_sum
        else:
            decoder_f = 4.0 * spec.p_decoder * total_L
            lm_f = 4.0 * spec.p_lm_head * total_out
            lora_f = 6.0 * p_lora * total_L
            attn_f = 7.0 * a_quad * sq_sum
            triton_f = 4.0 * spec.p_linear_attn_eq * total_L
            remat_f = 0.0
    else:
        raise ValueError(f"unknown mode: {mode}")

    total = decoder_f + lm_f + lora_f + attn_f
    return {
        "total_flops": total,
        "decoder_flops": decoder_f,
        "dense_matmul_flops": decoder_f - triton_f,
        "lm_head_flops": lm_f,
        "lora_flops": lora_f,
        "full_attn_flops": attn_f,
        "triton_linear_attn_flops": triton_f,
        "remat_extra_flops": remat_f,
        "tokens": total_L,
        "output_tokens": total_out,
        "seq_len_sq_sum": sq_sum,
    }


class _ApproxTokenizer:
    """Fallback tokenizer (~4 chars/token) used only when HF tokenizer is unavailable."""

    unk_token_id = -1

    def convert_tokens_to_ids(self, token: str) -> int:
        return 1

    def apply_chat_template(self, messages: Sequence[dict[str, str]], **_kwargs: Any) -> str:
        return "\n".join(m.get("content", "") for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        n = max(1, (len(text) + 3) // 4)
        return [2] * n


def _load_tokenizer(base_dir: Path, tokenizer: Any = None) -> tuple[Any, str]:
    if tokenizer is not None:
        return tokenizer, "custom"
    try:
        import transformers

        tok = transformers.AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
        return tok, "hf"
    except Exception:
        return _ApproxTokenizer(), "approx_chars"


def _encode_rows_pure(tokenizer: Any, rows: Sequence[dict[str, Any]], recipe: Any) -> tuple[list[dict[str, Any]], int]:
    """Pure-Python mirror of train_job.encode (no torch dependency)."""
    from sn120_v2.gpu.batch import END_OF_TURN, fit_tokens, render_prompt_ids, shape

    eos = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if not isinstance(eos, int) or eos < 0 or eos == getattr(tokenizer, "unk_token_id", None):
        eos = 1
    prompts: dict[str, list[int]] = {}
    out: list[dict[str, Any]] = []
    dropped = 0
    outputs = [tokenizer.encode(row["output"], add_special_tokens=False) for row in rows]
    advantages = shape(rows, outputs, recipe) if recipe.length_penalty > 0 else [row["advantage"] for row in rows]
    for row, output, adv in zip(rows, outputs, advantages):
        if row["prompt"] not in prompts:
            prompts[row["prompt"]] = render_prompt_ids(tokenizer, row["prompt"])
        prompt_ids = prompts[row["prompt"]]
        tokens, capped, cut = fit_tokens(
            len(prompt_ids), output, eos, recipe.train_max_output_tokens, recipe.train_max_context_tokens
        )
        if not tokens:
            dropped += 1
            continue
        rec: dict[str, Any] = {
            "prompt_ids": prompt_ids,
            "tokens": tokens,
            "capped": capped,
            "truncated": cut,
            "advantage": adv,
        }
        if "kind" in row:
            rec["kind"] = row["kind"]
        out.append(rec)
    return out, dropped


def _stage_flops(
    spec: ModelSpec,
    encoded_rows: Sequence[dict[str, Any]],
    recipe: Any,
    *,
    is_staged: bool,
    stage_index: int,
) -> dict[str, Any]:
    """Compute exact FLOPs for one stage matching train_job.py / staged.py."""
    p_lora = estimate_lora_params(spec, recipe)
    steps = int(recipe.steps)
    minibatches = int(recipe.minibatches)

    if is_staged:
        grpo = [r for r in encoded_rows if r.get("kind", "grpo") == "grpo" and r["advantage"] != 0]
        sft = [r for r in encoded_rows if r.get("kind") == "sft" and recipe.sft_weight > 0]
    else:
        grpo = [r for r in encoded_rows if r["advantage"] != 0]
        sft = []

    grpo_pairs = [(len(r["prompt_ids"]) + len(r["tokens"]), len(r["tokens"])) for r in grpo]
    sft_pairs = [(len(r["prompt_ids"]) + len(r["tokens"]), len(r["tokens"])) for r in sft]

    # Exact trainer pass multipliers:
    # - Staged (staged.py): GRPO always runs 1 score_old + steps train; SFT runs 0 score_old + steps train.
    # - Flat (train_job.py):
    #     minibatches > 1 (run_minibatches): 1 score_old + steps train.
    #     minibatches == 1 (run): 0 separate score_old decoder pass (only 1 extra lm_head fwd on step 0) + steps train.
    grpo_score_passes = 1 if (is_staged or minibatches > 1) else 0
    extra_lm_head_fwd = 1 if (not is_staged and minibatches == 1 and steps > 0 and grpo_pairs) else 0

    grpo_score = pass_flops(spec, grpo_pairs, p_lora=p_lora, mode="score_old") if grpo_score_passes else None
    grpo_train = pass_flops(spec, grpo_pairs, p_lora=p_lora, mode="train") if (grpo_pairs and steps > 0) else None
    sft_train = pass_flops(spec, sft_pairs, p_lora=p_lora, mode="train") if (sft_pairs and steps > 0) else None

    stage_total_flops = 0.0
    if grpo_score is not None:
        stage_total_flops += grpo_score_passes * grpo_score["total_flops"]
    if extra_lm_head_fwd:
        stage_total_flops += 2.0 * spec.p_lm_head * sum(t for _, t in grpo_pairs)
    if grpo_train is not None:
        stage_total_flops += steps * grpo_train["total_flops"]
    if sft_train is not None:
        stage_total_flops += steps * sft_train["total_flops"]

    grpo_tokens = sum(L for L, _ in grpo_pairs)
    sft_tokens = sum(L for L, _ in sft_pairs)
    active_tokens = grpo_tokens + sft_tokens
    forward_tokens = grpo_tokens * (steps + grpo_score_passes) + sft_tokens * steps
    seq_sq = sum(L * L for L, _ in grpo_pairs) + sum(L * L for L, _ in sft_pairs)
    pass_seq_sq = (
        sum(L * L for L, _ in grpo_pairs) * (steps + grpo_score_passes)
        + sum(L * L for L, _ in sft_pairs) * steps
    )

    p_active = spec.active_params
    return {
        "stage": stage_index,
        "grpo_rows": len(grpo),
        "sft_rows": len(sft),
        "steps": steps,
        "minibatches": minibatches,
        "score_old_passes": grpo_score_passes,
        "p_lora": p_lora,
        "tokens": active_tokens,
        "forward_tokens": forward_tokens,
        "seq_len_sq_sum": seq_sq,
        "pass_seq_len_sq_sum": pass_seq_sq,
        "flops": stage_total_flops,
        "weighted_tokens": stage_total_flops / (6.0 * p_active) if p_active > 0 else 0.0,
    }


def batch_flops(
    seat_dir: Path | str,
    params: Any,
    base_dir: Path | str,
    *,
    tokenizer: Any = None,
    model_spec: ModelSpec | None = None,
) -> dict[str, Any]:
    """Compute per-batch training FLOPs and weighted_tokens for one staged seat directory."""
    from sn120_v2.admission import check_batch
    from sn120_v2.gpu.batch import staged_rows, training_rows
    from sn120_v2.params import Recipe

    seat_path = Path(seat_dir)
    base_path = Path(base_dir)
    spec = model_spec or load_model_spec(base_path)
    tok, tok_mode = _load_tokenizer(base_path, tokenizer=tokenizer)

    meta = json.loads((seat_path / "seat.json").read_bytes())
    raw = (seat_path / "batch.json").read_bytes()
    batch = check_batch(raw, meta["hotkey"], params)
    recipe = params.recipe.for_miner(batch.train)

    flops_by_stage: list[dict[str, Any]] = []
    if batch.stages:
        for idx, stage in enumerate(batch.frozen_stages()):
            st_recipe = recipe.for_miner(stage["train"])
            rows = staged_rows(stage, st_recipe)
            encoded, _ = _encode_rows_pure(tok, rows, st_recipe)
            flops_by_stage.append(_stage_flops(spec, encoded, st_recipe, is_staged=True, stage_index=idx))
    else:
        rows = training_rows(batch.groups, recipe.group_size)
        encoded, _ = _encode_rows_pure(tok, rows, recipe)
        flops_by_stage.append(_stage_flops(spec, encoded, recipe, is_staged=False, stage_index=0))

    total_flops = sum(s["flops"] for s in flops_by_stage)
    total_tokens = sum(s["tokens"] for s in flops_by_stage)
    total_forward_tokens = sum(s["forward_tokens"] for s in flops_by_stage)
    total_seq_sq = sum(s["seq_len_sq_sum"] for s in flops_by_stage)
    total_pass_seq_sq = sum(s["pass_seq_len_sq_sum"] for s in flops_by_stage)
    active_rows = sum(s["grpo_rows"] + s["sft_rows"] for s in flops_by_stage)
    p_active = spec.active_params
    weighted_tokens = total_flops / (6.0 * p_active) if p_active > 0 else 0.0

    return {
        "seat": str(meta.get("seat", seat_path.name)),
        "flops": total_flops,
        "flops_by_stage": flops_by_stage,
        "tokens": total_tokens,
        "forward_tokens": total_forward_tokens,
        "weighted_tokens": weighted_tokens,
        "seq_len_sq_sum": total_seq_sq,
        "pass_seq_len_sq_sum": total_pass_seq_sq,
        "active_rows": active_rows,
        "active_params": p_active,
        "p_decoder": spec.p_decoder,
        "p_lm_head": spec.p_lm_head,
        "n_full_attn": spec.n_full_attn,
        "n_linear_attn": spec.n_linear_attn,
        "param_source": spec.param_source,
        "tokenizer_mode": tok_mode,
    }


def reject_over_budget(
    seat: dict[str, Any] | Path | str,
    B: float | None,
    *,
    params: Any = None,
    base_dir: Path | str | None = None,
    tokenizer: Any = None,
    model_spec: ModelSpec | None = None,
) -> tuple[bool, str | None]:
    """Admission hook: reject a seat whose weighted_tokens exceed budget B.

    ``seat`` may be either a pre-computed ``batch_flops(...)`` dict or a seat
    directory path (in which case ``params`` and ``base_dir`` must be supplied).
    Returns ``(True, 'over_compute_budget')`` when over budget, else ``(False, None)``.
    """
    if B is None:
        return False, None
    if isinstance(seat, dict):
        wt = float(seat["weighted_tokens"])
    else:
        if params is None or base_dir is None:
            raise ValueError("params and base_dir are required when seat is a path")
        info = batch_flops(seat, params, base_dir, tokenizer=tokenizer, model_spec=model_spec)
        wt = float(info["weighted_tokens"])
    if wt > float(B):
        return True, OVER_BUDGET_REASON
    return False, None


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def distribution_summary(results: Sequence[dict[str, Any]]) -> dict[str, float]:
    wts = sorted(float(r["weighted_tokens"]) for r in results)
    return {
        "count": len(wts),
        "min": _percentile(wts, 0.0),
        "p50": _percentile(wts, 0.50),
        "p90": _percentile(wts, 0.90),
        "max": _percentile(wts, 1.0),
    }


def budget_for_time(active_params: int, flops_per_s: float, target_min: float) -> float:
    """Weighted-token budget B that fits in target_min minutes at flops_per_s."""
    if active_params <= 0 or flops_per_s <= 0 or target_min <= 0:
        raise ValueError("active_params, flops_per_s, and target_min must be positive")
    return (flops_per_s * target_min * 60.0) / (6.0 * active_params)


def format_budget_table(
    results: Sequence[dict[str, Any]],
    *,
    flops_per_s: float | None = None,
    budget_wt: float | None = None,
) -> str:
    cols = ["seat", "stages", "rows", "tokens", "seq_sq", "tflops", "w_tokens"]
    if flops_per_s:
        cols.append("est_min")
    if budget_wt is not None:
        cols.append("status")

    header = (
        f"{'seat':<22} {'stages':>6} {'rows':>6} {'tokens':>10} {'seq_sq':>12} "
        f"{'tflops':>10} {'w_tokens':>12}"
    )
    if flops_per_s:
        header += f" {'est_min':>8}"
    if budget_wt is not None:
        header += f" {'status':>8}"
    lines = [header, "-" * len(header)]

    for r in results:
        line = (
            f"{str(r['seat']):<22} {len(r['flops_by_stage']):>6} {r['active_rows']:>6} "
            f"{r['tokens']:>10} {r['seq_len_sq_sum']:>12} "
            f"{r['flops'] / 1e12:>10.2f} {r['weighted_tokens']:>12.1f}"
        )
        if flops_per_s:
            est_min = r["flops"] / (flops_per_s * 60.0)
            line += f" {est_min:>8.2f}"
        if budget_wt is not None:
            status = "OVER" if r["weighted_tokens"] > budget_wt else "OK"
            line += f" {status:>8}"
        lines.append(line)
    return "\n".join(lines)


def _default_params(contract_path: Path | None) -> Any:
    if contract_path is not None:
        from .hparams import contract

        return contract(contract_path)
    from sn120_v2.params import Params

    return Params()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute per-batch training FLOPs and weighted-token budgets.")
    parser.add_argument("--batches", type=Path, required=True, help="Directory of staged seat subdirectories")
    parser.add_argument("--base", type=Path, required=True, help="Base model directory with config.json")
    parser.add_argument("--contract", type=Path, default=None, help="Optional contract JSON (mining.json)")
    parser.add_argument("--flops-per-s", type=float, default=None, help="Achieved FLOPs/s (e.g. 3e14)")
    parser.add_argument("--target-min", type=float, default=None, help="Target wall minutes per batch")
    parser.add_argument("--budget", type=float, default=None, help="Explicit weighted-token budget B")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    params = _default_params(args.contract)
    spec = load_model_spec(args.base)
    tok, tok_mode = _load_tokenizer(args.base)

    seats = sorted(p for p in args.batches.iterdir() if p.is_dir())
    results = [batch_flops(seat, params, args.base, tokenizer=tok, model_spec=spec) for seat in seats]
    dist = distribution_summary(results)

    fit_budget = args.budget
    if args.flops_per_s is not None and args.target_min is not None:
        fit_budget = budget_for_time(spec.active_params, args.flops_per_s, args.target_min)

    if args.json:
        payload: dict[str, Any] = {
            "model": dataclasses.asdict(spec),
            "active_params": spec.active_params,
            "tokenizer_mode": tok_mode,
            "distribution_weighted_tokens": dist,
            "seats": results,
        }
        if fit_budget is not None:
            payload["budget_weighted_tokens"] = fit_budget
            payload["seats_within_budget"] = sum(1 for r in results if r["weighted_tokens"] <= fit_budget)
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Model: P={spec.active_params/1e9:.3f}B (decoder={spec.p_decoder/1e9:.3f}B, "
        f"lm_head={spec.p_lm_head/1e9:.3f}B, full_attn={spec.n_full_attn}, "
        f"linear_attn={spec.n_linear_attn}, source={spec.param_source}, tok={tok_mode})"
    )
    print(format_budget_table(results, flops_per_s=args.flops_per_s, budget_wt=fit_budget))
    print(
        f"\nWeighted tokens distribution (n={dist['count']}): "
        f"min={dist['min']:.1f}  p50={dist['p50']:.1f}  p90={dist['p90']:.1f}  max={dist['max']:.1f}"
    )
    if args.flops_per_s is not None and args.target_min is not None and fit_budget is not None:
        n_fit = sum(1 for r in results if r["weighted_tokens"] <= fit_budget)
        print(
            f"Target {args.target_min:.2f} min @ {args.flops_per_s/1e12:.1f} TF/s -> "
            f"B = {fit_budget:.1f} weighted tokens ({n_fit}/{len(results)} seats fit)"
        )
    elif fit_budget is not None:
        n_fit = sum(1 for r in results if r["weighted_tokens"] <= fit_budget)
        print(f"Budget B = {fit_budget:.1f} weighted tokens ({n_fit}/{len(results)} seats fit)")


if __name__ == "__main__":
    main()
