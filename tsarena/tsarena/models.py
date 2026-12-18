"""King-model registry for SN120 tsarena.

Centralizes architecture metadata, layer counts, exact active parameter counts,
LoRA target sets, rank caps, and serving defaults for supported king models.
Default remains ``qwen3.5-9b`` so all existing 9B code paths behave identically.

Module / parameter names for ``qwen3_5_moe`` were verified directly against:
- ``transformers==5.19.0`` / ``5.27.0``:
  - ``transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py``:
    ``Qwen3_5MoeExperts`` (``@use_experts_implementation``) defines 3D
    ``nn.Parameter`` tensors ``gate_up_proj`` ``(E, 2*I, H)`` and
    ``down_proj`` ``(E, H, I)``; ``Qwen3_5MoeSparseMoeBlock`` defines
    ``gate`` (router), ``experts``, ``shared_expert`` (``gate_proj``,
    ``up_proj``, ``down_proj``), and ``shared_expert_gate``.
- ``peft==0.22.0``:
  - ``peft/tuners/lora/layer.py`` (``ParamWrapper``): targeting
    ``target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]``
    saves flattened 2D weights under ``...mlp.experts.base_layer.lora_{A,B}.weight``
    and ``...mlp.experts.lora_{A,B}.weight``.
- ``vllm==0.32.0``:
  - ``vllm/model_executor/models/qwen3_5.py``:
    ``Qwen3_5MoeForConditionalGeneration.is_3d_moe_weight = True``.
  - ``vllm/lora/model_manager.py`` (``_stack_moe_lora_weights``): loads the
    exact PEFT ``ParamWrapper`` layout with HF multimodal prefix
    ``base_model.model.model.language_model.layers.{i}...``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

DEFAULT_KING_MODEL = "qwen3.5-9b"

ATTN_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)

MLP_LORA_MODULES: tuple[str, ...] = (
    "gate_proj",
    "up_proj",
    "down_proj",
)

MOE_EXPERT_TARGET_PARAMETERS: tuple[str, ...] = (
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
)

MOE_EXPERT_MAX_RANK = 16


@dataclasses.dataclass(frozen=True)
class KingModelSpec:
    """Static architecture, training, and serving specification for a king model."""

    key: str
    hf_id: str
    model_type: str
    architecture: str
    is_moe: bool
    num_hidden_layers: int
    full_attention_layers: tuple[int, ...]
    linear_attention_layers: tuple[int, ...]
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attn_output_gate: bool
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    vocab_size: int
    mtp_layers: int
    lora_targets_attn: tuple[str, ...]
    lora_targets_mlp: tuple[str, ...]
    lora_target_parameters_experts: tuple[str, ...]
    experts_implementation: str | None
    max_expert_lora_rank: int | None
    default_max_loras_per_gpu: int
    needs_triton_moe_lora_workaround: bool
    default_lora_dtype: str = "float32"

    @property
    def n_full_attn(self) -> int:
        return len(self.full_attention_layers)

    @property
    def n_linear_attn(self) -> int:
        return len(self.linear_attention_layers)

    @property
    def active_decoder_params(self) -> int:
        """Exact active non-embedding decoder weight count (2D+ projections)."""
        h = self.hidden_size
        d_q = self.num_attention_heads * self.head_dim
        d_kv = self.num_key_value_heads * self.head_dim
        q_mult = 2 if self.attn_output_gate else 1
        full_attn = h * (q_mult * d_q + 2 * d_kv) + d_q * h

        d_k = self.linear_num_key_heads * self.linear_key_head_dim
        d_v = self.linear_num_value_heads * self.linear_value_head_dim
        lin_attn = (
            h * (2 * d_k + d_v)
            + h * d_v
            + h * (2 * self.linear_num_value_heads)
            + d_v * h
            + (2 * d_k + d_v) * self.linear_conv_kernel_dim
        )

        if self.is_moe:
            router = h * self.num_experts
            shared = 3 * h * self.shared_expert_intermediate_size
            routed_active = self.num_experts_per_tok * 3 * h * self.moe_intermediate_size
            mlp_active = router + shared + routed_active
        else:
            mlp_active = 3 * h * self.intermediate_size

        return (
            self.n_full_attn * (full_attn + mlp_active)
            + self.n_linear_attn * (lin_attn + mlp_active)
        )

    @property
    def lm_head_params(self) -> int:
        return self.hidden_size * self.vocab_size

    @property
    def active_params(self) -> int:
        """Active non-embedding text parameters P_active (decoder active + lm_head)."""
        return self.active_decoder_params + self.lm_head_params

    def lora_targets(self, mode: str = "attn+experts") -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return ``(target_modules, target_parameters)`` for the requested mode.

        For dense models (9B), returns ``(attn + mlp, ())`` regardless of mode.
        For MoE models:
          - ``"attn"``: attention + linear-attention projections only, no expert params.
          - ``"attn+experts"``: attention + linear-attention + shared_expert MLP + fused 3D routed experts.
        """
        if not self.is_moe:
            return self.lora_targets_attn + self.lora_targets_mlp, ()
        if mode == "attn":
            return self.lora_targets_attn, ()
        if mode == "attn+experts":
            return self.lora_targets_attn + self.lora_targets_mlp, self.lora_target_parameters_experts
        raise ValueError(f"unknown moe_lora_targets mode {mode!r}; expected 'attn' or 'attn+experts'")

    def estimate_lora_params(self, rank: int, mode: str = "attn+experts") -> int:
        """Exact trainable LoRA parameter count for ``rank`` and ``mode``."""
        if rank <= 0:
            return 0
        target_modules, target_parameters = self.lora_targets(mode)
        h = self.hidden_size
        d_q = self.num_attention_heads * self.head_dim
        d_kv = self.num_key_value_heads * self.head_dim
        q_out = (2 if self.attn_output_gate else 1) * d_q
        d_k = self.linear_num_key_heads * self.linear_key_head_dim
        d_v = self.linear_num_value_heads * self.linear_value_head_dim

        full_shapes = {
            "q_proj": (h, q_out),
            "k_proj": (h, d_kv),
            "v_proj": (h, d_kv),
            "o_proj": (d_q, h),
        }
        lin_shapes = {
            "in_proj_qkv": (h, 2 * d_k + d_v),
            "in_proj_z": (h, d_v),
            "in_proj_b": (h, self.linear_num_value_heads),
            "in_proj_a": (h, self.linear_num_value_heads),
            "out_proj": (d_v, h),
        }
        mlp_i = self.shared_expert_intermediate_size if self.is_moe else self.intermediate_size
        mlp_shapes = {
            "gate_proj": (h, mlp_i),
            "up_proj": (h, mlp_i),
            "down_proj": (mlp_i, h),
        }

        total = 0
        for name in target_modules:
            if name in full_shapes:
                inf, outf = full_shapes[name]
                total += self.n_full_attn * rank * (inf + outf)
            elif name in lin_shapes:
                inf, outf = lin_shapes[name]
                total += self.n_linear_attn * rank * (inf + outf)
            elif name in mlp_shapes:
                inf, outf = mlp_shapes[name]
                total += self.num_hidden_layers * rank * (inf + outf)

        if self.is_moe and target_parameters:
            e = self.num_experts
            mi = self.moe_intermediate_size
            for pname in target_parameters:
                if pname.endswith("gate_up_proj"):
                    total += self.num_hidden_layers * e * rank * (h + 2 * mi)
                elif pname.endswith("down_proj"):
                    total += self.num_hidden_layers * e * rank * (mi + h)
        return int(total)

    def estimate_adapter_bytes(
        self,
        rank: int,
        mode: str = "attn+experts",
        *,
        dtype_bytes: int | None = None,
    ) -> int:
        """Estimated on-disk safetensors size in bytes for this adapter."""
        if dtype_bytes is None:
            dtype_bytes = 2 if self.default_lora_dtype in ("bfloat16", "float16") else 4
        return self.estimate_lora_params(rank, mode) * int(dtype_bytes)


def _layer_split(num_layers: int, full_interval: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    full = tuple(i for i in range(num_layers) if (i + 1) % full_interval == 0)
    linear = tuple(i for i in range(num_layers) if (i + 1) % full_interval != 0)
    return full, linear


_FULL_9B, _LIN_9B = _layer_split(32, 4)
_FULL_35B, _LIN_35B = _layer_split(40, 4)

QWEN3_5_9B = KingModelSpec(
    key="qwen3.5-9b",
    hf_id="Qwen/Qwen3.5-9B",
    model_type="qwen3_5",
    architecture="Qwen3_5ForConditionalGeneration",
    is_moe=False,
    num_hidden_layers=32,
    full_attention_layers=_FULL_9B,
    linear_attention_layers=_LIN_9B,
    hidden_size=4096,
    intermediate_size=12288,
    moe_intermediate_size=0,
    shared_expert_intermediate_size=0,
    num_experts=0,
    num_experts_per_tok=0,
    num_attention_heads=16,
    num_key_value_heads=4,
    head_dim=256,
    attn_output_gate=True,
    linear_num_key_heads=16,
    linear_key_head_dim=128,
    linear_num_value_heads=32,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    vocab_size=248320,
    mtp_layers=1,
    lora_targets_attn=ATTN_LORA_MODULES,
    lora_targets_mlp=MLP_LORA_MODULES,
    lora_target_parameters_experts=(),
    experts_implementation=None,
    max_expert_lora_rank=None,
    default_max_loras_per_gpu=32,
    needs_triton_moe_lora_workaround=False,
    default_lora_dtype="float32",
)

QWEN3_6_35B_A3B = KingModelSpec(
    key="qwen3.6-35b-a3b",
    hf_id="Qwen/Qwen3.6-35B-A3B",
    model_type="qwen3_5_moe",
    architecture="Qwen3_5MoeForConditionalGeneration",
    is_moe=True,
    num_hidden_layers=40,
    full_attention_layers=_FULL_35B,
    linear_attention_layers=_LIN_35B,
    hidden_size=2048,
    intermediate_size=512,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
    num_experts=256,
    num_experts_per_tok=8,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=256,
    attn_output_gate=True,
    linear_num_key_heads=16,
    linear_key_head_dim=128,
    linear_num_value_heads=32,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    vocab_size=248320,
    mtp_layers=1,
    lora_targets_attn=ATTN_LORA_MODULES,
    lora_targets_mlp=MLP_LORA_MODULES,
    lora_target_parameters_experts=MOE_EXPERT_TARGET_PARAMETERS,
    experts_implementation="grouped_mm",
    max_expert_lora_rank=MOE_EXPERT_MAX_RANK,
    default_max_loras_per_gpu=8,
    needs_triton_moe_lora_workaround=True,
    default_lora_dtype="bfloat16",
)

QWEN4_35B_A3B = KingModelSpec(
    key="qwen4-35b-a3b",
    hf_id="Qwen/Qwen4-35B-A3B",
    model_type="qwen4_moe",
    architecture="Qwen4MoeForConditionalGeneration",
    is_moe=True,
    num_hidden_layers=40,
    full_attention_layers=_FULL_35B,
    linear_attention_layers=_LIN_35B,
    hidden_size=2048,
    intermediate_size=512,
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
    num_experts=256,
    num_experts_per_tok=8,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=256,
    attn_output_gate=True,
    linear_num_key_heads=16,
    linear_key_head_dim=128,
    linear_num_value_heads=32,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    vocab_size=248320,
    mtp_layers=1,
    lora_targets_attn=ATTN_LORA_MODULES,
    lora_targets_mlp=MLP_LORA_MODULES,
    lora_target_parameters_experts=MOE_EXPERT_TARGET_PARAMETERS,
    experts_implementation="grouped_mm",
    max_expert_lora_rank=MOE_EXPERT_MAX_RANK,
    default_max_loras_per_gpu=8,
    needs_triton_moe_lora_workaround=True,
    default_lora_dtype="bfloat16",
)

KING_MODELS: dict[str, KingModelSpec] = {
    QWEN3_5_9B.key: QWEN3_5_9B,
    QWEN3_6_35B_A3B.key: QWEN3_6_35B_A3B,
    QWEN4_35B_A3B.key: QWEN4_35B_A3B,
}

_ALIASES: dict[str, str] = {
    "qwen3.5-9b": QWEN3_5_9B.key,
    "qwen3_5": QWEN3_5_9B.key,
    "qwen3_5_text": QWEN3_5_9B.key,
    "qwen/qwen3.5-9b": QWEN3_5_9B.key,
    "9b": QWEN3_5_9B.key,
    "qwen3.6-35b-a3b": QWEN3_6_35B_A3B.key,
    "qwen3_5_moe": QWEN3_6_35B_A3B.key,
    "qwen3_5_moe_text": QWEN3_6_35B_A3B.key,
    "qwen/qwen3.6-35b-a3b": QWEN3_6_35B_A3B.key,
    "qwen4-35b-a3b": QWEN4_35B_A3B.key,
    "qwen4_moe": QWEN4_35B_A3B.key,
    "qwen4_moe_text": QWEN4_35B_A3B.key,
    "qwen/qwen4-35b-a3b": QWEN4_35B_A3B.key,
    "35b": QWEN4_35B_A3B.key,
    "35b-a3b": QWEN4_35B_A3B.key,
}


def get_king_model(name: str | None = None) -> KingModelSpec:
    """Resolve a registry key, HF repo id, or model_type to a ``KingModelSpec``."""
    if not name:
        return KING_MODELS[DEFAULT_KING_MODEL]
    norm = name.strip().lower()
    if norm in _ALIASES:
        return KING_MODELS[_ALIASES[norm]]
    if norm in KING_MODELS:
        return KING_MODELS[norm]
    raise KeyError(f"unknown king model {name!r}; registered: {sorted(KING_MODELS)}")


def detect_king_model(base_dir: str | Path | None) -> KingModelSpec:
    """Detect the registered ``KingModelSpec`` from ``base_dir/config.json``.

    Falls back to ``DEFAULT_KING_MODEL`` (9B dense) when ``base_dir`` is None
    or has no ``config.json`` or an unrecognized model_type.
    """
    if base_dir is None:
        return KING_MODELS[DEFAULT_KING_MODEL]
    cfg_path = Path(base_dir) / "config.json"
    if not cfg_path.is_file():
        return KING_MODELS[DEFAULT_KING_MODEL]
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return KING_MODELS[DEFAULT_KING_MODEL]
    return detect_king_model_from_config(cfg)


def detect_king_model_from_config(cfg: dict[str, Any]) -> KingModelSpec:
    """Resolve ``KingModelSpec`` from a parsed HF ``config.json`` dict."""
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = str(cfg.get("model_type") or tcfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or ())]
    if model_type.startswith("qwen4") or any("Qwen4" in a for a in archs):
        return QWEN4_35B_A3B
    if model_type in ("qwen3_5_moe", "qwen3_5_moe_text") or any("Qwen3_5Moe" in a for a in archs):
        return QWEN3_6_35B_A3B
    if (
        "moe" in model_type
        or any("Moe" in a or "MoE" in a for a in archs)
        or int(tcfg.get("num_experts") or cfg.get("num_experts") or 0) > 1
    ):
        return QWEN4_35B_A3B
    if model_type in _ALIASES:
        return KING_MODELS[_ALIASES[model_type]]
    return KING_MODELS[DEFAULT_KING_MODEL]
