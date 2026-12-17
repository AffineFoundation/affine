"""Fused 3D MoE expert LoRA training support and vLLM 0.32 adapter converter.

Verified against:
- ``transformers==5.19.0`` / ``5.27.0`` (``Qwen3_5MoeExperts``):
  3D ``nn.Parameter``s ``gate_up_proj`` ``(E, 2*I, H)`` and ``down_proj`` ``(E, H, I)``,
  decorated with ``@use_experts_implementation`` supporting ``grouped_mm``.
- ``peft==0.22.0`` (``ParamWrapper`` in ``peft/tuners/lora/layer.py``):
  stores flattened 2D weights:
    - ``lora_A``: ``(R * E, in_features)`` -> ``.reshape(E, R, in_features)``
    - ``lora_B``: ``(out_features, R * E)`` -> ``.reshape(out_features, R, E).permute(2, 0, 1)``
- ``vllm==0.32.0`` (``LoRAModelManager._stack_moe_lora_weights`` in ``vllm/lora/model_manager.py``):
  expects the exact PEFT ``ParamWrapper`` keys with HF multimodal prefix
  ``base_model.model.model.language_model.layers.{i}...``:
    - ``...mlp.experts.base_layer.lora_{A,B}.weight`` for ``gate_up_proj``
    - ``...mlp.experts.lora_{A,B}.weight`` for ``down_proj``
"""

from __future__ import annotations

import functools
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .models import (
    MOE_EXPERT_MAX_RANK,
    MOE_EXPERT_TARGET_PARAMETERS,
    detect_king_model,
)

VALID_MOE_LORA_TARGETS = ("attn", "attn+experts")
DEFAULT_MOE_LORA_TARGETS = "attn+experts"
DEFAULT_EXPERTS_IMPL = "grouped_mm"

# Matches layers prefix with or without multimodal `language_model.` segment.
_LAYER_PREFIX_RE = re.compile(r"^(base_model\.model\.model\.)(layers\.\d+\.)")


def pack_3d_lora_weights(
    lora_a_3d: torch.Tensor,
    lora_b_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 3D expert LoRA tensors into vLLM 0.32 / PEFT ParamWrapper 2D layout.

    Args:
        lora_a_3d: shape ``(E, R, in_features)``
        lora_b_3d: shape ``(E, out_features, R)``

    Returns:
        ``(lora_a_2d, lora_b_2d)`` with shapes ``(E * R, in_features)`` and
        ``(out_features, R * E)`` matching ``vllm/lora/model_manager.py:976-996``.
    """
    if lora_a_3d.dim() != 3 or lora_b_3d.dim() != 3:
        raise ValueError(f"expected 3D tensors, got A={tuple(lora_a_3d.shape)} B={tuple(lora_b_3d.shape)}")
    e, r, in_f = lora_a_3d.shape
    e2, out_f, r2 = lora_b_3d.shape
    if e != e2 or r != r2:
        raise ValueError(f"mismatched expert/rank dims: A={tuple(lora_a_3d.shape)} B={tuple(lora_b_3d.shape)}")
    a_2d = lora_a_3d.contiguous().reshape(e * r, in_f)
    b_2d = lora_b_3d.permute(1, 2, 0).contiguous().reshape(out_f, r * e)
    return a_2d, b_2d


def unpack_3d_lora_weights(
    lora_a_2d: torch.Tensor,
    lora_b_2d: torch.Tensor,
    num_experts: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack vLLM 0.32 / PEFT ParamWrapper 2D expert LoRA tensors to 3D per-expert tensors.

    Returns:
        ``(lora_a_3d, lora_b_3d)`` with shapes ``(E, R, in_features)`` and ``(E, out_features, R)``.
    """
    if lora_a_2d.dim() != 2 or lora_b_2d.dim() != 2:
        raise ValueError(f"expected 2D tensors, got A={tuple(lora_a_2d.shape)} B={tuple(lora_b_2d.shape)}")
    expected = num_experts * rank
    if lora_a_2d.shape[0] != expected or lora_b_2d.shape[1] != expected:
        raise ValueError(
            f"expected E*R={expected} (E={num_experts}, R={rank}), "
            f"got A={tuple(lora_a_2d.shape)} B={tuple(lora_b_2d.shape)}"
        )
    in_f = lora_a_2d.shape[1]
    out_f = lora_b_2d.shape[0]
    a_3d = lora_a_2d.reshape(num_experts, rank, in_f)
    b_3d = lora_b_2d.reshape(out_f, rank, num_experts).permute(2, 0, 1).contiguous()
    return a_3d, b_3d


class LoraExpert3D(nn.Module):
    """Wraps a fused 3D MoE experts module (e.g. ``Qwen3_5MoeExperts``) with per-expert LoRA.

    Adds low-rank deltas ``scale * (B_e @ A_e)`` to the frozen 3D ``gate_up_proj``
    ``(E, 2*I, H)`` and ``down_proj`` ``(E, H, I)`` parameters during forward so
    the wrapped module's own ``experts_implementation`` (``grouped_mm``, ``batched_mm``,
    or ``eager``) executes unchanged with full autograd through ``lora_A`` / ``lora_B``.
    """

    def __init__(
        self,
        base: nn.Module,
        rank: int,
        scale: float,
        generator: torch.Generator,
    ):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(scale)

        gu = base.gate_up_proj
        dn = base.down_proj
        if gu.dim() != 3 or dn.dim() != 3:
            raise ValueError(f"expected 3D expert weights, got gate_up={tuple(gu.shape)} down={tuple(dn.shape)}")
        self.num_experts = int(gu.shape[0])
        self.gate_up_out = int(gu.shape[1])
        self.hidden_dim = int(gu.shape[2])
        self.down_out = int(dn.shape[0] and dn.shape[1])
        self.intermediate_dim = int(dn.shape[2])

        dev = gu.device
        gu_bound = 1.0 / math.sqrt(self.hidden_dim)
        dn_bound = 1.0 / math.sqrt(self.intermediate_dim)

        gu_a = (torch.rand(self.num_experts, self.rank, self.hidden_dim, generator=generator) * 2 - 1) * gu_bound
        dn_a = (torch.rand(self.num_experts, self.rank, self.intermediate_dim, generator=generator) * 2 - 1) * dn_bound

        self.gate_up_lora_A = nn.Parameter(gu_a.to(device=dev, dtype=torch.float32))
        self.gate_up_lora_B = nn.Parameter(
            torch.zeros(self.num_experts, self.gate_up_out, self.rank, device=dev, dtype=torch.float32)
        )
        self.down_lora_A = nn.Parameter(dn_a.to(device=dev, dtype=torch.float32))
        self.down_lora_B = nn.Parameter(
            torch.zeros(self.num_experts, self.down_out, self.rank, device=dev, dtype=torch.float32)
        )

    def lora_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.gate_up_lora_A, self.gate_up_lora_B, self.down_lora_A, self.down_lora_B)

    def frobenius_norm_sq(self) -> torch.Tensor:
        """Exact sum_e ||scale * B_e @ A_e||_F^2 (without dividing by scale^2)."""
        # ||B @ A||_F^2 = sum((B^T B) * (A A^T)) per expert
        gu_btb = torch.bmm(self.gate_up_lora_B.transpose(1, 2), self.gate_up_lora_B)
        gu_aat = torch.bmm(self.gate_up_lora_A, self.gate_up_lora_A.transpose(1, 2))
        dn_btb = torch.bmm(self.down_lora_B.transpose(1, 2), self.down_lora_B)
        dn_aat = torch.bmm(self.down_lora_A, self.down_lora_A.transpose(1, 2))
        return ((gu_btb * gu_aat).sum().double() + (dn_btb * dn_aat).sum().double())

    def export_vllm_tensors(self, module_path: str, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        """Export expert LoRA weights in vLLM 0.32 / PEFT ParamWrapper safetensors layout."""
        gu_a, gu_b = pack_3d_lora_weights(self.gate_up_lora_A.detach(), self.gate_up_lora_B.detach())
        dn_a, dn_b = pack_3d_lora_weights(self.down_lora_A.detach(), self.down_lora_B.detach())
        prefix = f"base_model.model.{module_path}"
        return {
            f"{prefix}.base_layer.lora_A.weight": gu_a.to("cpu", dtype).contiguous(),
            f"{prefix}.base_layer.lora_B.weight": gu_b.to("cpu", dtype).contiguous(),
            f"{prefix}.lora_A.weight": dn_a.to("cpu", dtype).contiguous(),
            f"{prefix}.lora_B.weight": dn_b.to("cpu", dtype).contiguous(),
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_gu = self.base.gate_up_proj
        orig_dn = self.base.down_proj
        dtype = orig_gu.dtype
        gu_delta = torch.bmm(self.gate_up_lora_B.to(dtype), self.gate_up_lora_A.to(dtype)) * self.scale
        dn_delta = torch.bmm(self.down_lora_B.to(dtype), self.down_lora_A.to(dtype)) * self.scale
        eff_gu = orig_gu + gu_delta
        eff_dn = orig_dn + dn_delta
        # Temporarily bind effective 3D tensors on the base experts module so its
        # @use_experts_implementation dispatch (grouped_mm / batched_mm / eager) runs directly.
        self.base._parameters.pop("gate_up_proj", None)
        self.base._parameters.pop("down_proj", None)
        object.__setattr__(self.base, "gate_up_proj", eff_gu)
        object.__setattr__(self.base, "down_proj", eff_dn)
        try:
            return self.base(hidden_states, top_k_index, top_k_weights)
        finally:
            if "gate_up_proj" in self.base.__dict__:
                del self.base.__dict__["gate_up_proj"]
            if "down_proj" in self.base.__dict__:
                del self.base.__dict__["down_proj"]
            self.base._parameters["gate_up_proj"] = orig_gu
            self.base._parameters["down_proj"] = orig_dn


def convert_peft_to_vllm_moe_adapter(
    lora_dir: str | Path,
    out_dir: str | Path | None = None,
    *,
    ensure_multimodal_prefix: bool = True,
    target_dtype: torch.dtype | None = None,
) -> Path:
    """Normalize a PEFT MoE adapter directory to vLLM 0.32's exact 3D MoE LoRA format.

    Handles:
      1. Adding ``model.language_model.`` prefix if saved from a text-only model
         (``base_model.model.model.layers.{i}...`` -> ``base_model.model.model.language_model.layers.{i}...``).
      2. Rewriting explicit expert param keys
         ``...mlp.experts.gate_up_proj.lora_{A,B}.weight`` -> ``...mlp.experts.base_layer.lora_{A,B}.weight``
         and ``...mlp.experts.down_proj.lora_{A,B}.weight`` -> ``...mlp.experts.lora_{A,B}.weight``.
      3. Flattening 3D expert LoRA tensors ``(E, R, in)`` / ``(E, out, R)`` to the 2D
         ``ParamWrapper`` layout ``(E*R, in)`` / ``(out, R*E)``.
      4. Ensuring ``target_parameters`` is present in ``adapter_config.json`` when
         expert weights are present.
    """
    src = Path(lora_dir)
    dst = Path(out_dir) if out_dir is not None else src
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    tensors = load_file(str(src / "adapter_model.safetensors"))

    out_tensors: dict[str, torch.Tensor] = {}
    has_experts = False
    for raw_key in sorted(tensors):
        key = raw_key
        t = tensors[raw_key]
        if ensure_multimodal_prefix and ".language_model." not in key:
            key = _LAYER_PREFIX_RE.sub(r"\1language_model.\2", key)
        if ".mlp.experts.gate_up_proj.lora_" in key:
            key = key.replace(".mlp.experts.gate_up_proj.lora_", ".mlp.experts.base_layer.lora_")
            has_experts = True
        elif ".mlp.experts.down_proj.lora_" in key:
            key = key.replace(".mlp.experts.down_proj.lora_", ".mlp.experts.lora_")
            has_experts = True
        elif ".mlp.experts.base_layer.lora_" in key or ".mlp.experts.lora_" in key:
            has_experts = True

        if t.dim() == 3:
            if ".lora_A." in key:
                e, r, in_f = t.shape
                t = t.contiguous().reshape(e * r, in_f)
            elif ".lora_B." in key:
                e, out_f, r = t.shape
                t = t.permute(1, 2, 0).contiguous().reshape(out_f, r * e)
            else:
                raise ValueError(f"unexpected 3D LoRA tensor key: {key!r}")

        if target_dtype is not None and t.is_floating_point():
            t = t.to(target_dtype)
        out_tensors[key] = t.contiguous()

    if has_experts and not cfg.get("target_parameters"):
        cfg["target_parameters"] = list(MOE_EXPERT_TARGET_PARAMETERS)

    save_file(out_tensors, str(dst / "adapter_model.safetensors"))
    (dst / "adapter_config.json").write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
    return dst


def validate_vllm_moe_adapter(
    lora_dir: str | Path,
    *,
    num_experts: int = 256,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 512,
    require_multimodal_prefix: bool = True,
) -> dict[str, Any]:
    """Validate that an adapter directory matches vLLM 0.32's Qwen3_5Moe LoRA expectations."""
    root = Path(lora_dir)
    cfg = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    tensors = load_file(str(root / "adapter_model.safetensors"))
    expert_layers = 0
    errors: list[str] = []

    for key, t in tensors.items():
        if require_multimodal_prefix and ".layers." in key and ".language_model.layers." not in key:
            errors.append(f"missing language_model prefix: {key}")
        if ".mlp.experts.base_layer.lora_A." in key:
            expert_layers += 1
            if tuple(t.shape) != (r * num_experts, hidden_size):
                errors.append(f"{key}: shape {tuple(t.shape)} != {(r * num_experts, hidden_size)}")
        elif ".mlp.experts.base_layer.lora_B." in key:
            if tuple(t.shape) != (2 * moe_intermediate_size, r * num_experts):
                errors.append(f"{key}: shape {tuple(t.shape)} != {(2 * moe_intermediate_size, r * num_experts)}")
        elif ".mlp.experts.lora_A." in key:
            if tuple(t.shape) != (r * num_experts, moe_intermediate_size):
                errors.append(f"{key}: shape {tuple(t.shape)} != {(r * num_experts, moe_intermediate_size)}")
        elif ".mlp.experts.lora_B." in key:
            if tuple(t.shape) != (hidden_size, r * num_experts):
                errors.append(f"{key}: shape {tuple(t.shape)} != {(hidden_size, r * num_experts)}")

    if expert_layers > 0 and r > MOE_EXPERT_MAX_RANK:
        errors.append(f"expert LoRA rank {r} exceeds cap {MOE_EXPERT_MAX_RANK}")

    return {
        "ok": not errors,
        "rank": r,
        "expert_layers": expert_layers,
        "num_tensors": len(tensors),
        "bytes": (root / "adapter_model.safetensors").stat().st_size,
        "errors": errors,
    }


def _is_moe_experts_module(mod: nn.Module) -> bool:
    return (
        hasattr(mod, "gate_up_proj")
        and hasattr(mod, "down_proj")
        and isinstance(getattr(mod, "gate_up_proj"), nn.Parameter)
        and isinstance(getattr(mod, "down_proj"), nn.Parameter)
        and mod.gate_up_proj.dim() == 3
        and mod.down_proj.dim() == 3
    )


def install_moe_train_patches(
    train_job_mod: Any,
    *,
    staged_mod: Any = None,
    moe_lora_targets: str = DEFAULT_MOE_LORA_TARGETS,
    experts_implementation: str = DEFAULT_EXPERTS_IMPL,
    lora_save_dtype: str = "bfloat16",
) -> None:
    """Monkeypatch ``sn120_v2.gpu.train_job`` (and ``staged``) in memory for 35B MoE training.

    Completely transparent no-op when ``base_dir`` is a dense model (9B).
    When ``base_dir`` is a ``qwen3_5_moe`` model:
      - Loads the model with ``experts_implementation="grouped_mm"`` (fallback to
        ``batched_mm`` / ``eager`` if unsupported on CPU or older PyTorch).
      - Applies ``moe_lora_targets``:
        - ``"attn"``: attention + linear-attn projections only (no shared/routed experts).
        - ``"attn+experts"``: attention + linear-attn + shared_expert MLP + fused 3D routed experts
          (``LoraExpert3D``), enforcing ``rank <= 16``.
      - Replaces ``Replica.__init__`` so ``self.weights`` collects both ``LoraLinear``
        and ``LoraExpert3D`` parameters without touching ``layer.lora_A`` on ``LoraExpert3D``.
      - Updates ``check_names``, ``_replayed``, and ``save`` (on both ``train_job`` and
        ``staged``) to handle ``LoraExpert3D`` and emit vLLM 0.32 fused 3D ``ParamWrapper``
        safetensors + ``target_parameters``.
    """
    if moe_lora_targets not in VALID_MOE_LORA_TARGETS:
        raise ValueError(f"invalid moe_lora_targets={moe_lora_targets!r}; expected {VALID_MOE_LORA_TARGETS}")

    if staged_mod is None:
        try:
            from sn120_v2.gpu import staged as staged_mod
        except ImportError:
            staged_mod = None

    cfg_state = getattr(train_job_mod, "_tsarena_moe_cfg", None)
    if cfg_state is not None:
        cfg_state["moe_lora_targets"] = moe_lora_targets
        cfg_state["experts_implementation"] = experts_implementation
        cfg_state["lora_save_dtype"] = lora_save_dtype
        if staged_mod is not None:
            staged_mod.check_names = train_job_mod.check_names
            staged_mod.save = train_job_mod.save
        return

    cfg_state = {
        "moe_lora_targets": moe_lora_targets,
        "experts_implementation": experts_implementation,
        "lora_save_dtype": lora_save_dtype,
    }
    train_job_mod._tsarena_moe_cfg = cfg_state

    orig_load_head = getattr(train_job_mod, "load_head", None)
    orig_add_lora = getattr(train_job_mod, "add_lora", None)
    orig_check_names = getattr(train_job_mod, "check_names", None)
    orig_replayed = getattr(train_job_mod, "_replayed", None)
    orig_save = getattr(train_job_mod, "save", None)
    lora_linear_cls = getattr(train_job_mod, "LoraLinear", None)
    if orig_load_head is None or orig_add_lora is None:
        return

    @functools.wraps(orig_load_head)
    def moe_load_head(base_dir: str, dtype: str):
        spec = detect_king_model(base_dir)
        if not spec.is_moe:
            return orig_load_head(base_dir, dtype)
        import transformers

        cfg = json.loads((Path(base_dir) / "config.json").read_text(encoding="utf-8"))
        cls = getattr(transformers, str((cfg.get("architectures") or [""])[0]), None)
        if cls is None:
            return orig_load_head(base_dir, dtype)
        pref_impl = cfg_state["experts_implementation"]
        impl_order = [pref_impl] + [c for c in ("grouped_mm", "batched_mm", "eager") if c != pref_impl]
        last_err: Exception | None = None
        for impl in impl_order:
            try:
                model = cls.from_pretrained(
                    base_dir,
                    dtype=getattr(torch, dtype),
                    experts_implementation=impl,
                    local_files_only=True,
                )
                model._tsarena_experts_impl = impl
                return model
            except TypeError:
                model = orig_load_head(base_dir, dtype)
                if hasattr(model, "set_experts_implementation"):
                    try:
                        model.set_experts_implementation(impl)
                        model._tsarena_experts_impl = impl
                    except Exception:
                        model._tsarena_experts_impl = "eager"
                return model
            except Exception as exc:
                last_err = exc
        raise last_err or RuntimeError("failed to load MoE model with any experts_implementation")

    @functools.wraps(orig_add_lora)
    def moe_add_lora(model: nn.Module, recipe: Any, seed: int):
        is_moe_model = any(_is_moe_experts_module(m) for m in model.modules())
        if not is_moe_model:
            return orig_add_lora(model, recipe, seed)

        active_targets = cfg_state["moe_lora_targets"]
        if active_targets == "attn+experts" and int(recipe.rank) > MOE_EXPERT_MAX_RANK:
            raise ValueError(
                f"MoE expert LoRA rank {recipe.rank} exceeds maximum allowed rank {MOE_EXPERT_MAX_RANK}"
            )

        # In attn-only mode, exclude shared_expert MLP modules (gate_proj/up_proj/down_proj).
        orig_targets = tuple(recipe.target_modules)
        if active_targets == "attn":
            attn_only = tuple(t for t in orig_targets if t not in ("gate_proj", "up_proj", "down_proj"))
            effective_recipe = (
                type(recipe)(**{**recipe.__dict__, "target_modules": attn_only})
                if hasattr(recipe, "__dict__")
                else recipe
            )
        else:
            effective_recipe = recipe

        layers = orig_add_lora(model, effective_recipe, seed)

        if active_targets == "attn+experts":
            gen = torch.Generator().manual_seed(seed + 1)
            scale = recipe.alpha / recipe.rank
            for path, module in list(model.named_modules()):
                for name, child in list(module.named_children()):
                    if _is_moe_experts_module(child):
                        wrapped = LoraExpert3D(child, recipe.rank, scale, gen)
                        setattr(module, name, wrapped)
                        layers[f"{path}.{name}"] = wrapped
        return layers

    def moe_replica_init(self, base_dir: str, device: str, dtype: str, recipe: Any, seed: int):
        leave_room = getattr(train_job_mod, "leave_room_for_the_driver", None)
        if leave_room is not None:
            leave_room(device)
        self.model = train_job_mod.load_head(base_dir, dtype).to(device).eval().requires_grad_(False)
        self.device = device
        self.recipe = recipe
        self.layers = train_job_mod.add_lora(self.model, recipe, seed)
        weights: list[nn.Parameter] = []
        for layer in self.layers.values():
            if isinstance(layer, LoraExpert3D):
                weights.extend(layer.lora_parameters())
            else:
                weights.extend((layer.lora_A, layer.lora_B))
        self.weights = weights
        if not train_job_mod.keep_one_graph(self.model, self.layers):
            err_cls = getattr(train_job_mod, "InfraError", RuntimeError)
            raise err_cls("the head has no list of decoder layers")

    def moe_replayed(block: nn.Module):
        forward = block.forward
        weights: list[nn.Parameter] = []
        for module in block.modules():
            if lora_linear_cls is not None and isinstance(module, lora_linear_cls):
                weights.extend((module.lora_A, module.lora_B))
            elif isinstance(module, LoraExpert3D):
                weights.extend(module.lora_parameters())

        @functools.wraps(forward)
        def replayed(hidden_states, *args, **kwargs):
            if kwargs.get("past_key_values") is not None:
                err_cls = getattr(train_job_mod, "InfraError", RuntimeError)
                raise err_cls("the training job runs the head without a cache")
            if not torch.is_grad_enabled() or not (weights or hidden_states.requires_grad):
                return forward(hidden_states, *args, **kwargs)
            return train_job_mod.Replay.apply(lambda hidden: forward(hidden, *args, **kwargs), hidden_states, *weights)

        return replayed

    def moe_check_names(base_dir: str, layers: Sequence[str]) -> None:
        spec = detect_king_model(base_dir)
        if not spec.is_moe and orig_check_names is not None:
            return orig_check_names(base_dir, layers)
        stored: set[str] = set()
        for shard in sorted(Path(base_dir).glob("*.safetensors")):
            with safe_open(str(shard), framework="pt") as handle:
                stored.update(handle.keys())
        missing: list[str] = []
        for path in layers:
            if f"{path}.weight" in stored:
                continue
            if f"{path}.gate_up_proj" in stored and f"{path}.down_proj" in stored:
                continue
            if (
                f"{path}.0.gate_proj.weight" in stored
                and f"{path}.0.up_proj.weight" in stored
                and f"{path}.0.down_proj.weight" in stored
            ):
                continue
            missing.append(path)
        if missing:
            err_cls = getattr(train_job_mod, "InfraError", RuntimeError)
            raise err_cls(
                f"{len(missing)} LoRA layers match no tensor of the head's weight files, for example {missing[0]}"
            )

    def moe_save(replica: Any, recipe: Any, job: dict, out_dir: Path, facts: dict) -> dict:
        has_3d = any(isinstance(layer, LoraExpert3D) for layer in replica.layers.values())
        if not has_3d and orig_save is not None:
            return orig_save(replica, recipe, job, out_dir, facts)

        from sn120_v2.canonical import canonical_json
        from sn120_v2.errors import BatchRejected
        from sn120_v2.gpu.schedule import option_values

        save_dtype_name = cfg_state["lora_save_dtype"]
        save_dtype = getattr(torch, save_dtype_name)
        active_targets = cfg_state["moe_lora_targets"]

        scale = recipe.alpha / recipe.rank
        squares = []
        for layer in replica.layers.values():
            if isinstance(layer, LoraExpert3D):
                squares.append(layer.frobenius_norm_sq())
            else:
                squares.append(((layer.lora_B.T @ layer.lora_B) * (layer.lora_A @ layer.lora_A.T)).sum().double())
        norm = uncapped = scale * math.sqrt(max(0.0, float(torch.stack(squares).sum().detach())))
        if recipe.global_norm_cap is not None and norm > recipe.global_norm_cap:
            ratio = recipe.global_norm_cap / norm
            for layer in replica.layers.values():
                if isinstance(layer, LoraExpert3D):
                    layer.gate_up_lora_B.data.mul_(ratio)
                    layer.down_lora_B.data.mul_(ratio)
                else:
                    layer.lora_B.data.mul_(ratio)
            norm = recipe.global_norm_cap

        tensors: dict[str, torch.Tensor] = {}
        for path, layer in replica.layers.items():
            if isinstance(layer, LoraExpert3D):
                tensors.update(layer.export_vllm_tensors(path, dtype=save_dtype))
            else:
                for name, weight in (("lora_A", layer.lora_A), ("lora_B", layer.lora_B)):
                    tensors[f"base_model.model.{path}.{name}.weight"] = weight.detach().to("cpu", save_dtype).contiguous()

        if not math.isfinite(norm) or not all(bool(torch.isfinite(t).all()) for t in tensors.values()):
            raise BatchRejected("training gave a weight that is not finite")

        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": job["base_hash"],
            "r": recipe.rank,
            "lora_alpha": recipe.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": list(recipe.target_modules),
            "target_parameters": list(MOE_EXPERT_TARGET_PARAMETERS),
            "inference_mode": True,
        }
        used = {
            key: getattr(recipe, key)
            for key in ("lora_lr", "adam_eps", "steps", "alpha", "group_size", "sample_temperature", "rank", "max_grad_norm", "global_norm_cap")
        }
        if recipe.adam_eps == 1e-8:
            used.pop("adam_eps")
        used.update(option_values(recipe))
        report = {
            "optimizer": train_job_mod.OPTIMIZER if recipe.adam_eps != 1e-8 else "adam, fresh per LoRA, betas 0.9/0.999, eps 1e-8, weight decay 0",
            "seed": job["seed"],
            "step_norm": norm,
            "step_norm_before_cap": uncapped,
            "recipe_values": used,
            "moe_lora_targets": active_targets,
            "lora_save_dtype": save_dtype_name,
            **facts,
        }
        if "stages" in facts:
            report["recipe_values"] = {
                "top_level_shape": {
                    key: getattr(recipe, key) for key in ("rank", "alpha", "max_grad_norm", "global_norm_cap")
                },
                "stages": [row["recipe"] for row in facts["stages"]],
            }
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out_dir / "adapter_model.safetensors"))
        (out_dir / "adapter_config.json").write_bytes(canonical_json(config))
        (out_dir / "train_report.json").write_bytes(canonical_json(report))
        # Ensure exact vLLM 0.32 multimodal fused-3D prefix/key layout
        if any(".layers." in k and ".language_model.layers." not in k for k in tensors):
            convert_peft_to_vllm_moe_adapter(out_dir, out_dir, ensure_multimodal_prefix=True)
        gpu_class = torch.cuda.get_device_name(0) if replica.device != "cpu" else "cpu"
        result = {"status": "ok", "loss": facts["losses"][-1], "step_norm": norm, "step_norm_before_cap": uncapped}
        return {
            **result,
            "tokens": facts["trained_tokens"],
            "gpu_class": gpu_class,
            "truncated_rows": facts["truncated_rows"],
            "dropped_rows": facts["dropped_rows"],
        }

    train_job_mod.load_head = moe_load_head
    train_job_mod.add_lora = moe_add_lora
    if orig_check_names is not None:
        train_job_mod.check_names = moe_check_names
    if orig_replayed is not None:
        train_job_mod._replayed = moe_replayed
    if orig_save is not None:
        train_job_mod.save = moe_save
    if hasattr(train_job_mod, "Replica"):
        train_job_mod.Replica.__init__ = moe_replica_init
    if staged_mod is not None and orig_check_names is not None and orig_save is not None:
        staged_mod.check_names = moe_check_names
        staged_mod.save = moe_save
    train_job_mod._tsarena_moe_patched = True
