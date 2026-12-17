"""Arena restrictions intersect the signed recipe's miner permissions."""

import json

from sn120_v2.admission import STAGE_TRAIN_KEYS
from sn120_v2.canonical import canonical_json
from sn120_v2.errors import V2Error
from sn120_v2.params import TARGET_MODULE_CHOICES, Params

from .models import DEFAULT_KING_MODEL, MOE_EXPERT_MAX_RANK, KingModelSpec, get_king_model

LIMITS = {
    "rank": {8, 16, 32, 64},
    "alpha": (0, 128),
    "target_modules": set(TARGET_MODULE_CHOICES),
    "lora_lr": (1e-6, 5e-4),
    "steps": (1, 2),
    "minibatches": (1, 64),
    "target_len": (1, 40960),
    "warmup_steps": (0, 10),
    "lr_decay": {"constant", "cosine", "linear"},
    "min_lr_ratio": (0, 1),
    "adam_eps": (1e-10, 1e-4),
    "length_penalty": (0, 1),
    "sft_weight": (0, 1),
    "global_norm_cap": (0, 10),
    "pack": {0, 1},
}
TRAIN_CAP_S = 3600


def contract(path):
    doc = json.loads(path.read_bytes())
    return Params.from_public_dict(doc.get("params", doc))


def validate(
    batch,
    params=None,
    *,
    size=None,
    king_model: str | KingModelSpec | None = None,
    moe_lora_targets: str = "attn+experts",
):
    params = params or Params()
    spec = king_model if isinstance(king_model, KingModelSpec) else get_king_model(king_model or DEFAULT_KING_MODEL)
    expert_rank_cap = (
        (spec.max_expert_lora_rank or MOE_EXPERT_MAX_RANK)
        if (spec.is_moe and moe_lora_targets == "attn+experts")
        else None
    )
    reasons = []
    default_recipe = params.recipe
    miner_bounds = {b.key: b for b in getattr(default_recipe, "miner_bounds", ())}

    def check(recipe, overrides, where):
        if expert_rank_cap is not None and getattr(recipe, "rank", 0) > expert_rank_cap:
            reasons.append(
                f"{where}.rank ({recipe.rank}) exceeds MoE expert LoRA rank cap ({expert_rank_cap}); "
                "use rank <= 16 or attention-only targets"
            )
        for key, bound in LIMITS.items():
            # Pre-options v2 recipes cannot set these keys through for_miner.
            if not hasattr(recipe, key):
                continue
            x = getattr(recipe, key)
            default_val = getattr(default_recipe, key, None)
            if key == "alpha":
                if "alpha" not in overrides and "rank" not in overrides and x == default_val:
                    continue
                ok = 0 < x <= min(bound[1], 2 * recipe.rank)
            elif key not in overrides and x == default_val:
                continue  # inherited contract default is always accepted
            elif key == "target_modules":
                ok = bool(x) and set(x) <= bound
            elif key == "target_len" and key not in overrides and not recipe.length_penalty:
                continue  # unused 65536 sentinel on older contracts
            elif key == "global_norm_cap":
                if x is None:
                    ok = default_val is None
                elif default_val is not None and default_val > bound[1] and x >= default_val:
                    ok = True  # contract default sentinel (e.g. 1e6) means uncapped / off
                else:
                    ok = 0 < x <= bound[1]
            elif key == "steps" and "steps" in miner_bounds:
                mb = miner_bounds["steps"]
                ok = mb.low <= x <= mb.high
            elif isinstance(bound, set):
                ok = x in bound
            else:
                ok = bound[0] <= x <= bound[1]
            if not ok:
                reasons.append(f"{where}.{key} outside arena limits")

    try:
        if (len(canonical_json(batch)) if size is None else size) > params.max_batch_bytes:
            reasons.append("batch exceeds max_batch_bytes")
        if set(batch) - {"version", "hotkey", "groups", "train", "stages"}:
            raise ValueError("unknown batch key")
        top = batch.get("train", {})
        recipe = params.recipe.for_miner(top)
        check(recipe, top, "train")
        stages = batch.get("stages", [])
        if ("stages" in batch or batch.get("version") == "affine-batch-v4") and (
            not isinstance(stages, list) or not 1 <= len(stages) <= params.max_stages
        ):
            raise ValueError("invalid stage count")
        for i, stage in enumerate(stages):
            train = stage.get("train", {})
            if set(stage) - {"train", "groups", "sft"} or set(train) - STAGE_TRAIN_KEYS:
                raise ValueError("unknown stage key")
            check(recipe.for_miner(train), top | train, f"stage {i}")
    except (V2Error, TypeError, ValueError, OverflowError, AttributeError) as exc:
        reasons.append(str(exc) or "invalid train")
    return not reasons, reasons
