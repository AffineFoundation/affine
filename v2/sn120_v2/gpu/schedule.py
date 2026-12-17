"""Learning-rate schedule and micro-batch packer of the training job. Pure Python: no GPU and no torch.

Both are pure functions of the job: the same recipe and rows give the same
learning rates and the same micro-batches on every box.
"""

from __future__ import annotations

import math
from typing import Sequence


def lr_at(update: int, total: int, lora_lr: float, warmup_steps: int = 0, lr_decay: str = "constant", min_lr_ratio: float = 0.0) -> float:
    """The learning rate of optimizer update ``update`` (0-based) of ``total`` updates of one optimizer.

    Warmup: update u < ``warmup_steps`` uses ``lora_lr * (u + 1) / warmup_steps``.
    After warmup the remaining D = total - warmup_steps updates decay from
    ``lora_lr`` (first of them) to ``lora_lr * min_lr_ratio`` (last of them),
    with progress p = k / (D - 1) for the k-th of them (0-based):

      constant  lora_lr
      linear    lora_lr - (lora_lr - floor) * p
      cosine    floor + (lora_lr - floor) * (1 + cos(pi * p)) / 2

    One remaining update (D = 1) has nothing to decay over and uses ``lora_lr``.
    The defaults (no warmup, constant) return ``lora_lr`` itself on every update.
    """
    if not 0 <= update < total:
        raise ValueError("an update index must be in [0, total)")
    if update < warmup_steps:
        return lora_lr * (update + 1) / warmup_steps
    if lr_decay == "constant":
        return lora_lr
    remaining = total - warmup_steps
    if remaining <= 1:
        return lora_lr
    progress = (update - warmup_steps) / (remaining - 1)
    floor = lora_lr * min_lr_ratio
    if lr_decay == "linear":
        return lora_lr - (lora_lr - floor) * progress
    if lr_decay == "cosine":
        return floor + (lora_lr - floor) * (1.0 + math.cos(math.pi * progress)) / 2.0
    raise ValueError(f"unknown lr_decay {lr_decay!r}")


def recipe_lr(recipe, update: int, total: int) -> float:
    """``lr_at`` with the schedule fields of a recipe."""
    return lr_at(update, total, recipe.lora_lr, recipe.warmup_steps, recipe.lr_decay, recipe.min_lr_ratio)


def set_lr(optimizer, recipe, update: int, total: int) -> None:
    """Set the learning rate of this update on every parameter group, before ``optimizer.step()``.

    The defaults set ``lora_lr``, the value the optimizer holds already: the same floats, update for update.
    """
    lr = recipe_lr(recipe, update, total)
    for group in optimizer.param_groups:
        group["lr"] = lr


TRAINER_OPTIONS = ("length_penalty", "target_len", "warmup_steps", "lr_decay", "min_lr_ratio", "pack")


def option_values(recipe) -> dict:
    """The trainer options of a recipe that are not at their defaults: a default report keeps its old layout."""
    defaults = type(recipe).__dataclass_fields__
    return {key: getattr(recipe, key) for key in TRAINER_OPTIONS if getattr(recipe, key) != defaults[key].default}


def updates_per_pass(n_rows: int, minibatches: int) -> int:
    """The optimizer updates of one pass: ``minibatches_of`` makes min(minibatches, rows) nonempty groups."""
    return max(1, min(minibatches, n_rows))


def pack_rows(lengths: Sequence[int], budget: int) -> list[list[int]]:
    """Deterministic first-fit-decreasing: indexes of rows grouped into right-padded micro-batches.

    A micro-batch of n rows whose longest row has T tokens costs n * T tokens,
    padding included; no micro-batch costs more than ``budget``. Rows are
    placed longest first, ties by original index; each goes to the first
    micro-batch it fits in (the first row of a micro-batch is its longest).
    A row longer than ``budget`` is a micro-batch of its own, just as each row
    is today. Inside a micro-batch the rows keep their original order.
    """
    if budget < 1:
        raise ValueError("a packing budget must be positive")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    bins: list[list[int]] = []
    for i in order:
        for members in bins:
            if (len(members) + 1) * lengths[members[0]] <= budget:
                members.append(i)
                break
        else:
            bins.append([i])
    return [sorted(members) for members in bins]


def padding_tokens(lengths: Sequence[int], bins: Sequence[Sequence[int]]) -> int:
    """Padding positions of these micro-batches: what packing runs through the model beyond the rows' own tokens."""
    return sum(len(members) * max(lengths[i] for i in members) - sum(lengths[i] for i in members) for members in bins)
