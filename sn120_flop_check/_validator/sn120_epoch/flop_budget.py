"""Published deterministic FLOP budget check for SN120 batches.

Reuses the exact trainer tokenization, filtering, minibatching, and packing logic
(sn120_v2.gpu.batch, sn120_v2.gpu.train_job, sn120_v2.gpu.schedule) so the validator
at upload/intake and miners pre-submission compute the identical FLOP count.

Fail-closed: max_batch_flops (F) MUST be configured explicitly (> 0). Missing,
null, or non-positive F raises FlopBudgetConfigError and rejects submission.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Mapping

FLOP_FORMULA_VERSION = "qwen4-35b-a3b-v1"

# Qwen4-35B-A3B genesis architecture constants (from config.json)
QWEN4_ACTIVE_PARAMS = 3_000_000_000
QWEN4_NUM_LAYERS = 40
QWEN4_ATTN_DIM = 2048        # num_attention_heads(16) * head_dim(128)
QWEN4_HIDDEN_SIZE = 2048
QWEN4_VOCAB_SIZE = 248_320

# Activation-checkpointed training pass: 1 fwd + 1 recompute + 2 bwd = 4x forward
TRAIN_TRUNK_MULT = 4
# lm_head is not recomputed: 1 fwd + 2 bwd = 3x forward
TRAIN_HEAD_MULT = 3
# GRPO score_old pass: 1 fwd only
OLD_MULT = 1

DEFAULT_TOKENIZER_DIR = (
    "/home/const/sn120-liquid/state/tokenizer/"
    "f0d51e05016cc88c7374361e739c89cf87fd880749803b33e7e4646200468c3f"
)
DEFAULT_HEAD_REFJOB = "/home/const/sn120-liquid/epoch/refjob-run2-genesis-4894835e.json"

MINER_RECIPE_KEYS = (
    "minibatches", "steps", "pack", "sft_weight", "length_penalty",
    "target_len", "group_size", "sample_temperature",
)

_TOKENIZER_CACHE: dict[str, Any] = {}


class FlopBudgetConfigError(ValueError):
    """Raised when the configured FLOP budget F is missing or invalid (fail closed)."""


class FlopBudgetBatchError(ValueError):
    """Raised when a batch cannot be parsed or tokenized for FLOP accounting."""


def require_budget(value: Any) -> float:
    """Validate F (max_batch_flops). Fails closed if absent, null, or <= 0."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FlopBudgetConfigError("intake.max_batch_flops (F) must be set to a positive number (fail-closed)")
    f = float(value)
    if not math.isfinite(f) or f <= 0:
        raise FlopBudgetConfigError("intake.max_batch_flops (F) must be finite and > 0 (fail-closed)")
    return f


def load_tokenizer(path: str | Path = DEFAULT_TOKENIZER_DIR) -> Any:
    key = str(path)
    if key not in _TOKENIZER_CACHE:
        import transformers
        _TOKENIZER_CACHE[key] = transformers.AutoTokenizer.from_pretrained(
            key, local_files_only=True, trust_remote_code=True
        )
    return _TOKENIZER_CACHE[key]


def base_recipe_from_refjob(refjob_path: str | Path = DEFAULT_HEAD_REFJOB) -> dict[str, Any]:
    data = json.loads(Path(refjob_path).read_text(encoding="utf-8"))
    rec = dict(data["contract"]["params"]["recipe"])
    for k in ("code_digest", "image_digests"):
        rec.pop(k, None)
    rec.setdefault("pack_max_tokens", 32768)
    return rec


def _recipe_from(base: Mapping[str, Any], train: Mapping[str, Any] | None) -> Any:
    from sn120_v2.params import Recipe
    r = Recipe.from_dict(dict(base))
    t = dict(train or {})
    pack = t.pop("pack", None)
    r = r.for_miner({k: v for k, v in t.items() if k in MINER_RECIPE_KEYS})
    if pack is not None:
        r = dataclasses.replace(r, pack=int(pack))
    return r


def _conv_groups(groups: Any) -> list[tuple[Any, tuple[tuple[str, float], ...]]]:
    return [
        (g["prompt"], tuple((x["output"], float(x["reward"])) for x in g["rollouts"]))
        for g in (groups or ())
    ]


def _conv_stage(stage: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(stage)
    if "groups" in stage:
        out["groups"] = _conv_groups(stage["groups"])
    if "sft" in stage:
        out["sft"] = [(x["prompt"], x["output"]) for x in stage["sft"]]
    return out


def _row_len(row: Mapping[str, Any]) -> int:
    return len(row["prompt_ids"]) + len(row["tokens"])


def _pass_cost(groups: list[list[dict[str, Any]]], packed: bool, pack_budget: int) -> tuple[int, int, int, int]:
    from sn120_v2.gpu.schedule import pack_rows
    tok_p = tok2_p = rows_p = mb_p = 0
    for g in groups:
        if packed:
            ls = [_row_len(r) for r in g]
            for b in pack_rows(ls, pack_budget):
                n = len(b)
                T = max(ls[i] for i in b)
                tok_p += n * T
                tok2_p += n * T * T
                rows_p += n
                mb_p += 1
        else:
            for r in g:
                x = _row_len(r)
                tok_p += x
                tok2_p += x * x
                rows_p += 1
                mb_p += 1
    return tok_p, tok2_p, rows_p, mb_p


def _stage_features(tokenizer: Any, rows_raw: Any, recipe: Any, seed: int, legacy: bool) -> dict[str, Any]:
    from sn120_v2.gpu.schedule import updates_per_pass
    from sn120_v2.gpu.train_job import encode, minibatches_of

    rows, dropped = encode(tokenizer, rows_raw, recipe)
    if legacy:
        active = [r for r in rows if r["advantage"] != 0]
        for r in active:
            r["kind"] = "grpo"
    else:
        active = [
            r for r in rows
            if (r["kind"] == "sft" and recipe.sft_weight > 0)
            or (r["kind"] == "grpo" and r["advantage"] != 0)
        ]
    active = sorted(active, key=lambda r: -len(r["tokens"]))
    feat: dict[str, Any] = {
        "rows": len(rows), "dropped": dropped, "active": len(active),
        "sft": sum(1 for r in active if r["kind"] == "sft"),
        "grpo": sum(1 for r in active if r["kind"] != "sft"),
        "updates": 0, "train_tok": 0, "train_tok2": 0, "train_fwd_units": 0,
        "old_tok": 0, "old_tok2": 0, "old_fwd_units": 0, "out_train": 0, "out_old": 0,
    }
    if not active:
        return feat
    mb = recipe.minibatches
    updates = recipe.steps * updates_per_pass(len(active), mb)
    old_pass = (not legacy) or (mb > 1)
    order = random.Random(seed)
    groups = []
    for _ in range(recipe.steps):
        groups.extend(minibatches_of(active, mb, order))
    tp, t2p, _rp, mp = _pass_cost(groups, bool(recipe.pack), recipe.pack_budget)
    grpo = [r for r in active if r["kind"] != "sft"]
    if old_pass and grpo:
        op, o2, _or, om = _pass_cost([grpo], bool(recipe.pack), recipe.pack_budget)
    else:
        op = o2 = om = 0
    feat.update(
        updates=updates, steps=recipe.steps, minibatches=mb, pack=int(bool(recipe.pack)),
        old_pass=int(old_pass), train_tok=tp, train_tok2=t2p, train_fwd_units=mp,
        old_tok=op, old_tok2=o2, old_fwd_units=om,
        out_train=sum(len(r["tokens"]) for g in groups for r in g),
        out_old=sum(len(r["tokens"]) for r in grpo) if old_pass else 0,
    )
    return feat


def flops_from_features(feat: Mapping[str, Any]) -> int:
    """Deterministic Qwen4-35B-A3B training FLOPs covering all updates (fwd+recompute+bwd + score_old)."""
    trunk_per_tok = 2 * QWEN4_ACTIVE_PARAMS
    attn_per_tok2 = 2 * QWEN4_NUM_LAYERS * QWEN4_ATTN_DIM
    head_per_out = 2 * QWEN4_HIDDEN_SIZE * QWEN4_VOCAB_SIZE

    train_tok = int(feat.get("train_tok", 0))
    train_tok2 = int(feat.get("train_tok2", 0))
    out_train = int(feat.get("out_train", 0))
    old_tok = int(feat.get("old_tok", 0))
    old_tok2 = int(feat.get("old_tok2", 0))
    out_old = int(feat.get("out_old", 0))

    train_flops = (
        TRAIN_TRUNK_MULT * (trunk_per_tok * train_tok + attn_per_tok2 * train_tok2)
        + TRAIN_HEAD_MULT * (head_per_out * out_train)
    )
    old_flops = (
        OLD_MULT * (trunk_per_tok * old_tok + attn_per_tok2 * old_tok2 + head_per_out * out_old)
    )
    return int(train_flops + old_flops)


def count_batch_flops(
    batch: Mapping[str, Any] | bytes | str | Path,
    *,
    tokenizer: Any = None,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_DIR,
    base_recipe: Mapping[str, Any] | None = None,
    refjob_path: str | Path = DEFAULT_HEAD_REFJOB,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute exact trainer pass features and total FLOPs for a batch."""
    from sn120_v2.gpu.batch import staged_rows, training_rows

    if isinstance(batch, Path):
        raw = batch.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw)
    elif isinstance(batch, (bytes, bytearray)):
        sha = hashlib.sha256(batch).hexdigest()
        doc = json.loads(batch)
    elif isinstance(batch, str):
        p = Path(batch)
        if p.exists():
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            doc = json.loads(raw)
        else:
            raw = batch.encode("utf-8")
            sha = hashlib.sha256(raw).hexdigest()
            doc = json.loads(raw)
    elif isinstance(batch, Mapping):
        doc = dict(batch)
        sha = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    else:
        raise FlopBudgetBatchError(f"unsupported batch input type: {type(batch).__name__}")

    if not isinstance(doc, dict):
        raise FlopBudgetBatchError("batch JSON root must be an object")

    tok = tokenizer if tokenizer is not None else load_tokenizer(tokenizer_path)
    base = dict(base_recipe) if base_recipe is not None else base_recipe_from_refjob(refjob_path)
    top = _recipe_from(base, doc.get("train"))
    stages: list[dict[str, Any]] = []
    if "stages" in doc:
        for st in doc["stages"]:
            rec = top.for_miner(st.get("train") or {})
            rows = staged_rows(_conv_stage(st), rec)
            stages.append(_stage_features(tok, rows, rec, seed=seed, legacy=False))
        kind = "v4"
    else:
        rows = training_rows(_conv_groups(doc.get("groups", ())), top.group_size)
        stages.append(_stage_features(tok, rows, top, seed=seed, legacy=True))
        kind = "v3"

    agg_keys = (
        "rows", "dropped", "active", "sft", "grpo", "updates",
        "train_tok", "train_tok2", "train_fwd_units",
        "old_tok", "old_tok2", "old_fwd_units", "out_train", "out_old",
    )
    agg = {k: sum(int(s.get(k, 0)) for s in stages) for k in agg_keys}
    flops = flops_from_features(agg)
    return {
        "formula_version": FLOP_FORMULA_VERSION,
        "batch_sha256": sha,
        "kind": kind,
        "n_stages": len(stages),
        "flops": flops,
        "features": agg,
    }


def check_batch(
    batch: Mapping[str, Any] | bytes | str | Path,
    *,
    budget: Any,
    tokenizer: Any = None,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_DIR,
    base_recipe: Mapping[str, Any] | None = None,
    refjob_path: str | Path = DEFAULT_HEAD_REFJOB,
    seed: int = 0,
) -> dict[str, Any]:
    """Validate batch FLOPs against configured budget F. Fails closed if F is unset/invalid."""
    limit = require_budget(budget)
    counted = count_batch_flops(
        batch, tokenizer=tokenizer, tokenizer_path=tokenizer_path,
        base_recipe=base_recipe, refjob_path=refjob_path, seed=seed,
    )
    flops = counted["flops"]
    ok = flops <= limit
    return {
        "ok": ok,
        "reason": "ok" if ok else "over_flop_budget",
        "flops": flops,
        "budget": limit,
        "ratio": round(flops / limit, 6),
        "formula_version": counted["formula_version"],
        "batch_sha256": counted["batch_sha256"],
        "kind": counted["kind"],
        "n_stages": counted["n_stages"],
        "features": counted["features"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SN120 batch FLOP budget checker (miner & validator)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="count FLOPs and check against budget F")
    p.add_argument("batch", help="path to batch.json")
    p.add_argument("--budget", type=float, default=None, help="FLOP budget F (required; fail-closed if omitted)")
    p.add_argument("--tokenizer", default=os.environ.get("SN120_TOKENIZER_DIR", DEFAULT_TOKENIZER_DIR))
    p.add_argument("--refjob", default=os.environ.get("SN120_HEAD_REFJOB", DEFAULT_HEAD_REFJOB))
    p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        res = check_batch(Path(args.batch), budget=args.budget, tokenizer_path=args.tokenizer,
                          refjob_path=args.refjob, seed=args.seed)
    except (FlopBudgetConfigError, FlopBudgetBatchError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
