"""Single-GPU B300 training-time estimation, cap pre-check, and cap-table."""

from __future__ import annotations

import math
from typing import Any, Sequence

DEFAULT_TRAIN_CAP_MIN = 20.0
DEFAULT_EST_SCORE_TOK_S = 13_600.0
DEFAULT_EST_TRAIN_TOK_S = 6_400.0
DEFAULT_TRAIN_OVERHEAD_S = 70.0
NEAR_CAP_FRACTION = 0.90


def estimate_train_seconds(
    score_old_tokens: int | float,
    train_tokens: int | float,
    *,
    est_score_tok_s: float = DEFAULT_EST_SCORE_TOK_S,
    est_train_tok_s: float = DEFAULT_EST_TRAIN_TOK_S,
    overhead_s: float = DEFAULT_TRAIN_OVERHEAD_S,
) -> float:
    """Estimated wall seconds on one B300 GPU: fixed load+warm overhead + score_old + train passes."""
    if score_old_tokens <= 0 and train_tokens <= 0:
        return 0.0
    return (
        float(overhead_s)
        + float(score_old_tokens) / max(1.0, float(est_score_tok_s))
        + float(train_tokens) / max(1.0, float(est_train_tok_s))
    )


def _encode_rows_pure(tokenizer: Any, rows: Sequence[dict], recipe: Any) -> tuple[list[dict], int]:
    """Exact train_job.encode path (pure Python via batch.py when torch is absent)."""
    try:
        from sn120_v2.gpu.train_job import encode

        return encode(tokenizer, rows, recipe)
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    from sn120_v2.errors import InfraError
    from sn120_v2.gpu.batch import END_OF_TURN, fit_tokens, render_prompt_ids, shape

    eos = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if not isinstance(eos, int) or eos < 0 or eos == tokenizer.unk_token_id:
        raise InfraError(f"the tokenizer has no {END_OF_TURN} token")
    prompts: dict[str, list[int]] = {}
    out: list[dict] = []
    dropped = 0
    outputs = [tokenizer.encode(row["output"], add_special_tokens=False) for row in rows]
    advantage = shape(rows, outputs, recipe) if recipe.length_penalty > 0 else [row["advantage"] for row in rows]
    for row, output, row_advantage in zip(rows, outputs, advantage):
        if row["prompt"] not in prompts:
            prompts[row["prompt"]] = render_prompt_ids(tokenizer, row["prompt"])
        prompt_ids = prompts[row["prompt"]]
        tokens, capped, cut = fit_tokens(
            len(prompt_ids),
            output,
            eos,
            recipe.train_max_output_tokens,
            recipe.train_max_context_tokens,
        )
        if not tokens:
            dropped += 1
            continue
        rec = {
            "prompt_ids": prompt_ids,
            "tokens": tokens,
            "capped": capped,
            "truncated": cut,
            "advantage": row_advantage,
        }
        if "kind" in row:
            rec["kind"] = row["kind"]
        out.append(rec)
    return out, dropped


def _approx_row_tokens(row: dict, recipe: Any) -> int:
    """Fallback token count (~4 chars/token, clamped to train context cap) when tokenizer is absent."""
    p_toks = max(1, math.ceil(len(row["prompt"]) / 4.0))
    o_toks = max(1, math.ceil(len(row["output"]) / 4.0))
    max_out = getattr(recipe, "train_max_output_tokens", 32768)
    max_ctx = getattr(recipe, "train_max_context_tokens", 36864)
    return min(max_ctx, p_toks + min(max_out, o_toks))


def estimate_batch_tokens(
    raw_bytes: bytes,
    hotkey: str,
    params: Any,
    *,
    tokenizer: Any = None,
) -> tuple[int, int]:
    """Return ``(score_old_tokens, train_tokens)`` across all stages for one admitted batch."""
    from sn120_v2.admission import check_batch
    from sn120_v2.gpu.batch import staged_rows, training_rows

    batch = check_batch(raw_bytes, hotkey, params)
    recipe = params.recipe.for_miner(batch.train)
    score_old_tokens = 0
    train_tokens = 0

    if batch.stages:
        for stage in batch.frozen_stages():
            r = recipe.for_miner(stage["train"])
            rows = staged_rows(stage, r)
            if tokenizer is not None:
                encoded, _ = _encode_rows_pure(tokenizer, rows, r)
                active = [
                    row
                    for row in encoded
                    if (row.get("kind") == "sft" and r.sft_weight > 0)
                    or (row.get("kind", "grpo") == "grpo" and row["advantage"] != 0)
                ]
                grpo_tok = sum(
                    len(row["prompt_ids"]) + len(row["tokens"])
                    for row in active
                    if row.get("kind", "grpo") == "grpo"
                )
                all_tok = sum(len(row["prompt_ids"]) + len(row["tokens"]) for row in active)
            else:
                active = [
                    row
                    for row in rows
                    if (row.get("kind") == "sft" and r.sft_weight > 0)
                    or (row.get("kind", "grpo") == "grpo" and row["advantage"] != 0)
                ]
                grpo_tok = sum(
                    _approx_row_tokens(row, r)
                    for row in active
                    if row.get("kind", "grpo") == "grpo"
                )
                all_tok = sum(_approx_row_tokens(row, r) for row in active)
            score_old_tokens += grpo_tok
            train_tokens += all_tok * r.steps
    else:
        rows = training_rows(batch.groups, recipe.group_size)
        if tokenizer is not None:
            encoded, _ = _encode_rows_pure(tokenizer, rows, recipe)
            active = [row for row in encoded if row["advantage"] != 0]
            all_tok = sum(len(row["prompt_ids"]) + len(row["tokens"]) for row in active)
        else:
            active = [row for row in rows if row["advantage"] != 0]
            all_tok = sum(_approx_row_tokens(row, recipe) for row in active)
        if recipe.minibatches > 1:
            score_old_tokens += all_tok
        train_tokens += all_tok * recipe.steps

    return int(score_old_tokens), int(train_tokens)


def check_train_cap(
    raw_bytes: bytes,
    hotkey: str,
    params: Any,
    *,
    cap_min: float = DEFAULT_TRAIN_CAP_MIN,
    est_score_tok_s: float = DEFAULT_EST_SCORE_TOK_S,
    est_train_tok_s: float = DEFAULT_EST_TRAIN_TOK_S,
    overhead_s: float = DEFAULT_TRAIN_OVERHEAD_S,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Estimate 1-GPU B300 training time and classify as ok / near_train_cap / over_train_cap."""
    cap_s = float(cap_min) * 60.0
    score_tok, train_tok = estimate_batch_tokens(raw_bytes, hotkey, params, tokenizer=tokenizer)
    est_s = estimate_train_seconds(
        score_tok,
        train_tok,
        est_score_tok_s=est_score_tok_s,
        est_train_tok_s=est_train_tok_s,
        overhead_s=overhead_s,
    )
    if est_s > cap_s:
        status = "over_train_cap"
    elif est_s >= NEAR_CAP_FRACTION * cap_s:
        status = "near_train_cap"
    else:
        status = "ok"
    return {
        "status": status,
        "est_s": round(est_s, 2),
        "cap_s": round(cap_s, 2),
        "score_old_tokens": score_tok,
        "train_tokens": train_tok,
    }


def cap_table_rows(
    minutes: Sequence[int | float] = (10, 15, 20, 30),
    *,
    est_score_tok_s: float = DEFAULT_EST_SCORE_TOK_S,
    est_train_tok_s: float = DEFAULT_EST_TRAIN_TOK_S,
    overhead_s: float = DEFAULT_TRAIN_OVERHEAD_S,
) -> list[dict[str, Any]]:
    """Max active tokens that fit within each minute cap on 1 B300 under measured rates."""
    rows = []
    for m in minutes:
        avail_s = max(0.0, float(m) * 60.0 - float(overhead_s))
        # steps=1, minibatches=1 (no separate score_old pass)
        max_tok_1step_mb1 = int(avail_s * est_train_tok_s)
        # steps=1, minibatches>1 (1 score_old + 1 train pass)
        rate_1step = (1.0 / est_score_tok_s) + (1.0 / est_train_tok_s)
        max_tok_1step_mb = int(avail_s / rate_1step)
        # steps=2, minibatches>1 (1 score_old + 2 train passes)
        rate_2step = (1.0 / est_score_tok_s) + (2.0 / est_train_tok_s)
        max_tok_2step_mb = int(avail_s / rate_2step)
        rows.append(
            {
                "cap_min": m,
                "avail_s": round(avail_s, 1),
                "max_active_tokens_s1_mb1": max_tok_1step_mb1,
                "max_active_tokens_s1_mbN": max_tok_1step_mb,
                "max_active_tokens_s2_mbN": max_tok_2step_mb,
            }
        )
    return rows


def format_cap_table(
    *,
    minutes: Sequence[int | float] = (10, 15, 20, 30),
    est_score_tok_s: float = DEFAULT_EST_SCORE_TOK_S,
    est_train_tok_s: float = DEFAULT_EST_TRAIN_TOK_S,
    overhead_s: float = DEFAULT_TRAIN_OVERHEAD_S,
) -> str:
    rows = cap_table_rows(
        minutes,
        est_score_tok_s=est_score_tok_s,
        est_train_tok_s=est_train_tok_s,
        overhead_s=overhead_s,
    )
    lines = [
        f"1xB300 train cap table (score_old={est_score_tok_s:.0f} tok/s, "
        f"train={est_train_tok_s:.0f} tok/s, overhead={overhead_s:.0f}s)",
        f"{'cap_min':>7} {'avail_s':>8} {'s1_mb1 (tok)':>14} {'s1_mb>1 (tok)':>14} {'s2_mb>1 (tok)':>14}",
    ]
    for r in rows:
        lines.append(
            f"{r['cap_min']:>7} {r['avail_s']:>8.1f} "
            f"{r['max_active_tokens_s1_mb1']:>14,d} "
            f"{r['max_active_tokens_s1_mbN']:>14,d} "
            f"{r['max_active_tokens_s2_mbN']:>14,d}"
        )
    return "\n".join(lines)
