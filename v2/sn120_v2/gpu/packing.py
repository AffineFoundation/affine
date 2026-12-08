"""Packed training rows (recipe ``pack`` 1): length-sorted, right-padded micro-batches.

What ships, and why. True packing (several rows in one sequence with
per-row position ids and a block-diagonal mask) is not provably exact for the
head: its linear-attention layers (gated delta-net, with a short causal conv)
must reset their conv and recurrent state at every row boundary. In this
transformers version the torch paths ``causal_conv1d_fn`` and
``torch_chunk_gated_delta_rule`` accept ``cu_seqlens`` and ignore it, and the
conv kernel of the GPU path gets no row boundaries either, so state would
flow from one row into the next.

So a micro-batch is a [rows, longest] tensor: each row starts at position 0
and a padding token sits only after the last real token of its row. Every
layer of the head is causal (full attention with the causal mask, the causal
conv and the recurrent state of the linear-attention layers, per-token norms
and MLPs), so a real token depends only on the earlier tokens of its own row:
the same values as the one-row path, up to float rounding of batched kernels.
No attention mask is needed for that and none is passed; padding outputs are
never read and get a zero gradient. The same code runs on the GPU with the FLA
kernels: a batch dimension above one is a normal input of those kernels.

The budget ``recipe.pack_budget`` (``pack_max_tokens``, validator-owned)
counts padding: rows x longest row. Each row keeps its loss normalization of
the unpacked path, so loss and gradient equal the unpacked path within float
tolerance.
"""

from __future__ import annotations

from typing import Sequence

import torch

from .batch import derail_keep
from .schedule import pack_rows, padding_tokens
from .train_job import LOGIT_CHUNK, Replica, bring, ppo_loss, token_scores

PAD_ID = 0  # the token after the end of a shorter row; no real token ever attends to it


def hidden_batch(replica: Replica, rows: Sequence[Sequence[int]]) -> torch.Tensor:
    """The last hidden states of rows right-padded to one length: [rows, longest, hidden]. No cache, as ``Replica.hidden``."""
    width = max(len(ids) for ids in rows)
    ids = torch.tensor([list(ids) + [PAD_ID] * (width - len(ids)) for ids in rows], device=replica.device)
    return replica.model.base_model(input_ids=ids, use_cache=False).last_hidden_state


def row_length(row: dict) -> int:
    return len(row["prompt_ids"]) + len(row["tokens"])


def micro_batches(replica: Replica, rows: Sequence[dict]) -> list[list[dict]]:
    """The micro-batches of these rows (``schedule.pack_rows``). The replica counts them and their padding."""
    lengths = [row_length(row) for row in rows]
    bins = pack_rows(lengths, replica.recipe.pack_budget)
    stats = replica.__dict__.setdefault("pack_stats", {"micro_batches": 0, "padding_tokens": 0})
    stats["micro_batches"] += len(bins)
    stats["padding_tokens"] += padding_tokens(lengths, bins)
    return [[rows[i] for i in members] for members in bins]


def first_pass(replica: Replica, row: dict, leaf: torch.Tensor, targets: torch.Tensor) -> None:
    """q_old, the mask and the token count of a GRPO row from its output hidden states: the first pass of ``Replica.train_rows``."""
    head, recipe = replica.model.get_output_embeddings(), replica.recipe
    with torch.no_grad():
        parts = [token_scores(head(leaf[i : i + LOGIT_CHUNK]), targets[i : i + LOGIT_CHUNK], recipe) for i in range(0, len(targets), LOGIT_CHUNK)]
    log_p, row["old"], mask = (torch.cat(part) for part in zip(*parts))
    if row["capped"] and row["advantage"] < 0:
        mask[derail_keep(log_p.tolist(), recipe.derail_window, recipe.derail_threshold, recipe.derail_tail) :] = False
    row["mask"], row["count"] = mask, int(mask.sum())


def packed_rows(replica: Replica, rows: Sequence[dict], n_rows: int) -> tuple[float, int]:
    """``Replica.train_rows`` and ``StageReplica.mixed_rows`` with ``pack`` 1: one forward and one backward per micro-batch.

    A GRPO row adds its masked PPO token sum / (count * n_rows), an SFT row its
    NLL token sum * sft_weight / (tokens * n_rows), each over its own output
    positions. The gradients with respect to the hidden states of all rows of
    the micro-batch go back through the model in one backward.
    """
    head, recipe, loss, trained = replica.model.get_output_embeddings(), replica.recipe, 0.0, 0
    for batch in micro_batches(replica, rows):
        hidden = hidden_batch(replica, [row["prompt_ids"] + row["tokens"] for row in batch])
        grad = None
        for b, row in enumerate(batch):
            start, n = len(row["prompt_ids"]) - 1, len(row["tokens"])
            sft = row.get("kind") == "sft"
            if sft and not n:
                continue
            targets = torch.tensor(row["tokens"], device=replica.device)
            leaf = hidden[b, start : start + n].detach().requires_grad_(True)  # the output layer runs in chunks on this copy
            chunks = range(0, n, LOGIT_CHUNK)
            if sft:
                for i in chunks:
                    log_p, _, _ = token_scores(head(leaf[i : i + LOGIT_CHUNK]), targets[i : i + LOGIT_CHUNK], recipe)
                    part = -log_p.sum() * recipe.sft_weight / (n * n_rows)
                    part.backward()
                    loss += float(part.detach())
                trained += n
            else:
                if "old" not in row:  # the first pass of a one-minibatch job: the head itself is the old policy
                    first_pass(replica, row, leaf, targets)
                bring(replica, (row,))
                if not row["count"]:
                    continue
                for i in chunks:
                    _, log_q, inside = token_scores(head(leaf[i : i + LOGIT_CHUNK]), targets[i : i + LOGIT_CHUNK], recipe)
                    token_loss = ppo_loss(log_q, row["old"][i : i + LOGIT_CHUNK], row["advantage"], recipe)
                    part = (token_loss * (row["mask"][i : i + LOGIT_CHUNK] & inside)).sum() / (row["count"] * n_rows)
                    part.backward()
                    loss += float(part.detach())
                trained += row["count"]
            if grad is None:
                grad = torch.zeros_like(hidden)
            grad[b, start : start + n] = leaf.grad
        if grad is not None:
            hidden.backward(grad)
    return loss, trained


def train_rows(replica: Replica, rows: Sequence[dict], n_rows: int) -> tuple[float, int]:
    """The row pass of a job: packed with ``pack`` 1, else the replica's own one-row path, unchanged."""
    if replica.recipe.pack:
        return packed_rows(replica, rows, n_rows)
    mixed = getattr(replica, "mixed_rows", None)
    return mixed(rows, n_rows) if mixed is not None else replica.train_rows(rows, n_rows)


@torch.no_grad()  # on the function: the copies run it in threads of their own, and the gradient mode is a value of each thread
def score_old_packed(replica: Replica, rows: Sequence[dict]) -> None:
    """``train_job.score_old`` with ``pack`` 1: the same values, one forward per micro-batch."""
    for batch in micro_batches(replica, rows):
        hidden = hidden_batch(replica, [row["prompt_ids"] + row["tokens"] for row in batch])
        for b, row in enumerate(batch):
            start, n = len(row["prompt_ids"]) - 1, len(row["tokens"])
            first_pass(replica, row, hidden[b, start : start + n], torch.tensor(row["tokens"], device=replica.device))


def score_old(replica: Replica, rows: Sequence[dict]) -> None:
    """q_old of a job's GRPO rows: packed with ``pack`` 1, else ``train_job.score_old`` unchanged."""
    from .train_job import score_old as one_row_at_a_time
    return score_old_packed(replica, rows) if replica.recipe.pack else one_row_at_a_time(replica, rows)


def pack_facts(replicas: Sequence[Replica], recipe: Recipe) -> dict:
    """Packing facts of a job or stage, summed over replicas: forward micro-batches (old-policy passes included) and padding tokens."""
    stats = [replica.__dict__.get("pack_stats", {}) for replica in replicas]
    return {"pack": recipe.pack, "pack_max_tokens": recipe.pack_budget, "micro_batches": sum(s.get("micro_batches", 0) for s in stats),
            "padding_tokens": sum(s.get("padding_tokens", 0) for s in stats)}


def reset_facts(replicas: Sequence[Replica]) -> None:
    for replica in replicas:
        replica.__dict__.pop("pack_stats", None)
