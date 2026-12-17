"""From a frozen batch to training rows. Pure Python: no GPU and no torch.

A rollout is one sampled answer with its reward. A group is a set of
rollouts of one prompt. The advantage of a rollout is its reward minus the
mean reward of its group, with no division by the standard deviation.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..errors import BatchRejected, InfraError

END_OF_TURN = "<|im_end|>"  # the token that ends an assistant turn
CONTROL_TOKENS = ("<|im_start|>", END_OF_TURN, "<|endoftext|>")

# Every prompt is a math task. Keep the request and tokenization beside the batch rules so
# scoring, training and admission share one source, covered by plan.code_digest().
MANDATE = (
    "Solve the math problem. Reason step by step in plain text, then end your response with the final answer "
    "in `\\boxed{}`. Emit exactly one `\\boxed{}` block and nothing after it."
)
CHAT_TEMPLATE_KWARGS = {"enable_thinking": True}

Groups = Sequence[tuple[str, Sequence[tuple[str, float]]]]  # ((prompt, ((output, reward), ...)), ...)


def chat_messages(problem: str) -> list[dict[str, str]]:
    """The scoring prompt: the math instruction as system, then the problem as user."""
    return [{"role": "system", "content": MANDATE}, {"role": "user", "content": problem}]


def train_messages(prompt: str) -> list[dict[str, str]]:
    """Normalize either accepted pool-batch prompt form to the scoring messages."""
    return chat_messages(prompt.removeprefix(MANDATE + "\n\n"))


def render_prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    """The prompt ids under exactly the head template and options of the scoring request."""
    text = tokenizer.apply_chat_template(
        train_messages(prompt), add_generation_prompt=True, tokenize=False, **CHAT_TEMPLATE_KWARGS
    )
    return tokenizer.encode(text, add_special_tokens=False)


def advantages(rewards: Sequence[float], group_size: int = 0) -> list[float]:
    """Advantages of the rollouts of one prompt, in file order.

    ``group_size`` 0 is one group: all rollouts of the prompt. A value G above
    0 cuts the rollouts, in file order, into groups of G; a last group with
    fewer than G rollouts stays a group.
    """
    size = group_size if group_size > 0 else len(rewards)
    out: list[float] = []
    for start in range(0, len(rewards), size):
        group = rewards[start : start + size]
        mean = math.fsum(group) / len(group)
        out.extend(reward - mean for reward in group)
    return out


def training_rows(groups: Groups, group_size: int = 0) -> list[dict]:
    """One row per rollout: prompt, output, reward and advantage. Bad text or a bad reward rejects the file."""
    rows = []
    for prompt, rollouts in groups:
        if not prompt or not rollouts:
            raise BatchRejected("every group needs a prompt and at least one rollout")
        rewards = [reward for _, reward in rollouts]
        if not all(type(reward) in (int, float) and math.isfinite(reward) for reward in rewards):
            raise BatchRejected("every reward must be a finite number")
        for text in (prompt, *(output for output, _ in rollouts)):
            if not isinstance(text, str) or any(token in text for token in CONTROL_TOKENS):
                raise BatchRejected("a prompt or an output holds a chat control token")
        for (output, reward), advantage in zip(rollouts, advantages(rewards, group_size)):
            rows.append({"prompt": prompt, "output": output, "reward": float(reward), "advantage": advantage})
    if not rows:
        raise BatchRejected("the frozen batch holds no rollout")
    return rows


def staged_rows(stage: dict, recipe) -> list[dict]:
    """GRPO and SFT rows in file order, tagged for the v4 staged trainer."""
    rows = training_rows(stage.get("groups", ()), recipe.group_size) if stage.get("groups") else []
    for row in rows:
        row["kind"] = "grpo"
    rows.extend({"prompt": prompt, "output": output, "reward": 1.0, "advantage": 0.0, "kind": "sft"}
                for prompt, output in stage.get("sft", ()))
    if not rows:
        raise BatchRejected("a v4 stage holds no training row")
    return rows


def fit_tokens(n_prompt: int, output: Sequence[int], eos_id: int, max_output: int, max_context: int) -> tuple[list[int], bool, bool]:
    """The output tokens to train on, whether they end without an end token, and whether tokens were removed.

    The room is ``max_output`` tokens, or less when the prompt is long. An
    output shorter than the room ended by itself: the end-of-turn token is
    appended. An output that fills the room or is longer is cut to the room:
    nothing is appended, so it never counts as ended. A long row is cut, not
    rejected: the training caps are shorter than the caps a miner samples with.
    No tokens at all means that no output token is left: the caller drops the row.
    """
    room = min(max_output, max_context - n_prompt)
    if not output or room < 1:
        return [], False, False
    if len(output) >= room:
        return list(output[:room]), True, len(output) > room
    return [*output, eos_id], False, False


def derail_keep(logps: Sequence[float], window: int, threshold: float, tail: int) -> int:
    """How many leading tokens of a cut, below-average rollout still train.

    The derail point is the first token whose trailing full window of
    sampled-token log-probabilities has a mean below ``threshold``. Tokens up
    to ``tail`` after that point stay; the rest is noise and is masked.
    """
    if window < 1 or len(logps) < window:
        return len(logps)
    total = math.fsum(logps[:window])
    for last in range(window - 1, len(logps)):
        if last >= window:
            total += logps[last] - logps[last - window]
        if total / window < threshold:
            return min(len(logps), last + tail + 1)
    return len(logps)


def shaped_reward(reward: float, length: int, length_penalty: float, target_len: int) -> float:
    """Length shaping of one GRPO reward, in training only: reward - length_penalty * max(0, L - target_len) / target_len."""
    return reward - length_penalty * max(0, length - target_len) / target_len


def shaped_advantages(prompts: Sequence[str], rewards: Sequence[float], lengths: Sequence[int], group_size: int, length_penalty: float, target_len: int) -> list[float]:
    """Advantages of GRPO rollouts in file order, from length-shaped rewards.

    The rollouts of one prompt are consecutive in file order (admission
    rejects a repeated prompt), and ``advantages`` cuts them into groups by the
    same ``group_size`` rule as ``training_rows``. ``lengths`` are the output
    tokens of each rollout as tokenized for training, before any training cut.
    """
    out: list[float] = []
    start = 0
    while start < len(prompts):
        end = start
        while end < len(prompts) and prompts[end] == prompts[start]:
            end += 1
        shaped = [shaped_reward(rewards[i], lengths[i], length_penalty, target_len) for i in range(start, end)]
        out.extend(advantages(shaped, group_size))
        start = end
    return out


def shape(rows: Sequence[dict], outputs: Sequence[Sequence[int]], recipe) -> list[float]:
    """Advantages of every job row, GRPO ones from length-shaped rewards; an SFT row keeps its own (0).

    L is the count of output tokens as tokenized for training, before any
    training cut, so a dropped or cut row still counts in its group. The
    official advantages are rebuilt from the official rewards with the same
    grouping first: a job whose rows do not follow that grouping stops here
    instead of training on wrong groups.
    """
    grpo = [i for i, row in enumerate(rows) if row.get("kind", "grpo") == "grpo"]
    prompts, rewards = [rows[i]["prompt"] for i in grpo], [rows[i]["reward"] for i in grpo]
    official = shaped_advantages(prompts, rewards, [0] * len(grpo), recipe.group_size, 0.0, 1)
    if official != [rows[i]["advantage"] for i in grpo]:
        raise InfraError("the GRPO rows of the job do not follow their prompt groups: length shaping cannot regroup them")
    shaped = shaped_advantages(prompts, rewards, [len(outputs[i]) for i in grpo], recipe.group_size, recipe.length_penalty, recipe.target_len)
    out = [row["advantage"] for row in rows]
    for i, value in zip(grpo, shaped):
        out[i] = value
    return out
