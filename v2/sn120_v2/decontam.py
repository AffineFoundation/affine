"""Content-addressed training-question exclusion for the shared task draw.

Private helpers return only public catalog ids and aggregate sizes. They never
print or return training text, answers, or per-entry exclusion lists.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from .admission import FORMATS, final_answer
from .canonical import sha256_hex
from .envs.math_pool import Task
from .envs.reserve import normalise
from .gpu.batch import MANDATE

PROMPT_PREFIX = MANDATE + "\n\n"


def content_hash(question: str, answer: str) -> str:
    """The stable digest of normalized UTF-8 question and answer text."""
    return sha256_hex((normalise(question) + "\n" + normalise(answer)).encode("utf-8"))


class CatalogIndex:
    """One lookup over every task the live catalog can resolve."""

    def __init__(self, pool: Any) -> None:
        self.by_question: dict[str, list[Task]] = defaultdict(list)
        self.task_ids = tuple(pool.task_ids)
        self.tasks = []
        for task_id in self.task_ids:
            try:
                task = pool.task(task_id)
            except Exception:  # an unresolvable row cannot be drawn or scored
                continue
            self.by_question[normalise(task.problem)].append(task)
            self.tasks.append(task)

    def matched_ids(self, prompt: str, evidence_answers: Sequence[str] = ()) -> tuple[frozenset[str], frozenset[str]]:
        """Return (selected hashes, public ids) for one training question."""
        question = prompt.removeprefix(PROMPT_PREFIX)
        tasks = self.by_question.get(normalise(question), ())
        answers = {normalise(task.answer) for task in tasks}
        answers.update(normalise(answer) for answer in evidence_answers if answer)
        hashes = frozenset(content_hash(question, answer) for answer in answers)
        official: dict[str, set[str]] = defaultdict(set)
        for task in tasks:
            official[content_hash(task.problem, task.answer)].add(task.task_id)
        ids = frozenset(task_id for answer in answers for task_id in official.get(content_hash(question, answer), ()))
        return hashes & frozenset(official), ids


def training_prompts(body: Mapping[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
    """Extract prompts and already-exposed answer evidence from v1-v4 files."""
    version = body.get("version")
    if version not in FORMATS:
        raise ValueError("not an affine batch file")
    rows: list[tuple[str, Sequence[Mapping[str, Any]]]] = []
    if version == "affine-batch-v4":
        stages = body.get("stages")
        if not isinstance(stages, list):
            raise ValueError("a v4 file has no stages")
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            groups = stage.get("groups", [])
            if isinstance(groups, list):
                rows.extend((row.get("prompt"), row.get("rollouts", ())) for row in groups if isinstance(row, dict))
            sft = stage.get("sft", [])
            if isinstance(sft, list):
                rows.extend((row.get("prompt"), (row,)) for row in sft if isinstance(row, dict))
    else:
        groups = body.get("groups")
        if not isinstance(groups, list):
            raise ValueError("not an affine-batch-v1/v2/v3 groups file")
        rows.extend((row.get("prompt"), row.get("rollouts", ())) for row in groups if isinstance(row, dict))
    prompts = []
    for prompt, rollouts in rows:
        if not isinstance(prompt, str) or not isinstance(rollouts, (list, tuple)):
            continue
        answers = []
        for row in rollouts:
            if not isinstance(row, dict) or not isinstance(row.get("output"), str):
                continue
            # GRPO admits only official rewards. SFT requires official reward 1,
            # so its boxed output is likewise an existing answer, not an invention.
            if row.get("reward", 1) <= 0:
                continue
            try:
                answer = final_answer(row["output"])
            except (TypeError, ValueError):
                continue
            if answer is not None:
                answers.append(answer)
        prompts.append((prompt, tuple(answers)))
    return prompts


def batch_exclusions(pool: Any, body: Mapping[str, Any], cap: int, n_prompts: int | None = None) -> frozenset[str]:
    """Public ids selected by one entry's digest-ordered unique-question cap."""
    index = pool if isinstance(pool, CatalogIndex) else CatalogIndex(pool)
    prompts = training_prompts(body)
    batch_size = len(prompts) if n_prompts is None else min(n_prompts, len(prompts))
    matches: dict[str, set[str]] = defaultdict(set)
    for prompt, answers in prompts:
        try:
            hashes, ids = index.matched_ids(prompt, answers)
        except (TypeError, ValueError, UnicodeError):
            continue
        for digest in hashes:
            matches[digest].update(ids)
    selected: set[str] = set()
    for digest in sorted(matches)[:min(len(matches), cap, batch_size)]:
        selected.update(matches[digest])
    return frozenset(selected)
