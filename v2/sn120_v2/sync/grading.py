"""Reply parsing (including reasoning-only completions) and main-thread math grading.

Reuses ``sn120_v2.gpu.evaluator.read_reply`` and ``sn120_v2.envs.math_grader``
on the live pod, while keeping a clean protocol and ``FakeGraderBackend`` for
CPU-only tests.

IMPORTANT: ``sn120_v2.envs.math_grader`` uses ``signal.alarm`` for grading
timeouts, so ``MathGraderBackend.grade`` MUST be invoked on the main thread.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from ..types import CAP, ERROR, FAIL, PASS
from .draw import TaskItem

END_OF_TURN = "<|im_end|>"
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


@dataclass(frozen=True)
class GradeResult:
    """Normalized grading result for one rollout."""

    code: str       # 'P', 'F', 'C', 'E'
    reward: float   # 1.0 for 'P', 0.0 otherwise
    cap_hit: bool
    answer: str | None = None
    rule: str = ""
    grader_version: str = ""


def final_answer(reply: dict[str, Any]) -> tuple[str, bool, int]:
    """Parse an OpenAI chat-completions response from vLLM (Qwen4 reasoning parser).

    Returns ``(text, cap_hit, completion_tokens)``.

    Handles both normal ``message.content`` responses and reasoning-only
    completions (where ``content`` is empty/None and the reasoning parser placed
    the model output into ``reasoning_content`` or ``reasoning``).
    """
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("reply missing choices")
    choice = choices[0]
    msg = choice.get("message") or {}
    reason = choice.get("finish_reason")
    if reason not in ("stop", "length"):
        raise ValueError(f"unexpected finish_reason: {reason!r}")

    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")

    content_str = content if isinstance(content, str) else ""
    reasoning_str = reasoning if isinstance(reasoning, str) else ""

    if content_str.strip():
        if reasoning_str.strip() and "<think>" not in content_str:
            text = f"<think>{reasoning_str}</think>\n{content_str}"
        else:
            text = content_str
    elif reasoning_str.strip():
        # Reasoning-only completion (e.g. model exhausted tokens or stopped inside reasoning).
        text = f"<think>{reasoning_str}</think>"
    else:
        text = ""

    if reason == "stop" and text.endswith(END_OF_TURN):
        text = text[: -len(END_OF_TURN)]

    usage = reply.get("usage")
    tokens = int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0
    return text, (reason == "length"), tokens


class GraderBackend(Protocol):
    @property
    def version(self) -> str: ...

    def grade(self, task: TaskItem, text: str, cap_hit: bool) -> GradeResult: ...


class MathGraderBackend:
    """Live grader wrapping ``sn120_v2.envs.math_grader.grade``.

    Enforces main-thread execution because ``math_verify`` relies on ``signal.alarm``.
    """

    def __init__(self, *, require_main_thread: bool = True) -> None:
        from ..envs import math_grader  # lazy import so CPU tests need no math-verify

        self._mod = math_grader
        self._require_main_thread = require_main_thread

    @property
    def version(self) -> str:
        return str(getattr(self._mod, "GRADER_VERSION", "math-verify"))

    def grade(self, task: TaskItem, text: str, cap_hit: bool) -> GradeResult:
        if self._require_main_thread and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("MathGraderBackend.grade must run on the main thread (signal.alarm)")
        if cap_hit:
            return GradeResult(code=CAP, reward=0.0, cap_hit=True, rule="capped", grader_version=self.version)
        target = task.raw_task if task.raw_task is not None else task
        g = self._mod.grade(target, text, cap_hit)
        code = str(g.code)
        reward = 1.0 if code == PASS else 0.0
        return GradeResult(
            code=code,
            reward=reward,
            cap_hit=bool(g.cap_hit),
            answer=getattr(g, "answer", None),
            rule=str(getattr(g, "rule", "")),
            grader_version=self.version,
        )


class FakeGraderBackend:
    """Deterministic stdlib-only grader for CPU tests and dry-run benchmarks."""

    version = "fake-boxed-v1"

    def grade(self, task: TaskItem, text: str, cap_hit: bool) -> GradeResult:
        if cap_hit:
            return GradeResult(code=CAP, reward=0.0, cap_hit=True, rule="capped", grader_version=self.version)
        matches = BOXED_RE.findall(text)
        if not matches:
            return GradeResult(code=FAIL, reward=0.0, cap_hit=False, answer=None, rule="no_box", grader_version=self.version)
        ans = matches[-1].strip()
        if ans == task.reference.strip():
            return GradeResult(code=PASS, reward=1.0, cap_hit=False, answer=ans, rule="exact", grader_version=self.version)
        return GradeResult(code=FAIL, reward=0.0, cap_hit=False, answer=ans, rule="wrong", grader_version=self.version)


def error_grade(reason: str = "request_error", version: str = "") -> GradeResult:
    return GradeResult(code=ERROR, reward=0.0, cap_hit=False, answer=None, rule=reason, grader_version=version)
