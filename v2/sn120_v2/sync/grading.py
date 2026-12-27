"""Reply parsing (reusing ``sn120_v2.gpu.evaluator.read_reply`` + reasoning-only stop
handling) and main-thread math grading with timeout retry.

IMPORTANT: ``sn120_v2.envs.math_grader`` uses ``signal.alarm`` for grading
timeouts, so ``MathGraderBackend.grade`` MUST be invoked on the main thread.
"""

from __future__ import annotations

import inspect
import re
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from ..gpu.evaluator import read_reply
from ..types import CAP, ERROR, FAIL, PASS
from .draw import TaskItem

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
    machine_cause: str | None = None


def final_answer(reply: dict[str, Any]) -> tuple[str, bool, int]:
    """Parse an OpenAI chat-completions response matching ``gpu_worker.final_answer``.

    Reuses ``sn120_v2.gpu.evaluator.read_reply`` directly for normal completions.
    For reasoning-only completions (where ``message.content`` is ``None`` or empty
    and the Qwen4 reasoning parser placed output in ``reasoning_content``/``reasoning``):
    - ``finish_reason == "stop"`` -> returns ``("", False, tokens)`` (empty answer, NOT an error).
    - ``finish_reason == "length"`` -> returns ``("", True, tokens)`` (capped -> ``C``).
    """
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("reply missing choices")
    choice = choices[0]
    msg = choice.get("message") or {}
    reason = choice.get("finish_reason")
    if reason not in ("stop", "length"):
        raise ValueError(f"unexpected finish_reason: {reason!r}")

    usage = reply.get("usage")
    tokens = int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0

    content = msg.get("content")
    if isinstance(content, str) and content != "":
        text, cap_hit = read_reply(reply)
        return text, cap_hit, tokens

    # Content is None or empty string (e.g. reasoning-only completion).
    # Per gpu_worker.final_answer: reasoning-only stop => empty answer, not error.
    return "", (reason == "length"), tokens


class GraderBackend(Protocol):
    @property
    def version(self) -> str: ...

    def grade(self, task: TaskItem, text: str, cap_hit: bool) -> GradeResult: ...


def _is_timeout_grade(grade_obj: Any) -> bool:
    if str(getattr(grade_obj, "code", "")) != ERROR:
        return False
    cause = getattr(grade_obj, "machine_cause", None)
    rule = str(getattr(grade_obj, "rule", "")).lower()
    return cause == "time-limit" or "timeout" in rule


class MathGraderBackend:
    """Live main-thread grader wrapping ``sn120_v2.envs.math_grader.grade``.

    Ports ``gpu_worker.grade_answer`` timeout retry: when an initial grade returns
    ``E`` due to a parse/verify timeout, retries with longer parse/verify timeouts.
    """

    def __init__(
        self,
        *,
        require_main_thread: bool = True,
        retry_parse_timeout_s: int = 30,
        retry_verify_timeout_s: int = 30,
        grader_mod: Any = None,
    ) -> None:
        if grader_mod is None:
            from ..envs import math_grader  # lazy import so CPU tests need no math-verify

            grader_mod = math_grader
        self._mod = grader_mod
        self._require_main_thread = require_main_thread
        self._retry_parse_timeout_s = retry_parse_timeout_s
        self._retry_verify_timeout_s = retry_verify_timeout_s

    @property
    def version(self) -> str:
        return str(getattr(self._mod, "GRADER_VERSION", "math-verify"))

    def _call_grade_with_longer_timeout(self, target: Any, text: str, cap_hit: bool) -> Any:
        grade_fn = self._mod.grade
        try:
            params = inspect.signature(grade_fn).parameters
        except (TypeError, ValueError):
            params = {}

        kwargs: dict[str, Any] = {}
        if "parse_timeout" in params:
            kwargs["parse_timeout"] = self._retry_parse_timeout_s
        if "verify_timeout" in params:
            kwargs["verify_timeout"] = self._retry_verify_timeout_s
        if kwargs:
            return grade_fn(target, text, cap_hit, **kwargs)

        # Fallback: temporarily raise module-level timeout constants if present (e.g. PARSE_TIMEOUT / VERIFY_TIMEOUT)
        saved: dict[str, Any] = {}
        for attr, val in (
            ("PARSE_TIMEOUT", self._retry_parse_timeout_s),
            ("VERIFY_TIMEOUT", self._retry_verify_timeout_s),
            ("TIMEOUT_SECONDS", self._retry_verify_timeout_s),
        ):
            if hasattr(self._mod, attr):
                saved[attr] = getattr(self._mod, attr)
                setattr(self._mod, attr, val)
        try:
            return grade_fn(target, text, cap_hit)
        finally:
            for attr, orig in saved.items():
                setattr(self._mod, attr, orig)

    def grade(self, task: TaskItem, text: str, cap_hit: bool) -> GradeResult:
        if self._require_main_thread and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("MathGraderBackend.grade must run on the main thread (signal.alarm)")
        if cap_hit:
            return GradeResult(code=CAP, reward=0.0, cap_hit=True, rule="capped", grader_version=self.version)
        target = task.raw_task if task.raw_task is not None else task
        g = self._mod.grade(target, text, cap_hit)
        if _is_timeout_grade(g):
            g = self._call_grade_with_longer_timeout(target, text, cap_hit)
        code = str(g.code)
        reward = 1.0 if code == PASS else 0.0
        return GradeResult(
            code=code,
            reward=reward,
            cap_hit=bool(getattr(g, "cap_hit", cap_hit)),
            answer=getattr(g, "answer", None),
            rule=str(getattr(g, "rule", "")),
            grader_version=self.version,
            machine_cause=getattr(g, "machine_cause", None),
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
