"""Reply parsing, multi-env grading routing (math / swe_patch_v1 / if_verify_v1),
and signal-safe process-pool grading.

Fixes live pod findings:
1. Routes ``swe_patch_v1`` (``swe:*``) tasks to ``SweScorer`` (refs
   ``/root/liq/swe/swe_grade_refs_v1.jsonl.gz``, relay ``SN120_SWE_RELAY``) and
   ``if_verify_v1`` (``if:*``) tasks to ``IfScorer`` so non-math tasks never
   crash ``math_grader``.
2. Supports ``ProcessPoolGrader`` (spawned worker processes, each running on its
   own main thread so ``math_grader``'s ``signal.alarm`` is 100% safe) to
   eliminate the 532s single-thread grading bottleneck at M=512.
"""

from __future__ import annotations

import inspect
import multiprocessing
import os
import re
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..gpu.evaluator import read_reply
from ..types import CAP, ERROR, FAIL, PASS
from .draw import TaskItem

BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
DEFAULT_SWE_REFS = "/root/liq/swe/swe_grade_refs_v1.jsonl.gz"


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


def _normalize_external_grade(g: Any, *, cap_hit: bool, version: str) -> GradeResult:
    """Normalize a Grade object or dict/tuple returned by Math/Swe/If scorers."""
    if isinstance(g, GradeResult):
        return g
    if isinstance(g, dict):
        code = str(g.get("code") or (PASS if g.get("passed") or float(g.get("reward", 0.0)) > 0 else FAIL))
        reward = 1.0 if code == PASS else 0.0
        return GradeResult(
            code=code,
            reward=reward,
            cap_hit=bool(g.get("cap_hit", cap_hit)),
            answer=g.get("answer"),
            rule=str(g.get("rule") or g.get("reason") or ""),
            grader_version=version,
            machine_cause=g.get("machine_cause"),
        )
    if hasattr(g, "code"):
        code = str(g.code)
        return GradeResult(
            code=code,
            reward=1.0 if code == PASS else 0.0,
            cap_hit=bool(getattr(g, "cap_hit", cap_hit)),
            answer=getattr(g, "answer", None),
            rule=str(getattr(g, "rule", "")),
            grader_version=version,
            machine_cause=getattr(g, "machine_cause", None),
        )
    if isinstance(g, bool):
        return GradeResult(
            code=PASS if g else FAIL,
            reward=1.0 if g else 0.0,
            cap_hit=cap_hit,
            rule="bool",
            grader_version=version,
        )
    raise TypeError(f"unsupported grade return type: {type(g).__name__}")


def _load_swe_scorer(refs_path: str, relay_url: str | None) -> Any:
    """Lazy-load live pod ``SweScorer`` with refs path and ``SN120_SWE_RELAY``."""
    relay = relay_url if relay_url is not None else os.environ.get("SN120_SWE_RELAY", "")
    cls = None
    for mod_name in (
        "sn120_v2.envs.swe.scorer",
        "sn120_v2.envs.swe_scorer",
        "sn120_v2.envs.swe",
        "sn120_v2.swe_scorer",
        "sn120_v2.swe",
    ):
        try:
            mod = __import__(mod_name, fromlist=["SweScorer"])
            cls = getattr(mod, "SweScorer", None)
            if cls is not None:
                break
        except ImportError:
            continue
    if cls is None:
        raise ImportError("SweScorer not found in sn120_v2.envs")
    sig = inspect.signature(cls)
    kwargs: dict[str, Any] = {}
    if "refs_path" in sig.parameters:
        kwargs["refs_path"] = str(refs_path)
    elif "refs" in sig.parameters:
        kwargs["refs"] = str(refs_path)
    if "relay" in sig.parameters and relay:
        kwargs["relay"] = relay
    elif "relay_url" in sig.parameters and relay:
        kwargs["relay_url"] = relay
    if kwargs:
        return cls(**kwargs)
    return cls(Path(refs_path), relay) if relay else cls(Path(refs_path))


def _load_if_scorer() -> Any:
    """Lazy-load live pod ``IfScorer``."""
    cls = None
    for mod_name in (
        "sn120_v2.envs.ifv.scorer",
        "sn120_v2.envs.if_scorer",
        "sn120_v2.envs.if_verify",
        "sn120_v2.if_scorer",
    ):
        try:
            mod = __import__(mod_name, fromlist=["IfScorer"])
            cls = getattr(mod, "IfScorer", None)
            if cls is not None:
                break
        except ImportError:
            continue
    if cls is None:
        raise ImportError("IfScorer not found in sn120_v2.envs")
    return cls()


def _invoke_scorer(scorer: Any, task: TaskItem, text: str, cap_hit: bool) -> Any:
    target = task.raw_task if task.raw_task is not None else task
    if hasattr(scorer, "grade_many"):
        return scorer.grade_many([(target, text, cap_hit)])[0]
    if hasattr(scorer, "grade"):
        return scorer.grade(target, text, cap_hit)
    if hasattr(scorer, "score"):
        return scorer.score(target, text, cap_hit)
    if callable(scorer):
        return scorer(target, text, cap_hit)
    raise TypeError(f"scorer {type(scorer).__name__} has no grade/score method")


class MathGraderBackend:
    """Live multi-env main-thread grader: routes ``swe_patch_v1`` -> ``SweScorer``,
    ``if_verify_v1`` -> ``IfScorer``, and math tasks -> ``math_grader.grade``
    with timeout retry.
    """

    def __init__(
        self,
        *,
        require_main_thread: bool = True,
        retry_parse_timeout_s: int = 30,
        retry_verify_timeout_s: int = 30,
        swe_refs_path: str = DEFAULT_SWE_REFS,
        swe_relay_url: str | None = None,
        grader_mod: Any = None,
        swe_scorer: Any = None,
        if_scorer: Any = None,
    ) -> None:
        if grader_mod is None:
            from ..envs import math_grader  # lazy import so CPU tests need no math-verify

            grader_mod = math_grader
        self._mod = grader_mod
        self._require_main_thread = require_main_thread
        self._retry_parse_timeout_s = retry_parse_timeout_s
        self._retry_verify_timeout_s = retry_verify_timeout_s
        self._swe_refs_path = swe_refs_path
        self._swe_relay_url = swe_relay_url
        self._swe_scorer = swe_scorer
        self._if_scorer = if_scorer

    @property
    def version(self) -> str:
        return str(getattr(self._mod, "GRADER_VERSION", "math-verify"))

    def _get_swe_scorer(self) -> Any:
        if self._swe_scorer is None:
            self._swe_scorer = _load_swe_scorer(self._swe_refs_path, self._swe_relay_url)
        return self._swe_scorer

    def _get_if_scorer(self) -> Any:
        if self._if_scorer is None:
            self._if_scorer = _load_if_scorer()
        return self._if_scorer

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
        if cap_hit:
            return GradeResult(code=CAP, reward=0.0, cap_hit=True, rule="capped", grader_version=self.version)

        env_id = task.resolved_env_id()
        if env_id == "swe_patch_v1":
            scorer = self._get_swe_scorer()
            raw = _invoke_scorer(scorer, task, text, cap_hit)
            return _normalize_external_grade(raw, cap_hit=cap_hit, version=f"swe_patch_v1+{self.version}")
        if env_id == "if_verify_v1":
            scorer = self._get_if_scorer()
            raw = _invoke_scorer(scorer, task, text, cap_hit)
            return _normalize_external_grade(raw, cap_hit=cap_hit, version=f"if_verify_v1+{self.version}")

        if self._require_main_thread and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("MathGraderBackend.grade must run on the main thread (signal.alarm)")
        target = task.raw_task if task.raw_task is not None else task
        g = self._mod.grade(target, text, cap_hit)
        if _is_timeout_grade(g):
            g = self._call_grade_with_longer_timeout(target, text, cap_hit)
        return _normalize_external_grade(g, cap_hit=cap_hit, version=self.version)


# ---- Signal-safe multiprocessing pool grader ----

_WORKER_GRADER: MathGraderBackend | None = None


def _init_grade_worker(swe_refs_path: str, swe_relay_url: str | None) -> None:
    global _WORKER_GRADER  # noqa: PLW0603
    _WORKER_GRADER = MathGraderBackend(
        require_main_thread=True,
        swe_refs_path=swe_refs_path,
        swe_relay_url=swe_relay_url,
    )


def _worker_grade_one(task: TaskItem, text: str, cap_hit: bool) -> GradeResult:
    assert _WORKER_GRADER is not None
    return _WORKER_GRADER.grade(task, text, cap_hit)


class ProcessPoolGrader:
    """Async process-pool grader using spawned worker processes.

    Each worker process executes ``MathGraderBackend.grade`` on its OWN main
    thread, preserving ``signal.alarm`` safety while parallelizing CPU grading
    across ``max_workers`` cores and overlapping grading with GPU decode.
    """

    def __init__(
        self,
        *,
        max_workers: int = 8,
        swe_refs_path: str = DEFAULT_SWE_REFS,
        swe_relay_url: str | None = None,
    ) -> None:
        self._max_workers = max(1, max_workers)
        self._swe_refs_path = swe_refs_path
        self._swe_relay_url = swe_relay_url
        self._version = "process-pool-multi-env"
        try:
            from ..envs import math_grader

            self._version = str(getattr(math_grader, "GRADER_VERSION", self._version))
        except ImportError:
            pass
        ctx = multiprocessing.get_context("spawn")
        self._pool = ProcessPoolExecutor(
            max_workers=self._max_workers,
            mp_context=ctx,
            initializer=_init_grade_worker,
            initargs=(self._swe_refs_path, self._swe_relay_url),
        )

    @property
    def version(self) -> str:
        return self._version

    def submit(self, task: TaskItem, text: str, cap_hit: bool) -> Future[GradeResult]:
        if cap_hit:
            fut: Future[GradeResult] = Future()
            fut.set_result(GradeResult(code=CAP, reward=0.0, cap_hit=True, rule="capped", grader_version=self._version))
            return fut
        return self._pool.submit(_worker_grade_one, task, text, cap_hit)

    def grade(self, task: TaskItem, text: str, cap_hit: bool) -> GradeResult:
        return self.submit(task, text, cap_hit).result()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)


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
