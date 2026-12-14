"""Env registry (AFF-71 SWE): one place that maps a pool row's ``env`` to its task class, prompt bound and grader.

Absent SWE / IF rows, every function here returns exactly what the math-only code did, so math rounds replay unchanged.
"""
from __future__ import annotations
from typing import Any
from .math_pool import Task

SWE_ENV = "swe_patch_v1"
IF_ENV = "if_verify_v1"  # AFF-138: verifiable instruction following (envs/ifv)
MAX_PROBLEM_CHARS_BY_ENV = {SWE_ENV: 90_000}  # math keeps reserve.MAX_PROBLEM_CHARS (16,384)


def make_task(task_id: str, env: str, problem: str, answer: str) -> Any:
    if env == SWE_ENV:
        from .swe.scorer import SweTask
        return SweTask(task_id, env, problem, answer)
    if env == IF_ENV:
        from .ifv.task import IfTask
        return IfTask(task_id, env, problem, answer)
    return Task(task_id, env, problem, answer)


def max_problem_chars(env: str, default: int) -> int:
    return MAX_PROBLEM_CHARS_BY_ENV.get(env, default)
