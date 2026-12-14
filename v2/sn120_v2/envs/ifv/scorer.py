"""IfScorer: the EnvScorer for if_verify_v1. Same contract as envs.math_grader.GradePool.grade_many:
grade_many([(task, output, capped)]) -> [Grade] in job order, Grade(code, reward, cap_hit, answer, rule, machine_cause).

* C : output hit the token cap (never graded), as math.
* F : no final answer after </think>, empty, over MAX_FINAL_CHARS, or any constraint of the spec fails.
* P : every constraint passes.
* E : the task spec is malformed or a checker raised (stable: machine_cause None; never a pass).
All regexes are linear-time and the final answer is length-capped, so grading needs no worker pool or time limit.
"""
from __future__ import annotations
import threading
from typing import Sequence
from . import ENV_ID, VERSION
from .verifier import Grade, grade
from .task import IfTask


class IfScorer:
    env = ENV_ID
    version = VERSION

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def grade_many(self, jobs: Sequence[tuple[IfTask, str, bool]]) -> list[Grade]:
        with self._lock:
            return [grade(task, output, capped) for task, output, capped in jobs]

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass
