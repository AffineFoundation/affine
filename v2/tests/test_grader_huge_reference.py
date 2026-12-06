"""A huge closed-form reference must never kill a grader worker (E13 used to raise decimal.InvalidOperation)."""

from __future__ import annotations

import pytest

from sn120_v2.envs import math_grader as mg
from sn120_v2.envs.math_grader import GRADER_EXCEPTION, GradePool, Task, _correctly_rounded, grade_answer
from sn120_v2.types import ERROR, FAIL, PASS

HUGE = r"2^{250}"  # 1.8e75: 76 integer digits, more than the decimal context holds with any decimal places
PROBLEM = "Compute the number."


@pytest.mark.parametrize("answer", ["0.1615", "123.4567", "1.0", "-5.25", "1809251394333065553493296640760748560207343510400633813116524750123642650624.0"])
def test_huge_reference_never_raises(answer):
    assert _correctly_rounded(HUGE, answer) is False


def test_huge_reference_grades_as_wrong_not_a_crash():
    grade = grade_answer(HUGE, PROBLEM, "so \\boxed{0.1615}", False)
    assert grade.code == FAIL and grade.reward == 0.0


def test_normal_references_unchanged():
    assert _correctly_rounded(r"(5/6)^{10}", "0.1615") is True
    assert _correctly_rounded(r"(5/6)^{10}", "0.16151") is True
    assert _correctly_rounded(r"(5/6)^{10}", "0.16") is False
    assert _correctly_rounded(r"(5/6)^{10}", "0.161505") is False
    assert _correctly_rounded(r"\frac{1}{3}", "0.3333") is True


def test_same_answer_same_grade_for_every_model():
    assert [grade_answer(HUGE, PROBLEM, "\\boxed{0.5}", False) for _ in range(3)] == [grade_answer(HUGE, PROBLEM, "\\boxed{0.5}", False)] * 3


def explode(task, output, capped):
    if "BOOM" in output:
        raise RuntimeError("boom")
    return mg.grade(task, output, capped)


def test_worker_survives_an_item_that_raises():
    task = Task("t:1", "affine_math", PROBLEM, "7")
    pool = GradePool(workers=1, timeout_s=60.0, job=explode)
    try:
        grades = pool.grade_many([(task, "BOOM", False), (task, "\\boxed{7}", False), (task, "BOOM", False), (task, "\\boxed{8}", False)])
    finally:
        pool.close()
    assert [g.code for g in grades] == [ERROR, PASS, ERROR, FAIL]
    assert grades[0].machine_cause == GRADER_EXCEPTION
    assert grades[0].machine_cause != mg.WORKER_DIED  # not a box fault: it is never retried into an InfraError
