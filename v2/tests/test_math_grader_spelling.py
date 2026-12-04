"""E8 to E13: the same answer written another way (spaces, percent, thousands commas, ``y =``, decimal rounding, a decimal rounded from an exact key).

Every case uses invented inputs. Each ``accepts`` row also has a ``rejects`` row next to it, so the rule cannot grow
into "any answer near the reference".
"""

from __future__ import annotations

import pytest

math_grader = pytest.importorskip("sn120_v2.envs.math_grader", reason="install the envs extra: uv pip install -e '.[dev,envs]'")
THINK = "<think>\nwork\n</think>\n\n"


def grade(gold: str, answer: str, problem: str = "Find the value.") -> str:
    return math_grader.grade_answer(gold, problem, f"{THINK}\\boxed{{{answer}}}", False).code


ACCEPTS = [
    ("a - b + c", "a + c - b"),  # math-verify 0.9.0 truncates the spaced form to ``a -``
    ("n-c", "n - c"),
    ("q < t", "t > q"),
    ("a(b+3)", "3a + ab"),
    ("10.7", "10.7\\%"),
    ("84\\%", "84"),
    ("1:400000", "1:400,000"),
    ("y(x)=C_1 x + C_2", "y = C_1 x + C_2"),
    ("177.3", "177.27"),
    ("15.66666667", "15.67"),
    ("0.4038", "0.40384"),
]
REJECTS = [
    ("a - b + c", "a + b - c"),
    ("10.7", "10.8\\%"),
    ("1:400000", "1:40,000"),
    ("y = x + 1", "y = x + 2"),
    ("4756.10", "4756.06"),  # two decimals on both sides, 0.04 apart
    ("0.5833", "0.6"),
    ("2023", "2024"),  # integers never match by rounding
    ("5", "5.3"),
    ("1,2", "1,3"),
]


@pytest.mark.parametrize("gold,answer", ACCEPTS)
def test_the_same_answer_in_another_spelling_passes(gold, answer):
    assert grade(gold, answer) == "P"


@pytest.mark.parametrize("gold,answer", REJECTS)
def test_a_different_answer_still_fails(gold, answer):
    assert grade(gold, answer) == "F"


def test_reordered_lists_are_still_order_sensitive():
    assert grade("6,-4,-6", "-6, -4, 6") == "F"


def test_rules_only_add_passes_after_e1_to_e7():
    assert math_grader._equal_rule("x+1", "\\boxed{1+x}", "q") == ""
    assert math_grader._equal_rule("a - b", "\\boxed{a-b}", "q") == ""
    assert math_grader._equal_rule("a - b + c", "\\boxed{a + c - b}", "q") == "E8"


@pytest.mark.parametrize("gold,answer", [("t \\le -2.5", "t \\geq -2.5"), ("y \\leq -2.5", "y > -2.5"), ("x = 3.5", "x = 4.5"), ("x < 2.5", "x < 2.51")])
def test_a_prefix_that_is_not_an_equation_is_never_dropped(gold, answer):
    assert grade(gold, answer) == "F"


# ---- E13: a decimal that is the exact key correctly rounded at the precision it states ----

EXACT_KEY = "\\left(\\frac{5}{6}\\right)^{10}"  # 0.16150558288...
E13_ACCEPTS = [
    (EXACT_KEY, "0.1615"),
    (EXACT_KEY, "0.16151"),
    (EXACT_KEY, "x \\approx 0.1615"),
    ("2\\sqrt{3}", "3.464"),
    ("\\frac{\\pi}{4}", "0.7854"),
    ("-\\frac{2}{7}", "-0.2857"),
    ("\\frac{1}{3}", "0.333"),
    ("\\frac{5}{16}", "0.313"),  # an exact tie may go up or to even
    ("\\frac{5}{16}", "0.312"),
]
E13_REJECTS = [
    (EXACT_KEY, "0.16"),  # 2 significant figures: too coarse to be the answer
    (EXACT_KEY, "0.161505"),  # wrong in the 6th place: truncated, not rounded
    (EXACT_KEY, "0.1616"),
    (EXACT_KEY, "0.1614"),
    ("2\\sqrt{3}", "3.465"),
    ("-\\frac{2}{7}", "-0.2858"),
    ("\\frac{1}{3}", "0.334"),
    ("\\frac{1}{3}", "0.33"),
    ("\\frac{1}{6}", "16.67\\%"),  # units are never dropped here
    ("x+1", "0.5"),  # a key with a variable has no exact value
    ("5", "5.1"),
    ("\\frac{1}{3}", "0.3333\\ldots"),
]


@pytest.mark.parametrize("gold,answer", E13_ACCEPTS)
def test_a_correctly_rounded_decimal_of_an_exact_key_passes(gold, answer):
    assert grade(gold, answer) == "P"
    assert math_grader._equal_rule(gold, f"\\boxed{{{answer}}}", "q") in {"", "E13"}


@pytest.mark.parametrize("gold,answer", E13_REJECTS)
def test_a_decimal_that_is_not_the_rounded_key_fails(gold, answer):
    assert grade(gold, answer) == "F"


def test_the_rounding_rule_never_applies_to_a_decimal_key():
    assert math_grader._exact_value("0.1615") is None  # decimal keys stay with E12
    assert math_grader._exact_value("x+1") is None
    assert math_grader._exact_value("30^\\circ") is None
