"""The official math grader: math-verify 0.9.0 first, then the lenient rules.

One function, ``grade``, decides every rollout: the head M, every LoRA, and
every row of a miner batch. It knows nothing about which model wrote the text.

The decision has four steps, in this order:

1. A capped output (no end of sequence before the token cap) is never graded: code ``C``.
2. The strict format rule looks for the final answer: exactly one ``<think>...</think>`` block first, then
   exactly one balanced, non-empty ``\\boxed{}`` with nothing after it.
3. math-verify compares the boxed answer with the reference. If math-verify itself fails (it cannot parse the
   reference, or it raises an error or times out), the result is code ``E``: not passed, never a pass by retry.
4. If the answer is not yet correct, the lenient rules try again: P1 and P2 find a box that the strict format
   rule refused, and E1 to E13 accept common other ways to write the same answer.

``GradePool`` runs ``grade`` in worker processes with a hard time limit, so a
hung grade can never stall a round and is never counted as a pass.
"""

from __future__ import annotations

import multiprocessing
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, localcontext
from functools import lru_cache
from importlib import metadata
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Callable, Mapping, Sequence

import sympy
from latex2sympy2_extended import latex2sympy
from math_verify import parse, verify
from math_verify.errors import TimeoutException

from ..canonical import digest, sha256_hex
from ..errors import InfraError
from ..types import CAP, ERROR, FAIL, PASS
from .math_pool import ENV_ID, POOL_SHA256, Task

GRADER_VERSION = "math-verify-0.9.0+lenient-v3"
# The exact packages the grader needs. Another version can change a verdict, so it is refused.
PINNED = {
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "sympy": "1.14.0",
    "antlr4-python3-runtime": "4.13.2",
    "mpmath": "1.3.0",
}

BOX = "\\boxed{"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
# Control tokens of the head tokenizer. One of them inside an output means the strict format rule finds no answer.
CONTROL_TOKENS = (
    "<|endoftext|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
    "<|video_pad|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
)  # fmt: skip
MATH_OPENER = {"\\]": "\\[", "\\)": "\\(", "$$": "$$", "$": "$"}  # closing math wrapper -> its opener
# The values of ``Grade.machine_cause``. They are part of the API: do not rename them.
TIME_LIMIT = "time-limit"
WORKER_DIED = "worker-died"
GRADER_EXCEPTION = "grader-exception"


@dataclass(frozen=True, slots=True)
class Grade:
    """The grade of one output.

    ``code`` is an outcome code of ``sn120_v2.types``: ``P`` pass, ``F`` fail,
    ``C`` capped, ``E`` the grader could not decide. ``reward`` is 1.0 for
    ``P`` and 0.0 for every other code. ``answer`` is the ``\\boxed{...}``
    text that was graded, or ``None``. ``rule`` says what decided:

    * ``P``: ``live`` (strict format and math-verify) or the lenient rules used, for example ``P2+E1``.
    * ``F``: ``wrong`` (strict format, wrong answer) or ``unresolved:<why>`` (no answer in the strict format).
    * ``C``: ``capped``.
    * ``E``: ``reference-unparseable``, ``grader-error``, ``grader-timeout``, ``grade-timeout``, ``grade-worker-died`` or ``grader-exception``.

    ``rule`` is text for logs. Do not branch on it. To tell the two kinds of
    ``E`` apart, read ``machine_cause``:

    * ``None``: the grade is stable. The same input gives the same grade on every machine. Every ``P``, ``F`` and
      ``C`` is stable. A stable ``E`` means the reference cannot be parsed, or math-verify raised an error.
    * ``TIME_LIMIT`` (``"time-limit"``): a time limit expired, math-verify's own limit or ``GradePool.timeout_s``.
    * ``WORKER_DIED`` (``"worker-died"``): the ``GradePool`` worker process died during the job.

    A grade with a ``machine_cause`` always has code ``E``. It can differ on another machine or at another time.
    """

    code: str
    reward: float
    cap_hit: bool
    answer: str | None
    rule: str
    machine_cause: str | None = None


def _fail(code: str, rule: str, answer: str | None = None, machine_cause: str | None = None) -> Grade:
    return Grade(code, 0.0, code == CAP, answer, rule, machine_cause)


def check_runtime() -> None:
    """Raise ``InfraError`` unless the installed grader packages are exactly the pinned versions.

    A wrong version is a failure of this box, not of a miner and not of the network.
    """
    for name, version in PINNED.items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = "not installed"
        if found != version:
            raise InfraError(f"math grader needs {name}=={version}, this box has {found}")


@lru_cache(maxsize=1)
def _runtime_checked() -> bool:
    check_runtime()
    return True


def env_pin(pool_sha256: str = POOL_SHA256) -> str:
    """The value for ``Params.env_pin``: one sha256 over the pool, the grader code and the grader packages."""
    source = sha256_hex(Path(__file__).read_bytes())
    return digest(
        {"env": ENV_ID, "pool_sha256": pool_sha256, "grader": GRADER_VERSION, "grader_source_sha256": source, "packages": PINNED}
    )


# ---- step 2: where is the final answer ----


def _box_end(text: str, start: int) -> int | None:
    """Index of the brace that closes a box whose content starts at ``start``."""
    depth = 1
    for position in range(start, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return position
    return None


def _strict_box(output: str) -> tuple[str | None, str]:
    """The boxed answer under the strict format rule, and ``ok`` or the reason there is none."""
    if output.count(THINK_OPEN) != 1 or output.count(THINK_CLOSE) != 1:
        return None, "think"
    before, _, rest = output.partition(THINK_OPEN)
    if before.strip() or THINK_CLOSE not in rest:
        return None, "think"
    final = rest.partition(THINK_CLOSE)[2].strip()
    if final.count(BOX) != 1:
        return None, "n_boxed"
    begin = final.index(BOX)
    end = _box_end(final, begin + len(BOX))
    if end is None or not final[begin + len(BOX) : end].strip():
        return None, "unclosed"
    tail, prefix = final[end + 1 :].strip(), final[:begin].rstrip()
    if tail:
        if tail not in MATH_OPENER or not prefix.endswith(MATH_OPENER[tail]):
            return None, "tail"
    elif prefix.endswith(("\\[", "\\(", "$")):
        return None, "prefix"
    return final[begin : end + 1], "ok"


def _lenient_box(output: str, reason: str) -> tuple[str | None, str]:
    """A box the strict format rule refused for ``reason``, and the rule that found it (``P1`` or ``P2``)."""
    last_part = output.split(THINK_CLOSE)[-1]
    if reason == "prefix":  # P1: the single box follows a "$" that closes earlier math
        final = last_part.strip()
        begin = final.index(BOX)
        prefix = final[:begin]
        open_dollar = re.sub(r"\\\$", "", prefix).count("$") % 2 == 1
        if not open_dollar and not prefix.rstrip().endswith(("\\[", "\\(")):
            return final[begin : _box_end(final, begin + len(BOX)) + 1], "P1"
    if reason in ("tail", "n_boxed", "think", "prefix"):  # P2: the last complete box after the last </think>
        begin = last_part.rfind(BOX)
        if begin >= 0:
            end = _box_end(last_part, begin + len(BOX))
            if end is not None and last_part[begin + len(BOX) : end].strip():
                return last_part[begin : end + 1], "P2"
    return None, ""


# ---- step 3: math-verify ----


@lru_cache(maxsize=4096)
def _reference_parses(gold: str) -> bool:
    try:
        return bool(parse(BOX + gold + "}", raise_on_error=True))
    except Exception:
        return False


@lru_cache(maxsize=4096)
def _same(gold: str, box: str) -> bool | None:
    """math-verify on a reference and a boxed answer. ``None`` means math-verify raised an error."""
    try:
        reference = parse(BOX + gold + "}", raise_on_error=True)
        answer = parse(box, raise_on_error=True)
        return bool(reference) and bool(verify(reference, answer, raise_on_error=True))
    except Exception:
        return None


# ---- step 4: other ways to write the same answer ----

_TEXT_WRAPPER = re.compile(r"\\(?:text|textbf|mathrm|mbox)\s*\{([^{}]*)\}")
_LETTER_LIST = re.compile(r"^\(?([A-Z])\)?(\s*,\s*\(?([A-Z])\)?)*$")
_ORDERED_CHOICE_LIST = re.compile(r"^\(?[A-Z]\)?(?:\s*(?:,|\s)\s*\(?[A-Z]\)?)*$")
_OPTION_BOLD = re.compile(r"\\textbf\{\(([A-E])\)\}\\?\s*(.*?)(?=\\qquad|\\textbf\{\([A-E]\)\}|\$\s*$|$)", re.S)
_OPTION_TEXT = re.compile(r"\\text\s*([A-E])\.\s*(?:\\ )*\s*(.*?)(?=\\qquad|\\text\s*[A-E]\.|\$\$|$)", re.S)
_OPTION_LABEL = re.compile(r"^\s*\\?(?:text|textbf)?\{?\(?([A-E])\)?\}?\s*(\\\s)?\s*")
_COLUMN = re.compile(r"\\begin\{[pb]matrix\}(.*?)\\end\{[pb]matrix\}", re.S)
_NUMBER = r"(-?[\w\\{}.]+)"
_BOUND = {
    "<": "(-\\infty,{})", "\\le": "(-\\infty,{}]", "\\leq": "(-\\infty,{}]",
    ">": "({},\\infty)", "\\ge": "[{},\\infty)", "\\geq": "[{},\\infty)",
}  # fmt: skip


def _plain(latex: str) -> str:
    """E1: drop text wrappers and thousands separators, and write every fraction as ``\\frac``."""
    latex = _TEXT_WRAPPER.sub(r"\1", latex)
    for _ in range(2):  # 1,000,000 needs two passes
        latex = re.sub(r"(\d),\\!(\d{3})", r"\1\2", latex)
        latex = re.sub(r"(\d)\{,\}(\d{3})", r"\1\2", latex)
    return latex.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").strip()


def _letters(latex: str) -> frozenset[str] | None:
    """E2: the set of choice letters, when the text is only a list of letters such as ``(A), (C)``."""
    text = _plain(latex).replace("\\ ", " ").strip().strip("$")
    return frozenset(re.findall(r"[A-Z]", text)) if _LETTER_LIST.match(text.replace(" ", "")) else None


def _choice_letters(text: str) -> frozenset[str] | None:
    """Comma or whitespace separated choice letters, for the order guard only."""
    letters = re.findall(r"[A-Z]", text)
    return frozenset(letters) if len(letters) >= 2 and _ORDERED_CHOICE_LIST.fullmatch(text) else None


def _options(problem: str) -> dict[str, str]:
    """E3: the multiple-choice options of a problem, by letter."""
    options = {match[1]: match[2].strip().rstrip("$").strip() for match in _OPTION_BOLD.finditer(problem)}
    return options or {match[1]: match[2].strip() for match in _OPTION_TEXT.finditer(problem)}


def _columns_as_tuples(latex: str) -> str:
    """E4: write each one-column matrix as a tuple."""

    def as_tuple(match: re.Match[str]) -> str:
        rows = [row.strip() for row in match[1].split("\\\\")]
        return match[0] if any("&" in row for row in rows) else "(" + ", ".join(rows) + ")"

    return _COLUMN.sub(as_tuple, latex)


def _interval(latex: str) -> str | None:
    """E5: write a one-variable inequality as an interval."""
    text = _plain(latex).replace(" ", "")
    if match := re.fullmatch(r"[a-z](?:\\neq|\\ne)" + _NUMBER, text):
        return f"(-\\infty,{match[1]})\\cup({match[1]},\\infty)"
    if match := re.fullmatch(_NUMBER + "<[a-z]<" + _NUMBER, text):
        return f"({match[1]},{match[2]})"
    # The order of the alternatives matters: v1 tries "\le" before "\leq", and the grades must stay equal to v1.
    if match := re.fullmatch(r"[a-z](<|>|\\le|\\ge|\\leq|\\geq)" + _NUMBER, text):
        return _BOUND[match[1]].format(match[2])
    return None


def _scalar_matrix(answer: str, gold: str) -> str | None:
    """E6: write ``k I`` as the diagonal matrix of the same size as the reference."""
    scalar = re.fullmatch(r"(-?\d+)\s*\\?(?:mathbf\{I\}|I)", _plain(answer).replace(" ", ""))
    matrix = re.fullmatch(r"\\begin\{pmatrix\}(.*)\\end\{pmatrix\}", gold.strip(), re.S)
    if not (scalar and matrix):
        return None
    size = len(matrix[1].split("\\\\"))
    rows = [" & ".join(scalar[1] if row == column else "0" for column in range(size)) for row in range(size)]
    return "\\begin{pmatrix} " + " \\\\ ".join(rows) + " \\end{pmatrix}"


def _complex_equal(answer: str, gold: str) -> bool:
    """E7: equal as complex numbers, with ``i`` read as the imaginary unit."""
    try:
        unit = sympy.Symbol("i")
        left = latex2sympy(_plain(answer)).subs(unit, sympy.I)
        right = latex2sympy(_plain(gold)).subs(unit, sympy.I)
        return sympy.simplify(sympy.expand(left - right)) == 0
    except Exception:
        return False


def _plain_answer(latex: str) -> str:
    """Normalize simple answer text without dropping escaped set braces."""
    text = _plain(latex).replace("\\ ", " ").strip().strip("$").strip()
    return re.sub(r"\s+(?:and|or)\s+", ", ", text, flags=re.I)


def _list_items(text: str) -> list[str] | None:
    """Items of a flat list, without confusing a command or an operator for a separator."""
    wrapped = re.fullmatch(r"(\\\{|\\lbrace|\[|\()(.*)(\\\}|\\rbrace|\]|\))", text, re.S)
    if wrapped:
        if (wrapped[1], wrapped[3]) not in (("\\{", "\\}"), ("\\lbrace", "\\rbrace"), ("[", "]"), ("(", ")")):
            return None
        text = wrapped[2].strip()
    elif re.search(r"[\\\[\]{}()]", text):
        return None
    if not text or re.search(r"\\[A-Za-z]+", text) or any(
        re.search(r"\d(?:,|\{,\}|,\\!)\d", item) for item in text.split(",")
    ):
        return None
    if "," in text:
        if re.fullmatch(r"\d(?:\d{0,2}(?:,|\{,\}|,\\!)\d{3})*\s*[A-Za-z]+", text):
            return None
        return [item.strip() for item in text.split(",")]
    return text.split() if re.search(r"\S\s+\S", text) and not re.search(r"[+\-*/^=<>]", text) else None


def _set_notation(text: str) -> bool:
    return bool(re.fullmatch(r"(?:\\\{|\\lbrace\s*\{?).*?(?:\\\}|\\rbrace)", text, re.S))


def _order_sensitive(gold: str, answer: str, problem: str) -> bool:
    """False only when an otherwise-equal answer rearranges ordered text or list items."""
    left, right = _plain_answer(gold), _plain_answer(answer)
    if _choice_letters(left) and _choice_letters(right):
        return _choice_letters(left) == _choice_letters(right)
    if re.fullmatch(r"[A-Za-z]{2,}", left):
        return left.lower() == right.lower()
    gold_items, answer_items = _list_items(left), _list_items(right)
    if gold_items is None or answer_items is None:
        return True
    if _set_notation(left) and _set_notation(right):
        return True
    if _unordered_equal(gold, answer, problem):
        return True
    if _set_notation(left) != _set_notation(right):
        return False
    return len(gold_items) == len(answer_items) and all(
        _same(BOX + expected + "}", BOX + actual + "}") for expected, actual in zip(gold_items, answer_items)
    )


def _unordered_equal(gold: str, answer: str, problem: str) -> bool:
    """A list may be permuted only when its problem explicitly asks for an unordered set."""
    if not re.search(
        r"\b(?:in any order|any order|unordered|as a set|the set of|a set of|up to order|"
        r"up to permutation|order does not matter|ignore order)\b", problem, re.I,
    ):
        return False
    left, right = _plain_answer(gold), _plain_answer(answer)
    if _list_items(left) is None or _list_items(right) is None:
        return False

    def as_set(text: str) -> str:
        match = re.fullmatch(r"(?:\\\{|\\lbrace|\[|\()(.*)(?:\\\}|\\rbrace|\]|\))", text, re.S)
        return (match[1] if match else text).replace(",", ";")

    return _same(BOX + as_set(left) + "}", BOX + as_set(right) + "}")


def _standalone_i(latex: str) -> bool:
    """E7: ``i`` is an imaginary unit only outside a larger letter or command token."""
    return bool(re.search(r"(?<![A-Za-z\\])i(?![A-Za-z])", _plain(latex)))


# ---- E8 to E12: same answer, different spelling (grader audit, 2026-12-02) ----

_OPERATOR_SPACE = re.compile(r"\s*([+\-*/=<>,()\[\]{}^_|:;])\s*")
_TRAILING_PERCENT = re.compile(r"\s*\\?%\s*$")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_LHS = re.compile(r"^\s*[A-Za-z]\w*(?:\([A-Za-z]\))?\s*=\s*(?=[^=]+$)")
_DECIMAL = re.compile(r"-?\d+\.(\d+)")


def _squash(latex: str) -> str:
    """E8: remove spaces around operators and brackets. math-verify 0.9.0 truncates ``a - b + c`` to ``a -``."""
    return re.sub(r"\s+", " ", _OPERATOR_SPACE.sub(r"\1", _plain(latex))).strip()


def _number_literal(latex: str) -> tuple[float, int | None] | None:
    """A plain number and its decimal places, after dropping ``$``, ``%``, degrees and a leading ``x =`` or ``x \approx``."""
    text = _plain(latex).replace("\\approx", "=").replace("\\$", "").replace("$", "")
    text = _TRAILING_PERCENT.sub("", re.sub(r"\^\s*\{?\\circ\}?", "", text))
    text = re.sub(r"^[A-Za-z\\{}()\s]*=\s*", "", text).replace(",", "").replace(" ", "").strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    match = _DECIMAL.fullmatch(text)
    return float(text), len(match[1]) if match else 0


def _rounded_equal(gold: str, answer: str) -> bool:
    """E12: two numbers that agree at the precision both write, and differ by at most 0.1%.

    Only for numbers with a decimal point on at least one side, so two different integers never match."""
    left, right = _number_literal(gold), _number_literal(answer)
    if left is None or right is None or (left[1] == 0 and right[1] == 0):
        return False
    places = min(places for _, places in (left, right) if places)
    scale = max(abs(left[0]), abs(right[0]), 1e-12)
    return abs(left[0] - right[0]) <= 0.5 * 10**-places + 1e-12 and abs(left[0] - right[0]) / scale <= 1e-3


_PLAIN_DECIMAL = re.compile(r"-?\d+\.\d+")
MIN_SIGNIFICANT = 3  # a decimal with fewer significant figures (0.16 for 0.1615...) is a guess, not the answer
EXACT_DIGITS = 60


@lru_cache(maxsize=4096)
def _exact_value(gold: str) -> Decimal | None:
    """The reference as a real number to 60 digits, when it is a closed form such as ``(5/6)^{10}``; else ``None``.

    A reference that is itself a decimal literal is not exact: E12 handles it."""
    if _number_literal(gold) is not None or re.search(r"%|circ", gold):
        return None
    try:
        parsed = parse(BOX + gold + "}", raise_on_error=True)
        value = parsed[0] if parsed else None
        if not isinstance(value, sympy.Expr) or value.free_symbols or value.is_real is not True:
            return None
        return Decimal(str(sympy.N(value, EXACT_DIGITS)))
    except Exception:
        return None


def _correctly_rounded(gold: str, answer: str) -> bool:
    """E13: a boxed decimal of at least 3 significant figures equal to the exact reference rounded at its own precision.

    ``0.1615`` and ``0.16151`` are right for ``(5/6)^{10}`` = 0.16150558...; ``0.16`` is too coarse and ``0.161505``
    is wrong in the 6th place. Only rounding to nearest counts (a tie may go either way); a truncated tail does not."""
    text = _plain(answer)
    if re.search(r"%|circ", text):
        return False
    text = re.sub(r"^\s*[A-Za-z]\w*\s*(?:=|\\approx)\s*", "", text.replace("\\$", "").replace("$", "")).replace(" ", "").strip()
    if not _PLAIN_DECIMAL.fullmatch(text):
        return False
    digits = text.lstrip("-").replace(".", "").lstrip("0")
    if len(digits) < MIN_SIGNIFICANT:
        return False
    exact = _exact_value(gold)
    if exact is None:
        return False
    places = len(text.split(".")[1])
    precision = EXACT_DIGITS + 10
    if exact.adjusted() + 1 + places > precision:
        return False  # quantize would need more digits than the context holds (a huge reference): no match, never a crash
    try:
        with localcontext() as context:
            context.prec = precision
            step = Decimal(1).scaleb(-places)
            return any(exact.quantize(step, rounding=mode) == Decimal(text) for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN))
    except ArithmeticError:  # InvalidOperation, Overflow: the reference and the answer cannot be compared
        return False


def _spelling_rule(gold: str, answer: str) -> str | None:
    """E8 to E13, tried after E1 to E7 so an answer that already passed keeps its rule."""
    squashed_gold, squashed_answer = _squash(gold), _squash(answer)
    if _same(squashed_gold, BOX + squashed_answer + "}"):
        return "E8"
    stripped = _TRAILING_PERCENT.sub("", _plain(answer))
    if _TRAILING_PERCENT.search(_plain(answer)) != _TRAILING_PERCENT.search(_plain(gold)):
        if _same(_squash(_TRAILING_PERCENT.sub("", _plain(gold))), BOX + _squash(stripped) + "}"):
            return "E9"
    if _THOUSANDS.search(answer) and not _THOUSANDS.search(gold):
        if _same(squashed_gold, BOX + _squash(_THOUSANDS.sub("", answer)) + "}"):
            return "E10"
    lhs_gold, lhs_answer = _LHS.sub("", squashed_gold), _LHS.sub("", squashed_answer)
    if (lhs_gold, lhs_answer) != (squashed_gold, squashed_answer) and _same(lhs_gold, BOX + lhs_answer + "}"):
        return "E11"
    if _rounded_equal(gold, answer):
        return "E12"
    if _correctly_rounded(gold, answer):
        return "E13"
    return None


def _equal_rule(gold: str, box: str, problem: str) -> str | None:
    """The rule under which ``box`` equals ``gold``: ``""`` for math-verify, ``E1`` to ``E13``, or ``None``."""
    if _unordered_equal(gold, box[len(BOX) : -1], problem):
        return "E1"
    if _same(gold, box):
        return ""
    answer = box[len(BOX) : -1]
    if _same(_plain(gold), BOX + _plain(answer) + "}"):
        return "E1"
    gold_letters, letters = _letters(gold), _letters(answer)
    if gold_letters and letters and gold_letters == letters:
        return "E2"
    if options := _options(problem):
        choice = _plain(answer)
        if re.match(r"^\s*\\?(?:text|textbf)?\{?\(?[A-E]\)", choice):
            choice = _OPTION_LABEL.sub("", choice)
        if letters and len(letters) == 1:
            choice = options.get(next(iter(letters)), choice)
        if choice and _same(gold, BOX + choice + "}"):
            return "E3"
    if _same(_columns_as_tuples(gold), BOX + _columns_as_tuples(answer) + "}"):
        return "E4"
    interval = _interval(answer)
    if interval and _same(gold, BOX + interval + "}"):
        return "E5"
    matrix = _scalar_matrix(answer, gold)
    if matrix and _same(gold, BOX + matrix + "}"):
        return "E6"
    if _standalone_i(gold) and _standalone_i(answer) and _complex_equal(answer, gold):
        return "E7"
    return _spelling_rule(gold, answer)


# ---- the grade ----


def grade_answer(gold: str, problem: str, output: str, capped: bool) -> Grade:
    """Grade ``output`` against the reference answer ``gold`` of ``problem``. See ``grade``."""
    if capped:
        return _fail(CAP, "capped")
    if threading.current_thread() is not threading.main_thread():
        # In any other thread math-verify cannot set its alarm, and every grade would look like a stable ``E``.
        raise InfraError("the math grader must run in the main thread of a process; use GradePool")
    try:
        _runtime_checked()
        box, reason = _strict_box(output)
        strict = box if not any(token in output for token in CONTROL_TOKENS) else None
        if not _reference_parses(gold):
            return _fail(ERROR, "reference-unparseable", strict)
        if strict is not None and _same(gold, strict) is None:
            return _fail(ERROR, "grader-error", strict)
        found_by = ""
        if box is None:
            box, found_by = _lenient_box(output, reason)
        equal_by = _equal_rule(gold, box, problem) if box is not None else None
        if equal_by is not None and not _order_sensitive(gold, box[len(BOX) : -1], problem):
            equal_by = None
        if equal_by is not None:
            return Grade(PASS, 1.0, False, box, "+".join(rule for rule in (found_by, equal_by) if rule) or "live")
        if strict is not None:
            return _fail(FAIL, "wrong", strict)
        return _fail(FAIL, "unresolved:" + ("control-token" if reason == "ok" else reason), box)
    except TimeoutException:  # not a subclass of Exception: math-verify ran out of time
        return _fail(ERROR, "grader-timeout", machine_cause=TIME_LIMIT)


def grade(task: Task | Mapping[str, object], output: str, capped: bool) -> Grade:
    """Grade one output for one task.

    ``task`` is a :class:`Task`, or a mapping with the same ``task_id``,
    ``slice``, ``problem`` and ``answer`` fields (as loaded from a task JSON
    object). ``output`` is the text the model wrote: decoded with special
    tokens kept (so ``<think>`` and ``</think>`` are in it), without the final
    end-of-sequence token. ``capped`` is true only when the output reached
    ``params.max_output_tokens`` without an end of sequence, not when a
    smaller local serving limit stopped it.

    Call it in the main thread of a process (math-verify uses an alarm signal
    for its time limits), or use ``GradePool``.
    """
    if isinstance(task, Mapping):
        fields = ("task_id", "slice", "problem", "answer")
        if any(type(task.get(name)) is not str for name in fields):
            raise TypeError("task mapping must contain string fields: task_id, slice, problem, answer")
        task = Task(**{name: task[name] for name in fields})
    if not isinstance(task, Task):
        raise TypeError("task must be a Task or a mapping with task_id, slice, problem and answer")
    return grade_answer(task.answer, task.problem, output, capped)


# ---- the supervisor ----


def _serve(link: Connection, job: Callable[..., Grade]) -> None:
    """Worker process: grade jobs until the parent closes the link."""
    while True:
        try:
            arguments = link.recv()
        except EOFError:
            return
        try:
            reply = job(*arguments)
        except Exception:  # noqa: BLE001 - one bad item must never kill the worker: it is code E (never a pass), the same for every model
            reply = _fail(ERROR, "grader-exception", machine_cause=GRADER_EXCEPTION)
        link.send(reply)


class _Worker:
    def __init__(self, context: multiprocessing.context.BaseContext, job: Callable[..., Grade]) -> None:
        self.link, far_end = context.Pipe()
        self.process: multiprocessing.Process | None = None
        try:
            self.process = context.Process(target=_serve, args=(far_end, job), daemon=True)
            self.process.start()
        except BaseException:
            self.link.close()
            far_end.close()
            if self.process is not None:
                if self.process.is_alive():
                    self.process.kill()
                self.process.join()
                self.process.close()
            raise
        far_end.close()
        self.index: int | None = None  # the job in progress
        self.deadline = 0.0

    def stop(self) -> None:
        self.link.close()
        process, self.process = self.process, None
        if process is not None:
            try:
                process.kill()  # kills exactly this process id
                process.join()
            finally:
                process.close()


class GradePool:
    """Grade in ``workers`` processes, each job under a hard limit of ``timeout_s`` seconds.

    A job that passes the limit has its worker killed and gets code ``E``
    with ``machine_cause`` ``TIME_LIMIT``. A job whose worker dies gets code
    ``E`` with ``machine_cause`` ``WORKER_DIED``. Neither is retried, so
    neither can become a pass.
    A fresh worker replaces the lost one. ``job`` is the function to run; the
    default is ``grade``.
    """

    def __init__(self, workers: int = 8, timeout_s: float = 300.0, job: Callable[..., Grade] = grade) -> None:
        check_runtime()
        self.timeout_s = timeout_s
        self._job = job
        self._context = multiprocessing.get_context("spawn")
        self._worker_count = max(1, workers)
        self._workers: list[_Worker] = []
        self._lock = threading.Lock()  # solo GPU workers share one pool; their batches must not interleave
        try:
            self._start_workers()
        except BaseException:
            self._stop_workers(self._workers)
            raise

    def _start_workers(self) -> None:
        """Start all workers, cleaning up a partial start before propagating an error."""
        started: list[_Worker] = []
        try:
            for _ in range(self._worker_count):
                started.append(_Worker(self._context, self._job))
        except BaseException:
            self._stop_workers(started)
            raise
        self._workers = started

    @staticmethod
    def _stop_workers(workers: Sequence[_Worker]) -> None:
        """Close every pipe and reap every child, including after EMFILE or a broken wait."""
        errors = []
        for worker in workers:
            try:
                worker.stop()
            except BaseException as exc:  # noqa: BLE001 - cleanup must reach every worker
                errors.append(exc)
        if errors:
            raise InfraError(f"could not stop {len(errors)} grader worker(s): {errors[0]}") from errors[0]

    def _reset(self) -> None:
        workers, self._workers = self._workers, []
        self._stop_workers(workers)
        self._start_workers()

    def grade_many(self, jobs: Sequence[tuple[Task, str, bool]]) -> list[Grade]:
        """Grade every ``(task, output, capped)`` job. The result list has the order of ``jobs``."""
        with self._lock:
            try:
                return self._grade_many(jobs)
            except (OSError, ValueError, EOFError):
                # EMFILE and a closed multiprocessing handle leave arbitrary
                # workers mid-job. Never reuse that state on a later round.
                try:
                    self._reset()
                except Exception as reset_error:  # noqa: BLE001 - preserve the original grader failure
                    raise InfraError(f"the grader pool could not be restarted: {reset_error}") from reset_error
                raise

    def _grade_many(self, jobs: Sequence[tuple[Task, str, bool]]) -> list[Grade]:
        if not self._workers:
            raise InfraError("the grader pool is closed")
        grades: list[Grade | None] = [None] * len(jobs)
        waiting = deque(range(len(jobs)))
        while True:
            for worker in list(self._workers):
                if worker.index is None and waiting:
                    worker.index = waiting.popleft()
                    worker.deadline = time.monotonic() + self.timeout_s
                    try:
                        worker.link.send(jobs[worker.index])
                    except OSError:  # the worker died while it was idle
                        grades[worker.index] = self._replace(worker, "grade-worker-died", WORKER_DIED)
            busy = [worker for worker in self._workers if worker.index is not None]
            if not busy and waiting:
                continue
            if not busy:
                return [grade for grade in grades if grade is not None]
            ready = wait([worker.link for worker in busy], max(0.0, min(w.deadline for w in busy) - time.monotonic()))
            for worker in busy:
                if worker.link in ready:
                    try:
                        grades[worker.index], worker.index = worker.link.recv(), None
                    except (EOFError, OSError):
                        grades[worker.index] = self._replace(worker, "grade-worker-died", WORKER_DIED)
                elif time.monotonic() >= worker.deadline:
                    grades[worker.index] = self._replace(worker, "grade-timeout", TIME_LIMIT)

    def _replace(self, worker: _Worker, rule: str, machine_cause: str) -> Grade:
        worker.stop()
        self._workers[self._workers.index(worker)] = _Worker(self._context, self._job)
        return _fail(ERROR, rule, machine_cause=machine_cause)

    def close(self) -> None:
        with self._lock:
            workers, self._workers = self._workers, []
            self._stop_workers(workers)


def main(argv: list[str] | None = None) -> int:
    """Print the operator's environment pin without reading any service state."""
    if argv != ["--env-pin"]:
        print(f"usage: python -m {__name__} --env-pin", file=sys.stderr)
        return 2
    print(env_pin())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
