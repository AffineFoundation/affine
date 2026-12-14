"""if_verify_v1: deterministic, zero-LLM-judge verifier for SN120 verifiable instruction-following tasks (AFF-138).

Standard library only. A task's 'answer' field is the canonical JSON of its constraint spec:
    {"v": 1, "c": [{"id": "<family>:<name>", ...kwargs}, ...]}
grade(task, output, capped) returns a Grade with the same fields as the math grader's Grade:
    C  capped (never graded) | F  any constraint fails or no final answer | P  every constraint passes | E  bad spec / checker bug.
Only the text after the last </think> is graded; thinking is never graded. Same input -> same grade on every machine.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

ENV_ID = "if_verify_v1"
VERSION = "if_verify_v1.0"
CAP, FAIL, PASS, ERROR = "C", "F", "P", "E"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CONTROL_TOKENS = ("<|endoftext|>", "<|im_end|>", "<|im_start|>")
SEPARATOR = "******"
MAX_FINAL_CHARS = 40_000  # a longer final answer is never graded (no constraint here needs it; bounds grader time)
FENCE = "\x60\x60\x60"


@dataclass(frozen=True, slots=True)
class Grade:  # field-for-field the math Grade, so evaluator/judging code is unchanged
    code: str
    reward: float
    cap_hit: bool
    answer: str | None
    rule: str
    machine_cause: str | None = None


# ---------------------------------------------------------------- text helpers (pure, deterministic)

def final_answer(output: str) -> str | None:
    """The graded reply: text after the last </think>, control tokens removed, outer whitespace stripped.

    None when the model opened a thinking block and never closed it (no final answer was given).
    A reply with no thinking block at all is graded as a whole.
    """
    if THINK_CLOSE in output:
        text = output.rsplit(THINK_CLOSE, 1)[1]
    elif THINK_OPEN in output:
        return None
    else:
        text = output
    for tok in CONTROL_TOKENS:
        text = text.replace(tok, "")
    return text.strip()


_WORD = re.compile(r"[A-Za-z0-9]+(?:['\u2019\-][A-Za-z0-9]+)*")


def words(text: str) -> list[str]:
    """Words: runs of letters/digits, keeping inner apostrophes and hyphens (don't, well-known = 1 word)."""
    return _WORD.findall(text)


_SENT_END = re.compile(r"[.!?]+(?=[\"'\u201d\u2019)\]]*(?:\s|$))")


def sentences(text: str) -> list[str]:
    """Sentences: split after runs of . ! ? followed by whitespace/end; a line break also ends a sentence.
    Pieces without a word are dropped. Counts are always asked as ranges, so abbreviations cannot flip a verdict often."""
    out: list[str] = []
    for line in text.splitlines():
        start = 0
        for m in _SENT_END.finditer(line):
            out.append(line[start:m.end()]); start = m.end()
        out.append(line[start:])
    return [s.strip() for s in out if words(s)]


def paragraphs(text: str) -> list[str]:
    """Paragraphs: blocks separated by one or more blank lines (whitespace-only lines count as blank)."""
    return [p.strip() for p in re.split(r"\n[ \t]*\n", text.strip()) if p.strip()]


_BULLET = re.compile(r"^[ \t]*[-*\u2022][ \t]+\S")
_NUMBERED = re.compile(r"^[ \t]*(\d+)[.)][ \t]+\S")


def bullet_lines(text: str) -> list[str]:
    return [l for l in text.splitlines() if _BULLET.match(l) and not re.match(r"^[ \t]*\*{6}", l)]


def numbered_lines(text: str) -> list[str]:
    return [l for l in text.splitlines() if _NUMBERED.match(l)]


def kw_count(text: str, kw: str) -> int:
    """Case-insensitive whole-word (whole-phrase) occurrences of kw."""
    pat = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(p) for p in kw.split()) + r"(?![A-Za-z0-9])"
    return len(re.findall(pat, text, flags=re.I))


def _cmp(n: int, rel: str, k: int) -> bool:
    if rel == "at_least": return n >= k
    if rel == "at_most": return n <= k
    if rel == "exactly": return n == k
    if rel == "less_than": return n < k
    raise ValueError(f"unknown relation {rel!r}")


def strip_json_fence(text: str) -> str:
    m = re.fullmatch(FENCE + r"(?:json|JSON)?[ \t]*\n(.*?)\n?[ \t]*" + FENCE, text.strip(), re.S)
    return m.group(1).strip() if m else text.strip()


# ---------------------------------------------------------------- checkers: (text, kwargs) -> bool

def c_words(t, a):  # {"lo": int, "hi": int}, inclusive; either may be absent
    n = len(words(t)); return a.get("lo", 0) <= n <= a.get("hi", 10**9)


def c_sentences(t, a):
    n = len(sentences(t)); return a.get("lo", 0) <= n <= a.get("hi", 10**9)


def c_paragraphs(t, a):  # exactly n blank-line-separated paragraphs
    return len(paragraphs(t)) == a["n"]


def c_bullets(t, a):  # exactly n markdown bullet lines ("- ", "* " or a bullet dot)
    return len(bullet_lines(t)) == a["n"]


def c_numbered(t, a):  # exactly n numbered lines "1." / "1)", numbered 1..n in order
    return [int(_NUMBERED.match(l).group(1)) for l in numbered_lines(t)] == list(range(1, a["n"] + 1))


def _section_re(marker: str) -> re.Pattern:
    return re.compile(r"^[ \t]*(?:#{1,6}[ \t]*)?\**[ \t]*" + re.escape(marker) + r"[ \t]+(\d+)\b", re.M | re.I)


def c_sections(t, a):  # exactly n headers "<marker> k" at line starts, numbered 1..n in order, each with body text
    pat = _section_re(a["marker"])
    if [int(m.group(1)) for m in pat.finditer(t)] != list(range(1, a["n"] + 1)):
        return False
    bodies = pat.split(t)[2::2]
    return all(words(b) for b in bodies)


_ALNUM = re.compile(r"[A-Za-z0-9]")
# Linear-time forms: bracket/star content cannot contain its own delimiter, and the "has a letter or digit" test is done
# in Python. scan() keeps findall's leftmost, non-overlapping semantics (a rejected start moves on by one character).
_HL = re.compile(r"(?<![*\w])\*(?![*\s])([^\n*]+?)(?<!\s)\*(?![*\w])|\*\*(?!\s)([^\n*]+?)(?<!\s)\*\*")
_PH = re.compile(r"\[([^\[\]\n]*)\](?!\()")


def scan(pat: re.Pattern, t: str) -> int:
    n = pos = 0
    while True:
        m = pat.search(t, pos)
        if m is None: return n
        if any(g and _ALNUM.search(g) for g in m.groups()):
            n += 1; pos = m.end()
        else:
            pos = m.start() + 1


def c_highlights(t, a):  # at least n markdown highlights *like this* or **like this** (inline, not bullets)
    return scan(_HL, t) >= a["n"]


def c_title(t, a):  # a title in double angular brackets <<like this>>; it must be the first line
    first = t.splitlines()[0].strip() if t else ""
    m = re.fullmatch(r"<<([^<>\n]*)>>", first)
    return bool(m and _ALNUM.search(m.group(1)))


def c_placeholders(t, a):  # at least n square-bracket placeholders like [name]
    return scan(_PH, t) >= a["n"]


def c_postscript(t, a):  # a line starting with the marker (e.g. "P.S.") after at least 3 words of main body
    ms = list(re.finditer(r"^[ \t]*\**" + re.escape(a["marker"]) + r"[ \t]*\S", t, re.M))
    return bool(ms) and len(words(t[:ms[-1].start()])) >= 3


def c_json(t, a):  # the whole reply is one JSON object (optionally in a json code fence) with these keys
    try:
        obj = json.loads(strip_json_fence(t))
    except (ValueError, RecursionError):
        return False
    if not isinstance(obj, dict): return False
    keys = a.get("keys") or []
    if a.get("exact_keys"): return sorted(obj) == sorted(keys)
    return all(k in obj for k in keys)


def c_include(t, a):
    return all(kw_count(t, k) >= 1 for k in a["kw"])


def c_forbid(t, a):
    return all(kw_count(t, k) == 0 for k in a["kw"])


def c_kw_freq(t, a):
    return _cmp(kw_count(t, a["kw"]), a["rel"], a["n"])


def c_letter_freq(t, a):  # case-insensitive count of one letter in the reply
    return _cmp(t.lower().count(a["letter"].lower()), a["rel"], a["n"])


def c_no_comma(t, a):
    return "," not in t and "\uff0c" not in t


def c_no_char(t, a):
    return a["ch"] not in t


def c_lower(t, a):
    return t == t.lower() and any(ch.isalpha() for ch in t)


def c_upper(t, a):
    return t == t.upper() and any(ch.isalpha() for ch in t)


def c_caps_words(t, a):  # words of 2+ letters written fully in capitals
    n = sum(1 for w in words(t) if len(w) >= 2 and w.isupper())
    return _cmp(n, a["rel"], a["n"])


def c_end_phrase(t, a):  # the reply ends with exactly this phrase; nothing after it
    return t.rstrip().endswith(a["phrase"])


def c_start_phrase(t, a):  # the reply's first characters are exactly this phrase
    return t.lstrip().startswith(a["phrase"])


def c_quoted(t, a):  # the entire reply is wrapped in one pair of double quotes
    s = t.strip()
    return len(s) >= 3 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "\u201c" and s[-1] == "\u201d"))


def c_two_responses(t, a):  # exactly two different non-empty responses separated by a line of exactly six asterisks
    if t.count(SEPARATOR) != 1 or "*******" in t: return False
    parts = re.split(r"\n[ \t]*\*{6}[ \t]*\n", "\n" + t + "\n")
    if len(parts) != 2: return False
    x, y = (p.strip() for p in parts)
    return bool(words(x)) and bool(words(y)) and x != y


def c_last_word(t, a):  # the last word of the reply is this word (case-insensitive), punctuation after it allowed
    w = words(t)
    return bool(w) and w[-1].lower() == a["word"].lower()


def c_first_word_para(t, a):  # exactly n paragraphs and paragraph i (1-based) starts with this word
    ps = paragraphs(t)
    if len(ps) != a["n"]: return False
    w = words(ps[a["i"] - 1])
    return bool(w) and w[0].lower() == a["word"].lower()


CHECKS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "length:words": c_words,
    "length:sentences": c_sentences,
    "length:paragraphs": c_paragraphs,
    "length:first_word_para": c_first_word_para,
    "format:bullets": c_bullets,
    "format:numbered": c_numbered,
    "format:sections": c_sections,
    "format:highlights": c_highlights,
    "format:title": c_title,
    "format:placeholders": c_placeholders,
    "format:json": c_json,
    "content:postscript": c_postscript,
    "keywords:include": c_include,
    "keywords:forbid": c_forbid,
    "keywords:frequency": c_kw_freq,
    "keywords:letter_frequency": c_letter_freq,
    "punct:no_comma": c_no_comma,
    "punct:no_char": c_no_char,
    "case:lower": c_lower,
    "case:upper": c_upper,
    "case:caps_words": c_caps_words,
    "startend:end_phrase": c_end_phrase,
    "startend:start_phrase": c_start_phrase,
    "startend:quoted": c_quoted,
    "startend:last_word": c_last_word,
    "combo:two_responses": c_two_responses,
}


def parse_spec(answer: str) -> list[dict[str, Any]]:
    spec = json.loads(answer)
    if not isinstance(spec, dict) or spec.get("v") != 1 or not isinstance(spec.get("c"), list) or not spec["c"]:
        raise ValueError("bad if_verify_v1 spec")
    for c in spec["c"]:
        if not isinstance(c, dict) or c.get("id") not in CHECKS:
            raise ValueError("unknown constraint")
    return spec["c"]


def check_all(text: str, constraints: list[dict[str, Any]]) -> list[bool]:
    return [bool(CHECKS[c["id"]](text, c)) for c in constraints]


def grade(task: Any, output: str, capped: bool) -> Grade:
    """Grade one output. task has .answer (spec JSON); a Mapping with "answer" works too."""
    if capped:
        return Grade(CAP, 0.0, True, None, "capped")
    answer = task["answer"] if isinstance(task, Mapping) else task.answer
    try:
        constraints = parse_spec(answer)
    except (ValueError, TypeError, KeyError) as e:
        return Grade(ERROR, 0.0, False, None, f"bad-spec:{type(e).__name__}")
    text = final_answer(output)
    if text is None:
        return Grade(FAIL, 0.0, False, None, "unresolved:think")
    if not text:
        return Grade(FAIL, 0.0, False, None, "unresolved:empty")
    if len(text) > MAX_FINAL_CHARS:
        return Grade(FAIL, 0.0, False, None, "unresolved:too_long")
    try:
        ok = check_all(text, constraints)
    except Exception as e:  # noqa: BLE001 - a checker bug must never become a pass
        return Grade(ERROR, 0.0, False, None, f"checker-exception:{type(e).__name__}")
    if all(ok):
        return Grade(PASS, 1.0, False, None, f"all:{len(ok)}")
    return Grade(FAIL, 0.0, False, None, "miss:" + ",".join(c["id"] for c, k in zip(constraints, ok) if not k))
