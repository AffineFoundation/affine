"""Prompt and output format of swe_patch_v1 (PLAN.md 1.5). Pure functions, standard library only.

The model sees the issue and the full text of the files to change (oracle files at the base commit), reasons, then emits
SEARCH/REPLACE edit blocks. The grader host turns the blocks into a unified diff against those same files (deterministic),
and the diff is graded by the project's tests. No diff line numbers from the model are ever trusted.
"""
from __future__ import annotations
import difflib, re

SWE_MANDATE = (
    "Fix the GitHub issue. You are given the issue and the full current text of the source files to change. "
    "Reason step by step in plain text. Then give your fix as one or more edit blocks and nothing after them. "
    "Each edit block is exactly:\n"
    "<<<<<<< SEARCH path/to/file.py\n<exact existing lines, copied verbatim>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n"
    "The SEARCH text must match the file exactly once. To create a new file, use an empty SEARCH section."
)
FILE_OPEN, FILE_CLOSE = "<file path=\"{}\">", "</file>"
ISSUE_OPEN, ISSUE_CLOSE = "<issue>", "</issue>"
_BLOCK = re.compile(r"^<<<<<<< SEARCH[ \t]+(?P<path>\S+)[ \t]*\n(?P<search>.*?)^=======[ \t]*\n(?P<replace>.*?)^>>>>>>> REPLACE[ \t]*$",
                    re.M | re.S)


def files_in_patch(patch: str) -> list[tuple[str, bool]]:
    """(path, is_new_file) for every file a unified diff touches, in order, deduplicated."""
    out, seen, cur_new = [], set(), False
    lines = patch.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("diff --git "):
            cur_new = False
            for j in range(i + 1, min(i + 6, len(lines))):
                if lines[j].startswith("new file mode"): cur_new = True
                if lines[j].startswith("diff --git "): break
            m = re.match(r"diff --git a/(\S+) b/(\S+)", l)
            if m and m.group(2) not in seen:
                seen.add(m.group(2)); out.append((m.group(2), cur_new))
    return out


def build_problem(issue: str, files: dict[str, str]) -> str:
    """The user message body: issue, then each oracle file in a tagged block (sorted path order)."""
    parts = [ISSUE_OPEN, issue.strip(), ISSUE_CLOSE, ""]
    for p in sorted(files):
        parts += [FILE_OPEN.format(p), files[p].rstrip("\n"), FILE_CLOSE, ""]
    return "\n".join(parts).rstrip() + "\n"


def parse_files(problem: str) -> dict[str, str]:
    """Inverse of build_problem for the files (the grader rebuilds the base files from the prompt itself)."""
    out = {}
    for m in re.finditer(r'^<file path="([^"]+)">\n(.*?)\n?^</file>$', problem, re.M | re.S):
        out[m.group(1)] = m.group(2) + ("\n" if m.group(2) else "")
    return out


def final_answer(output: str) -> str:
    """Text after the last </think> (thinking is never graded)."""
    return output.rsplit("</think>", 1)[-1]


def parse_edits(output: str) -> list[tuple[str, str, str]]:
    return [(m.group("path"), m.group("search"), m.group("replace")) for m in _BLOCK.finditer(final_answer(output))]


class EditError(ValueError):
    pass


def apply_edits(files: dict[str, str], edits: list[tuple[str, str, str]]) -> dict[str, str]:
    new = dict(files)
    for path, search, replace in edits:
        if path not in new:
            if search.strip():
                raise EditError(f"edit_unknown_file:{path}")
            new[path] = ""
        cur = new[path]
        if not search.strip():
            if cur.strip():
                raise EditError(f"empty_search_on_existing:{path}")
            new[path] = replace
            continue
        n = cur.count(search)
        if n != 1:
            raise EditError(f"search_matches_{min(n, 2)}:{path}")
        new[path] = cur.replace(search, replace, 1)
    return new


def edits_to_patch(files: dict[str, str], edits: list[tuple[str, str, str]]) -> str:
    """Unified git-style diff from base files -> edited files. Raises EditError on a non-applying block."""
    new = apply_edits(files, edits)
    chunks = []
    for p in sorted(new):
        a, b = files.get(p), new[p]
        if a == b:
            continue
        al = (a or "").splitlines(keepends=True); bl = b.splitlines(keepends=True)
        if al and not al[-1].endswith("\n"): al[-1] += "\n"
        if bl and not bl[-1].endswith("\n"): bl[-1] += "\n"
        hdr = f"diff --git a/{p} b/{p}\n" + ("new file mode 100644\n" if a is None or (a == "" and p not in files) else "")
        body = "".join(difflib.unified_diff(al, bl, fromfile=("/dev/null" if a is None else f"a/{p}"), tofile=f"b/{p}", n=3))
        chunks.append(hdr + body)
    return "".join(chunks)


def gold_to_edits(files: dict[str, str], gold_patch_after: dict[str, str]) -> str:
    """Test helper: render 'after' file texts as whole-file SEARCH/REPLACE blocks (what a perfect model could emit)."""
    out = []
    for p, after in sorted(gold_patch_after.items()):
        before = files.get(p, "")
        nl = lambda x: x if (not x or x.endswith("\n")) else x + "\n"
        out.append(f"<<<<<<< SEARCH {p}\n{nl(before)}=======\n{nl(after)}>>>>>>> REPLACE")
    return "\n".join(out)
