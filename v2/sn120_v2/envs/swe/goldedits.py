"""Test helper: turn a task's gold unified diff into SEARCH/REPLACE output (what a perfect model would emit)."""
import os, subprocess, tempfile
from .prompt import parse_files, gold_to_edits, files_in_patch


def gold_output(problem: str, gold_patch: str) -> str:
    files = parse_files(problem)
    with tempfile.TemporaryDirectory() as d:
        for p, txt in files.items():
            os.makedirs(os.path.dirname(os.path.join(d, p)) or d, exist_ok=True)
            open(os.path.join(d, p), "w").write(txt)
        subprocess.run(["git", "init", "-q"], cwd=d, check=True)
        r = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=d, input=gold_patch.encode(), capture_output=True)
        if r.returncode:
            raise RuntimeError("gold does not apply to oracle files: " + r.stderr.decode()[:300])
        paths = set(files) | {p for p, _ in files_in_patch(gold_patch)}
        after = {p: open(os.path.join(d, p)).read() for p in paths if os.path.exists(os.path.join(d, p))}
    after = {p: t for p, t in after.items() if t != files.get(p)}
    return "<think>reasoning...</think>\nThe fix:\n" + gold_to_edits(files, after)
