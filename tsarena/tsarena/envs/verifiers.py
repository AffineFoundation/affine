"""Deterministic verifier evaluation environments: MathEnv, CodeVerifierEnv, IFEvalEnv."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import secrets
from fractions import Fraction
from typing import Any, Mapping

from .base import (
    EvalContext,
    Grade,
    PolicyClientProtocol,
    Rollout,
    TaskSpec,
    register_env,
)
from .fleet_protocol import (
    AcquireTimeoutError,
    PreemptedError,
    SandboxFleetError,
    SandboxHandle,
    SandboxLost,
)


# --------------------------------------------------------------------------- Math helpers
def extract_boxed(text: str) -> str:
    """Extract the last ``\\boxed{...}`` expression (supporting nested braces) or fallback."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx != -1:
        start = idx + len(marker)
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()
    # Fallback: "Answer: ..." or last non-empty line
    m = re.search(r"(?:answer|final)\s*[:=]\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = s.strip("$").strip()
    s = s.rstrip(".")
    # Replace \left, \right, \text{...}, commas in numbers
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Convert \frac{a}{b} or \dfrac{a}{b} or \tfrac{a}{b} to (a)/(b)
    frac_pat = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")
    while frac_pat.search(s):
        s = frac_pat.sub(r"(\1)/(\2)", s)
    # Remove spaces around operators
    s = re.sub(r"\s+", "", s)
    return s


def _try_parse_number(expr: str) -> Fraction | float | None:
    s = _normalize_latex_expr(expr)
    if not s:
        return None
    # Strip outer matching parentheses
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            s = s[1:-1]
        else:
            break

    # Try safe AST arithmetic evaluation for numeric expressions like (1)/(2) + 1/4
    try:
        tree = ast.parse(s, mode="eval")
        val = _eval_numeric_ast(tree.body)
        if val is not None:
            return val
    except Exception:
        pass

    # Fallback: Fraction or float
    try:
        return Fraction(s)
    except Exception:
        pass
    try:
        v = float(s)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def _eval_numeric_ast(node: ast.AST) -> Fraction | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return Fraction(node.value)
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp):
        val = _eval_numeric_ast(node.operand)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_numeric_ast(node.left)
        right = _eval_numeric_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                return None
            return left / right
        if isinstance(node.op, ast.Pow):
            if isinstance(right, Fraction) and right.denominator == 1 and abs(right.numerator) <= 20:
                return left ** right.numerator
            return float(left) ** float(right)
    return None


def math_equivalent(predicted: str, expected: str, *, tol: float = 1e-9) -> bool:
    """Return True if ``predicted`` and ``expected`` are mathematically equivalent."""
    p_norm = _normalize_latex_expr(predicted)
    e_norm = _normalize_latex_expr(expected)
    if not p_norm or not e_norm:
        return False
    if p_norm.lower() == e_norm.lower():
        return True
    p_num = _try_parse_number(p_norm)
    e_num = _try_parse_number(e_norm)
    if p_num is not None and e_num is not None:
        if isinstance(p_num, Fraction) and isinstance(e_num, Fraction):
            return p_num == e_num
        return abs(float(p_num) - float(e_num)) <= tol * max(1.0, abs(float(e_num)))
    return False


@register_env("math")
class MathEnv:
    """Deterministic math verifier supporting exact, LaTeX \\boxed{}, and numeric equivalence."""

    family = "math"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 1024,
            "sandbox_needed": False,
            "judge_calls": 0,
            "cpu_s": 0.05,
        }

    def image_requirements(self, task: TaskSpec) -> list[str]:
        return []

    async def rollout(
        self,
        task: TaskSpec,
        policy_client: PolicyClientProtocol,
        ctx: EvalContext,
    ) -> Rollout:
        rollout_id = f"{ctx.epoch_id}:{ctx.seat_id}:{task.task_id}"
        resp = await policy_client.generate(
            ctx.seat_id,
            task.prompt,
            rollout_id=rollout_id,
            family=self.family,
            turn=0,
            max_tokens=int(task.metadata.get("max_tokens", 1024)),
            metadata={"task_id": task.task_id, "expected": task.expected, "difficulty": task.difficulty},
        )
        return Rollout(
            task_id=task.task_id,
            family=self.family,
            seat_id=ctx.seat_id,
            output=resp.text,
            turns=1,
            status="ok",
            tokens_used=resp.tokens,
            latency_s=resp.latency_s,
            engine_id=resp.engine_id,
        )

    async def grade(
        self,
        task: TaskSpec,
        rollout: Rollout,
        ctx: EvalContext,
    ) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
                details={"reason": f"rollout_status_{rollout.status}"},
            )
        extracted = extract_boxed(rollout.output)
        expected = str(task.expected)
        ok = math_equivalent(extracted, expected)
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=1.0 if ok else 0.0,
            status="ok",
            details={"extracted": extracted, "expected": expected},
        )


# --------------------------------------------------------------------------- CodeVerifierEnv
_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_CMPOPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _safe_eval_expr(expr_src: str, env: Mapping[str, Any], *, max_nodes: int = 200) -> Any:
    """Evaluate a pure Python expression AST safely (no imports, calls, or attrs)."""
    tree = ast.parse(expr_src, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ValueError("expression_too_large")

    def _ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"unknown_name:{node.id}")
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return not v
            raise ValueError("unsupported_unary")
        if isinstance(node, ast.BinOp):
            op = _SAFE_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError("unsupported_binop")
            left, right = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 100:
                raise ValueError("exponent_too_large")
            return op(left, right)
        if isinstance(node, ast.IfExp):
            return _ev(node.body) if _ev(node.test) else _ev(node.orelse)
        if isinstance(node, ast.Compare):
            left = _ev(node.left)
            for op_node, comp in zip(node.ops, node.comparators):
                fn = _SAFE_CMPOPS.get(type(op_node))
                if fn is None:
                    raise ValueError("unsupported_cmp")
                right = _ev(comp)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.List):
            return [_ev(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_ev(e) for e in node.elts)
        if isinstance(node, ast.Subscript):
            return _ev(node.value)[_ev(node.slice)]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            allowed_builtins = {"len": len, "sum": sum, "min": min, "max": max, "abs": abs, "sorted": sorted}
            fn = allowed_builtins.get(node.func.id)
            if fn is None:
                raise ValueError(f"disallowed_call:{node.func.id}")
            return fn(*[_ev(a) for a in node.args])
        raise ValueError(f"disallowed_ast:{type(node).__name__}")

    return _ev(tree.body)


_VERDICT_PREFIX = "TSARENA_VERDICT:"


def _strip_code_delimiters(text: str) -> str:
    """Strip surrounding triple/single backtick code delimiters while preserving raw code."""
    s = text.strip()
    if s.startswith("```") and s.endswith("```") and len(s) >= 6:
        inner = s[3:-3]
        inner = re.sub(r"^(?:python3?|py)\b[ \t]*\r?\n?", "", inner, count=1, flags=re.IGNORECASE)
        return inner.strip()
    if len(s) >= 2 and s.startswith("`") and s.endswith("`") and "`" not in s[1:-1]:
        return s[1:-1].strip()
    return s


def _extract_code_block(output: str) -> str:
    """Extract candidate Python code from fenced blocks or inline backticks, preserving raw code."""
    fenced = re.search(r"```(?:python3?|py)?[ \t]*\r?\n?(.*?)```", output, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return _strip_code_delimiters(output)


def _extract_code_expr(output: str) -> str:
    """Extract ``return <expr>`` or ``EXPR: <expr>`` or fenced/backticked code body."""
    m = re.search(r"EXPR:\s*(.+)", output)
    if m:
        return _strip_code_delimiters(m.group(1))
    fenced = re.search(r"```(?:python3?|py)?[ \t]*\r?\n?(.*?)```", output, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        body = fenced.group(1).strip()
        m2 = re.search(r"return\s+([^\n]+)", body)
        if m2:
            return _strip_code_delimiters(m2.group(1))
        return _strip_code_delimiters(body)
    m = re.search(r"return\s+([^\n]+)", output)
    if m:
        return _strip_code_delimiters(m.group(1))
    stripped = output.strip()
    # Strip inline single/triple backticks around the whole expression
    unwrapped = _strip_code_delimiters(stripped)
    if unwrapped != stripped:
        return unwrapped
    # If there is a single inline backticked expression inside short prose, extract it
    inline = re.findall(r"`([^`\n]+)`", stripped)
    if len(inline) == 1 and "\n" not in stripped:
        return inline[0].strip()
    return stripped


def _parse_nonce_verdict(stdout: str, nonce: str) -> dict[str, Any] | None:
    """Extract and validate a nonce-authenticated verdict JSON line from harness stdout."""
    prefix = f"{_VERDICT_PREFIX}{nonce}:"
    found: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith(prefix):
            raw = line[len(prefix):].strip()
            try:
                parsed = json.loads(raw)
            except Exception:
                return None
            if isinstance(parsed, dict):
                found = parsed
    return found


_CODE_SANDBOX_HARNESS = r"""
import ast
import json
import os
import subprocess
import sys
import tempfile

def _emit(nonce, payload):
    sys.stdout.write("TSARENA_VERDICT:" + nonce + ":" + json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def main():
    raw = sys.stdin.read()
    spec = json.loads(raw)
    nonce = str(spec["nonce"])
    candidate_output = str(spec.get("candidate_output") or "")
    candidate_code = str(spec.get("candidate_code") or "")
    candidate_expr = str(spec.get("candidate_expr") or "")
    tests = spec.get("tests") or []
    test_code = spec.get("test_code")
    entrypoint = spec.get("entrypoint")
    expected = spec.get("expected")
    timeout_s = float(spec.get("timeout_s") or 10.0)
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"}

    with tempfile.TemporaryDirectory(prefix="tsarena_code_") as td:
        cand_path = os.path.join(td, "candidate.py")
        with open(cand_path, "w", encoding="utf-8") as f:
            f.write(candidate_code + "\n")

        if test_code:
            test_path = os.path.join(td, "run_tests.py")
            with open(test_path, "w", encoding="utf-8") as f:
                f.write(str(test_code) + "\n")
            try:
                proc = subprocess.run(
                    [sys.executable, test_path],
                    cwd=td,
                    env=clean_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_s,
                )
                ok = proc.returncode == 0
                _emit(nonce, {
                    "ok": ok,
                    "score": 1.0 if ok else 0.0,
                    "passed": 1 if ok else 0,
                    "total": 1,
                    "returncode": proc.returncode,
                })
                return
            except subprocess.TimeoutExpired:
                _emit(nonce, {"ok": False, "score": 0.0, "passed": 0, "total": 1, "timed_out": True})
                return

        if tests:
            # Child process receives ONLY candidate code and test inputs (never expected values or nonce).
            inputs_list = [tc.get("inputs", {}) for tc in tests]
            inputs_path = os.path.join(td, "inputs.json")
            out_path = os.path.join(td, "outputs.json")
            with open(inputs_path, "w", encoding="utf-8") as f:
                json.dump(inputs_list, f)

            # Determine if candidate_code defines a function or is an expression
            is_func = False
            detected_fn = entrypoint
            try:
                tree = ast.parse(candidate_code)
                func_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
                if detected_fn and detected_fn in func_names:
                    is_func = True
                elif not detected_fn and len(func_names) == 1:
                    detected_fn = func_names[0]
                    is_func = True
            except SyntaxError:
                pass

            runner_src = (
                "import importlib.util, json, sys\n"
                "inputs_list = json.load(open(sys.argv[1], 'r', encoding='utf-8'))\n"
                "out_path = sys.argv[2]\n"
                "mode = sys.argv[3]\n"
                "fn_or_expr = sys.argv[4]\n"
                "cand_path = sys.argv[5]\n"
                "results = []\n"
                "if mode == 'func':\n"
                "    spec = importlib.util.spec_from_file_location('candidate', cand_path)\n"
                "    mod = importlib.util.module_from_spec(spec)\n"
                "    spec.loader.exec_module(mod)\n"
                "    fn = getattr(mod, fn_or_expr)\n"
                "    for inp in inputs_list:\n"
                "        try:\n"
                "            val = fn(**inp) if isinstance(inp, dict) else fn(*inp)\n"
                "            results.append({'ok': True, 'value': val})\n"
                "        except Exception as exc:\n"
                "            results.append({'ok': False, 'error': type(exc).__name__})\n"
                "else:\n"
                "    code_obj = compile(fn_or_expr, '<candidate>', 'eval')\n"
                "    for inp in inputs_list:\n"
                "        try:\n"
                "            val = eval(code_obj, {'__builtins__': __builtins__}, dict(inp))\n"
                "            results.append({'ok': True, 'value': val})\n"
                "        except Exception as exc:\n"
                "            results.append({'ok': False, 'error': type(exc).__name__})\n"
                "with open(out_path, 'w', encoding='utf-8') as f:\n"
                "    json.dump(results, f)\n"
            )
            runner_path = os.path.join(td, "runner.py")
            with open(runner_path, "w", encoding="utf-8") as f:
                f.write(runner_src)

            mode = "func" if is_func else "expr"
            fn_or_expr = str(detected_fn) if is_func else candidate_expr
            try:
                proc = subprocess.run(
                    [sys.executable, runner_path, inputs_path, out_path, mode, fn_or_expr, cand_path],
                    cwd=td,
                    env=clean_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                _emit(nonce, {"ok": False, "score": 0.0, "passed": 0, "total": len(tests), "timed_out": True})
                return

            if proc.returncode != 0 or not os.path.exists(out_path):
                _emit(nonce, {
                    "ok": False,
                    "score": 0.0,
                    "passed": 0,
                    "total": len(tests),
                    "error": "candidate_execution_failed",
                    "returncode": proc.returncode,
                })
                return

            try:
                results = json.load(open(out_path, "r", encoding="utf-8"))
            except Exception:
                _emit(nonce, {"ok": False, "score": 0.0, "passed": 0, "total": len(tests), "error": "bad_output"})
                return

            passed = 0
            for tc, res in zip(tests, results):
                if isinstance(res, dict) and res.get("ok") and res.get("value") == tc.get("expected"):
                    passed += 1
            score = passed / len(tests)
            _emit(nonce, {"ok": passed == len(tests), "score": score, "passed": passed, "total": len(tests)})
            return

        # Exact-match fallback when neither test_code nor tests is provided (no shell eval, no substring match)
        exp_str = str(expected or "").strip()
        ok = bool(exp_str) and candidate_output.strip() == exp_str
        _emit(nonce, {"ok": ok, "score": 1.0 if ok else 0.0, "passed": 1 if ok else 0, "total": 1})

if __name__ == "__main__":
    main()
"""


@register_env("code")
class CodeVerifierEnv:
    """Unit-test code verifier via sandbox exec or safe in-process deterministic checker."""

    family = "code"
    default_image = "tsarena/code-py312:v1"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 1536,
            "sandbox_needed": False,
            "judge_calls": 0,
            "cpu_s": 0.5,
        }

    def image_requirements(self, task: TaskSpec) -> list[str]:
        if task.images:
            return list(task.images)
        if task.metadata.get("use_sandbox"):
            return [self.default_image]
        return []

    async def rollout(
        self,
        task: TaskSpec,
        policy_client: PolicyClientProtocol,
        ctx: EvalContext,
    ) -> Rollout:
        rollout_id = f"{ctx.epoch_id}:{ctx.seat_id}:{task.task_id}"
        resp = await policy_client.generate(
            ctx.seat_id,
            task.prompt,
            rollout_id=rollout_id,
            family=self.family,
            turn=0,
            max_tokens=int(task.metadata.get("max_tokens", 1024)),
            metadata={
                "task_id": task.task_id,
                "expected": task.expected,
                "difficulty": task.difficulty,
                "tests": task.metadata.get("tests"),
            },
        )
        return Rollout(
            task_id=task.task_id,
            family=self.family,
            seat_id=ctx.seat_id,
            output=resp.text,
            turns=1,
            status="ok",
            tokens_used=resp.tokens,
            latency_s=resp.latency_s,
            engine_id=resp.engine_id,
        )

    async def grade(
        self,
        task: TaskSpec,
        rollout: Rollout,
        ctx: EvalContext,
    ) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
                details={"reason": f"rollout_status_{rollout.status}"},
            )

        # Sandbox mode when task requests it and fleet is available
        if task.metadata.get("use_sandbox") and ctx.fleet is not None:
            return await self._grade_in_sandbox(task, rollout, ctx)

        # Safe in-process deterministic unit-test checker
        tests = task.metadata.get("tests") or []
        if not tests:
            expected = str(task.expected or "")
            ok = bool(expected) and expected in rollout.output
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=1.0 if ok else 0.0,
                status="ok",
                details={"mode": "in_process_exact"},
            )

        expr_src = _extract_code_expr(rollout.output)
        passed = 0
        errors: list[str] = []
        for idx, tc in enumerate(tests):
            inputs = tc.get("inputs", {})
            want = tc.get("expected")
            try:
                got = _safe_eval_expr(expr_src, inputs)
                if got == want:
                    passed += 1
            except Exception as exc:
                errors.append(f"case_{idx}:{exc}")

        score = passed / len(tests)
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=score,
            status="ok",
            details={
                "mode": "in_process_ast",
                "passed": passed,
                "total": len(tests),
                "errors": errors[:5],
            },
        )

    async def _grade_in_sandbox(
        self,
        task: TaskSpec,
        rollout: Rollout,
        ctx: EvalContext,
    ) -> Grade:
        assert ctx.fleet is not None
        image = self.image_requirements(task)[0] if self.image_requirements(task) else self.default_image
        nonce = secrets.token_hex(16)
        payload = {
            "nonce": nonce,
            "task_id": task.task_id,
            "candidate_output": rollout.output,
            "candidate_code": _extract_code_block(rollout.output),
            "candidate_expr": _extract_code_expr(rollout.output),
            "tests": task.metadata.get("tests") or [],
            "test_code": task.metadata.get("test_code"),
            "entrypoint": task.metadata.get("entrypoint"),
            "expected": task.expected,
            "timeout_s": max(1.0, float(ctx.exec_timeout_s) * 0.8),
        }
        stdin_payload = json.dumps(payload, separators=(",", ":"))
        cmd = ["python3", "-c", _CODE_SANDBOX_HARNESS]
        last_err: str | None = None
        for _ in range(ctx.max_grade_retries + 1):
            handle: SandboxHandle | None = None
            try:
                handle = await ctx.fleet.acquire(
                    image,
                    f"grade:{task.task_id}",
                    priority=ctx.grading_priority,
                    timeout=ctx.exec_timeout_s,
                )
                res = await ctx.fleet.exec(
                    handle,
                    cmd,
                    timeout=ctx.exec_timeout_s,
                    env={"TSARENA_GRADE": "1", "TSARENA_FAMILY": self.family},
                    stdin=stdin_payload,
                )
                if res.timed_out:
                    return Grade(
                        task_id=task.task_id,
                        family=self.family,
                        seat_id=rollout.seat_id,
                        score=0.0,
                        status="ok",
                        details={"mode": "sandbox", "timed_out": True},
                    )
                verdict = _parse_nonce_verdict(res.stdout, nonce) if res.exit_code == 0 else None
                if verdict is None:
                    return Grade(
                        task_id=task.task_id,
                        family=self.family,
                        seat_id=rollout.seat_id,
                        score=0.0,
                        status="ok",
                        details={
                            "mode": "sandbox",
                            "exit_code": res.exit_code,
                            "verdict_valid": False,
                        },
                    )
                raw_score = verdict.get("score")
                if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
                    score = max(0.0, min(1.0, float(raw_score)))
                else:
                    score = 1.0 if verdict.get("ok") is True else 0.0
                return Grade(
                    task_id=task.task_id,
                    family=self.family,
                    seat_id=rollout.seat_id,
                    score=score,
                    status="ok",
                    details={
                        "mode": "sandbox",
                        "exit_code": res.exit_code,
                        "passed": verdict.get("passed"),
                        "total": verdict.get("total"),
                        "timed_out": bool(verdict.get("timed_out", False)),
                    },
                )
            except (SandboxLost, PreemptedError, AcquireTimeoutError, SandboxFleetError) as exc:
                last_err = f"{type(exc).__name__}:{exc}"
            finally:
                if handle is not None and not handle.released:
                    try:
                        await ctx.fleet.release(handle)
                    except SandboxFleetError:
                        pass

        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=None,
            status="infra_error",
            details={"mode": "sandbox", "error": last_err},
        )


# --------------------------------------------------------------------------- IFEvalEnv
def check_ifeval_constraints(
    text: str,
    constraints: Mapping[str, Any],
) -> tuple[float, dict[str, bool]]:
    """Evaluate verifiable instruction-following constraints and return (score, per_check)."""
    results: dict[str, bool] = {}
    words = text.split()

    if "min_words" in constraints:
        results["min_words"] = len(words) >= int(constraints["min_words"])
    if "max_words" in constraints:
        results["max_words"] = len(words) <= int(constraints["max_words"])
    if "required_keywords" in constraints:
        lower = text.lower()
        kws = [str(k).lower() for k in constraints["required_keywords"]]
        results["required_keywords"] = all(k in lower for k in kws)
    if "forbidden_keywords" in constraints:
        lower = text.lower()
        kws = [str(k).lower() for k in constraints["forbidden_keywords"]]
        results["forbidden_keywords"] = all(k not in lower for k in kws)
    if constraints.get("json_format"):
        try:
            parsed = json.loads(text.strip())
            results["json_format"] = isinstance(parsed, (dict, list))
        except Exception:
            results["json_format"] = False
    if constraints.get("no_commas"):
        results["no_commas"] = "," not in text
    if constraints.get("all_caps"):
        alpha = [c for c in text if c.isalpha()]
        results["all_caps"] = bool(alpha) and all(c.isupper() for c in alpha)
    if "bullet_count" in constraints:
        bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[-*•]\s+\S", ln)]
        results["bullet_count"] = len(bullets) == int(constraints["bullet_count"])
    if "must_start_with" in constraints:
        results["must_start_with"] = text.strip().startswith(str(constraints["must_start_with"]))
    if "must_end_with" in constraints:
        results["must_end_with"] = text.strip().endswith(str(constraints["must_end_with"]))

    if not results:
        return 1.0, results
    score = sum(1 for v in results.values() if v) / len(results)
    return score, results


@register_env("ifeval")
class IFEvalEnv:
    """Verifiable instruction-following evaluation environment."""

    family = "ifeval"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 768,
            "sandbox_needed": False,
            "judge_calls": 0,
            "cpu_s": 0.02,
        }

    def image_requirements(self, task: TaskSpec) -> list[str]:
        return []

    async def rollout(
        self,
        task: TaskSpec,
        policy_client: PolicyClientProtocol,
        ctx: EvalContext,
    ) -> Rollout:
        rollout_id = f"{ctx.epoch_id}:{ctx.seat_id}:{task.task_id}"
        resp = await policy_client.generate(
            ctx.seat_id,
            task.prompt,
            rollout_id=rollout_id,
            family=self.family,
            turn=0,
            max_tokens=int(task.metadata.get("max_tokens", 768)),
            metadata={
                "task_id": task.task_id,
                "constraints": task.metadata.get("constraints") or task.expected or {},
                "difficulty": task.difficulty,
            },
        )
        return Rollout(
            task_id=task.task_id,
            family=self.family,
            seat_id=ctx.seat_id,
            output=resp.text,
            turns=1,
            status="ok",
            tokens_used=resp.tokens,
            latency_s=resp.latency_s,
            engine_id=resp.engine_id,
        )

    async def grade(
        self,
        task: TaskSpec,
        rollout: Rollout,
        ctx: EvalContext,
    ) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
                details={"reason": f"rollout_status_{rollout.status}"},
            )
        constraints = task.metadata.get("constraints")
        if not isinstance(constraints, Mapping):
            constraints = task.expected if isinstance(task.expected, Mapping) else {}
        score, checks = check_ifeval_constraints(rollout.output, constraints)
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=score,
            status="ok",
            details={"checks": checks},
        )
