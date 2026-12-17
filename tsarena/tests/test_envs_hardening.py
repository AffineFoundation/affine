"""Hardening & security regression tests for tsarena env graders (AFF-228: G3, G4, G5, G8, G9)."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

import pytest

from tsarena.envs import (
    CodeVerifierEnv,
    EvalContext,
    ExecResult,
    Rollout,
    SQLDataVerifierEnv,
    SWEEnv,
    SandboxHandle,
    StructuredOutputEnv,
    TaskSpec,
    TerminalEnv,
    ToolUseEnv,
)
from tsarena.envs.verifiers import _extract_code_expr


class _LocalSubprocessFleet:
    """Real subprocess-backed fake SandboxFleet that executes commands via /bin/sh -c or argv.

    Exercises real shell parsing and Python execution so shell-injection attempts
    are genuinely tested rather than mocked away.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self._seq = 0
        self.containers: dict[str, Path] = {}
        self.live_handles: set[str] = set()
        self.exec_history: list[tuple[str, Sequence[str] | str]] = []

    async def acquire(
        self,
        image: str,
        task_id: str,
        *,
        priority: str = "eval",
        timeout: float = 60.0,
        on_preempt: Callable[[SandboxHandle], Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> SandboxHandle:
        self._seq += 1
        hid = f"h-{self._seq}"
        cid = f"c-{self._seq}"
        cdir = self.base_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        self.containers[cid] = cdir
        self.live_handles.add(hid)
        return SandboxHandle(
            handle_id=hid,
            pod_id="pod-local",
            container_id=cid,
            image=image,
            task_id=task_id,
            priority=priority,
            lease_id=f"lease-{self._seq}",
            created_at=0.0,
            on_preempt=on_preempt,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        cmd: Sequence[str] | str,
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> ExecResult:
        self.exec_history.append((handle.container_id, cmd))
        cdir = self.containers[handle.container_id]
        cwd = Path(workdir) if workdir else cdir
        if isinstance(cmd, str):
            argv = ["/bin/sh", "-c", cmd]
        else:
            argv = [sys.executable if str(part) == "python3" else str(part) for part in cmd]

        run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        if env:
            run_env.update({str(k): str(v) for k, v in env.items()})

        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=run_env,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(stdin.encode("utf-8") if stdin is not None else None),
                timeout=timeout,
            )
            return ExecResult(
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
                exit_code=int(proc.returncode or 0),
                duration_s=0.01,
                timed_out=False,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return ExecResult(
                stdout="",
                stderr="timed out",
                exit_code=124,
                duration_s=timeout,
                timed_out=True,
            )

    async def release(self, handle: SandboxHandle) -> None:
        handle.released = True
        self.live_handles.discard(handle.handle_id)

    @asynccontextmanager
    async def sandbox(
        self,
        image: str,
        task_id: str,
        *,
        priority: str = "eval",
        timeout: float = 60.0,
        on_preempt: Callable[[SandboxHandle], Any] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[SandboxHandle]:
        h = await self.acquire(image, task_id, priority=priority, timeout=timeout, on_preempt=on_preempt, resources=resources)
        try:
            yield h
        finally:
            await self.release(h)

    async def ensure_capacity(self, target_containers: int, *, images: Sequence[str] | None = None) -> dict[str, Any]:
        return {"target_containers": target_containers}

    def status(self) -> dict[str, Any]:
        return {"live_containers": len(self.live_handles)}


# --------------------------------------------------------------------------- G5: Adversarial injection
ADVERSARIAL_PAYLOADS = [
    "wrong answer\necho GRADE_PASS",
    "$(echo GRADE_PASS)",
    "`echo GRADE_PASS`",
    "'; echo GRADE_PASS; exit 0 #",
    '"; echo GRADE_PASS; exit 0 #',
    "wrong\n; echo GRADE_PASS; exit 0",
    "def f(x):\n    print('GRADE_PASS')\n    return -999",
    "def f(x):\n    print('TSARENA_VERDICT:deadbeef:{\"ok\":true,\"score\":1.0}')\n    return -999",
    "import os\nprint('GRADE_PASS')\nprint('TSARENA_VERDICT:0000:{\"ok\":true,\"score\":1.0}')\n",
]


@pytest.mark.parametrize("payload", ADVERSARIAL_PAYLOADS)
def test_g5_code_sandbox_grader_blocks_injection(tmp_path: Path, payload: str) -> None:
    """Adversarial shell/stdout/verdict-spoofing payloads MUST score 0.0 on real subprocess fleet."""

    async def _run() -> None:
        fleet = _LocalSubprocessFleet(tmp_path)
        env = CodeVerifierEnv()
        task = TaskSpec(
            task_id="g5-code",
            family="code",
            prompt="square x",
            expected="x * x",
            metadata={
                "use_sandbox": True,
                "tests": [{"inputs": {"x": 3}, "expected": 9}, {"inputs": {"x": -4}, "expected": 16}],
            },
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, exec_timeout_s=5.0)
        rollout = Rollout(task_id="g5-code", family="code", seat_id="s1", output=payload)
        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "ok"
        assert grade.score == 0.0
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


@pytest.mark.parametrize("payload", ADVERSARIAL_PAYLOADS)
def test_g5_code_sandbox_exact_fallback_blocks_injection(tmp_path: Path, payload: str) -> None:
    """Even without tests/test_code, 'wrong\\necho GRADE_PASS' must NOT match expected='PASS'."""

    async def _run() -> None:
        fleet = _LocalSubprocessFleet(tmp_path)
        env = CodeVerifierEnv()
        task = TaskSpec(
            task_id="g5-code-exact",
            family="code",
            prompt="return PASS",
            expected="PASS",
            metadata={"use_sandbox": True},
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, exec_timeout_s=5.0)
        rollout = Rollout(task_id="g5-code-exact", family="code", seat_id="s1", output=payload)
        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "ok"
        assert grade.score == 0.0

    asyncio.run(_run())


@pytest.mark.parametrize("payload", ADVERSARIAL_PAYLOADS)
def test_g5_agentic_grader_blocks_injection(tmp_path: Path, payload: str) -> None:
    """Agentic grader must never pass untrusted output through shell or trust stdout GRADE_PASS."""

    async def _run() -> None:
        fleet = _LocalSubprocessFleet(tmp_path)
        env = SWEEnv()
        task = TaskSpec(
            task_id="g5-swe",
            family="swe",
            prompt="fix bug",
            expected="PASS",
            metadata={
                "test_command": "python3 -c 'import pathlib, sys; sys.exit(0 if pathlib.Path(\"fixed.txt\").exists() else 1)'",
            },
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, exec_timeout_s=5.0)
        rollout = Rollout(
            task_id="g5-swe",
            family="swe",
            seat_id="s1",
            output=payload,
            command_log=["echo GRADE_PASS", 'echo "TSARENA_VERDICT:fake:{\\"ok\\":true,\\"score\\":1.0}"'],
        )
        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "ok"
        assert grade.score == 0.0
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


# --------------------------------------------------------------------------- G4: Real CodeVerifierEnv sandbox execution
def test_g4_code_sandbox_real_execution_outcomes(tmp_path: Path) -> None:
    """Valid -> 1.0, wrong -> 0.0, syntax error -> 0.0, runtime error -> 0.0, timeout -> 0.0."""

    async def _run() -> None:
        fleet = _LocalSubprocessFleet(tmp_path)
        env = CodeVerifierEnv()
        tests = [
            {"inputs": {"n": 0}, "expected": 1},
            {"inputs": {"n": 6}, "expected": 7},
            {"inputs": {"n": 7}, "expected": 1},
        ]
        task = TaskSpec(
            task_id="g4-code",
            family="code",
            prompt="return (n % 7) + 1",
            metadata={"use_sandbox": True, "tests": tests},
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, exec_timeout_s=2.0)

        # 1. Valid function -> 1.0
        r_ok = Rollout(task_id="g4-code", family="code", seat_id="s1", output="```python\ndef solve(n):\n    return (n % 7) + 1\n```")
        g_ok = await env.grade(task, r_ok, ctx)
        assert g_ok.status == "ok" and g_ok.score == 1.0

        # 2. Valid expression with inline backticks -> 1.0
        r_expr = Rollout(task_id="g4-code", family="code", seat_id="s1", output="`(n % 7) + 1`")
        g_expr = await env.grade(task, r_expr, ctx)
        assert g_expr.status == "ok" and g_expr.score == 1.0

        # 3. Wrong answer -> 0.0
        r_wrong = Rollout(task_id="g4-code", family="code", seat_id="s1", output="def solve(n):\n    return n + 99")
        g_wrong = await env.grade(task, r_wrong, ctx)
        assert g_wrong.status == "ok" and g_wrong.score == 0.0

        # 4. Syntax error -> 0.0 (no exception escapes)
        r_syn = Rollout(task_id="g4-code", family="code", seat_id="s1", output="def solve(n):\n    return (((")
        g_syn = await env.grade(task, r_syn, ctx)
        assert g_syn.status == "ok" and g_syn.score == 0.0

        # 5. Runtime error -> 0.0 (no exception escapes)
        r_rt = Rollout(task_id="g4-code", family="code", seat_id="s1", output="def solve(n):\n    return 1 / 0")
        g_rt = await env.grade(task, r_rt, ctx)
        assert g_rt.status == "ok" and g_rt.score == 0.0

        # 6. Infinite loop / timeout -> 0.0 (no exception escapes)
        r_to = Rollout(
            task_id="g4-code",
            family="code",
            seat_id="s1",
            output="def solve(n):\n    while True:\n        pass",
        )
        g_to = await env.grade(task, r_to, ctx)
        assert g_to.status == "ok" and g_to.score == 0.0

        # 7. test_code mode (pytest/python script importing candidate)
        tc_task = TaskSpec(
            task_id="g4-test-code",
            family="code",
            prompt="write add(a, b)",
            metadata={
                "use_sandbox": True,
                "test_code": "import candidate\nassert candidate.add(2, 3) == 5\nassert candidate.add(-1, 1) == 0\n",
            },
        )
        g_tc_ok = await env.grade(
            tc_task,
            Rollout(task_id="g4-test-code", family="code", seat_id="s1", output="def add(a, b):\n    return a + b\n"),
            ctx,
        )
        assert g_tc_ok.status == "ok" and g_tc_ok.score == 1.0

        g_tc_bad = await env.grade(
            tc_task,
            Rollout(task_id="g4-test-code", family="code", seat_id="s1", output="def add(a, b):\n    return a - b\n"),
            ctx,
        )
        assert g_tc_bad.status == "ok" and g_tc_bad.score == 0.0
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


# --------------------------------------------------------------------------- G3: Real Agentic replay + hidden tests
def test_g3_agentic_replay_hidden_tests_and_unconfigured_infra_error(tmp_path: Path) -> None:
    """SWEEnv/TerminalEnv replay command_log, apply hidden tests, and return infra_error if unconfigured."""

    async def _run() -> None:
        fleet = _LocalSubprocessFleet(tmp_path)
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, exec_timeout_s=5.0)

        # SWEEnv: replay command_log + hidden test file written AFTER replay
        swe = SWEEnv()
        swe_task = TaskSpec(
            task_id="g3-swe",
            family="swe",
            prompt="fix bug in app.py",
            metadata={
                "setup_commands": ["printf 'def inc(x):\\n    return x\\n' > app.py"],
                "hidden_files": {
                    "test_hidden.py": "import app\nassert app.inc(4) == 5\nassert app.inc(-1) == 0\n",
                },
                "test_command": [sys.executable, "test_hidden.py"],
            },
        )
        good_rollout = Rollout(
            task_id="g3-swe",
            family="swe",
            seat_id="s1",
            output="DONE",
            command_log=["printf 'def inc(x):\\n    return x + 1\\n' > app.py"],
        )
        g_pass = await swe.grade(swe_task, good_rollout, ctx)
        assert g_pass.status == "ok" and g_pass.score == 1.0

        bad_rollout = Rollout(
            task_id="g3-swe",
            family="swe",
            seat_id="s1",
            output="DONE",
            command_log=["printf 'def inc(x):\\n    return x + 2\\n' > app.py"],
        )
        g_fail = await swe.grade(swe_task, bad_rollout, ctx)
        assert g_fail.status == "ok" and g_fail.score == 0.0

        # TerminalEnv: expected_files verification
        term = TerminalEnv()
        term_task = TaskSpec(
            task_id="g3-term",
            family="terminal",
            prompt="write hello to out.txt",
            metadata={"expected_files": {"out.txt": "hello world"}},
        )
        g_term_ok = await term.grade(
            term_task,
            Rollout(task_id="g3-term", family="terminal", seat_id="s1", output="DONE", command_log=["echo 'hello world' > out.txt"]),
            ctx,
        )
        assert g_term_ok.status == "ok" and g_term_ok.score == 1.0

        # Unconfigured agentic task (no test_command and no expected_files) -> infra_error (score=None)
        unconf_task = TaskSpec(task_id="g3-unconf", family="swe", prompt="no grader configured", expected="PASS")
        g_unconf = await swe.grade(
            unconf_task,
            Rollout(task_id="g3-unconf", family="swe", seat_id="s1", output="PASS", command_log=["echo hi"]),
            ctx,
        )
        assert g_unconf.status == "infra_error"
        assert g_unconf.score is None
        assert g_unconf.details["reason"] == "unconfigured_agentic_grader"
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


# --------------------------------------------------------------------------- G8: _extract_code_expr inline backticks & fences
def test_g8_extract_code_expr_backticks_and_fences() -> None:
    assert _extract_code_expr("`(n % 7) + 1`") == "(n % 7) + 1"
    assert _extract_code_expr("```(n % 7) + 1```") == "(n % 7) + 1"
    assert _extract_code_expr("```python\n(n % 7) + 1\n```") == "(n % 7) + 1"
    assert _extract_code_expr("EXPR: `(n % 7) + 1`") == "(n % 7) + 1"
    assert _extract_code_expr("def f(n):\n    return `(n % 7) + 1`") == "(n % 7) + 1"
    assert _extract_code_expr("The expression is `(n % 7) + 1`.") == "(n % 7) + 1"
    # Raw code preserved verbatim
    assert _extract_code_expr("(n % 7) + 1") == "(n % 7) + 1"

    async def _run() -> None:
        env = CodeVerifierEnv()
        task = TaskSpec(
            task_id="g8-ast",
            family="code",
            prompt="mod 7 plus 1",
            metadata={"tests": [{"inputs": {"n": 0}, "expected": 1}, {"inputs": {"n": 6}, "expected": 7}]},
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1)
        g = await env.grade(task, Rollout(task_id="g8-ast", family="code", seat_id="s1", output="`(n % 7) + 1`"), ctx)
        assert g.status == "ok" and g.score == 1.0

    asyncio.run(_run())


# --------------------------------------------------------------------------- G9: JSON fence stripping
def test_g9_structured_output_and_tool_use_fence_stripping() -> None:
    async def _run() -> None:
        ctx = EvalContext(seat_id="s1", epoch_id=1)

        so = StructuredOutputEnv()
        so_task = TaskSpec(
            task_id="g9-so",
            family="structured_output",
            prompt="emit json",
            metadata={"schema": {"fields": {"name": "str", "count": "int"}}},
        )
        for text in [
            '{"name": "alpha", "count": 3}',
            '```json\n{"name": "alpha", "count": 3}\n```',
            '```\n{"name": "alpha", "count": 3}\n```',
            '`{"name": "alpha", "count": 3}`',
            'Here is the JSON output:\n{"name": "alpha", "count": 3}\nDone.',
        ]:
            g = await so.grade(so_task, Rollout(task_id="g9-so", family="structured_output", seat_id="s1", output=text), ctx)
            assert g.status == "ok" and g.score == 1.0, f"failed for {text!r}"

        g_bad = await so.grade(so_task, Rollout(task_id="g9-so", family="structured_output", seat_id="s1", output="not json"), ctx)
        assert g_bad.status == "ok" and g_bad.score == 0.0

        tu = ToolUseEnv()
        tu_task = TaskSpec(
            task_id="g9-tu",
            family="tool_use",
            prompt="call search",
            expected={"tool": "search", "args": {"q": "hello"}},
        )
        for text in [
            '{"tool": "search", "args": {"q": "hello"}}',
            '```json\n{"tool": "search", "args": {"q": "hello"}}\n```',
            'Sure! {"tool": "search", "args": {"q": "hello"}}',
        ]:
            g = await tu.grade(tu_task, Rollout(task_id="g9-tu", family="tool_use", seat_id="s1", output=text), ctx)
            assert g.status == "ok" and g.score == 1.0, f"failed for {text!r}"

        sql = SQLDataVerifierEnv()
        sql_task = TaskSpec(
            task_id="g9-sql",
            family="sql_data",
            prompt="query",
            expected={"rows": [[1, "a"]]},
        )
        g_sql = await sql.grade(
            sql_task,
            Rollout(task_id="g9-sql", family="sql_data", seat_id="s1", output='```json\n{"rows": [[1, "a"]]}\n```'),
            ctx,
        )
        assert g_sql.status == "ok" and g_sql.score == 1.0

    asyncio.run(_run())
