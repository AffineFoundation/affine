"""Unit tests for all evaluation env families and weighted multi-family mixing."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

import pytest

from tsarena.envs import (
    CodeVerifierEnv,
    EvalContext,
    ExecResult,
    FamilyMixConfig,
    Grade,
    IFEvalEnv,
    MathEnv,
    PolicyResponse,
    PreemptedError,
    PrimeRLEnv,
    Rollout,
    SWEEnv,
    SandboxHandle,
    SandboxLost,
    StructuredOutputEnv,
    TaskSpec,
    TerminalEnv,
    ToolUseEnv,
    math_equivalent,
    score_mixed_cohort,
)


class _ScriptedPolicy:
    def __init__(self, responses: list[str] | Callable[[int], str]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, int]] = []

    async def generate(
        self,
        seat_id: str,
        prompt: str,
        *,
        rollout_id: str,
        family: str,
        turn: int = 0,
        max_tokens: int = 1024,
        metadata: Mapping[str, Any] | None = None,
    ) -> PolicyResponse:
        self.calls.append((rollout_id, turn))
        if callable(self._responses):
            text = self._responses(turn)
        else:
            text = self._responses[min(turn, len(self._responses) - 1)]
        return PolicyResponse(text=text, tokens=32, latency_s=0.1, engine_id="eng-0")


class _ScriptedFleet:
    """Minimal fleet that scripts SandboxLost/PreemptedError and tracks leaks + priorities."""

    def __init__(
        self,
        *,
        fail_exec_on_calls: dict[int, Exception] | None = None,
        fail_grading_always: bool = False,
        grade_stdout: str = "GRADE_PASS",
    ) -> None:
        self.fail_exec_on_calls = dict(fail_exec_on_calls or {})
        self.fail_grading_always = fail_grading_always
        self.grade_stdout = grade_stdout
        self.exec_call_count = 0
        self.acquire_log: list[tuple[str, str, str]] = []
        self.exec_log: list[tuple[str, str]] = []
        self.live_handles: set[str] = set()
        self._seq = 0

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
        self.acquire_log.append((image, task_id, priority))
        if priority == "grading" and self.fail_grading_always:
            raise SandboxLost("pod-grade-dead", cid, "grading_pod_killed")
        self.live_handles.add(hid)
        return SandboxHandle(
            handle_id=hid,
            pod_id="pod-grade" if priority == "grading" else "pod-eval",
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
        self.exec_call_count += 1
        cmd_s = cmd if isinstance(cmd, str) else " ".join(cmd)
        self.exec_log.append((handle.container_id, cmd_s))
        if self.exec_call_count in self.fail_exec_on_calls:
            raise self.fail_exec_on_calls[self.exec_call_count]
        if handle.priority == "grading":
            if stdin:
                try:
                    spec = json.loads(stdin)
                    nonce = spec.get("nonce")
                    if nonce:
                        passed = self.grade_stdout == "GRADE_PASS"
                        verdict = {"status": "ok", "ok": passed, "score": 1.0 if passed else 0.0}
                        return ExecResult(
                            stdout=f"TSARENA_VERDICT:{nonce}:{json.dumps(verdict)}",
                            stderr="",
                            exit_code=0,
                            duration_s=0.05,
                        )
                except Exception:
                    pass
            return ExecResult(stdout=self.grade_stdout, stderr="", exit_code=0, duration_s=0.05)
        return ExecResult(stdout="ok", stderr="", exit_code=0, duration_s=0.05)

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


def test_agentic_replay_and_separate_grading_container() -> None:
    async def _run() -> None:
        # Call 1 (turn 0) succeeds on c-1; call 2 (turn 1) raises SandboxLost ->
        # replays turn-0 command on fresh c-2, then executes turn 1 and turn 2.
        fleet = _ScriptedFleet(
            fail_exec_on_calls={2: SandboxLost("pod-eval", "c-1", "pod_killed")},
            grade_stdout="GRADE_PASS",
        )
        policy = _ScriptedPolicy(["CMD:edit_a", "CMD:edit_b", "CMD:pytest PASS DONE"])
        task = TaskSpec(task_id="swe-1", family="swe", prompt="fix bug", expected="PASS", metadata={"max_turns": 3})
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet)
        env = SWEEnv()

        rollout = await env.rollout(task, policy, ctx)
        assert rollout.status == "ok"
        assert rollout.turns == 3
        assert rollout.command_log == ["edit_a", "edit_b", "pytest PASS DONE"]
        assert rollout.metadata["replays"] == 1
        assert rollout.metadata["restarts"] == 0
        # Verify turn-0 command was replayed on c-2
        c2_cmds = [cmd for cid, cmd in fleet.exec_log if cid == "c-2"]
        assert c2_cmds == ["edit_a", "edit_b", "pytest PASS DONE"]

        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "ok"
        assert grade.score == 1.0
        # Verify grading used a separate container on grading lane
        assert fleet.acquire_log[-1][2] == "grading"
        assert grade.details["grading_container"] != "c-2"
        # Zero leaked containers
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


def test_agentic_fallback_to_turn0_restart_and_infra_error_never_zero() -> None:
    async def _run() -> None:
        # Fail exec on calls 2, 3, 4 (exhausting 2 replay retries) -> triggers turn-0 restart!
        fleet = _ScriptedFleet(
            fail_exec_on_calls={
                2: PreemptedError("h-1", "preempted"),
                3: SandboxLost("pod-eval", "c-2", "lost_during_replay"),
                4: SandboxLost("pod-eval", "c-3", "lost_during_replay_2"),
            },
            fail_grading_always=True,
        )
        policy = _ScriptedPolicy(["CMD:step0", "CMD:step1 DONE"])
        task = TaskSpec(task_id="term-1", family="terminal", prompt="do shell", expected="PASS", metadata={"max_turns": 2})
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, max_replay_retries=2, max_restart_retries=1, max_grade_retries=1)
        env = TerminalEnv()

        rollout = await env.rollout(task, policy, ctx)
        assert rollout.status == "ok"
        assert rollout.metadata["restarts"] == 1
        assert len(fleet.live_handles) == 0

        # Grading pod always dies -> MUST return infra_error with score=None, NEVER 0.0!
        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "infra_error"
        assert grade.score is None
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


def test_primerl_env_rollout_and_grade() -> None:
    async def _run() -> None:
        fleet = _ScriptedFleet(grade_stdout="GRADE_PASS")
        policy = _ScriptedPolicy(["CMD:act_left", "CMD:act_right PASS DONE"])
        task = TaskSpec(task_id="prl-1", family="primerl", prompt="solve grid", expected="PASS")
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet)
        env = PrimeRLEnv()
        rollout = await env.rollout(task, policy, ctx)
        grade = await env.grade(task, rollout, ctx)
        assert rollout.status == "ok"
        assert grade.status == "ok" and grade.score == 1.0
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


def test_math_env_equivalence() -> None:
    assert math_equivalent("0.5", "1/2")
    assert math_equivalent("\\frac{3}{6}", "0.5")
    assert math_equivalent("1,000", "1000")
    assert math_equivalent("-\\frac{2}{4}", "-0.5")
    assert not math_equivalent("0.51", "1/2")

    async def _run() -> None:
        env = MathEnv()
        task = TaskSpec(task_id="m1", family="math", prompt="compute 1/2", expected="1/2")
        ctx = EvalContext(seat_id="s1", epoch_id=1)
        policy = _ScriptedPolicy(["Working... therefore $\\boxed{0.5}$."])
        r = await env.rollout(task, policy, ctx)
        g = await env.grade(task, r, ctx)
        assert g.status == "ok" and g.score == 1.0

        bad_policy = _ScriptedPolicy(["\\boxed{0.75}"])
        r2 = await env.rollout(task, bad_policy, ctx)
        g2 = await env.grade(task, r2, ctx)
        assert g2.status == "ok" and g2.score == 0.0

    asyncio.run(_run())


def test_code_verifier_env_in_process_and_sandbox() -> None:
    async def _run() -> None:
        env = CodeVerifierEnv()
        task = TaskSpec(
            task_id="c1",
            family="code",
            prompt="square x",
            expected="x * x",
            metadata={"tests": [{"inputs": {"x": 3}, "expected": 9}, {"inputs": {"x": -4}, "expected": 16}]},
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1)
        r = await env.rollout(task, _ScriptedPolicy(["def f(x):\n    return x * x"]), ctx)
        g = await env.grade(task, r, ctx)
        assert g.status == "ok" and g.score == 1.0

        r_partial = await env.rollout(task, _ScriptedPolicy(["EXPR: x * 3"]), ctx)
        g_partial = await env.grade(task, r_partial, ctx)
        assert g_partial.status == "ok" and g_partial.score == 0.5

        # Sandbox mode
        fleet = _ScriptedFleet(grade_stdout="GRADE_PASS")
        sb_task = TaskSpec(task_id="c2", family="code", prompt="pass", expected="PASS", metadata={"use_sandbox": True})
        ctx_sb = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet)
        r_sb = await env.rollout(sb_task, _ScriptedPolicy(["PASS"]), ctx_sb)
        g_sb = await env.grade(sb_task, r_sb, ctx_sb)
        assert g_sb.status == "ok" and g_sb.score == 1.0
        assert len(fleet.live_handles) == 0

    asyncio.run(_run())


def test_ifeval_env_constraints() -> None:
    async def _run() -> None:
        env = IFEvalEnv()
        task = TaskSpec(
            task_id="if1",
            family="ifeval",
            prompt="follow rules",
            metadata={
                "constraints": {
                    "min_words": 4,
                    "max_words": 10,
                    "required_keywords": ["alpha", "beta"],
                    "no_commas": True,
                }
            },
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1)
        r_ok = await env.rollout(task, _ScriptedPolicy(["alpha and beta work well together"]), ctx)
        g_ok = await env.grade(task, r_ok, ctx)
        assert g_ok.status == "ok" and g_ok.score == 1.0

        r_bad = await env.rollout(task, _ScriptedPolicy(["alpha, only"]), ctx)
        g_bad = await env.grade(task, r_bad, ctx)
        assert g_bad.status == "ok" and g_bad.score is not None and g_bad.score < 1.0

    asyncio.run(_run())


def test_structured_output_and_tool_use_envs() -> None:
    async def _run() -> None:
        so_env = StructuredOutputEnv()
        so_task = TaskSpec(
            task_id="so1",
            family="structured_output",
            prompt="return json",
            metadata={"schema": {"fields": {"name": "str", "count": "int"}, "enums": {"status": ["ok", "err"]}}},
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1)
        r = await so_env.rollout(so_task, _ScriptedPolicy(['{"name": "x", "count": 3, "status": "ok"}']), ctx)
        g = await so_env.grade(so_task, r, ctx)
        assert g.status == "ok" and g.score == 1.0

        tu_env = ToolUseEnv()
        tu_task = TaskSpec(
            task_id="tu1",
            family="tool_use",
            prompt="call search",
            expected={"tool": "search", "args": {"query": "sn120", "limit": 5}},
        )
        r2 = await tu_env.rollout(tu_task, _ScriptedPolicy(['{"tool": "search", "args": {"query": "sn120", "limit": 5}}']), ctx)
        g2 = await tu_env.grade(tu_task, r2, ctx)
        assert g2.status == "ok" and g2.score == 1.0

    asyncio.run(_run())


def test_weighted_multi_family_mixing_common_tasks_and_normalization() -> None:
    grades = [
        # math: t1 common, t2 has infra_error on s2 -> must be dropped from common set!
        Grade("m1", "math", "s1", 1.0, "ok"),
        Grade("m1", "math", "s2", 0.0, "ok"),
        Grade("m2", "math", "s1", 0.0, "ok"),
        Grade("m2", "math", "s2", None, "infra_error"),
        # swe: t1 common
        Grade("s1_t", "swe", "s1", 0.2, "ok"),
        Grade("s1_t", "swe", "s2", 0.8, "ok"),
    ]
    mix = FamilyMixConfig(
        weights={"math": 0.7, "swe": 0.3},
        tasks_per_family={"math": 2, "swe": 1},
        normalization="zscore",
    )
    res = score_mixed_cohort(grades, ["s1", "s2"], mix)
    assert res.common_tasks_by_family["math"] == ["m1"]
    assert res.dropped_tasks_by_family["math"] == ["m2"]
    assert res.common_tasks_by_family["swe"] == ["s1_t"]
    # s1 wins math (+1 z) with weight 0.7, loses swe (-1 z) with weight 0.3 -> +0.4 vs -0.4
    assert res.composite_scores["s1"] > res.composite_scores["s2"]
    assert pytest.approx(res.composite_scores["s1"], abs=1e-6) == 0.4
    assert pytest.approx(res.composite_scores["s2"], abs=1e-6) == -0.4

    # Rank normalization check
    mix_rank = FamilyMixConfig(weights={"math": 0.7, "swe": 0.3}, tasks_per_family={"math": 2, "swe": 1}, normalization="rank")
    res_rank = score_mixed_cohort(grades, ["s1", "s2"], mix_rank)
    assert pytest.approx(res_rank.composite_scores["s1"], abs=1e-6) == 0.7
    assert pytest.approx(res_rank.composite_scores["s2"], abs=1e-6) == 0.3
