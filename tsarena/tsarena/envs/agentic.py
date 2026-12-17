"""Containerized multi-turn agentic evaluation environments.

Implements SWEEnv, TerminalEnv, and PrimeRLEnv over ``SandboxFleetProtocol``:
  - Multi-turn tool-call loop with command-log recording.
  - On ``SandboxLost`` / ``PreemptedError``: replays the command log on a fresh
    sandbox (bounded retries), falling back to a turn-0 restart.
  - ``grade()`` acquires a separate grading container on the ``grading`` lane.
  - Infrastructure failures after retries always return ``status="infra_error"``
    (never a 0.0 score or seat disqualification).
"""

from __future__ import annotations

import asyncio
from typing import Any

from .base import (
    EnvAdapter,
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


class _BaseContainerAgenticEnv:
    """Shared multi-turn sandbox rollout + separate-container grading harness."""

    family: str = "agentic"
    default_image: str = "tsarena/agentic-base:v1"
    default_turns: int = 3
    gpu_tokens_est: int = 2400
    cpu_s_est: float = 8.0

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": self.gpu_tokens_est,
            "sandbox_needed": True,
            "judge_calls": 0,
            "cpu_s": self.cpu_s_est,
        }

    def image_requirements(self, task: TaskSpec) -> list[str]:
        if task.images:
            return list(task.images)
        return [self.default_image]

    def _default_turn_command(self, task: TaskSpec, turn: int, policy_text: str) -> str:
        """Build the sandbox command for a turn from policy output or fallback."""
        for line in policy_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("CMD:"):
                return stripped[4:].strip()
        return f"step_{turn}:{policy_text.strip()[:120]}"

    def _grading_command(self, task: TaskSpec, rollout: Rollout) -> str:
        """Build the verification command executed inside the fresh grading container."""
        expected = str(task.expected or "PASS")
        return f"grade:{self.family}:{task.task_id}:expected={expected}:output={rollout.output.strip()[:200]}"

    async def _safe_release(self, fleet: Any, handle: SandboxHandle | None) -> None:
        if handle is not None and not handle.released:
            try:
                await fleet.release(handle)
            except SandboxFleetError:
                pass

    async def _replay_on_fresh_sandbox(
        self,
        fleet: Any,
        image: str,
        task_id: str,
        command_log: list[str],
        ctx: EvalContext,
    ) -> SandboxHandle:
        """Acquire a fresh sandbox and replay recorded commands in order."""
        handle = await fleet.acquire(
            image,
            task_id,
            priority=ctx.rollout_priority,
            timeout=ctx.exec_timeout_s,
        )
        try:
            for cmd in command_log:
                if ctx.perturber is not None:
                    await ctx.perturber.perturb("agentic.replay.before_exec")
                res = await fleet.exec(handle, cmd, timeout=ctx.exec_timeout_s)
                if res.timed_out:
                    raise SandboxLost(
                        handle.pod_id,
                        handle.container_id,
                        "replay_timeout",
                        fault_id=res.fault_id,
                    )
                if res.exit_code == 137:
                    raise SandboxLost(
                        handle.pod_id,
                        handle.container_id,
                        "replay_oom",
                        fault_id=res.fault_id,
                    )
            return handle
        except BaseException:
            await self._safe_release(fleet, handle)
            raise

    async def rollout(
        self,
        task: TaskSpec,
        policy_client: PolicyClientProtocol,
        ctx: EvalContext,
    ) -> Rollout:
        fleet = ctx.fleet
        if fleet is None:
            return Rollout(
                task_id=task.task_id,
                family=self.family,
                seat_id=ctx.seat_id,
                output="",
                status="infra_error",
                error="no_sandbox_fleet",
            )

        image = self.image_requirements(task)[0]
        max_turns = int(task.metadata.get("max_turns", self.default_turns))
        rollout_id = f"{ctx.epoch_id}:{ctx.seat_id}:{task.task_id}"
        retries = 0
        replays = 0
        restarts = 0
        tokens_used = 0
        latency_s = 0.0
        engine_id = ""
        last_error: str | None = None
        pending_fault_ids: list[str] = []

        def _resolve_faults(outcome: str) -> None:
            if ctx.on_fault_resolved is not None:
                for fid in pending_fault_ids:
                    ctx.on_fault_resolved(fid, outcome)
            pending_fault_ids.clear()

        try:
            for restart_attempt in range(ctx.max_restart_retries + 1):
                if restart_attempt > 0:
                    restarts += 1
                    retries += 1

                command_log: list[str] = []
                outputs: list[str] = []
                observation = task.prompt
                handle: SandboxHandle | None = None
                restart_needed = False

                try:
                    handle = await fleet.acquire(
                        image,
                        task.task_id,
                        priority=ctx.rollout_priority,
                        timeout=ctx.exec_timeout_s,
                    )
                except (SandboxLost, PreemptedError, AcquireTimeoutError, SandboxFleetError) as exc:
                    fid = getattr(exc, "fault_id", None)
                    if fid:
                        pending_fault_ids.append(fid)
                    if ctx.on_infra_wait is not None:
                        ctx.on_infra_wait(0.0)
                    last_error = f"acquire_failed:{type(exc).__name__}:{exc}"
                    continue

                try:
                    turn = 0
                    while turn < max_turns:
                        resp = await policy_client.generate(
                            ctx.seat_id,
                            observation,
                            rollout_id=rollout_id,
                            family=self.family,
                            turn=turn,
                            max_tokens=int(task.metadata.get("max_tokens", 1024)),
                            metadata={
                                "task_id": task.task_id,
                                "expected": task.expected,
                                "difficulty": task.difficulty,
                                "family": self.family,
                                "turn": turn,
                                "max_turns": max_turns,
                            },
                        )
                        tokens_used += resp.tokens
                        latency_s += resp.latency_s
                        if resp.engine_id:
                            engine_id = resp.engine_id

                        cmd = self._default_turn_command(task, turn, resp.text)
                        outputs.append(resp.text)

                        # Execute turn command; on SandboxLost/PreemptedError replay command_log
                        # on a fresh sandbox up to ctx.max_replay_retries before falling back to
                        # a full turn-0 restart.
                        exec_ok = False
                        replay_attempts = 0
                        while not exec_ok:
                            if handle is None:
                                if replay_attempts >= ctx.max_replay_retries:
                                    restart_needed = True
                                    break
                                replay_attempts += 1
                                replays += 1
                                retries += 1
                                try:
                                    handle = await self._replay_on_fresh_sandbox(
                                        fleet,
                                        image,
                                        task.task_id,
                                        command_log,
                                        ctx,
                                    )
                                except (
                                    SandboxLost,
                                    PreemptedError,
                                    AcquireTimeoutError,
                                    SandboxFleetError,
                                ) as replay_exc:
                                    fid = getattr(replay_exc, "fault_id", None)
                                    if fid:
                                        pending_fault_ids.append(fid)
                                    last_error = f"replay_failed:{type(replay_exc).__name__}:{replay_exc}"
                                    handle = None
                                    continue
                            try:
                                if ctx.perturber is not None:
                                    await ctx.perturber.perturb("agentic.rollout.before_exec")
                                res = await fleet.exec(handle, cmd, timeout=ctx.exec_timeout_s)
                                if res.timed_out:
                                    raise SandboxLost(
                                        handle.pod_id,
                                        handle.container_id,
                                        "exec_timeout",
                                        fault_id=res.fault_id,
                                    )
                                if res.exit_code == 137:
                                    raise SandboxLost(
                                        handle.pod_id,
                                        handle.container_id,
                                        "container_oom",
                                        fault_id=res.fault_id,
                                    )
                                command_log.append(cmd)
                                observation = (
                                    f"turn={turn} exit={res.exit_code} stdout={res.stdout[:256]}"
                                )
                                exec_ok = True
                            except (SandboxLost, PreemptedError) as exc:
                                fid = getattr(exc, "fault_id", None)
                                if fid:
                                    pending_fault_ids.append(fid)
                                if ctx.on_infra_wait is not None:
                                    ctx.on_infra_wait(0.0)
                                last_error = f"exec_lost:{type(exc).__name__}:{exc}"
                                await self._safe_release(fleet, handle)
                                handle = None
                                if replay_attempts >= ctx.max_replay_retries:
                                    restart_needed = True
                                    break

                        if restart_needed:
                            break
                        turn += 1
                        if "DONE" in resp.text:
                            break

                    if not restart_needed:
                        _resolve_faults("recovered")
                        return Rollout(
                            task_id=task.task_id,
                            family=self.family,
                            seat_id=ctx.seat_id,
                            output=outputs[-1] if outputs else "",
                            turns=turn,
                            command_log=command_log,
                            status="ok",
                            tokens_used=tokens_used,
                            latency_s=latency_s,
                            engine_id=engine_id,
                            retries=retries,
                            metadata={
                                "replays": replays,
                                "restarts": restarts,
                                "image": image,
                            },
                        )
                finally:
                    await self._safe_release(fleet, handle)

            _resolve_faults("absorbed_infra_error")
            return Rollout(
                task_id=task.task_id,
                family=self.family,
                seat_id=ctx.seat_id,
                output="",
                turns=0,
                command_log=[],
                status="infra_error",
                tokens_used=tokens_used,
                latency_s=latency_s,
                engine_id=engine_id,
                retries=retries,
                error=last_error or "rollout_infra_exhausted",
                metadata={"replays": replays, "restarts": restarts, "image": image},
            )
        except asyncio.CancelledError:
            _resolve_faults(ctx.cancel_outcome() if ctx.cancel_outcome is not None else "trimmed")
            raise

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
                details={"reason": f"rollout_status_{rollout.status}", "error": rollout.error},
            )

        fleet = ctx.fleet
        if fleet is None:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error",
                details={"reason": "no_sandbox_fleet"},
            )

        image = self.image_requirements(task)[0]
        grade_cmd = self._grading_command(task, rollout)
        last_error: str | None = None
        retries = 0
        pending_fault_ids: list[str] = []

        def _resolve_faults(outcome: str) -> None:
            if ctx.on_fault_resolved is not None:
                for fid in pending_fault_ids:
                    ctx.on_fault_resolved(fid, outcome)
            pending_fault_ids.clear()

        try:
            for attempt in range(ctx.max_grade_retries + 1):
                if attempt > 0:
                    retries += 1
                handle: SandboxHandle | None = None
                try:
                    handle = await fleet.acquire(
                        image,
                        f"grade:{task.task_id}",
                        priority=ctx.grading_priority,
                        timeout=ctx.exec_timeout_s,
                    )
                    res = await fleet.exec(
                        handle,
                        grade_cmd,
                        timeout=ctx.exec_timeout_s,
                        env={"TSARENA_GRADE": "1", "TSARENA_FAMILY": self.family},
                    )
                    if res.timed_out or res.exit_code == 137:
                        raise SandboxLost(
                            handle.pod_id,
                            handle.container_id,
                            "grade_timeout" if res.timed_out else "grade_oom",
                            fault_id=res.fault_id,
                        )
                    passed = self._interpret_grade_result(task, rollout, res.exit_code, res.stdout)
                    _resolve_faults("recovered")
                    return Grade(
                        task_id=task.task_id,
                        family=self.family,
                        seat_id=rollout.seat_id,
                        score=1.0 if passed else 0.0,
                        status="ok",
                        details={
                            "grading_pod": handle.pod_id,
                            "grading_container": handle.container_id,
                            "exit_code": res.exit_code,
                            "retries": retries,
                        },
                    )
                except (SandboxLost, PreemptedError, AcquireTimeoutError, SandboxFleetError) as exc:
                    fid = getattr(exc, "fault_id", None)
                    if fid:
                        pending_fault_ids.append(fid)
                    if ctx.on_infra_wait is not None:
                        ctx.on_infra_wait(0.0)
                    last_error = f"{type(exc).__name__}:{exc}"
                finally:
                    await self._safe_release(fleet, handle)

            # NEVER assign 0.0 on infrastructure failure!
            _resolve_faults("absorbed_infra_error")
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error",
                details={"reason": "grading_infra_exhausted", "error": last_error, "retries": retries},
            )
        except asyncio.CancelledError:
            _resolve_faults(ctx.cancel_outcome() if ctx.cancel_outcome is not None else "trimmed")
            raise

    def _interpret_grade_result(
        self,
        task: TaskSpec,
        rollout: Rollout,
        exit_code: int,
        stdout: str,
    ) -> bool:
        expected = str(task.expected or "PASS")
        if "GRADE_PASS" in stdout:
            return True
        if "GRADE_FAIL" in stdout:
            return False
        return exit_code == 0 and expected in rollout.output


@register_env("swe")
class SWEEnv(_BaseContainerAgenticEnv):
    """Software engineering multi-turn repo-patching & pytest grading env."""

    family = "swe"
    default_image = "tsarena/swe-repo:v1"
    default_turns = 4
    gpu_tokens_est = 4096
    cpu_s_est = 12.0


@register_env("terminal")
class TerminalEnv(_BaseContainerAgenticEnv):
    """Interactive shell / terminal multi-turn task & state-check grading env."""

    family = "terminal"
    default_image = "tsarena/terminal-bench:v1"
    default_turns = 3
    gpu_tokens_est = 2048
    cpu_s_est = 6.0


@register_env("primerl")
class PrimeRLEnv(_BaseContainerAgenticEnv):
    """Multi-turn RL environment interaction & episode-verification grading env."""

    family = "primerl"
    default_image = "tsarena/primerl-env:v1"
    default_turns = 4
    gpu_tokens_est = 3072
    cpu_s_est = 9.0
