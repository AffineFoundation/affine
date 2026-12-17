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
import json
import secrets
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
from .verifiers import _parse_nonce_verdict


_AGENTIC_SANDBOX_HARNESS = r"""
import json
import os
import subprocess
import sys

def _emit(nonce, payload):
    sys.stdout.write("TSARENA_VERDICT:" + nonce + ":" + json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def _run_step(cmd, cwd, env, timeout_s):
    if isinstance(cmd, list):
        argv = [str(x) for x in cmd]
    else:
        argv = ["/bin/sh", "-c", str(cmd)]
    return subprocess.run(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
    )

def main():
    spec = json.loads(sys.stdin.read())
    nonce = str(spec["nonce"])
    workdir = spec.get("workdir") or os.getcwd()
    if workdir:
        os.makedirs(workdir, exist_ok=True)
    timeout_s = float(spec.get("timeout_s") or 30.0)
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"}

    # 1. Optional setup commands
    for cmd in spec.get("setup_commands") or []:
        try:
            _run_step(cmd, workdir, clean_env, timeout_s)
        except subprocess.TimeoutExpired:
            _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "timed_out": True, "stage": "setup"})
            return

    # 2. Replay rollout command_log to reconstruct workspace state in fresh grading container
    for cmd in spec.get("command_log") or []:
        try:
            _run_step(cmd, workdir, clean_env, timeout_s)
        except subprocess.TimeoutExpired:
            _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "timed_out": True, "stage": "replay"})
            return

    # 3. Apply hidden test files & optional test patch AFTER replay (candidate cannot tamper)
    hidden_files = spec.get("hidden_files") or {}
    for rel_path, content in hidden_files.items():
        full = rel_path if os.path.isabs(rel_path) else os.path.join(workdir, rel_path)
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(str(content))

    test_patch = spec.get("test_patch")
    if test_patch:
        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=workdir,
            env=clean_env,
            input=str(test_patch).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "stage": "test_patch", "returncode": proc.returncode})
            return

    # 4. Run real verification (test_command and/or expected_files)
    test_command = spec.get("test_command")
    expected_files = spec.get("expected_files") or {}
    if not test_command and not expected_files:
        _emit(nonce, {
            "status": "no_grader",
            "ok": False,
            "score": None,
            "reason": "unconfigured_agentic_grader",
        })
        return

    if test_command:
        try:
            proc = _run_step(test_command, workdir, clean_env, timeout_s)
        except subprocess.TimeoutExpired:
            _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "timed_out": True, "stage": "test"})
            return
        if proc.returncode != 0:
            _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "stage": "test", "returncode": proc.returncode})
            return

    if expected_files:
        for rel_path, expected_val in expected_files.items():
            full = rel_path if os.path.isabs(rel_path) else os.path.join(workdir, rel_path)
            if not os.path.exists(full):
                _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "stage": "expected_files", "missing": rel_path})
                return
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                actual = f.read()
            if isinstance(expected_val, dict) and "contains" in expected_val:
                if str(expected_val["contains"]) not in actual:
                    _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "stage": "expected_files", "mismatch": rel_path})
                    return
            elif actual.strip() != str(expected_val).strip():
                _emit(nonce, {"status": "ok", "ok": False, "score": 0.0, "stage": "expected_files", "mismatch": rel_path})
                return

    _emit(nonce, {"status": "ok", "ok": True, "score": 1.0})

if __name__ == "__main__":
    main()
"""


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

    def _build_grade_spec(
        self,
        task: TaskSpec,
        rollout: Rollout,
        nonce: str,
        ctx: EvalContext,
    ) -> tuple[list[str], str, dict[str, str]]:
        """Build argv, stdin JSON payload, and env for the fresh grading container.

        Never interpolates untrusted model output into a shell command string.
        Subclasses may override this hook to customize per-family grading.
        """
        payload = {
            "nonce": nonce,
            "family": self.family,
            "task_id": task.task_id,
            "command_log": list(rollout.command_log),
            "output": rollout.output,
            "setup_commands": list(task.metadata.get("setup_commands") or []),
            "hidden_files": dict(task.metadata.get("hidden_files") or {}),
            "test_patch": task.metadata.get("test_patch"),
            "test_command": task.metadata.get("test_command"),
            "expected_files": dict(task.metadata.get("expected_files") or {}),
            "expected": task.expected,
            "workdir": task.metadata.get("workdir"),
            "timeout_s": max(1.0, float(ctx.exec_timeout_s) * 0.8),
        }
        cmd = ["python3", "-c", _AGENTIC_SANDBOX_HARNESS]
        env = {"TSARENA_GRADE": "1", "TSARENA_FAMILY": self.family}
        return cmd, json.dumps(payload, separators=(",", ":")), env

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
        nonce = secrets.token_hex(16)
        grade_cmd, grade_stdin, grade_env = self._build_grade_spec(task, rollout, nonce, ctx)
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
                        env=grade_env,
                        stdin=grade_stdin,
                    )
                    if res.timed_out or res.exit_code == 137:
                        raise SandboxLost(
                            handle.pod_id,
                            handle.container_id,
                            "grade_timeout" if res.timed_out else "grade_oom",
                            fault_id=res.fault_id,
                        )
                    verdict = _parse_nonce_verdict(res.stdout, nonce) if res.exit_code == 0 else None
                    if verdict is not None and verdict.get("status") == "no_grader":
                        _resolve_faults("absorbed_infra_error")
                        return Grade(
                            task_id=task.task_id,
                            family=self.family,
                            seat_id=rollout.seat_id,
                            score=None,
                            status="infra_error",
                            details={
                                "reason": str(verdict.get("reason") or "unconfigured_agentic_grader"),
                                "grading_pod": handle.pod_id,
                                "grading_container": handle.container_id,
                                "retries": retries,
                            },
                        )
                    passed = self._interpret_grade_result(task, rollout, res.exit_code, res.stdout, nonce=nonce)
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
                            "verdict_valid": verdict is not None,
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
        *,
        nonce: str | None = None,
    ) -> bool:
        if exit_code != 0 or not nonce:
            return False
        verdict = _parse_nonce_verdict(stdout, nonce)
        if verdict is None:
            return False
        return verdict.get("ok") is True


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
