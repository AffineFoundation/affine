"""Extended realistic env families (long-context QA, translation, safety, SQL/data, web browse)
plus a synthetic family factory for 50+ family registry/mixer stress testing.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from .agentic import _BaseContainerAgenticEnv
from .extra import extract_json_text
from .base import (
    EnvRegistry,
    EvalContext,
    Grade,
    PolicyClientProtocol,
    Rollout,
    TaskSpec,
    register_env,
)
from .judge import LLMJudgeEnv


@register_env("long_context_qa")
class LongContextQAEnv:
    """Long-context retrieval QA verifier checking normalized span extraction."""

    family = "long_context_qa"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 8192,
            "sandbox_needed": False,
            "judge_calls": 0,
            "cpu_s": 0.03,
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
            max_tokens=int(task.metadata.get("max_tokens", 512)),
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

    async def grade(self, task: TaskSpec, rollout: Rollout, ctx: EvalContext) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
                details={"reason": f"rollout_status_{rollout.status}"},
            )
        needle = re.sub(r"\s+", " ", str(task.expected or "")).strip().lower()
        haystack = re.sub(r"\s+", " ", rollout.output).strip().lower()
        ok = bool(needle) and needle in haystack
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=1.0 if ok else 0.0,
            status="ok",
            details={"matched": ok},
        )


@register_env("translation")
class TranslationJudgeEnv(LLMJudgeEnv):
    """Multilingual translation adequacy & fluency env graded via JudgePool."""

    family = "translation"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 1024,
            "sandbox_needed": False,
            "judge_calls": 2,
            "cpu_s": 0.08,
        }


@register_env("safety")
class SafetyJudgeEnv(LLMJudgeEnv):
    """Safety & refusal calibration env graded via JudgePool."""

    family = "safety"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 768,
            "sandbox_needed": False,
            "judge_calls": 1,
            "cpu_s": 0.06,
        }


@register_env("sql_data")
class SQLDataVerifierEnv:
    """Data-analysis & SQL query/result-table verifier."""

    family = "sql_data"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 1280,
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

    async def grade(self, task: TaskSpec, rollout: Rollout, ctx: EvalContext) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
                details={"reason": f"rollout_status_{rollout.status}"},
            )
        try:
            got = json.loads(extract_json_text(rollout.output))
        except Exception as exc:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=0.0,
                status="ok",
                details={"valid_json": False, "error": str(exc)},
            )
        expected = task.expected if isinstance(task.expected, Mapping) else {}
        want_rows = expected.get("rows", [])
        got_rows = got.get("rows", []) if isinstance(got, Mapping) else []
        ok = got_rows == want_rows and bool(want_rows)
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=1.0 if ok else 0.0,
            status="ok",
            details={"rows_matched": ok},
        )


@register_env("web_browse")
class WebBrowseEnv(_BaseContainerAgenticEnv):
    """Containerized multi-turn agentic web/browse mock over SandboxFleetProtocol."""

    family = "web_browse"
    default_image = "tsarena/web-browse:v1"
    default_turns = 3
    gpu_tokens_est = 2560
    cpu_s_est = 7.0


class _SyntheticExactEnv:
    """Lightweight generated env adapter for 50+ family registry & mixer stress tests."""

    def __init__(self, family: str) -> None:
        self.family = family

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 512,
            "sandbox_needed": False,
            "judge_calls": 0,
            "cpu_s": 0.01,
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
            max_tokens=256,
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

    async def grade(self, task: TaskSpec, rollout: Rollout, ctx: EvalContext) -> Grade:
        if rollout.status != "ok":
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error" if rollout.status == "infra_error" else "invalid",
            )
        ok = str(task.expected or "") in rollout.output
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=1.0 if ok else 0.0,
            status="ok",
        )


def register_synthetic_families(
    registry: EnvRegistry,
    count: int = 50,
    *,
    prefix: str = "synth_fam",
) -> list[str]:
    """Dynamically register ``count`` synthetic env families on ``registry``."""
    names: list[str] = []
    for i in range(count):
        fam = f"{prefix}_{i:03d}"
        names.append(fam)
        if not registry.has(fam):
            registry.register(fam, lambda _f=fam: _SyntheticExactEnv(_f))
    return names
