"""Additional lightweight env families demonstrating pluggable registry breadth."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from .base import (
    EvalContext,
    Grade,
    PolicyClientProtocol,
    Rollout,
    TaskSpec,
    register_env,
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?[ \t]*\r?\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_text(text: str) -> str:
    """Extract JSON text from raw JSON, ```json ... ``` fences, inline backticks, or trivial prose."""
    stripped = text.strip()
    if not stripped:
        return stripped
    # 1. Raw JSON preserved directly
    try:
        json.loads(stripped)
        return stripped
    except Exception:
        pass
    # 2. Markdown code fences (```json ... ``` or ``` ... ```)
    for m in _JSON_FENCE_RE.finditer(stripped):
        candidate = m.group(1).strip()
        if not candidate:
            continue
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            pass
    # 3. Single inline backticks wrapping JSON
    if len(stripped) >= 2 and stripped.startswith("`") and stripped.endswith("`"):
        inner = stripped[1:-1].strip()
        try:
            json.loads(inner)
            return inner
        except Exception:
            pass
    # 4. Trivial surrounding prose: locate first balanced JSON object/array via raw_decode
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch in "{[":
            try:
                _, end = decoder.raw_decode(stripped, idx)
                return stripped[idx:end]
            except Exception:
                continue
    return stripped

_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": (int, float),
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
    "list": list,
    "array": list,
    "dict": dict,
    "object": dict,
}


@register_env("structured_output")
class StructuredOutputEnv:
    """Validates strict JSON schema adherence (required keys, types, enums)."""

    family = "structured_output"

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
            max_tokens=int(task.metadata.get("max_tokens", 512)),
            metadata={
                "task_id": task.task_id,
                "schema": task.metadata.get("schema") or task.expected or {},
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
        try:
            obj = json.loads(extract_json_text(rollout.output))
        except Exception as exc:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=0.0,
                status="ok",
                details={"valid_json": False, "error": str(exc)},
            )
        if not isinstance(obj, dict):
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=0.0,
                status="ok",
                details={"valid_json": True, "is_object": False},
            )

        schema = task.metadata.get("schema")
        if not isinstance(schema, Mapping):
            schema = task.expected if isinstance(task.expected, Mapping) else {}
        required_fields: Mapping[str, str] = schema.get("fields", {})
        enums: Mapping[str, list[Any]] = schema.get("enums", {})
        checks: dict[str, bool] = {}

        for field_name, type_name in required_fields.items():
            present = field_name in obj
            if not present:
                checks[f"field:{field_name}"] = False
                continue
            val = obj[field_name]
            expected_type = _TYPE_MAP.get(str(type_name).lower())
            # Guard bool being subclass of int in Python
            if expected_type is int and isinstance(val, bool):
                ok_type = False
            elif expected_type is not None:
                ok_type = isinstance(val, expected_type)
            else:
                ok_type = True
            checks[f"field:{field_name}"] = ok_type

        for field_name, allowed in enums.items():
            checks[f"enum:{field_name}"] = field_name in obj and obj[field_name] in allowed

        score = (sum(1 for v in checks.values() if v) / len(checks)) if checks else 1.0
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=score,
            status="ok",
            details={"checks": checks},
        )


@register_env("tool_use")
class ToolUseEnv:
    """Verifies single-step tool selection and structured argument binding."""

    family = "tool_use"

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
            max_tokens=int(task.metadata.get("max_tokens", 512)),
            metadata={
                "task_id": task.task_id,
                "expected_tool": task.expected,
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
        try:
            call = json.loads(extract_json_text(rollout.output))
        except Exception as exc:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=0.0,
                status="ok",
                details={"valid_json": False, "error": str(exc)},
            )
        if not isinstance(call, dict):
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=0.0,
                status="ok",
                details={"valid_call": False},
            )
        expected = task.expected if isinstance(task.expected, Mapping) else {}
        want_tool = expected.get("tool")
        want_args = expected.get("args", {})
        got_tool = call.get("tool")
        got_args = call.get("args", {})
        if got_tool != want_tool or not isinstance(got_args, dict):
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=0.0,
                status="ok",
                details={"want_tool": want_tool, "got_tool": got_tool},
            )
        if not want_args:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=1.0,
                status="ok",
                details={"tool_match": True},
            )
        matched = sum(1 for k, v in want_args.items() if got_args.get(k) == v)
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=matched / len(want_args),
            status="ok",
            details={"matched_args": matched, "total_args": len(want_args)},
        )
