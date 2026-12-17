"""Core types, EnvAdapter protocol, and pluggable EnvRegistry for multi-category evals."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

from .fleet_protocol import SandboxFleetProtocol

GradeStatus = Literal["ok", "infra_error", "invalid"]
RolloutStatus = Literal["ok", "infra_error", "timeout", "stalled", "invalid"]


@dataclass(frozen=True)
class TaskSpec:
    """Immutable snapshot of a single evaluation task."""

    task_id: str
    family: str
    prompt: str
    expected: Any = None
    images: tuple[str, ...] = ()
    difficulty: float = 0.5
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "prompt": self.prompt,
            "expected": self.expected,
            "images": list(self.images),
            "difficulty": self.difficulty,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskSpec":
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            prompt=str(data["prompt"]),
            expected=data.get("expected"),
            images=tuple(data.get("images") or ()),
            difficulty=float(data.get("difficulty", 0.5)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ToolCall:
    """Structured tool/function invocation returned by a chat policy."""

    id: str
    name: str
    arguments: str  # JSON-encoded arguments string

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "name": self.name,
            "arguments": self.arguments,
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, index: int = 0) -> "ToolCall":
        import json as _json

        fn = data.get("function")
        if isinstance(fn, Mapping):
            name = str(fn.get("name", data.get("name", "")))
            raw_args = fn.get("arguments", data.get("arguments", "{}"))
        else:
            name = str(data.get("name", ""))
            raw_args = data.get("arguments", "{}")
        if isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = _json.dumps(raw_args, sort_keys=True)
        call_id = str(data.get("id") or f"call_{index}")
        return cls(id=call_id, name=name, arguments=args_str)


@dataclass
class PolicyResponse:
    """Single model generation turn from an eval engine."""

    text: str
    tokens: int = 0
    latency_s: float = 0.0
    engine_id: str = ""
    finish_reason: str = "stop"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def parsed_tool_calls(self) -> list[ToolCall]:
        """Return ``tool_calls`` normalized into ``ToolCall`` instances."""
        out: list[ToolCall] = []
        for idx, tc in enumerate(self.tool_calls):
            if isinstance(tc, ToolCall):
                out.append(tc)
            elif isinstance(tc, Mapping):
                out.append(ToolCall.from_dict(tc, index=idx))
        return out


@runtime_checkable
class PolicyClientProtocol(Protocol):
    """Inference client seam implemented by MockEvalCluster (and real vLLM boxes)."""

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
    ) -> PolicyResponse: ...


@runtime_checkable
class ChatPolicyClientProtocol(Protocol):
    """Chat + tools + multimodal (vision) inference client seam.

    Accepts OpenAI-style ``messages`` (including multimodal content blocks such
    as ``{"type": "image_url", "image_url": {"url": ...}}``), JSON-schema
    ``tools``, and ``tool_choice``, returning ``PolicyResponse`` with structured
    ``tool_calls``.
    """

    async def generate_chat(
        self,
        seat_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        rollout_id: str,
        family: str,
        turn: int = 0,
        max_tokens: int = 1024,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> PolicyResponse: ...


@dataclass
class Rollout:
    """Recorded output of running a policy on a task."""

    task_id: str
    family: str
    seat_id: str
    output: str
    turns: int = 1
    command_log: list[str] = field(default_factory=list)
    status: RolloutStatus = "ok"
    tokens_used: int = 0
    latency_s: float = 0.0
    engine_id: str = ""
    retries: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "seat_id": self.seat_id,
            "output": self.output,
            "turns": self.turns,
            "command_log": list(self.command_log),
            "status": self.status,
            "tokens_used": self.tokens_used,
            "latency_s": self.latency_s,
            "engine_id": self.engine_id,
            "retries": self.retries,
            "error": self.error,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Rollout":
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            seat_id=str(data["seat_id"]),
            output=str(data.get("output", "")),
            turns=int(data.get("turns", 1)),
            command_log=list(data.get("command_log") or ()),
            status=data.get("status", "ok"),
            tokens_used=int(data.get("tokens_used", 0)),
            latency_s=float(data.get("latency_s", 0.0)),
            engine_id=str(data.get("engine_id", "")),
            retries=int(data.get("retries", 0)),
            error=data.get("error"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class Grade:
    """Graded outcome for a single (task, seat) rollout.

    Infrastructure failures MUST use ``status="infra_error"`` and ``score=None``
    rather than assigning 0.0 so a seat is never penalized for pod/network loss.
    """

    task_id: str
    family: str
    seat_id: str
    score: float | None
    status: GradeStatus = "ok"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "seat_id": self.seat_id,
            "score": self.score,
            "status": self.status,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Grade":
        raw_score = data.get("score")
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            seat_id=str(data["seat_id"]),
            score=None if raw_score is None else float(raw_score),
            status=data.get("status", "ok"),
            details=dict(data.get("details") or {}),
        )


@dataclass
class EvalContext:
    """Runtime dependencies passed into EnvAdapter.rollout and EnvAdapter.grade."""

    seat_id: str = ""
    epoch_id: int = 0
    fleet: SandboxFleetProtocol | None = None
    judge_pool: Any = None
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    clock: Any = None
    max_replay_retries: int = 2
    max_restart_retries: int = 2
    max_grade_retries: int = 3
    rollout_priority: str = "eval"
    grading_priority: str = "grading"
    exec_timeout_s: float = 30.0
    on_fault_resolved: Callable[[str, str], None] | None = None
    on_infra_wait: Callable[[float], None] | None = None
    cancel_outcome: Callable[[], str] | None = None
    perturber: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class EnvAdapter(Protocol):
    """Pluggable evaluation environment adapter for one task family."""

    family: str

    async def rollout(
        self,
        task: TaskSpec,
        policy_client: PolicyClientProtocol,
        ctx: EvalContext,
    ) -> Rollout: ...

    async def grade(
        self,
        task: TaskSpec,
        rollout: Rollout,
        ctx: EvalContext,
    ) -> Grade: ...

    def resource_profile(self) -> dict[str, Any]: ...

    def image_requirements(self, task: TaskSpec) -> list[str]: ...


_T = TypeVar("_T")


class EnvRegistry:
    """Decorator-based registry mapping family names to EnvAdapter factories."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., EnvAdapter]] = {}

    def register(
        self,
        family: str,
        factory: Callable[..., EnvAdapter] | None = None,
    ) -> Callable[[_T], _T]:
        key = family.strip().lower()
        if not key:
            raise ValueError("family name must be non-empty")

        def _decorator(cls_or_fn: _T) -> _T:
            self._factories[key] = cls_or_fn  # type: ignore[assignment]
            return cls_or_fn

        if factory is not None:
            _decorator(factory)
            return _decorator
        return _decorator

    def create(self, family: str, **kwargs: Any) -> EnvAdapter:
        key = family.strip().lower()
        if key not in self._factories:
            raise KeyError(f"Unknown env family {family!r}; registered: {self.families()}")
        return self._factories[key](**kwargs)

    def families(self) -> list[str]:
        return sorted(self._factories.keys())

    def has(self, family: str) -> bool:
        return family.strip().lower() in self._factories

    def all_adapters(self) -> dict[str, EnvAdapter]:
        return {name: self.create(name) for name in self.families()}


ENV_REGISTRY = EnvRegistry()


def register_env(family: str) -> Callable[[_T], _T]:
    """Register an EnvAdapter class or factory on the global ``ENV_REGISTRY``."""
    return ENV_REGISTRY.register(family)
