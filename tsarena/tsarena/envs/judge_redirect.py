"""Orchestrator-side JudgePool reverse-RPC redirect for VerifiersBridgeAdapter.

When an untrusted ``verifiers`` environment inside a ``--network=none`` worker
container invokes ``JudgeRubric`` (or an OpenAI judge client), the worker's
``ReverseRPCJudgeClient`` sends a ``method="judge"`` JSON-RPC 2.0 request back
to the orchestrator over stdio.

``JudgePoolRedirectHandler`` answers that request using tsarena's ``JudgePool``:
  - Always pins the judge model to ``config.pinned_model`` (ignores any model
    requested by untrusted env code).
  - Supports pairwise A/B swap to cancel position bias.
  - Enforces concurrency, timeouts, retries/backoff, circuit breaker, and
    JSONL audit logging via ``JudgePool``.
  - Guarantees the worker process/container never holds API keys or opens
    network sockets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .judge import (
    JudgeCircuitOpenError,
    JudgeError,
    JudgePool,
    JudgeRequest,
)

# Environment variables that MUST NEVER be passed into a verifiers worker process/container.
SECRET_ENV_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "PRIME_API_KEY",
    "PRIME_INTELLECT_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "WANDB_API_KEY",
)


def sanitize_worker_env(
    extra_env: Mapping[str, str] | None = None,
    *,
    offline_hf: bool = True,
) -> dict[str, str]:
    """Build a minimal, secret-free environment dict for worker processes/containers."""
    env: dict[str, str] = {
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if offline_hf:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    if extra_env:
        for k, v in extra_env.items():
            if k.upper() in SECRET_ENV_KEYS or k.upper().endswith(("_API_KEY", "_SECRET", "_TOKEN")):
                raise ValueError(f"Refusing to pass secret env var {k!r} into verifiers worker")
            env[str(k)] = str(v)
    return env


def assert_clean_worker_env(env: Mapping[str, str]) -> None:
    """Raise ``ValueError`` if any known API key or secret env var is present."""
    leaked = [
        k
        for k in env
        if k.upper() in SECRET_ENV_KEYS
        or k.upper().endswith(("_API_KEY", "_SECRET_KEY", "_TOKEN"))
    ]
    if leaked:
        raise ValueError(f"Worker environment contains forbidden secret keys: {sorted(leaked)}")


@dataclass(frozen=True)
class JudgeRedirectConfig:
    """Configuration for answering worker ``judge`` reverse-RPC calls via ``JudgePool``."""

    pinned_model: str = "tsarena-pinned-judge"
    default_mode: str = "rubric"  # "rubric" | "pairwise"
    yes_no_threshold: float = 0.5
    return_yes_no: bool = True


def _flatten_judge_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            txt = " ".join(
                str(b.get("text", "")) if isinstance(b, Mapping) else str(b)
                for b in content
            )
        else:
            txt = str(content)
        parts.append(f"[{role}] {txt}")
    return "\n".join(parts)


class JudgePoolRedirectHandler:
    """Answers worker ``judge`` JSON-RPC requests through tsarena's ``JudgePool``."""

    def __init__(
        self,
        pool: JudgePool,
        *,
        config: JudgeRedirectConfig | None = None,
    ) -> None:
        self.pool = pool
        self.config = config or JudgeRedirectConfig()
        self.calls_handled = 0

    async def handle_judge_rpc(
        self,
        params: Mapping[str, Any],
        *,
        task_id: str = "",
        seat_id: str = "",
        env_id: str = "",
    ) -> dict[str, Any]:
        """Route a worker ``judge`` request through ``self.pool`` and audit it."""
        self.calls_handled += 1
        requested_model = str(params.get("model") or "")
        messages = params.get("messages") or []
        prompt_text = _flatten_judge_messages(messages) if isinstance(messages, Sequence) else str(messages)
        prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]

        mode = str(params.get("mode") or self.config.default_mode)
        candidate_a = str(params.get("candidate_a") or prompt_text)
        candidate_b = params.get("candidate_b")

        if mode == "pairwise" and candidate_b is not None:
            req_ab = JudgeRequest(
                task_id=task_id or "verifiers_judge",
                seat_id=seat_id or "unknown",
                mode="pairwise",
                prompt=prompt_text,
                candidate_a=candidate_a,
                candidate_b=str(candidate_b),
                call_index=0,
                swapped=False,
            )
            req_ba = JudgeRequest(
                task_id=task_id or "verifiers_judge",
                seat_id=seat_id or "unknown",
                mode="pairwise",
                prompt=prompt_text,
                candidate_a=str(candidate_b),
                candidate_b=candidate_a,
                call_index=1,
                swapped=True,
            )
            v_ab, r1 = await self.pool.call_once(req_ab)
            v_ba, r2 = await self.pool.call_once(req_ba)
            score = max(0.0, min(1.0, 0.5 * (v_ab.score + (1.0 - v_ba.score))))
            retries = r1 + r2
            swaps = 1
            raw_label = "A" if score >= 0.5 else "B"
        else:
            req = JudgeRequest(
                task_id=task_id or "verifiers_judge",
                seat_id=seat_id or "unknown",
                mode="rubric",
                prompt=prompt_text,
                candidate_a=candidate_a,
                call_index=0,
                swapped=False,
            )
            verdict, retries = await self.pool.call_once(req)
            score = max(0.0, min(1.0, float(verdict.score)))
            swaps = 0
            raw_label = verdict.raw_label

        self.pool.record_audit(
            {
                "source": "verifiers_bridge_redirect",
                "env_id": env_id,
                "task_id": task_id,
                "seat_id": seat_id,
                "mode": mode,
                "pinned_model": self.config.pinned_model,
                "requested_model_ignored": requested_model,
                "prompt_hash": prompt_hash,
                "score": round(score, 6),
                "raw_label": raw_label,
                "swaps": swaps,
                "retries": retries,
            }
        )

        if self.config.return_yes_no and mode != "pairwise":
            content = "yes" if score >= self.config.yes_no_threshold else "no"
        else:
            content = raw_label

        return {
            "content": content,
            "score": score,
            "raw_label": raw_label,
            "model": self.config.pinned_model,
            "retries": retries,
            "swaps": swaps,
        }


__all__ = [
    "JudgeCircuitOpenError",
    "JudgeError",
    "JudgePoolRedirectHandler",
    "JudgeRedirectConfig",
    "SECRET_ENV_KEYS",
    "assert_clean_worker_env",
    "sanitize_worker_env",
]
