"""Tests for JudgePool (concurrency, retries, timeout, circuit breaker, audit) and LLMJudgeEnv."""

from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pytest

from tsarena.envs import (
    EvalContext,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    LLMJudgeEnv,
    MockJudgeBackend,
    PolicyResponse,
    Rollout,
    TaskSpec,
)
from tsarena.envs.judge import JudgeCircuitOpenError, RealClock


class _DummyPolicy:
    def __init__(self, text: str, hidden_q: float) -> None:
        self.text = text
        self.hidden_q = hidden_q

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
        return PolicyResponse(
            text=self.text,
            tokens=64,
            latency_s=0.1,
            metadata={"hidden_quality": self.hidden_q},
        )


def test_pairwise_ab_swap_cancels_position_bias(tmp_path: Path) -> None:
    """Injecting +0.20 position bias toward slot A must be cancelled by A/B swap."""

    async def _run() -> None:
        audit_file = tmp_path / "audit.jsonl"
        biased_backend = MockJudgeBackend(noise_std=0.0, position_bias=0.20, base_latency_s=0.0)
        pool = JudgePool(biased_backend, rng=random.Random(7), audit_path=audit_file)
        env = LLMJudgeEnv()

        # Candidate and reference have identical quality 0.50 -> unbiased pairwise score MUST be 0.50
        # even though raw AB score is 0.70 and raw BA score is 0.70!
        task = TaskSpec(
            task_id="j-bias-1",
            family="llm_judge",
            prompt="explain relativity",
            expected="QUALITY=0.50 reference",
            metadata={"judge_mode": "pairwise", "reference_quality": 0.50},
        )
        ctx = EvalContext(seat_id="s1", epoch_id=1, judge_pool=pool)
        rollout = await env.rollout(task, _DummyPolicy("QUALITY=0.50 candidate", 0.50), ctx)
        grade = await env.grade(task, rollout, ctx)

        assert grade.status == "ok"
        assert grade.details["swaps"] == 1
        raw_ab = grade.details["raw_verdicts"][0]["score"]
        raw_ba = grade.details["raw_verdicts"][1]["score"]
        assert pytest.approx(raw_ab, abs=1e-6) == 0.70
        assert pytest.approx(raw_ba, abs=1e-6) == 0.70
        assert pytest.approx(grade.score, abs=1e-6) == 0.50

        # Stronger candidate (0.70 vs 0.50) -> unbiased score = 0.5 + 1.0*(0.7 - 0.5) = 0.70 (unit slope, zero compression)
        rollout_hi = await env.rollout(task, _DummyPolicy("QUALITY=0.70 candidate", 0.70), ctx)
        grade_hi = await env.grade(task, rollout_hi, ctx)
        assert grade_hi.status == "ok"
        assert pytest.approx(grade_hi.score, abs=1e-6) == 0.70

        # Audit JSONL written with structured records
        lines = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2
        assert lines[0]["task_id"] == "j-bias-1"
        assert lines[0]["swaps"] == 1
        assert "prompt_hash" in lines[0]

    asyncio.run(_run())


def test_judge_pool_retry_backoff_and_concurrency_limit() -> None:
    async def _run() -> None:
        calls = 0

        def _flaky_hook(req: JudgeRequest) -> str | None:
            nonlocal calls
            calls += 1
            # First two calls fail with HTTP 500, third succeeds
            if calls <= 2:
                return "http_500"
            return None

        backend = MockJudgeBackend(noise_std=0.0, base_latency_s=0.0, fault_hook=_flaky_hook)
        recovered: list[str] = []
        pool = JudgePool(
            backend,
            config=JudgePoolConfig(max_concurrency=2, max_retries=3, base_backoff_s=0.01),
            rng=random.Random(1),
            on_recovery=recovered.append,
        )
        env = LLMJudgeEnv()
        task = TaskSpec(task_id="j-retry", family="llm_judge", prompt="p", metadata={"judge_mode": "rubric"})
        rollout = Rollout(task_id="j-retry", family="llm_judge", seat_id="s1", output="QUALITY=0.75")
        ctx = EvalContext(seat_id="s1", epoch_id=1, judge_pool=pool)

        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "ok"
        assert pytest.approx(grade.score, abs=1e-6) == 0.75
        assert grade.details["retries"] == 2
        assert len(recovered) == 1

        # Concurrency cap check across 10 parallel calls
        backend.fault_hook = None
        reqs = [
            JudgeRequest(task_id=f"t{i}", seat_id="s1", mode="rubric", prompt="p", candidate_a="QUALITY=0.6")
            for i in range(10)
        ]
        await asyncio.gather(*(pool.call_once(r) for r in reqs))
        assert pool.max_observed_concurrency <= 2

    asyncio.run(_run())


def test_judge_pool_timeout_circuit_breaker_returns_infra_error() -> None:
    async def _run() -> None:
        backend = MockJudgeBackend(
            noise_std=0.0,
            fault_hook=lambda req: "http_500",
        )
        pool = JudgePool(
            backend,
            config=JudgePoolConfig(
                max_concurrency=2,
                max_retries=2,
                base_backoff_s=0.0,
                breaker_threshold=2,
                breaker_cooldown_s=0.01,
            ),
            rng=random.Random(2),
        )
        env = LLMJudgeEnv()
        task = TaskSpec(task_id="j-fail", family="llm_judge", prompt="p", metadata={"judge_mode": "multi_sample"})
        rollout = Rollout(task_id="j-fail", family="llm_judge", seat_id="s1", output="QUALITY=0.9")
        ctx = EvalContext(seat_id="s1", epoch_id=1, judge_pool=pool)

        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "infra_error"
        assert grade.score is None
        assert pool.circuit_breaks >= 1
        assert len(pool.audit_records) == 1
        assert pool.audit_records[0]["status"] == "infra_error"

    asyncio.run(_run())


def test_g2_default_clock_real_backoff_and_breaker_recovery() -> None:
    """Default JudgePool (clock=None) uses RealClock: backs off in real time, trips open, and auto-recovers."""

    async def _run() -> None:
        fail_backend = True

        def _hook(req: JudgeRequest) -> str | None:
            return "http_500" if fail_backend else None

        backend = MockJudgeBackend(noise_std=0.0, base_latency_s=0.0, fault_hook=_hook)
        pool = JudgePool(
            backend,
            config=JudgePoolConfig(
                max_concurrency=2,
                max_retries=2,
                base_backoff_s=0.03,
                max_backoff_s=0.1,
                breaker_threshold=2,
                breaker_cooldown_s=0.08,
            ),
            rng=random.Random(11),
        )
        assert isinstance(pool.clock, RealClock)
        req = JudgeRequest(task_id="g2-1", seat_id="s1", mode="rubric", prompt="p", candidate_a="QUALITY=0.8")

        # 1. Fails and actually sleeps during backoff (elapsed >= 0.03s) and trips breaker open
        t0 = time.monotonic()
        with pytest.raises((Exception,)):
            await pool.call_once(req)
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.025, f"expected real backoff sleep, got {elapsed:.4f}s"
        assert pool.circuit_breaks >= 1
        assert pool._breaker_state == "open"

        # 2. Backend recovers; wait past cooldown (0.08s) and verify breaker auto-recovers (half_open -> closed)
        fail_backend = False
        await asyncio.sleep(0.11)
        verdict, _ = await pool.call_once(req)
        assert pytest.approx(verdict.score, abs=1e-6) == 0.8
        assert pool._breaker_state == "closed"

    asyncio.run(_run())


def test_g15_audit_timestamps_utc_iso_independent_of_monotonic_clock(tmp_path: Path) -> None:
    """judge_audit.jsonl records real UTC ISO-8601 '...Z' + unix epoch float independent of fake monotonic clock."""

    class _ZeroClock:
        now = 0.0

        async def sleep(self, delay_s: float) -> None:
            await asyncio.sleep(0)

        async def wait_for(self, coro: Any, timeout: float) -> Any:
            return await coro

    async def _run() -> None:
        audit_file = tmp_path / "judge_audit.jsonl"
        backend = MockJudgeBackend(noise_std=0.0, base_latency_s=0.0)
        fixed_epoch = 1770000000.25  # deterministic UTC wall clock
        pool = JudgePool(
            backend,
            clock=_ZeroClock(),
            wall_clock=lambda: fixed_epoch,
            audit_path=audit_file,
        )
        env = LLMJudgeEnv()
        task = TaskSpec(task_id="g15-1", family="llm_judge", prompt="p", metadata={"judge_mode": "rubric"})
        rollout = Rollout(task_id="g15-1", family="llm_judge", seat_id="s1", output="QUALITY=0.7")
        ctx = EvalContext(seat_id="s1", epoch_id=1, judge_pool=pool)
        grade = await env.grade(task, rollout, ctx)
        assert grade.status == "ok"

        lines = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 1
        rec = lines[0]
        assert rec["timestamp"].endswith("Z")
        assert rec["timestamp_utc"] == rec["timestamp"]
        parsed = datetime.fromisoformat(rec["timestamp"].replace("Z", "+00:00"))
        assert parsed.tzinfo == timezone.utc
        assert abs(parsed.timestamp() - fixed_epoch) < 1e-3
        assert pytest.approx(rec["timestamp_unix"], abs=1e-6) == fixed_epoch
        assert rec["monotonic_s"] == 0.0

        # Also verify default wall_clock produces current real UTC timestamp
        pool_real = JudgePool(backend, audit_path=tmp_path / "judge_audit_real.jsonl")
        pool_real.record_audit({"task_id": "g15-real"})
        rec_real = pool_real.audit_records[0]
        assert rec_real["timestamp"].endswith("Z")
        parsed_real = datetime.fromisoformat(rec_real["timestamp"].replace("Z", "+00:00"))
        assert abs(parsed_real.timestamp() - time.time()) < 5.0

    asyncio.run(_run())
