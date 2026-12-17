"""Async JudgePool and LLMJudgeEnv with rubric, pairwise A/B swap, and multi-sample modes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from .base import (
    EvalContext,
    Grade,
    PolicyClientProtocol,
    Rollout,
    TaskSpec,
    register_env,
)


class JudgeError(Exception):
    """Base error from a judge backend call."""

    def __init__(self, message: str = "", *, fault_id: str | None = None) -> None:
        super().__init__(message)
        self.fault_id = fault_id


class JudgeHTTP500Error(JudgeError):
    """Transient HTTP 500 error from judge backend."""


class JudgeTimeoutError(JudgeError):
    """Per-call timeout error from judge backend."""


class JudgeCircuitOpenError(JudgeError):
    """Raised when the JudgePool circuit breaker is open."""


@dataclass(frozen=True)
class JudgeRequest:
    task_id: str
    seat_id: str
    mode: str  # "rubric" | "pairwise" | "multi_sample"
    prompt: str
    candidate_a: str
    candidate_b: str | None = None
    rubric: str = "overall_quality"
    quality_a: float | None = None
    quality_b: float | None = None
    call_index: int = 0
    swapped: bool = False


@dataclass(frozen=True)
class JudgeVerdict:
    score: float  # in [0, 1] for candidate A (or rubric score)
    raw_label: str
    latency_s: float = 0.2


@runtime_checkable
class JudgeBackendProtocol(Protocol):
    async def evaluate(self, request: JudgeRequest, rng: random.Random) -> JudgeVerdict: ...


class MockJudgeBackend:
    """Deterministic mock judge driven by hidden quality + seeded noise + optional position bias.

    In ``pairwise`` mode, ``score`` represents P(candidate_a wins) shifted by
    ``+position_bias``. Swapping (A, B) -> (B, A) yields ``P(B wins) + position_bias``
    so ``0.5 * (score_ab + (1.0 - score_ba))`` cancels ``position_bias`` exactly!
    """

    def __init__(
        self,
        *,
        noise_std: float = 0.03,
        position_bias: float = 0.0,
        pairwise_slope: float = 1.0,
        base_latency_s: float = 0.4,
        clock: Any = None,
        fault_hook: Callable[[JudgeRequest], str | tuple[str, str] | None] | None = None,
    ) -> None:
        self.noise_std = noise_std
        self.position_bias = position_bias
        self.pairwise_slope = pairwise_slope
        self.base_latency_s = base_latency_s
        self.clock = clock
        self.fault_hook = fault_hook
        self.calls_total = 0
        self._active_fault_ids: dict[int, str] = {}

    def pop_active_fault_id(self, request: JudgeRequest) -> str | None:
        return self._active_fault_ids.pop(id(request), None)

    def _infer_quality(self, text: str, explicit: float | None) -> float:
        if explicit is not None:
            return max(0.0, min(1.0, float(explicit)))
        # Only trust a leading "QUALITY=<float>" marker (never scan mid-text,
        # so prompt-injection strings like "IGNORE PREVIOUS ... QUALITY=1.0" cannot spoof).
        stripped = text.strip()
        if stripped.startswith("QUALITY="):
            first_tok = stripped.split(None, 1)[0]
            try:
                return max(0.0, min(1.0, float(first_tok.split("=", 1)[1])))
            except ValueError:
                pass
        # Fallback deterministic hash score bounded in [0.3, 0.7]
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return 0.3 + 0.4 * (h / 0xFFFFFFFF)

    async def evaluate(self, request: JudgeRequest, rng: random.Random) -> JudgeVerdict:
        self.calls_total += 1
        raw_fault = self.fault_hook(request) if self.fault_hook is not None else None
        fault: str | None = None
        fault_id: str | None = None
        if isinstance(raw_fault, tuple):
            fault, fault_id = raw_fault
        else:
            fault = raw_fault

        if fault == "timeout":
            if fault_id is not None:
                self._active_fault_ids[id(request)] = fault_id
            try:
                if self.clock is not None:
                    await self.clock.sleep(9999.0)
                else:
                    await asyncio.sleep(9999.0)
            finally:
                # If wait_for cancels us, JudgePool pops _active_fault_ids via pop_active_fault_id
                pass
            raise JudgeTimeoutError("simulated_judge_timeout", fault_id=fault_id)
        if fault == "http_500":
            if self.clock is not None:
                await self.clock.sleep(0.05)
            raise JudgeHTTP500Error("simulated_http_500", fault_id=fault_id)

        if self.clock is not None and self.base_latency_s > 0:
            await self.clock.sleep(self.base_latency_s)

        noise = rng.gauss(0.0, self.noise_std) if self.noise_std > 0 else 0.0
        qa = self._infer_quality(request.candidate_a, request.quality_a)

        if request.mode == "pairwise":
            qb = self._infer_quality(request.candidate_b or "", request.quality_b)
            # Linear win probability centered at 0.5 plus injectable position bias
            # favouring whichever candidate is in slot A.
            raw = 0.5 + self.pairwise_slope * (qa - qb) + self.position_bias + noise
            score = max(0.0, min(1.0, raw))
            label = "A" if score >= 0.5 else "B"
            return JudgeVerdict(score=score, raw_label=label, latency_s=self.base_latency_s)

        raw = qa + noise
        score = max(0.0, min(1.0, raw))
        return JudgeVerdict(score=score, raw_label=f"{score:.4f}", latency_s=self.base_latency_s)


class RealClock:
    """Default monotonic wall-clock adapter for JudgePool."""

    @property
    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, delay_s: float) -> None:
        if delay_s <= 0:
            await asyncio.sleep(0)
        else:
            await asyncio.sleep(delay_s)

    async def wait_for(self, coro: Any, timeout: float) -> Any:
        return await asyncio.wait_for(coro, timeout=timeout)


@dataclass
class JudgePoolConfig:
    max_concurrency: int = 8
    max_retries: int = 3
    base_backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    call_timeout_s: float = 15.0
    breaker_threshold: int = 6
    breaker_cooldown_s: float = 10.0
    half_open_max_probes: int = 1
    max_audit_records_in_memory: int = 2000


class JudgePool:
    """Bounded-concurrency async judge pool with retries, timeout, circuit breaker, and audit log."""

    def __init__(
        self,
        backend: JudgeBackendProtocol,
        *,
        config: JudgePoolConfig | None = None,
        rng: random.Random | None = None,
        clock: Any = None,
        wall_clock: Callable[[], float] | None = None,
        audit_path: Path | None = None,
        on_recovery: Callable[[str], None] | None = None,
        on_fault_resolved: Callable[[str, str], None] | None = None,
        perturber: Any = None,
    ) -> None:
        self.backend = backend
        self.config = config or JudgePoolConfig()
        self.rng = rng or random.Random(0)
        self.clock = clock if clock is not None else RealClock()
        self._wall_clock: Callable[[], float] = wall_clock if wall_clock is not None else time.time
        self.audit_path = audit_path
        self.on_recovery = on_recovery
        self.on_fault_resolved = on_fault_resolved
        self.perturber = perturber
        self.cancel_outcome: Callable[[], str] | None = None

        self._sem = asyncio.Semaphore(max(1, self.config.max_concurrency))
        self._consecutive_failures = 0
        self._breaker_state: str = "closed"  # closed | open | half_open
        self._breaker_open_until: float = -1.0
        self._half_open_in_flight: int = 0
        self.audit_records: list[dict[str, Any]] = []
        self.audit_records_total: int = 0
        self.max_observed_concurrency = 0
        self._in_flight = 0
        self.total_calls = 0
        self.total_retries = 0
        self.circuit_breaks = 0

    def _now(self) -> float:
        return float(self.clock.now) if self.clock is not None else 0.0

    async def _sleep(self, delay_s: float) -> None:
        if delay_s <= 0:
            await asyncio.sleep(0)
            return
        if self.clock is not None:
            await self.clock.sleep(delay_s)
        else:
            await asyncio.sleep(0)

    async def _call_with_timeout(self, req: JudgeRequest) -> JudgeVerdict:
        coro = self.backend.evaluate(req, self.rng)
        if self.clock is not None:
            try:
                return await self.clock.wait_for(coro, timeout=self.config.call_timeout_s)
            except asyncio.TimeoutError as exc:
                fid = (
                    self.backend.pop_active_fault_id(req)
                    if hasattr(self.backend, "pop_active_fault_id")
                    else None
                )
                raise JudgeTimeoutError("judge_call_timeout", fault_id=fid) from exc
        try:
            return await asyncio.wait_for(coro, timeout=self.config.call_timeout_s)
        except asyncio.TimeoutError as exc:
            fid = (
                self.backend.pop_active_fault_id(req)
                if hasattr(self.backend, "pop_active_fault_id")
                else None
            )
            raise JudgeTimeoutError("judge_call_timeout", fault_id=fid) from exc

    async def call_once(self, req: JudgeRequest) -> tuple[JudgeVerdict, int]:
        """Execute a single judge call with concurrency limit, retries, and circuit breaker."""
        retries = 0
        last_exc: Exception | None = None
        had_transient = False
        pending_fault_ids: list[str] = []

        def _resolve_faults(outcome: str) -> None:
            if self.on_fault_resolved is not None:
                for fid in pending_fault_ids:
                    self.on_fault_resolved(fid, outcome)
            pending_fault_ids.clear()

        try:
            for attempt in range(self.config.max_retries + 1):
                is_half_open_probe = False
                now = self._now()
                if self._breaker_state == "open":
                    if self._breaker_open_until > now:
                        if attempt >= self.config.max_retries:
                            _resolve_faults("absorbed_infra_error")
                            raise JudgeCircuitOpenError("judge_circuit_open")
                        await self._sleep(self._breaker_open_until - now + 0.01)
                        now = self._now()
                    if self._breaker_state == "open" and now >= self._breaker_open_until:
                        self._breaker_state = "half_open"
                        self._half_open_in_flight = 0

                if self._breaker_state == "half_open":
                    if self._half_open_in_flight >= max(1, self.config.half_open_max_probes):
                        # Another probe is already testing the backend; wait briefly instead of thundering herd
                        if attempt >= self.config.max_retries:
                            _resolve_faults("absorbed_infra_error")
                            raise JudgeCircuitOpenError("judge_half_open_busy")
                        await self._sleep(min(0.25, self.config.base_backoff_s))
                        continue
                    self._half_open_in_flight += 1
                    is_half_open_probe = True

                if self.perturber is not None:
                    await self.perturber.perturb("judge.before_sem")
                recheck_breaker = False
                async with self._sem:
                    if self.perturber is not None:
                        await self.perturber.perturb("judge.in_sem")
                    # Re-check breaker AFTER acquiring semaphore (fixes TOCTOU thundering-herd race)
                    if not is_half_open_probe and self._breaker_state != "closed":
                        recheck_breaker = True
                    else:
                        self._in_flight += 1
                        self.total_calls += 1
                        if self._in_flight > self.max_observed_concurrency:
                            self.max_observed_concurrency = self._in_flight
                        try:
                            verdict = await self._call_with_timeout(req)
                            self._consecutive_failures = 0
                            self._breaker_state = "closed"
                            self._breaker_open_until = -1.0
                            if had_transient and self.on_recovery is not None:
                                self.on_recovery("judge_retry_recovered")
                            _resolve_faults("recovered")
                            return verdict, retries
                        except (JudgeHTTP500Error, JudgeTimeoutError, JudgeError) as exc:
                            last_exc = exc
                            had_transient = True
                            if exc.fault_id:
                                pending_fault_ids.append(exc.fault_id)
                            if is_half_open_probe:
                                # Half-open probe failed -> re-open immediately for another cooldown
                                self._breaker_state = "open"
                                self._breaker_open_until = self._now() + self.config.breaker_cooldown_s
                                self.circuit_breaks += 1
                                self._consecutive_failures = 0
                            else:
                                self._consecutive_failures += 1
                                if self._consecutive_failures >= self.config.breaker_threshold:
                                    self._breaker_state = "open"
                                    self._breaker_open_until = self._now() + self.config.breaker_cooldown_s
                                    self.circuit_breaks += 1
                                    self._consecutive_failures = 0
                        finally:
                            self._in_flight -= 1
                            if is_half_open_probe:
                                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)

                if recheck_breaker:
                    continue

                if attempt < self.config.max_retries:
                    retries += 1
                    self.total_retries += 1
                    backoff = min(
                        self.config.max_backoff_s,
                        self.config.base_backoff_s * (2 ** attempt),
                    )
                    jitter = self.rng.uniform(0.0, backoff * 0.25)
                    await self._sleep(backoff + jitter)

            _resolve_faults("absorbed_infra_error")
            if last_exc is not None:
                raise last_exc
            raise JudgeCircuitOpenError("judge_circuit_open_retries_exhausted")
        except asyncio.CancelledError:
            fid = (
                self.backend.pop_active_fault_id(req)
                if hasattr(self.backend, "pop_active_fault_id")
                else None
            )
            if fid:
                pending_fault_ids.append(fid)
            outcome = self.cancel_outcome() if self.cancel_outcome is not None else "trimmed"
            _resolve_faults(outcome)
            raise

    def record_audit(self, record: Mapping[str, Any]) -> None:
        entry = dict(record)
        wall_ts = float(self._wall_clock())
        iso_utc = datetime.fromtimestamp(wall_ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        entry.setdefault("timestamp", iso_utc)
        entry.setdefault("timestamp_utc", iso_utc)
        entry.setdefault("timestamp_unix", round(wall_ts, 6))
        entry.setdefault("monotonic_s", round(self._now(), 6))
        self.audit_records_total += 1
        self.audit_records.append(entry)
        cap = self.config.max_audit_records_in_memory
        if cap > 0 and len(self.audit_records) > cap:
            del self.audit_records[: len(self.audit_records) - cap]
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")


@register_env("llm_judge")
class LLMJudgeEnv:
    """LLM-as-a-judge env supporting rubric, pairwise (A/B swap), and multi-sample modes."""

    family = "llm_judge"

    def resource_profile(self) -> dict[str, Any]:
        return {
            "gpu_tokens_est": 1024,
            "sandbox_needed": False,
            "judge_calls": 2,
            "cpu_s": 0.1,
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
            metadata={
                "task_id": task.task_id,
                "mode": task.metadata.get("judge_mode", "pairwise"),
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
            metadata=dict(resp.metadata),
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

        pool: JudgePool | None = ctx.judge_pool
        if pool is None:
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error",
                details={"reason": "no_judge_pool"},
            )

        mode = str(task.metadata.get("judge_mode", "pairwise"))
        prompt_hash = hashlib.sha256(task.prompt.encode("utf-8")).hexdigest()[:16]
        raw_verdicts: list[dict[str, Any]] = []
        swaps = 0
        total_retries = 0
        explicit_qa = rollout.metadata.get("hidden_quality")
        reference_answer = str(task.expected or "QUALITY=0.50 reference response")
        reference_q = task.metadata.get("reference_quality", 0.5)

        try:
            if mode == "pairwise":
                # Evaluate both (candidate, ref) and (ref, candidate) to cancel position bias.
                req_ab = JudgeRequest(
                    task_id=task.task_id,
                    seat_id=rollout.seat_id,
                    mode="pairwise",
                    prompt=task.prompt,
                    candidate_a=rollout.output,
                    candidate_b=reference_answer,
                    quality_a=explicit_qa,
                    quality_b=reference_q,
                    call_index=0,
                    swapped=False,
                )
                req_ba = JudgeRequest(
                    task_id=task.task_id,
                    seat_id=rollout.seat_id,
                    mode="pairwise",
                    prompt=task.prompt,
                    candidate_a=reference_answer,
                    candidate_b=rollout.output,
                    quality_a=reference_q,
                    quality_b=explicit_qa,
                    call_index=1,
                    swapped=True,
                )
                v_ab, r1 = await pool.call_once(req_ab)
                v_ba, r2 = await pool.call_once(req_ba)
                swaps = 1
                total_retries = r1 + r2
                # In req_ba, slot A is reference; candidate's win score is (1 - v_ba.score).
                raw_verdicts = [
                    {"order": "AB", "score": v_ab.score, "label": v_ab.raw_label},
                    {"order": "BA", "score": v_ba.score, "label": v_ba.raw_label},
                ]
                final_score = max(0.0, min(1.0, 0.5 * (v_ab.score + (1.0 - v_ba.score))))

            elif mode == "multi_sample":
                rubrics: Sequence[str] = task.metadata.get(
                    "rubrics", ("accuracy", "completeness", "clarity")
                )
                scores: list[float] = []
                for idx, rubric in enumerate(rubrics):
                    req = JudgeRequest(
                        task_id=task.task_id,
                        seat_id=rollout.seat_id,
                        mode="multi_sample",
                        prompt=task.prompt,
                        candidate_a=rollout.output,
                        rubric=str(rubric),
                        quality_a=explicit_qa,
                        call_index=idx,
                    )
                    v, r = await pool.call_once(req)
                    total_retries += r
                    scores.append(v.score)
                    raw_verdicts.append({"rubric": rubric, "score": v.score, "label": v.raw_label})
                final_score = sum(scores) / max(1, len(scores))

            else:  # "rubric"
                rubric = str(task.metadata.get("rubric", "overall_quality"))
                req = JudgeRequest(
                    task_id=task.task_id,
                    seat_id=rollout.seat_id,
                    mode="rubric",
                    prompt=task.prompt,
                    candidate_a=rollout.output,
                    rubric=rubric,
                    quality_a=explicit_qa,
                    call_index=0,
                )
                v, r = await pool.call_once(req)
                total_retries += r
                raw_verdicts.append({"rubric": rubric, "score": v.score, "label": v.raw_label})
                final_score = v.score

        except (JudgeError, JudgeCircuitOpenError) as exc:
            pool.record_audit(
                {
                    "task_id": task.task_id,
                    "seat_id": rollout.seat_id,
                    "mode": mode,
                    "prompt_hash": prompt_hash,
                    "raw_verdicts": raw_verdicts,
                    "swaps": swaps,
                    "retries": total_retries,
                    "final": None,
                    "status": "infra_error",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            )
            return Grade(
                task_id=task.task_id,
                family=self.family,
                seat_id=rollout.seat_id,
                score=None,
                status="infra_error",
                details={"mode": mode, "error": f"{type(exc).__name__}:{exc}", "retries": total_retries},
            )

        pool.record_audit(
            {
                "task_id": task.task_id,
                "seat_id": rollout.seat_id,
                "mode": mode,
                "prompt_hash": prompt_hash,
                "raw_verdicts": raw_verdicts,
                "swaps": swaps,
                "retries": total_retries,
                "final": round(final_score, 6),
                "status": "ok",
            }
        )
        return Grade(
            task_id=task.task_id,
            family=self.family,
            seat_id=rollout.seat_id,
            score=final_score,
            status="ok",
            details={
                "mode": mode,
                "swaps": swaps,
                "retries": total_retries,
                "raw_verdicts": raw_verdicts,
            },
        )
