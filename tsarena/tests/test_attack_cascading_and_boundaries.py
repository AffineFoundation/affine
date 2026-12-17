"""Adversarial Attack Suite 3: cascading faults, total fleet blackout backoff, full-epoch judge outage, and exact boundary timing."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import Any, Mapping

import pytest

from tsarena.envs import (
    FamilyMixConfig,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    MockJudgeBackend,
    PolicyResponse,
)
from tsarena.mock_subnet import (
    ChaosConfig,
    EpochConfig,
    EpochController,
    FaultInjector,
    KingLedger,
    MockEvalCluster,
    MockSandboxFleet,
    OrchestratorCrashError,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)


def test_attack_total_fleet_blackout_bounded_exponential_backoff() -> None:
    """100% of pods down for 60s -> acquire uses bounded exponential backoff (no busy loop) and recovers cleanly."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(
            num_eval_pods=2,
            num_grading_pods=1,
            clock=clock,
            pod_recovery_s=60.0,
        )
        # Kill 100% of pods simultaneously!
        for pid in list(fleet.pods.keys()):
            fleet.kill_pod(pid, reason="datacenter_blackout")

        # Acquire with timeout=90s should wait for recovery at t=60s using exponential backoff
        # (NOT busy-looping 120 times at 0.5s intervals!).
        h = await fleet.acquire("tsarena/swe-repo:v1", "blackout-task", priority="eval", timeout=90.0)
        assert clock.now >= 60.0
        assert fleet.acquire_wait_polls <= 20, (
            f"acquire busy-looped {fleet.acquire_wait_polls} times during 60s blackout!"
        )
        res = await fleet.exec(h, "echo alive")
        assert res.exit_code == 0
        await fleet.release(h)
        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


def test_attack_full_epoch_judge_outage_renormalizes_weights_without_deadlock(tmp_path: Path) -> None:
    """100% judge HTTP 500 outage all epoch -> breaker opens, llm_judge dropped, math renormalized, no seat DQ."""

    async def _run() -> None:
        clock = SimClock()
        faults = FaultInjector(ChaosConfig(judge_http_500_rate=1.0), seed=5)
        fleet = MockSandboxFleet(clock=clock, fault_injector=faults)
        cluster = MockEvalCluster(seed=5, clock=clock)

        def _always_500(_req: JudgeRequest) -> tuple[str, str]:
            return ("http_500", faults.inject("judge_http_500"))

        jpool = JudgePool(
            MockJudgeBackend(noise_std=0.0, base_latency_s=0.05, clock=clock, fault_hook=_always_500),
            config=JudgePoolConfig(
                max_concurrency=4,
                max_retries=2,
                base_backoff_s=0.2,
                call_timeout_s=2.0,
                breaker_threshold=3,
                breaker_cooldown_s=5.0,
            ),
            rng=random.Random(5),
            clock=clock,
            on_fault_resolved=faults.resolve,
        )
        mix = FamilyMixConfig(
            weights={"llm_judge": 0.5, "math": 0.5},
            tasks_per_family={"llm_judge": 4, "math": 6},
            normalization="zscore",
        )
        gen = TaskGeneratorService(families=["llm_judge", "math"], fleet=fleet, clock=clock, seed=5)
        ledger = KingLedger(hold_epochs=5)
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=EpochConfig(family_mix=mix),
            checkpoint_dir=tmp_path / "ckpts", fault_injector=faults, seed=5,
        )
        b1 = generate_synthetic_lora(
            bundle_id="strong", hotkey="hk1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="weak", hotkey="hk2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.20),
        )
        res = await ctrl.run_epoch(1, bundles=[b1, b2], allow_crash_injection=False)
        assert res.phase == "CLOSED"
        assert ctrl.false_disqualifications == 0
        assert res.cohort_score.common_tasks_by_family["llm_judge"] == []
        assert res.cohort_score.effective_weights == {"math": 1.0}
        assert res.crown is not None and res.crown.bundle_id == "strong"
        assert jpool.circuit_breaks >= 1
        assert faults.total_unaccounted() == 0
        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


def test_attack_cascading_replay_grade_judge_and_pre_crown_crash(tmp_path: Path) -> None:
    """Combined cascade: pod kill during replay + grading kill + judge 500->timeout->ok + crash before crown commit."""

    async def _run() -> None:
        clock = SimClock()
        faults = FaultInjector(
            ChaosConfig(
                sandbox_pod_kill_rollout_rate=0.30,
                sandbox_pod_kill_grading_rate=0.30,
                judge_http_500_rate=0.30,
                judge_timeout_rate=0.15,
                orchestrator_crash_rate=1.0,
            ),
            seed=77,
        )
        fleet = MockSandboxFleet(num_eval_pods=3, num_grading_pods=2, clock=clock, fault_injector=faults, pod_recovery_s=3.0)
        cluster = MockEvalCluster(seed=77, clock=clock, fault_injector=faults)

        def _jhook(_req: JudgeRequest) -> tuple[str, str] | None:
            f5 = faults.maybe_inject("judge_http_500")
            if f5 is not None:
                return ("http_500", f5)
            ft = faults.maybe_inject("judge_timeout")
            if ft is not None:
                return ("timeout", ft)
            return None

        jpool = JudgePool(
            MockJudgeBackend(noise_std=0.01, position_bias=0.1, base_latency_s=0.1, clock=clock, fault_hook=_jhook),
            config=JudgePoolConfig(max_concurrency=8, max_retries=4, base_backoff_s=0.1, call_timeout_s=3.0),
            rng=random.Random(77),
            clock=clock,
            on_fault_resolved=faults.resolve,
        )
        mix = FamilyMixConfig(
            weights={"swe": 0.4, "llm_judge": 0.3, "math": 0.3},
            tasks_per_family={"swe": 4, "llm_judge": 4, "math": 4},
            normalization="zscore",
        )
        gen = TaskGeneratorService(families=["swe", "llm_judge", "math"], fleet=fleet, clock=clock, seed=77)
        ledger = KingLedger(hold_epochs=5)
        cfg = EpochConfig(family_mix=mix)
        ckpt_dir = tmp_path / "cascade"

        b1 = generate_synthetic_lora(
            bundle_id="strong", hotkey="hk1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="weak", hotkey="hk2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.20),
        )
        bundles = [b1, b2]

        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir,
            fault_injector=faults, seed=77,
        )
        with pytest.raises(OrchestratorCrashError) as exc_info:
            await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=True)
        assert fleet.status()["leaked_containers"] == 0

        ctrl2 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir,
            fault_injector=faults, seed=77,
        )
        res = await ctrl2.resume_from_checkpoint(ckpt_dir / "epoch_0001.checkpoint.json", bundles=bundles)
        faults.resolve(exc_info.value.fault_id, "recovered")

        assert res.phase == "CLOSED"
        assert res.crown is not None and res.crown.bundle_id == "strong"
        assert len(ledger.history) == 1
        assert fleet.status()["leaked_containers"] == 0
        assert faults.total_unaccounted() == 0
        clock.close()

    asyncio.run(_run())


def test_attack_exact_timing_boundaries_stall_30m_and_seat_200m() -> None:
    """Exact boundary semantics: stall 29.9m survives vs 30.1m trims; seat cap 199.9m finishes vs 200.1m times out."""

    async def _run_delay(task_delays_min: list[float], *, stall_min: float = 30.0, seat_min: float = 200.0) -> str:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.0, clock=clock), clock=clock)
        mix = FamilyMixConfig(
            weights={"math": 1.0},
            tasks_per_family={"math": len(task_delays_min)},
            normalization="raw",
        )
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=1)

        class _TimedCluster(MockEvalCluster):
            def __init__(self) -> None:
                super().__init__(seed=1, clock=clock)
                self._idx = 0

            async def generate(self, seat_id: str, prompt: str, *, rollout_id: str, family: str, turn: int = 0, max_tokens: int = 1024, metadata: Mapping[str, Any] | None = None) -> PolicyResponse:
                d_min = task_delays_min[min(self._idx, len(task_delays_min) - 1)]
                self._idx += 1
                await clock.sleep(d_min * 60.0)
                expected = str((metadata or {}).get("expected", "1"))
                return PolicyResponse(text=f"\\boxed{{{expected}}}", tokens=16, latency_s=d_min * 60.0)

        ctrl = EpochController(
            cluster=_TimedCluster(),
            fleet=fleet,
            judge_pool=jpool,
            generator=gen,
            ledger=KingLedger(),
            clock=clock,
            config=EpochConfig(
                seat_minutes=seat_min,
                stall_minutes=stall_min,
                max_concurrent_tasks_per_seat=1,
                family_mix=mix,
            ),
            seed=1,
        )
        b = generate_synthetic_lora(
            bundle_id="timed", hotkey="hk", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.9),
        )
        res = await ctrl.run_epoch(1, bundles=[b], allow_crash_injection=False)
        clock.close()
        return "finished" if "timed" in res.eligible_seats else res.trimmed_seats["timed"]

    # Stall boundary: 29.9m finishes, 30.1m stalls
    assert asyncio.run(_run_delay([29.9])) == "finished"
    assert "no_progress" in asyncio.run(_run_delay([30.1]))

    # Seat timeout boundary: 10 tasks * 19.99m = 199.9m finishes; 10 tasks * 20.01m = 200.1m times out
    assert asyncio.run(_run_delay([19.99] * 10)) == "finished"
    assert "seat_timeout" in asyncio.run(_run_delay([20.01] * 10))
