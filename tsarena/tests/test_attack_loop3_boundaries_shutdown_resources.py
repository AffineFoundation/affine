"""Loop 3 Adversarial Attacks: exact 30.0m/200.0m boundaries + infra-pause overlap, SIGTERM cancellation/shutdown, and resource exhaustion."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import Any, Mapping

import pytest

from tsarena.envs import (
    EvalContext,
    FamilyMixConfig,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    JudgeVerdict,
    MockJudgeBackend,
    PolicyResponse,
    SWEEnv,
    SandboxLost,
    TaskSpec,
)
from tsarena.mock_subnet import (
    ChaosConfig,
    EpochConfig,
    EpochController,
    FaultInjector,
    KingLedger,
    MockEvalCluster,
    MockSandboxFleet,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)


def test_attack_loop3_exact_boundaries_30m_200m_and_overlapping_infra_pause() -> None:
    """Inclusive boundary contract: < 30.0m survives, >= 30.0m trims; < 200.0m finishes, >= 200.0m times out.

    Overlapping infra pause:
      - 25m idle + 10m engine restart (effective idle = 25m < 30m) => NOT trimmed!
      - 25m idle + 10m engine restart + 6m idle (effective idle = 31m >= 30m) => TRIMMED!
    """

    async def _run_scripted(
        steps_min: list[tuple[float, float, float]],
        *,
        stall_min: float = 30.0,
        seat_min: float = 200.0,
    ) -> str:
        """Each tuple in steps_min is (idle_before_min, infra_restart_min, idle_after_min) for one task."""
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.0, clock=clock), clock=clock)
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": len(steps_min)}, normalization="raw")
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=1)

        class _BoundaryCluster(MockEvalCluster):
            def __init__(self) -> None:
                super().__init__(seed=1, clock=clock)
                self._i = 0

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
                pre_m, infra_m, post_m = steps_min[min(self._i, len(steps_min) - 1)]
                self._i += 1
                if pre_m > 0:
                    await clock.sleep(pre_m * 60.0)
                if infra_m > 0:
                    if self.on_infra_wait is not None:
                        self.on_infra_wait(seat_id, infra_m * 60.0)
                    await clock.sleep(infra_m * 60.0)
                if post_m > 0:
                    await clock.sleep(post_m * 60.0)
                expected = str((metadata or {}).get("expected", "1"))
                return PolicyResponse(text=f"\\boxed{{{expected}}}", tokens=16, latency_s=(pre_m + infra_m + post_m) * 60.0)

        ctrl = EpochController(
            cluster=_BoundaryCluster(),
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
            bundle_id="b", hotkey="hk", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.9),
        )
        res = await ctrl.run_epoch(1, bundles=[b], allow_crash_injection=False)
        clock.close()
        return "finished" if "b" in res.eligible_seats else res.trimmed_seats["b"]

    # Exact 30.0m stall boundary (inclusive >= 30.0m trims)
    assert asyncio.run(_run_scripted([(29.9, 0.0, 0.0)])) == "finished"
    assert "no_progress" in asyncio.run(_run_scripted([(30.0, 0.0, 0.0)]))
    assert "no_progress" in asyncio.run(_run_scripted([(30.1, 0.0, 0.0)]))

    # Exact 200.0m seat cap boundary (inclusive >= 200.0m times out)
    assert asyncio.run(_run_scripted([(19.99, 0.0, 0.0)] * 10)) == "finished"
    assert "seat_timeout" in asyncio.run(_run_scripted([(20.0, 0.0, 0.0)] * 10))
    assert "seat_timeout" in asyncio.run(_run_scripted([(20.01, 0.0, 0.0)] * 10))

    # Overlapping infra pause: 25m idle + 10m engine restart => NOT trimmed (effective idle = 25m)
    assert asyncio.run(_run_scripted([(25.0, 10.0, 0.0)])) == "finished"
    # Overlapping infra pause: 25m idle + 10m engine restart + 6m idle => TRIMMED (effective idle = 31m >= 30m)
    assert "no_progress" in asyncio.run(_run_scripted([(25.0, 10.0, 6.0)]))


def test_attack_loop3_sigterm_epoch_cancel_generator_stop_and_judge_cancel(tmp_path: Path) -> None:
    """Mid-flight SIGTERM cancellation of epoch, generator.stop() during manifest/refill, and judge cancel."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(num_eval_pods=3, num_grading_pods=2, clock=clock)
        cluster = MockEvalCluster(seed=44, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.5, clock=clock), clock=clock)
        mix = FamilyMixConfig(
            weights={"swe": 0.5, "llm_judge": 0.5},
            tasks_per_family={"swe": 6, "llm_judge": 6},
            normalization="zscore",
        )
        gen = TaskGeneratorService(families=["swe", "llm_judge"], fleet=fleet, clock=clock, seed=44, tick_interval_s=0.5)
        ledger = KingLedger(hold_epochs=5)
        ckpt_dir = tmp_path / "sigterm"
        cfg = EpochConfig(family_mix=mix, max_concurrent_tasks_per_seat=2)

        b1 = generate_synthetic_lora(
            bundle_id="strong", hotkey="hk1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="weak", hotkey="hk2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.20),
        )
        bundles = [b1, b2]

        gen.start()
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=44,
        )
        epoch_task = asyncio.create_task(ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=False))
        # Let epoch run briefly, then simulate SIGTERM cancellation + simultaneous generator.stop()!
        await clock.sleep(1.5)
        epoch_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await epoch_task
        await gen.stop()

        # Zero leaked containers, zero dangling judge in-flight counts
        assert fleet.status()["leaked_containers"] == 0
        assert jpool._in_flight == 0
        assert jpool._half_open_in_flight == 0

        # Valid checkpoint MUST exist on disk and resume cleanly to completion!
        ckpt_path = ckpt_dir / "epoch_0001.checkpoint.json"
        assert ckpt_path.exists()
        ctrl2 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=44,
        )
        res = await ctrl2.resume_from_checkpoint(ckpt_path, bundles=bundles)
        assert res.phase == "CLOSED"
        assert res.crown is not None and res.crown.bundle_id == "strong"
        assert len(ledger.history) == 1
        assert fleet.status()["leaked_containers"] == 0

        # Cancel in-flight JudgePool calls directly -> clean state, zero warnings
        slow_jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=10.0, clock=clock), clock=clock)
        jtasks = [
            asyncio.create_task(slow_jpool.call_once(JudgeRequest(f"c-{i}", "s1", "rubric", "p", "QUALITY=0.5")))
            for i in range(10)
        ]
        await clock.sleep(0.1)
        for jt in jtasks:
            jt.cancel()
        await asyncio.gather(*jtasks, return_exceptions=True)
        assert slow_jpool._in_flight == 0
        assert slow_jpool._half_open_in_flight == 0
        clock.close()

    asyncio.run(_run())


def test_attack_loop3_resource_exhaustion_tiny_pods_disk_full_judge_1000_and_zero_grading_pods() -> None:
    """Tiny pods (max_containers=1), disk-full failover, judge concurrency=1 x 1000 calls, zero healthy grading pods."""

    async def _run() -> None:
        clock = SimClock()

        # 1. Tiny pods (max_containers=1, 2 eval pods) under 24 concurrent acquires
        tiny_fleet = MockSandboxFleet(num_eval_pods=2, num_grading_pods=1, pod_max_containers=1, clock=clock)

        async def _use_slot(i: int) -> None:
            async with tiny_fleet.sandbox("tsarena/swe-repo:v1", f"t-{i}", priority="eval", timeout=60.0) as h:
                res = await tiny_fleet.exec(h, f"echo ok-{i}")
                assert res.exit_code == 0

        await asyncio.gather(*(_use_slot(i) for i in range(24)))
        assert tiny_fleet.status()["leaked_containers"] == 0
        assert tiny_fleet.status()["peak_live_containers"] <= 2

        # 2. Disk-full on pod-0 -> cold pull automatically fails over to pod-1; all disk-full -> SandboxLost (no hang!)
        disk_fleet = MockSandboxFleet(num_eval_pods=2, num_grading_pods=1, clock=clock)
        disk_fleet.pods["eval-pod-0"].disk_full = True
        async with disk_fleet.sandbox("tsarena/brand-new:v1", "df-1", priority="eval") as h:
            assert h.pod_id == "eval-pod-1"
        disk_fleet.pods["eval-pod-1"].disk_full = True
        with pytest.raises(SandboxLost, match="disk_full"):
            await disk_fleet.acquire("tsarena/another-new:v1", "df-2", priority="eval", timeout=10.0)
        assert disk_fleet.status()["leaked_containers"] == 0

        # 3. Zero healthy grading pods -> grading falls back to healthy eval pods and completes cleanly!
        nograde_fleet = MockSandboxFleet(num_eval_pods=2, num_grading_pods=2, clock=clock, pod_recovery_s=1000.0)
        nograde_fleet.kill_pod("grade-pod-0")
        nograde_fleet.kill_pod("grade-pod-1")
        async with nograde_fleet.sandbox("tsarena/swe-repo:v1", "grade:t1", priority="grading") as hg:
            assert hg.pod_id.startswith("eval-pod-")
            res = await nograde_fleet.exec(hg, "grade:swe:t1:expected=PASS:output=PASS")
            assert res.stdout == "GRADE_PASS"
        assert nograde_fleet.status()["leaked_containers"] == 0

        # 4. JudgePool concurrency=1 with 1,000 concurrent calls -> completes cleanly with max_observed_concurrency == 1
        jpool = JudgePool(
            MockJudgeBackend(noise_std=0.0, base_latency_s=0.01, clock=clock),
            config=JudgePoolConfig(max_concurrency=1, max_retries=1, call_timeout_s=5.0),
            rng=random.Random(1),
            clock=clock,
        )
        reqs = [JudgeRequest(f"q-{i}", "s1", "rubric", "p", "QUALITY=0.75") for i in range(1000)]
        verdicts = await asyncio.gather(*(jpool.call_once(r) for r in reqs))
        assert len(verdicts) == 1000
        assert jpool.max_observed_concurrency == 1
        assert jpool._in_flight == 0

        clock.close()

    asyncio.run(_run())
