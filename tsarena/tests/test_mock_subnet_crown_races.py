"""Realistic close-race crown tests, specialist weight sensitivity, infra-faulted winner, dedupe/corrupt, and all-replica pod loss."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

from tsarena.envs import FamilyMixConfig, Grade, JudgePool, MockJudgeBackend, score_mixed_cohort
from tsarena.mock_subnet import (
    EpochConfig,
    EpochController,
    KingLedger,
    MockChainQueue,
    MockEvalCluster,
    MockSandboxFleet,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
    run_crown_race_study,
)


def test_crown_race_accuracy_by_gap_and_chaos_stability() -> None:
    """Measure unbiased 1v1 crown accuracy across gaps (0.01, 0.02, 0.05, 0.10) x 20 seeds.

    Verifies:
      - Zero systematic scoring bias: mean(measured margin) is within ~1.5 SE of true gap
        for every gap (clean and heavy).
      - At gap=0.01, clean and heavy crown accuracy >= 0.50.
      - At 1,000 tasks/epoch (safe gap = 0.03), gap=0.05 achieves exact 1.00 accuracy.
      - Chaos does not degrade accuracy relative to clean (chaos == clean seat == 1.0).
    """
    study_200 = run_crown_race_study(
        gaps=(0.01, 0.02, 0.05, 0.10),
        seeds=tuple(range(1, 21)),
        tasks_per_family=50,
        num_peers=1,
    )
    assert set(study_200.keys()) == {"0.01", "0.02", "0.05", "0.10"}

    for key, row in study_200.items():
        gap = row["gap"]
        for mode in ("clean", "heavy"):
            st = row[mode]
            assert st["leaked_containers"] == 0
            assert st["unaccounted_faults"] == 0
            assert st["std_margin"] > 0.0
            # Direct unbiasedness check: mean(measured margin) within ~1.5 SE of true gap
            assert abs(st["mean_margin"] - gap) <= max(1.5 * st["se_margin"], 0.005), (
                f"bias detected at gap={gap} {mode}: mean={st['mean_margin']} se={st['se_margin']}"
            )
        assert row["chaos_matches_clean_rate"] == 1.0

    # At gap=0.01, crown accuracy MUST be >= 0.50 (better than a coin flip)
    assert study_200["0.01"]["clean"]["crown_accuracy"] >= 0.50
    assert study_200["0.01"]["heavy"]["crown_accuracy"] >= 0.50

    # Mean margin increases monotonically with gap
    margins = [study_200[k]["clean"]["mean_margin"] for k in ("0.01", "0.02", "0.05", "0.10")]
    assert margins == sorted(margins)

    # At 1,000 tasks/epoch (250/family x 4), gap=0.05 is well above safe_gap (0.03) -> exact 1.00
    study_1000 = run_crown_race_study(
        gaps=(0.05,),
        seeds=tuple(range(1, 21)),
        tasks_per_family=250,
        num_peers=1,
    )
    assert study_1000["0.05"]["clean"]["crown_accuracy"] == 1.0
    assert study_1000["0.05"]["heavy"]["crown_accuracy"] == 1.0
    assert study_1000["0.05"]["chaos_matches_clean_rate"] == 1.0


def test_non_stalling_seat_not_trimmed_during_long_infra_recovery() -> None:
    """Infra-recovery wait (engine restart > stall_minutes) must NOT falsely trim a healthy seat."""

    async def _run() -> None:
        from tsarena.mock_subnet import ChaosConfig, FaultInjector

        clock = SimClock()
        # Engine restart takes 400s (6.67 sim-min), exceeding stall_minutes=5.0!
        faults = FaultInjector(ChaosConfig(vllm_engine_restart_rate=1.0), seed=99)
        fleet = MockSandboxFleet(clock=clock, fault_injector=faults)
        cluster = MockEvalCluster(
            seed=99,
            clock=clock,
            fault_injector=faults,
            engine_restart_s=400.0,
        )
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.05, clock=clock), clock=clock)
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": 4}, normalization="raw")
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=99)
        ctrl = EpochController(
            cluster=cluster,
            fleet=fleet,
            judge_pool=jpool,
            generator=gen,
            ledger=KingLedger(),
            clock=clock,
            config=EpochConfig(seat_minutes=200.0, stall_minutes=5.0, family_mix=mix),
            fault_injector=faults,
            seed=99,
        )
        healthy = generate_synthetic_lora(
            bundle_id="healthy-seat",
            hotkey="hk-healthy",
            registration_id="r1",
            seed=1,
            profile=make_profile("strong_overall", base_quality=0.90),
        )
        try:
            res = await ctrl.run_epoch(1, bundles=[healthy], allow_crash_injection=False)
            assert res.trimmed_seats == {}
            assert res.eligible_seats == ["healthy-seat"]
            assert ctrl.false_disqualifications == 0
            acc = faults.accounting()
            assert acc["totals"]["unaccounted"] == 0
            assert acc["totals"]["trimmed"] == 0
            assert acc["trimmed_by_seat"] == {}
            assert acc["by_type"]["vllm_engine_restart"]["recovered"] > 0
        finally:
            clock.close()

    asyncio.run(_run())


def test_category_specialist_wins_high_weight_loses_low_weight() -> None:
    async def _run(math_weight: float) -> str:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=77, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.01, base_latency_s=0.05, clock=clock), clock=clock)
        other_w = (1.0 - math_weight) / 3.0
        mix = FamilyMixConfig(
            weights={"math": math_weight, "code": other_w, "ifeval": other_w, "sql_data": other_w},
            tasks_per_family={"math": 25, "code": 25, "ifeval": 25, "sql_data": 25},
            normalization="raw",
        )
        gen = TaskGeneratorService(families=list(mix.tasks_per_family.keys()), fleet=fleet, clock=clock, seed=77)
        ledger = KingLedger(hold_epochs=5)
        ctrl = EpochController(
            cluster=cluster,
            fleet=fleet,
            judge_pool=jpool,
            generator=gen,
            ledger=ledger,
            clock=clock,
            config=EpochConfig(family_mix=mix),
            seed=77,
        )
        specialist = generate_synthetic_lora(
            bundle_id="specialist-math",
            hotkey="hk-spec",
            registration_id="r1",
            seed=1,
            profile=make_profile("category_specialist", specialist_family="math", base_quality=0.45),
        )
        generalist = generate_synthetic_lora(
            bundle_id="generalist",
            hotkey="hk-gen",
            registration_id="r2",
            seed=2,
            profile=make_profile("strong_overall", base_quality=0.72),
        )
        try:
            res = await ctrl.run_epoch(1, bundles=[specialist, generalist], allow_crash_injection=False)
            assert res.crown is not None
            return res.crown.bundle_id
        finally:
            clock.close()

    assert asyncio.run(_run(0.75)) == "specialist-math"
    assert asyncio.run(_run(0.10)) == "generalist"


def test_infra_faulted_strongest_seat_still_wins_via_common_task_scoring() -> None:
    """Strongest seat loses 40% of its tasks to infra_error; common-task scoring still crowns it."""
    rng = random.Random(123)
    grades: list[Grade] = []
    for i in range(50):
        tid = f"swe-{i:03d}"
        # Strongest seat hits infra_error on 40% of tasks (even indices < 40)
        if i % 5 in (0, 1):
            grades.append(Grade(tid, "swe", "strong", None, "infra_error"))
        else:
            grades.append(Grade(tid, "swe", "strong", 1.0 if rng.random() < 0.90 else 0.0, "ok"))
        grades.append(Grade(tid, "swe", "weak", 1.0 if rng.random() < 0.50 else 0.0, "ok"))

    mix = FamilyMixConfig(weights={"swe": 1.0}, tasks_per_family={"swe": 50}, normalization="zscore")
    scored = score_mixed_cohort(grades, ["strong", "weak"], mix)
    assert len(scored.common_tasks_by_family["swe"]) == 30
    assert len(scored.dropped_tasks_by_family["swe"]) == 20
    assert scored.ranked_seats()[0][0] == "strong"


def test_duplicate_and_corrupted_best_bundle_intake_and_crowning(tmp_path: Path) -> None:
    """Earliest-queued copy of best bundle wins; later duplicate & corrupted copy are rejected."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=55, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.01, base_latency_s=0.05, clock=clock), clock=clock)
        mix = FamilyMixConfig(
            weights={"math": 0.5, "code": 0.5},
            tasks_per_family={"math": 12, "code": 12},
            normalization="zscore",
        )
        gen = TaskGeneratorService(families=["math", "code"], fleet=fleet, clock=clock, seed=55)
        ledger = KingLedger(hold_epochs=5)
        queue = MockChainQueue()

        best_orig = generate_synthetic_lora(
            bundle_id="best-earliest",
            hotkey="hk-earliest",
            registration_id="r1",
            seed=100,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        best_dup = generate_synthetic_lora(
            bundle_id="best-late-dup",
            hotkey="hk-copycat",
            registration_id="r2",
            seed=0,
            profile=make_profile("duplicate", base_quality=0.95),
            clone_blob_from=best_orig,
        )
        best_corrupt = generate_synthetic_lora(
            bundle_id="best-corrupt",
            hotkey="hk-corrupt",
            registration_id="r3",
            seed=101,
            profile=make_profile("strong_overall", base_quality=0.99),
            corrupt_mode="bad_checksum",
        )
        runner_up = generate_synthetic_lora(
            bundle_id="runner-up",
            hotkey="hk-runner",
            registration_id="r4",
            seed=102,
            profile=make_profile("weak_baseline", base_quality=0.35),
        )

        assert queue.submit(best_orig).accepted
        dup_rec = queue.submit(best_dup)
        assert not dup_rec.accepted and dup_rec.duplicate_of == "best-earliest"
        corrupt_rec = queue.submit(best_corrupt)
        assert not corrupt_rec.accepted and corrupt_rec.reason == "checksum_mismatch"
        assert queue.submit(runner_up).accepted

        ctrl = EpochController(
            cluster=cluster,
            fleet=fleet,
            judge_pool=jpool,
            generator=gen,
            ledger=ledger,
            clock=clock,
            config=EpochConfig(family_mix=mix),
            checkpoint_dir=tmp_path / "ckpts",
            seed=55,
        )
        try:
            res = await ctrl.run_epoch(1, queue=queue, allow_crash_injection=False)
            assert res.crown is not None
            assert res.crown.bundle_id == "best-earliest"
            assert res.crown.hotkey == "hk-earliest"
        finally:
            clock.close()

    asyncio.run(_run())


def test_all_replicas_of_image_killed_mid_epoch_triggers_cold_fallback() -> None:
    """Killing EVERY pod caching a hot image mid-epoch forces cold fallback onto a surviving pod."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(
            num_eval_pods=3,
            num_grading_pods=2,
            image_replicas=2,
            clock=clock,
            pod_recovery_s=60.0,
        )
        try:
            await fleet.push_manifest(1, ["tsarena/hot-img:v1"], [])
            cached_eval_pods = [
                pid
                for pid, p in fleet.pods.items()
                if p.role == "eval" and "tsarena/hot-img:v1" in p.cached_images
            ]
            assert len(cached_eval_pods) == 2

            # Kill ALL eval pods that have the image cached!
            for pid in cached_eval_pods:
                fleet.kill_pod(pid, reason="rack_power_loss")

            cold_before = fleet.cold_pulls
            # Acquire MUST cold-fallback to the 3rd surviving eval pod and pull the image!
            async with fleet.sandbox("tsarena/hot-img:v1", "task-cold-recovery", priority="eval") as h:
                assert h.pod_id not in cached_eval_pods
                assert fleet.cold_pulls == cold_before + 1
                res = await fleet.exec(h, "echo recovered")
                assert res.exit_code == 0

            assert fleet.status()["leaked_containers"] == 0
        finally:
            clock.close()

    asyncio.run(_run())
