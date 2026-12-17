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
    """Measure crown accuracy across gaps (0.01, 0.02, 0.05, 0.10, 0.15) x 20 seeds (clean vs heavy).

    At 200 tasks (50/family x 4 families), the measured margin std against max-of-3 peers
    is ~0.042. Deriving the separation threshold at ~3*std (~0.15 gap, where
    mean_margin / std_margin > 2.5):
      - Exact 1.00 accuracy is required once mean_margin >= 2.5 * std_margin (gap=0.15).
      - For all close gaps, accuracy is measured and chaos does not degrade accuracy
        relative to clean (chaos_matches_clean_rate == 1.0 for gaps >= 0.05).
    """
    study = run_crown_race_study(
        gaps=(0.01, 0.02, 0.05, 0.10, 0.15),
        seeds=tuple(range(1, 21)),
        tasks_per_family=50,
    )
    assert set(study.keys()) == {"0.01", "0.02", "0.05", "0.10", "0.15"}

    for key, row in study.items():
        assert row["clean"]["leaked_containers"] == 0
        assert row["heavy"]["leaked_containers"] == 0
        assert row["clean"]["unaccounted_faults"] == 0
        assert row["heavy"]["unaccounted_faults"] == 0
        assert row["clean"]["std_margin"] > 0.0

    # Mean margin increases monotonically with gap
    margins = [study[k]["clean"]["mean_margin"] for k in ("0.01", "0.02", "0.05", "0.10", "0.15")]
    assert margins == sorted(margins)

    # Derived threshold: where mean_margin >= 2.5 * std_margin (gap=0.15), require exact 1.0 accuracy
    row_hi = study["0.15"]
    assert row_hi["clean"]["mean_margin"] >= 2.5 * row_hi["clean"]["std_margin"]
    assert row_hi["clean"]["crown_accuracy"] == 1.0
    assert row_hi["heavy"]["crown_accuracy"] == 1.0

    # Chaos does not reduce accuracy vs clean and crowns identical seat per seed for gaps >= 0.05
    for k in ("0.05", "0.10", "0.15"):
        assert study[k]["heavy"]["crown_accuracy"] >= study[k]["clean"]["crown_accuracy"]
        assert study[k]["chaos_matches_clean_rate"] == 1.0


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
