"""Tests for EpochController: auto-close, stall trim, timeout, speculative top-2, and checkpoint resume."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import pytest

from tsarena.envs import FamilyMixConfig, JudgePool, MockJudgeBackend
from tsarena.mock_subnet import (
    CHECKPOINT_SCHEMA_VERSION,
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


def _make_harness(tmp_path: Path, *, chaos_cfg: ChaosConfig | None = None, seed: int = 11):
    clock = SimClock()
    faults = FaultInjector(chaos_cfg or ChaosConfig.off(), seed=seed)
    fleet = MockSandboxFleet(clock=clock, fault_injector=faults)
    cluster = MockEvalCluster(seed=seed, clock=clock, fault_injector=faults)
    judge_pool = JudgePool(
        MockJudgeBackend(noise_std=0.01, position_bias=0.1, base_latency_s=0.1, clock=clock),
        rng=random.Random(seed),
        clock=clock,
    )
    mix = FamilyMixConfig(
        weights={"swe": 0.25, "math": 0.25, "ifeval": 0.25, "llm_judge": 0.25},
        tasks_per_family={"swe": 2, "math": 3, "ifeval": 2, "llm_judge": 2},
        normalization="zscore",
    )
    gen = TaskGeneratorService(families=list(mix.tasks_per_family.keys()), fleet=fleet, clock=clock, seed=seed)
    ledger = KingLedger(hold_epochs=5)
    cfg = EpochConfig(seat_minutes=200.0, stall_minutes=30.0, family_mix=mix)
    ctrl = EpochController(
        cluster=cluster,
        fleet=fleet,
        judge_pool=judge_pool,
        generator=gen,
        ledger=ledger,
        clock=clock,
        config=cfg,
        checkpoint_dir=tmp_path / "ckpts",
        fault_injector=faults,
        seed=seed,
    )
    return clock, faults, fleet, cluster, judge_pool, gen, ledger, cfg, ctrl


def test_orchestrator_auto_close_stall_trim_and_top2_handoff(tmp_path: Path) -> None:
    async def _run() -> None:
        clock, _, fleet, cluster, _, gen, ledger, _, ctrl = _make_harness(tmp_path)
        try:
            await gen.refill_once(epoch_hint=1, max_new_per_family=4)
            strong = generate_synthetic_lora(
                bundle_id="seat-strong",
                hotkey="hk-strong",
                registration_id="r1",
                seed=1,
                profile=make_profile("strong_overall", base_quality=0.95),
            )
            weak = generate_synthetic_lora(
                bundle_id="seat-weak",
                hotkey="hk-weak",
                registration_id="r2",
                seed=2,
                profile=make_profile("weak_baseline", base_quality=0.25),
            )
            stall = generate_synthetic_lora(
                bundle_id="seat-stall",
                hotkey="hk-stall",
                registration_id="r3",
                seed=3,
                profile=make_profile("stalling", base_quality=0.60),
            )

            res = await ctrl.run_epoch(1, bundles=[strong, weak, stall])
            assert res.phase == "CLOSED"
            # Auto-closed right after stalling seat trimmed (~30m), far below 200m seat_minutes!
            assert (res.closed_at - res.opened_at) < 60.0 * 60.0
            assert "seat-stall" in res.trimmed_seats
            assert set(res.eligible_seats) == {"seat-strong", "seat-weak"}
            assert ctrl.false_disqualifications == 0
            assert res.crown is not None
            assert res.crown.bundle_id == "seat-strong"
            assert res.speculative_top2 == ["seat-strong", "seat-weak"]
            assert cluster.current_king_id == "seat-strong"
            assert ledger.current_king is not None and ledger.current_king.bundle_id == "seat-strong"
            assert fleet.status()["leaked_containers"] == 0
        finally:
            clock.close()

    asyncio.run(_run())


def test_orchestrator_mid_epoch_crash_and_idempotent_checkpoint_resume(tmp_path: Path) -> None:
    async def _run() -> None:
        # Force orchestrator_crash_rate=1.0 so the first run ALWAYS crashes mid-epoch
        clock, faults, fleet, cluster, judge_pool, gen, ledger, cfg, ctrl = _make_harness(
            tmp_path,
            chaos_cfg=ChaosConfig(orchestrator_crash_rate=1.0),
            seed=23,
        )
        try:
            await gen.refill_once(epoch_hint=1, max_new_per_family=4)
            b1 = generate_synthetic_lora(
                bundle_id="seat-A",
                hotkey="hk-A",
                registration_id="r1",
                seed=10,
                profile=make_profile("strong_overall", base_quality=0.95),
            )
            b2 = generate_synthetic_lora(
                bundle_id="seat-B",
                hotkey="hk-B",
                registration_id="r2",
                seed=20,
                profile=make_profile("weak_baseline", base_quality=0.20),
            )
            bundles = [b1, b2]

            with pytest.raises(OrchestratorCrashError):
                await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=True)

            # Zero leaked containers even after abrupt crash!
            assert fleet.status()["leaked_containers"] == 0

            ckpt_path = tmp_path / "ckpts" / "epoch_0001.checkpoint.json"
            assert ckpt_path.exists()
            ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            assert ckpt_data["schema_version"] == CHECKPOINT_SCHEMA_VERSION
            assert ckpt_data["phase"] == "EVAL_PROGRESS"
            partial_grades = len(ckpt_data["grades"])
            assert 0 < partial_grades < len(bundles) * cfg.family_mix.total_tasks()

            # Fresh controller resumes cleanly from checkpoint
            resumed_ctrl = EpochController(
                cluster=cluster,
                fleet=fleet,
                judge_pool=judge_pool,
                generator=gen,
                ledger=ledger,
                clock=clock,
                config=cfg,
                checkpoint_dir=tmp_path / "ckpts",
                fault_injector=faults,
                seed=23,
            )
            res = await resumed_ctrl.resume_from_checkpoint(ckpt_path, bundles=bundles)
            assert res.resumed_from_checkpoint is True
            assert res.phase == "CLOSED"
            # Exact task*seat count -> zero double counting!
            expected_total = len(bundles) * cfg.family_mix.total_tasks()
            assert len(res.grades) == expected_total
            assert len(res.rollouts) == expected_total
            assert res.crown is not None and res.crown.bundle_id == "seat-A"
            assert fleet.status()["leaked_containers"] == 0
        finally:
            clock.close()

    asyncio.run(_run())
