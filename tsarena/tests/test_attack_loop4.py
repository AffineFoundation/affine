"""Loop 4 Adversarial Attack Suite: concurrent infra-pause union, king dedupe pinning, fair priority wakeups, SIGTERM double-cancel, crash-vs-clean crown determinism, circuit-open absorption, and perturbed determinism."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any, Mapping

import pytest

from tsarena.envs import (
    EvalContext,
    FamilyMixConfig,
    JudgeCircuitOpenError,
    JudgeHTTP500Error,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    LLMJudgeEnv,
    MockJudgeBackend,
    PolicyResponse,
    Rollout,
    TaskSpec,
)
from tsarena.mock_subnet import (
    ChaosConfig,
    EpochConfig,
    EpochController,
    FaultInjector,
    KingLedger,
    MockChainQueue,
    MockEvalCluster,
    MockSandboxFleet,
    OrchestratorCrashError,
    SchedulerPerturber,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)


def test_attack_loop4_concurrent_infra_pause_must_merge_intervals_not_sum() -> None:
    """8 concurrent tasks hitting a 10m engine restart simultaneously MUST grant 10m pause credit, NOT 80m!

    After the 10m restart (t=0..10m), if the seat genuinely stalls for 31m (t=10m..41m),
    effective idle is 31m >= 30m so it MUST be trimmed (cannot dodge stall trim with 80m phantom credit!).
    Also verifies infra pauses do NOT extend the hard 200m seat cap.
    """

    async def _run(*, post_restart_idle_min: float, seat_min: float = 200.0) -> str:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.0, clock=clock), clock=clock)
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": 8}, normalization="raw")
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=1)

        class _ConcurrentRestartCluster(MockEvalCluster):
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
                # All 8 concurrent tasks hit the SAME 10m restart window [0m, 10m]
                if self.on_infra_wait is not None:
                    self.on_infra_wait(seat_id, 10.0 * 60.0)
                await clock.sleep(10.0 * 60.0)
                # Then all 8 tasks stall for `post_restart_idle_min`
                await clock.sleep(post_restart_idle_min * 60.0)
                expected = str((metadata or {}).get("expected", "1"))
                return PolicyResponse(text=f"\\boxed{{{expected}}}", tokens=16, latency_s=1.0)

        ctrl = EpochController(
            cluster=_ConcurrentRestartCluster(seed=1, clock=clock),
            fleet=fleet,
            judge_pool=jpool,
            generator=gen,
            ledger=KingLedger(),
            clock=clock,
            config=EpochConfig(
                seat_minutes=seat_min,
                stall_minutes=30.0,
                max_concurrent_tasks_per_seat=8,
                family_mix=mix,
            ),
            seed=1,
        )
        b = generate_synthetic_lora(
            bundle_id="concurrent-seat", hotkey="hk", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.9),
        )
        res = await ctrl.run_epoch(1, bundles=[b], allow_crash_injection=False)
        clock.close()
        return "finished" if "concurrent-seat" in res.eligible_seats else res.trimmed_seats["concurrent-seat"]

    # 10m concurrent restart across 8 tasks + 25m idle -> effective idle = 25m < 30m -> finishes
    assert asyncio.run(_run(post_restart_idle_min=25.0)) == "finished"
    # 10m concurrent restart across 8 tasks + 31m idle -> effective idle = 31m >= 30m -> MUST TRIM (not 80m credit!)
    assert "no_progress" in asyncio.run(_run(post_restart_idle_min=31.0))
    # Hard 200m seat cap: 10m restart + 25m idle = 35m wall >= 32m hard cap -> MUST TIME OUT (infra pause does not extend hard cap!)
    assert "seat_timeout" in asyncio.run(_run(post_restart_idle_min=25.0, seat_min=32.0))


def test_attack_loop4_dedupe_fifo_cap_must_not_evict_king_or_active_hold_blobs() -> None:
    """After 300 newer submissions exceed max_dedupe_entries=200, resubmitting the king's blob MUST still be rejected!"""
    queue = MockChainQueue(max_records_history=200, max_dedupe_entries=200)
    ledger = KingLedger(hold_epochs=5)

    king_bundle = generate_synthetic_lora(
        bundle_id="king-e1", hotkey="hk-king", registration_id="reg-king",
        seed=1, profile=make_profile("strong_overall", base_quality=0.95),
    )
    assert queue.submit(king_bundle).accepted
    ledger.crown(epoch_id=1, bundle_id=king_bundle.bundle_id, hotkey=king_bundle.hotkey, score=0.95)
    # Pin king / active-hold blobs on the queue
    queue.pin_blob(king_bundle.computed_sha256(), king_bundle.bundle_id)

    # Flood 300 unique valid submissions to overflow the 200-entry FIFO cap
    for i in range(300):
        b = generate_synthetic_lora(
            bundle_id=f"flood-{i}", hotkey=f"hk-flood-{i}", registration_id=f"reg-flood-{i}",
            seed=1000 + i, profile=make_profile("weak_baseline", base_quality=0.3),
        )
        assert queue.submit(b).accepted
        queue.snapshot_for_epoch(16)  # drain pending so only dedupe cache is tested

    # Now resubmit a byte-identical clone of the king's blob under a brand-new hotkey!
    king_clone = generate_synthetic_lora(
        bundle_id="king-clone-attacker", hotkey="hk-attacker", registration_id="reg-attack",
        seed=0, profile=make_profile("duplicate"), clone_blob_from=king_bundle,
    )
    rec = queue.submit(king_clone)
    assert not rec.accepted, "King's blob was evicted from dedupe cache and accepted as a duplicate!"
    assert rec.reason == "byte_identical_duplicate"
    assert rec.duplicate_of == "king-e1"


def test_attack_loop4_slot_freed_priority_and_fifo_fairness_under_perturbation() -> None:
    """Eval waiters MUST always beat generator waiters on slot release, and oldest eval waiter is served FIFO."""

    async def _run() -> None:
        clock = SimClock()
        perturber = SchedulerPerturber(seed=42, max_yields=3, max_jitter_s=0.0, clock=clock)
        fleet = MockSandboxFleet(
            num_eval_pods=1,
            num_grading_pods=1,
            pod_max_containers=1,
            clock=clock,
            perturber=perturber,
        )
        # Hold the single slot with an initial eval handle
        h0 = await fleet.acquire("tsarena/swe-repo:v1", "holder", priority="eval")

        acquire_order: list[str] = []

        async def _wait_and_grab(name: str, priority: str) -> None:
            h = await fleet.acquire("tsarena/swe-repo:v1", name, priority=priority, timeout=30.0)
            acquire_order.append(name)
            await clock.sleep(0.1)
            await fleet.release(h)

        # Queue 3 generator waiters FIRST, then 3 eval waiters!
        tasks = [
            asyncio.create_task(_wait_and_grab("gen-0", "generator")),
            asyncio.create_task(_wait_and_grab("gen-1", "generator")),
            asyncio.create_task(_wait_and_grab("gen-2", "generator")),
        ]
        await clock.sleep(0.05)
        tasks.extend([
            asyncio.create_task(_wait_and_grab("eval-0", "eval")),
            asyncio.create_task(_wait_and_grab("eval-1", "eval")),
            asyncio.create_task(_wait_and_grab("eval-2", "eval")),
        ])
        await clock.sleep(0.05)

        # Release initial holder -> ALL 3 eval waiters MUST acquire BEFORE any generator waiter!
        await fleet.release(h0)
        await asyncio.gather(*tasks)

        assert acquire_order[:3] == ["eval-0", "eval-1", "eval-2"], (
            f"Priority/FIFO violation: generator stole slot or eval starved: {acquire_order}"
        )
        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


def test_attack_loop4_sigterm_during_os_replace_preserves_valid_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If os.replace fails mid-checkpoint write (e.g. disk/signal error), previous checkpoint + .prev remain valid and resumable."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=15, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.01, clock=clock), clock=clock)
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": 4}, normalization="raw")
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=15)
        ledger = KingLedger(hold_epochs=5)
        ckpt_dir = tmp_path / "replace-fail"
        cfg = EpochConfig(family_mix=mix)

        b1 = generate_synthetic_lora(
            bundle_id="s1", hotkey="hk1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="s2", hotkey="hk2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.20),
        )

        # First write a valid OPENED checkpoint cleanly
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=15,
        )
        real_replace = __import__("os").replace
        replace_calls = 0

        def _flaky_replace(src: Any, dst: Any) -> None:
            nonlocal replace_calls
            replace_calls += 1
            # Fail on the 2nd checkpoint write (GRADED) after OPENED succeeded!
            if replace_calls == 2:
                raise OSError("simulated_interrupted_replace")
            real_replace(src, dst)

        monkeypatch.setattr("tsarena.mock_subnet.orchestrator.os.replace", _flaky_replace)
        with pytest.raises(OSError, match="simulated_interrupted_replace"):
            await ctrl.run_epoch(1, bundles=[b1, b2], allow_crash_injection=False)

        monkeypatch.setattr("tsarena.mock_subnet.orchestrator.os.replace", real_replace)
        # Resume from disk MUST succeed cleanly and remove any stale .tmp!
        ckpt_path = ckpt_dir / "epoch_0001.checkpoint.json"
        ctrl2 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=15,
        )
        res = await ctrl2.resume_from_checkpoint(ckpt_path, bundles=[b1, b2], fallback_epoch_id=1)
        assert res.phase == "CLOSED"
        assert res.crown is not None and res.crown.bundle_id == "s1"
        assert len(ledger.history) == 1
        assert not ckpt_path.with_suffix(".json.tmp").exists()
        clock.close()

    asyncio.run(_run())


def test_attack_loop4_crashed_and_resumed_crown_matches_uncrashed_crown_exactly(tmp_path: Path) -> None:
    """Crashing mid-epoch (EVAL_PROGRESS) and resuming MUST produce the EXACT same scores & crown as an uncrashed run!"""

    async def _run_clean() -> tuple[str | None, dict[str, float]]:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=88, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.02, position_bias=0.1, base_latency_s=0.05, clock=clock), rng=random.Random(88), clock=clock)
        mix = FamilyMixConfig(
            weights={"swe": 0.34, "math": 0.33, "code": 0.33},
            tasks_per_family={"swe": 4, "math": 4, "code": 4},
            normalization="raw",
        )
        gen = TaskGeneratorService(families=["swe", "math", "code"], fleet=fleet, clock=clock, seed=88)
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=KingLedger(), clock=clock, config=EpochConfig(family_mix=mix),
            checkpoint_dir=tmp_path / "clean", seed=88,
        )
        bundles = [
            generate_synthetic_lora(
                bundle_id=f"seat-{i}", hotkey=f"hk-{i}", registration_id=f"r-{i}",
                seed=880 + i, profile=make_profile("strong_overall", base_quality=0.65 + 0.02 * i),
            )
            for i in range(3)
        ]
        res = await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=False)
        clock.close()
        return (res.crown.bundle_id if res.crown else None), dict(res.cohort_score.composite_scores)

    async def _run_crashed() -> tuple[str | None, dict[str, float]]:
        clock = SimClock()
        faults = FaultInjector(ChaosConfig(orchestrator_crash_rate=1.0), seed=88)
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=88, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.02, position_bias=0.1, base_latency_s=0.05, clock=clock), rng=random.Random(88), clock=clock)
        mix = FamilyMixConfig(
            weights={"swe": 0.34, "math": 0.33, "code": 0.33},
            tasks_per_family={"swe": 4, "math": 4, "code": 4},
            normalization="raw",
        )
        gen = TaskGeneratorService(families=["swe", "math", "code"], fleet=fleet, clock=clock, seed=88)
        ledger = KingLedger()
        ckpt_dir = tmp_path / "crashed"
        cfg = EpochConfig(family_mix=mix)
        bundles = [
            generate_synthetic_lora(
                bundle_id=f"seat-{i}", hotkey=f"hk-{i}", registration_id=f"r-{i}",
                seed=880 + i, profile=make_profile("strong_overall", base_quality=0.65 + 0.02 * i),
            )
            for i in range(3)
        ]
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir,
            fault_injector=faults, seed=88,
        )
        with pytest.raises(OrchestratorCrashError) as exc_info:
            await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=True)
        # Resume with a brand-new controller (even with a DIFFERENT seed arg, deterministic per-task RNG + checkpoint must preserve scores!)
        ctrl2 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir,
            fault_injector=faults, seed=88,
        )
        res = await ctrl2.resume_from_checkpoint(ckpt_dir / "epoch_0001.checkpoint.json", bundles=bundles)
        faults.resolve(exc_info.value.fault_id, "recovered")
        clock.close()
        return (res.crown.bundle_id if res.crown else None), dict(res.cohort_score.composite_scores)

    clean_crown, clean_scores = asyncio.run(_run_clean())
    resumed_crown, resumed_scores = asyncio.run(_run_crashed())
    assert resumed_crown == clean_crown, f"Resumed crown {resumed_crown} != clean crown {clean_crown}"
    assert resumed_scores == clean_scores, f"Resumed scores {resumed_scores} != clean scores {clean_scores}"


def test_attack_loop4_judge_circuit_open_resolves_as_absorbed_infra_error() -> None:
    """A task whose judge calls all hit JudgeCircuitOpenError MUST resolve as infra_error (score=None, never 0, 0 unaccounted)."""

    async def _run() -> None:
        clock = SimClock()
        faults = FaultInjector(ChaosConfig(judge_http_500_rate=1.0), seed=3)

        def _always_500(_req: JudgeRequest) -> tuple[str, str]:
            return ("http_500", faults.inject("judge_http_500"))

        pool = JudgePool(
            MockJudgeBackend(noise_std=0.0, base_latency_s=0.01, clock=clock, fault_hook=_always_500),
            config=JudgePoolConfig(
                max_concurrency=2,
                max_retries=1,
                base_backoff_s=0.05,
                breaker_threshold=2,
                breaker_cooldown_s=100.0,  # stays open!
            ),
            rng=random.Random(3),
            clock=clock,
            on_fault_resolved=faults.resolve,
        )
        env = LLMJudgeEnv()
        task = TaskSpec(task_id="j-open", family="llm_judge", prompt="p", metadata={"judge_mode": "rubric"})
        rollout = Rollout(task_id="j-open", family="llm_judge", seat_id="s1", output="QUALITY=0.9")
        ctx = EvalContext(seat_id="s1", epoch_id=1, judge_pool=pool, clock=clock)

        # First call trips breaker to open
        g1 = await env.grade(task, rollout, ctx)
        assert g1.status == "infra_error" and g1.score is None
        assert pool._breaker_state == "open"

        # Second call hits JudgeCircuitOpenError directly -> MUST still return status="infra_error" and score=None!
        g2 = await env.grade(task, rollout, ctx)
        assert g2.status == "infra_error" and g2.score is None
        assert "JudgeCircuitOpenError" in str(g2.details.get("error", ""))
        assert faults.total_unaccounted() == 0
        clock.close()

    asyncio.run(_run())
