"""Loop 2 Adversarial Re-Attack Suite: targets Loop 1 fixes (half-open probe cancellation, .prev fallback, warm GC, UTF-8 truncation, memory caps)."""

from __future__ import annotations

import asyncio
import json
import math
import random
from pathlib import Path

import pytest

from tsarena.envs import (
    FamilyMixConfig,
    Grade,
    JudgeCircuitOpenError,
    JudgeHTTP500Error,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    JudgeVerdict,
    MockJudgeBackend,
    score_mixed_cohort,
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
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)


def test_attack_loop2_half_open_probe_cancelled_does_not_deadlock_breaker() -> None:
    """Cancel the single half-open probe mid-flight -> breaker must NOT stay permanently wedged in half_open!"""

    async def _run() -> None:
        clock = SimClock()
        probe_started = asyncio.Event()
        fail_mode = True

        class _CancelProbeBackend:
            async def evaluate(self, request: JudgeRequest, rng: random.Random) -> JudgeVerdict:
                if fail_mode:
                    await clock.sleep(0.05)
                    raise JudgeHTTP500Error("down")
                if request.task_id == "probe-cancel":
                    probe_started.set()
                    await clock.sleep(10.0)  # will be cancelled mid-probe!
                await clock.sleep(0.05)
                return JudgeVerdict(score=0.9, raw_label="0.9", latency_s=0.05)

        pool = JudgePool(
            _CancelProbeBackend(),
            config=JudgePoolConfig(
                max_concurrency=4,
                max_retries=2,
                base_backoff_s=0.1,
                breaker_threshold=2,
                breaker_cooldown_s=2.0,
                half_open_max_probes=1,
            ),
            rng=random.Random(1),
            clock=clock,
        )

        # Trip breaker to open
        for i in range(2):
            with pytest.raises((JudgeHTTP500Error, JudgeCircuitOpenError)):
                await pool.call_once(JudgeRequest(f"trip-{i}", "s1", "rubric", "p", "a"))
        assert pool._breaker_state == "open"

        # Backend heals, advance past cooldown, launch half-open probe and CANCEL it mid-flight!
        fail_mode = False
        await clock.sleep(2.5)
        probe_task = asyncio.create_task(
            pool.call_once(JudgeRequest("probe-cancel", "s1", "rubric", "p", "a"))
        )
        await probe_started.wait()
        probe_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe_task

        # Now another request MUST succeed cleanly (not wedged with _half_open_in_flight == 1!)
        verdict, _ = await pool.call_once(JudgeRequest("after-cancel", "s1", "rubric", "p", "a"))
        assert verdict.score == 0.9
        assert pool._breaker_state == "closed"
        assert pool._half_open_in_flight == 0
        clock.close()

    asyncio.run(_run())


def test_attack_loop2_prev_checkpoint_backup_preserves_progress_when_primary_corrupt(tmp_path: Path) -> None:
    """When primary checkpoint is corrupted mid-write, resume MUST fall back to .prev.json and preserve progress."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=19, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.01, clock=clock), clock=clock)
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": 6}, normalization="raw")
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=19)
        ledger = KingLedger(hold_epochs=5)
        cfg = EpochConfig(family_mix=mix)
        ckpt_dir = tmp_path / "prev-test"

        b1 = generate_synthetic_lora(
            bundle_id="s1", hotkey="hk1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="s2", hotkey="hk2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.20),
        )
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=19,
        )
        await ctrl.run_epoch(1, bundles=[b1, b2], allow_crash_injection=False)
        ckpt_path = ckpt_dir / "epoch_0001.checkpoint.json"
        prev_path = ckpt_path.with_suffix(".prev.json")
        assert prev_path.exists(), ".prev.json backup was not created!"

        # Corrupt the primary checkpoint, clear ledger, and resume -> MUST recover from .prev.json!
        ckpt_path.write_text("{corrupt truncated", encoding="utf-8")
        ledger.history.clear()

        ctrl2 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=19,
        )
        res = await ctrl2.resume_from_checkpoint(ckpt_path, bundles=[b1, b2])
        assert res.phase == "CLOSED"
        assert res.resumed_from_checkpoint is True
        assert res.crown is not None and res.crown.bundle_id == "s1"
        assert len(ledger.history) == 1
        clock.close()

    asyncio.run(_run())


def test_attack_loop2_utf8_multibyte_truncation_and_warm_gc_consistency() -> None:
    """Multi-byte UTF-8 truncation at odd byte boundary + warm containers cleaned on GC."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(num_eval_pods=2, num_grading_pods=2, clock=clock)

        # Multi-byte UTF-8 output ("🚀" is 4 bytes) truncated at 15 bytes -> valid UTF-8, <= 15 bytes
        async with fleet.sandbox("tsarena/swe-repo:v1", "utf8-t") as h:
            res = await fleet.exec(h, "echo " + ("🚀" * 100), max_output_bytes=15)
            assert res.truncated is True
            assert len(res.stdout.encode("utf-8")) <= 15
            assert res.stdout == "🚀🚀🚀"  # 3 * 4 = 12 bytes, cleanly truncated without broken surrogate

        # Warm pre-create then GC via push_manifest -> no dangling warm count for evicted image
        await fleet.pre_create("tsarena/old-img:v1", 3, lane="grading")
        await fleet.push_manifest(2, ["tsarena/new-img:v1"], [])
        for p in fleet.pods.values():
            if "tsarena/old-img:v1" not in p.cached_images:
                assert p.warm_for("tsarena/old-img:v1") == 0

        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


def test_attack_loop2_all_norm_modes_ties_and_bounded_state_growth() -> None:
    """Tie-break earliest-queued across zscore/rank/raw AND verify bounded state caps on queue/generator/faults."""
    grades = [
        Grade("m1", "math", "z_first", 1.0, "ok"),
        Grade("m1", "math", "a_second", 1.0, "ok"),
    ]
    for mode in ("zscore", "rank", "raw"):
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": 1}, normalization=mode)
        res = score_mixed_cohort(grades, ["z_first", "a_second"], mix)
        assert all(math.isfinite(v) for v in res.composite_scores.values())
        assert res.ranked_seats()[0][0] == "z_first", f"wrong tie-break in mode={mode}"

    # Bounded state growth checks on FaultInjector, MockChainQueue, TaskGeneratorService
    fi = FaultInjector(ChaosConfig.heavy(), seed=1)
    for i in range(1500):
        fid = fi.inject("container_oom")
        fi.resolve(fid, "recovered")
    # Resolved faults must be folded into counters, NOT retained forever in _records!
    assert len(fi._records) == 0, f"FaultInjector._records leaked {len(fi._records)} resolved entries!"
    assert fi.accounting()["totals"]["injected"] == 1500
    assert fi.accounting()["totals"]["recovered"] == 1500
    assert fi.accounting()["totals"]["unaccounted"] == 0

    q = MockChainQueue(max_records_history=200)
    for i in range(600):
        b = generate_synthetic_lora(
            bundle_id=f"b-{i}", hotkey=f"hk-{i}", registration_id=f"r-{i}",
            seed=i + 1, profile=make_profile("weak_baseline"),
        )
        q.submit(b)
    assert len(q.records) <= 200
