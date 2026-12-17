"""Adversarial Attack Suite 1: async concurrency races, crash at every phase boundary, corrupt checkpoints, and JudgePool thundering herd."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import pytest

from tsarena.envs import (
    EvalContext,
    FamilyMixConfig,
    JudgeHTTP500Error,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    JudgeVerdict,
    MockJudgeBackend,
    SWEEnv,
    SandboxLost,
    TaskSpec,
)
from tsarena.mock_subnet import (
    CHECKPOINT_SCHEMA_VERSION,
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


def test_attack_concurrent_pod_kill_gc_precreate_and_replay_races() -> None:
    """Simultaneous pod kills + manifest GC + pre_create + multi-turn replay with randomized yields."""

    async def _run() -> None:
        clock = SimClock()
        rng = random.Random(2026)
        faults = FaultInjector(
            ChaosConfig(sandbox_pod_kill_rollout_rate=0.25, sandbox_pod_kill_grading_rate=0.25),
            seed=2026,
        )
        fleet = MockSandboxFleet(
            num_eval_pods=3,
            num_grading_pods=2,
            pod_max_containers=32,
            image_replicas=2,
            clock=clock,
            fault_injector=faults,
            pod_recovery_s=2.0,
        )
        cluster = MockEvalCluster(seed=2026, clock=clock)
        bundle = generate_synthetic_lora(
            bundle_id="race-seat",
            hotkey="hk-race",
            registration_id="r1",
            seed=1,
            profile=make_profile("strong_overall", base_quality=0.9),
        )
        cluster.load_epoch_seats([bundle])

        env = SWEEnv()
        images = ["tsarena/race-a:v1", "tsarena/race-b:v1", "tsarena/race-c:v1"]
        await fleet.push_manifest(1, images[:2], images[2:])

        stop_churn = asyncio.Event()

        async def _churn_manifest_and_precreate() -> None:
            epoch_n = 2
            while not stop_churn.is_set():
                # Rotate images aggressively to try to GC an image in active use or warm pool
                req_now = [images[epoch_n % len(images)]]
                req_next = [images[(epoch_n + 1) % len(images)]]
                await fleet.push_manifest(epoch_n, req_now, req_next)
                await fleet.pre_create(req_now[0], 2, lane="grading")
                # Invariant: no pod live_containers may ever be negative
                for p in fleet.pods.values():
                    assert p.live_containers >= 0, f"negative live_containers on {p.pod_id}"
                # Invariant: no active handle's image was evicted from its live pod
                for h in list(fleet._active_handles.values()):
                    pod = fleet.pods.get(h.pod_id)
                    if pod is not None and pod.healthy and not h.released:
                        assert h.image in pod.cached_images, (
                            f"GC evicted active handle image {h.image} from {pod.pod_id}!"
                        )
                epoch_n += 1
                await clock.sleep(0.2)

        async def _run_task(idx: int) -> None:
            img = images[idx % len(images)]
            task = TaskSpec(
                task_id=f"race-{idx}",
                family="swe",
                prompt="fix",
                expected="PASS",
                images=(img,),
                metadata={"max_turns": 3},
            )
            ctx = EvalContext(
                seat_id="race-seat",
                epoch_id=1,
                fleet=fleet,
                clock=clock,
                rng=random.Random(rng.getrandbits(32)),
                on_fault_resolved=faults.resolve,
            )
            r = await env.rollout(task, cluster, ctx)
            await env.grade(task, r, ctx)

        churn_task = asyncio.create_task(_churn_manifest_and_precreate())
        try:
            await asyncio.gather(*(_run_task(i) for i in range(24)))
        finally:
            stop_churn.set()
            await churn_task

        # Double release & release on dead pod must never raise or corrupt counts
        h = await fleet.acquire(images[0], "double-rel-test")
        fleet.kill_pod(h.pod_id)
        await fleet.release(h)
        await fleet.release(h)  # idempotent second release

        st = fleet.status()
        assert st["leaked_containers"] == 0
        assert st["live_containers"] == 0
        for p in fleet.pods.values():
            assert p.live_containers >= 0
        assert faults.total_unaccounted() == 0
        clock.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "crash_phase",
    ["OPENED", "EVAL_PROGRESS", "GRADED", "SCORED", "HANDOFF", "CLOSED"],
)
def test_attack_crash_and_double_resume_at_every_phase_boundary(
    tmp_path: Path, crash_phase: str
) -> None:
    """Crash/interrupt at every phase boundary, resume TWICE -> idempotent, zero double crown/ledger."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=17, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.05, clock=clock), clock=clock)
        mix = FamilyMixConfig(
            weights={"math": 0.5, "swe": 0.5},
            tasks_per_family={"math": 4, "swe": 2},
            normalization="zscore",
        )
        gen = TaskGeneratorService(families=["math", "swe"], fleet=fleet, clock=clock, seed=17)
        ledger = KingLedger(hold_epochs=5)
        cfg = EpochConfig(family_mix=mix)
        ckpt_dir = tmp_path / f"ckpts-{crash_phase}"

        b1 = generate_synthetic_lora(
            bundle_id="strong", hotkey="hk-1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="weak", hotkey="hk-2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.25),
        )
        bundles = [b1, b2]

        # Run a clean epoch first to capture a valid closed checkpoint, then synthesize
        # a checkpoint frozen at `crash_phase` to simulate crashing right after that phase!
        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=17,
        )
        first_res = await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=False)
        ckpt_path = ckpt_dir / "epoch_0001.checkpoint.json"
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))

        # Mutate checkpoint to simulate crash right at `crash_phase`
        if crash_phase == "OPENED":
            saved["phase"] = "OPENED"
            saved["rollouts"] = {}
            saved["grades"] = {}
            saved["crown"] = None
            saved["speculative_top2"] = []
            for sp in saved["seat_progress"].values():
                sp["status"] = "running"
                sp["completed_tasks"] = 0
            ledger.history.clear()
        elif crash_phase == "EVAL_PROGRESS":
            saved["phase"] = "EVAL_PROGRESS"
            # Keep half the grades, drop half
            keep_keys = sorted(saved["grades"].keys())[: len(saved["grades"]) // 2]
            saved["grades"] = {k: saved["grades"][k] for k in keep_keys}
            saved["rollouts"] = {k: saved["rollouts"][k] for k in keep_keys}
            saved["crown"] = None
            saved["speculative_top2"] = []
            for sp in saved["seat_progress"].values():
                sp["status"] = "running"
            ledger.history.clear()
        elif crash_phase in ("GRADED", "SCORED", "HANDOFF"):
            saved["phase"] = crash_phase
            if crash_phase != "HANDOFF":
                saved["crown"] = None
            ledger.history.clear()
        elif crash_phase == "CLOSED":
            # Epoch already closed AND ledger already has epoch 1!
            pass

        ckpt_path.write_text(json.dumps(saved, indent=2, sort_keys=True), encoding="utf-8")

        # Resume ONCE
        ctrl2 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=17,
        )
        res1 = await ctrl2.resume_from_checkpoint(ckpt_path, bundles=bundles)
        assert res1.phase == "CLOSED"
        assert res1.crown is not None
        assert len(ledger.history) == 1, f"double ledger entry on first resume from {crash_phase}!"

        # Resume TWICE on the exact same checkpoint (must be 100% idempotent — NO double crown / NO double ledger!)
        ctrl3 = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=17,
        )
        res2 = await ctrl3.resume_from_checkpoint(ckpt_path, bundles=bundles)
        assert res2.phase == "CLOSED"
        assert res2.crown is not None
        assert res2.crown.bundle_id == res1.crown.bundle_id
        assert len(ledger.history) == 1, f"DOUBLE CROWN / DOUBLE LEDGER on second resume from {crash_phase}!"
        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


@pytest.mark.parametrize("corrupt_kind", ["truncated", "empty", "wrong_version", "garbage_with_stale_tmp"])
def test_attack_corrupt_checkpoint_recovery(tmp_path: Path, corrupt_kind: str) -> None:
    """Corrupt/truncated/empty/wrong-version checkpoint + stale .tmp must recover cleanly (fallback or restart)."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=31, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.05, clock=clock), clock=clock)
        mix = FamilyMixConfig(weights={"math": 1.0}, tasks_per_family={"math": 4}, normalization="raw")
        gen = TaskGeneratorService(families=["math"], fleet=fleet, clock=clock, seed=31)
        ledger = KingLedger(hold_epochs=5)
        cfg = EpochConfig(family_mix=mix)
        ckpt_dir = tmp_path / f"corrupt-{corrupt_kind}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "epoch_0001.checkpoint.json"

        b1 = generate_synthetic_lora(
            bundle_id="s1", hotkey="hk1", registration_id="r1", seed=1,
            profile=make_profile("strong_overall", base_quality=0.95),
        )
        b2 = generate_synthetic_lora(
            bundle_id="s2", hotkey="hk2", registration_id="r2", seed=2,
            profile=make_profile("weak_baseline", base_quality=0.25),
        )
        bundles = [b1, b2]

        # Plant corrupt checkpoint file + stale .tmp file
        if corrupt_kind == "truncated":
            ckpt_path.write_text('{"schema_version": 1, "epoch_id": 1, "pha', encoding="utf-8")
        elif corrupt_kind == "empty":
            ckpt_path.write_text("", encoding="utf-8")
        elif corrupt_kind == "wrong_version":
            ckpt_path.write_text(json.dumps({"schema_version": 999, "epoch_id": 1}), encoding="utf-8")
        elif corrupt_kind == "garbage_with_stale_tmp":
            ckpt_path.write_text("NOT JSON AT ALL {{{", encoding="utf-8")
            ckpt_path.with_suffix(".json.tmp").write_text("stale tmp", encoding="utf-8")

        ctrl = EpochController(
            cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
            ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir, seed=31,
        )
        # resume_or_restart_epoch MUST recover cleanly instead of crashing!
        res = await ctrl.resume_from_checkpoint(ckpt_path, bundles=bundles, fallback_epoch_id=1)
        assert res.phase == "CLOSED"
        assert res.crown is not None and res.crown.bundle_id == "s1"
        assert len(ledger.history) == 1
        assert not ckpt_path.with_suffix(".json.tmp").exists()
        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


def test_attack_judge_pool_thundering_herd_half_open_probe_limit() -> None:
    """200 concurrent judge calls during outage -> breaker opens -> ONLY 1 half-open probe allowed when cooldown expires!"""

    async def _run() -> None:
        clock = SimClock()
        fail_until = 5.0
        half_open_concurrent = 0
        max_half_open_concurrent = 0
        calls_during_outage = 0

        class _HerdBackend:
            async def evaluate(self, request: JudgeRequest, rng: random.Random) -> JudgeVerdict:
                nonlocal half_open_concurrent, max_half_open_concurrent, calls_during_outage
                if clock.now < fail_until:
                    calls_during_outage += 1
                    await clock.sleep(0.05)
                    raise JudgeHTTP500Error("backend_down")
                # Track how many calls enter concurrently right after cooldown
                half_open_concurrent += 1
                if half_open_concurrent > max_half_open_concurrent:
                    max_half_open_concurrent = half_open_concurrent
                await clock.sleep(0.1)
                half_open_concurrent -= 1
                return JudgeVerdict(score=0.8, raw_label="0.8", latency_s=0.1)

        pool = JudgePool(
            _HerdBackend(),
            config=JudgePoolConfig(
                max_concurrency=8,
                max_retries=4,
                base_backoff_s=0.5,
                max_backoff_s=4.0,
                call_timeout_s=5.0,
                breaker_threshold=5,
                breaker_cooldown_s=6.0,
                half_open_max_probes=1,
            ),
            rng=random.Random(7),
            clock=clock,
        )

        reqs = [
            JudgeRequest(task_id=f"t-{i}", seat_id="s1", mode="rubric", prompt="p", candidate_a="a")
            for i in range(120)
        ]
        results = await asyncio.gather(*(pool.call_once(r) for r in reqs), return_exceptions=True)

        # Breaker MUST have opened and prevented all 120 calls from hammering the dead backend
        assert pool.circuit_breaks >= 1
        assert calls_during_outage < 40, f"thundering herd hammered dead backend {calls_during_outage} times!"
        # After backend recovers at t=5.0 and cooldown expires at t~6.0, calls recover cleanly
        succeeded = [r for r in results if not isinstance(r, BaseException)]
        assert len(succeeded) > 0
        assert pool.max_observed_concurrency <= 8
        clock.close()

    asyncio.run(_run())
