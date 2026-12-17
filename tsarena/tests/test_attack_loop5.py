"""Loop 5 Adversarial Re-Attack Suite: targets Loop 4 fixes (granted-waiter cancel handoff, interval union edge cases, pin/unpin lifecycle, perturbed determinism) + 1,000-config x perturbation fuzz."""

from __future__ import annotations

import asyncio
import json
import math
import random

import pytest

from tsarena.envs import (
    ENV_REGISTRY,
    FamilyMixConfig,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    MockJudgeBackend,
    register_synthetic_families,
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
    SchedulerPerturber,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)
from tsarena.mock_subnet.orchestrator import _merged_interval_union
from tsarena.mock_subnet.soak import ALL_BUILTIN_FAMILIES


def test_attack_loop5_granted_waiter_cancelled_hands_off_token_cleanly() -> None:
    """Cancelling the waiter that holds `_granted_waiter` MUST immediately hand off to the next waiter (no deadlock!)."""

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(num_eval_pods=1, num_grading_pods=1, pod_max_containers=1, clock=clock)
        h0 = await fleet.acquire("tsarena/swe-repo:v1", "holder", priority="eval")

        got: list[str] = []

        async def _w(name: str) -> None:
            h = await fleet.acquire("tsarena/swe-repo:v1", name, priority="eval", timeout=10.0)
            got.append(name)
            await clock.sleep(0.05)
            await fleet.release(h)

        t0 = asyncio.create_task(_w("eval-0"))
        t1 = asyncio.create_task(_w("eval-1"))
        t2 = asyncio.create_task(_w("eval-2"))
        await clock.sleep(0.05)

        # Release holder -> token granted to eval-0; immediately cancel eval-0 before it runs!
        await fleet.release(h0)
        t0.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t0

        await asyncio.gather(t1, t2)
        assert got == ["eval-1", "eval-2"]
        assert fleet.status()["leaked_containers"] == 0
        clock.close()

    asyncio.run(_run())


def test_attack_loop5_merged_interval_union_edge_cases() -> None:
    """Verify clipped interval union handles nested, overlapping, unsorted, and out-of-window intervals."""
    # Nested + overlapping + out-of-window
    ivs = [(0.0, 10.0), (2.0, 5.0), (8.0, 15.0), (20.0, 25.0), (50.0, 60.0)]
    # Clipped to [4.0, 22.0]: [4, 15] (11.0) U [20, 22] (2.0) = 13.0
    assert pytest.approx(_merged_interval_union(ivs, 4.0, 22.0), abs=1e-9) == 13.0
    # Empty and zero-length
    assert _merged_interval_union([], 0.0, 100.0) == 0.0
    assert _merged_interval_union([(5.0, 5.0), (10.0, 2.0)], 0.0, 100.0) == 0.0


def test_attack_loop5_pinned_dedupe_unpin_lifecycle() -> None:
    """Pinned blobs survive FIFO eviction; once unpinned after hold expiry, normal FIFO cap applies."""
    q = MockChainQueue(max_records_history=50, max_dedupe_entries=50)
    kings = [
        generate_synthetic_lora(
            bundle_id=f"king-{i}", hotkey=f"hk-k{i}", registration_id=f"rk-{i}",
            seed=i + 1, profile=make_profile("strong_overall"),
        )
        for i in range(5)
    ]
    for k in kings:
        assert q.submit(k).accepted
        q.pin_blob(k.computed_sha256(), k.bundle_id)
    q.snapshot_for_epoch(16)

    # Flood 100 submissions
    for i in range(100):
        b = generate_synthetic_lora(
            bundle_id=f"f-{i}", hotkey=f"hk-f{i}", registration_id=f"rf-{i}",
            seed=1000 + i, profile=make_profile("weak_baseline"),
        )
        assert q.submit(b).accepted
        q.snapshot_for_epoch(16)

    # All 5 pinned kings are still protected against duplicates
    for k in kings:
        dup = generate_synthetic_lora(
            bundle_id=f"dup-{k.bundle_id}", hotkey="hk-dup", registration_id=f"rd-{k.bundle_id}",
            seed=0, profile=make_profile("duplicate"), clone_blob_from=k,
        )
        rec = q.submit(dup)
        assert not rec.accepted and rec.duplicate_of == k.bundle_id

    # Unpin king-0 (hold expired), flood 100 more -> king-1..4 still protected
    q.unpin_blob(kings[0].computed_sha256())
    for i in range(100, 200):
        b = generate_synthetic_lora(
            bundle_id=f"f-{i}", hotkey=f"hk-f{i}", registration_id=f"rf-{i}",
            seed=1000 + i, profile=make_profile("weak_baseline"),
        )
        assert q.submit(b).accepted
        q.snapshot_for_epoch(16)

    for k in kings[1:]:
        dup = generate_synthetic_lora(
            bundle_id=f"dup2-{k.bundle_id}", hotkey="hk-dup2", registration_id=f"rd2-{k.bundle_id}",
            seed=0, profile=make_profile("duplicate"), clone_blob_from=k,
        )
        assert not q.submit(dup).accepted


async def _run_perturbed_config(cfg_seed: int) -> dict[str, object]:
    rng = random.Random(cfg_seed * 65537 + 19)
    extra_fams = register_synthetic_families(ENV_REGISTRY, count=6, prefix="l5_fam")
    all_fams = list(ALL_BUILTIN_FAMILIES) + extra_fams

    n_seats = rng.randint(0, 16)
    n_fams = rng.randint(1, min(16, len(all_fams)))
    chosen_fams = rng.sample(all_fams, n_fams)

    weights: dict[str, float] = {}
    tasks_per_fam: dict[str, int] = {}
    budget = 10
    for fam in chosen_fams:
        r = rng.random()
        weights[fam] = 0.0 if r < 0.15 else (1e-9 if r < 0.30 else round(rng.uniform(0.05, 3.0), 3))
        t_n = rng.randint(0, min(3, max(0, budget)))
        tasks_per_fam[fam] = t_n
        budget -= t_n

    mix = FamilyMixConfig(
        weights=weights,
        tasks_per_family=tasks_per_fam,
        normalization=rng.choice(["zscore", "rank", "raw"]),
    )
    chaos_cfg = ChaosConfig(
        sandbox_pod_kill_rollout_rate=rng.uniform(0.0, 0.35),
        sandbox_pod_kill_grading_rate=rng.uniform(0.0, 0.35),
        container_oom_rate=rng.uniform(0.0, 0.25),
        container_hang_rate=rng.uniform(0.0, 0.20),
        vllm_engine_restart_rate=rng.uniform(0.0, 0.20),
        judge_http_500_rate=rng.uniform(0.0, 0.40),
        judge_timeout_rate=rng.uniform(0.0, 0.25),
    )

    clock = SimClock()
    perturber = SchedulerPerturber(seed=cfg_seed * 31 + 7, max_yields=2, max_jitter_s=0.01, clock=clock)
    faults = FaultInjector(chaos_cfg, seed=cfg_seed)
    fleet = MockSandboxFleet(
        num_eval_pods=rng.choice([1, 2, 3]),
        num_grading_pods=rng.choice([1, 2]),
        pod_max_containers=rng.choice([1, 2, 16]),
        clock=clock,
        fault_injector=faults,
        pod_recovery_s=2.0,
        perturber=perturber,
    )
    cluster = MockEvalCluster(seed=cfg_seed, clock=clock, fault_injector=faults)

    def _jhook(_req: JudgeRequest) -> tuple[str, str] | None:
        f5 = faults.maybe_inject("judge_http_500")
        if f5 is not None:
            return ("http_500", f5)
        ft = faults.maybe_inject("judge_timeout")
        if ft is not None:
            return ("timeout", ft)
        return None

    jpool = JudgePool(
        MockJudgeBackend(noise_std=0.02, base_latency_s=0.02, clock=clock, fault_hook=_jhook),
        config=JudgePoolConfig(max_concurrency=rng.choice([1, 4]), max_retries=1, base_backoff_s=0.05, call_timeout_s=1.0, breaker_threshold=3, breaker_cooldown_s=1.0),
        rng=random.Random(cfg_seed),
        clock=clock,
        on_fault_resolved=faults.resolve,
        perturber=perturber,
    )
    gen = TaskGeneratorService(families=chosen_fams, fleet=fleet, clock=clock, seed=cfg_seed)
    ledger = KingLedger(hold_epochs=5)
    cfg = EpochConfig(
        seat_minutes=rng.choice([60.0, 200.0]),
        stall_minutes=rng.choice([15.0, 30.0]),
        max_seats=max(1, n_seats),
        max_concurrent_tasks_per_seat=rng.choice([1, 2, 4]),
        max_replay_retries=1,
        max_restart_retries=0,
        max_grade_retries=1,
        family_mix=mix,
    )
    bundles = [
        generate_synthetic_lora(
            bundle_id=f"s-{i}", hotkey=f"hk-{i}", registration_id=f"r-{i}",
            seed=cfg_seed * 100 + i + 1,
            profile=make_profile(
                rng.choice(["strong_overall", "weak_baseline", "noisy", "category_specialist"]),
                base_quality=rng.uniform(0.1, 0.95),
            ),
        )
        for i in range(n_seats)
    ]

    ctrl = EpochController(
        cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
        ledger=ledger, clock=clock, config=cfg, fault_injector=faults,
        perturber=perturber, seed=cfg_seed,
    )
    try:
        res = await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=False)
        out = {
            "crowned": res.crown.bundle_id if res.crown else None,
            "crown_score": round(res.crown.score, 6) if res.crown else None,
            "scores": {k: round(v, 6) for k, v in sorted(res.cohort_score.composite_scores.items())},
            "faults": faults.accounting()["totals"],
            "perturb_calls": perturber.perturb_calls,
        }
        # Strict JSON check rejects NaN/Inf
        json.dumps(out, allow_nan=False)
        assert fleet.status()["leaked_containers"] == 0
        for p in fleet.pods.values():
            assert p.live_containers >= 0
        assert faults.total_unaccounted() == 0
        assert len(ledger.history) <= 1
        return out
    finally:
        clock.close()


def test_attack_loop5_perturbed_determinism() -> None:
    """Same seed with SchedulerPerturber enabled produces byte-identical JSON output across 2 runs."""

    async def _run() -> None:
        for s in (11, 42, 99):
            a = json.dumps(await _run_perturbed_config(s), sort_keys=True)
            b = json.dumps(await _run_perturbed_config(s), sort_keys=True)
            assert a == b, f"nondeterminism under perturbation for seed={s}"

    asyncio.run(_run())


@pytest.mark.soak
def test_attack_loop5_1000_configs_with_perturbation_fuzz() -> None:
    """1,000 randomized configs x SchedulerPerturber x chaos (incl. tiny pods & concurrency=1)."""

    async def _run() -> None:
        for i in range(1, 1001):
            await _run_perturbed_config(5000 + i)

    asyncio.run(_run())
