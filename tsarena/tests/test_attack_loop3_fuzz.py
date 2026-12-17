"""Loop 3 Adversarial Fuzz Suite: 200-seed scheduler-perturbation interleaving fuzz + 50/500-config property fuzz."""

from __future__ import annotations

import asyncio
import json
import math
import random
from pathlib import Path
from typing import Any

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
    MockEvalCluster,
    MockSandboxFleet,
    OrchestratorCrashError,
    SchedulerPerturber,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)
from tsarena.mock_subnet.soak import ALL_BUILTIN_FAMILIES


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


async def _run_one_interleaving_seed(seed: int, tmp_dir: Path | None = None) -> dict[str, Any]:
    clock = SimClock()
    perturber = SchedulerPerturber(seed=seed * 7919 + 1, max_yields=3, max_jitter_s=0.01, clock=clock)
    faults = FaultInjector(
        ChaosConfig(
            sandbox_pod_kill_rollout_rate=0.12,
            sandbox_pod_kill_grading_rate=0.12,
            container_oom_rate=0.08,
            container_hang_rate=0.06,
            vllm_engine_restart_rate=0.06,
            judge_http_500_rate=0.15,
            judge_timeout_rate=0.08,
            orchestrator_crash_rate=0.35 if tmp_dir is not None else 0.0,
        ),
        seed=seed * 313 + 7,
    )
    fleet = MockSandboxFleet(
        num_eval_pods=3,
        num_grading_pods=2,
        pod_max_containers=32,
        image_replicas=2,
        clock=clock,
        fault_injector=faults,
        pod_recovery_s=3.0,
        perturber=perturber,
    )
    cluster = MockEvalCluster(seed=seed * 101 + 3, clock=clock, fault_injector=faults)

    def _jhook(_req: JudgeRequest) -> tuple[str, str] | None:
        f5 = faults.maybe_inject("judge_http_500")
        if f5 is not None:
            return ("http_500", f5)
        ft = faults.maybe_inject("judge_timeout")
        if ft is not None:
            return ("timeout", ft)
        return None

    jpool = JudgePool(
        MockJudgeBackend(noise_std=0.01, position_bias=0.1, base_latency_s=0.05, clock=clock, fault_hook=_jhook),
        config=JudgePoolConfig(max_concurrency=4, max_retries=3, base_backoff_s=0.1, call_timeout_s=3.0),
        rng=random.Random(seed * 17 + 1),
        clock=clock,
        on_fault_resolved=faults.resolve,
        perturber=perturber,
    )
    mix = FamilyMixConfig(
        weights={"swe": 0.4, "math": 0.3, "llm_judge": 0.3},
        tasks_per_family={"swe": 2, "math": 2, "llm_judge": 2},
        normalization="zscore",
    )
    gen = TaskGeneratorService(families=["swe", "math", "llm_judge"], fleet=fleet, clock=clock, seed=seed)
    ledger = KingLedger(hold_epochs=5)
    cfg = EpochConfig(family_mix=mix, max_concurrent_tasks_per_seat=3)
    ckpt_dir = (tmp_dir / f"s-{seed}") if tmp_dir is not None else None

    b1 = generate_synthetic_lora(
        bundle_id="strong", hotkey="hk-1", registration_id="r1", seed=seed * 10 + 1,
        profile=make_profile("strong_overall", base_quality=0.95),
    )
    b2 = generate_synthetic_lora(
        bundle_id="weak", hotkey="hk-2", registration_id="r2", seed=seed * 10 + 2,
        profile=make_profile("weak_baseline", base_quality=0.20),
    )
    bundles = [b1, b2]

    ctrl = EpochController(
        cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
        ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir,
        fault_injector=faults, perturber=perturber, seed=seed,
    )
    try:
        try:
            res = await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=(ckpt_dir is not None))
        except OrchestratorCrashError as exc:
            assert ckpt_dir is not None
            ctrl2 = EpochController(
                cluster=cluster, fleet=fleet, judge_pool=jpool, generator=gen,
                ledger=ledger, clock=clock, config=cfg, checkpoint_dir=ckpt_dir,
                fault_injector=faults, perturber=perturber, seed=seed,
            )
            res = await ctrl2.resume_from_checkpoint(
                ckpt_dir / "epoch_0001.checkpoint.json", bundles=bundles, fallback_epoch_id=1
            )
            faults.resolve(exc.fault_id, "recovered")

        st = fleet.status()
        assert st["leaked_containers"] == 0, f"seed={seed} leaked {st['leaked_containers']} containers"
        for p in fleet.pods.values():
            assert p.live_containers >= 0, f"seed={seed} negative live_containers on {p.pod_id}"
        acc = faults.accounting()
        assert acc["totals"]["unaccounted"] == 0, f"seed={seed} unaccounted faults: {acc}"
        assert len(ledger.history) <= 1, f"seed={seed} double crown!"
        assert ctrl.false_disqualifications == 0
        assert perturber.perturb_calls > 0
        return {
            "seed": seed,
            "crowned": res.crown.bundle_id if res.crown else None,
            "faults": acc["totals"],
            "perturb_calls": perturber.perturb_calls,
        }
    finally:
        clock.close()


def test_attack_loop3_interleaving_fuzz_200_seeds(tmp_path: Path) -> None:
    """200 seeds of SchedulerPerturber x heavy chaos verifying all concurrency & accounting invariants."""

    async def _run_all() -> None:
        for s in range(1, 201):
            # Exercise checkpoint crash+resume on every 5th seed to keep disk fast while still hitting 40 crashes
            await _run_one_interleaving_seed(s, tmp_dir=tmp_path if s % 5 == 0 else None)

        # Verify exact determinism on 5 sample seeds
        for s in (1, 17, 42, 105, 200):
            r_a = await _run_one_interleaving_seed(s, tmp_dir=tmp_path / f"det-a-{s}")
            r_b = await _run_one_interleaving_seed(s, tmp_dir=tmp_path / f"det-b-{s}")
            assert r_a == r_b, f"nondeterminism on perturbed seed={s}: {r_a} != {r_b}"

    asyncio.run(_run_all())


async def _run_one_random_config(cfg_seed: int, *, max_seats: int, max_total_tasks: int) -> None:
    rng = random.Random(cfg_seed * 104729 + 31)
    # Ensure at least 20 families exist in ENV_REGISTRY
    extra_fams = register_synthetic_families(ENV_REGISTRY, count=8, prefix="fuzz_fam")
    all_fams = list(ALL_BUILTIN_FAMILIES) + extra_fams

    n_seats = rng.randint(0, max_seats)
    n_fams = rng.randint(1, min(20, len(all_fams)))
    chosen_fams = rng.sample(all_fams, n_fams)

    # Random weights including 0.0 and tiny 1e-9 weights!
    weights: dict[str, float] = {}
    tasks_per_fam: dict[str, int] = {}
    budget = max_total_tasks
    for fam in chosen_fams:
        w_roll = rng.random()
        if w_roll < 0.15:
            weights[fam] = 0.0
        elif w_roll < 0.30:
            weights[fam] = 1e-9
        else:
            weights[fam] = round(rng.uniform(0.01, 5.0), 4)
        t_n = rng.randint(0, min(50, max(0, budget)))
        if t_n > 3 and n_fams > 5:
            t_n = rng.randint(0, min(4, max(0, budget)))
        tasks_per_fam[fam] = t_n
        budget -= t_n

    norm = rng.choice(["zscore", "rank", "raw"])
    mix = FamilyMixConfig(weights=weights, tasks_per_family=tasks_per_fam, normalization=norm)

    chaos_cfg = ChaosConfig(
        sandbox_pod_kill_rollout_rate=rng.choice([0.0, rng.uniform(0.0, 0.4), 1.0]),
        sandbox_pod_kill_grading_rate=rng.choice([0.0, rng.uniform(0.0, 0.4), 1.0]),
        container_oom_rate=rng.uniform(0.0, 0.3),
        container_hang_rate=rng.uniform(0.0, 0.2),
        vllm_engine_restart_rate=rng.uniform(0.0, 0.2),
        judge_http_500_rate=rng.choice([0.0, rng.uniform(0.0, 0.5), 1.0]),
        judge_timeout_rate=rng.uniform(0.0, 0.3),
    )

    clock = SimClock()
    faults = FaultInjector(chaos_cfg, seed=cfg_seed)
    fleet = MockSandboxFleet(num_eval_pods=2, num_grading_pods=2, clock=clock, fault_injector=faults, pod_recovery_s=2.0)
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
        config=JudgePoolConfig(max_concurrency=8, max_retries=1, base_backoff_s=0.05, call_timeout_s=1.0, breaker_threshold=3, breaker_cooldown_s=1.0),
        rng=random.Random(cfg_seed),
        clock=clock,
        on_fault_resolved=faults.resolve,
    )
    gen = TaskGeneratorService(families=chosen_fams, fleet=fleet, clock=clock, seed=cfg_seed)
    ledger = KingLedger(hold_epochs=5)
    stall_m = rng.choice([10.0, 30.0, 60.0])
    seat_m = rng.choice([60.0, 200.0])
    cfg = EpochConfig(
        seat_minutes=seat_m,
        stall_minutes=stall_m,
        max_seats=max(1, n_seats),
        max_concurrent_tasks_per_seat=4,
        max_replay_retries=1,
        max_restart_retries=0,
        max_grade_retries=1,
        family_mix=mix,
    )
    bundles = [
        generate_synthetic_lora(
            bundle_id=f"s-{i}",
            hotkey=f"hk-{i}",
            registration_id=f"r-{i}",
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
        ledger=ledger, clock=clock, config=cfg, fault_injector=faults, seed=cfg_seed,
    )
    try:
        res = await ctrl.run_epoch(1, bundles=bundles, allow_crash_injection=False)
        payload = {
            "composite_scores": res.cohort_score.composite_scores,
            "effective_weights": res.cohort_score.effective_weights,
            "crown_score": res.crown.score if res.crown else None,
            "sim_time": clock.now,
        }
        _assert_no_nan_or_inf(payload)
        # Must be valid strict JSON (allow_nan=False rejects NaN/Inf!)
        json.dumps(payload, allow_nan=False)
        assert fleet.status()["leaked_containers"] == 0
        assert faults.total_unaccounted() == 0
        assert len(ledger.history) <= 1
    finally:
        clock.close()


def test_attack_loop3_randomized_config_fuzz_50_configs() -> None:
    """50 randomized configs in default fast suite: zero crashes, zero NaN/Inf, zero leaks, 1:1 faults."""

    async def _run() -> None:
        for i in range(1, 51):
            await _run_one_random_config(i, max_seats=10, max_total_tasks=12)

    asyncio.run(_run())


@pytest.mark.soak
def test_attack_loop3_randomized_config_fuzz_500_configs() -> None:
    """500 randomized configs (seats 0..40, families 1..20, chaos 0..1) under soak marker."""

    async def _run() -> None:
        for i in range(1, 501):
            await _run_one_random_config(1000 + i, max_seats=40, max_total_tasks=16)

    asyncio.run(_run())
