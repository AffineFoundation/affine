"""End-to-end multi-epoch soak runner, scale profile, crown-race study, and CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

from ..envs.judge import JudgePool, JudgePoolConfig, JudgeRequest, MockJudgeBackend
from ..envs.mixing import FamilyMixConfig
from ..telemetry.publisher import (
    InMemoryObjectStore,
    LocalDirObjectStore,
    NullEmitter,
    R2TelemetryEmitter,
    TelemetryEmitter,
    TelemetryPublisher,
)
from .chaos import ChaosConfig, FaultInjector
from .clock import SimClock
from .cluster import MockEvalCluster
from .generator import TaskGeneratorService
from .mock_fleet import MockSandboxFleet
from .orchestrator import EpochConfig, EpochController, OrchestratorCrashError
from .submissions import (
    KingLedger,
    MockChainQueue,
    SyntheticLoRABundle,
    generate_synthetic_lora,
    make_profile,
)

ALL_BUILTIN_FAMILIES: tuple[str, ...] = (
    "swe",
    "terminal",
    "primerl",
    "web_browse",
    "math",
    "code",
    "ifeval",
    "long_context_qa",
    "sql_data",
    "llm_judge",
    "translation",
    "safety",
    "structured_output",
    "tool_use",
)

JUDGED_FAMILIES: frozenset[str] = frozenset({"llm_judge", "translation", "safety"})


def _default_soak_mix() -> FamilyMixConfig:
    weights = {
        "swe": 0.10,
        "terminal": 0.08,
        "primerl": 0.08,
        "web_browse": 0.06,
        "math": 0.10,
        "code": 0.08,
        "ifeval": 0.07,
        "long_context_qa": 0.07,
        "sql_data": 0.06,
        "llm_judge": 0.08,
        "translation": 0.06,
        "safety": 0.06,
        "structured_output": 0.05,
        "tool_use": 0.05,
    }
    tasks_per_family = {
        "swe": 3,
        "terminal": 3,
        "primerl": 3,
        "web_browse": 2,
        "math": 4,
        "code": 3,
        "ifeval": 3,
        "long_context_qa": 2,
        "sql_data": 2,
        "llm_judge": 3,
        "translation": 2,
        "safety": 2,
        "structured_output": 2,
        "tool_use": 2,
    }
    return FamilyMixConfig(weights=weights, tasks_per_family=tasks_per_family, normalization="zscore")


def _scale_soak_mix(tasks_per_epoch: int = 1050) -> FamilyMixConfig:
    base = _default_soak_mix()
    n_fams = len(ALL_BUILTIN_FAMILIES)
    per_fam = max(10, tasks_per_epoch // n_fams)
    tasks_per_family = {fam: per_fam for fam in ALL_BUILTIN_FAMILIES}
    return FamilyMixConfig(weights=base.weights, tasks_per_family=tasks_per_family, normalization="zscore")


def _chaos_config_for(mode: str) -> ChaosConfig:
    if mode == "off":
        return ChaosConfig.off()
    if mode == "heavy":
        return ChaosConfig.heavy()
    if mode == "extreme":
        return ChaosConfig.extreme()
    raise ValueError(f"chaos must be 'off', 'heavy', or 'extreme', got {mode!r}")


async def run_soak_async(
    *,
    epochs: int = 5,
    seed: int = 1,
    chaos: str = "off",
    profile: str = "default",
    out_dir: Path | None = None,
    include_stalling_seat: bool = True,
    scale_seats: int = 32,
    scale_tasks_per_epoch: int = 1050,
    custom_mix: FamilyMixConfig | None = None,
    on_epoch_snapshot: Any = None,
    telemetry_emitter: TelemetryEmitter | None = None,
) -> dict[str, Any]:
    """Run ``epochs`` consecutive mock SN120 epochs and return a deterministic metrics report."""
    if profile not in ("default", "scale", "endurance", "endurance-long"):
        raise ValueError(
            f"profile must be 'default', 'scale', 'endurance', or 'endurance-long', got {profile!r}"
        )

    chaos_cfg = _chaos_config_for(chaos)
    is_scale = profile == "scale"
    is_endurance = profile in ("endurance", "endurance-long")
    is_endurance_long = profile == "endurance-long"
    mix = custom_mix or (_scale_soak_mix(scale_tasks_per_epoch) if is_scale else _default_soak_mix())

    clock = SimClock(start_s=0.0)
    faults = FaultInjector(chaos_cfg, seed=seed * 1009 + 17)

    fleet = MockSandboxFleet(
        num_eval_pods=6 if is_scale else 3,
        num_grading_pods=4 if is_scale else 2,
        pod_max_containers=256 if is_scale else 64,
        pod_exec_cap=64 if is_scale else 16,
        image_replicas=2,
        clock=clock,
        fault_injector=faults,
        pod_recovery_s=10.0,
    )

    cluster = MockEvalCluster(
        num_boxes=2,
        gpus_per_box=8,
        max_loras_per_gpu=8,
        seed=seed * 313 + 7,
        clock=clock,
        fault_injector=faults,
    )

    def _judge_fault_hook(_req: JudgeRequest) -> tuple[str, str] | None:
        fid500 = faults.maybe_inject("judge_http_500")
        if fid500 is not None:
            return ("http_500", fid500)
        fid_to = faults.maybe_inject("judge_timeout")
        if fid_to is not None:
            return ("timeout", fid_to)
        return None

    audit_path = (
        (out_dir / "judge_audit.jsonl")
        if (out_dir is not None and not is_scale and not is_endurance)
        else None
    )
    if audit_path is not None and audit_path.exists():
        audit_path.unlink()

    judge_backend = MockJudgeBackend(
        noise_std=0.02,
        position_bias=0.15,
        base_latency_s=0.2,
        clock=clock,
        fault_hook=_judge_fault_hook,
    )
    judge_pool = JudgePool(
        judge_backend,
        config=JudgePoolConfig(
            max_concurrency=32 if is_scale else 8,
            max_retries=1 if chaos == "extreme" else 4,
            base_backoff_s=0.25,
            max_backoff_s=2.0,
            call_timeout_s=5.0,
            breaker_threshold=8 if chaos == "extreme" else 6,
            breaker_cooldown_s=2.0,
            max_audit_records_in_memory=300 if is_endurance_long else 2000,
        ),
        rng=random.Random(seed * 97 + 3),
        clock=clock,
        audit_path=audit_path,
        on_fault_resolved=faults.resolve,
    )

    generator = TaskGeneratorService(
        families=list(mix.tasks_per_family.keys()),
        fleet=fleet,
        clock=clock,
        seed=seed * 53 + 11,
        target_pool_per_family=max(12, max(mix.tasks_per_family.values()) + 4) if is_scale else 10,
        tick_interval_s=30.0,
        max_retired_history=200 if is_endurance_long else 500,
    )
    await generator.refill_once(epoch_hint=0, max_new_per_family=6)

    queue = MockChainQueue(
        min_arrivals_per_hour=2.0,
        max_arrivals_per_hour=6.0,
        max_records_history=200 if is_endurance_long else 500,
        max_dedupe_entries=200 if is_endurance_long else 0,
    )
    ledger = KingLedger(hold_epochs=5)
    checkpoint_dir = (out_dir / "checkpoints") if out_dir is not None else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    epoch_cfg = EpochConfig(
        seat_minutes=200.0,
        stall_minutes=30.0,
        max_seats=scale_seats if is_scale else 16,
        max_concurrent_tasks_per_seat=8 if is_scale else 4,
        max_replay_retries=1 if chaos == "extreme" else 2,
        max_restart_retries=0 if chaos == "extreme" else 2,
        max_grade_retries=1 if chaos == "extreme" else 3,
        family_mix=mix,
    )

    emitter: TelemetryEmitter = (
        telemetry_emitter if telemetry_emitter is not None else NullEmitter()
    )
    controller = EpochController(
        cluster=cluster,
        fleet=fleet,
        judge_pool=judge_pool,
        generator=generator,
        ledger=ledger,
        clock=clock,
        config=epoch_cfg,
        checkpoint_dir=checkpoint_dir,
        fault_injector=faults,
        seed=seed * 71 + 5,
        telemetry_emitter=emitter,
        telemetry_queue=queue,
    )

    per_family: dict[str, dict[str, int]] = {
        fam: {"rolled_out": 0, "graded": 0, "judged": 0, "infra_errors": 0}
        for fam in sorted(mix.tasks_per_family.keys())
    }
    epoch_summaries: list[dict[str, Any]] = []
    unhandled_exceptions = 0
    checkpoint_resumes = 0
    crown_correct_count = 0
    crown_total_count = 0
    total_false_dqs = 0
    rollout_retries = 0
    grade_retries = 0

    # Persistent hotkeys that re-enter across epochs with fresh registration_ids
    persistent_hotkeys = [f"hk-miner-{i:02d}" for i in range(1, max(6, scale_seats) + 1)]
    state_snapshots: dict[str, dict[str, int]] = {}
    prev_sim_time = -1.0

    # Track bundle_id -> blob_sha for active 5-epoch king hold dedupe pinning
    bundle_sha_by_id: dict[str, str] = {}

    generator.start()
    try:
        for epoch_id in range(1, epochs + 1):
            # Endurance profile: rotate family weights & add/remove families + rolling pod replacement
            if is_endurance and custom_mix is None:
                all_fams = list(ALL_BUILTIN_FAMILIES)
                # Drop 2 rotating families each epoch (so families are added & removed across epochs)
                drop_idx_a = (epoch_id - 1) % len(all_fams)
                drop_idx_b = (epoch_id + 4) % len(all_fams)
                active_fams = [f for i, f in enumerate(all_fams) if i not in (drop_idx_a, drop_idx_b)]
                # Rotate weights deterministically
                raw_w = {f: 1.0 + 0.5 * (((i + epoch_id) % 3) == 0) for i, f in enumerate(active_fams)}
                w_sum = sum(raw_w.values())
                ep_weights = {f: raw_w[f] / w_sum for f in active_fams}
                ep_tasks = {f: 2 for f in active_fams}
                epoch_mix = FamilyMixConfig(weights=ep_weights, tasks_per_family=ep_tasks, normalization="zscore")
                controller.config = EpochConfig(
                    seat_minutes=epoch_cfg.seat_minutes,
                    stall_minutes=epoch_cfg.stall_minutes,
                    max_seats=epoch_cfg.max_seats,
                    max_concurrent_tasks_per_seat=epoch_cfg.max_concurrent_tasks_per_seat,
                    max_replay_retries=epoch_cfg.max_replay_retries,
                    max_restart_retries=epoch_cfg.max_restart_retries,
                    max_grade_retries=epoch_cfg.max_grade_retries,
                    family_mix=epoch_mix,
                )
                # Rolling pod replacement every 5 epochs
                if epoch_id % 5 == 0:
                    pod_ids = sorted(fleet.pods.keys())
                    victim_pid = pod_ids[(epoch_id // 5) % len(pod_ids)]
                    fleet.kill_pod(victim_pid, reason="rolling_pod_replacement")
            else:
                epoch_mix = mix
            specialist_fams = ["math", "swe", "code", "terminal", "ifeval", "sql_data", "long_context_qa"]
            spec_fam = specialist_fams[(epoch_id - 1) % len(specialist_fams)]

            # Lower top quality on epoch 3 to exercise NO CROWN BAR (score < previous king)
            strong_q = 0.78 if (epoch_id == 3 and not is_scale) else 0.92
            base_other_q = 0.38 if (epoch_id == 3 and not is_scale) else 0.45

            # Rotate which persistent hotkey submits the strongest LoRA so multiple hotkeys hold & re-enter
            strong_hk = persistent_hotkeys[(epoch_id - 1) % 3]
            spec_hk = persistent_hotkeys[3]
            weak_hk = persistent_hotkeys[4]
            noisy_hk = persistent_hotkeys[5]

            strong = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-strong",
                hotkey=strong_hk,
                registration_id=f"reg-e{epoch_id}-1",
                seed=seed * 10000 + epoch_id * 100 + 1,
                profile=make_profile("strong_overall", base_quality=strong_q),
                created_at=clock.now,
            )
            spec = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-spec",
                hotkey=spec_hk,
                registration_id=f"reg-e{epoch_id}-2",
                seed=seed * 10000 + epoch_id * 100 + 2,
                profile=make_profile("category_specialist", specialist_family=spec_fam, base_quality=base_other_q),
                created_at=clock.now,
            )
            weak = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-weak",
                hotkey=weak_hk,
                registration_id=f"reg-e{epoch_id}-3",
                seed=seed * 10000 + epoch_id * 100 + 3,
                profile=make_profile("weak_baseline", base_quality=0.32),
                created_at=clock.now,
            )
            noisy = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-noisy",
                hotkey=noisy_hk,
                registration_id=f"reg-e{epoch_id}-4",
                seed=seed * 10000 + epoch_id * 100 + 4,
                profile=make_profile("noisy", base_quality=0.50),
                created_at=clock.now,
            )

            epoch_submissions: list[SyntheticLoRABundle] = [strong, spec, weak, noisy]

            if is_scale:
                # Fill up to scale_seats (default 32) with diverse challengers
                for idx in range(5, scale_seats + 1):
                    hk = persistent_hotkeys[(idx - 1) % len(persistent_hotkeys)]
                    q_val = 0.35 + 0.35 * ((idx % 7) / 6.0)
                    prof_kind = "category_specialist" if idx % 4 == 0 else "weak_baseline"
                    prof = (
                        make_profile("category_specialist", specialist_family=specialist_fams[idx % len(specialist_fams)], base_quality=0.45)
                        if prof_kind == "category_specialist"
                        else make_profile("weak_baseline", base_quality=q_val)
                    )
                    epoch_submissions.append(
                        generate_synthetic_lora(
                            bundle_id=f"e{epoch_id}-seat-{idx:02d}",
                            hotkey=hk,
                            registration_id=f"reg-e{epoch_id}-{idx}",
                            seed=seed * 10000 + epoch_id * 100 + idx,
                            profile=prof,
                            created_at=clock.now,
                        )
                    )
            elif include_stalling_seat and (epoch_id % 2 == 1):
                stalling = generate_synthetic_lora(
                    bundle_id=f"e{epoch_id}-stalling",
                    hotkey=f"hk-stall-{epoch_id}",
                    registration_id=f"reg-e{epoch_id}-99",
                    seed=seed * 10000 + epoch_id * 100 + 99,
                    profile=make_profile("stalling", base_quality=0.60),
                    created_at=clock.now,
                )
                epoch_submissions.append(stalling)

            for b in epoch_submissions:
                bundle_sha_by_id[b.bundle_id] = b.computed_sha256()
                queue.submit(b)

            # Inject corrupted LoRA and byte-identical duplicate (guaranteed >=1/epoch in heavy/extreme)
            corrupt_fid = (
                faults.inject("corrupted_lora")
                if chaos_cfg.guarantee_corrupt_per_epoch
                else faults.maybe_inject("corrupted_lora")
            )
            if corrupt_fid is not None:
                bad = generate_synthetic_lora(
                    bundle_id=f"e{epoch_id}-corrupt",
                    hotkey=f"hk-corrupt-{epoch_id}",
                    registration_id=f"reg-e{epoch_id}-900",
                    seed=seed * 10000 + epoch_id * 100 + 90,
                    profile=make_profile("corrupted"),
                    created_at=clock.now,
                )
                rec = queue.submit(bad)
                assert not rec.accepted
                faults.resolve(corrupt_fid, "rejected_at_validation")

            dup_fid = (
                faults.inject("duplicate_hotkey")
                if chaos_cfg.guarantee_duplicate_per_epoch
                else faults.maybe_inject("duplicate_hotkey")
            )
            if dup_fid is not None:
                dup = generate_synthetic_lora(
                    bundle_id=f"e{epoch_id}-dup",
                    hotkey=f"hk-dup-{epoch_id}",
                    registration_id=f"reg-e{epoch_id}-901",
                    seed=0,
                    profile=make_profile("duplicate", base_quality=strong_q),
                    created_at=clock.now,
                    clone_blob_from=strong,
                )
                rec = queue.submit(dup)
                assert not rec.accepted and rec.duplicate_of == strong.bundle_id
                faults.resolve(dup_fid, "rejected_at_validation")

            snapped = queue.snapshot_for_epoch(epoch_cfg.max_seats)
            non_stalling = [b for b in snapped if b.profile.kind != "stalling"]
            gt_best = max(
                non_stalling,
                key=lambda b: (b.profile.expected_weighted_quality(epoch_mix.weights), b.bundle_id),
            )

            try:
                result = await controller.run_epoch(
                    epoch_id,
                    bundles=snapped,
                    allow_crash_injection=(checkpoint_dir is not None),
                )
            except OrchestratorCrashError as crash_exc:
                ckpt = checkpoint_dir / f"epoch_{epoch_id:04d}.checkpoint.json"  # type: ignore[operator]
                resumed_ctrl = EpochController(
                    cluster=cluster,
                    fleet=fleet,
                    judge_pool=judge_pool,
                    generator=generator,
                    ledger=ledger,
                    clock=clock,
                    config=controller.config,
                    checkpoint_dir=checkpoint_dir,
                    fault_injector=faults,
                    seed=seed * 71 + 5 + epoch_id,
                    telemetry_emitter=emitter,
                    telemetry_queue=queue,
                )
                resumed_ctrl._telemetry_initialized = controller._telemetry_initialized
                resumed_ctrl._telemetry_batches_trained = controller._telemetry_batches_trained
                resumed_ctrl._telemetry_train_times_s = list(controller._telemetry_train_times_s)
                resumed_ctrl._telemetry_infra_drops = dict(controller._telemetry_infra_drops)
                result = await resumed_ctrl.resume_from_checkpoint(ckpt, bundles=snapped)
                controller._telemetry_initialized = resumed_ctrl._telemetry_initialized
                controller._telemetry_batches_trained = resumed_ctrl._telemetry_batches_trained
                controller._telemetry_train_times_s = list(resumed_ctrl._telemetry_train_times_s)
                controller._telemetry_infra_drops = dict(resumed_ctrl._telemetry_infra_drops)
                checkpoint_resumes += 1
                total_false_dqs += resumed_ctrl.false_disqualifications
                faults.resolve(crash_exc.fault_id, "recovered")
            except Exception:
                unhandled_exceptions += 1
                raise

            # Prune old closed checkpoint files in endurance mode to keep disk & inode usage bounded
            if is_endurance and checkpoint_dir is not None and epoch_id > 5:
                for suffix in (".checkpoint.json", ".checkpoint.prev.json"):
                    old_ckpt = checkpoint_dir / f"epoch_{epoch_id - 5:04d}{suffix}"
                    if old_ckpt.exists():
                        try:
                            old_ckpt.unlink()
                        except OSError:
                            pass

            assert clock.now >= prev_sim_time, "virtual clock moved backwards!"
            prev_sim_time = clock.now

            if epoch_id in (10, 50, 100, 150, epochs):
                ckpt_files = (
                    len(list(checkpoint_dir.glob("*.json")))
                    if checkpoint_dir is not None and checkpoint_dir.exists()
                    else 0
                )
                snap = {
                    "queue_records": len(queue.records),
                    "queue_seen_reg": len(queue._seen_reg_keys),
                    "queue_seen_sha": len(queue._seen_blob_sha),
                    "generator_retired": len(generator._retired),
                    "generator_pool_total": sum(generator.pool_counts().values()),
                    "faults_in_flight": len(faults._records),
                    "judge_audit_in_memory": len(judge_pool.audit_records),
                    "fleet_active_handles": len(fleet._active_handles),
                    "fleet_catalog_images": len(fleet.catalog_snapshot),
                    "cluster_sticky_routes": len(cluster._sticky_route),
                    "checkpoint_files": ckpt_files,
                    "ledger_history": len(ledger.history),
                }
                state_snapshots[f"epoch_{epoch_id}"] = snap
                if on_epoch_snapshot is not None:
                    on_epoch_snapshot(epoch_id, snap)

            for r in result.rollouts:
                fam_stat = per_family.setdefault(
                    r.family, {"rolled_out": 0, "graded": 0, "judged": 0, "infra_errors": 0}
                )
                fam_stat["rolled_out"] += 1
                rollout_retries += int(r.retries)

            for g in result.grades:
                fam_stat = per_family.setdefault(
                    g.family, {"rolled_out": 0, "graded": 0, "judged": 0, "infra_errors": 0}
                )
                if g.status == "infra_error":
                    fam_stat["infra_errors"] += 1
                else:
                    fam_stat["graded"] += 1
                    if g.family in JUDGED_FAMILIES:
                        fam_stat["judged"] += 1
                grade_retries += int(g.details.get("retries", 0))

            crowned_id = result.crown.bundle_id if result.crown is not None else None
            # Sync pinned dedupe blobs: protect current king + every bundle inside 5-epoch hold
            active_hold_pins = {
                bundle_sha_by_id[rec.bundle_id]: rec.bundle_id
                for rec in ledger.active_holds(epoch_id)
                if rec.bundle_id in bundle_sha_by_id
            }
            queue.sync_pinned_blobs(active_hold_pins)
            # Keep bundle_sha_by_id bounded to active holds only
            if len(bundle_sha_by_id) > 64:
                active_ids = {rec.bundle_id for rec in ledger.active_holds(epoch_id)}
                bundle_sha_by_id = {k: v for k, v in bundle_sha_by_id.items() if k in active_ids}
            crown_total_count += 1
            is_correct = crowned_id == gt_best.bundle_id
            if is_correct:
                crown_correct_count += 1

            ranked = result.cohort_score.ranked_seats()
            margin = (ranked[0][1] - ranked[1][1]) if len(ranked) >= 2 else 0.0

            epoch_summaries.append(
                {
                    "epoch_id": epoch_id,
                    "sim_duration_s": round(result.closed_at - result.opened_at, 3),
                    "seat_count": len(result.seat_ids),
                    "eligible_count": len(result.eligible_seats),
                    "trimmed_seats": result.trimmed_seats,
                    "crowned": crowned_id,
                    "crowned_hotkey": result.crown.hotkey if result.crown else None,
                    "crowned_score": round(result.crown.score, 6) if result.crown else None,
                    "ground_truth_best": gt_best.bundle_id,
                    "crown_correct": is_correct,
                    "score_margin": round(margin, 6),
                    "speculative_top2": result.speculative_top2,
                    "resumed_from_checkpoint": result.resumed_from_checkpoint,
                    "active_hold_count": len(ledger.active_holds(epoch_id)),
                    "emission_weights": {
                        k: round(v, 6) for k, v in sorted(ledger.emission_weights(epoch_id).items())
                    },
                    "common_tasks_total": sum(len(v) for v in result.cohort_score.common_tasks_by_family.values()),
                    "dropped_tasks_total": sum(len(v) for v in result.cohort_score.dropped_tasks_by_family.values()),
                }
            )
    finally:
        await generator.stop()
        clock.close()
        if not isinstance(emitter, NullEmitter):
            try:
                emitter.flush(timeout_s=10.0)
            except Exception:
                pass

    total_false_dqs += controller.false_disqualifications
    fleet_status = fleet.status()
    fault_acc = faults.accounting()
    crown_accuracy = crown_correct_count / max(1, crown_total_count)

    report: dict[str, Any] = {
        "seed": seed,
        "chaos": chaos,
        "profile": profile,
        "epochs_requested": epochs,
        "epochs_completed": len(epoch_summaries),
        "families_count": len(mix.tasks_per_family),
        "tasks_per_epoch": mix.total_tasks(),
        "sim_time_s": round(clock.now, 3),
        "per_family": per_family,
        "fault_accounting": fault_acc,
        "total_faults_injected": fault_acc["totals"]["injected"],
        "total_faults_recovered": fault_acc["totals"]["recovered"],
        "total_faults_unaccounted": fault_acc["totals"]["unaccounted"],
        "retries": {
            "rollout_retries": rollout_retries,
            "grade_retries": grade_retries,
            "judge_retries": judge_pool.total_retries,
            "total_retries": rollout_retries + grade_retries + judge_pool.total_retries,
        },
        "judge_stats": {
            "total_calls": judge_pool.total_calls,
            "total_retries": judge_pool.total_retries,
            "circuit_breaks": judge_pool.circuit_breaks,
        },
        "unhandled_exceptions": unhandled_exceptions,
        "false_disqualifications": total_false_dqs,
        "leaked_containers": int(fleet_status["leaked_containers"]),
        "checkpoint_resumes": checkpoint_resumes,
        "crown_accuracy": round(crown_accuracy, 6),
        "crown_correct_count": crown_correct_count,
        "crown_total_count": crown_total_count,
        "queue_stats": {
            "rejected_corrupted": queue.rejected_corrupted,
            "rejected_duplicates": queue.rejected_duplicates,
            "rejected_rate_limit": queue.rejected_rate_limit,
        },
        "fleet_stats": {
            "acquired_total": fleet_status["acquired_total"],
            "released_total": fleet_status["released_total"],
            "peak_live_containers": fleet_status["peak_live_containers"],
            "cache_hits": fleet_status["cache_hits"],
            "warm_hits": fleet_status["warm_hits"],
            "cold_pulls": fleet_status["cold_pulls"],
            "cache_hit_rate": fleet_status["cache_hit_rate"],
            "warm_hit_rate": fleet_status["warm_hit_rate"],
            "preemptions": fleet_status["preemptions"],
            "gc_evictions": fleet_status["gc_evictions"],
            "pod_kills": fleet_status["pod_kills"],
            "manifests_applied": fleet_status["manifests_applied"],
            "pre_created_total": fleet_status["pre_created_total"],
        },
        "generator_stats": {
            "generated_total": generator.generated_total,
            "validated_total": generator.validated_total,
            "retired_total": generator.retired_total,
            "manifests_pushed": generator.manifests_pushed,
        },
        "cluster_stats": cluster.status(),
        "state_snapshots": state_snapshots,
        "ledger_state": ledger.to_dict(),
        "epoch_summaries": epoch_summaries,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return report


def run_soak(
    *,
    epochs: int = 5,
    seed: int = 1,
    chaos: str = "off",
    profile: str = "default",
    out_dir: Path | None = None,
    include_stalling_seat: bool = True,
    scale_seats: int = 32,
    scale_tasks_per_epoch: int = 1050,
    custom_mix: FamilyMixConfig | None = None,
    on_epoch_snapshot: Any = None,
    telemetry_emitter: TelemetryEmitter | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        run_soak_async(
            epochs=epochs,
            seed=seed,
            chaos=chaos,
            profile=profile,
            out_dir=out_dir,
            include_stalling_seat=include_stalling_seat,
            scale_seats=scale_seats,
            scale_tasks_per_epoch=scale_tasks_per_epoch,
            custom_mix=custom_mix,
            on_epoch_snapshot=on_epoch_snapshot,
            telemetry_emitter=telemetry_emitter,
        )
    )


async def _run_single_gap_race(
    *,
    gap: float,
    seed: int,
    chaos: str,
    tasks_per_family: int = 50,
    base_q: float = 0.65,
    num_peers: int = 1,
) -> dict[str, Any]:
    """Run one close-race epoch: challenger at ``base_q + gap`` vs ``num_peers`` peers at ``base_q``."""
    chaos_cfg = _chaos_config_for(chaos)
    clock = SimClock()
    faults = FaultInjector(chaos_cfg, seed=seed * 503 + 11)
    fleet = MockSandboxFleet(clock=clock, fault_injector=faults)
    cluster = MockEvalCluster(seed=seed * 199 + 3, clock=clock, fault_injector=faults)

    def _jhook(_req: JudgeRequest) -> tuple[str, str] | None:
        f5 = faults.maybe_inject("judge_http_500")
        if f5 is not None:
            return ("http_500", f5)
        ft = faults.maybe_inject("judge_timeout")
        if ft is not None:
            return ("timeout", ft)
        return None

    judge_pool = JudgePool(
        MockJudgeBackend(noise_std=0.02, position_bias=0.10, base_latency_s=0.1, clock=clock, fault_hook=_jhook),
        config=JudgePoolConfig(max_concurrency=16, max_retries=4, base_backoff_s=0.1, call_timeout_s=5.0),
        rng=random.Random(seed * 37 + 1),
        clock=clock,
        on_fault_resolved=faults.resolve,
    )
    mix = FamilyMixConfig(
        weights={"swe": 0.25, "math": 0.25, "code": 0.25, "llm_judge": 0.25},
        tasks_per_family={
            "swe": tasks_per_family,
            "math": tasks_per_family,
            "code": tasks_per_family,
            "llm_judge": tasks_per_family,
        },
        normalization="raw",
    )
    gen = TaskGeneratorService(families=list(mix.tasks_per_family.keys()), fleet=fleet, clock=clock, seed=seed)
    ledger = KingLedger(hold_epochs=5)
    ctrl = EpochController(
        cluster=cluster,
        fleet=fleet,
        judge_pool=judge_pool,
        generator=gen,
        ledger=ledger,
        clock=clock,
        config=EpochConfig(family_mix=mix, max_concurrent_tasks_per_seat=16),
        fault_injector=faults,
        seed=seed,
    )

    challenger = generate_synthetic_lora(
        bundle_id="challenger",
        hotkey="hk-challenger",
        registration_id="reg-0",
        seed=seed * 10 + 1,
        profile=make_profile("strong_overall", base_quality=base_q + gap),
    )
    peers = [
        generate_synthetic_lora(
            bundle_id=f"peer-{i}",
            hotkey=f"hk-peer-{i}",
            registration_id=f"reg-{i}",
            seed=seed * 10 + 1 + i,
            profile=make_profile("strong_overall", base_quality=base_q),
        )
        for i in range(1, num_peers + 1)
    ]
    try:
        res = await ctrl.run_epoch(1, bundles=[challenger, *peers], allow_crash_injection=False)
    finally:
        clock.close()

    scores = res.cohort_score.composite_scores
    best_peer = max(scores[f"peer-{i}"] for i in range(1, num_peers + 1))
    margin = scores["challenger"] - best_peer
    crowned = res.crown.bundle_id if res.crown else None
    return {
        "seed": seed,
        "gap": gap,
        "chaos": chaos,
        "crowned": crowned,
        "correct": crowned == "challenger",
        "margin": margin,
        "unaccounted_faults": faults.total_unaccounted(),
        "leaked_containers": fleet.status()["leaked_containers"],
    }


def run_crown_race_study(
    *,
    gaps: Sequence[float] = (0.01, 0.02, 0.05, 0.10),
    seeds: Sequence[int] = tuple(range(1, 21)),
    tasks_per_family: int = 50,
    num_peers: int = 1,
) -> dict[str, Any]:
    """Measure unbiased crown accuracy & score margin mean/std/SE across gaps and seeds (clean vs heavy)."""

    async def _all() -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for gap in gaps:
            clean_rows = []
            heavy_rows = []
            for s in seeds:
                clean_rows.append(
                    await _run_single_gap_race(
                        gap=gap,
                        seed=s,
                        chaos="off",
                        tasks_per_family=tasks_per_family,
                        num_peers=num_peers,
                    )
                )
                heavy_rows.append(
                    await _run_single_gap_race(
                        gap=gap,
                        seed=s,
                        chaos="heavy",
                        tasks_per_family=tasks_per_family,
                        num_peers=num_peers,
                    )
                )

            def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
                n = max(1, len(rows))
                acc = sum(1 for r in rows if r["correct"]) / n
                margins = [r["margin"] for r in rows]
                mean_m = sum(margins) / n
                var_m = sum((m - mean_m) ** 2 for m in margins) / n
                std_m = math.sqrt(var_m)
                se_m = std_m / math.sqrt(n)
                return {
                    "crown_accuracy": round(acc, 4),
                    "mean_margin": round(mean_m, 6),
                    "std_margin": round(std_m, 6),
                    "se_margin": round(se_m, 6),
                    "bias": round(mean_m - gap, 6),
                    "leaked_containers": sum(r["leaked_containers"] for r in rows),
                    "unaccounted_faults": sum(r["unaccounted_faults"] for r in rows),
                }

            same_winner = sum(
                1 for c, h in zip(clean_rows, heavy_rows) if c["crowned"] == h["crowned"]
            ) / max(1, len(seeds))
            summary[f"{gap:.2f}"] = {
                "gap": gap,
                "seeds": len(seeds),
                "tasks_total": tasks_per_family * 4,
                "num_peers": num_peers,
                "clean": _stats(clean_rows),
                "heavy": _stats(heavy_rows),
                "chaos_matches_clean_rate": round(same_winner, 4),
            }
        return summary

    return asyncio.run(_all())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end mock SN120 subnet soak.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of consecutive epochs.")
    parser.add_argument("--seed", type=int, default=1, help="Deterministic RNG seed.")
    parser.add_argument("--chaos", choices=("off", "heavy", "extreme"), default="off", help="Chaos mode.")
    parser.add_argument(
        "--profile",
        choices=("default", "scale", "endurance", "endurance-long"),
        default="default",
        help="Workload scale profile.",
    )
    parser.add_argument("--scale-seats", type=int, default=32, help="Seats per epoch in scale profile.")
    parser.add_argument("--scale-tasks", type=int, default=1050, help="Tasks per epoch in scale profile.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for report & checkpoints.")
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=None,
        help="Publish SN120 v2 telemetry feeds to a local directory via LocalDirObjectStore.",
    )
    parser.add_argument(
        "--telemetry-memory",
        action="store_true",
        help="Publish SN120 v2 telemetry feeds to an in-memory InMemoryObjectStore.",
    )
    args = parser.parse_args(argv)

    emitter: TelemetryEmitter | None = None
    if args.telemetry_dir is not None:
        store = LocalDirObjectStore(args.telemetry_dir)
        pub = TelemetryPublisher(store, flush_interval_s=0.05)
        emitter = R2TelemetryEmitter(pub)
    elif args.telemetry_memory:
        store = InMemoryObjectStore()
        pub = TelemetryPublisher(store, flush_interval_s=0.05)
        emitter = R2TelemetryEmitter(pub)

    t0 = time.perf_counter()
    try:
        report = run_soak(
            epochs=args.epochs,
            seed=args.seed,
            chaos=args.chaos,
            profile=args.profile,
            out_dir=args.out,
            scale_seats=args.scale_seats,
            scale_tasks_per_epoch=args.scale_tasks,
            telemetry_emitter=emitter,
        )
    finally:
        if emitter is not None:
            try:
                emitter.close(timeout_s=10.0)
            except Exception:
                pass
    wall_s = round(time.perf_counter() - t0, 3)
    (args.out / "timing.json").write_text(
        json.dumps({"wall_time_s": wall_s, "sim_time_s": report["sim_time_s"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    fa = report["fault_accounting"]["totals"]
    fs = report["fleet_stats"]
    print(
        f"[mock_subnet soak] profile={report['profile']} seed={report['seed']} chaos={report['chaos']} "
        f"epochs={report['epochs_completed']}/{report['epochs_requested']} "
        f"fams={report['families_count']} tasks/ep={report['tasks_per_epoch']} "
        f"crown_acc={report['crown_accuracy']:.3f} ({report['crown_correct_count']}/{report['crown_total_count']}) "
        f"faults(inj={fa['injected']},rec={fa['recovered']},abs={fa['absorbed_infra_error']},"
        f"rej={fa['rejected_at_validation']},trim={fa['trimmed']},unacc={fa['unaccounted']}) "
        f"retries={report['retries']['total_retries']} resumes={report['checkpoint_resumes']} "
        f"peak_ctrs={fs['peak_live_containers']} cache_hit={fs['cache_hit_rate']:.3f} "
        f"false_dq={report['false_disqualifications']} leaked={report['leaked_containers']} "
        f"wall_s={wall_s}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
