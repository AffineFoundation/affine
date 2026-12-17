"""End-to-end multi-epoch soak runner and CLI for the mock SN120 subnet."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import Any

from ..envs.judge import JudgePool, JudgePoolConfig, JudgeRequest, MockJudgeBackend
from ..envs.mixing import FamilyMixConfig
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


def _default_soak_mix() -> FamilyMixConfig:
    return FamilyMixConfig(
        weights={
            "swe": 0.16,
            "terminal": 0.12,
            "primerl": 0.12,
            "math": 0.14,
            "code": 0.12,
            "ifeval": 0.10,
            "llm_judge": 0.12,
            "structured_output": 0.06,
            "tool_use": 0.06,
        },
        tasks_per_family={
            "swe": 3,
            "terminal": 3,
            "primerl": 3,
            "math": 4,
            "code": 3,
            "ifeval": 3,
            "llm_judge": 3,
            "structured_output": 2,
            "tool_use": 2,
        },
        normalization="zscore",
    )


async def run_soak_async(
    *,
    epochs: int = 5,
    seed: int = 1,
    chaos: str = "off",
    out_dir: Path | None = None,
    include_stalling_seat: bool = True,
) -> dict[str, Any]:
    """Run ``epochs`` consecutive mock SN120 epochs and return a deterministic metrics report."""
    if chaos not in ("off", "heavy"):
        raise ValueError(f"chaos must be 'off' or 'heavy', got {chaos!r}")

    chaos_cfg = ChaosConfig.heavy() if chaos == "heavy" else ChaosConfig.off()
    clock = SimClock(start_s=0.0)
    rng = random.Random(seed)
    faults = FaultInjector(chaos_cfg, seed=seed * 1009 + 17)

    fleet = MockSandboxFleet(
        num_eval_pods=3,
        num_grading_pods=2,
        pod_max_containers=64,
        pod_exec_cap=16,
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

    def _judge_fault_hook(_req: JudgeRequest) -> str | None:
        if faults.should_inject("judge_http_500"):
            return "http_500"
        if faults.should_inject("judge_timeout"):
            return "timeout"
        return None

    audit_path = (out_dir / "judge_audit.jsonl") if out_dir is not None else None
    if audit_path is not None and audit_path.exists():
        audit_path.unlink()

    judge_backend = MockJudgeBackend(
        noise_std=0.02,
        position_bias=0.15,  # Non-zero bias continuously cancelled by A/B swap
        base_latency_s=0.2,
        clock=clock,
        fault_hook=_judge_fault_hook,
    )
    judge_pool = JudgePool(
        judge_backend,
        config=JudgePoolConfig(
            max_concurrency=8,
            max_retries=4,
            base_backoff_s=0.25,
            max_backoff_s=2.0,
            call_timeout_s=5.0,
            breaker_threshold=6,
            breaker_cooldown_s=2.0,
        ),
        rng=random.Random(seed * 97 + 3),
        clock=clock,
        audit_path=audit_path,
        on_recovery=lambda _reason: faults.record_recovered("judge_http_500"),
    )

    mix = _default_soak_mix()
    generator = TaskGeneratorService(
        families=list(mix.tasks_per_family.keys()),
        fleet=fleet,
        clock=clock,
        seed=seed * 53 + 11,
        target_pool_per_family=10,
        tick_interval_s=30.0,
    )
    await generator.refill_once(epoch_hint=0, max_new_per_family=6)

    queue = MockChainQueue(min_arrivals_per_hour=2.0, max_arrivals_per_hour=6.0)
    ledger = KingLedger(hold_epochs=5)
    checkpoint_dir = (out_dir / "checkpoints") if out_dir is not None else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    epoch_cfg = EpochConfig(
        seat_minutes=200.0,
        stall_minutes=30.0,
        max_seats=16,
        max_concurrent_tasks_per_seat=4,
        max_replay_retries=2,
        max_restart_retries=2,
        max_grade_retries=3,
        family_mix=mix,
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

    generator.start()
    try:
        for epoch_id in range(1, epochs + 1):
            # Submit a fresh cohort of synthetic LoRAs for this epoch
            specialist_fams = ["math", "swe", "code", "terminal", "ifeval"]
            spec_fam = specialist_fams[(epoch_id - 1) % len(specialist_fams)]

            strong = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-strong",
                hotkey=f"hk-strong-{epoch_id}",
                registration_id=f"reg-{epoch_id}-1",
                seed=seed * 1000 + epoch_id * 10 + 1,
                profile=make_profile("strong_overall", base_quality=0.92),
                created_at=clock.now,
            )
            spec = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-spec",
                hotkey=f"hk-spec-{epoch_id}",
                registration_id=f"reg-{epoch_id}-2",
                seed=seed * 1000 + epoch_id * 10 + 2,
                profile=make_profile("category_specialist", specialist_family=spec_fam, base_quality=0.42),
                created_at=clock.now,
            )
            weak = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-weak",
                hotkey=f"hk-weak-{epoch_id}",
                registration_id=f"reg-{epoch_id}-3",
                seed=seed * 1000 + epoch_id * 10 + 3,
                profile=make_profile("weak_baseline", base_quality=0.32),
                created_at=clock.now,
            )
            noisy = generate_synthetic_lora(
                bundle_id=f"e{epoch_id}-noisy",
                hotkey=f"hk-noisy-{epoch_id}",
                registration_id=f"reg-{epoch_id}-4",
                seed=seed * 1000 + epoch_id * 10 + 4,
                profile=make_profile("noisy", base_quality=0.50),
                created_at=clock.now,
            )

            epoch_submissions: list[SyntheticLoRABundle] = [strong, spec, weak, noisy]

            if include_stalling_seat and (epoch_id % 2 == 1):
                stalling = generate_synthetic_lora(
                    bundle_id=f"e{epoch_id}-stalling",
                    hotkey=f"hk-stall-{epoch_id}",
                    registration_id=f"reg-{epoch_id}-5",
                    seed=seed * 1000 + epoch_id * 10 + 5,
                    profile=make_profile("stalling", base_quality=0.60),
                    created_at=clock.now,
                )
                epoch_submissions.append(stalling)

            # Submit core cohort
            accepted_bundles: list[SyntheticLoRABundle] = []
            for b in epoch_submissions:
                rec = queue.submit(b)
                if rec.accepted:
                    accepted_bundles.append(b)

            # Inject corrupted LoRA and byte-identical duplicate under chaos
            if faults.should_inject("corrupted_lora"):
                bad = generate_synthetic_lora(
                    bundle_id=f"e{epoch_id}-corrupt",
                    hotkey=f"hk-corrupt-{epoch_id}",
                    registration_id=f"reg-{epoch_id}-90",
                    seed=seed * 1000 + epoch_id * 10 + 9,
                    profile=make_profile("corrupted"),
                    created_at=clock.now,
                )
                rec = queue.submit(bad)
                if not rec.accepted:
                    faults.record_recovered("corrupted_lora")

            if faults.should_inject("duplicate_hotkey"):
                dup = generate_synthetic_lora(
                    bundle_id=f"e{epoch_id}-dup",
                    hotkey=f"hk-dup-{epoch_id}",
                    registration_id=f"reg-{epoch_id}-91",
                    seed=0,
                    profile=make_profile("duplicate", base_quality=0.92),
                    created_at=clock.now,
                    clone_blob_from=strong,
                )
                rec = queue.submit(dup)
                if not rec.accepted and rec.duplicate_of == strong.bundle_id:
                    faults.record_recovered("duplicate_hotkey")

            # Snapshot eligible seats from queue
            snapped = queue.snapshot_for_epoch(epoch_cfg.max_seats)

            # Ground-truth best eligible (excluding stalling seats which get trimmed)
            non_stalling = [b for b in snapped if b.profile.kind != "stalling"]
            gt_best = max(
                non_stalling,
                key=lambda b: (b.profile.expected_weighted_quality(mix.weights), b.bundle_id),
            )

            # Run epoch; if orchestrator_crash fires, instantiate a fresh controller and resume
            try:
                result = await controller.run_epoch(
                    epoch_id,
                    bundles=snapped,
                    allow_crash_injection=(checkpoint_dir is not None),
                )
            except OrchestratorCrashError:
                ckpt = checkpoint_dir / f"epoch_{epoch_id:04d}.checkpoint.json"  # type: ignore[operator]
                resumed_ctrl = EpochController(
                    cluster=cluster,
                    fleet=fleet,
                    judge_pool=judge_pool,
                    generator=generator,
                    ledger=ledger,
                    clock=clock,
                    config=epoch_cfg,
                    checkpoint_dir=checkpoint_dir,
                    fault_injector=faults,
                    seed=seed * 71 + 5 + epoch_id,
                )
                result = await resumed_ctrl.resume_from_checkpoint(ckpt, bundles=snapped)
                checkpoint_resumes += 1
                total_false_dqs += resumed_ctrl.false_disqualifications
                faults.record_recovered("orchestrator_crash")
            except Exception:
                unhandled_exceptions += 1
                raise

            # Count per-family rollouts, grades, judged, infra_errors + sandbox recoveries
            for r in result.rollouts:
                fam_stat = per_family.setdefault(
                    r.family, {"rolled_out": 0, "graded": 0, "judged": 0, "infra_errors": 0}
                )
                fam_stat["rolled_out"] += 1
                if r.status == "ok" and r.retries > 0:
                    faults.record_recovered("sandbox_pod_kill_rollout", r.retries)

            for g in result.grades:
                fam_stat = per_family.setdefault(
                    g.family, {"rolled_out": 0, "graded": 0, "judged": 0, "infra_errors": 0}
                )
                if g.status == "infra_error":
                    fam_stat["infra_errors"] += 1
                else:
                    fam_stat["graded"] += 1
                    if g.family == "llm_judge":
                        fam_stat["judged"] += 1
                    if g.details.get("retries", 0) > 0 and g.family in ("swe", "terminal", "primerl"):
                        faults.record_recovered("sandbox_pod_kill_grading", int(g.details["retries"]))

            crowned_id = result.crown.bundle_id if result.crown is not None else None
            crown_total_count += 1
            is_correct = crowned_id == gt_best.bundle_id
            if is_correct:
                crown_correct_count += 1

            epoch_summaries.append(
                {
                    "epoch_id": epoch_id,
                    "sim_duration_s": round(result.closed_at - result.opened_at, 3),
                    "seats": result.seat_ids,
                    "eligible_seats": result.eligible_seats,
                    "trimmed_seats": result.trimmed_seats,
                    "crowned": crowned_id,
                    "ground_truth_best": gt_best.bundle_id,
                    "crown_correct": is_correct,
                    "speculative_top2": result.speculative_top2,
                    "resumed_from_checkpoint": result.resumed_from_checkpoint,
                    "active_hold_count": len(ledger.active_holds(epoch_id)),
                }
            )
    finally:
        await generator.stop()
        clock.close()

    total_false_dqs += controller.false_disqualifications
    fleet_status = fleet.status()
    crown_accuracy = crown_correct_count / max(1, crown_total_count)

    report: dict[str, Any] = {
        "seed": seed,
        "chaos": chaos,
        "epochs_requested": epochs,
        "epochs_completed": len(epoch_summaries),
        "sim_time_s": round(clock.now, 3),
        "per_family": per_family,
        "faults_injected": dict(faults.injected),
        "faults_recovered": dict(faults.recovered),
        "total_faults_injected": faults.total_injected(),
        "total_faults_recovered": faults.total_recovered(),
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
            "cache_hits": fleet_status["cache_hits"],
            "warm_hits": fleet_status["warm_hits"],
            "cold_pulls": fleet_status["cold_pulls"],
            "preemptions": fleet_status["preemptions"],
            "gc_evictions": fleet_status["gc_evictions"],
            "pod_kills": fleet_status["pod_kills"],
            "manifests_applied": fleet_status["manifests_applied"],
            "pre_created_total": fleet_status["pre_created_total"],
        },
        "cluster_stats": cluster.status(),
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
    out_dir: Path | None = None,
    include_stalling_seat: bool = True,
) -> dict[str, Any]:
    return asyncio.run(
        run_soak_async(
            epochs=epochs,
            seed=seed,
            chaos=chaos,
            out_dir=out_dir,
            include_stalling_seat=include_stalling_seat,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end mock SN120 subnet soak.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of consecutive epochs.")
    parser.add_argument("--seed", type=int, default=1, help="Deterministic RNG seed.")
    parser.add_argument("--chaos", choices=("off", "heavy"), default="off", help="Chaos mode.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for report & checkpoints.")
    args = parser.parse_args(argv)

    report = run_soak(
        epochs=args.epochs,
        seed=args.seed,
        chaos=args.chaos,
        out_dir=args.out,
    )
    print(
        f"[mock_subnet soak] seed={report['seed']} chaos={report['chaos']} "
        f"epochs={report['epochs_completed']}/{report['epochs_requested']} "
        f"crown_acc={report['crown_accuracy']:.3f} ({report['crown_correct_count']}/{report['crown_total_count']}) "
        f"faults_inj={report['total_faults_injected']} faults_rec={report['total_faults_recovered']} "
        f"resumes={report['checkpoint_resumes']} false_dq={report['false_disqualifications']} "
        f"leaked={report['leaked_containers']} unhandled={report['unhandled_exceptions']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
