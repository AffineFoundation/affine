"""Fault-tolerant EpochController with stall trimming, common-task scoring, top-2 handoff, and atomic checkpointing."""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..envs.base import ENV_REGISTRY, EvalContext, Grade, Rollout, TaskSpec
from ..envs.fleet_protocol import SandboxFleetProtocol
from ..envs.judge import JudgePool
from ..envs.mixing import CohortScoreResult, FamilyMixConfig, score_mixed_cohort
from ..telemetry import layout as telemetry_layout
from ..telemetry import schema as telemetry_schema
from ..telemetry.llms_txt import generate_llms_txt
from ..telemetry.publisher import NullEmitter, TelemetryEmitter
from .chaos import FaultInjector
from .clock import SimClock
from .cluster import MockEvalCluster
from .generator import TaskGeneratorService
from .submissions import CrownRecord, KingLedger, MockChainQueue, SyntheticLoRABundle

CHECKPOINT_SCHEMA_VERSION = 1
_TELEMETRY_EPOCH_BASE_UNIX = 1767225600.0  # 2026-01-01T00:00:00Z


class OrchestratorCrashError(RuntimeError):
    """Simulated abrupt controller crash used to exercise checkpoint resume."""

    def __init__(self, message: str = "", *, fault_id: str | None = None) -> None:
        super().__init__(message)
        self.fault_id = fault_id


@dataclass(frozen=True)
class EpochConfig:
    """Configuration for a single mock subnet epoch."""

    seat_minutes: float = 200.0
    stall_minutes: float = 30.0
    max_seats: int = 16
    max_concurrent_tasks_per_seat: int = 4
    max_replay_retries: int = 2
    max_restart_retries: int = 2
    max_grade_retries: int = 3
    family_mix: FamilyMixConfig = field(
        default_factory=lambda: FamilyMixConfig(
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
    )


def _merged_interval_union(
    intervals: Sequence[tuple[float, float]],
    floor_s: float,
    cap_s: float,
) -> float:
    """Return total duration of the union of [start, end] intervals clipped to [floor_s, cap_s]."""
    clipped: list[tuple[float, float]] = []
    for s, e in intervals:
        cs = max(floor_s, float(s))
        ce = min(cap_s, float(e))
        if ce > cs:
            clipped.append((cs, ce))
    if not clipped:
        return 0.0
    clipped.sort()
    total = 0.0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


@dataclass
class SeatProgress:
    bundle_id: str
    hotkey: str
    status: str = "running"  # running | finished | stalled | timed_out
    started_at: float = 0.0
    last_progress_at: float = 0.0
    infra_pause_intervals: list[tuple[float, float]] = field(default_factory=list)
    max_observed_idle_s: float = 0.0
    finished_at: float | None = None
    completed_tasks: int = 0
    infra_error_tasks: int = 0
    reason: str | None = None

    def effective_idle(self, now: float) -> float:
        paused = _merged_interval_union(self.infra_pause_intervals, self.last_progress_at, now)
        return max(0.0, (now - self.last_progress_at) - paused)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "hotkey": self.hotkey,
            "status": self.status,
            "started_at": self.started_at,
            "last_progress_at": self.last_progress_at,
            "infra_pause_intervals": [list(iv) for iv in self.infra_pause_intervals],
            "finished_at": self.finished_at,
            "completed_tasks": self.completed_tasks,
            "infra_error_tasks": self.infra_error_tasks,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeatProgress":
        raw_ivs = data.get("infra_pause_intervals") or ()
        ivs = [(float(iv[0]), float(iv[1])) for iv in raw_ivs if len(iv) == 2]
        return cls(
            bundle_id=str(data["bundle_id"]),
            hotkey=str(data["hotkey"]),
            status=str(data.get("status", "running")),
            started_at=float(data.get("started_at", 0.0)),
            last_progress_at=float(data.get("last_progress_at", 0.0)),
            infra_pause_intervals=ivs,
            finished_at=None if data.get("finished_at") is None else float(data["finished_at"]),
            completed_tasks=int(data.get("completed_tasks", 0)),
            infra_error_tasks=int(data.get("infra_error_tasks", 0)),
            reason=data.get("reason"),
        )


@dataclass
class EpochResult:
    epoch_id: int
    phase: str
    opened_at: float
    closed_at: float
    seat_ids: list[str]
    eligible_seats: list[str]
    trimmed_seats: dict[str, str]
    tasks: list[TaskSpec]
    rollouts: list[Rollout]
    grades: list[Grade]
    cohort_score: CohortScoreResult
    speculative_top2: list[str]
    crown: CrownRecord | None
    resumed_from_checkpoint: bool = False
    handoff_duration_s: float = 0.0


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomic versioned JSON checkpoint write via temp file + fsync + ``os.replace``.

    Copies the existing checkpoint to ``.prev.json`` before replacing so ``path``
    is never absent even if ``os.replace`` fails mid-flight.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    prev_path = path.with_suffix(".prev.json")
    grades_len = len(payload.get("grades", ()))
    if grades_len > 500:
        data = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    else:
        data = json.dumps(payload, indent=2, sort_keys=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        try:
            shutil.copy2(path, prev_path)
        except OSError:
            pass
    os.replace(tmp_path, path)


def _try_load_checkpoint(path: Path) -> dict[str, Any] | None:
    """Load and validate a versioned checkpoint JSON; return None if missing/corrupt."""
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if int(raw.get("schema_version", 0)) != CHECKPOINT_SCHEMA_VERSION:
            return None
        for req_key in ("epoch_id", "phase", "opened_at", "tasks", "seat_progress", "rollouts", "grades"):
            if req_key not in raw:
                return None
        return raw
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


class EpochController:
    """Fault-tolerant epoch orchestrator with checkpoint/resume and idempotent re-dispatch."""

    def __init__(
        self,
        *,
        cluster: MockEvalCluster,
        fleet: SandboxFleetProtocol,
        judge_pool: JudgePool,
        generator: TaskGeneratorService,
        ledger: KingLedger,
        clock: SimClock,
        config: EpochConfig | None = None,
        checkpoint_dir: Path | None = None,
        fault_injector: FaultInjector | None = None,
        perturber: Any = None,
        seed: int = 0,
        telemetry_emitter: TelemetryEmitter | None = None,
        telemetry_salt: str = "sn120-v2-telemetry-salt",
        telemetry_queue: MockChainQueue | None = None,
    ) -> None:
        self.cluster = cluster
        self.fleet = fleet
        self.judge_pool = judge_pool
        self.generator = generator
        self.ledger = ledger
        self.clock = clock
        self.config = config or EpochConfig()
        self.checkpoint_dir = checkpoint_dir
        self.fault_injector = fault_injector
        self.perturber = perturber
        self.seed = seed
        self.rng = random.Random(seed)
        self.telemetry_emitter: TelemetryEmitter = (
            telemetry_emitter if telemetry_emitter is not None else NullEmitter()
        )
        self._telemetry_salt = telemetry_salt
        self._telemetry_queue = telemetry_queue
        self._telemetry_initialized = False
        self._telemetry_batches_trained = 0
        self._telemetry_train_times_s: list[float] = []
        self._telemetry_infra_drops: dict[str, int] = {}

        self.checkpoints_written: int = 0
        self.resumes_completed: int = 0
        self.false_disqualifications: int = 0

    # --- Telemetry emission helpers (strictly isolated; never affect RNG/clock/ordering) ---

    def _telemetry_active(self) -> bool:
        return not isinstance(self.telemetry_emitter, NullEmitter)

    def _safe_emit(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        if not self._telemetry_active():
            return
        try:
            fn(*args, **kwargs)
        except Exception:
            # Telemetry failures must never break or stall the orchestrator.
            pass

    def _sim_ts_iso(self, sim_s: float | None = None) -> str:
        t = self.clock.now if sim_s is None else float(sim_s)
        return telemetry_schema.format_utc_iso(_TELEMETRY_EPOCH_BASE_UNIX + t)

    @staticmethod
    def _epoch_id_str(epoch_id: int) -> str:
        return f"epoch-{int(epoch_id):04d}"

    @staticmethod
    def _uid_for_hotkey(hotkey: str) -> int:
        return int(hashlib.sha256(hotkey.encode("utf-8")).hexdigest()[:4], 16) % 256

    def _task_to_record(self, task: TaskSpec, added_at: str) -> telemetry_schema.TaskRecord:
        tests_payload: Any = task.expected if task.expected is not None else {}
        if "tests" in task.metadata:
            tests_payload = task.metadata["tests"]
        elif "constraints" in task.metadata:
            tests_payload = task.metadata["constraints"]
        elif "schema" in task.metadata:
            tests_payload = task.metadata["schema"]
        meta = {
            "difficulty": float(task.difficulty),
            "images": list(task.images),
            **{str(k): v for k, v in task.metadata.items()},
        }
        return telemetry_schema.TaskRecord(
            task_id=task.task_id,
            family=task.family,
            prompt=task.prompt,
            tests=tests_payload,
            metadata=meta,
            added_at=added_at,
        )

    def _build_task_pools(
        self, epoch_tasks: Sequence[TaskSpec], now_iso: str
    ) -> tuple[telemetry_schema.GlobalEnvPoolFeed, telemetry_schema.EvalPoolFeed]:
        seen_global: dict[str, TaskSpec] = {}
        for fam in sorted(self.generator._pool.keys()):
            for t in self.generator._pool.get(fam, ()):
                seen_global[t.task_id] = t
        for t in epoch_tasks:
            seen_global[t.task_id] = t
        global_records = [
            self._task_to_record(seen_global[tid], now_iso)
            for tid in sorted(seen_global.keys())
        ]
        global_hash = telemetry_schema.sha256_bytes(
            telemetry_schema.canonical_json_bytes([r.content_hash for r in global_records])
        )
        global_feed = telemetry_schema.GlobalEnvPoolFeed(
            pool_hash=global_hash,
            tasks=global_records,
            updated_at=now_iso,
        )

        active_fams = set(self.config.family_mix.tasks_per_family.keys())
        eval_records = [r for r in global_records if r.family in active_fams]
        eval_hash = telemetry_schema.sha256_bytes(
            telemetry_schema.canonical_json_bytes([r.content_hash for r in eval_records])
        )
        eval_feed = telemetry_schema.EvalPoolFeed(
            pool_hash=eval_hash,
            tasks=eval_records,
            updated_at=now_iso,
        )
        return global_feed, eval_feed

    def _build_active_tasks_feed(
        self,
        epoch_id: int,
        epoch_tasks: Sequence[TaskSpec],
        seat_bundles: Sequence[SyntheticLoRABundle],
        grades_map: Mapping[str, Grade],
        now_iso: str,
        *,
        finalized: bool = False,
    ) -> telemetry_schema.ActiveEvalTasksFeed:
        total_seats = len(seat_bundles)
        seat_ids = [b.bundle_id for b in seat_bundles]
        items: list[telemetry_schema.ActiveTaskProgress] = []
        for task in epoch_tasks:
            completed = 0
            drops = 0
            for sid in seat_ids:
                g = grades_map.get(f"{sid}::{task.task_id}")
                if g is not None:
                    if g.status == "infra_error":
                        drops += 1
                    else:
                        completed += 1
            if finalized or (total_seats > 0 and (completed + drops) >= total_seats):
                status = "completed"
            elif (completed + drops) > 0:
                status = "running"
            else:
                status = "running"
            rec = self._task_to_record(task, now_iso)
            items.append(
                telemetry_schema.ActiveTaskProgress(
                    task_id=rec.task_id,
                    family=rec.family,
                    prompt=rec.prompt,
                    tests=rec.tests,
                    metadata=rec.metadata,
                    content_hash=rec.content_hash,
                    completed_seats=completed,
                    total_seats=total_seats,
                    infra_error_drops=drops,
                    status=status,
                )
            )
        return telemetry_schema.ActiveEvalTasksFeed(
            epoch_id=self._epoch_id_str(epoch_id),
            tasks=items,
            updated_at=now_iso,
        )

    def _build_judge_health(self) -> telemetry_schema.JudgeCircuitBreakerHealth:
        state = str(getattr(self.judge_pool, "_breaker_state", "closed"))
        if state not in ("closed", "half_open", "open"):
            state = "closed"
        total_calls = max(1, int(getattr(self.judge_pool, "total_calls", 0)))
        retries = int(getattr(self.judge_pool, "total_retries", 0))
        consec = int(getattr(self.judge_pool, "_consecutive_failures", 0))
        fail_rate = round(min(1.0, retries / float(total_calls)), 6)
        last_tripped = None
        if int(getattr(self.judge_pool, "circuit_breaks", 0)) > 0:
            last_tripped = self._sim_ts_iso()
        return telemetry_schema.JudgeCircuitBreakerHealth(
            state=state,
            failure_rate=fail_rate,
            consecutive_failures=consec,
            last_tripped_at=last_tripped,
        )

    def _build_network_status(
        self,
        epoch_id: int,
        phase: str,
        now_iso: str,
    ) -> telemetry_schema.NetworkStatusFeed:
        latest = self.ledger.history[-1] if self.ledger.history else None
        cur_king_id = (
            f"king-{latest.epoch_id:04d}-{latest.bundle_id}" if latest is not None else None
        )
        cur_hk = latest.hotkey if latest is not None else None
        cur_uid = self._uid_for_hotkey(cur_hk) if cur_hk is not None else None
        rem = (
            max(0, latest.hold_until_epoch - epoch_id + 1)
            if latest is not None
            else 0
        )
        crown_history = [
            {
                "king_id": f"king-{rec.epoch_id:04d}-{rec.bundle_id}",
                "epoch_id": self._epoch_id_str(rec.epoch_id),
                "miner_uid": self._uid_for_hotkey(rec.hotkey),
                "miner_hotkey": rec.hotkey,
                "composite_score": round(float(rec.score), 6),
            }
            for rec in self.ledger.history
        ]
        return telemetry_schema.NetworkStatusFeed(
            epoch_id=self._epoch_id_str(epoch_id),
            epoch_phase=phase,
            current_king_id=cur_king_id,
            current_king_hotkey=cur_hk,
            current_king_uid=cur_uid,
            current_king_emission_epochs_remaining=rem,
            crown_history=crown_history,
            judge_health=self._build_judge_health(),
            infra_error_drop_counts=dict(sorted(self._telemetry_infra_drops.items())),
            updated_at=now_iso,
        )

    def _build_machines_feed(self, now_iso: str) -> telemetry_schema.MachinesFeed:
        entries: list[telemetry_schema.MachineStatusEntry] = []
        salt = self._telemetry_salt

        # Eval cluster boxes
        box_engines: dict[str, list[Any]] = {}
        for eng in self.cluster.engines.values():
            box_engines.setdefault(str(eng.box_id), []).append(eng)
        for box_id in sorted(box_engines.keys()):
            engs = box_engines[box_id]
            alive_count = sum(1 for e in engs if bool(getattr(e, "healthy", True)))
            status = "alive" if alive_count == len(engs) else ("degraded" if alive_count > 0 else "down")
            loaded = sum(len(getattr(e, "loaded_loras", ())) for e in engs)
            cap = max(1, sum(int(getattr(e, "max_loras", 8)) for e in engs))
            entries.append(
                telemetry_schema.MachineStatusEntry(
                    machine_id=telemetry_schema.anonymize_machine_id(
                        f"eval-{box_id}", "eval", salt=salt
                    ),
                    role="eval",
                    status=status,
                    last_heartbeat_at=now_iso,
                    last_heartbeat_age_s=0.0,
                    gpu_utilization_pct=round(min(100.0, 100.0 * loaded / cap), 2),
                    gpu_memory_pct=round(min(100.0, 100.0 * loaded / cap), 2),
                )
            )

        # Generator node
        entries.append(
            telemetry_schema.MachineStatusEntry(
                machine_id=telemetry_schema.anonymize_machine_id(
                    "generator-service-0", "generator", salt=salt
                ),
                role="generator",
                status="alive",
                last_heartbeat_at=now_iso,
                last_heartbeat_age_s=0.0,
            )
        )

        # Env-runner sandbox fleet pods
        pods = getattr(self.fleet, "pods", None)
        if isinstance(pods, Mapping):
            for pid in sorted(pods.keys()):
                pod = pods[pid]
                healthy = bool(getattr(pod, "healthy", True))
                live_ctrs = int(getattr(pod, "live_containers", 0))
                max_ctrs = max(1, int(getattr(pod, "max_containers", 64)))
                entries.append(
                    telemetry_schema.MachineStatusEntry(
                        machine_id=telemetry_schema.anonymize_machine_id(
                            str(pid), "env-runner", salt=salt
                        ),
                        role="env-runner",
                        status="alive" if healthy else "down",
                        last_heartbeat_at=now_iso,
                        last_heartbeat_age_s=0.0,
                        container_count=live_ctrs,
                        cache_utilization_pct=round(min(100.0, 100.0 * live_ctrs / max_ctrs), 2),
                    )
                )

        return telemetry_schema.MachinesFeed(machines=entries, updated_at=now_iso)

    def _build_queue_and_training_feed(
        self,
        in_flight: int,
        now_iso: str,
    ) -> telemetry_schema.QueueAndTrainingFeed:
        queued_hotkeys = 0
        if self._telemetry_queue is not None:
            queued_hotkeys = len({b.hotkey for b in getattr(self._telemetry_queue, "pending", ())})
        times = sorted(self._telemetry_train_times_s)
        if times:
            n = len(times)
            p50 = times[n // 2]
            p95 = times[min(n - 1, int(n * 0.95))]
            stats = telemetry_schema.TrainingTimeStats(
                count=n,
                min_s=round(times[0], 3),
                p50_s=round(p50, 3),
                mean_s=round(sum(times) / n, 3),
                p95_s=round(p95, 3),
                max_s=round(times[-1], 3),
            )
        else:
            stats = telemetry_schema.TrainingTimeStats(count=0)
        return telemetry_schema.QueueAndTrainingFeed(
            queued_hotkeys_count=queued_hotkeys,
            total_batches_trained=self._telemetry_batches_trained,
            in_flight_training_count=max(0, int(in_flight)),
            training_time_stats=stats,
            updated_at=now_iso,
        )

    def _build_scores_feed(
        self,
        epoch_id: int,
        seat_bundles: Sequence[SyntheticLoRABundle],
        seat_progress: Mapping[str, SeatProgress],
        grades_map: Mapping[str, Grade],
        cohort_score: CohortScoreResult,
        trimmed_seats: Mapping[str, str],
        now_iso: str,
        *,
        finalized: bool,
        crowned_bundle_id: str | None = None,
    ) -> telemetry_schema.ScoresFeed:
        ranked = cohort_score.ranked_seats() if cohort_score.has_scored_tasks else []
        leader_id = ranked[0][0] if ranked else None
        leader_score = ranked[0][1] if ranked else 0.0
        common_total = sum(len(v) for v in cohort_score.common_tasks_by_family.values())

        # Index grades by seat_id
        grades_by_seat: dict[str, list[Grade]] = {}
        for g in grades_map.values():
            grades_by_seat.setdefault(g.seat_id, []).append(g)

        seat_summaries: list[telemetry_schema.SeatScoreSummary] = []
        for b in seat_bundles:
            sid = b.bundle_id
            sp = seat_progress[sid]
            comp = float(cohort_score.composite_scores.get(sid, 0.0))
            per_fam = {
                fam: round(float(scores[sid]), 6)
                for fam, scores in sorted(cohort_score.per_family_normalized.items())
                if sid in scores
            }
            trim_reason = trimmed_seats.get(sid)
            if crowned_bundle_id is not None and sid == crowned_bundle_id:
                status = "crowned"
            elif trim_reason is not None:
                status = "trimmed"
            else:
                status = "scored"
            t_entries = [
                telemetry_schema.TaskScoreEntry(
                    task_id=g.task_id,
                    family=g.family,
                    score=round(float(g.score or 0.0), 6),
                    passed=bool(g.status == "ok" and (g.score or 0.0) >= 0.5),
                    infra_dropped=(g.status == "infra_error"),
                )
                for g in sorted(grades_by_seat.get(sid, ()), key=lambda x: x.task_id)
            ]
            seat_summaries.append(
                telemetry_schema.SeatScoreSummary(
                    seat_id=sid,
                    miner_hotkey=b.hotkey,
                    miner_uid=self._uid_for_hotkey(b.hotkey),
                    status=status,
                    per_family_normalized=per_fam,
                    composite_score=round(comp, 6),
                    margin_to_leader=round(comp - leader_score, 6) if leader_id is not None else 0.0,
                    completed_tasks=sp.completed_tasks,
                    trim_reason=trim_reason,
                    task_scores=t_entries,
                )
            )

        return telemetry_schema.ScoresFeed(
            epoch_id=self._epoch_id_str(epoch_id),
            seats=seat_summaries,
            common_completed_tasks=common_total,
            leader_seat_id=leader_id,
            finalized=finalized,
            updated_at=now_iso,
        )

    def _emit_telemetry_startup_if_needed(self, now_iso: str) -> None:
        if not self._telemetry_active() or self._telemetry_initialized:
            return
        self._telemetry_initialized = True
        self._safe_emit(self.telemetry_emitter.publish_llms_txt, generate_llms_txt())
        self._safe_emit(self.telemetry_emitter.publish_index)
        self._safe_emit(
            self.telemetry_emitter.on_hparams,
            telemetry_schema.default_sn120_v2_hparams(
                env_weights=dict(self.config.family_mix.weights),
                updated_at=now_iso,
            ),
        )

    def _checkpoint_path(self, epoch_id: int) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        return self.checkpoint_dir / f"epoch_{epoch_id:04d}.checkpoint.json"

    def _save_checkpoint(
        self,
        *,
        epoch_id: int,
        phase: str,
        opened_at: float,
        tasks: Sequence[TaskSpec],
        seat_progress: Mapping[str, SeatProgress],
        rollouts_map: Mapping[str, Rollout],
        grades_map: Mapping[str, Grade],
        speculative_top2: Sequence[str] = (),
        crown_dict: Mapping[str, Any] | None = None,
    ) -> None:
        path = self._checkpoint_path(epoch_id)
        if path is None:
            return
        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "epoch_id": epoch_id,
            "phase": phase,
            "opened_at": opened_at,
            "saved_at": self.clock.now,
            "tasks": [t.to_dict() for t in tasks],
            "seat_progress": {sid: sp.to_dict() for sid, sp in sorted(seat_progress.items())},
            "rollouts": {k: v.to_dict() for k, v in sorted(rollouts_map.items())},
            "grades": {k: v.to_dict() for k, v in sorted(grades_map.items())},
            "speculative_top2": list(speculative_top2),
            "crown": dict(crown_dict) if crown_dict is not None else None,
        }
        _atomic_write_json(path, payload)
        self.checkpoints_written += 1

    async def run_epoch(
        self,
        epoch_id: int,
        *,
        queue: MockChainQueue | None = None,
        bundles: Sequence[SyntheticLoRABundle] | None = None,
        tasks: Sequence[TaskSpec] | None = None,
        allow_crash_injection: bool = True,
    ) -> EpochResult:
        """Open and run an epoch from scratch (or snapshot from ``queue``)."""
        if bundles is None:
            if queue is None:
                raise ValueError("Either queue or bundles must be supplied")
            seat_bundles = queue.snapshot_for_epoch(self.config.max_seats)
        else:
            seat_bundles = list(bundles[: self.config.max_seats])

        opened_at = self.clock.now
        if tasks is None:
            epoch_tasks = await self.generator.draw_epoch_tasks(
                epoch_id,
                self.config.family_mix.tasks_per_family,
            )
        else:
            epoch_tasks = list(tasks)

        seat_progress = {
            b.bundle_id: SeatProgress(
                bundle_id=b.bundle_id,
                hotkey=b.hotkey,
                status="running",
                started_at=opened_at,
                last_progress_at=opened_at,
            )
            for b in seat_bundles
        }
        rollouts_map: dict[str, Rollout] = {}
        grades_map: dict[str, Grade] = {}

        self._save_checkpoint(
            epoch_id=epoch_id,
            phase="OPENED",
            opened_at=opened_at,
            tasks=epoch_tasks,
            seat_progress=seat_progress,
            rollouts_map=rollouts_map,
            grades_map=grades_map,
        )

        return await self._execute_epoch(
            epoch_id=epoch_id,
            opened_at=opened_at,
            seat_bundles=seat_bundles,
            epoch_tasks=epoch_tasks,
            seat_progress=seat_progress,
            rollouts_map=rollouts_map,
            grades_map=grades_map,
            resumed=False,
            allow_crash_injection=allow_crash_injection,
        )

    async def resume_from_checkpoint(
        self,
        checkpoint_path: Path,
        *,
        bundles: Sequence[SyntheticLoRABundle],
        fallback_epoch_id: int | None = None,
    ) -> EpochResult:
        """Resume an interrupted epoch from an atomic checkpoint with idempotent re-dispatch.

        Cleans up any stale ``.tmp`` file. If the primary checkpoint is corrupt/truncated/
        wrong-version, falls back to ``.prev.json`` or deterministically restarts the epoch
        when ``fallback_epoch_id`` is provided. If the checkpoint is already ``CLOSED``,
        returns the recorded result idempotently without re-crowning.
        """
        stale_tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        if stale_tmp.exists():
            try:
                stale_tmp.unlink()
            except OSError:
                pass

        raw = _try_load_checkpoint(checkpoint_path)
        if raw is None:
            raw = _try_load_checkpoint(checkpoint_path.with_suffix(".prev.json"))
        if raw is None:
            if fallback_epoch_id is not None:
                return await self.run_epoch(
                    fallback_epoch_id,
                    bundles=bundles,
                    allow_crash_injection=False,
                )
            raise ValueError(f"Corrupt or unreadable checkpoint at {checkpoint_path}")

        epoch_id = int(raw["epoch_id"])
        phase = str(raw["phase"])
        opened_at = float(raw["opened_at"])
        epoch_tasks = [TaskSpec.from_dict(d) for d in raw["tasks"]]
        seat_progress = {
            sid: SeatProgress.from_dict(d) for sid, d in raw["seat_progress"].items()
        }
        rollouts_map = {k: Rollout.from_dict(v) for k, v in raw["rollouts"].items()}
        grades_map = {k: Grade.from_dict(v) for k, v in raw["grades"].items()}

        bundle_by_id = {b.bundle_id: b for b in bundles}
        seat_bundles = [bundle_by_id[sid] for sid in seat_progress.keys() if sid in bundle_by_id]

        # Idempotent fast-path if epoch was already CLOSED!
        if phase == "CLOSED":
            eligible_seats = [sid for sid, sp in seat_progress.items() if sp.status == "finished"]
            trimmed_seats = {
                sid: (sp.reason or sp.status)
                for sid, sp in seat_progress.items()
                if sp.status != "finished"
            }
            all_grades = list(grades_map.values())
            cohort_score = score_mixed_cohort(all_grades, eligible_seats, self.config.family_mix)
            crown_rec: CrownRecord | None = None
            raw_crown = raw.get("crown")
            if isinstance(raw_crown, Mapping):
                crown_rec = self.ledger.crown(
                    epoch_id=int(raw_crown["epoch_id"]),
                    bundle_id=str(raw_crown["bundle_id"]),
                    hotkey=str(raw_crown["hotkey"]),
                    score=float(raw_crown["score"]),
                )
            self.resumes_completed += 1
            return EpochResult(
                epoch_id=epoch_id,
                phase="CLOSED",
                opened_at=opened_at,
                closed_at=float(raw.get("saved_at", self.clock.now)),
                seat_ids=[b.bundle_id for b in seat_bundles],
                eligible_seats=eligible_seats,
                trimmed_seats=trimmed_seats,
                tasks=epoch_tasks,
                rollouts=list(rollouts_map.values()),
                grades=all_grades,
                cohort_score=cohort_score,
                speculative_top2=list(raw.get("speculative_top2") or ()),
                crown=crown_rec,
                resumed_from_checkpoint=True,
                handoff_duration_s=0.0,
            )

        # Reset last_progress_at to current clock so crash downtime doesn't falsely stall seats
        for sp in seat_progress.values():
            if sp.status == "running":
                sp.last_progress_at = self.clock.now

        self.resumes_completed += 1
        return await self._execute_epoch(
            epoch_id=epoch_id,
            opened_at=opened_at,
            seat_bundles=seat_bundles,
            epoch_tasks=epoch_tasks,
            seat_progress=seat_progress,
            rollouts_map=rollouts_map,
            grades_map=grades_map,
            resumed=True,
            allow_crash_injection=False,
        )

    async def _run_one_task(
        self,
        epoch_id: int,
        seat_id: str,
        task: TaskSpec,
        rollouts_map: dict[str, Rollout],
        grades_map: dict[str, Grade],
        sp: SeatProgress,
        *,
        cancel_outcome_fn: Any = None,
    ) -> None:
        key = f"{seat_id}::{task.task_id}"
        # Idempotent skip if already graded in checkpoint
        if key in grades_map:
            return

        def _on_infra_wait(wait_s: float) -> None:
            # Record [now, now + wait_s] interval so concurrent pauses merge as a union!
            if wait_s > 0.0:
                now_t = self.clock.now
                sp.infra_pause_intervals.append((now_t, now_t + float(wait_s)))

        task_seed = int.from_bytes(
            hashlib.sha256(f"{self.seed}|{epoch_id}|{seat_id}|{task.task_id}".encode("utf-8")).digest()[:8],
            "big",
        )
        adapter = ENV_REGISTRY.create(task.family)
        ctx = EvalContext(
            seat_id=seat_id,
            epoch_id=epoch_id,
            fleet=self.fleet,
            judge_pool=self.judge_pool,
            rng=random.Random(task_seed),
            clock=self.clock,
            max_replay_retries=self.config.max_replay_retries,
            max_restart_retries=self.config.max_restart_retries,
            max_grade_retries=self.config.max_grade_retries,
            on_fault_resolved=(
                (lambda fid, out, _sid=seat_id: self.fault_injector.resolve(fid, out, seat_id=_sid))
                if self.fault_injector is not None
                else None
            ),
            on_infra_wait=_on_infra_wait,
            cancel_outcome=cancel_outcome_fn,
            perturber=self.perturber,
        )

        # Reuse checkpointed rollout if present; otherwise run rollout
        rollout_exc: Exception | None = None
        if key in rollouts_map:
            rollout = rollouts_map[key]
        else:
            try:
                rollout = await adapter.rollout(task, self.cluster, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                rollout_exc = exc
                rollout = Rollout(
                    task_id=task.task_id,
                    family=task.family,
                    seat_id=seat_id,
                    output="",
                    status="infra_error",
                    error=f"unexpected_rollout_exception:{type(exc).__name__}:{exc}",
                )
            rollouts_map[key] = rollout

        if rollout_exc is not None:
            grade = Grade(
                task_id=task.task_id,
                family=task.family,
                seat_id=seat_id,
                score=None,
                status="infra_error",
                details={
                    "error": f"unexpected_rollout_exception:{type(rollout_exc).__name__}",
                    "message": str(rollout_exc)[:500],
                },
            )
        else:
            try:
                grade = await adapter.grade(task, rollout, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                grade = Grade(
                    task_id=task.task_id,
                    family=task.family,
                    seat_id=seat_id,
                    score=None,
                    status="infra_error",
                    details={
                        "error": f"unexpected_grade_exception:{type(exc).__name__}",
                        "message": str(exc)[:500],
                    },
                )
        grades_map[key] = grade

        task_idle_s = sp.effective_idle(self.clock.now)
        if task_idle_s > sp.max_observed_idle_s:
            sp.max_observed_idle_s = task_idle_s
        sp.last_progress_at = self.clock.now
        sp.infra_pause_intervals.clear()
        if grade.status == "infra_error":
            sp.infra_error_tasks += 1
            self._telemetry_infra_drops[task.family] = (
                self._telemetry_infra_drops.get(task.family, 0) + 1
            )
        else:
            sp.completed_tasks += 1

        if self._telemetry_active():
            try:
                rec = telemetry_schema.RolloutRecord(
                    epoch_id=self._epoch_id_str(epoch_id),
                    seat_id=seat_id,
                    miner_hotkey=sp.hotkey,
                    task_id=task.task_id,
                    family=task.family,
                    sample_idx=0,
                    prompt_hash=telemetry_schema.sha256_bytes(task.prompt.encode("utf-8")),
                    output=rollout.output,
                    passed=bool(grade.status == "ok" and (grade.score or 0.0) >= 0.5),
                    score=round(float(grade.score or 0.0), 6),
                    stdout="",
                    stderr=rollout.error or "",
                    tokens_generated=int(rollout.tokens_used),
                    latency_s=round(float(rollout.latency_s), 6),
                    error_kind=(
                        str(grade.details.get("error") or grade.status)
                        if grade.status != "ok"
                        else None
                    ),
                    created_at=self._sim_ts_iso(),
                )
                self._safe_emit(self.telemetry_emitter.on_rollout, rec)
            except Exception:
                pass

    async def _run_seat(
        self,
        epoch_id: int,
        bundle: SyntheticLoRABundle,
        tasks: Sequence[TaskSpec],
        rollouts_map: dict[str, Rollout],
        grades_map: dict[str, Grade],
        sp: SeatProgress,
        *,
        crash_trigger_event: asyncio.Event | None = None,
        crash_after_count: int = 0,
    ) -> None:
        if sp.status != "running":
            return

        seat_deadline = sp.started_at + self.config.seat_minutes * 60.0
        stall_limit_s = self.config.stall_minutes * 60.0
        work_queue: deque[TaskSpec] = deque(
            t for t in tasks if f"{bundle.bundle_id}::{t.task_id}" not in grades_map
        )

        if not work_queue:
            sp.status = "finished"
            sp.finished_at = self.clock.now
            return

        num_workers = min(max(1, self.config.max_concurrent_tasks_per_seat), len(work_queue))

        def _cancel_outcome() -> str:
            if crash_trigger_event is not None and crash_trigger_event.is_set():
                return "recovered"
            return "trimmed"

        async def _worker() -> None:
            while work_queue:
                if crash_trigger_event is not None and crash_trigger_event.is_set():
                    return
                t = work_queue.popleft()
                await self._run_one_task(
                    epoch_id,
                    bundle.bundle_id,
                    t,
                    rollouts_map,
                    grades_map,
                    sp,
                    cancel_outcome_fn=_cancel_outcome,
                )
                if (
                    crash_trigger_event is not None
                    and not crash_trigger_event.is_set()
                    and len(grades_map) >= crash_after_count
                ):
                    crash_trigger_event.set()
                    return

        pending_tasks = [asyncio.create_task(_worker()) for _ in range(num_workers)]

        worker_gather = asyncio.gather(*pending_tasks, return_exceptions=True)
        crash_waiter = (
            asyncio.create_task(crash_trigger_event.wait())
            if crash_trigger_event is not None
            else None
        )
        try:
            while not worker_gather.done():
                # Check if simulated crash fired
                if crash_trigger_event is not None and crash_trigger_event.is_set():
                    for pt in pending_tasks:
                        if not pt.done():
                            pt.cancel()
                    await worker_gather
                    return

                now = self.clock.now
                if now >= seat_deadline - 1e-9:
                    sp.status = "timed_out"
                    sp.finished_at = now
                    sp.reason = f"exceeded_{self.config.seat_minutes}m_seat_timeout"
                    for pt in pending_tasks:
                        if not pt.done():
                            pt.cancel()
                    await worker_gather
                    return

                effective_idle_s = sp.effective_idle(now)
                if effective_idle_s >= stall_limit_s - 1e-9:
                    sp.status = "stalled"
                    sp.finished_at = now
                    sp.reason = f"no_progress_for_{self.config.stall_minutes}m"
                    for pt in pending_tasks:
                        if not pt.done():
                            pt.cancel()
                    await worker_gather
                    return

                # Wait for worker_gather, crash_waiter, or next exact boundary step
                rem_seat = max(0.01, seat_deadline - now)
                rem_stall = max(0.01, stall_limit_s - effective_idle_s)
                step = min(60.0, rem_seat, rem_stall)
                timer = asyncio.create_task(self.clock.sleep(step))
                wait_set: set[asyncio.Future[Any]] = {worker_gather, timer}
                if crash_waiter is not None and not crash_waiter.done():
                    wait_set.add(crash_waiter)
                try:
                    await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not timer.done():
                        timer.cancel()
                        try:
                            await timer
                        except asyncio.CancelledError:
                            pass

            if crash_trigger_event is not None and crash_trigger_event.is_set():
                await worker_gather
                return
            results = await worker_gather
            for res in results:
                if isinstance(res, BaseException) and not isinstance(res, asyncio.CancelledError):
                    raise res
            # Enforce exact inclusive boundary even if worker woke at the exact same tick as deadline
            now = self.clock.now
            if now >= seat_deadline - 1e-9:
                sp.status = "timed_out"
                sp.finished_at = now
                sp.reason = f"exceeded_{self.config.seat_minutes}m_seat_timeout"
                return
            if sp.max_observed_idle_s >= stall_limit_s - 1e-9:
                sp.status = "stalled"
                sp.finished_at = now
                sp.reason = f"no_progress_for_{self.config.stall_minutes}m"
                return
            sp.status = "finished"
            sp.finished_at = now
        except asyncio.CancelledError:
            for pt in pending_tasks:
                if not pt.done():
                    pt.cancel()
            await worker_gather
            raise
        finally:
            if crash_waiter is not None and not crash_waiter.done():
                crash_waiter.cancel()
                try:
                    await crash_waiter
                except asyncio.CancelledError:
                    pass

    async def _execute_epoch(
        self,
        *,
        epoch_id: int,
        opened_at: float,
        seat_bundles: Sequence[SyntheticLoRABundle],
        epoch_tasks: Sequence[TaskSpec],
        seat_progress: dict[str, SeatProgress],
        rollouts_map: dict[str, Rollout],
        grades_map: dict[str, Grade],
        resumed: bool,
        allow_crash_injection: bool,
    ) -> EpochResult:
        # Load seats onto 2x 8xB300 cluster (1/M LoRA sharding)
        self.cluster.load_epoch_seats(seat_bundles)

        if self._telemetry_active():
            try:
                now_iso = self._sim_ts_iso()
                opened_iso = self._sim_ts_iso(opened_at)
                self._emit_telemetry_startup_if_needed(now_iso)
                global_pool, eval_pool = self._build_task_pools(epoch_tasks, now_iso)
                self._safe_emit(self.telemetry_emitter.on_task_pool, "global", global_pool)
                self._safe_emit(self.telemetry_emitter.on_task_pool, "eval", eval_pool)
                active_tasks_open = self._build_active_tasks_feed(
                    epoch_id, epoch_tasks, seat_bundles, grades_map, now_iso, finalized=False
                )
                ep_status_open = telemetry_schema.EpochStatusFeed(
                    epoch_id=self._epoch_id_str(epoch_id),
                    phase="evaluating",
                    opened_at=opened_iso,
                    updated_at=now_iso,
                    active_seats=len(seat_bundles),
                    completed_tasks=active_tasks_open.completed_tasks,
                    total_tasks=len(epoch_tasks),
                    infra_error_drops=sum(self._telemetry_infra_drops.values()),
                )
                net_status_open = self._build_network_status(epoch_id, "evaluating", now_iso)
                self._safe_emit(
                    self.telemetry_emitter.on_epoch_open,
                    ep_status_open,
                    active_tasks_open,
                    net_status_open,
                )
                self._safe_emit(
                    self.telemetry_emitter.on_heartbeat, self._build_machines_feed(now_iso)
                )
                self._safe_emit(
                    self.telemetry_emitter.on_queue,
                    self._build_queue_and_training_feed(len(seat_bundles), now_iso),
                )
            except Exception:
                pass

        # Decide whether to inject a mid-epoch orchestrator crash
        crash_fid: str | None = None
        if (
            allow_crash_injection
            and self.checkpoint_dir is not None
            and self.fault_injector is not None
            and len(seat_bundles) > 0
            and len(epoch_tasks) > 0
        ):
            crash_fid = self.fault_injector.maybe_inject("orchestrator_crash")
        crash_event = asyncio.Event() if crash_fid is not None else None
        total_pairs = len(seat_bundles) * len(epoch_tasks)
        crash_after = max(1, total_pairs // 3)

        def _epoch_cancel_outcome() -> str:
            if crash_event is not None and crash_event.is_set():
                return "recovered"
            return "trimmed"

        def _cluster_infra_wait(sid: str, wait_s: float) -> None:
            sp = seat_progress.get(sid)
            if sp is not None and wait_s > 0.0:
                now_t = self.clock.now
                sp.infra_pause_intervals.append((now_t, now_t + float(wait_s)))

        self.cluster.cancel_outcome = _epoch_cancel_outcome
        self.cluster.on_infra_wait = _cluster_infra_wait
        if hasattr(self.fleet, "cancel_outcome"):
            self.fleet.cancel_outcome = _epoch_cancel_outcome
        self.judge_pool.cancel_outcome = _epoch_cancel_outcome

        seat_coros = [
            self._run_seat(
                epoch_id,
                b,
                epoch_tasks,
                rollouts_map,
                grades_map,
                seat_progress[b.bundle_id],
                crash_trigger_event=crash_event,
                crash_after_count=crash_after,
            )
            for b in seat_bundles
        ]
        try:
            if seat_coros:
                await asyncio.gather(*seat_coros)
        except asyncio.CancelledError:
            # SIGTERM / external cancellation: persist durable mid-epoch checkpoint before exiting
            self._save_checkpoint(
                epoch_id=epoch_id,
                phase="EVAL_PROGRESS",
                opened_at=opened_at,
                tasks=epoch_tasks,
                seat_progress=seat_progress,
                rollouts_map=rollouts_map,
                grades_map=grades_map,
            )
            raise
        finally:
            self.cluster.cancel_outcome = None
            self.cluster.on_infra_wait = None
            if hasattr(self.fleet, "cancel_outcome"):
                self.fleet.cancel_outcome = None
            self.judge_pool.cancel_outcome = None

        if crash_event is not None and crash_event.is_set():
            # Save durable mid-epoch checkpoint before simulating crash!
            self._save_checkpoint(
                epoch_id=epoch_id,
                phase="EVAL_PROGRESS",
                opened_at=opened_at,
                tasks=epoch_tasks,
                seat_progress=seat_progress,
                rollouts_map=rollouts_map,
                grades_map=grades_map,
            )
            raise OrchestratorCrashError(
                f"simulated_orchestrator_crash_epoch_{epoch_id}",
                fault_id=crash_fid,
            )
        if crash_fid is not None and self.fault_injector is not None:
            # Crash was rolled but all seats finished before reaching crash_after
            self.fault_injector.resolve(crash_fid, "recovered")

        self._save_checkpoint(
            epoch_id=epoch_id,
            phase="GRADED",
            opened_at=opened_at,
            tasks=epoch_tasks,
            seat_progress=seat_progress,
            rollouts_map=rollouts_map,
            grades_map=grades_map,
        )

        # Determine eligible vs trimmed seats
        eligible_seats: list[str] = []
        trimmed_seats: dict[str, str] = {}
        bundle_by_id = {b.bundle_id: b for b in seat_bundles}
        for b in seat_bundles:
            sp = seat_progress[b.bundle_id]
            if sp.status == "finished":
                eligible_seats.append(b.bundle_id)
            else:
                trimmed_seats[b.bundle_id] = sp.reason or sp.status
                # Track false disqualification if a non-stalling seat was trimmed
                if b.profile.kind != "stalling":
                    self.false_disqualifications += 1

        all_grades = list(grades_map.values())
        cohort_score = score_mixed_cohort(all_grades, eligible_seats, self.config.family_mix)

        self._save_checkpoint(
            epoch_id=epoch_id,
            phase="SCORED",
            opened_at=opened_at,
            tasks=epoch_tasks,
            seat_progress=seat_progress,
            rollouts_map=rollouts_map,
            grades_map=grades_map,
        )

        if self._telemetry_active():
            try:
                scored_iso = self._sim_ts_iso()
                live_scores = self._build_scores_feed(
                    epoch_id,
                    seat_bundles,
                    seat_progress,
                    grades_map,
                    cohort_score,
                    trimmed_seats,
                    scored_iso,
                    finalized=False,
                )
                self._safe_emit(self.telemetry_emitter.on_score, live_scores, finalized=False)
                self._safe_emit(
                    self.telemetry_emitter.on_active_tasks,
                    self._build_active_tasks_feed(
                        epoch_id, epoch_tasks, seat_bundles, grades_map, scored_iso, finalized=False
                    ),
                )
            except Exception:
                pass

        # Speculative top-2 crown handoff: prepare top 2, commit winner via sleep_reload
        ranked = cohort_score.ranked_seats() if cohort_score.has_scored_tasks else []
        speculative_top2 = [sid for sid, _ in ranked[:2]]
        crown_record: CrownRecord | None = None
        handoff_duration_s = 0.0

        if ranked:
            winner_id, winner_score = ranked[0]
            # Speculatively stage/prepare top-2 candidates (simulated parallel prep)
            await self.clock.sleep(1.5)
            self._save_checkpoint(
                epoch_id=epoch_id,
                phase="HANDOFF",
                opened_at=opened_at,
                tasks=epoch_tasks,
                seat_progress=seat_progress,
                rollouts_map=rollouts_map,
                grades_map=grades_map,
                speculative_top2=speculative_top2,
                crown_dict={
                    "epoch_id": epoch_id,
                    "bundle_id": winner_id,
                    "hotkey": bundle_by_id[winner_id].hotkey,
                    "score": winner_score,
                },
            )
            # Commit winner via sleep_reload (~21.8 s)
            handoff_duration_s = await self.cluster.sleep_reload_king(winner_id)
            winner_bundle = bundle_by_id[winner_id]
            crown_record = self.ledger.crown(
                epoch_id=epoch_id,
                bundle_id=winner_id,
                hotkey=winner_bundle.hotkey,
                score=winner_score,
            )
            if self._telemetry_active():
                try:
                    crowned_iso = self._sim_ts_iso()
                    ep_str = self._epoch_id_str(epoch_id)
                    king_id = f"king-{epoch_id:04d}-{winner_bundle.bundle_id}"
                    winner_uid = self._uid_for_hotkey(winner_bundle.hotkey)
                    batch_payload: dict[str, Any] = {
                        "king_id": king_id,
                        "epoch_id": ep_str,
                        "bundle_id": winner_bundle.bundle_id,
                        "miner_hotkey": winner_bundle.hotkey,
                        "miner_uid": winner_uid,
                        "registration_id": winner_bundle.registration_id,
                        "base_model": winner_bundle.base_model,
                        "rank": int(winner_bundle.rank),
                        "target_modules": list(winner_bundle.target_modules),
                        "composite_score": round(float(winner_score), 6),
                        "crowned_at": crowned_iso,
                    }
                    batch_sha = telemetry_schema.sha256_bytes(
                        telemetry_schema.canonical_json_bytes(batch_payload)
                    )
                    lora_filename = "adapter_model.bin"
                    lora_bytes = bytes(winner_bundle.weight_blob)
                    lora_sha = telemetry_schema.sha256_bytes(lora_bytes)
                    king_manifest = telemetry_schema.KingManifest(
                        king_id=king_id,
                        epoch_id=ep_str,
                        miner_uid=winner_uid,
                        miner_hotkey=winner_bundle.hotkey,
                        crowned_at=crowned_iso,
                        composite_score=round(float(winner_score), 6),
                        parent_base_hash=winner_bundle.base_model,
                        expected_base_hash=winner_bundle.base_model,
                        batch_sha256=batch_sha,
                        batch_key=telemetry_layout.king_batch_key(king_id),
                        lora_sha256=lora_sha,
                        lora_files=[
                            telemetry_schema.KingLoraFileRef(
                                name=lora_filename,
                                key=telemetry_layout.king_lora_file_key(king_id, lora_filename),
                                sha256=lora_sha,
                                size_bytes=len(lora_bytes),
                            )
                        ],
                        emission_epochs_remaining=self.ledger.hold_epochs,
                        status="crowned",
                    )
                    net_status_crown = self._build_network_status(epoch_id, "crowning", crowned_iso)
                    self._safe_emit(
                        self.telemetry_emitter.on_crown,
                        king_manifest,
                        batch_payload=batch_payload,
                        lora_files={lora_filename: lora_bytes},
                        network_status=net_status_crown,
                    )
                except Exception:
                    pass

        self._save_checkpoint(
            epoch_id=epoch_id,
            phase="CLOSED",
            opened_at=opened_at,
            tasks=epoch_tasks,
            seat_progress=seat_progress,
            rollouts_map=rollouts_map,
            grades_map=grades_map,
            speculative_top2=speculative_top2,
            crown_dict=(
                {
                    "epoch_id": crown_record.epoch_id,
                    "bundle_id": crown_record.bundle_id,
                    "hotkey": crown_record.hotkey,
                    "score": crown_record.score,
                }
                if crown_record is not None
                else None
            ),
        )

        if self._telemetry_active():
            try:
                closed_iso = self._sim_ts_iso()
                opened_iso = self._sim_ts_iso(opened_at)
                # Update training/eval batch counters deterministically (read-only over seat_progress)
                for b in seat_bundles:
                    sp = seat_progress[b.bundle_id]
                    self._telemetry_batches_trained += 1
                    if sp.finished_at is not None and sp.finished_at >= sp.started_at:
                        self._telemetry_train_times_s.append(round(sp.finished_at - sp.started_at, 3))
                active_tasks_closed = self._build_active_tasks_feed(
                    epoch_id, epoch_tasks, seat_bundles, grades_map, closed_iso, finalized=True
                )
                self._safe_emit(self.telemetry_emitter.on_active_tasks, active_tasks_closed)
                self._safe_emit(
                    self.telemetry_emitter.on_heartbeat, self._build_machines_feed(closed_iso)
                )
                self._safe_emit(
                    self.telemetry_emitter.on_queue,
                    self._build_queue_and_training_feed(0, closed_iso),
                )
                final_scores = self._build_scores_feed(
                    epoch_id,
                    seat_bundles,
                    seat_progress,
                    grades_map,
                    cohort_score,
                    trimmed_seats,
                    closed_iso,
                    finalized=True,
                    crowned_bundle_id=crown_record.bundle_id if crown_record is not None else None,
                )
                ep_status_closed = telemetry_schema.EpochStatusFeed(
                    epoch_id=self._epoch_id_str(epoch_id),
                    phase="closed",
                    opened_at=opened_iso,
                    updated_at=closed_iso,
                    closed_at=closed_iso,
                    active_seats=len(seat_bundles),
                    completed_tasks=active_tasks_closed.completed_tasks,
                    total_tasks=len(epoch_tasks),
                    infra_error_drops=sum(self._telemetry_infra_drops.values()),
                )
                net_status_closed = self._build_network_status(epoch_id, "closed", closed_iso)
                self._safe_emit(
                    self.telemetry_emitter.on_epoch_close,
                    ep_status_closed,
                    final_scores,
                    net_status_closed,
                )
            except Exception:
                pass

        return EpochResult(
            epoch_id=epoch_id,
            phase="CLOSED",
            opened_at=opened_at,
            closed_at=self.clock.now,
            seat_ids=[b.bundle_id for b in seat_bundles],
            eligible_seats=eligible_seats,
            trimmed_seats=trimmed_seats,
            tasks=list(epoch_tasks),
            rollouts=list(rollouts_map.values()),
            grades=all_grades,
            cohort_score=cohort_score,
            speculative_top2=speculative_top2,
            crown=crown_record,
            resumed_from_checkpoint=resumed,
            handoff_duration_s=handoff_duration_s,
        )


# Canonical alias for SN120 v2 integrated orchestrator
MockSubnetOrchestrator = EpochController
