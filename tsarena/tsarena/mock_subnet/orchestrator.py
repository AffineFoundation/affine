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
from .chaos import FaultInjector
from .clock import SimClock
from .cluster import MockEvalCluster
from .generator import TaskGeneratorService
from .submissions import CrownRecord, KingLedger, MockChainQueue, SyntheticLoRABundle

CHECKPOINT_SCHEMA_VERSION = 1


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

        self.checkpoints_written: int = 0
        self.resumes_completed: int = 0
        self.false_disqualifications: int = 0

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
        if key in rollouts_map:
            rollout = rollouts_map[key]
        else:
            rollout = await adapter.rollout(task, self.cluster, ctx)
            rollouts_map[key] = rollout

        grade = await adapter.grade(task, rollout, ctx)
        grades_map[key] = grade

        task_idle_s = sp.effective_idle(self.clock.now)
        if task_idle_s > sp.max_observed_idle_s:
            sp.max_observed_idle_s = task_idle_s
        sp.last_progress_at = self.clock.now
        sp.infra_pause_intervals.clear()
        if grade.status == "infra_error":
            sp.infra_error_tasks += 1
        else:
            sp.completed_tasks += 1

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
