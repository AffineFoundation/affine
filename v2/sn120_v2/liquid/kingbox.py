"""Continuous production king sampling beside the separately served generator.

Option D never edits generator argv, KV dtype, scoring jobs or its health
watch. King work is keyed by confirmed head and shared task position, travels
through the authenticated coordinator exchange and uses production rollouts
and grading. A box worker has no batch, trainer, signer or settlement path.
"""
from __future__ import annotations

import dataclasses
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .. import layout
from ..envs.math_pool import pool_for_draw
from ..errors import ConfigError, InfraError
from ..gpu.plan import install_digest
from ..gpu.solo import NEEDED_RETRIES, SoloSettings
from ..replicate import BaseOnly, NO_ROUND_LIMIT_S
from ..store import LocalStore
from ..types import EvalRequest, NULL_MODEL
from .kingworker import king_ticket
from .vgpu import liquid_engine_env, physical_env, with_memory_share
from .pooled import (PoolIdentity, PoolSample, PoolSnapshot, covered_tasks,
                     eligible_rows, merge_jsonl, sampling_params_digest)
from .runner import (LiquidSoloRunner, PodKingPool, fetch_head, liquid_parts,
                     training_gpus)
from .schema import Job

BOX_RUNNER = "king-box"


def coverage_counts(rows: Iterable[PoolSample], task_ids: Sequence[str]) -> dict[str, int]:
    counts = {task: 0 for task in task_ids}
    for row in rows:
        if row.task_id in counts:
            counts[row.task_id] = max(counts[row.task_id], row.sample_idx + 1)
    return counts


def claim_frontier(task_ids: Sequence[str], counts: Mapping[str, int],
                   claimed: set[tuple[int, int]], *, target: int = 8,
                   max_depth: int = 32, scorer_active: bool = False) -> list[tuple[int, int]]:
    """Complete positions in schedule order, then deepen all positions evenly.

    The sample index selects the production rollout seed. Priority therefore
    changes execution order only, never prompts, seeds or the evaluation
    distribution. Claims do not count as completed coverage.
    """
    if (target < 1 or max_depth < target or any(not task for task in task_ids)
            or len(set(task_ids)) != len(task_ids)):
        raise ConfigError("king-box schedule needs unique tasks and a bounded sample depth")
    if scorer_active:
        return []
    available = [(position, sample) for position, task in enumerate(task_ids)
                 for sample in range(counts[task], max_depth)
                 if (position, sample) not in claimed]
    return sorted(available, key=lambda item: (
        counts[task_ids[item[0]]] + (item in claimed), item[0], item[1]))


def scorer_period(epoch_deadline_s: int, now: int, *, budget_s: int = 13500) -> bool:
    """Conservative fallback only; durable scorer completion resumes earlier."""
    if budget_s < 1 or epoch_deadline_s % 14400 or now < 0:
        raise ConfigError("king-box scorer period needs a four-hour boundary and positive budget")
    return epoch_deadline_s <= now < epoch_deadline_s + budget_s


class BoxScorerActivity:
    """Read only the local scorer lifecycle; never its tasks or responses."""

    def __init__(self, root: Path, *, budget_s: int = 13500, clock=time.time):
        self.root, self.budget_s, self.clock = Path(root), budget_s, clock
        if budget_s < 1:
            raise ConfigError("king-box scorer budget must be positive")

    @classmethod
    def from_environment(cls):
        return cls(Path(os.environ.get("SN120_GENERATOR_ROOT", "/root/gen")))

    def __call__(self) -> bool:
        now = int(self.clock())
        period = now // 14400 * 14400
        if not scorer_period(period, now, budget_s=self.budget_s):
            return False
        from ..generator.epoch import epoch_id
        epoch = epoch_id(period - 1)
        directory = self.root / "jobs" / epoch / "out"
        if (directory / "DONE").is_file():
            return False
        stopped = directory / "progress.json"
        if stopped.is_file():
            try:
                import json
                state = json.loads(stopped.read_bytes())
                if state.get("epoch") == epoch and state.get("stage") == "stopped":
                    return False  # failed/stopped jobs resume the king early
            except (OSError, ValueError):
                pass  # an incomplete write is conservatively scorer-active
        return directory.exists()


def split_memory(generator: float = 0.55, king: float = 0.35) -> tuple[float, float]:
    """Option D planning values; qualification is required before deployment."""
    if generator + king >= 1 or not 0 < king < generator:
        raise ConfigError("king-box Option D needs separate generator and king memory budgets")
    return generator, king


class BoxPlanner:
    """Durable rows, not claims, determine coverage and subsequent deepening."""

    def __init__(self, task_ids: Sequence[str], rows: Iterable[PoolSample] = (), *,
                 target: int = 8, max_depth: int = 32):
        self.task_ids = tuple(task_ids)
        self.target, self.max_depth = target, max_depth
        self.rows: dict[tuple[int, int], PoolSample] = {}
        self.claimed: set[tuple[int, int]] = set()
        self.lock = threading.Lock()
        self.scorer_active = False
        positions = {task: index for index, task in enumerate(self.task_ids)}
        for row in rows:
            if row.task_id in positions:
                key = positions[row.task_id], row.sample_idx
                if key in self.rows and self.rows[key] != row:
                    raise ConfigError("king-box durable rows disagree at one task position")
                self.rows[key] = row
        self.counts = coverage_counts(self.rows.values(), self.task_ids)
        if any(self.counts[task] > self.max_depth for task in self.task_ids):
            raise ConfigError("king-box durable depth exceeds the bounded sample schedule")

    def observe(self, rows: Iterable[PoolSample]) -> None:
        """Coverage follows trusted pooled evidence; local claims do not advance it."""
        with self.lock:
            self.counts = coverage_counts((*self.rows.values(), *rows), self.task_ids)

    def frontier(self, rows: Iterable[PoolSample]) -> int:
        rows = tuple(rows)
        if not rows:
            return len(self.task_ids)
        return max((index + 1 for index, task in enumerate(self.task_ids)
                    if any(row.task_id == task for row in rows)), default=0)

    def set_scorer_active(self, active: bool) -> None:
        with self.lock:
            self.scorer_active = active

    def claims(self, limit: int) -> list[tuple[int, int]]:
        with self.lock:
            if self.scorer_active or limit < 1:
                return []
            chosen = claim_frontier(self.task_ids, self.counts, self.claimed,
                                    target=self.target, max_depth=self.max_depth)[:limit]
            self.claimed.update(chosen)
            return chosen

    def release(self, claims: Iterable[tuple[int, int]]) -> None:
        with self.lock:
            self.claimed.difference_update(claims)

    def publish(self, row: PoolSample, position: int) -> None:
        if position < 0 or position >= len(self.task_ids) or self.task_ids[position] != row.task_id:
            raise InfraError("king-box result is outside its shared task position")
        key = position, row.sample_idx
        with self.lock:
            if key in self.rows and self.rows[key] != row:
                raise InfraError("king-box result disagrees with its durable first measurement")
            if key not in self.rows:
                self.rows[key] = row
                self.counts[row.task_id] += 1
            self.claimed.discard(key)

    def covered(self, *, min_pods: int = 2) -> set[str]:
        """One physical box is one pod, however many sampler processes it has."""
        return covered_tasks(self.rows.values(), target=self.target, min_pods=min_pods)


def box_job(job: Job) -> Job:
    """One explicit physical-box identity; no fake second-pod confirmation."""
    if job.execution_role != "king" or job.king_mode != "box" or not job.task_schedule or len(job.task_schedule) > 4000:
        raise ConfigError("king-box job needs a bounded shared schedule")
    if not job.king_task_ids:
        job = dataclasses.replace(job, king_task_ids=job.task_schedule)
    return dataclasses.replace(job, runner_id=BOX_RUNNER)


def king_server_argv(argv: Sequence[str]) -> list[str]:
    """Option D is fp8 on the box only; generator/challenger argv is untouched."""
    args = list(argv)
    for flag, value in (("--dtype", "fp8"),):
        if flag not in args:
            raise ConfigError(f"king serving needs the production {flag} argument")
        args[args.index(flag) + 1] = value
    for flag, value in (("--kv-cache-dtype", "fp8"),):
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args.extend((flag, value))
    return [*with_memory_share(args, 0.90), "--no-enable-prefix-caching", "--scheduling-policy=priority"]


def king_server_env(env: Mapping[str, str]) -> dict[str, str]:
    """Restore physical GPU selection and share node-wide compilation caches."""
    return liquid_engine_env(physical_env(env))


def install_king_serving(evaluator, *, port: int) -> None:
    """Select isolated engine resources before any vLLM process starts."""
    if port < 1 or port > 65535:
        raise ConfigError("king-box serving needs a valid separate first port")
    from .vgpu import serve_settings
    # serve_settings is the common dataclass/namespace adapter; physical=0
    # preserves the explicitly selected separate king-box first port.
    evaluator.settings = serve_settings(evaluator.settings, 0, port_stride=port - evaluator.settings.first_port)
    original_spawn = evaluator.spawn
    def spawn(argv, env, log):
        return original_spawn(king_server_argv(argv), king_server_env(env), log)
    evaluator.spawn = spawn


def sample_box_job(job: Job, work: Path, exchange: Callable, *, built=None,
                   scorer_active: Callable[[], bool] = lambda: False,
                   max_claims: int | None = None, max_depth: int | None = None,
                   journal_work: Path | None = None,
                   poll_s: float = 0.1, sleep: Callable[[float], None] = time.sleep) -> PoolSnapshot:
    """Stream individual exact production rollouts for one confirmed crown.

    Scorer activity reduces the in-flight cap to zero: submitted requests are
    drained, not abandoned, and no new request is admitted until it completes.
    The supervisor restarts this finite process at the next crown boundary.
    """
    job = box_job(job)
    work.mkdir(parents=True, exist_ok=True)
    contract, draw, ticket = king_ticket(job)
    ticket = dataclasses.replace(ticket, expires_at=int(ticket.issued_at + job.king_execution_lease_s))
    fetch_head(job, work)
    identity = PoolIdentity(contract.head.version_id, sampling_params_digest(contract.params),
                            job.vllm_version, install_digest(), contract.head.base_hash)
    journal_work = work if journal_work is None else Path(journal_work)
    journal_work.mkdir(parents=True, exist_ok=True)
    pool = PodKingPool(job, journal_work, identity, exchange=exchange)
    recovered = merge_jsonl((journal_work / "king_pool" / identity.head_hash).glob("*.jsonl"), identity)
    if any(row.pod_id != job.pod_id or row.runner_id != job.runner_id or row.source != "local"
           for row in recovered):
        raise ConfigError("king-box recovery contains another producer's measurements")
    pool.append(recovered)
    if built is None:
        resident = BaseOnly(LocalStore(work / "store"), work)
        resident.merged = False
        resident.tree(layout.public_base_prefix(contract.head.base_hash), contract.head.base_hash)
        built = liquid_parts(work, vgpu=job.vgpu, pool=pool_for_draw(draw.task_ids),
                             train_devices=training_gpus(job), job=job, job_draw=draw)
        built = dataclasses.replace(built, resident=resident)
    built.evaluator._liquid_pool_store = pool
    if os.environ.get("SN120_KING_BOX_PORT") is not None:
        install_king_serving(built.evaluator, port=int(os.environ["SN120_KING_BOX_PORT"]))
    built.evaluator._liquid_priorities = tuple(range(len(draw.task_ids)))
    runner = LiquidSoloRunner(built.trainer, built.evaluator, lambda: 0, install_digest(),
                              settings=SoloSettings(prewarm=False, steal_block_tasks=1))
    runner._liquid_job, runner._liquid_bank, runner._liquid_pool = job, None, pool
    runner.job = job
    try:
        runner._start_http_round()
        clients = built.evaluator.clients_for(ticket.params)
        built.evaluator._solo_clients = clients
        snapshot = pool.refresh()
        pooled = tuple(row for row in eligible_rows(snapshot.rows, identity) if row.source == "local")
        planner = BoxPlanner(draw.task_ids, recovered, target=job.king_samples_per_task,
                             max_depth=job.king_max_depth if max_depth is None else max_depth)
        planner.observe(pooled)
        request = EvalRequest(ticket.round_id, ticket.head, (), draw.task_ids, draw.round_seed,
                              0, ticket.params, 0, 0)
        url = built.evaluator._serve_one(ticket.head, ticket.params, 0, 0)
        written = []
        futures: dict[Future, tuple[str, int, int]] = {}
        tries = {}
        claims = 0
        last_refresh = 0.0
        with ThreadPoolExecutor(clients) as executor:
            while True:
                active = scorer_active()
                planner.set_scorer_active(active)
                capacity = 0 if active else clients - len(futures)
                if max_claims is not None:
                    capacity = min(capacity, max_claims - claims)
                for position, sample in planner.claims(capacity):
                    key = (NULL_MODEL, sample, position)
                    future = executor.submit(built.evaluator._rollout, request, url, key, written)
                    futures[future] = key
                    claims += 1
                if not futures:
                    if max_claims is not None and claims >= max_claims:
                        break
                    if not active and not planner.claims(1):
                        break  # every bounded production sample is durable
                    sleep(poll_s)
                    continue
                done, _ = wait(tuple(futures), timeout=poll_s, return_when=FIRST_COMPLETED)
                jobs, replies = [], []
                for future in done:
                    key = futures.pop(future)
                    try:
                        reply = future.result()
                    except Exception:
                        # Keep the failure visible to the supervisor, but make
                        # a later retry of this finite process claim it again.
                        planner.release([(key[2], key[1])])
                        raise
                    if reply is None:
                        if tries.get(key, 0) >= NEEDED_RETRIES:
                            raise InfraError("king-box rollout exhausted production retry budget")
                        tries[key] = tries.get(key, 0) + 1
                        future = executor.submit(built.evaluator._rollout, request, url, key, written)
                        futures[future] = key
                        continue
                    jobs.append(key)
                    replies.append(reply)
                for key, code in built.evaluator._grade(request.task_ids, jobs, replies, request).items():
                    _, sample, position = key
                    row = pool.row(draw.task_ids[position], sample, code,
                                   pool.tokens.get(key, 0), weights_sha256=identity.weights_sha256)
                    pool.append([row])
                    planner.publish(row, position)
                if jobs or time.monotonic() - last_refresh >= poll_s:
                    snapshot = pool.refresh()
                    planner.observe(row for row in eligible_rows(snapshot.rows, identity)
                                    if row.source == "local")
                    last_refresh = time.monotonic()
    finally:
        close_one = getattr(built.evaluator, "close_one", None)
        if close_one is not None:
            close_one(0)
        runner._close_resources()
        cleanup = getattr(built.evaluator, "cleanup_merged", None)
        if cleanup is not None:
            cleanup(ticket.round_id)
    return pool.refresh()
