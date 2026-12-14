"""One batch on one untrusted physical GPU, using prod's training and scoring.

``python -m sn120_v2.liquid.runner run --job job.json --work DIR``

The pod has no signer. Its digest record is untrusted until the control host
checks it against the dispatched job. Full-n ``judging.decide`` is the win rule.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .. import judging, layout
from ..admission import Invalid, LazyPool, check_batch, pool_grader
from ..canonical import digest, is_sha256, sha256_hex
from ..envs.math_grader import GradePool
from ..catalog_view import LiveCatalog
from ..errors import ConfigError, InfraError
from ..gpu.fold_input import FoldInputs
from ..gpu.plan import code_digest, install_digest
from ..gpu.procs import Child
from ..gpu.solo import SoloRunner, SoloScheduler, SoloWorker
from ..irt import draw_from_snapshot
from ..params import GENESIS_BASE_HASH, GENESIS_MODEL_REPO, GENESIS_MODEL_REVISION, GenesisSpec, Params
from ..replicate import GRADE_TIMEOUT_S, GRADE_WORKERS, NO_ROUND_LIMIT_S, BaseOnly, Contract, fetch, head_tokens, local_params, parts
from ..store import LocalStore
from ..types import CAP, FAIL, NULL_MODEL, OUTCOME_CODES, TIMED_OUT, Entry, FrozenBatch, HeadManifest, LoRAArtifact, Registration, RoundTicket
from ..anchors import gate_draw, gate_outcomes
from .decide import PrefixDecision, look_fractions, no_early_stop, prefix_decision
from .schema import Job, ResultRecord, write_result


def contract_head(job: Job) -> str:
    return contract_for(job).head.version_id
from .vgpu import VGpuEvaluator, gpu_name, physical_env, physical_gpu
from .pooled import (PoolIdentity, PoolSample, PoolSnapshot, append_rows, covered_tasks, dedupe_samples, eligible_rows,
                     pooled_score_tasks, read_snapshot, reorder_draw, row_key, sampling_params_digest)

RECORD = "record.json"
TRACE = "runner-traceback.log"
TRAIN_CAPACITY_REASON = "training_capacity: one-GPU training exhausted the production budget"


def preserve_traceback(work: Path) -> Path:
    """Write code-location diagnostics outside the lease's disposable directory."""
    destination = work.parent / f"{work.name}-{TRACE}"
    destination.write_text(traceback.format_exc(), encoding="utf-8")
    return destination


def shared_cache(job: Job) -> tuple[Path, Path] | tuple[None, None]:
    """Content-addressed shared or explicitly staged head locations."""
    shared = os.environ.get("SN120_LIQUID_SHARED", "")
    if job.head_links_path:
        return (Path(job.head_links_path) / "base", Path(job.head_links_path) / "master")
    if not shared:
        return None, None
    contract = contract_for(job)
    return (Path(shared) / "cache" / contract.head.base_hash,
            Path(shared) / "cache" / contract.head.base_fp32_master_digest)


def fetch_head(job: Job, work: Path):
    source, master = shared_cache(job)
    return fetch(contract_for(job), work, source_dir=source, master_dir=master)


def file_pool_exchange(work: Path, timeout_s: float = 300.0):
    """Poll coordinator-written snapshots while the foreground pod runs."""
    sequence = 0

    def exchange(rows):
        nonlocal sequence
        request = work / f"pool-request-{sequence}.json"
        request.write_bytes(json.dumps([row.to_dict() for row in rows], sort_keys=True,
                                        allow_nan=False).encode() + b"\n")
        deadline = time.monotonic() + timeout_s
        response = work / f"king-pool-response-{sequence}.json"
        digest_path = response.with_suffix(response.suffix + ".sha256")
        while time.monotonic() < deadline:
            if response.is_file() and digest_path.is_file():
                raw = response.read_bytes()
                if sha256_hex(raw) != digest_path.read_text().strip():
                    raise InfraError("coordinator king pool response digest mismatch")
                sequence += 1
                return raw
            time.sleep(0.1)
        raise InfraError("timed out waiting for the coordinator king pool")

    return exchange


def contract_for(job: Job) -> Contract:
    return Contract(job.contract, Params.from_public_dict(job.contract["params"]), HeadManifest.from_dict(job.contract["head"]))


def draw_for_job(job: Job, params: Params):
    draw = draw_from_snapshot(job.snapshot, job.round_seed, job.task_stop or params.n_tasks)
    if job.task_stop:
        draw = dataclasses.replace(draw, task_ids=draw.task_ids[job.task_start:job.task_stop],
                                   weights=draw.weights[job.task_start:job.task_stop])
    return draw


def read_king_bank(path: str, job: Job, draw, null_samples: int | None = None) -> tuple[str, ...]:
    """Accept only complete, valid prod codes for the exact pinned head/draw."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or data.get("schema") != "sn120-liquid-king-bank-v1":
        raise ConfigError("not a liquid king outcome bank")
    if data.get("head_version_id") != contract_head(job) or data.get("draw_digest") != digest(draw.to_dict()):
        raise ConfigError("king bank is for another head or draw")
    outcomes = tuple(data.get("null_outcomes") or ())
    if null_samples is not None and len(outcomes) != null_samples:
        raise ConfigError("king bank sample count differs from the dispatched king sampling contract")
    if not outcomes or any(len(text) != len(draw.task_ids) or any(code not in OUTCOME_CODES for code in text) for text in outcomes):
        raise ConfigError("king bank outcomes do not cover the exact draw with prod outcome codes")
    return outcomes


class LazyKingBank:
    """Resolve a complete bank on the first king claim, after training overlaps."""

    def __init__(self, path: str | Path, job: Job, draw, null_samples: int | None, *,
                 timeout_s: float = 3 * 3600, poll_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.path, self.job, self.draw, self.null_samples = Path(path), job, draw, null_samples
        self.timeout_s, self.poll_s, self.clock, self.sleep = timeout_s, poll_s, clock, sleep
        self.outcomes: tuple[str, ...] | None = None
        self.deadline: float | None = None

    def __call__(self) -> tuple[str, ...]:
        if self.outcomes is not None:
            return self.outcomes
        if self.deadline is None:
            self.deadline = self.clock() + self.timeout_s
        while not self.path.is_file():
            if self.clock() >= self.deadline:
                raise InfraError("timed out waiting for the lazy liquid king bank")
            self.sleep(self.poll_s)
        self.outcomes = read_king_bank(str(self.path), self.job, self.draw, self.null_samples)
        return self.outcomes


def king_bank(job: Job, draw, outcomes) -> dict:
    return {"schema": "sn120-liquid-king-bank-v1", "head_version_id": contract_head(job),
            "draw_digest": digest(draw.to_dict()), "null_outcomes": list(outcomes)}


def training_gpus(job: Job) -> tuple[int, ...]:
    """The immutable job, not ambient visibility, grants retry capacity."""
    if job.training_gpus == 1:
        # A capacity worker may retain visibility of its second card for this
        # child; an ordinary one-GPU lease still uses only its assigned card.
        return (physical_gpu(),)
    raw = os.environ.get("SN120_LIQUID_TRAINING_GPUS", "")
    try:
        devices = tuple(int(value) for value in raw.split(","))
    except ValueError:
        devices = ()
    if len(devices) != job.training_gpus or len(set(devices)) != len(devices) or any(device < 0 for device in devices):
        raise ConfigError("a multi-GPU retry needs its explicitly launched physical training devices")
    return devices


def liquid_parts(work: Path, *, vgpu, pool, fold_input=None, grades=None, train_spawn=Child, serve=None,
                 train_devices: Sequence[int] | None = None, job=None, job_draw=None):
    """Prod parts with liquid-only physical-device and port isolation."""
    def spawn(argv, env, log):
        return train_spawn(argv, physical_env(env, devices=train_devices), log)
    built = parts(work, gpus=vgpu.slots, pool=pool, fold_input=fold_input, grades=grades,
                  train_spawn=spawn, serve=serve)
    old = built.evaluator
    evaluator = PooledVGpuEvaluator(store=old.store, config=old.config, pool=old.pool, grader=old.grader,
                              spawn=old.spawn, http=old.http, settings=old.settings, sleep=old.sleep,
                              room=old.room, fold_input=old.fold_input, vgpu=vgpu)
    evaluator.resident = built.resident
    evaluator._liquid_job = job
    if job is not None and job_draw is not None:
        evaluator._liquid_priorities = [job.task_schedule.index(task) if job.task_schedule else index
                                        for index, task in enumerate(job_draw.task_ids)]
    return dataclasses.replace(built, evaluator=evaluator)


class LiquidSoloScheduler(SoloScheduler):
    """Same ordered outcomes and claims, with only the look rule overridden."""

    def __init__(self, *args, job: Job, bank: tuple[str, ...] | None = None,
                 progress_path: Path | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.job, self.bank = job, bank
        self.progress_path = progress_path
        self.stop_decision: PrefixDecision | None = None
        self.look_points = tuple(round(t * self.n) for t in look_fractions(self.n, self.params))

    @property
    def challenger_frontier(self) -> int:
        """Longest actual challenger prefix; local king rows never advance it."""
        return max((len(text) for values in self.scored.values() for text in values), default=0)

    def result(self, model: str, sample: int, pos: int, text: str) -> None:
        super().result(model, sample, pos, text)
        if model == NULL_MODEL or self.progress_path is None:
            return
        path = self.progress_path
        temporary = path.with_suffix(".tmp")
        temporary.write_text(str(self.challenger_frontier) + "\n", encoding="ascii")
        os.replace(temporary, path)

    def steal(self, gpu: int, owner: str, bound: str = ""):
        claim = super().steal(gpu, owner, bound)
        if claim is not None and claim[0] == NULL_MODEL and self.bank is not None:
            # A bank claim is fulfilled synchronously and never returned to a
            # worker: no king HTTP rollout is generated in bank mode.
            _, start, stop = claim
            for sample, text in enumerate(self.bank() if callable(self.bank) else self.bank):
                for index in range(start, stop):
                    super().result(NULL_MODEL, sample, index, text[index])
            return self.steal(gpu, owner, bound)
        return claim

    def judge(self, pos: int, look: int) -> None:
        if no_early_stop():
            return  # Epoch mode: early looks never stop; the horizon rule is unchanged.
        if self.job.decision.preset == "prod":
            return super().judge(pos, look)
        with self.changed:
            if pos not in self.alive:
                return
            # Include every eval_chunk_tasks prefix, even when prod has no look
            # at that exact size (e.g. 1500 of 2000 with looks .25/.5/1).
            for stop in self.look_points[:-1]:
                if (pos, stop) in self.judged:
                    continue
                if any(len(text) < stop for text in self.null) or any(len(text) < stop for text in self.scored[pos]):
                    continue
                self.judged.add((pos, stop))
                exact = tuple(text[:stop] for text in self.scored[pos])
                score = judging.score_entry(self.draw.weights, self.null, exact, self.params)
                decision = prefix_decision(score, self.params, self.n, self.job.decision)
                if decision.status != "drop":
                    # Efficacy never bypasses full-n prod judging.
                    continue
                self.stop_decision = decision
                self.alive.remove(pos)
                self.dropped[pos] = look
                self.scored[pos][:] = [text[:stop] for text in self.scored[pos]]
                self.fail(InfraError("liquid futility stop"))
                return


    def _drain(self, model: str, sample: int) -> None:
        super()._drain(model, sample)
        # Prod invokes only its configured early looks. Liquid additionally
        # evaluates each complete eval_chunk_tasks prefix without changing
        # prod's claims, ordering, grading or outcome representation.
        for pos in list(self.alive):
            looks = range(len(self.params.look_sizes(self.n)) - 1) if self.job.decision.preset == "prod" else range(len(self.look_points))
            for look in looks:
                self.judge(pos, look)


class PooledSoloScheduler(LiquidSoloScheduler):
    """Use a verified shared king snapshot only after a complete chunk.

    Prod never sees pooled outcomes: the full-n decision is made by the liquid
    runner after the sealed box result. Missing snapshots leave local-only
    pooled scoring valid, rather than disabling the experiment.
    """
    def __init__(self, *args, pool_store=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool_store = pool_store
        self.pool_score = None
        self.pool_snapshot_sha256 = ""
        self.pool_metadata: dict = {}
        self.pool_n_king: tuple[int, ...] = ()
        self.pool_excluded: tuple[str, ...] = ()
        self.pool_rerun = False

    def steal(self, gpu: int, owner: str, bound: str = ""):
        if self.pool_store is None or self.job.king_mode not in ("pooled", "box", "kingbox"):
            return super().steal(gpu, owner, bound)
        # One king task per claim keeps peer coverage useful immediately.
        # Candidate claims always retain production's own-first priority.
        with self.changed:
            own_pos = next((pos for pos in self.alive if self.trained[pos].lora_hash == owner), None)
            own_incomplete = own_pos is not None and any(len(text) < self.n for text in self.scored[own_pos])
            if owner == NULL_MODEL and self.job.king_mode in ("box", "kingbox"):
                # The null engine exists only in non-merged serving. It must
                # neither claim a king nor hold the lock needed by judge().
                self.remaining[NULL_MODEL] = self.n
                if any((pos, self.n) not in self.judged for pos in self.alive):
                    self.lock.release()
                    try:
                        self.pool_store.refresh()
                    finally:
                        self.lock.acquire()
                return None
            if bound != NULL_MODEL and self.params.eval_merged:
                if owner != NULL_MODEL and self.training_done and own_incomplete:
                    claim = super().steal(gpu, owner, bound)
                    if claim is None or claim[0] != NULL_MODEL:
                        return claim
                    # Never make a candidate-bound server switch to null before
                    # its own challenger rollouts have all returned.
                    self.remaining[NULL_MODEL] = claim[1]
                    self.changed.wait(self.runner.settings.poll_s)
                    return None
                if owner == NULL_MODEL:
                    self.changed.wait(self.runner.settings.poll_s)
                    return None
            if self.job.king_mode in ("box", "kingbox"):
                # The candidate-bound engine must not switch to a king model.
                self.remaining[NULL_MODEL] = self.n
                claim = super().steal(gpu, owner, bound)
                if claim is not None and claim[0] == NULL_MODEL:
                    raise InfraError("box challenger received a local king claim")
                return claim
            effective_bound = NULL_MODEL if bound != NULL_MODEL and not own_incomplete else bound
            while True:
                claim = super().steal(gpu, owner, effective_bound)
                if claim is None or claim[0] != NULL_MODEL:
                    return claim
                _, start, stop = claim
                covered = self.pool_store.covered()
                # Skip covered tasks without publishing synthetic outcomes;
                # unsampled positions stay absent from local KL/cap evidence.
                next_start = next((index for index in range(start, stop)
                                   if self.draw.task_ids[index] not in covered
                                   and self.pool_store.local_sample_count(self.draw.task_ids[index]) < self.null_samples), None)
                if next_start is None:
                    self.remaining[NULL_MODEL] = stop
                    if getattr(self.job, "execution_role", "gate") == "challenger":
                        # Network king jobs are the sole local producers. Never
                        # fall back to a second engine beside this challenger.
                        if any((pos, self.n) not in self.judged for pos in self.alive):
                            self.changed.wait(self.runner.settings.poll_s)
                            continue
                    if self.training_done:
                        return None
                    self.changed.wait(self.runner.settings.poll_s)
                    continue
                self.remaining[NULL_MODEL] = next_start + 1
                return NULL_MODEL, next_start, next_start + 1

    def finish(self):
        with self.lock:
            if self.job.king_mode in ("pooled", "box", "kingbox"):
                if self.failure is not None:
                    raise self.failure
                if self.cut:
                    raise InfraError("pooled scoring reached the time limit before complete king coverage")
                for values in self.scored.values():
                    if any(len(text) != self.n for text in values):
                        raise InfraError("pooled challenger did not complete the full draw")
                # Local nulls were not necessarily sampled. Pooled rows below
                # replace this reference; do not invent KL/cap measurements.
                null = tuple("" for _ in range(self.null_samples))
                scored = {pos: [text[:self.n] for text in values] for pos, values in self.scored.items()}
                return null, scored, self.dropped, False
        return super().finish()

    def judge(self, pos: int, look: int) -> None:
        if self.job.king_mode == "bank":
            return LiquidSoloScheduler.judge(self, pos, look)
        if self.pool_store is None:
            return
        stop = self.look_points[look]
        with self.changed:
            if pos not in self.alive or (pos, stop) in self.judged:
                return
            if any(len(text) < stop for text in self.scored[pos]):
                return
            if self.job.king_mode not in ("pooled", "box", "kingbox") and any(len(text) < stop for text in self.null):
                return
            self.judged.add((pos, stop))
        snapshot = self.pool_store.refresh()
        local_rows = [] if self.job.king_mode in ("box", "kingbox") else [
            row for row in getattr(self.pool_store, "rows", {}).values()
            if row.runner_id == self.job.runner_id and row.source == "local"]
        king = self.pool_store.eligible(PoolSnapshot(snapshot.head_hash,
                                                     (*snapshot.rows, *local_rows),
                                                     snapshot.metadata, snapshot.excluded_pods))
        local = [row for row in king if row.runner_id == self.job.runner_id and row.source == "local"]
        if self.job.pod_id in snapshot.excluded_pods:
            self.pool_rerun = True
            if self.job.king_mode in ("box", "kingbox"):
                raise InfraError("box challenger needs an independent rerun after king-pod exclusion")
            king = local
        gated = gate_draw(self.draw)
        prefix = dataclasses.replace(gated, task_ids=gated.task_ids[:stop], weights=gated.weights[:stop])
        scored = gate_outcomes(self.draw, tuple(text[:stop] for text in self.scored[pos]))
        scored = tuple(text.replace(CAP, FAIL) for text in scored)
        rates = judging.pass_rates(scored, stop)
        king_by_task = {row.task_id for row in king}
        self.pool_score = pooled_score_tasks(prefix.task_ids, rates, king,
                                             z_crown=self.job.confirmation_z_bar or self.params.crown_bar,
                                             estimator=self.job.king_pool_estimator,
                                             challenger_samples=len(scored), task_weights=prefix.weights)
        self.pool_snapshot_sha256 = self.pool_store.sha256
        self.pool_metadata = dict(snapshot.metadata)
        self.pool_n_king = self.pool_score.n_king
        self.pool_excluded = snapshot.excluded_pods
        if stop == self.n:
            # Local-only scoring needs this seat's own complete samples, never
            # a fabricated K/two-pod requirement. Network mode uses the shared
            # K/two-pod pool. Missing samples remain claimable until deadline.
            if not self.pool_rerun:
                target, min_pods = (self.job.king_pool_target, self.job.king_pool_min_pods) if self.job.king_mode in ("pooled", "box", "kingbox") else (self.null_samples, 1)
                min_pods = 1 if self.job.king_mode == "kingbox" else min_pods
                covered = covered_tasks(king, target=target, min_pods=min_pods)
                if any(task not in covered for task in prefix.task_ids):
                    with self.changed:
                        self.judged.discard((pos, stop))
                        self.remaining[NULL_MODEL] = 0
                        self.next_result[NULL_MODEL, 0] = 0
                        self.changed.notify_all()
                    return
            # A complete local-only prefix still reaches the normal futility
            # rule. Only incomplete final coverage waits for another claim.
            if stop == self.n:
                return
        # A pooled drop needs a complete king for every gated task in this
        # prefix. Missing samples wait for another chunk, not a zero-task look.
        if self.pool_score.n == len(prefix.task_ids) and all(task in king_by_task for task in prefix.task_ids):
            score = type("PooledPrefix", (), {"n_tasks": stop, "z": self.pool_score.z,
                                              "delta": self.pool_score.delta, "se": self.pool_score.se})()
            decision = prefix_decision(score, self.params, self.n, self.job.decision)
            if decision.status == "drop":
                with self.changed:
                    if pos not in self.alive:
                        return
                    self.stop_decision = decision
                    self.alive.remove(pos)
                    self.dropped[pos] = look
                    self.scored[pos][:] = [text[:stop] for text in self.scored[pos]]
                self.fail(InfraError("liquid pooled futility stop"))


class PooledSoloWorker(SoloWorker):
    """Append measurement-only rows before releasing each outcome to a look."""
    def run(self, **callbacks):
        scheduler = self.scheduler
        store = getattr(scheduler, "pool_store", None) or getattr(self.evaluator, "_liquid_pool_store", None)
        if store is None:
            return super().run(**callbacks)
        original_result = callbacks["result"]
        original_rollout = self.evaluator._rollout
        def rollout(request, url, job, written):
            before = len(written)
            model, sample, index = job
            measured = (model, store.pool_sample(sample), index) if model == NULL_MODEL else job
            reply = original_rollout(request, url, measured, written)
            # The HTTP request uses the globally allocated seed, while local
            # scheduler/result keys keep this seat's paired sample numbering.
            if model == NULL_MODEL and reply is not None:
                store.note_rollout(job, written[-1][0] if len(written) > before else 0)
            return reply
        self.evaluator._rollout = rollout
        def result(model, sample, index, code):
            if code in ("P", "F", "C"):
                if model != NULL_MODEL and scheduler.job.serve_mode != "merged":
                    original_result(model, sample, index, code)
                    return  # LoRA evidence cannot be admitted to a merged-head pool
                if model == NULL_MODEL and scheduler.job.king_mode == "box":
                    raise InfraError("box challenger must not publish local king measurements")
                store.append([store.row(self.ticket.draw.task_ids[index], store.pool_sample(sample), code,
                                    store.tokens.get((model, sample, index), 0), model=model,
                                    weights_sha256=store.weights_for(model))])
                if model == NULL_MODEL and scheduler.job.king_mode in ("pooled", "box", "kingbox"):
                    store.covered()
            original_result(model, sample, index, code)
        callbacks["result"] = result
        try:
            return super().run(**callbacks)
        finally:
            self.evaluator._rollout = original_rollout


class PooledVGpuEvaluator(VGpuEvaluator):
    def _rollout(self, request, url, job, written):
        before = len(written)
        reply = super()._rollout(request, url, job, written)
        store = getattr(self, "_liquid_pool_store", None)
        if store is not None and reply is not None:
            store.note_rollout(job, written[-1][0] if len(written) > before else 0)
        return reply

    def solo_worker(self, ticket, trained, deadline, gpu):
        if getattr(self, "_liquid_pool_store", None) is not None or getattr(
                getattr(self, "_liquid_job", None), "execution_role", "gate") == "king":
            return PooledSoloWorker(self, ticket, trained, deadline, gpu)
        return super().solo_worker(ticket, trained, deadline, gpu)


class PodKingPool:
    """Pod-local append store plus optional interactive trusted-host exchange."""
    def __init__(self, job: Job, work: Path, identity: PoolIdentity, *, exchange=None):
        self.job, self.work, self.identity, self.exchange = job, work, identity, exchange
        self.stripe = int.from_bytes(sha256_hex(job.runner_id.encode()).encode()[:8], "big") if job.king_mode == "pooled" else None
        self.gpu_name = gpu_name()
        self.rows: dict[tuple, PoolSample] = {}
        self.tokens: dict[tuple, int] = {}
        self.merged_hashes: dict[str, str] = {}
        self.pending: set[tuple] = set()
        self._refresh_lock = threading.Lock()
        self.snapshot = PoolSnapshot(identity.head_hash, ())
        self.sha256 = ""
        if job.king_pool_path:
            self.snapshot = read_snapshot(Path(job.king_pool_path), job.king_pool_sha256)
            self.sha256 = job.king_pool_sha256

    def pool_sample(self, sample: int) -> int:
        """Map a local paired sample to its disjoint global king seed."""
        if not 0 <= sample < self.job.king_samples_per_task:
            raise InfraError("liquid king sample is outside its allocated local range")
        return self.job.king_sample_start + sample

    def note_rollout(self, job, tokens: int):
        self.tokens[job] = tokens

    def row(self, task_id: str, sample: int, code: str, token_count: int, *, model: str = NULL_MODEL,
            weights_sha256: str = "") -> PoolSample:
        return PoolSample(task_id, sample, float(code == "P"), token_count, code == "C",
                          self.identity.head_hash, self.identity.sampling_params_digest,
                          self.identity.vllm_version, self.identity.image_digest,
                          self.job.pod_id or "local-pod", self.job.runner_id,
                          weights_sha256 or self.identity.weights_sha256, self.job.serve_mode,
                          "local" if model == NULL_MODEL else "crown", gpu_name=self.gpu_name)

    def weights_for(self, model: str) -> str:
        return self.identity.weights_sha256 if model == NULL_MODEL else self.merged_hashes.get(model, "")

    def append(self, rows):
        fresh = []
        for row in rows:
            key = (row.task_id, row.sample_idx, row.source)
            if key in self.rows:
                if self.rows[key] != row:
                    raise InfraError("a liquid king pool outcome disagrees with its first result")
                continue
            self.rows[key] = row
            fresh.append(row)
            if row.source == "local":
                self.pending.add(key)
        if fresh:
            append_rows(self.work, self.identity.head_hash, self.job.runner_id, fresh)

    def refresh(self) -> PoolSnapshot:
        # Null workers may refresh outside the scheduler lock. Serialize their
        # exchange and atomic snapshot replacement without blocking append().
        with self._refresh_lock:
            if self.exchange is not None:
                pending = tuple(row for key, row in self.rows.items() if key in self.pending and row.source == "local")
                response = self.exchange(pending)
                raw = response if isinstance(response, bytes) else canonical_pool_bytes(response)
                destination = self.work / "king-pool-snapshot.json"
                temporary = destination.with_suffix(".tmp")
                temporary.write_bytes(raw)
                temporary.replace(destination)
                self.snapshot = read_snapshot(destination, sha256_hex(raw))
                self.sha256 = sha256_hex(raw)
                self.pending.difference_update((row.task_id, row.sample_idx, row.source) for row in pending)
            return self.snapshot

    def covered(self) -> set[str]:
        rows = self.eligible(self.refresh())
        covered = covered_tasks(rows, target=self.job.king_pool_target, min_pods=self.job.king_pool_min_pods)
        if self.stripe is None:
            return covered
        return {task for index, task in enumerate(self.job.task_schedule)
                if task in covered and index % 8 != self.stripe % 8}

    def local_sample_count(self, task_id: str) -> int:
        return sum(row.task_id == task_id and row.source == "local" and row.runner_id == self.job.runner_id
                   for row in self.rows.values())

    def eligible(self, snapshot: PoolSnapshot):
        # Combine the local replay and coordinator snapshot by global seed.
        combined = dedupe_samples((*self.rows.values(), *snapshot.rows))
        if self.job.pod_id in snapshot.excluded_pods:
            combined = tuple(row for row in combined
                             if row.pod_id == (self.job.pod_id or "local-pod") and row.source == "local")
        return eligible_rows(combined, self.identity)


def canonical_pool_bytes(snapshot) -> bytes:
    from ..canonical import canonical_json
    return canonical_json(snapshot.to_dict() if hasattr(snapshot, "to_dict") else snapshot) + b"\n"


class BankSoloWorker(SoloWorker):
    """Banked kings need only the trained slot; idle slots do no HTTP work."""
    def run(self, **callbacks):
        if self.gpu == self.scheduler.job.vgpu.train_slot:
            return super().run(**callbacks)


class LiquidSoloRunner(SoloRunner):
    """Prod SoloRunner with liquid's scheduler and optional king bank."""
    def _start_http_round(self):
        if self.job.king_mode == "bank":
            self.settings = dataclasses.replace(self.settings, prewarm=False)
        super()._start_http_round()

    def run(self, ticket):
        self.ticket, self.job = ticket, self._liquid_job
        if getattr(self.job, "execution_role", "gate") == "king":
            # An empty dummy entry is required by production's RoundTicket, but
            # must never become a training job. Ordinary challengers retain the
            # full SoloRunner lifecycle and the production training budget.
            return self._run_king(ticket)
        if self.job.king_mode in ("pooled", "box", "kingbox", "bank"):
            # Challenger-only execution tuning. The claim is the whole scheduled
            # prefix, while ordered result draining keeps exact-prefix looks.
            # King jobs retain their one-task claims and configured engine argv.
            block = len(self.draw.task_ids) if getattr(self.job, "execution_role", "gate") == "challenger" else 1
            self.settings = dataclasses.replace(self.settings, prewarm=False, steal_block_tasks=block)
        return super().run(ticket)

    def _run_king(self, ticket):
        """Production null serving/rollout/grading, without a trainee or a look."""
        self._start_http_round()
        self.evaluator._solo_clients = self.evaluator.clients_for(ticket.params)
        scheduler = LiquidSoloScheduler(self, ticket, ticket.expires_at, job=self.job, bank=None)
        self.evaluator._solo_scheduler = scheduler
        # The measurement-only round is its own complete reference draw;
        # without a trainee, production's unused-null cancellation must not
        # discard this deliberately required null work.
        scheduler.confirmation_needed = True
        # This is not a trainee finishing early: the worker uses this state to
        # apply its full in-flight budget and to reap its server on exit.
        scheduler.training_finished()
        worker = PooledSoloWorker(self.evaluator, ticket, scheduler.trained, ticket.expires_at, 0)
        worker.run(steal=scheduler.steal, result=scheduler.result, judge=scheduler.judge,
                   alive=lambda: bool(scheduler.alive), deadline=ticket.expires_at)
        outcomes, _, _, stopped = scheduler.finish()
        if stopped or any(len(text) != len(ticket.draw.task_ids) for text in outcomes):
            raise InfraError("dedicated king did not complete its assigned draw")
        expected_rows = len(ticket.draw.task_ids) * ticket.params.null_samples
        if len(self._liquid_pool.rows) != expected_rows:
            raise InfraError("dedicated king did not measure every assigned task")

    def _solo_run_round(self, ticket):
        # This standalone pod process owns the solo lifecycle. Production
        # modules are restored before returning; no prod source is modified.
        from ..gpu import solo
        previous_scheduler, previous_worker = solo.SoloScheduler, self.evaluator.solo_worker
        previous_merged = getattr(self.evaluator, "build_merged", None)
        pool_store = getattr(self, "_liquid_pool", None)
        if pool_store is not None:
            self.evaluator._liquid_pool_store = pool_store
            def build_merged(round_id, head, lora, params, gpu):
                tested = previous_merged(round_id, head, lora, params, gpu)
                if not is_sha256(tested.base_hash):
                    raise InfraError("prod merge returned an invalid tested weights hash")
                pool_store.merged_hashes[lora.lora_hash] = tested.base_hash
                return tested
            self.evaluator.build_merged = build_merged
        scheduler_class = PooledSoloScheduler if pool_store is not None else LiquidSoloScheduler
        def make_scheduler(owner, ticket, deadline):
            arguments = {"pool_store": pool_store} if pool_store is not None else {}
            arguments["progress_path"] = getattr(self, "_liquid_progress", None)
            return scheduler_class(owner, ticket, deadline, job=self.job, bank=self._liquid_bank, **arguments)
        solo.SoloScheduler = make_scheduler
        if self.job.king_mode == "bank":
            self.evaluator.solo_worker = lambda ticket, trained, deadline, gpu: BankSoloWorker(
                self.evaluator, ticket, trained, deadline, gpu)
        try:
            return super()._solo_run_round(ticket)
        finally:
            solo.SoloScheduler = previous_scheduler
            self.evaluator.solo_worker = previous_worker
            self.evaluator.build_merged = previous_merged


class LiquidRunner:
    def __init__(self, job: Job, work: Path, *, built=None, clock: Callable[[], float] = time.time, pool_exchange=None, pod_id: str = ""):
        self.job, self.work, self.clock = job, work.resolve(), clock
        self.gpu_name = gpu_name()
        self.contract = contract_for(job)
        self.params = self.contract.params
        self.smoke_overrides = dict(job.smoke_overrides)
        if "n_tasks" in self.smoke_overrides:
            # Smoke-only: shorten the draw before construction, never the prod default.
            self.params = dataclasses.replace(self.params, n_tasks=self.smoke_overrides["n_tasks"],
                                              eval_chunk_tasks=min(self.params.eval_chunk_tasks,
                                                                   self.smoke_overrides["n_tasks"]),
                                              min_scored_tasks=min(self.params.min_scored_tasks,
                                                                  self.smoke_overrides["n_tasks"]))
        self.draw = draw_for_job(job, self.params)
        if self.job.decision.preset == "pooled":
            self.draw = reorder_draw(self.draw, self.job.task_schedule)
            image = install_digest()
            evidence = Contract(self.job.evidence_contract, self.params, HeadManifest.from_dict(
                self.job.evidence_contract["head"])) if self.job.evidence_contract else self.contract
            identity = PoolIdentity(evidence.head.version_id, sampling_params_digest(self.params),
                                    self.job.vllm_version, image, evidence.head.base_hash)
            self.pool = PodKingPool(job, self.work, identity, exchange=pool_exchange)
            if self.job.king_mode == "kingbox":
                from .kingstream import KingBoxExchange
                evidence = self.job.evidence_contract or self.job.contract
                evidence_job = dataclasses.replace(self.job, contract=evidence)
                evidence_draw = draw_for_job(evidence_job, self.params)
                self.pool = PodKingPool(self.job, self.work, identity, exchange=KingBoxExchange(
                    self.job.king_bank_path, identity, evidence_draw))
            self.built = built
        else:
            self.pool = None
            self.built = built
        self.ticket = None

    def prepare(self):
        self.raw = Path(self.job.batch_path).read_bytes()
        if sha256_hex(self.raw) != self.job.batch_sha256:
            raise ConfigError("batch bytes do not match job batch_sha256")
        image, code = install_digest(), code_digest()
        # The ticket describes two logical serving slots, not two physical
        # training cards. All training jobs run on slot 0; slot 1 serves king.
        self.local, self.notes = local_params(self.params, image, code, self.job.training_gpus, round_clock=False)
        self.local = dataclasses.replace(self.local, train_time_budget_s=self.params.train_time_budget_s)
        if getattr(self, "smoke_overrides", None):
            self.local = dataclasses.replace(
                self.local,
                train_time_budget_s=self.smoke_overrides.get("train_time_budget_s", self.local.train_time_budget_s))
            self.notes.append({"what": "smoke-overrides",
                               "text": "Explicit public-batch smoke overrides: " + ", ".join(
                                   f"{name}={value}" for name, value in sorted(self.smoke_overrides.items()))})
        self.notes.append({"what": "liquid-round-clock",
                           "text": "Evaluation has no round limit on one B300; the prod training budget is unchanged."})
        if self.job.king_mode == "own1":
            self.local = dataclasses.replace(self.local, null_samples_per_task=1)
        if self.job.serve_mode == "lora":
            self.local = dataclasses.replace(self.local, eval_merged=False)
        if self.built is None:
            resident = BaseOnly(LocalStore(self.work / "store"), self.work)
            resident.merged = self.local.eval_merged
            base = resident.tree(layout.public_base_prefix(self.contract.head.base_hash), self.contract.head.base_hash)
            if self.local.eval_merged:
                resident.tree(layout.public_master_prefix(self.contract.head.base_fp32_master_digest), self.contract.head.base_fp32_master_digest)
            fold = None
            if self.local.eval_merged:
                genesis = GenesisSpec(GENESIS_MODEL_REPO, GENESIS_MODEL_REVISION, GENESIS_BASE_HASH,
                                      self.contract.head.base_fp32_master_digest, "liquid-replication")
                fold = FoldInputs(self.work, genesis)
            self.built = liquid_parts(self.work, vgpu=self.job.vgpu, pool=LiveCatalog(allow_retired=True), fold_input=fold,
                                      train_devices=training_gpus(self.job), job=self.job, job_draw=self.draw)
            self.built.evaluator.visible_gpus = list(training_gpus(self.job))
        else:
            base = self.contract.head.base_hash  # injected fake parts need no tokenizer
        self.params = dataclasses.replace(self.params, n_tasks=len(self.draw.task_ids),
                                          eval_chunk_tasks=min(self.params.eval_chunk_tasks, len(self.draw.task_ids)),
                                          min_scored_tasks=min(self.params.min_scored_tasks, len(self.draw.task_ids)))
        tokens = head_tokens(base) if isinstance(base, Path) else None
        admission = LazyPool(lambda: GradePool(workers=GRADE_WORKERS, timeout_s=GRADE_TIMEOUT_S))
        try:
            self.batch = check_batch(self.raw, self.job.hotkey, self.params, tokens=tokens,
                                     grader=pool_grader(self.built.evaluator.pool, admission,
                                                        chunk=GRADE_WORKERS))
        finally:
            admission.close()
        key = layout.frozen_batch("liquid", self.job.hotkey)
        self.built.store.put(key, self.raw)
        frozen = FrozenBatch(self.job.hotkey, self.batch.sha256, key, self.batch.format, self.batch.n_prompts,
                             self.batch.n_rollouts, dict(self.batch.train), self.batch.stage_recipes(self.local.recipe))
        seat = Entry(0, Registration(self.job.uid, self.job.hotkey, self.job.registration_block), frozen)
        if "train_steps" in getattr(self, "smoke_overrides", {}):
            # Smoke-only trainer recipe override, still executed by prod Trainer.
            self.local = dataclasses.replace(self.local, recipe=dataclasses.replace(
                self.local.recipe, steps=self.smoke_overrides["train_steps"]))
        now = int(self.clock())
        self.ticket = RoundTicket("liquid", self.job.runner_id, "liquid-pod", self.contract.head, self.local,
                                  self.draw, (seat,), now, now + self.local.lease_timeout_s)
        return image, code

    def run(self):
        if getattr(self.job, "execution_role", "gate") == "king":
            from .kingworker import run_king_job
            return run_king_job(self.job, self.work, self.pool_exchange)
        started = time.monotonic()
        image, code = self.prepare()
        if self.pool is not None and self.job.king_mode == "pooled":
            # A box consumer has no producer rows to recover. Its trusted
            # snapshot exchange remains live even with an empty pending set.
            from .pooled import merge_jsonl
            recovered = merge_jsonl((self.work / "king_pool" / self.pool.identity.head_hash).glob("*.jsonl"),
                                    self.pool.identity)
            if any(row.runner_id != self.job.runner_id or row.pod_id != (self.job.pod_id or "local-pod")
                   or row.source != "local" for row in recovered):
                raise ConfigError("local pooled king recovery contains a foreign runner")
            self.pool.append(recovered)
        runner = LiquidSoloRunner(self.built.trainer, self.built.evaluator, self.clock, image)
        runner._liquid_job = self.job
        runner._liquid_progress = self.work / "challenger-frontier.json"
        runner._liquid_bank = LazyKingBank(self.job.king_bank_path, self.job, self.draw,
                                           self.local.null_samples_per_task) if self.job.king_mode == "bank" else None
        runner._liquid_pool = self.pool
        if self.pool is not None:
            self.built.evaluator._liquid_pool_store = self.pool
        # A subclass-local factory hook is installed in LiquidSoloRunner.
        try:
            result = runner.run(self.ticket)
            if any(entry.status == TIMED_OUT for entry in result.entries):
                # A solo liquid attempt has fewer training devices than the eight-
                # GPU production round. This is capacity infrastructure, not the
                # miner's charged production TIMED_OUT outcome.
                raise InfraError(TRAIN_CAPACITY_REASON)
        except InfraError:
            scheduler = getattr(self.built.evaluator, "_solo_scheduler", None)
            if not isinstance(scheduler, LiquidSoloScheduler) or scheduler.stop_decision is None:
                raise
            return self.early_drop_record(scheduler.stop_decision, code, image)
        record = self.record_from_box(result, code, image)
        return dataclasses.replace(record, wall_s=time.monotonic() - started,
                                   gpu_hours=(time.monotonic() - started) / 3600,
                                   phase_wall_s=phase_timings(self.work), gpu_name=self.gpu_name,
                                   smoke_overrides=self.smoke_overrides)


    def _pool_record_fields(self, mine) -> dict:
        scheduler = getattr(self.built.evaluator, "_solo_scheduler", None)
        if not isinstance(scheduler, PooledSoloScheduler):
            return {"merged_weights_sha256": mine.tested_base_hash}
        score = scheduler.pool_score
        return {"king_pool_sha256": scheduler.pool_snapshot_sha256,
                "challenger_frontier": getattr(scheduler, "challenger_frontier", 0),
                "king_pool_n_king": scheduler.pool_n_king,
                "king_pool_excluded_pods": scheduler.pool_excluded,
                "king_pool_metadata": scheduler.pool_metadata,
                "king_pool_rerun": scheduler.pool_rerun,
                "king_pool_identity": dataclasses.asdict(scheduler.pool_store.identity),
                "king_pool_estimator": self.job.king_pool_estimator,
                "king_pool_cluster_se": score.cluster_se if score else 0.0,
                "king_pool_cluster_z": score.cluster_z if score else 0.0,
                "king_pool_bernoulli_se": score.se if score else 0.0,
                "king_pool_bernoulli_z": (score.delta / score.se if score and score.se > 0 else 0.0),
                "merged_weights_sha256": mine.tested_base_hash}

    def early_drop_record(self, decision: PrefixDecision, code, image):
        record = ResultRecord("sn120-liquid-result-v1", self.job.runner_id, self.job.batch_sha256, self.job.hotkey,
                            self.job.uid, self.job.registration_block, self.contract.head.version_id, self.params.params_hash,
                            self.job.round_seed, self.job.block_hash, digest(self.draw.to_dict()), "no_decision",
                            "liquid futility; not a full-draw prod loss", z=decision.z, delta=decision.delta, se=decision.se,
                            n=decision.n, stopped_at_look=decision.n, stop_reason=decision.reason,
                            code_digest=code, install_digest=image, king_mode=self.job.king_mode, serve_mode=self.job.serve_mode,
                            smoke_overrides=self.smoke_overrides)
        scheduler = getattr(self.built.evaluator, "_solo_scheduler", None)
        if isinstance(scheduler, PooledSoloScheduler):
            score = scheduler.pool_score
            record = dataclasses.replace(record, king_pool_sha256=scheduler.pool_snapshot_sha256,
                                         king_pool_n_king=scheduler.pool_n_king,
                                         king_pool_excluded_pods=scheduler.pool_excluded,
                                         king_pool_metadata=scheduler.pool_metadata,
                                         king_pool_rerun=scheduler.pool_rerun,
                                         king_pool_identity=dataclasses.asdict(scheduler.pool_store.identity),
                                         king_pool_estimator=self.job.king_pool_estimator,
                                         king_pool_cluster_se=score.cluster_se if score else 0.0,
                                         king_pool_cluster_z=score.cluster_z if score else 0.0,
                                         king_pool_bernoulli_se=score.se if score else 0.0,
                                         king_pool_bernoulli_z=score.delta / score.se if score and score.se > 0 else 0.0,
                                         null_outcomes=tuple(text[:decision.n] for text in scheduler.null),
                                         challenger_outcomes=tuple(text[:decision.n] for text in scheduler.scored[0]),
                                         challenger_frontier=getattr(scheduler, "challenger_frontier", 0))
        return record

    def record_from_box(self, result, code, image):
        decision = judging.decide([(self.ticket, result)])
        row, mine = decision.entries[0], result.entries[0]
        score = row.score
        scheduler = getattr(self.built.evaluator, "_solo_scheduler", None)
        if self.job.king_mode in ("pooled", "box", "kingbox"):
            # Pooled rows replace its reference; never manufacture null outcomes.
            result = dataclasses.replace(result, null_outcomes=())
        pooled = isinstance(scheduler, PooledSoloScheduler) and scheduler.pool_score is not None
        if pooled and mine.status == "scored":
            score = scheduler.pool_score
        status = "win" if row.status == "winner" else "lost" if row.status in ("lost", "null_update") else "no_decision"
        reason = row.reason or decision.reason
        if (pooled and mine.status == "scored" and row.status in ("winner", "lost")
                and row.score is not None and status != "no_decision"):
            if score.n != len(gate_draw(self.draw).task_ids):
                raise InfraError("pooled final crown requires king evidence on every gated task")
            status = "win" if score.crowned else "lost"
            reason = "pooled full-draw z crown" if score.crowned else "pooled full-draw z did not crown"
            if scheduler.pool_rerun:
                status, reason = "no_decision", "own king pool excluded: challenger needs an independent rerun"
        gate = {"enabled": self.ticket.params.kl_floor_on}
        gate.update({name: value for name in ("kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens")
                     if (value := getattr(mine, name, None)) is not None})
        cap = {}
        if row.score:
            if pooled:
                # Pool rows are the measured reference when local nulls were
                # skipped; use their cap indicator rather than a zero-null rate.
                snapshot = scheduler.pool_store.refresh()
                eligible = scheduler.pool_store.eligible(snapshot)
                king_caps = sum(row.capped for row in eligible)
                cap = {"passed": judging.cap_hit_ok(
                           judging.code_count(mine.outcomes, CAP, row.score.n_tasks), king_caps,
                           row.score.n_tasks * len(mine.outcomes), self.ticket.params, len(eligible)),
                       "rate": row.score.cap_rate,
                       "null_rate": king_caps / len(eligible) if eligible else 0.0}
            else:
                cap = {"passed": judging.cap_hit_ok(judging.code_count(mine.outcomes, CAP, row.score.n_tasks),
                                                   judging.code_count(result.null_outcomes, CAP, row.score.n_tasks),
                                                   row.score.n_tasks * len(mine.outcomes), self.ticket.params,
                                                   row.score.n_tasks * len(result.null_outcomes)),
                       "rate": row.score.cap_rate, "null_rate": row.score.null_cap_rate}
        if pooled and not cap.get("passed", True):
            status, reason = "no_decision", "prod cap gate rejected pooled crown"
        return ResultRecord("sn120-liquid-result-v1", self.job.runner_id, self.job.batch_sha256, self.job.hotkey, self.job.uid,
                            self.job.registration_block, self.contract.head.version_id, self.params.params_hash, self.job.round_seed,
                            self.job.block_hash, digest(self.draw.to_dict()), status, reason,
                            score.z if score else 0, score.delta if score else 0, score.se if score else 0, score.n if pooled else (score.n_tasks if score else 0),
                            score.pass_rate if not pooled and score else 0, score.null_pass_rate if not pooled and score else 0,
                            stopped_at_look=row.eliminated_at_look, stop_reason=reason if status == "no_decision" else "",
                            kl_gate=gate, cap_hit=cap, lora_hash=row.lora_hash,
                            lora_artifact=mine.lora.to_dict() if mine.lora else {},
                            train_report=mine.lora.report.to_dict() if mine.lora else {}, code_digest=code, install_digest=image,
                            local_param_notes=self.notes,
                            king_mode=self.job.king_mode, serve_mode=self.job.serve_mode,
                            king_bank_digest=sha256_hex(Path(self.job.king_bank_path).read_bytes()) if self.job.king_bank_path else "",
                            null_outcomes=result.null_outcomes if self.job.king_mode != "bank" else (),
                            challenger_outcomes=mine.outcomes, **self._pool_record_fields(mine))


def phase_timings(work: Path) -> dict[str, float]:
    """Read only prod's phase metadata, never rollout or batch contents."""
    result: dict[str, float] = {}
    path = work / "logs" / "phases.jsonl"
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            phase, wall = row["phase"], float(row["wall_s"])
        except (ValueError, TypeError, KeyError):
            continue
        if phase == "train":
            result["train"] = wall
        elif phase.startswith("eval"):
            result["eval"] = result.get("eval", 0.0) + wall
            result["setup"] = result.get("setup", 0.0) + float(row.get("serve_s", 0.0))
    return result


def retain_lora_artifact(work: Path, artifact: LoRAArtifact) -> Path:
    """Move exactly the scored adapter into a small AV-fetchable directory.

    The source identity comes from the record, never from an arbitrary pending
    directory. Hash both sides of the move so a partial or altered file cannot
    masquerade as the exact candidate that won.
    """
    from ..canonical import file_sha256
    source = (work / "store" / artifact.prefix).resolve()
    if not source.is_relative_to((work / "store").resolve()) or not source.is_dir():
        raise InfraError("liquid scored LoRA directory is unavailable")
    required = {"adapter_config.json", "adapter_model.safetensors", "train_report.json"}
    if set(artifact.files) != required or set(artifact.sizes) != required:
        raise InfraError("liquid retained LoRA has an unexpected file set")
    # Validate every scored file before removing any old keep or moving bytes.
    for name, expected in sorted(artifact.files.items()):
        path = source / name
        if (not path.is_file() or path.is_symlink()
                or path.stat().st_size != artifact.sizes[name]
                or file_sha256(path) != expected):
            raise InfraError("liquid scored LoRA does not match its result artifact")
    destination = work / "keep" / "lora"
    shutil.rmtree(destination, ignore_errors=True)
    destination.mkdir(parents=True)
    try:
        for name, expected in sorted(artifact.files.items()):
            os.replace(source / name, destination / name)
        for name, expected in sorted(artifact.files.items()):
            path = destination / name
            if path.stat().st_size != artifact.sizes[name] or file_sha256(path) != expected:
                raise InfraError("liquid retained LoRA changed during its move")
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def cleanup(work: Path, *, keep: Path | None = None, retain_lora: bool = False) -> None:
    """Remove disposable inputs and weights, retaining only this result's LoRA."""
    for path in sorted(work.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if retain_lora and path.is_relative_to(work / "keep" / "lora"):
            continue
        if keep is not None and (path == keep or path == keep.with_suffix(".sha256")):
            continue
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.is_dir():
            with contextlib.suppress(OSError):
                path.rmdir()
    for parent in (keep.parents if keep is not None else ()):
        if parent == work:
            break
        with contextlib.suppress(OSError):
            parent.rmdir()


def failure_record(job: Job, reason: str, status: str) -> ResultRecord:
    head = str((job.contract.get("head") or {}).get("head", {}).get("version_id") or "")
    params = Params.from_public_dict(job.contract.get("params") or {})
    try:
        draw = draw_for_job(job, params)
        if job.decision.preset == "pooled":
            draw = reorder_draw(draw, job.task_schedule)
        draw = digest(draw.to_dict())
    except Exception:
        draw = ""
    return ResultRecord("sn120-liquid-result-v1", job.runner_id, job.batch_sha256, job.hotkey, job.uid, job.registration_block,
                        head, params.params_hash, job.round_seed, job.block_hash, draw, status, reason[:300])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.runner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--job", required=True)
    run.add_argument("--work", required=True)
    options = parser.parse_args(argv)
    job_path, work = Path(options.job).resolve(), Path(options.work).resolve()
    job = None
    started = time.monotonic()
    try:
        job = Job.from_json(job_path.read_bytes())
        if not job_path.is_relative_to(work):
            raise ConfigError("job.json must be inside work")
        if not Path(job.batch_path).resolve().is_relative_to(work):
            raise ConfigError("batch_path must be inside work")
        fetch_head(job, work)
        record = LiquidRunner(job, work, pool_exchange=file_pool_exchange(work) if job.decision.preset == "pooled" else None).run()
        code = 0
    except Invalid as exc:
        code = 2
        if job is None:
            print(json.dumps({"error": "invalid_job", "reason": str(exc)}))
            return code
        record = failure_record(job, str(exc), "invalid")
    except Exception as exc:
        code = 3
        if job is None:
            print(json.dumps({"error": "infra", "reason": type(exc).__name__}))
            return code
        record = failure_record(job, str(exc) if isinstance(exc, InfraError) and str(exc) == TRAIN_CAPACITY_REASON
                                else f"infrastructure: {type(exc).__name__}", "infra")
        preserve_traceback(work)
    elapsed = time.monotonic() - started
    record = dataclasses.replace(record, wall_s=elapsed, gpu_hours=elapsed / 3600, gpu_name=gpu_name())
    destination = work / RECORD
    write_result(record, destination)
    cleanup(work, keep=destination)
    print(destination.read_text(), end="")
    return code


if __name__ == "__main__":
    sys.exit(main())
