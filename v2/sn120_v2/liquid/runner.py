# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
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
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Mapping

from .. import judging, layout
from ..admission import Invalid, LazyPool, check_batch, pool_grader
from ..canonical import digest, is_sha256, sha256_hex
from ..envs.math_grader import GradePool
from ..envs.mixed_grader import build_grader
from ..envs.math_pool import pool_for_draw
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
from ..types import CAP, FAIL, NOT_RUN, NULL_MODEL, OUTCOME_CODES, SCORED, Entry, FrozenBatch, HeadManifest, Registration, RoundTicket
from ..anchors import gate_draw, gate_outcomes
from .decide import SEQ_L, SEQ_MC_FWER, SEQ_MC_M, SEQ_N_MIN, SEQ_PRESET, SEQ_SPEC, PrefixDecision, king_bank_se, look_fractions, prefix_decision, seq_decision, seq_look_points
from .schema import Job, ResultRecord, write_result


def contract_head(job: Job) -> str:
    return contract_for(job).head.version_id
from . import answer_fanout
from .vgpu import AnswerFanoutMixin, VGpuEvaluator, gpu_name, physical_env, physical_gpu, train_physical_env
from .pooled import (PoolIdentity, PoolSample, PoolSnapshot, append_rows, covered_tasks, eligible_rows,
                     pooled_score_tasks, read_snapshot, reorder_draw, row_key, sampling_params_digest)

RECORD = "record.json"
TRACE = "runner-traceback.log"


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


def read_king_bank(path: str, job: Job, draw, null_samples: int | None = None, *, truncate_deeper: bool = False) -> tuple[str, ...]:
    """Accept only complete, valid prod codes for the exact pinned head/draw.
    truncate_deeper (live seats only): a bank that was deepened (K=2 -> K=8 -> K=16) after the seat was sized keeps its first
    null_samples samples instead of failing the paid eval with 'infrastructure: ConfigError' (2026-12-13 uid 59 / 923: seats
    prepared on the K=2 bank hit the K=8 swap at first king claim). King samples are iid per sample_idx, so a prefix is a
    valid K'-sample bank; a bank with FEWER samples than the contract is still rejected."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or data.get("schema") != "sn120-liquid-king-bank-v1":
        raise ConfigError("not a liquid king outcome bank")
    if data.get("head_version_id") != contract_head(job) or data.get("draw_digest") != digest(draw.to_dict()):
        raise ConfigError("king bank is for another head or draw")
    outcomes = tuple(data.get("null_outcomes") or ())
    if truncate_deeper and null_samples is not None and len(outcomes) > null_samples:
        print(f"king bank {Path(path).name} carries K={len(outcomes)} samples per task; this seat was sized for K={null_samples}: using the first {null_samples}", file=sys.stderr, flush=True)
        outcomes = outcomes[:null_samples]
    if null_samples is not None and len(outcomes) != null_samples:
        raise ConfigError("king bank sample count differs from the dispatched king sampling contract")
    if not outcomes or any(len(text) != len(draw.task_ids) or any(code not in OUTCOME_CODES for code in text) for text in outcomes):
        raise ConfigError("king bank outcomes do not cover the exact draw with prod outcome codes")
    return outcomes


_BANK_K_RE = re.compile(r"-k(\d+)\.json$")


def bank_samples(path: str | None) -> int:
    """King samples per task of a bank: len(null_outcomes) when the file is on disk, else the '-k<K>.json' name
    suffix ('<head8>-s4000-k8.json'), else 0 (= keep the contract's null_samples). Never raises."""
    if not path:
        return 0
    try:
        if Path(path).exists():
            return len(json.loads(Path(path).read_text(encoding="utf-8")).get("null_outcomes") or ())
    except (OSError, ValueError, AttributeError):
        pass
    m = _BANK_K_RE.search(str(path))
    return int(m.group(1)) if m and int(m.group(1)) >= 1 else 0


class LazyKingBank:
    """SN120HOTFIX L (king box): the bank file is produced by the king box while the seat trains; load it at the
    first king claim (wait up to 3 h), then validate exactly as read_king_bank."""
    def __init__(self, path, job, draw, null_samples):
        self.path, self.job, self.draw, self.null_samples, self._v = path, job, draw, null_samples, None
        if not Path(self.path).exists():
            raise InfraError(f"king bank file missing at startup: {self.path} (set SN120_EPOCH_DEFER_KING=1 for deferred-king epochs)")
    def _load(self):
        import time as _t
        end = _t.time() + 3 * 3600
        while self._v is None:
            if Path(self.path).exists():
                self._v = read_king_bank(self.path, self.job, self.draw, self.null_samples, truncate_deeper=True)
                break
            if _t.time() > end:
                raise InfraError("king box bank did not arrive within 3 h")
            _t.sleep(10)
        return self._v
    def __iter__(self): return iter(self._load())
    def __len__(self): return len(self._load())
    def __getitem__(self, k): return self._load()[k]


def king_bank(job: Job, draw, outcomes) -> dict:
    return {"schema": "sn120-liquid-king-bank-v1", "head_version_id": contract_head(job),
            "draw_digest": digest(draw.to_dict()), "null_outcomes": list(outcomes)}


EPOCH_DEFER_KING_ENV = "SN120_EPOCH_DEFER_KING"
DEFERRED_KING_REASON = "epoch deferred king: full draw evaluated; the king comparison runs once at epoch close"


def epoch_defer_king(job, env: Mapping[str, str] = os.environ) -> bool:
    """Epoch concurrent execution (STAGING): SN120_EPOCH_DEFER_KING=1 means this pod never reads a king bank, issues no
    king (NULL_MODEL) claims, evaluates the challenger on every task of the draw and makes no king-based decision.

    Honoured only with SN120_SEQ_NO_EARLY_STOP=1 and king_mode "bank"; any other combination is a ConfigError at startup.
    Unset (or "0") leaves every existing path unchanged."""
    value = env.get(EPOCH_DEFER_KING_ENV, "")
    if value in ("", "0"):
        return False
    if value != "1":
        raise ConfigError(f"{EPOCH_DEFER_KING_ENV} must be 1 or unset")
    if env.get("SN120_SEQ_NO_EARLY_STOP") != "1":
        raise ConfigError(f"{EPOCH_DEFER_KING_ENV}=1 needs SN120_SEQ_NO_EARLY_STOP=1")
    if getattr(job, "king_mode", "") != "bank":
        raise ConfigError(f"{EPOCH_DEFER_KING_ENV}=1 needs king_mode bank")
    return True


def liquid_parts(work: Path, *, vgpu, pool, fold_input=None, grades=None, train_spawn=Child, serve=None):
    """Prod parts with liquid-only physical-device and port isolation."""
    def spawn(argv, env, log):
        return train_spawn(argv, train_physical_env(env), log)
    built = parts(work, gpus=vgpu.slots, pool=pool, fold_input=fold_input, grades=grades,
                  train_spawn=spawn, serve=serve)
    old = built.evaluator
    evaluator = PooledVGpuEvaluator(store=old.store, config=old.config, pool=old.pool, grader=old.grader,
                              spawn=old.spawn, http=_priority_http(old.http), settings=dataclasses.replace(old.settings, clients_per_server=2048), sleep=old.sleep,  # SN120HOTFIX M
                              room=old.room, fold_input=old.fold_input, vgpu=vgpu)
    evaluator.resident = built.resident
    return dataclasses.replace(built, evaluator=evaluator)


def seq_claim_window() -> int:
    """SEQ claim window in tasks (SN120_SEQ_CLAIM_WINDOW, default 384; <= 0 disables; else clamped to 128..4000)."""
    try:
        window = int(os.environ.get("SN120_SEQ_CLAIM_WINDOW", "384"))
    except ValueError:
        window = 384
    return 0 if window <= 0 else max(128, min(4000, window))


WINDOWED = ("windowed",)  # steal(block=False): the next claim is outside the SEQ claim window


class SeqClaimGate:
    """Per-worker SEQ claim window gate (execution order only).

    SoloWorker.run claims and delivers results on one thread, so a claim that
    blocks on the prefix could wait on its own undelivered results. The gate
    claims, atomically windowed, when the loop checks its in-flight cap; while
    the window is closed the cap is 0 and the worker goes back to delivering
    results. A worker with no live rollouts outstanding holds nothing the
    prefix waits on, so it blocks in steal instead of leaving its loop.
    """

    def __init__(self, worker):
        self.worker, self.scheduler = worker, worker.scheduler
        self.cap, self.run, self.held, self.bound, self.outstanding = worker._client_cap, worker.run, None, None, set()
        worker._client_cap, worker.run = self.client_cap, self.windowed_run

    def windowed_run(self, **callbacks):
        result = callbacks["result"]
        def deliver(model, sample, index, code):
            self.outstanding.discard((model, sample, index))
            result(model, sample, index, code)
        callbacks.update(steal=self.steal, result=deliver)
        return self.run(**callbacks)

    def client_cap(self) -> int:
        cap = self.cap()
        if self.held is None and cap > 0:
            worker = self.worker
            live = {model for model, _, _ in self.outstanding if self.scheduler.needs(model)}
            self.outstanding = {job for job in self.outstanding if job[0] in live}
            bound = (self.bound or worker.owner) if worker.params.eval_merged else ""
            claim = self.scheduler.steal(worker.gpu, worker.owner, bound, block=not self.outstanding)
            if claim is WINDOWED:
                return 0
            self.held = (claim,)
        return cap

    def steal(self, gpu: int, owner: str, bound: str = ""):
        claim = self.held[0] if self.held is not None else self.scheduler.steal(gpu, owner, bound)
        self.held = None
        if claim is not None:
            model, start, stop = claim
            self.bound = model
            samples = self.scheduler.null_samples if model == NULL_MODEL else self.scheduler.samples
            self.outstanding.update((model, sample, index) for index in range(start, stop) for sample in range(samples))
        return claim


class LiquidSoloScheduler(SoloScheduler):
    """Same ordered outcomes and claims, with only the look rule overridden."""

    def __init__(self, *args, job: Job, bank: tuple[str, ...] | None = None, defer_king: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.job, self.bank = job, bank
        # Epoch deferred king: no king work at all. NULL_MODEL is marked fully claimed so choose_claim never offers it,
        # and there is no null outcome to compare against before the epoch close.
        self.defer_king = bool(defer_king)
        if self.defer_king:
            if bank is not None:
                raise ConfigError("deferred-king scheduling must not carry a king bank")
            self.remaining[NULL_MODEL] = self.n
            self.null = []
        self._bank_fed = False
        self.stop_decision: PrefixDecision | None = None
        # SEQ-Balanced early crown: evaluation stops at this prefix and the
        # prefix is then the whole test (prod's stopped-at-limit path).
        self.seq_win: PrefixDecision | None = None
        self.seq_looks: list[dict] = []
        self.seq = job.decision.preset == SEQ_PRESET
        if self.seq:
            self.look_points = seq_look_points(self.n)
        else:
            self.look_points = tuple(round(t * self.n) for t in look_fractions(self.n, self.params))
        # SEQ claim window: a candidate claim never starts W or more tasks past its judged prefix,
        # so long-tail rollouts cannot pin the prefix while thousands of later tasks run.
        self.claim_window = seq_claim_window() if self.seq else 0

    def _claim_allowed(self, model: str, start: int) -> bool:
        if not self.claim_window or model == NULL_MODEL:
            return True
        return start < min(self.next_result[model, sample] for sample in range(self.samples)) + self.claim_window

    def _feed_bank(self) -> None:
        """Feed a bank once, without delaying SEQ looks for king claims.

        A candidate-bound merged worker otherwise never gets a null claim until
        its own full draw is claimed. Buffer the same ordered result() inputs
        and drain once per sample; judging is unchanged and lazy-load errors
        still propagate from steal() at the first claim.
        """
        if self.bank is None or self._bank_fed:
            return
        self._bank_fed = True
        for sample, text in enumerate(self.bank):
            for index in range(self.n):
                job = (NULL_MODEL, sample, index)
                previous = self.seen_results.get(job)
                if previous is not None:
                    if previous != text[index]:
                        raise InfraError("a retried rollout disagrees with its first outcome")
                    continue
                self.seen_results[job] = self.buffered[job] = text[index]
            self._drain(NULL_MODEL, sample)
        self.remaining[NULL_MODEL] = self.n
        self.changed.notify_all()

    def steal(self, gpu: int, owner: str, bound: str = "", block: bool = True):
        with self.changed:
            self._feed_bank()
            while True:
                claim = super().steal(gpu, owner, bound)
                if claim is not None and claim[0] == NULL_MODEL and self.defer_king:
                    raise InfraError("deferred-king scheduling issued a king claim")
                if claim is not None and claim[0] == NULL_MODEL and self.bank is not None:
                    # A bank claim is fulfilled synchronously and never returned to a
                    # worker: no king HTTP rollout is generated in bank mode.
                    _, start, stop = claim
                    for sample, text in enumerate(self.bank):
                        for index in range(start, stop):
                            super().result(NULL_MODEL, sample, index, text[index])
                    continue
                if claim is None or self._claim_allowed(claim[0], claim[1]):
                    return claim
                # Held since super().steal claimed it, so the rollback is exact; the next
                # super().steal re-checks failure/cut/drop/training before any further wait.
                self.remaining[claim[0]] = claim[1]
                if not block:
                    return WINDOWED
                self.changed.wait(self.runner.settings.poll_s)

    def judge(self, pos: int, look: int) -> None:
        if self.defer_king:
            return  # no king outcomes on the pod: nothing is judged before the epoch close
        if self.job.decision.preset == "prod":
            return super().judge(pos, look)
        if self.seq:
            return self._seq_judge(pos)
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


    def _seq_judge(self, pos: int) -> None:
        """SEQ-Balanced: one decision per complete 128-task prefix (final look is judged on the sealed result)."""
        if self.defer_king:
            return
        with self.changed:
            if pos not in self.alive or self.seq_win is not None or self.cut or self.failure is not None:
                return
            null_len = min(len(text) for text in self.null)
            mine_len = min(len(text) for text in self.scored[pos])
            for stop in self.look_points[:-1]:
                if stop > null_len or stop > mine_len:
                    break
                if (pos, stop) in self.judged:
                    continue
                self.judged.add((pos, stop))
                exact = tuple(text[:stop] for text in self.scored[pos])
                null = tuple(text[:stop] for text in self.null)
                score = judging.score_entry(self.draw.weights, null, exact, self.params)
                decision = seq_decision(score, self.n)
                self.seq_looks.append({"n": stop, "delta": decision.delta, "se": decision.se, "z": decision.z,
                                       "ln_lambda": decision.ln_lambda, "ln_fut": decision.ln_fut, "status": decision.status})
                if decision.status == "continue":
                    continue
                self.stop_decision = decision
                cancel = getattr(self.runner.evaluator.http, "cancel", None)
                if decision.status == "win":
                    # Stop all further work; finish() seals exactly this prefix.
                    self.seq_win = decision
                    self.cut = True
                    if cancel is not None:
                        cancel(NULL_MODEL)
                        for lora in self.trained.values():
                            cancel(lora.lora_hash)
                    self.changed.notify_all()
                    return
                self.alive.remove(pos)
                self.dropped[pos] = len(self.look_points) - 1
                self.scored[pos][:] = [text[:stop] for text in self.scored[pos]]
                self.fail(InfraError("liquid sequential futility stop"))
                return

    def finish(self):
        if self.defer_king:
            return self._deferred_finish()
        if self.seq_win is None:
            return super().finish()
        with self.lock:
            if self.failure is not None:
                raise self.failure
            stop = self.seq_win.n
            if any(len(text) < stop for text in self.null) or any(len(text) < stop for pos in self.alive for text in self.scored[pos]):
                raise InfraError("sequential crown prefix is not complete")
            self.null[:] = [text[:stop] for text in self.null]
            for pos in self.alive:
                self.scored[pos][:] = [text[:stop] for text in self.scored[pos]]
            pad = lambda strings: tuple(text + NOT_RUN * (self.n - len(text)) for text in strings)
            return pad(self.null), {pos: pad(strings) for pos, strings in self.scored.items()}, self.dropped, True

    def _deferred_finish(self):
        """Every live challenger must hold the whole draw; there is no null (empty, never padded)."""
        with self.lock:
            if self.failure is not None:
                raise self.failure
            if self.cut:
                raise InfraError("deferred-king epoch evaluation was cut before the full draw")
            for pos in self.alive:
                if any(len(text) != self.n for text in self.scored[pos]):
                    raise InfraError("deferred-king epoch evaluation ended before the challenger completed the full draw")
            pad = lambda strings: tuple(text + NOT_RUN * (self.n - len(text)) for text in strings)
            return (), {pos: pad(strings) for pos, strings in self.scored.items()}, self.dropped, False

    def _drain(self, model: str, sample: int) -> None:
        super()._drain(model, sample)
        if self.defer_king:
            return
        if self.seq:
            for pos in list(self.alive):
                self._seq_judge(pos)
            return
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
        if self.pool_store is None or self.job.king_mode != "pooled":
            return super().steal(gpu, owner, bound)
        # One king task per claim keeps peer coverage useful immediately.
        # Candidate claims always retain production's own-first priority.
        with self.changed:
            own_pos = next((pos for pos in self.alive if self.trained[pos].lora_hash == owner), None)
            own_incomplete = own_pos is not None and any(len(text) < self.n for text in self.scored[own_pos])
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
                    if self.training_done:
                        return None
                    self.changed.wait(self.runner.settings.poll_s)
                    continue
                self.remaining[NULL_MODEL] = next_start + 1
                return NULL_MODEL, next_start, next_start + 1

    def finish(self):
        with self.lock:
            if self.job.king_mode == "pooled":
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
        if self.pool_store is None:
            return
        stop = self.look_points[look]
        with self.changed:
            if pos not in self.alive or (pos, stop) in self.judged:
                return
            if any(len(text) < stop for text in self.scored[pos]):
                return
            if self.job.king_mode != "pooled" and any(len(text) < stop for text in self.null):
                return
            self.judged.add((pos, stop))
        snapshot = self.pool_store.refresh()
        local_rows = [row for row in getattr(self.pool_store, "rows", {}).values()
                      if row.runner_id == self.job.runner_id and row.source == "local"]
        king = self.pool_store.eligible(PoolSnapshot(snapshot.head_hash,
                                                     (*snapshot.rows, *local_rows),
                                                     snapshot.metadata, snapshot.excluded_pods))
        local = [row for row in king if row.runner_id == self.job.runner_id and row.source == "local"]
        if self.job.pod_id in snapshot.excluded_pods:
            self.pool_rerun = True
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
                target, min_pods = (self.job.king_pool_target, self.job.king_pool_min_pods) if self.job.king_mode == "pooled" else (self.null_samples, 1)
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
        store = getattr(scheduler, "pool_store", None)
        if store is None:
            return super().run(**callbacks)
        original_result = callbacks["result"]
        original_rollout = self.evaluator._rollout
        def rollout(request, url, job, written):
            before = len(written)
            reply = original_rollout(request, url, job, written)
            if reply is not None:
                store.note_rollout(job, written[-1][0] if len(written) > before else 0)
            return reply
        self.evaluator._rollout = rollout
        def result(model, sample, index, code):
            if code in ("P", "F", "C"):
                if model != NULL_MODEL and scheduler.job.serve_mode != "merged":
                    original_result(model, sample, index, code)
                    return  # LoRA evidence cannot be admitted to a merged-head pool
                store.append([store.row(self.ticket.draw.task_ids[index], sample, code,
                                        store.tokens.get((model, sample, index), 0), model=model,
                                        weights_sha256=store.weights_for(model))])
                if model == NULL_MODEL and scheduler.job.king_mode == "pooled":
                    store.covered()
            original_result(model, sample, index, code)
        callbacks["result"] = result
        try:
            return super().run(**callbacks)
        finally:
            self.evaluator._rollout = original_rollout


_PRIO = __import__("threading").local()


def _priority_http(http):
    """SN120HOTFIX M: vLLM priority = draw position of the task (earlier tasks first)."""
    def call(url, body, *a, **k):
        idx = getattr(_PRIO, "index", None)
        if idx is not None and isinstance(body, dict) and "messages" in body:
            body = dict(body, priority=int(idx))
        return http(url, body, *a, **k)
    return call


class PooledVGpuEvaluator(AnswerFanoutMixin, VGpuEvaluator):
    def _rollout(self, request, url, job, written):
        _PRIO.index = job[2]
        before = len(written)
        reply = super()._rollout(request, url, job, written)
        store = getattr(self, "_liquid_pool_store", None)
        if store is not None and reply is not None:
            store.note_rollout(job, written[-1][0] if len(written) > before else 0)
        return reply

    def solo_worker(self, ticket, trained, deadline, gpu):
        if getattr(self, "_liquid_pool_store", None) is not None:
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
        self.snapshot = PoolSnapshot(identity.head_hash, ())
        self.sha256 = ""
        if job.king_pool_path:
            self.snapshot = read_snapshot(Path(job.king_pool_path), job.king_pool_sha256)
            self.sha256 = job.king_pool_sha256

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
        # by claim key instead of counting them twice. Crown rows remain local.
        combined = {row_key(row): row for row in self.rows.values()}
        combined.update({row_key(row): row for row in snapshot.rows})
        if self.job.pod_id in snapshot.excluded_pods:
            combined = {key: row for key, row in combined.items()
                        if row.pod_id == (self.job.pod_id or "local-pod") and row.source == "local"}
        return eligible_rows(combined.values(), self.identity)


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
        if self.job.king_mode == "pooled":
            # One task per claim plus production's held-claim worker keeps the
            # next prefix entering while the current prefix's long tail ends.
            # This is execution-only: exact-prefix looks and cap semantics stay.
            self.settings = dataclasses.replace(self.settings, prewarm=False, steal_block_tasks=1)
        return super().run(ticket)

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
        # SN120 seq-record 2026-12-14: never reuse an earlier round's scheduler.
        self.last_scheduler = None
        def make_scheduler(owner, ticket, deadline):
            arguments = {"pool_store": pool_store} if pool_store is not None else {}
            if getattr(self, "_liquid_defer_king", False):
                arguments["defer_king"] = True
            scheduler = scheduler_class(owner, ticket, deadline, job=self.job, bank=self._liquid_bank, **arguments)
            # SN120 seq-record 2026-12-14: with kl_floor_on, SoloRunner._solo_run_round calls
            # evaluator.close() (which sets _solo_scheduler = None) before measure_kl, i.e. before
            # the finally below runs; keep the round's scheduler from its creation.
            self.last_scheduler = scheduler
            return scheduler
        solo.SoloScheduler = make_scheduler
        if self.job.king_mode == "bank":
            self.evaluator.solo_worker = lambda ticket, trained, deadline, gpu: BankSoloWorker(
                self.evaluator, ticket, trained, deadline, gpu)
        factory = self.evaluator.solo_worker
        def windowed_worker(ticket, trained, deadline, gpu):
            worker = factory(ticket, trained, deadline, gpu)
            if getattr(worker.scheduler, "claim_window", 0):
                SeqClaimGate(worker)
            return worker
        self.evaluator.solo_worker = windowed_worker
        try:
            return super()._solo_run_round(ticket)
        finally:
            # SN120 seqfix 2026-12-12: SoloRunner.run's finally closes the evaluator (which sets
            # _solo_scheduler = None) before LiquidRunner reads the scheduler, so keep it here.
            # (Never overwrites a kept scheduler with None.)
            self.last_scheduler = getattr(self.evaluator, "_solo_scheduler", None) or getattr(self, "last_scheduler", None)
            solo.SoloScheduler = previous_scheduler
            self.evaluator.solo_worker = previous_worker
            self.evaluator.build_merged = previous_merged


class LiquidRunner:
    def _live_scheduler(self):
        """The round's solo scheduler: the evaluator's, or the one LiquidSoloRunner kept after close (SN120 seqfix)."""
        scheduler = getattr(self.built.evaluator, "_solo_scheduler", None)
        if scheduler is None:
            scheduler = getattr(getattr(self, "_solo_runner", None), "last_scheduler", None)
        return scheduler

    def __init__(self, job: Job, work: Path, *, built=None, clock: Callable[[], float] = time.time, pool_exchange=None, pod_id: str = ""):
        self.job, self.work, self.clock = job, work.resolve(), clock
        self.defer_king = epoch_defer_king(job)  # ConfigError at startup for an invalid combination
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
        self.local, self.notes = local_params(self.params, image, code, self.job.vgpu.slots, round_clock=False)
        # Jacob 2026-12-10 17:20 UTC: no training time cap on liquid evals, so a slower GPU does not cut training short.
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
        if getattr(self, "defer_king", False):
            # Epoch deferred king: the bank is never read on the pod (not even its sample count).
            self.notes.append({"what": "liquid-epoch-deferred-king",
                               "text": "Epoch concurrent execution: no king claims, no king bank and no early look on the pod; "
                                       "the full draw is evaluated and the king comparison runs once at epoch close."})
        elif self.job.king_mode == "bank":
            # AFF-153/AFF-154 (Jacob 2026-12-13 03:00 UTC): king banks may carry more king samples per task than the
            # contract's null_samples_per_task (K=8 default since 2026-12-13; the deepening guard may push K=16).
            # Size the scheduler's king sampling to the bank so every bank sample enters the paired estimate;
            # read_king_bank still validates head, draw, codes and that exact count.
            bank_k = bank_samples(self.job.king_bank_path)
            if bank_k and bank_k != self.local.null_samples:
                self.local = dataclasses.replace(self.local, null_samples_per_task=bank_k)
                self.notes.append({"what": "liquid-king-bank-k", "text": f"King bank carries K={bank_k} samples per task."})
        if self.job.decision.preset == SEQ_PRESET and len(self.draw.task_ids) > SEQ_N_MIN:
            # SEQ-Balanced: an early sequential crown seals its prefix as the whole test through prod's
            # stopped-at-limit path; prod's first look must therefore be the first sequential look.
            self.local = dataclasses.replace(self.local, looks=(SEQ_N_MIN / len(self.draw.task_ids), 1.0))
            self.notes.append({"what": "liquid-sequential",
                               "text": "SEQ-Balanced single sequential test (tau 0.005, L %g (multiplicity M %d, FWER %g), futility theta_a 0.015 K 10, "
                                       "128-task looks from 256, horizon %d); no confirmation round." % (SEQ_L, SEQ_MC_M, SEQ_MC_FWER, len(self.draw.task_ids))})
            self.notes.append({"what": "liquid-seq-claim-window",
                               "text": "SEQ claim window W=%d tasks (SN120_SEQ_CLAIM_WINDOW; 0 = off): a candidate claim never starts at or past "
                                       "its judged prefix + W. Execution order only; draw, tasks, sampling and outcomes are unchanged." % seq_claim_window()})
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
            self.built = liquid_parts(self.work, vgpu=self.job.vgpu, pool=LiveCatalog(allow_retired=True), fold_input=fold)  # SN120HOTFIX: reserve tasks (gen:, nmv2:, ...) as prod PoolRuntime
        else:
            base = self.contract.head.base_hash  # injected fake parts need no tokenizer
        self.params = dataclasses.replace(self.params, n_tasks=len(self.draw.task_ids),
                                          eval_chunk_tasks=min(self.params.eval_chunk_tasks, len(self.draw.task_ids)),
                                          min_scored_tasks=min(self.params.min_scored_tasks, len(self.draw.task_ids)))
        tokens = head_tokens(base) if isinstance(base, Path) else None
        admission = LazyPool(lambda: build_grader(lambda: GradePool(workers=GRADE_WORKERS, timeout_s=GRADE_TIMEOUT_S)))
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
        started = time.monotonic()
        image, code = self.prepare()
        if self.pool is not None and self.job.king_mode == "pooled":
            # Recover append-only local measurements before scheduling. A
            # restarted seat must not repeat rows already delivered to AV.
            from .pooled import merge_jsonl
            recovered = merge_jsonl((self.work / "king_pool" / self.pool.identity.head_hash).glob("*.jsonl"),
                                    self.pool.identity)
            if any(row.runner_id != self.job.runner_id or row.pod_id != (self.job.pod_id or "local-pod")
                   or row.source != "local" for row in recovered):
                raise ConfigError("local pooled king recovery contains a foreign runner")
            self.pool.append(recovered)
        runner = LiquidSoloRunner(self.built.trainer, self.built.evaluator, self.clock, image)
        self._solo_runner = runner
        runner._liquid_job = self.job
        defer = getattr(self, "defer_king", False)
        runner._liquid_defer_king = defer
        runner._liquid_bank = LazyKingBank(self.job.king_bank_path, self.job, self.draw, self.local.null_samples_per_task) if self.job.king_mode == "bank" and not defer else None  # SN120HOTFIX L: king box bank, loaded at first king claim
        runner._liquid_pool = self.pool
        if self.pool is not None:
            self.built.evaluator._liquid_pool_store = self.pool
        # A subclass-local factory hook is installed in LiquidSoloRunner.
        try:
            result = runner.run(self.ticket)
        except InfraError:
            if defer:
                raise  # nothing stops early in deferred-king mode
            scheduler = self._live_scheduler()
            if not isinstance(scheduler, LiquidSoloScheduler) or scheduler.stop_decision is None:
                raise
            if scheduler.seq and scheduler.seq_win is None and scheduler.stop_decision.status == "drop":
                record = self.seq_drop_record(scheduler, code, image)
                return dataclasses.replace(record, wall_s=time.monotonic() - started, gpu_hours=(time.monotonic() - started) / 3600,
                                           phase_wall_s=phase_timings(self.work), gpu_name=self.gpu_name)
            if scheduler.seq:
                raise
            return self.early_drop_record(scheduler.stop_decision, code, image)
        record = self.deferred_record(result, code, image) if defer else self.record_from_box(result, code, image)
        return dataclasses.replace(record, wall_s=time.monotonic() - started,
                                   gpu_hours=(time.monotonic() - started) / 3600,
                                   phase_wall_s=phase_timings(self.work), gpu_name=self.gpu_name,
                                   smoke_overrides=self.smoke_overrides)


    def _pool_record_fields(self, mine) -> dict:
        scheduler = self._live_scheduler()
        if not isinstance(scheduler, PooledSoloScheduler):
            return {"merged_weights_sha256": mine.tested_base_hash}
        score = scheduler.pool_score
        return {"king_pool_sha256": scheduler.pool_snapshot_sha256,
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

    def _seq_fields(self, scheduler, decision: PrefixDecision | None, *, scheduler_missing: bool = False,
                    null_outcomes=None) -> dict:
        looks = list(getattr(scheduler, "seq_looks", []) or [])
        if scheduler_missing and not looks and decision is not None:
            # SN120 seq-record: no scheduler trajectory survived; report the final look that set the verdict.
            looks = [{"n": decision.n, "delta": decision.delta, "se": decision.se, "z": decision.z,
                      "ln_lambda": decision.ln_lambda, "ln_fut": decision.ln_fut, "status": decision.status}]
        info = dict(SEQ_SPEC, n_draw=len(self.draw.task_ids), looks_evaluated=len(looks), claim_window=getattr(scheduler, "claim_window", 0),
                    verdict=(decision.status if decision else ""), stop_n=(decision.n if decision else 0),
                    trajectory=[{k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()} for row in looks])
        try:  # AFF-154: finite-K king-bank term (already inside se; reported for audit and the head-level guard)
            null = [text for text in (getattr(scheduler, "null", None) or null_outcomes or []) if text]
            stop = decision.n if decision else min((len(t) for t in null), default=0)
            k, bank_se = king_bank_se(self.draw.weights, null, stop) if null and stop >= 1 else (len(null), 0.0)
            info.update(king_bank_k=k, king_bank_se=round(bank_se, 6))
        except Exception:  # never let reporting break a verdict
            pass
        if scheduler_missing:
            info["scheduler_missing"] = True
        return {"ln_lambda": decision.ln_lambda if decision else None, "ln_fut": decision.ln_fut if decision else None,
                "sequential": info}

    def seq_drop_record(self, scheduler, code, image):
        """SEQ-Balanced futility drop: a charged ``lost`` on the scored prefix (not a no_decision)."""
        decision = scheduler.stop_decision
        stop = decision.n
        pos = next(iter(scheduler.trained), None)
        lora = scheduler.trained.get(pos) if pos is not None else None
        tested = scheduler.tested.get(pos) if pos is not None else None
        mine = tuple(text[:stop] for text in scheduler.scored.get(pos, ())) if pos is not None else ()
        null = tuple(text[:stop] for text in scheduler.null)
        score = judging.score_entry(self.draw.weights, null, mine, self.params) if mine and all(len(t) == stop for t in mine) else None
        return ResultRecord("sn120-liquid-result-v1", self.job.runner_id, self.job.batch_sha256, self.job.hotkey,
                            self.job.uid, self.job.registration_block, self.contract.head.version_id, self.params.params_hash,
                            self.job.round_seed, self.job.block_hash, digest(self.draw.to_dict()), "lost",
                            decision.reason, z=decision.z, delta=decision.delta, se=decision.se,
                            n=stop, pass_rate=score.pass_rate if score else 0.0, king_pass_rate=score.null_pass_rate if score else 0.0,
                            stopped_at_look=stop, stop_reason=decision.reason,
                            lora_hash=lora.lora_hash if lora else "",
                            lora_artifact=lora.to_dict() if lora else {},
                            train_report=lora.report.to_dict() if lora else {},
                            code_digest=code, install_digest=image, local_param_notes=self.notes,
                            king_mode=self.job.king_mode, serve_mode=self.job.serve_mode,
                            king_bank_digest=sha256_hex(Path(self.job.king_bank_path).read_bytes()) if self.job.king_bank_path else "",
                            merged_weights_sha256=tested.base_hash if tested is not None else "",
                            challenger_outcomes=mine, smoke_overrides=self.smoke_overrides,
                            **self._seq_fields(scheduler, decision))

    def early_drop_record(self, decision: PrefixDecision, code, image):
        record = ResultRecord("sn120-liquid-result-v1", self.job.runner_id, self.job.batch_sha256, self.job.hotkey,
                            self.job.uid, self.job.registration_block, self.contract.head.version_id, self.params.params_hash,
                            self.job.round_seed, self.job.block_hash, digest(self.draw.to_dict()), "no_decision",
                            "liquid futility; not a full-draw prod loss", z=decision.z, delta=decision.delta, se=decision.se,
                            n=decision.n, stopped_at_look=decision.n, stop_reason=decision.reason,
                            code_digest=code, install_digest=image, king_mode=self.job.king_mode, serve_mode=self.job.serve_mode,
                            smoke_overrides=self.smoke_overrides)
        scheduler = self._live_scheduler()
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
                                         challenger_outcomes=tuple(text[:decision.n] for text in scheduler.scored[0]))
        return record

    @staticmethod
    def _crown_bar_only(row, params) -> bool:
        """True when judging.decide charged this scored row ``lost`` only for the z/delta crown bar.

        decide() writes a scored LOST row's reason as ``"; ".join(score.reasons)``; a gate (max KL,
        anti-recitation), duplicate, null update or no_decision writes its own reason or status.
        Every score reason must be one of score_entry's crown-bar reasons for this very score
        (cap gate, min scored tasks, partial draw, field gate and anchor veto never qualify).
        """
        score = row.score
        if row.status != "lost" or score is None or not score.reasons or row.reason != "; ".join(score.reasons):
            return False
        bar = {f"delta {score.delta:.6g} does not beat the king by more than {judging.TIE_TOLERANCE:g}",
               f"z {score.z:.3f} is not above {params.crown_bar:g}",
               f"z {score.z:.3f} is not above {params.z_bar:g}"}
        return all(reason in bar for reason in score.reasons)

    def deferred_record(self, result, code, image):
        """Epoch deferred king: the full challenger outcomes, no king evidence and no king-based verdict.

        Status is ``no_decision`` (never win/lost); the epoch close classifies a complete record as done and scores it
        against the validated reference set. judging.decide is never called (there is no null to judge against)."""
        mine = result.entries[0]
        n = len(self.draw.task_ids)
        outcomes = tuple(mine.outcomes) if mine.status == SCORED else ()
        complete = bool(outcomes) and all(len(text) == n and NOT_RUN not in text for text in outcomes)
        reason = DEFERRED_KING_REASON if complete else (getattr(mine, "reason", "") or f"epoch deferred king: entry {mine.status}")
        gate = {"enabled": self.ticket.params.kl_floor_on}
        gate.update({name: value for name in ("kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens", "kl_measured", "kl_skipped_empty_cap")
                     if (value := getattr(mine, name, None)) is not None})
        lora = mine.lora if mine.status == SCORED else None
        return ResultRecord("sn120-liquid-result-v1", self.job.runner_id, self.job.batch_sha256, self.job.hotkey, self.job.uid,
                            self.job.registration_block, self.contract.head.version_id, self.params.params_hash, self.job.round_seed,
                            self.job.block_hash, digest(self.draw.to_dict()), "no_decision", reason,
                            n=n if complete else 0, stop_reason=reason if not complete else "",
                            kl_gate=gate, lora_hash=lora.lora_hash if lora else "",
                            lora_artifact=lora.to_dict() if lora else {},
                            train_report=lora.report.to_dict() if lora else {}, code_digest=code, install_digest=image,
                            local_param_notes=self.notes, king_mode=self.job.king_mode, serve_mode=self.job.serve_mode,
                            king_bank_digest="", null_outcomes=(), challenger_outcomes=outcomes,
                            merged_weights_sha256=getattr(mine, "tested_base_hash", "") if mine.status == SCORED else "",
                            king_deferred=True, n_tasks=n)

    def record_from_box(self, result, code, image):
        decision = judging.decide([(self.ticket, result)])
        row, mine = decision.entries[0], result.entries[0]
        score = row.score
        scheduler = self._live_scheduler()
        if self.job.king_mode == "pooled":
            # Production's null KL/cap evidence was not necessarily sampled.
            # Pooled rows replace its reference; never manufacture null outcomes.
            result = dataclasses.replace(result, null_outcomes=())
        pooled = isinstance(scheduler, PooledSoloScheduler) and scheduler.pool_score is not None
        if pooled and mine.status == "scored":
            score = scheduler.pool_score
        status = "win" if row.status == "winner" else "lost" if row.status in ("lost", "null_update") else "no_decision"
        reason = row.reason or decision.reason
        pooled_final = (pooled and mine.status == "scored" and row.status in ("winner", "lost")
                        and row.score is not None and status != "no_decision")
        if pooled_final:
            if score.n != len(gate_draw(self.draw).task_ids):
                raise InfraError("pooled final crown requires king evidence on every gated task")
            status = "win" if score.crowned else "lost"
            reason = "pooled full-draw z crown" if score.crowned else "pooled full-draw z did not crown"
            if scheduler.pool_rerun:
                status, reason = "no_decision", "own king pool excluded: challenger needs an independent rerun"
        seq_extra = {}
        stopped_at = row.eliminated_at_look
        stop_reason = None
        if self.job.decision.preset == SEQ_PRESET:
            # SN120 seq-record 2026-12-14: a SEQ job's status never comes from the legacy z > crown_bar gate,
            # and its record always carries the sequential block (even if the scheduler was lost).
            live = isinstance(scheduler, LiquidSoloScheduler) and scheduler.seq
            seq = scheduler.seq_win if live else None
            if seq is None and row.score is not None and row.score.n_tasks == len(self.draw.task_ids):
                # Ran to the horizon: the final look is judged on the sealed full-draw score.
                seq = seq_decision(row.score, len(self.draw.task_ids))
                if live:
                    scheduler.seq_looks.append({"n": seq.n, "delta": seq.delta, "se": seq.se, "z": seq.z,
                                                "ln_lambda": seq.ln_lambda, "ln_fut": seq.ln_fut, "status": seq.status})
            # A SEQ crown may override only the statistical crown-bar rejection; a non-statistical
            # rejection (cap gate, KL, null update, gates, pooled rerun/no_decision) stands.
            crown_ok = status == "win" or (not pooled_final and status == "lost" and self._crown_bar_only(row, self.ticket.params))
            if status == "no_decision":
                pass
            elif seq is not None and seq.status == "win" and crown_ok:
                status, reason = "win", seq.reason
            elif seq is not None and seq.status == "drop":
                status, reason = "lost", seq.reason
            elif status == "win":
                status, reason = "lost", "sequential test did not crown"
            if seq is not None:
                stopped_at = seq.n
                stop_reason = seq.reason
            seq_extra = self._seq_fields(scheduler if live else None, seq, scheduler_missing=not live,
                                         null_outcomes=result.null_outcomes)
        gate = {"enabled": self.ticket.params.kl_floor_on}
        gate.update({name: value for name in ("kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens", "kl_measured", "kl_skipped_empty_cap")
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
                            stopped_at_look=stopped_at, stop_reason=stop_reason if stop_reason is not None else (reason if status == "no_decision" else ""),
                            kl_gate=gate, cap_hit=cap, lora_hash=row.lora_hash,
                            lora_artifact=mine.lora.to_dict() if mine.lora else {},
                            train_report=mine.lora.report.to_dict() if mine.lora else {}, code_digest=code, install_digest=image,
                            local_param_notes=self.notes,
                            king_mode=self.job.king_mode, serve_mode=self.job.serve_mode,
                            king_bank_digest=sha256_hex(Path(self.job.king_bank_path).read_bytes()) if self.job.king_bank_path else "",
                            null_outcomes=result.null_outcomes if self.job.king_mode != "bank" else (),
                            challenger_outcomes=mine.outcomes, **self._pool_record_fields(mine), **seq_extra)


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


def keep_winner_lora(work: Path) -> Path | None:
    """SEQ-Balanced crowns directly from this seat (no confirmation retrain): copy the evaluated LoRA files to
    work/lora-keep so AV's seat collection (refill tar) carries them for the go-live sha/fold checks."""
    import shutil
    src = next((path for path in sorted((work / "store" / "pending").glob("rounds/*/*/loras/*")) if path.is_dir()), None)
    if src is None:
        return None
    dst = work / "lora-keep"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    return dst


def cleanup(work: Path, *, keep: Path | None = None, retain_lora: bool = False, keep_dir: Path | None = None,
            keep_dirs: tuple[Path, ...] = ()) -> None:
    """Retain only candidate LoRA bytes for AV's verified SSH fetch (and keep_dir: public eval rollout captures, Jacob 2026-12-11 19:19Z)."""
    lora = next((path for path in (work / "store" / "pending").glob("rounds/*/*/loras/*") if path.is_dir()), None) if retain_lora else None
    for path in sorted(work.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if lora is not None and path.is_relative_to(lora):
            continue
        if keep is not None and (path == keep or path == keep.with_suffix(".sha256")):
            continue
        if keep_dir is not None and path.is_relative_to(keep_dir):
            continue
        if any(path.is_relative_to(extra) for extra in keep_dirs):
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
        answer_fanout.install_signal_cleanup(work)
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
        record = failure_record(job, f"infrastructure: {type(exc).__name__}", "infra")
        preserve_traceback(work)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
    elapsed = time.monotonic() - started
    record = dataclasses.replace(record, wall_s=elapsed, gpu_hours=elapsed / 3600, gpu_name=gpu_name())
    destination = work / RECORD
    write_result(record, destination)
    extra: tuple[Path, ...] = ()
    # Epoch mode (SN120_SEQ_NO_EARLY_STOP=1 / SN120_EPOCH_DEFER_KING=1): every batch is ranked by the epoch close, so the evaluated
    # LoRA of EVERY epoch batch is kept (refill carries work/lora-keep in seat.tgz) for the crown path. Fix 2026-12-14T22:50Z.
    epoch_mode = os.environ.get("SN120_SEQ_NO_EARLY_STOP") == "1" or os.environ.get("SN120_EPOCH_DEFER_KING") == "1"
    if job is not None and job.decision.preset == SEQ_PRESET and (record.status == "win" or (epoch_mode and record.status != "infra")):
        with contextlib.suppress(Exception):
            kept = keep_winner_lora(work)
            extra = (kept,) if kept is not None else ()
    # Jacob 2026-12-11 19:19Z: every eval rollout is public. Keep the rollout captures (no batch bytes) for AV to collect.
    cleanup(work, keep=destination, keep_dir=work / "rollouts" / "liquid" / "captures", keep_dirs=extra)
    print(destination.read_text(), end="")
    return code


if __name__ == "__main__":
    sys.exit(main())
