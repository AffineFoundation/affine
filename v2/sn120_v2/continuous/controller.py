"""Local controller and auditable replay. No production writer is constructed."""
from __future__ import annotations

import dataclasses
import json
import os
import collections
import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from ..canonical import canonical_json, sha256_hex
from ..errors import BatchRejected
from ..journal import Journal, read_journal
from ..params import Params
from ..sampling import rollout_seed
from ..store import LocalStore
from .config import ContinuousConfig
from .train1h import infra_requeue_decision, infra_requeues_from_journal
from .engine import Batch, DecisionEngine
from .isolation import ReadOnlyStore, assert_no_wallet
from .logs import DrawLog, read_draws


def parse_gpus(text: str) -> list[int]:
    if "-" in text:
        left, right = text.split("-", 1)
        return list(range(int(left), int(right) + 1))
    return [int(part) for part in text.split(",") if part]


class TaskSource:
    """Read-only IRT mass stream. The plain paired mean targets the draw-weight estimand."""
    def __init__(self, snapshot: dict, tasks: dict[str, object], anchor_ids=()):
        self.tasks = tasks
        self.rows = [(task, int(row[3])) for task, row in sorted(snapshot["tasks"].items()) if task in tasks]
        self.anchors = tuple(anchor_ids)
        if not self.rows:
            raise ValueError("continuous stream has no active tasks")

    def draw(self, index: int, seed: str, anchor_rate: float):
        # Local RNG is stream-indexed, so replay never depends on wall time or arrival order.
        import random
        rng = random.Random(sha256_hex(f"{seed}|draw|{index}".encode()))
        anchor = bool(self.anchors) and rng.random() < anchor_rate
        if anchor:
            task_id = rng.choice(self.anchors)
        else:
            task_id = rng.choices([task for task, _ in self.rows], weights=[mass for _, mass in self.rows], k=1)[0]
        return task_id, self.tasks[task_id], anchor


class Controller:
    def __init__(self, state_dir, config: ContinuousConfig, gpus: list[int], backend, task_source: TaskSource,
                 *, params: Params | None = None, king_model="king", king_version="genesis", clock=lambda: int(time.time())):
        assert_no_wallet()
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.config, self.gpus, self.backend, self.task_source = config, gpus, backend, task_source
        self.params = params or Params()
        self.clock = clock
        self.local_store = LocalStore(self.state_dir / "objects")
        self.journal = Journal(self.state_dir / "journal.jsonl", "continuous-local", clock())
        self.draw_log = DrawLog(self.state_dir / "draws", config.log_rotate_bytes)
        self.engine = DecisionEngine(config, gpus, initial_model=king_model, initial_version=king_version,
                                     params=self.params, backend=backend, emit=lambda kind, data: self.journal.append(kind, data, self.clock()), clock=clock)
        self.journal.append("cont_config", {"config": config.to_dict(), "config_hash": config.config_hash,
                                            "gpus": gpus, "king_model": king_model, "head_version": king_version,
                                            "params": self.params.to_dict()}, clock())
        self.pending = []
        self.training = {}
        self.executor = ThreadPoolExecutor(max_workers=max(8, len(gpus) * 2), thread_name_prefix="continuous-gpu")
        # Pipelined scoring: many draws in flight per GPU, committed strictly in draw order.
        self.score_pool = ThreadPoolExecutor(max_workers=max(16, config.inflight_per_gpu * len(gpus) + 16),
                                             thread_name_prefix="continuous-score")
        self.next_alloc = 0
        self.inflight: dict[int, dict] = {}
        self.score_futures: dict = {}
        self.gpu_inflight = {gpu: 0 for gpu in gpus}
        self._exclusive_depth = 0
        self.refresh = None
        self._score_takes_model = None
        self._closing = False
        self.voided = 0
        self._commit_times = collections.deque()
        self.stop_file = self.state_dir / "STOP"
        self._last_status = 0.0
        self.committed_total = 0
        self.started_at = clock()
        self.backend.exclusive = self.exclusive
        # Worker threads journal training phases (one-hour rule) through the same file-locked journal.
        self.backend.journal_append = lambda kind, data: self.journal.append(kind, data, self.clock())
        self.backend.work_dir = self.state_dir
        if hasattr(self.backend, "gpus"):
            self.backend.gpus = list(gpus)
        journal_path = self.state_dir / "journal.jsonl"
        existing = read_journal(journal_path) if journal_path.exists() else []
        self.infra_requeues = infra_requeues_from_journal(existing)
        if hasattr(self.backend, "restore_journal"):
            self.backend.restore_journal(existing)
        for gpu in self.engine.gpus.king_gpus:
            self.backend.serve_initial(gpu, king_model, self.state_dir)

    def queue(self, batches):
        for batch in batches:
            if any(batch.batch_id == old.batch_id for old in self.pending) or batch.batch_id in self.engine.seats:
                continue
            self.pending.append(batch)
            self.engine.queued += 1

    def _train(self, batch, gpu, head_version):
        self.journal.append("seat_started", {"batch_id": batch.batch_id, "hotkey": batch.hotkey, "uid": batch.uid,
                                             "queue_pos": batch.queue_pos, "gpu": gpu, "head_version": head_version}, self.clock())
        try:
            trained = self.backend.train(batch, gpu, head_version, self.state_dir) if hasattr(self.backend, "train") else self.backend.trainer.train(batch, gpu, head_version, self.state_dir)
            if isinstance(trained, tuple):
                batch, artifact = trained
            else:
                artifact = trained
                batch = dataclasses.replace(batch, trained_artifact=artifact,
                                            lora_hash=artifact["lora_hash"] if isinstance(artifact, dict) else artifact.lora_hash)
            trained_head = getattr(self.backend, "head", None)
            if trained_head is not None:
                head_version = trained_head.version_id
            report = {"batch_id": batch.batch_id, "gpu": gpu, "head_version": head_version,
                      "head_version_trained_on": head_version,
                      "lora_hash": artifact["lora_hash"] if isinstance(artifact, dict) else artifact.lora_hash}
            stats = getattr(artifact, "report", None)
            train = {key: getattr(stats, key) for key in ("steps", "tokens", "wall_s", "gpu_class", "truncated_rows", "dropped_rows")
                     if stats is not None and hasattr(stats, key)}
            self.journal.append("seat_trained", report | {"train": train}, self.clock())
            gate = self.backend.gates.check(batch, artifact, self.params) if hasattr(self.backend, "gates") and hasattr(self.backend.gates, "check") else {"ok": True, "reasons": [], "recite_share": 0.0}
            if not gate["ok"]:
                self.engine.gated_out += 1
                self.journal.append("seat_gated_out", report | {"reasons": gate["reasons"], **{k: v for k, v in gate.items() if k != "reasons"}}, self.clock())
                self.backend.release(gpu)
                self.engine.gpus.release(gpu)
                return None
            merged = self.backend.merge_and_serve(batch, gpu, artifact, head_version, self.state_dir)
            if hasattr(self.backend, "gate_check"):
                gate = self.backend.gate_check(batch, gpu, artifact, merged)
                if not gate["ok"]:
                    self.engine.gated_out += 1
                    self.journal.append("seat_gated_out", report | {"reasons": gate["reasons"]}, self.clock())
                    self.backend.release(gpu)
                    self.engine.gpus.release(gpu)
                    return None
            # The GPU stays in its training role until the main thread turns it into a seat (no reassignment race).
            return batch, gpu, head_version, gate.get("recite_share", 0.0), merged, gate.get("kl"), gate
        except Exception as exc:
            if self._closing:
                return None  # stopped by shutdown: no terminal record, so the next segment retries this batch
            # Infrastructure is a local test failure; preserve its type in the local journal, the traceback in a private log.
            import traceback
            (self.state_dir / "logs").mkdir(exist_ok=True)
            with open(self.state_dir / "logs" / "infra.log", "a") as handle:
                handle.write(f"--- {self.clock()} {batch.batch_id} gpu {gpu}\n{traceback.format_exc()}\n")
            if isinstance(exc, BatchRejected):
                reason = "rejected"
                requeues = self.infra_requeues.get(batch.batch_id, 0)
            else:
                reason, requeues = infra_requeue_decision(self.infra_requeues.get(batch.batch_id, 0),
                                                          self.config.max_infra_requeues)
                if reason == "infra":
                    self.infra_requeues[batch.batch_id] = requeues
            removed = {"batch_id": batch.batch_id, "gpu": gpu, "reason": reason, "error_type": type(exc).__name__,
                       "infra_requeues": requeues}
            if getattr(exc, "outcome", None):
                removed["outcome"] = exc.outcome  # one-hour rule: timeout_no_adapter / crash / invalid_adapter
            self.journal.append("seat_removed", removed, self.clock())
            if reason != "infra" and hasattr(self.backend, "mark_served"):
                self.backend.mark_served(batch.batch_id)
            self.backend.release(gpu)
            self.engine.gpus.release(gpu)
            return None

    def _start_training(self):
        while self.pending and self.engine.gpus.free and not self._exclusive_depth:
            gpu = self.engine.gpus.free[0]
            batch = self.pending.pop(0)
            if hasattr(self.backend, "mark_started"):
                self.backend.mark_started(batch.batch_id)
            self.engine.gpus.assign(gpu, "training", batch.batch_id)
            self.training[self.executor.submit(self._train, batch, gpu, self.engine.head_version)] = gpu

    def _finish_training(self, wait_one=False, timeout=None):
        if not self.training:
            return
        done, _ = wait(self.training, timeout=(timeout if wait_one else 0), return_when=FIRST_COMPLETED)
        for future in done:
            self.training.pop(future)
            result = future.result()
            if result is None:
                continue
            batch, gpu, head, recite, merged, kl, gate = result
            if hasattr(self.backend, "mark_served"):
                self.backend.mark_served(batch.batch_id)
            self.engine.gpus.release(gpu)
            seat = self.engine.add_seat(batch, gpu, cursor=max(self.engine.draw, self.next_alloc - 1), recite_share=recite,
                                        lora_hash=batch.lora_hash, kl=kl, gates=gate)
            self.journal.append("seat_serving", seat.identity() | {"head_version": head, "join": seat.join, "merged": merged, "kl": kl, "gate": gate,
                                                                   "excluded_tasks": len(batch.excluded_tasks)}, self.clock())

    def _mark_excluded(self, row, model, task_id):
        seat = self.engine.seats.get(model)
        if seat is not None and task_id in seat.batch.excluded_tasks:
            row["excluded"] = True  # the flag is in the draw log, so replay voids the same draws

    def _row(self, draw, task_id, sample, model, version, gpu, score, generation, anchor):
        return {"draw": draw, "task_id": task_id, "rollout_seed": rollout_seed(self.config.stream_seed, f"{task_id}#{draw}", sample),
                "sample": sample, "model": model, "model_version": version, "generation": generation,
                "code": score["code"], "pass": int(score["pass"]), "ts": self.clock(), "gpu": gpu, "anchor": anchor}

    def _one_draw(self):
        self.engine.draw += 1
        draw = self.engine.draw
        task_id, task, anchor = self.task_source.draw(draw, self.config.stream_seed, self.config.anchor_rate)
        jobs = []
        for copy, gpu in enumerate(self.engine.gpus.king_gpus):
            jobs.append((gpu, copy, self.engine.king_model, self.engine.head_version, self.engine.generation))
        seats = list(self.engine.seats.values())
        for seat in seats:
            jobs.append((seat.gpu, 0, seat.batch.batch_id, seat.model_version, seat.generation))

        def score(job):
            gpu, sample, model, version, generation = job
            seed = rollout_seed(self.config.stream_seed, f"{task_id}#{draw}", sample)
            request = self.backend.score(gpu, task, seed, sample, self.params, draw=draw)
            return job, request

        # Fake requests return their rollout and grade on the main thread;
        # production backends continue to use their process-based grader.

        raw_results = list(self.executor.map(score, jobs))
        if hasattr(self.backend, "grade_many"):
            grades = self.backend.grade_many([outcome for _, outcome in raw_results])
            results = [(job, {"code": grade.code, "pass": int(grade.code == "P")})
                       for (job, _), grade in zip(raw_results, grades)]
        else:
            results = raw_results
        for (gpu, sample, model, version, generation), outcome in results:
            row = self._row(draw, task_id, sample, model, version, gpu, outcome, generation, anchor)
            if isinstance(outcome, dict) and (outcome.get("error") or outcome.get("stale")):
                row["void"] = True  # our scheduler failed, not the model: logged, never paired
            self._mark_excluded(row, model, task_id)
            self.draw_log.append(row)
            if model == self.engine.king_model:
                self.engine.record_king(row)
        decisions = []
        for seat in seats:
            row = next(self._row(draw, task_id, sample, model, version, gpu, outcome, generation, anchor)
                       for (gpu, sample, model, version, generation), outcome in results if model == seat.batch.batch_id)
            pair = self.engine.pair_for(seat, draw)
            if pair is not None:
                if row.get("excluded"):
                    seat.cursor = draw + 1  # the seat trained on this task: its draw is void for this seat only
                    seat.excluded += 1
                    continue
                if row.get("void") or any(king.get("void") for king in pair):
                    seat.cursor = draw + 1  # a scheduler-side failure is not evidence either way: the draw is not paired
                    self.voided += 1
                    continue
                decisions.append(self.engine.update(seat, row, *pair))
        for seat in self.engine.signals():
            decisions.append(self.engine.crown(seat))
            break
        # Completed generation draws are no longer needed for pairing; raw rows remain durable.
        return decisions

    # ---------------- pipelined scoring ----------------
    @contextlib.contextmanager
    def exclusive(self):
        """Quiesce: no new draws or trainings; wait for every in-flight request and training.

        Used for crown handover and KL (which needs every card). Buffered results
        stay buffered and are committed in order afterwards.
        """
        self._exclusive_depth += 1
        try:
            if self._exclusive_depth == 1:
                while self.score_futures:
                    done, _ = wait(list(self.score_futures), timeout=5, return_when=FIRST_COMPLETED)
                    self._collect(done)
                while self.training:
                    self._finish_training(wait_one=True)
            yield
        finally:
            self._exclusive_depth -= 1

    def _participants(self):
        jobs = []
        kings = list(self.engine.gpus.king_gpus)
        for copy in range(2):  # two king samples per draw; one king GPU (smoke) serves both
            jobs.append((kings[copy % len(kings)], copy, self.engine.king_model, self.engine.head_version, self.engine.generation))
        for seat in self.engine.seats.values():
            jobs.append((seat.gpu, 0, seat.batch.batch_id, seat.model_version, seat.generation))
        return jobs

    def _allocate(self, max_draws=None):
        if self._exclusive_depth or not self.engine.seats:
            return 0
        made = 0
        while True:
            if max_draws is not None and self.next_alloc >= max_draws:
                return made
            jobs = self._participants()
            if any(self.gpu_inflight.get(job[0], 0) >= self.config.inflight_per_gpu for job in jobs):
                return made
            draw = self.next_alloc
            self.next_alloc += 1
            task_id, task, anchor = self.task_source.draw(draw, self.config.stream_seed, self.config.anchor_rate)
            entry = {"task_id": task_id, "task": task, "anchor": anchor, "jobs": jobs, "results": {}, "t0": time.time()}
            self.inflight[draw] = entry
            for job in jobs:
                gpu, sample, model, version, generation = job
                seed = rollout_seed(self.config.stream_seed, f"{task_id}#{draw}", sample)
                future = self.score_pool.submit(self._score_job, gpu, task, seed, sample, model, draw)
                self.score_futures[future] = (draw, job)
                self.gpu_inflight[gpu] = self.gpu_inflight.get(gpu, 0) + 1
            made += 1

    def _score_job(self, gpu, task, seed, sample, model, draw):
        try:
            if self._score_takes_model is None:
                import inspect
                self._score_takes_model = "model" in inspect.signature(self.backend.score).parameters
            if self._score_takes_model:
                return self.backend.score(gpu, task, seed, sample, self.params, draw=draw, model=model)
            return self.backend.score(gpu, task, seed, sample, self.params, draw=draw)
        except Exception as exc:  # a local infra failure is an E outcome, never a crash
            return {"code": "E", "pass": 0, "error": type(exc).__name__}

    def _collect(self, done):
        for future in done:
            draw, job = self.score_futures.pop(future)
            self.gpu_inflight[job[0]] = max(0, self.gpu_inflight.get(job[0], 1) - 1)
            entry = self.inflight.get(draw)
            if entry is not None:
                entry["results"][job] = future.result()

    def _commit_ready(self):
        decisions = []
        while True:
            draw = self.engine.draw + 1
            entry = self.inflight.get(draw)
            if entry is None or len(entry["results"]) < len(entry["jobs"]):
                return decisions
            del self.inflight[draw]
            decisions += self._commit(draw, entry)

    def _commit(self, draw, entry):
        self.engine.draw = draw
        self.committed_total += 1
        self._commit_times.append(time.time())
        task_id, anchor = entry["task_id"], entry["anchor"]
        results = [(job, entry["results"][job]) for job in entry["jobs"]]
        if hasattr(self.backend, "grade_many"):
            # Outcomes that are already a code (an E from infra or a reassigned GPU) are not graded again.
            todo = [index for index, (_, outcome) in enumerate(results) if not isinstance(outcome, dict)]
            graded = self.backend.grade_many([results[index][1] for index in todo]) if todo else []
            for index, grade in zip(todo, graded):
                results[index] = (results[index][0], {"code": grade.code, "pass": int(grade.code == "P")})
        rows = {}
        for job, outcome in results:
            gpu, sample, model, version, generation = job
            row = self._row(draw, task_id, sample, model, version, gpu, outcome, generation, anchor)
            self._mark_excluded(row, model, task_id)
            self.draw_log.append(row)
            rows[job] = row
            if model == self.engine.king_model:
                self.engine.record_king(row)
        decisions = []
        for seat in list(self.engine.seats.values()):
            if seat.batch.batch_id not in self.engine.seats:
                continue
            row = next((row for (gpu, sample, model, version, generation), row in rows.items()
                        if model == seat.batch.batch_id and generation == seat.generation), None)
            if row is None:
                continue
            pair = self.engine.pair_for(seat, draw)
            if pair is not None:
                if row.get("excluded"):
                    seat.cursor = draw + 1  # the seat trained on this task: its draw is void for this seat only
                    seat.excluded += 1
                    continue
                decisions.append(self.engine.update(seat, row, *pair))
        for seat in self.engine.signals():
            with self.exclusive():
                decisions.append(self.engine.crown(seat))
            break
        self.engine.pending_king.pop(draw, None)
        return decisions

    def status(self) -> dict:
        while self._commit_times and self._commit_times[0] < time.time() - 900:
            self._commit_times.popleft()
        return {"draws_last_15m": len(self._commit_times), "pid": os.getpid(),"ts": self.clock(), "draw": self.engine.draw, "allocated": self.next_alloc,
                "inflight_draws": len(self.inflight), "inflight_requests": len(self.score_futures),
                "committed_this_run": self.committed_total, "started_at": self.started_at,
                "seats": len(self.engine.seats), "training": len(self.training), "pending": len(self.pending),
                "king_gpus": list(self.engine.gpus.king_gpus), "generation": self.engine.generation,
                "roles": {str(gpu): role for gpu, (role, _) in self.engine.gpus.roles.items()},
                "removed": dict(self.engine.removed), "gated_out": self.engine.gated_out,
                "kings": len(self.engine.kings), "voided_pairs": self.voided,
                "head_of_line": self._head_of_line()}

    def _head_of_line(self):
        """The oldest uncommitted draw: which jobs it still waits for and for how long (commit is strictly in draw order)."""
        entry = self.inflight.get(self.engine.draw + 1)
        if entry is None:
            return None
        missing = [[job[0], job[1]] for job in entry["jobs"] if job not in entry["results"]]
        return {"draw": self.engine.draw + 1, "age_s": round(time.time() - entry.get("t0", time.time())), "missing_gpu_sample": missing}

    def _start_intake(self, poll_s):
        """Queue reads and batch checks run off the scoring loop; results are handed over through a queue."""
        import queue as queue_module
        out = queue_module.Queue()

        def loop():
            while not self.stop_file.exists() and not self._closing:
                try:
                    offered = 0
                    for batch in self.refresh():  # hand each checked batch over at once
                        out.put([batch])
                        offered += 1
                        if self._closing or self.stop_file.exists():
                            break
                    out.put(("polled", offered))
                except Exception as exc:
                    out.put(exc)
                deadline = time.time() + poll_s
                while time.time() < deadline and not self._closing and not self.stop_file.exists():
                    time.sleep(1.0)

        threading.Thread(target=loop, name="intake", daemon=True).start()
        return out

    def _heartbeat(self, force=False):
        now = time.time()
        if not force and now - self._last_status < 30:
            return
        self._last_status = now
        tmp = self.state_dir / "status.json.tmp"
        tmp.write_bytes(canonical_json(self.status()))
        os.replace(tmp, self.state_dir / "status.json")
        self.write_summary()

    def run(self, *, max_draws=None, until_empty=True, poll_s=None):
        """Pipelined loop. ``max_draws`` bounds allocated draws (tests/smoke); None runs until STOP."""
        intake = None
        while True:
            if self.stop_file.exists():
                break
            if self.refresh is not None and poll_s and intake is None:
                intake = self._start_intake(poll_s)
            while intake is not None and not intake.empty():
                item = intake.get_nowait()
                if isinstance(item, Exception):  # a bad snapshot read must not stop scoring
                    self.journal.append("refresh_failed", {"error_type": type(item).__name__}, self.clock())
                elif isinstance(item, tuple):
                    self.journal.append("intake_poll", {"offered": item[1], "pending": len(self.pending),
                                                        "rejects": dict(getattr(getattr(self.backend, "inputs", None), "intake_rejects", {}) or {})}, self.clock())
                else:
                    self.queue(item)
            self._start_training()
            self._finish_training()
            self._allocate(max_draws)
            if self.score_futures:
                done, _ = wait(list(self.score_futures), timeout=1.0, return_when=FIRST_COMPLETED)
                self._collect(done)
            elif self.training and not self.engine.seats:
                self._finish_training(wait_one=True, timeout=1.0)  # keep the heartbeat and intake moving
            else:
                time.sleep(0.2)
            self._commit_ready()
            self._heartbeat()
            finished_allocating = max_draws is not None and self.next_alloc >= max_draws
            idle = not (self.pending or self.training or self.engine.seats or self.score_futures)
            if (finished_allocating and not self.score_futures and not self.inflight) or (until_empty and idle):
                break
        # drain what is in flight so the logs are complete; a STOP abandons uncommitted draws instead (fast stop)
        if self.stop_file.exists():
            self.score_futures.clear()
        while self.score_futures:
            done, _ = wait(list(self.score_futures), timeout=5, return_when=FIRST_COMPLETED)
            self._collect(done)
        self._commit_ready()
        self._finish_training()  # running trainings are stopped by close(); a restart retries them
        self._closing = True
        self._heartbeat(force=True)
        self.close()
        return self.engine.public_summary()

    def write_summary(self):
        path = self.state_dir / "public_summary.json"
        path.write_bytes(canonical_json(self.engine.public_summary()))

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.score_pool.shutdown(wait=False, cancel_futures=True)
        self.backend.close()  # stops servers and training children first, so the waits below are short
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.score_pool.shutdown(wait=True)
        self.draw_log.close()


def replay(state_dir) -> dict:
    root = Path(state_dir)
    records = read_journal(root / "journal.jsonl")
    start = next(record for record in records if record.kind == "cont_config")
    config = ContinuousConfig(**start.data["config"])
    expected = [r.data | {"kind": r.kind} for r in records if r.kind in ("seat_removed", "crown_continuous", "king_reset")]
    engine = DecisionEngine(config, start.data["gpus"], initial_model=start.data["king_model"],
                            initial_version=start.data["head_version"], params=Params.from_dict(start.data["params"]),
                            clock=lambda: 0)
    started = {}
    for record in records:
        if record.kind == "seat_serving":
            row = record.data
            batch = Batch(row["batch_id"], row["hotkey"], row["uid"], row["queue_pos"], row["lora_hash"])
            started[batch.batch_id] = (batch, row)
    rows = read_draws(root / "draws")
    by_draw = {}
    for row in rows:
        by_draw.setdefault(row["draw"], []).append(row)
    actual = []
    recorded_hash = start.data.get("config_hash")
    def emit(kind, data):
        if kind in ("seat_removed", "crown_continuous", "king_reset"):
            # A journal written before a config key existed recorded its own hash; replay states that one.
            actual.append(data | {"kind": kind} | ({"config_hash": recorded_hash} if recorded_hash else {}))
    engine.emit = emit
    retired = set()
    for draw, group in sorted(by_draw.items()):
        engine.draw = draw
        for batch, row in sorted(started.values(), key=lambda pair: pair[1]["join"]):
            if row["join"] == draw and batch.batch_id not in retired:
                engine.add_seat(batch, row["gpu"], cursor=draw - 1, recite_share=row.get("recite_share", 0),
                                lora_hash=row["lora_hash"], kl=row.get("kl"), gates=row.get("gate"))
        for row in group:
            if row["model"] == engine.king_model:
                engine.record_king(row)
        for seat in list(engine.seats.values()):
            own = next((row for row in group if row["model"] == seat.batch.batch_id and row["generation"] == engine.generation), None)
            pair = engine.pair_for(seat, draw)
            if own is not None and pair and own.get("excluded"):
                seat.cursor = draw + 1
                seat.excluded += 1
                continue
            if own is not None and pair and (own.get("void") or any(king.get("void") for king in pair)):
                seat.cursor = draw + 1
                continue
            if own is not None and pair:
                before = seat.test.n
                engine.update(seat, own, *pair)
                if seat.batch.batch_id not in engine.seats:
                    retired.add(seat.batch.batch_id)
        for seat in engine.signals():
            retired.add(seat.batch.batch_id)
            engine.crown(seat)
            break
        engine.pending_king.pop(draw, None)
    if actual != expected:
        raise AssertionError({"expected": expected, "actual": actual})
    return {"ok": True, "decisions": len(actual), "public_summary": engine.public_summary()}
