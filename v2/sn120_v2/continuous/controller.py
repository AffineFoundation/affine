"""Local controller and auditable replay. No production writer is constructed."""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from ..canonical import canonical_json, sha256_hex
from ..journal import Journal, read_journal
from ..params import Params
from ..sampling import rollout_seed
from ..store import LocalStore
from .config import ContinuousConfig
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
        self.backend.work_dir = self.state_dir
        if hasattr(self.backend, "gpus"):
            self.backend.gpus = list(gpus)
        if hasattr(self.backend, "restore_journal"):
            self.backend.restore_journal(read_journal(self.state_dir / "journal.jsonl"))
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
            self.journal.append("seat_trained", report, self.clock())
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
            self.engine.gpus.release(gpu)
            return batch, gpu, head_version, gate.get("recite_share", 0.0), merged, gate.get("kl"), gate
        except Exception as exc:
            # Infrastructure is a local test failure; preserve its type in the local journal.
            self.journal.append("seat_removed", {"batch_id": batch.batch_id, "gpu": gpu, "reason": "infra", "error_type": type(exc).__name__}, self.clock())
            self.backend.release(gpu)
            self.engine.gpus.release(gpu)
            return None

    def _start_training(self):
        while self.pending and self.engine.gpus.free:
            gpu = self.engine.gpus.free[0]
            batch = self.pending.pop(0)
            self.engine.gpus.assign(gpu, "training", batch.batch_id)
            self.training[self.executor.submit(self._train, batch, gpu, self.engine.head_version)] = gpu

    def _finish_training(self, wait_one=False):
        if not self.training:
            return
        done, _ = wait(self.training, timeout=None if wait_one else 0, return_when=FIRST_COMPLETED)
        for future in done:
            self.training.pop(future)
            result = future.result()
            if result is None:
                continue
            batch, gpu, head, recite, merged, kl, gate = result
            if hasattr(self.backend, "mark_served"):
                self.backend.mark_served(batch.batch_id)
            seat = self.engine.add_seat(batch, gpu, cursor=self.engine.draw, recite_share=recite,
                                        lora_hash=batch.lora_hash, kl=kl, gates=gate)
            self.journal.append("seat_serving", seat.identity() | {"head_version": head, "join": seat.join, "merged": merged, "kl": kl, "gate": gate}, self.clock())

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
            self.draw_log.append(row)
            if model == self.engine.king_model:
                self.engine.record_king(row)
        decisions = []
        for seat in seats:
            row = next(self._row(draw, task_id, sample, model, version, gpu, outcome, generation, anchor)
                       for (gpu, sample, model, version, generation), outcome in results if model == seat.batch.batch_id)
            pair = self.engine.pair_for(seat, draw)
            if pair is not None:
                decisions.append(self.engine.update(seat, row, *pair))
        for seat in self.engine.signals():
            decisions.append(self.engine.crown(seat))
            break
        # Completed generation draws are no longer needed for pairing; raw rows remain durable.
        return decisions

    def run(self, *, max_draws=None, until_empty=True):
        limit = self.config.task_cap if max_draws is None else max_draws
        while (self.pending or self.training or self.engine.seats or not until_empty) and (max_draws is None or self.engine.draw + 1 < max_draws):
            self._start_training()
            self._finish_training(wait_one=not self.engine.seats)
            if self.engine.seats:
                self._one_draw()
            self._finish_training()
        self._start_training()
        self._finish_training(wait_one=bool(self.training))
        self.write_summary()
        self.close()
        return self.engine.public_summary()

    def write_summary(self):
        path = self.state_dir / "public_summary.json"
        path.write_bytes(canonical_json(self.engine.public_summary()))

    def close(self):
        self.executor.shutdown(wait=True)
        self.backend.close()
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
    def emit(kind, data):
        if kind in ("seat_removed", "crown_continuous", "king_reset"):
            actual.append(data | {"kind": kind})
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
