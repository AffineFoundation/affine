"""Incremental king-box rows with an exact-head consumer adapter.

Only outcome codes and measurements are persisted; prompts, completions and
answers never enter the row journal or complete bank. The existing production
external box owns engine admission, priority, rollout seeds and math grading.
The offline sampler uses that grader; the AV workflow may instead grade the
row store and publish its complete bank through the same consumer adapter.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Callable, Iterable

from ..canonical import canonical_json, is_sha256, sha256_hex
from ..errors import ConfigError, InfraError
from .pooled import PoolIdentity, PoolSample, PoolSnapshot, dedupe_samples, merge_jsonl


class StreamingKingBank:
    """Deduplicate rows by (head, task, global sample), publishing each atomically."""

    def __init__(self, job, draw, identity: PoolIdentity, root: str | Path):
        self.job, self.draw, self.identity = job, draw, identity
        self.root = Path(root) / identity.head_hash
        self.rows: dict[tuple[str, int], PoolSample] = {}
        recovered = merge_jsonl(self.root.glob("rows/*.jsonl"), identity)
        for row in recovered:
            self.publish(row)

    @property
    def bank_path(self) -> Path:
        return self.root / "bank.json"

    def publish(self, row: PoolSample) -> None:
        if row.head_hash != self.identity.head_hash or row.task_id not in self.draw.task_ids:
            raise ConfigError("streamed king row belongs to another head or draw")
        key = row.task_id, row.sample_idx
        previous = self.rows.get(key)
        if previous is not None:
            if previous != row:
                raise ConfigError("streamed king rows disagree at one task and sample index")
            return
        self.rows[key] = row
        directory = self.root / "rows"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{row.pod_id}.jsonl"
        with path.open("a", encoding="utf-8") as output:
            output.write(canonical_json(row.to_dict()).decode() + "\n")
            output.flush()
            os.fsync(output.fileno())
        # This file is complete at each replacement, even while deeper rows are
        # still arriving. read_king_bank rejects it until the consumer's draw is
        # covered, while read_rows can consume prefixes immediately.
        from .runner import king_bank
        outcomes = []
        for sample in sorted({row.sample_idx for row in self.rows.values()}):
            if all((task, sample) in self.rows for task in self.draw.task_ids):
                outcomes.append("".join("P" if self.rows[task, sample].reward == 1 else
                                        "C" if self.rows[task, sample].capped else "F"
                                        for task in self.draw.task_ids))
        self._replace("bank.json", canonical_json(king_bank(self.job, self.draw, outcomes)) + b"\n")
        snapshot = PoolSnapshot(self.identity.head_hash, tuple(self.rows.values()))
        self._replace("snapshot.json", canonical_json(snapshot.to_dict()) + b"\n")

    def _replace(self, name: str, raw: bytes) -> None:
        destination = self.root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, destination)


def read_rows(path: str | Path, identity: PoolIdentity, draw) -> PoolSnapshot:
    """Read complete, eligible streamed rows; never treat missing rows as failures."""
    directory = Path(path)
    if directory.is_file() and directory.name == "snapshot.json":
        snapshot = PoolSnapshot.from_json(directory.read_bytes())
        if snapshot.head_hash != identity.head_hash or any(row.head_hash != identity.head_hash for row in snapshot.rows):
            raise ConfigError("streamed king snapshot belongs to another head")
        rows = dedupe_samples(snapshot.rows)
    else:
        rows = merge_jsonl(directory.glob("rows/*.jsonl"), identity)
    tasks = set(draw.task_ids)
    return PoolSnapshot(identity.head_hash, tuple(row for row in rows if row.task_id in tasks))


def _complete_bank_rows(path: Path, identity: PoolIdentity, draw) -> tuple[PoolSample, ...]:
    """Validate AV's complete bank before adapting its exact-seed measurements."""
    import json
    from ..canonical import digest
    from ..types import OUTCOME_CODES
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("king bank must be a JSON document")
    outcomes = tuple(data.get("null_outcomes") or ())
    if (data.get("schema") != "sn120-liquid-king-bank-v1"
            or data.get("head_version_id") != identity.head_hash
            or data.get("draw_digest") != digest(draw.to_dict())
            or any(len(text) != len(draw.task_ids) or any(code not in OUTCOME_CODES for code in text)
                   for text in outcomes)):
        raise ConfigError("king bank does not match the streamed evidence identity and draw")
    if not outcomes:
        return ()  # StreamingKingBank publishes an empty partial bank.
    return tuple(PoolSample(task, sample, float(code == "P"), 0, code == "C",
                            identity.head_hash, identity.sampling_params_digest,
                            identity.vllm_version, identity.image_digest,
                            "king-box", "king-box", identity.weights_sha256)
                 for sample, text in enumerate(outcomes)
                 for task, code in zip(draw.task_ids, text))


class KingBoxExchange:
    """No-network consumer callback; training overlaps the box's streamed output."""

    def __init__(self, path: str | Path, identity: PoolIdentity, draw):
        self.path, self.identity, self.draw = Path(path), identity, draw
        self.rows: dict[tuple[str, int], PoolSample] = {}

    def __call__(self, rows: Iterable[PoolSample] = ()) -> PoolSnapshot:
        if tuple(rows):
            raise ConfigError("kingbox consumers cannot publish local king rows")
        snapshot = self._read()
        for row in snapshot.rows:
            key = row.task_id, row.sample_idx
            previous = self.rows.get(key)
            if previous is not None and previous != row:
                raise ConfigError("streamed king rows disagree at one task and sample index")
            self.rows[key] = row
        return PoolSnapshot(self.identity.head_hash, tuple(self.rows.values()))

    def _read(self) -> PoolSnapshot:
        if not self.path.exists():
            return PoolSnapshot(self.identity.head_hash, ())
        if self.path.is_file():
            if self.path.name == "snapshot.json":
                return read_rows(self.path, self.identity, self.draw)
            return PoolSnapshot(self.identity.head_hash,
                                _complete_bank_rows(self.path, self.identity, self.draw))
        if not self.path.is_dir():
            raise ConfigError("kingbox evidence must be a bank file or stream directory")
        bank = self.path / "bank.json"
        if bank.is_file():
            return PoolSnapshot(self.identity.head_hash,
                                _complete_bank_rows(bank, self.identity, self.draw))
        return read_rows(self.path, self.identity, self.draw)


def sample_external_stream(job, work: Path, store: Path, *, built=None,
                           frontier_path: Path | None = None,
                           scorer_active: Callable[[], bool] = lambda: False,
                           max_claims: int | None = None,
                           max_depth: int | None = None, stop: Callable[[], bool] = lambda: False,
                           sleep: Callable[[float], None] = __import__("time").sleep,
                           poll_s: float = 0.1) -> PoolSnapshot:
    """Stream production-graded rows; no new rollout, seed, priority or grader contract."""
    from .kingbox import box_job
    job = box_job(job)
    job = dataclasses.replace(job, pod_id="king-box", runner_id="king-box")
    if job.king_samples_per_task < 1 or job.king_max_depth < job.king_samples_per_task:
        raise ConfigError("king-box streaming needs a bounded positive sample schedule")
    if len(job.task_schedule) > 4000:
        raise ConfigError("external king box samples the bounded 4000-task schedule")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    from ..gpu.plan import install_digest
    from .kingbox import (KING_MAX_INFLIGHT, BoxPlanner, coverage_counts,
                          external_box_parts, external_endpoints)
    from .kingworker import king_ticket
    from .pooled import sampling_params_digest
    from ..gpu.solo import NEEDED_RETRIES
    from ..types import EvalRequest, NULL_MODEL
    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    contract, draw, ticket = king_ticket(job)
    identity = PoolIdentity(contract.head.version_id, sampling_params_digest(contract.params),
                            job.vllm_version, install_digest(), contract.head.base_hash)
    bank = StreamingKingBank(job, draw, identity, store)
    evaluator = (built or external_box_parts(Path(work))).evaluator
    reset = getattr(getattr(evaluator, "http", None), "reset", None)
    if reset is not None:
        reset()
    if built is not None:
        for url in external_endpoints():
            evaluator.http.check(url, 30.0)
    evaluator.capture = None
    evaluator._solo_clients = KING_MAX_INFLIGHT
    original_rollout = evaluator._rollout
    tokens = {}

    def rollout(request, url, key, written):
        measured = []
        reply = original_rollout(request, url, key, measured)
        if reply is not None and measured:
            tokens[key] = measured[-1][0]
            written.extend(measured)
        return reply

    request = EvalRequest(ticket.round_id, ticket.head, (), draw.task_ids, draw.round_seed,
                          0, ticket.params, 0, 0)
    planner = BoxPlanner(draw.task_ids, bank.rows.values(), target=job.king_samples_per_task,
                         max_depth=job.king_max_depth if max_depth is None else max_depth)
    urls = external_endpoints()
    futures: dict[Future, tuple[str, int, int]] = {}
    inflight = {url: 0 for url in urls}
    tries: dict[tuple[str, int, int], int] = {}
    frontier_started = frontier_path.stat().st_mtime_ns if frontier_path and frontier_path.exists() else 0
    claims, written = 0, []
    def frontier() -> int:
        if frontier_path is None or frontier_path.stat().st_mtime_ns == frontier_started:
            return len(draw.task_ids)
        try:
            value = int(frontier_path.read_text(encoding="ascii"))
        except (OSError, ValueError):
            return len(draw.task_ids)
        if not 0 <= value <= len(draw.task_ids):
            raise ConfigError("king-box challenger frontier must fit its schedule")
        return min(len(draw.task_ids), value + 1)
    try:
        with ThreadPoolExecutor(KING_MAX_INFLIGHT * 8) as executor:
            while futures or (not stop() and (max_claims is None or claims < max_claims)):
                tasks = draw.task_ids[:frontier()]
                planner.task_ids = tasks
                planner.counts = coverage_counts(bank.rows.values(), tasks)
                planner.set_scorer_active(scorer_active())
                capacity = 0 if stop() else KING_MAX_INFLIGHT * 8 - len(futures)
                if max_claims is not None:
                    capacity = min(capacity, max_claims - claims)
                for position, sample in planner.claims(capacity):
                    url = urls[position % len(urls)]
                    if inflight[url] >= KING_MAX_INFLIGHT:
                        break
                    key = NULL_MODEL, sample, position
                    futures[executor.submit(rollout, request, url, key, written)] = key
                    inflight[url] += 1
                    claims += 1
                if not futures:
                    if stop() or (max_claims is not None and claims >= max_claims):
                        break
                    if not planner.claims(1) and len(tasks) == len(draw.task_ids):
                        break
                    sleep(poll_s)
                    continue
                done, _ = wait(tuple(futures), timeout=poll_s, return_when=FIRST_COMPLETED)
                jobs, replies = [], []
                for future in done:
                    key = futures.pop(future)
                    inflight[urls[key[2] % len(urls)]] -= 1
                    try:
                        reply = future.result()
                    except Exception:
                        planner.release([(key[2], key[1])])
                        raise
                    if reply is None:
                        if tries.get(key, 0) >= NEEDED_RETRIES:
                            raise InfraError("king-box rollout exhausted production retry budget")
                        tries[key] = tries.get(key, 0) + 1
                        url = urls[key[2] % len(urls)]
                        futures[executor.submit(rollout, request, url, key, written)] = key
                        inflight[url] += 1
                        continue
                    jobs.append(key)
                    replies.append(reply)
                for key, code in evaluator._grade(request.task_ids, jobs, replies, request).items():
                    _, sample, position = key
                    row = PoolSample(draw.task_ids[position], sample, float(code == "P"), tokens.get(key, 0),
                                     code == "C", identity.head_hash, identity.sampling_params_digest,
                                     identity.vllm_version, identity.image_digest, job.pod_id, job.runner_id,
                                     identity.weights_sha256)
                    bank.publish(row)
                    planner.publish(row, position)
        return PoolSnapshot(identity.head_hash, tuple(bank.rows.values()))
    finally:
        close = getattr(evaluator, "close", None)
        if close is not None:
            close()


def head_bank_name(head_version_id: str) -> str:
    if not is_sha256(head_version_id):
        raise ConfigError("king bank head must be a sha256")
    return head_version_id[:8] + ".json"


def copy_current_bank(channel, pod_id: str, source: Path, *, remote_root: str = "/root/liq/kingbank") -> bool:
    """Optional node-local handoff; the canonical result still records the head."""
    if not source.is_file():
        return False
    destination = f"{remote_root}/{source.name}"
    channel.put_bytes(pod_id, destination, source.read_bytes())
    if sha256_hex(channel.read_bytes(pod_id, destination) or b"") != sha256_hex(source.read_bytes()):
        raise ConfigError("node king bank copy failed verification")
    return True


def main(argv=None) -> int:
    """Run one finite exact-seed sampling period from a validated king-box job."""
    import argparse
    import time
    from .schema import Job
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.kingstream", description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--frontier", type=Path)
    parser.add_argument("--period-s", type=int, default=4 * 3600)
    args = parser.parse_args(argv)
    if args.period_s < 1:
        raise ConfigError("king-box sampling period must be positive")
    deadline = time.monotonic() + args.period_s
    sample_external_stream(Job.from_json(args.job.read_bytes()), args.work, args.store,
                           frontier_path=args.frontier,
                           scorer_active=lambda: time.monotonic() >= deadline,
                           stop=lambda: time.monotonic() >= deadline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
