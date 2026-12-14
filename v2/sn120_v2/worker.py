"""One box: train each leased batch, then score null M and every LoRA, look by look.

``LocalRunner`` is the ``RoundRunner`` for a box. It calls a ``Trainer`` and
an ``Evaluator`` and returns a sealed ``BoxResult``. It never picks the
winner: it only reports outcomes. The controller judges them.

Rules it keeps:

* One failing batch must not take the box down. A training failure is tried
  again, then that entry becomes ``no_decision`` and the others go on.
* Batches train at the same time, each on its own slot of GPUs. With more
  batches than slots, a batch waits for a free slot.
* The trainer is closed before evaluation starts, so its GPUs are free.
* Null M is scored in every look on the same tasks. Sample 0 shares the
  LoRA seeds; additional king-only samples use their own seeds.
* The round's time limit is hard. It cuts every look, the first one too:
  - Training has its own time, ``train_time_budget_s`` from the lease. At its
    end no new training starts and every job that still runs is stopped, so
    the scoring always starts on time. A batch that had the whole time in its
    first try and was still training is ``timed_out``: charged, it cannot win
    and is not paid. A batch that the box gave less time (a late start, or a
    try after a failed one) is ``not_trained``: not charged, first in the next
    round, and no failure is counted for its seat.
  - Past the limit the box starts no new chunk of tasks, and a chunk that
    still runs is not used. What is scored by then is the whole test.
  - A LoRA with fewer scored tasks than the first look at the limit is
    ``not_scored``: not charged, first in the next round, and no failure is
    counted for its seat.
"""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Callable

from . import layout
from .errors import BatchRejected, ContractError, InfraError
from .judging import drop_at_look, score_entry
from .sampling import train_seed
from .seams import Evaluator, Trainer
from .types import (
    NO_DECISION,
    NOT_RUN,
    NOT_SCORED,
    NOT_TRAINED,
    NULL_MODEL,
    SCORED,
    SKIP,
    TIMED_OUT,
    BoxResult,
    Entry,
    EntryResult,
    EvalChunk,
    EvalRequest,
    LoRAArtifact,
    RoundTicket,
    TrainRequest,
)

# A pass of the box started "at the lease" when it started at most this long after the start of the lease. Only then
# did a batch of the first group have the whole training time. A pass that started later (run started again in the
# round, or the round ran again under the same lease) gave it less: a batch that does not finish is then not_trained,
# and nothing is counted. A normal pass starts a few seconds after the lease: the controller writes the ticket, the
# journal record and the public files in between. The weight hash and the downloads come after the start of the pass.
AT_THE_LEASE_S = 120


def gpu_slots(n_gpus: int, n_batches: int) -> list[tuple[int, ...]]:
    """Split the box's GPUs into equal slots of floor(n_gpus / batches) GPUs, at least one GPU each."""
    per_lora = max(1, n_gpus // max(1, n_batches))
    return [tuple(range(start, start + per_lora)) for start in range(0, n_gpus - per_lora + 1, per_lora)]


class LocalRunner:
    def __init__(
        self, trainer: Trainer, evaluator: Evaluator, clock: Callable[[], int], image_digest: str, attempts: int = 3, poll_s: float = 1.0
    ) -> None:
        self.trainer, self.evaluator = trainer, evaluator
        self.clock, self.image_digest, self.attempts, self.poll_s = clock, image_digest, attempts, poll_s

    def run(self, ticket: RoundTicket) -> BoxResult:
        started, params = self.clock(), ticket.params
        # Two times, both counted from the lease. ``limit``: the box stops scoring, early enough that judging and
        # promotion still fit inside the round's time limit. ``train_end``: the end of the training time.
        limit = min(ticket.expires_at, ticket.issued_at + params.round_time_limit_s) - params.promote_reserve_s
        train_end = min(limit, ticket.issued_at + params.train_time_budget_s)
        reports = self._train_all(ticket, train_end, at_the_lease=started - ticket.issued_at <= AT_THE_LEASE_S)
        trained = {pos: report for pos, report in reports.items() if isinstance(report, LoRAArtifact)}
        train_done = self.clock()
        null, scored, dropped, stopped = self._evaluate(ticket, trained, limit) if trained else ((), {}, {}, False)
        parent, parent_error = self._score_parent(ticket, limit) if ticket.parent is not None else ((), "")
        if ticket.parent is not None and not parent and any(len(text.rstrip(NOT_RUN)) != len(ticket.draw.task_ids) for text in null):
            parent, parent_error = (), "the new-head null did not complete the full fresh draw"
        first_look = params.look_sizes(len(ticket.draw.task_ids))[0]
        n_scored = len(null[0].rstrip(NOT_RUN)) if null else 0
        entries = []
        for entry in ticket.entries:
            report = reports[entry.queue_pos]
            if isinstance(report, LoRAArtifact) and stopped and n_scored < first_look:
                reason = f"the round's time limit ended the scoring after {n_scored} tasks, before the first look of {first_look}"
                report = EntryResult(entry.queue_pos, NOT_SCORED, reason=reason)
            elif isinstance(report, LoRAArtifact):
                report = EntryResult(entry.queue_pos, SCORED, lora=report, outcomes=scored[entry.queue_pos], eliminated_at_look=dropped.get(entry.queue_pos))
            entries.append(report)
        finished = self.clock()
        return BoxResult(
            round_id=ticket.round_id,
            lease_id=ticket.lease_id,
            box_id=ticket.box_id,
            ticket_digest=ticket.digest(),
            head_version_id=ticket.head.version_id,
            image_digest=self.image_digest,
            null_outcomes=null if any(entry.status == SCORED for entry in entries) else (),
            entries=tuple(entries),
            started_at=started,
            finished_at=finished,
            stopped_at_limit=stopped,
            phase_s={"training": train_done - started, "evaluation": finished - train_done},
            parent_outcomes=parent,
            parent_error=parent_error,
        )

    def _score_parent(self, ticket: RoundTicket, deadline: int) -> tuple[tuple[str, ...], str]:
        """Parent-only infrastructure is fail-soft: candidates keep their ordinary sealed result."""
        if ticket.parent is None:
            return (), ""
        score = getattr(self.evaluator, "score_parent", None)
        if score is None:
            return (), "parent scoring is unavailable in this evaluator"
        try:
            outcome = score(ticket, deadline)
            return ((outcome,) if isinstance(outcome, str) else tuple(outcome)), ""
        except Exception as exc:  # noqa: BLE001 - a parent failure is confirmation no_decision, never a lease failure
            return (), f"parent scoring failed: {type(exc).__name__}: {exc}"

    def _train_all(self, ticket: RoundTicket, train_end: int, at_the_lease: bool) -> dict[int, EntryResult | LoRAArtifact]:
        """Train the batches in queue order until ``train_end``, as many at a time as there are GPU slots.

        Returns one report per queue position. At ``train_end`` every job that
        still runs is stopped, so the scoring always starts on time.
        ``at_the_lease``: this pass started at the lease (``AT_THE_LEASE_S``).
        """
        slots = gpu_slots(ticket.params.n_gpus, len(ticket.entries))
        free: queue.SimpleQueue[tuple[int, ...]] = queue.SimpleQueue()
        for slot in slots:
            free.put(slot)

        def one(index: int, entry: Entry) -> EntryResult | LoRAArtifact:
            slot = free.get()
            try:
                # In a pass that started at the lease, the first batches start at the lease: each has the whole training time.
                return self._train(ticket, entry, slot, train_end, whole_time=at_the_lease and index < len(slots))
            finally:
                free.put(slot)

        try:
            with ThreadPoolExecutor(len(slots)) as threads:
                jobs = [threads.submit(one, index, entry) for index, entry in enumerate(ticket.entries)]
                running = set(jobs)
                while running:
                    _, running = wait(running, timeout=self.poll_s)
                    if running and self.clock() >= train_end:
                        self.trainer.close()  # the training time is over: stop every job that still runs
                reports = [job.result() for job in jobs]
        finally:
            self.trainer.close()
        return {entry.queue_pos: report for entry, report in zip(ticket.entries, reports)}

    def _train(
        self, ticket: RoundTicket, entry: Entry, gpu_ids: tuple[int, ...], train_end: int, whole_time: bool
    ) -> EntryResult | LoRAArtifact:
        if self.clock() >= train_end:
            return EntryResult(entry.queue_pos, NOT_TRAINED, reason="the training time of the round ended before this batch could start")
        request = TrainRequest(
            round_id=ticket.round_id,
            head=ticket.head,
            entry=entry,
            params=ticket.params,
            seed=train_seed(ticket.draw.round_seed, entry.batch.batch_sha256, ticket.params.train_seed_scope),
            gpu_ids=gpu_ids,
            out_prefix=layout.pending_lora_prefix(ticket.round_id, ticket.lease_id, entry.queue_pos),
        )
        reason = ""
        for attempt in range(1, self.attempts + 1):
            try:
                return self.trainer.train(request)
            except BatchRejected as exc:
                return EntryResult(entry.queue_pos, SKIP, reason=f"batch rejected at train time: {exc}", attempts=attempt)
            except InfraError as exc:
                reason = str(exc)
            # The time the try ended. The trainer gives the same error for a job that the end of the training time
            # stopped and for a job that died on its own. The box stops jobs only at or after ``train_end``, so a try
            # that ended before it died on its own: an infrastructure failure, tried again. One that ended at or
            # after it was still training when the time ended.
            ended = self.clock()
            if ended >= train_end and whole_time and attempt == 1:
                # The batch had the whole training time in one try and was still training at its end: the miner's
                # fault. Charged, cannot win, not paid. After a try that failed, the box took part of the time from
                # the batch: then it is not_trained, and nothing is counted.
                reason = f"the batch had the whole training time ({ticket.params.train_time_budget_s} s from the lease) and was still training at its end"
                return EntryResult(entry.queue_pos, TIMED_OUT, reason=reason, attempts=attempt)
            if ended >= train_end:
                return EntryResult(entry.queue_pos, NOT_TRAINED, reason="the training time of the round ended while this batch trained", attempts=attempt)
        # A training job that failed is not counted for the seat (EntryResult.counted_for_seat): the cause can be the box.
        return EntryResult(entry.queue_pos, NO_DECISION, reason=f"training failed {self.attempts} times: {reason}", attempts=self.attempts)

    def _look(self, request: EvalRequest) -> EvalChunk | None:
        """One chunk of tasks, or None when it failed after the deadline: an unfinished chunk is never used."""
        models = {NULL_MODEL} | {lora.lora_hash for lora in request.loras}
        reason = ""
        from .gpu.evaluator import RolloutTimeout

        for _ in range(self.attempts):
            try:
                chunk = self.evaluator.evaluate(request)
            except InfraError as exc:
                if isinstance(exc, RolloutTimeout):
                    raise
                if self.clock() >= request.deadline:
                    return None
                reason = str(exc)
                continue
            if chunk.task_ids != request.task_ids or set(chunk.outcomes) != models or chunk.image_digest != self.image_digest:
                raise ContractError("the evaluator answered another request than the one it was given")
            return chunk
        raise InfraError(f"evaluation failed {self.attempts} times: {reason}")

    def _evaluate(self, ticket: RoundTicket, trained: dict[int, LoRAArtifact], deadline: int):
        """Stream all tasks; keep only complete blocks and exact look prefixes."""
        params, draw = ticket.params, ticket.draw
        n, samples = len(draw.task_ids), params.samples_per_task
        null_samples = params.null_samples
        confirmation_needed = ticket.parent is not None
        null = [""] * null_samples
        scored = {pos: [""] * samples for pos in trained}
        dropped: dict[int, int] = {}
        alive, stopped = set(sorted(trained)), False
        names = {trained[pos].lora_hash: pos for pos in trained}
        looks = params.look_sizes(n)
        block = params.eval_chunk_tasks
        stream = getattr(self.evaluator, "stream", None)
        try:
            if stream is None:
                return self._evaluate_blocks(ticket, trained, deadline)

            def result(model: str, sample: int, index: int, code: str) -> None:
                # Speculative results of a dropped LoRA are never reported.
                if model != NULL_MODEL and names[model] in dropped:
                    return
                strings = null if model == NULL_MODEL else scored[names[model]]
                current = strings[sample]
                if index < len(current):
                    if current[index] != code:
                        raise ContractError("a retried rollout disagrees with the outcome already scored")
                    return
                if index != len(current):
                    raise ContractError("the evaluator sent outcomes outside the ordered stream")
                strings[sample] = current + code

            def eliminated(model: str) -> bool:
                return model != NULL_MODEL and names[model] in dropped

            def judge_looks() -> None:
                for look, stop in enumerate(looks[:-1]):
                    if any(len(text) < stop for text in null):
                        break
                    for pos in list(alive):
                        if (pos, look) in pending_looks or any(len(text) < stop for text in scored[pos]):
                            continue
                        pending_looks.add((pos, look))
                        exact = tuple(text[:stop] for text in scored[pos])
                        if drop_at_look(score_entry(draw.weights, null, exact, params), look, n, params):
                            alive.remove(pos)
                            dropped[pos] = look
                            scored[pos][:] = [text[:stop] for text in scored[pos]]

            judged_result = result
            pending_looks: set[tuple[int, int]] = set()

            def result_and_judge(model: str, sample: int, index: int, code: str) -> None:
                judged_result(model, sample, index, code)
                judge_looks()

            request = EvalRequest(ticket.round_id, ticket.head, tuple(trained[pos] for pos in sorted(trained)), draw.task_ids, draw.round_seed, 0, params, deadline, len(ticket.entries))
            reason = ""
            from .gpu.evaluator import RolloutTimeout

            for attempt in range(self.attempts):
                try:
                    if attempt:
                        pending_looks.clear()
                    if self.clock() >= deadline:
                        stopped = True
                        break
                    if self.clock() >= deadline or (not alive and not confirmation_needed):
                        stopped = self.clock() >= deadline
                        break
                    completed = stream(request, result_and_judge, eliminated, lambda: not alive and not confirmation_needed)
                    if not alive and not confirmation_needed:
                        completed = len(null[0])
                    if not alive:
                        completed = len(null[0])
                    # A completed stream can stop short because every LoRA
                    # dropped. Only a clock cut is stopped_at_limit.
                    stopped = self.clock() >= deadline and completed < n
                    break
                except InfraError as exc:
                    if isinstance(exc, RolloutTimeout):
                        raise
                    if self.clock() >= deadline:
                        stopped = True
                        break
                    reason = str(exc)
                    if attempt + 1 == self.attempts:
                        raise InfraError(f"evaluation failed {self.attempts} times: {reason}") from exc
            # Discard an unfinished deadline block, including speculation
            # beyond the latest look. A dropped entry keeps its exact look.
            common = len(null[0])
            for sample in range(samples):
                for pos in alive:
                    common = min(common, len(scored[pos][sample]))
            for sample in range(null_samples):
                common = min(common, len(null[sample]))
            common = (common // block) * block
            if stopped:
                null[:] = [text[:common] for text in null]
                for pos in alive:
                    scored[pos][:] = [text[:common] for text in scored[pos]]
            elif not alive and not confirmation_needed:
                last_look = max(dropped.values(), default=-1)
                keep = looks[last_look] if last_look >= 0 else 0
                null[:] = [text[:keep] for text in null]
        finally:
            self.evaluator.close()
        pad = lambda strings: tuple(text + NOT_RUN * (n - len(text)) for text in strings)
        return pad(null), {pos: pad(strings) for pos, strings in scored.items()}, dropped, stopped

    def _evaluate_blocks(self, ticket: RoundTicket, trained: dict[int, LoRAArtifact], deadline: int):
        """Compatibility seam for simulators without the streaming protocol."""
        params, draw = ticket.params, ticket.draw
        n, samples = len(draw.task_ids), params.samples_per_task
        null_samples = params.null_samples
        null = [""] * null_samples
        scored = {pos: [""] * samples for pos in trained}
        dropped: dict[int, int] = {}
        alive, start, stopped = sorted(trained), 0, False
        for look, stop in enumerate(params.look_sizes(n)):
            while start < stop and not stopped:
                if self.clock() >= deadline:
                    stopped = True
                    break
                end = min(stop, start + params.eval_chunk_tasks)
                loras = tuple(trained[pos] for pos in alive)
                chunk = self._look(EvalRequest(ticket.round_id, ticket.head, loras, draw.task_ids[start:end], draw.round_seed, look, params, deadline, len(ticket.entries)))
                if chunk is None:
                    stopped = True
                    break
                for sample in range(null_samples):
                    null[sample] += chunk.outcomes[NULL_MODEL][sample]
                for sample in range(samples):
                    for pos in alive:
                        scored[pos][sample] += chunk.outcomes[trained[pos].lora_hash][sample]
                start = end
            if stopped:
                break
            for pos in list(alive):
                if drop_at_look(score_entry(draw.weights, null, scored[pos], params), look, n, params):
                    alive.remove(pos)
                    dropped[pos] = look
            if not alive and ticket.parent is None:
                break
        pad = lambda strings: tuple(text + NOT_RUN * (n - len(text)) for text in strings)
        return pad(null), {pos: pad(strings) for pos, strings in scored.items()}, dropped, stopped
