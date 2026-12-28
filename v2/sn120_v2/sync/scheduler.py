"""Evaluation scheduler supporting Layout A (static 1-model/GPU), Layout B (shared
multi-LoRA work-stealing), and Hybrid (grouped multi-LoRA), with:
- Fair-share dispatch on shared queues (prevents GPU starvation at high concurrency)
- Task-affinity bundling (routes all models for a task to the same GPU for prefix-cache hits)
- Longest-first tail-aware ordering using non-leaking length prediction
- Round-robin worker thread spawning + automatic RLIMIT_NOFILE raising
- Adaptive KV-aware concurrency control from /metrics
- Async process-pool grading (overlapped with GPU decode) or main-thread grading
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..gpu.evaluator import chat_body
from ..types import NULL_MODEL
from .config import (
    LAYOUT_HYBRID,
    LAYOUT_SHARED,
    LAYOUT_STATIC,
    QUEUE_INTERLEAVED,
    QUEUE_LONGEST_FIRST,
    QUEUE_MODEL_MAJOR,
    QUEUE_TASK_MAJOR,
    SyncConfig,
    VllmServeConfig,
)
from .draw import RoundDraw, TaskItem, predict_task_length_score
from .grading import GradeResult, GraderBackend, error_grade, final_answer
from .metrics import MetricsPoller, parse_prometheus_metrics
from .state import SyncStateStore
from .vllm_pool import ServerPoolProtocol, ensure_fd_limit


@dataclass(frozen=True)
class RolloutItem:
    model_id: str
    task_idx: int
    sample_idx: int
    task_id: str
    seed: int


@dataclass(frozen=True)
class RolloutOutcome:
    model_id: str
    task_idx: int
    sample_idx: int
    task_id: str
    code: str
    reward: float
    completion_tokens: int
    latency_s: float
    gpu_id: int
    cap_hit: bool
    rule: str


@dataclass(frozen=True)
class SchedulePlan:
    """Mapping of GPUs to LoRAs and rollout queues for a chosen layout."""

    layout: str
    gpu_loras: dict[int, dict[str, Path]]
    max_loras_per_gpu: int
    gpu_to_queue_idx: dict[int, int]
    queue_items: tuple[list[RolloutItem], ...]


@dataclass(frozen=True)
class EvalRunResult:
    """Outputs and telemetry from evaluating a round."""

    outcomes: dict[tuple[str, int, int], RolloutOutcome]
    completed_paired_tasks: int
    total_rollouts_planned: int
    total_rollouts_executed: int
    resumed_rollouts: int
    total_completion_tokens: int
    eval_wall_s: float
    grade_cpu_s: float
    tail_s: float
    per_gpu_wall_s: dict[int, float]
    per_gpu_rollouts: dict[int, int]
    per_gpu_tokens: dict[int, int]
    tok_per_s_total: float
    tok_per_s_per_gpu: float
    kv_metrics: dict[str, Any]
    budget_hit: bool
    effective_concurrency_per_gpu: dict[int, int]

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "completed_paired_tasks": self.completed_paired_tasks,
            "total_rollouts_planned": self.total_rollouts_planned,
            "total_rollouts_executed": self.total_rollouts_executed,
            "resumed_rollouts": self.resumed_rollouts,
            "total_completion_tokens": self.total_completion_tokens,
            "eval_wall_s": self.eval_wall_s,
            "grade_cpu_s": self.grade_cpu_s,
            "tail_s": self.tail_s,
            "per_gpu_wall_s": {str(k): v for k, v in sorted(self.per_gpu_wall_s.items())},
            "per_gpu_rollouts": {str(k): v for k, v in sorted(self.per_gpu_rollouts.items())},
            "per_gpu_tokens": {str(k): v for k, v in sorted(self.per_gpu_tokens.items())},
            "tok_per_s_total": self.tok_per_s_total,
            "tok_per_s_per_gpu": self.tok_per_s_per_gpu,
            "kv_metrics": self.kv_metrics,
            "budget_hit": self.budget_hit,
            "effective_concurrency_per_gpu": {
                str(k): v for k, v in sorted(self.effective_concurrency_per_gpu.items())
            },
        }


def build_chat_body(
    model: str,
    task: TaskItem,
    seed: int,
    vllm_cfg: VllmServeConfig,
) -> dict[str, Any]:
    """Reuse ``sn120_v2.gpu.evaluator.chat_body`` directly for exact request parity
    (including ``chat_template_kwargs={'enable_thinking': True}`` and live sampling params).
    """
    return chat_body(model, task.messages(), seed, vllm_cfg)  # type: ignore[arg-type]


def _order_items(
    models: Sequence[str],
    draw: RoundDraw,
    queue_order: str,
    already_done: Mapping[tuple[str, int, int], Any],
    *,
    history_lengths: Mapping[str, float] | None = None,
) -> list[RolloutItem]:
    items: list[RolloutItem] = []
    n_tasks = len(draw.tasks)
    k = draw.samples_per_task

    if queue_order == QUEUE_LONGEST_FIRST:
        # Sort tasks by descending non-leaking predicted length so 65k-token stragglers
        # start at t=0, while keeping all models grouped per task for prefix caching.
        task_indices = sorted(
            range(n_tasks),
            key=lambda j: (-predict_task_length_score(draw.tasks[j], history_lengths), j),
        )
        for sample_idx in range(k):
            for task_idx in task_indices:
                task_id = draw.tasks[task_idx].task_id
                seed = draw.seed_for(task_idx, sample_idx)
                for model_id in models:
                    if (model_id, task_idx, sample_idx) not in already_done:
                        items.append(RolloutItem(model_id, task_idx, sample_idx, task_id, seed))
    elif queue_order == QUEUE_TASK_MAJOR:
        # Prefix-cache optimal: all models run task 0 sample 0, then task 1 sample 0, ...
        for sample_idx in range(k):
            for task_idx in range(n_tasks):
                task_id = draw.tasks[task_idx].task_id
                seed = draw.seed_for(task_idx, sample_idx)
                for model_id in models:
                    if (model_id, task_idx, sample_idx) not in already_done:
                        items.append(RolloutItem(model_id, task_idx, sample_idx, task_id, seed))
    elif queue_order == QUEUE_MODEL_MAJOR:
        for model_id in models:
            for sample_idx in range(k):
                for task_idx in range(n_tasks):
                    if (model_id, task_idx, sample_idx) not in already_done:
                        task_id = draw.tasks[task_idx].task_id
                        seed = draw.seed_for(task_idx, sample_idx)
                        items.append(RolloutItem(model_id, task_idx, sample_idx, task_id, seed))
    elif queue_order == QUEUE_INTERLEAVED:
        # Interleave king with each challenger per task so wall-clock stops yield paired prefixes quickly.
        challengers = [m for m in models if m != NULL_MODEL]
        has_king = NULL_MODEL in models
        for task_idx in range(n_tasks):
            task_id = draw.tasks[task_idx].task_id
            for sample_idx in range(k):
                seed = draw.seed_for(task_idx, sample_idx)
                if has_king and (NULL_MODEL, task_idx, sample_idx) not in already_done:
                    items.append(RolloutItem(NULL_MODEL, task_idx, sample_idx, task_id, seed))
                for model_id in challengers:
                    if (model_id, task_idx, sample_idx) not in already_done:
                        items.append(RolloutItem(model_id, task_idx, sample_idx, task_id, seed))
    else:
        raise ValueError(f"unknown queue_order: {queue_order!r}")
    return items


def build_schedule_plan(
    *,
    config: SyncConfig,
    draw: RoundDraw,
    model_adapters: Mapping[str, Path],
    already_done: Mapping[tuple[str, int, int], Any] | None = None,
    history_lengths: Mapping[str, float] | None = None,
) -> SchedulePlan:
    """Build GPU-to-LoRA assignment and rollout queues for Layout A, B, or Hybrid."""
    done = already_done or {}
    challengers = list(model_adapters.keys())
    all_models = [NULL_MODEL, *challengers]
    n_gpus = config.n_gpus

    if config.layout == LAYOUT_STATIC:
        gpu_models: dict[int, list[str]] = {g: [] for g in range(n_gpus)}
        for idx, m in enumerate(all_models):
            gpu_models[idx % n_gpus].append(m)

        active_gpus = [g for g in range(n_gpus) if gpu_models[g]]
        gpu_loras: dict[int, dict[str, Path]] = {}
        queues: list[list[RolloutItem]] = []
        gpu_to_q: dict[int, int] = {}
        for q_idx, g in enumerate(active_gpus):
            models_here = gpu_models[g]
            gpu_loras[g] = {m: model_adapters[m] for m in models_here if m != NULL_MODEL}
            queues.append(
                _order_items(models_here, draw, config.queue_order, done, history_lengths=history_lengths)
            )
            gpu_to_q[g] = q_idx
        max_loras = max((len(v) for v in gpu_loras.values()), default=1)
        return SchedulePlan(
            layout=LAYOUT_STATIC,
            gpu_loras=gpu_loras,
            max_loras_per_gpu=max(1, max_loras),
            gpu_to_queue_idx=gpu_to_q,
            queue_items=tuple(queues),
        )

    if config.layout == LAYOUT_SHARED:
        gpu_loras = {g: dict(model_adapters) for g in range(n_gpus)}
        shared_q = _order_items(
            all_models, draw, config.queue_order, done, history_lengths=history_lengths
        )
        gpu_to_q = {g: 0 for g in range(n_gpus)}
        return SchedulePlan(
            layout=LAYOUT_SHARED,
            gpu_loras=gpu_loras,
            max_loras_per_gpu=max(1, len(challengers)),
            gpu_to_queue_idx=gpu_to_q,
            queue_items=(shared_q,),
        )

    if config.layout == LAYOUT_HYBRID:
        g_count = max(1, min(config.hybrid_groups, n_gpus, max(1, len(challengers))))
        group_gpus: list[list[int]] = [[] for _ in range(g_count)]
        for g in range(n_gpus):
            group_gpus[g % g_count].append(g)

        group_challengers: list[list[str]] = [[] for _ in range(g_count)]
        for idx, m in enumerate(challengers):
            group_challengers[idx % g_count].append(m)

        n_tasks = len(draw.tasks)
        k = draw.samples_per_task
        gpu_loras = {}
        gpu_to_q = {}
        queues = []
        for grp_idx in range(g_count):
            cands_here = group_challengers[grp_idx]
            loras_here = {m: model_adapters[m] for m in cands_here}
            for g in group_gpus[grp_idx]:
                gpu_loras[g] = dict(loras_here)
                gpu_to_q[g] = grp_idx

            items = _order_items(
                cands_here, draw, config.queue_order, done, history_lengths=history_lengths
            )
            king_items: list[RolloutItem] = []
            for sample_idx in range(k):
                for task_idx in range(grp_idx, n_tasks, g_count):
                    if (NULL_MODEL, task_idx, sample_idx) not in done:
                        king_items.append(
                            RolloutItem(
                                NULL_MODEL,
                                task_idx,
                                sample_idx,
                                draw.tasks[task_idx].task_id,
                                draw.seed_for(task_idx, sample_idx),
                            )
                        )
            queues.append(king_items + items)

        max_loras = max((len(v) for v in gpu_loras.values()), default=1)
        return SchedulePlan(
            layout=LAYOUT_HYBRID,
            gpu_loras=gpu_loras,
            max_loras_per_gpu=max(1, max_loras),
            gpu_to_queue_idx=gpu_to_q,
            queue_items=tuple(queues),
        )

    raise ValueError(f"unsupported layout: {config.layout!r}")


class _SharedWorkQueue:
    """Fair-share + optional task-affinity work-stealing queue shared by peer GPUs.

    - Fair-share rule: a GPU may only pop while its ``in_flight[gpu] < ceil(outstanding / n_peers)``
      (where ``outstanding = remaining_items + sum(peer_in_flight)``), ensuring all GPUs
      receive balanced work even when ``client_concurrency_per_gpu > total_items / n_gpus``.
    - Task-affinity rule (when enabled and ``n_task_bundles >= n_peers``): groups all
      models for the same ``(task_idx, sample_idx)`` into one bundle popped atomically
      into that GPU's local affinity buffer so all 7 models of a task hit the SAME GPU's
      prefix cache (turning 0% prefix-cache hit rate into ~85%).
    """

    def __init__(
        self,
        items: Sequence[RolloutItem],
        peers: Sequence[int],
        *,
        task_affinity: bool = True,
    ) -> None:
        self._peers = tuple(peers)
        self._lock = threading.Lock()
        self._in_flight: dict[int, int] = {g: 0 for g in self._peers}
        self._local_buf: dict[int, deque[RolloutItem]] = {g: deque() for g in self._peers}

        # Group contiguous items of the same (task_idx, sample_idx) into bundles if affinity enabled.
        bundles: list[list[RolloutItem]] = []
        if task_affinity and len(self._peers) > 1:
            for item in items:
                key = (item.task_idx, item.sample_idx)
                if bundles and (bundles[-1][0].task_idx, bundles[-1][0].sample_idx) == key:
                    bundles[-1].append(item)
                else:
                    bundles.append([item])
            # If fewer bundles than peers, fall back to item-level granularity so all GPUs get work.
            if len(bundles) < len(self._peers):
                bundles = [[item] for item in items]
        else:
            bundles = [[item] for item in items]

        self._bundles: deque[list[RolloutItem]] = deque(bundles)
        self._remaining_items: int = len(items)

    def remaining(self) -> int:
        with self._lock:
            return self._remaining_items + sum(len(b) for b in self._local_buf.values())

    def pop_for_gpu(self, gpu_id: int) -> tuple[RolloutItem | None, bool]:
        """Return ``(item, exhausted)``.

        If ``item is None`` and ``exhausted is False``, this GPU is temporarily above
        its fair share and should briefly yield so peer GPUs can claim their share.
        """
        with self._lock:
            local = self._local_buf[gpu_id]
            if local:
                item = local.popleft()
                self._in_flight[gpu_id] += 1
                return item, False

            if not self._bundles:
                return None, True

            n_peers = max(1, len(self._peers))
            total_local = sum(len(b) for b in self._local_buf.values())
            total_in_flight = sum(self._in_flight.values())
            outstanding = self._remaining_items + total_local + total_in_flight
            fair_share = max(1, math.ceil(outstanding / n_peers))

            if self._in_flight[gpu_id] >= fair_share:
                return None, False

            bundle = self._bundles.popleft()
            self._remaining_items -= len(bundle)
            first = bundle[0]
            if len(bundle) > 1:
                local.extend(bundle[1:])
            self._in_flight[gpu_id] += 1
            return first, False

    def mark_done(self, gpu_id: int) -> None:
        with self._lock:
            self._in_flight[gpu_id] = max(0, self._in_flight[gpu_id] - 1)


class AdaptiveConcurrencyController:
    """Dynamic per-GPU concurrency gate driven by vLLM ``/metrics`` KV usage & preemptions."""

    def __init__(
        self,
        gpus: Sequence[int],
        *,
        initial: int,
        minimum: int,
        maximum: int,
        adaptive: bool,
        kv_high_water: float = 0.88,
        kv_low_water: float = 0.75,
    ) -> None:
        self._adaptive = adaptive
        self._min = max(1, minimum)
        self._max = max(self._min, maximum)
        self._kv_high = kv_high_water
        self._kv_low = kv_low_water
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._limits: dict[int, int] = {g: max(self._min, min(self._max, initial)) for g in gpus}
        self._in_flight: dict[int, int] = {g: 0 for g in gpus}
        self._last_preempt: dict[int, float] = {g: 0.0 for g in gpus}

    def acquire(self, gpu_id: int, stop_event: threading.Event) -> bool:
        with self._cond:
            while self._in_flight[gpu_id] >= self._limits[gpu_id]:
                if stop_event.is_set():
                    return False
                self._cond.wait(timeout=0.05)
            self._in_flight[gpu_id] += 1
            return True

    def release(self, gpu_id: int) -> None:
        with self._cond:
            self._in_flight[gpu_id] = max(0, self._in_flight[gpu_id] - 1)
            self._cond.notify_all()

    def update_from_metrics(self, gpu_id: int, kv_usage: float, preemptions_total: float) -> int:
        with self._cond:
            cur = self._limits[gpu_id]
            if not self._adaptive:
                return cur
            prev_preempt = self._last_preempt.get(gpu_id, 0.0)
            self._last_preempt[gpu_id] = preemptions_total
            preempt_delta = preemptions_total - prev_preempt

            if preempt_delta > 0:
                new_lim = max(self._min, int(cur * 0.75))
            elif kv_usage > self._kv_high:
                new_lim = max(self._min, int(cur * 0.88))
            elif kv_usage < self._kv_low:
                step = max(8, int(cur * 0.12))
                new_lim = min(self._max, cur + step)
            else:
                new_lim = cur

            if new_lim != cur:
                self._limits[gpu_id] = new_lim
                self._cond.notify_all()
            return new_lim

    def snapshot_limits(self) -> dict[int, int]:
        with self._lock:
            return dict(self._limits)


def completed_paired_prefix(
    outcomes: Mapping[tuple[str, int, int], RolloutOutcome],
    models: Sequence[str],
    n_tasks: int,
    samples_per_task: int,
) -> int:
    """Return the largest ``M_complete <= n_tasks`` such that every task ``0..M_complete-1``
    has all ``samples_per_task`` outcomes present for ``null`` and every challenger model.
    """
    complete = 0
    for task_idx in range(n_tasks):
        ok = True
        for model_id in models:
            for sample_idx in range(samples_per_task):
                if (model_id, task_idx, sample_idx) not in outcomes:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            break
        complete += 1
    return complete


class EvalScheduler:
    """Executes a ``SchedulePlan`` against a ``ServerPoolProtocol`` with fair-share
    work-stealing, task-affinity prefix caching, and async or main-thread grading.
    """

    def __init__(
        self,
        *,
        config: SyncConfig,
        pool: ServerPoolProtocol,
        grader: GraderBackend,
        state: SyncStateStore | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        self.grader = grader
        self.state = state

    def run(
        self,
        *,
        round_id: str,
        draw: RoundDraw,
        plan: SchedulePlan,
        all_models: Sequence[str],
        resumed_outcomes: Mapping[tuple[str, int, int], RolloutOutcome] | None = None,
    ) -> EvalRunResult:
        started = time.monotonic()
        deadline = (started + self.config.eval_budget_s) if self.config.eval_budget_s else None

        outcomes: dict[tuple[str, int, int], RolloutOutcome] = dict(resumed_outcomes or {})
        resumed_count = len(outcomes)
        total_planned = len(all_models) * len(draw.tasks) * draw.samples_per_task

        active_gpus = sorted(plan.gpu_loras.keys())

        # Raise soft RLIMIT_NOFILE automatically so high concurrency never hits EMFILE.
        max_conc = (
            max(self.config.client_concurrency_per_gpu, self.config.max_concurrency_per_gpu)
            if self.config.adaptive_concurrency
            else self.config.client_concurrency_per_gpu
        )
        ensure_fd_limit(len(active_gpus) * max_conc * 2 + 2048)

        # Build peer-aware fair-share queues.
        peers_by_q: dict[int, list[int]] = {}
        for g in active_gpus:
            peers_by_q.setdefault(plan.gpu_to_queue_idx[g], []).append(g)

        work_queues = [
            _SharedWorkQueue(
                items,
                peers_by_q.get(q_idx, []),
                task_affinity=self.config.task_affinity_dispatch,
            )
            for q_idx, items in enumerate(plan.queue_items)
        ]

        stop_dispatch = threading.Event()
        conc_ctrl = AdaptiveConcurrencyController(
            active_gpus,
            initial=self.config.client_concurrency_per_gpu,
            minimum=self.config.min_concurrency_per_gpu,
            maximum=max_conc,
            adaptive=self.config.adaptive_concurrency,
            kv_high_water=self.config.kv_high_water,
            kv_low_water=self.config.kv_low_water,
        )

        # Metrics poller using pool.fetch_metrics
        server_urls = self.pool.server_urls()
        gpu_by_url = {url: g for g, url in server_urls.items()}

        def _fetch_for_url(url: str, _timeout: float) -> str:
            g = gpu_by_url[url]
            text = self.pool.fetch_metrics(g)
            sample = parse_prometheus_metrics(text, gpu_id=g)
            conc_ctrl.update_from_metrics(g, sample.kv_cache_usage, sample.preemptions_total)
            return text

        poller = MetricsPoller(
            server_urls,
            interval_s=self.config.metrics_poll_interval_s,
            fetcher=_fetch_for_url,
        )
        poller.start()

        raw_queue: queue.Queue[tuple[RolloutItem, str, bool, int, float, int, str | None] | None] = queue.Queue()

        per_gpu_rollouts: dict[int, int] = {g: 0 for g in active_gpus}
        per_gpu_tokens: dict[int, int] = {g: 0 for g in active_gpus}
        per_gpu_finish: dict[int, float] = {g: started for g in active_gpus}
        stats_lock = threading.Lock()

        def _worker(gpu_id: int, q_idx: int) -> None:
            wq = work_queues[q_idx]
            while True:
                if stop_dispatch.is_set():
                    return
                if deadline is not None and time.monotonic() >= deadline:
                    stop_dispatch.set()
                    return
                if not conc_ctrl.acquire(gpu_id, stop_dispatch):
                    return
                item: RolloutItem | None = None
                try:
                    item, exhausted = wq.pop_for_gpu(gpu_id)
                    if item is None:
                        if exhausted:
                            return
                        # Temporarily above fair share -> yield briefly so peers claim their share.
                        time.sleep(0.002)
                        continue
                    task = draw.tasks[item.task_idx]
                    body = build_chat_body(item.model_id, task, item.seed, self.config.vllm)
                    t_req = time.monotonic()
                    text = ""
                    cap_hit = False
                    tokens = 0
                    err_msg: str | None = None
                    for _attempt in range(self.config.vllm.request_retries + 1):
                        timeout_s = self.config.vllm.request_timeout_s
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                err_msg = "budget_expired"
                                stop_dispatch.set()
                                break
                            timeout_s = min(timeout_s, max(1.0, rem))
                        try:
                            reply = self.pool.chat_completion(gpu_id, body, timeout_s)
                            text, cap_hit, tokens = final_answer(reply)
                            err_msg = None
                            break
                        except Exception as exc:  # noqa: BLE001
                            err_msg = f"{type(exc).__name__}: {exc}"
                    lat = time.monotonic() - t_req
                    with stats_lock:
                        per_gpu_rollouts[gpu_id] += 1
                        per_gpu_tokens[gpu_id] += tokens
                        per_gpu_finish[gpu_id] = time.monotonic()
                    raw_queue.put((item, text, cap_hit, tokens, lat, gpu_id, err_msg))
                finally:
                    if item is not None:
                        wq.mark_done(gpu_id)
                    conc_ctrl.release(gpu_id)

        # Spawn worker threads ROUND-ROBIN across GPUs (and capped to initial fair share)
        # so all GPUs start dispatching immediately without thread-creation lag.
        per_gpu_threads: dict[int, int] = {}
        for gpu_id in active_gpus:
            q_idx = plan.gpu_to_queue_idx[gpu_id]
            q_len = len(plan.queue_items[q_idx])
            n_peers = max(1, len(peers_by_q.get(q_idx, [gpu_id])))
            fair_cap = math.ceil(q_len / n_peers) if q_len > 0 else 0
            per_gpu_threads[gpu_id] = min(max_conc, fair_cap) if q_len > 0 else 0

        max_t = max(per_gpu_threads.values(), default=0)
        threads: list[threading.Thread] = []
        for t_i in range(max_t):
            for gpu_id in active_gpus:
                if t_i < per_gpu_threads[gpu_id]:
                    q_idx = plan.gpu_to_queue_idx[gpu_id]
                    t = threading.Thread(
                        target=_worker,
                        args=(gpu_id, q_idx),
                        name=f"eval-gpu{gpu_id}-w{t_i}",
                        daemon=True,
                    )
                    t.start()
                    threads.append(t)

        def _join_workers() -> None:
            for t in threads:
                t.join()
            raw_queue.put(None)

        joiner = threading.Thread(target=_join_workers, name="eval-joiner", daemon=True)
        joiner.start()

        # Grade replies: async process pool (if grader exposes .submit) or main thread.
        has_async_submit = callable(getattr(self.grader, "submit", None))
        in_flight_grades: list[tuple[RolloutItem, int, float, int, Future[GradeResult]]] = []
        grade_cpu_s = 0.0
        executed = 0
        pending_db_rows: list[tuple[Any, ...]] = []
        FLUSH_EVERY = 32

        def _record_outcome(
            item: RolloutItem,
            g_res: GradeResult,
            tokens: int,
            lat: float,
            gpu_id: int,
        ) -> None:
            nonlocal executed
            outcome = RolloutOutcome(
                model_id=item.model_id,
                task_idx=item.task_idx,
                sample_idx=item.sample_idx,
                task_id=item.task_id,
                code=g_res.code,
                reward=g_res.reward,
                completion_tokens=tokens,
                latency_s=lat,
                gpu_id=gpu_id,
                cap_hit=g_res.cap_hit,
                rule=g_res.rule,
            )
            outcomes[(item.model_id, item.task_idx, item.sample_idx)] = outcome
            executed += 1
            if self.state is not None:
                pending_db_rows.append(
                    (
                        round_id,
                        outcome.model_id,
                        outcome.task_idx,
                        outcome.sample_idx,
                        outcome.task_id,
                        outcome.code,
                        outcome.reward,
                        outcome.completion_tokens,
                        outcome.latency_s,
                        outcome.gpu_id,
                        1 if outcome.cap_hit else 0,
                        outcome.rule,
                    )
                )
                if len(pending_db_rows) >= FLUSH_EVERY:
                    self.state.save_rollouts_batch(pending_db_rows)
                    pending_db_rows.clear()

        def _drain_completed_futures() -> None:
            nonlocal grade_cpu_s
            still_pending: list[tuple[RolloutItem, int, float, int, Future[GradeResult]]] = []
            for item, tokens, lat, gpu_id, fut in in_flight_grades:
                if fut.done():
                    t_g0 = time.monotonic()
                    try:
                        g_res = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        g_res = error_grade(f"grade_worker_error:{type(exc).__name__}", self.grader.version)
                    grade_cpu_s += time.monotonic() - t_g0
                    _record_outcome(item, g_res, tokens, lat, gpu_id)
                else:
                    still_pending.append((item, tokens, lat, gpu_id, fut))
            in_flight_grades[:] = still_pending

        try:
            while True:
                entry = raw_queue.get()
                if entry is None:
                    break
                item, text, cap_hit, tokens, lat, gpu_id, err_msg = entry
                if err_msg is not None:
                    _record_outcome(item, error_grade(err_msg, self.grader.version), tokens, lat, gpu_id)
                elif has_async_submit:
                    fut = self.grader.submit(draw.tasks[item.task_idx], text, cap_hit)  # type: ignore[attr-defined]
                    in_flight_grades.append((item, tokens, lat, gpu_id, fut))
                    if len(in_flight_grades) >= 16:
                        _drain_completed_futures()
                else:
                    t_g0 = time.monotonic()
                    g_res = self.grader.grade(draw.tasks[item.task_idx], text, cap_hit)
                    grade_cpu_s += time.monotonic() - t_g0
                    _record_outcome(item, g_res, tokens, lat, gpu_id)

            # Await any remaining async grading futures
            for item, tokens, lat, gpu_id, fut in in_flight_grades:
                t_g0 = time.monotonic()
                try:
                    g_res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    g_res = error_grade(f"grade_worker_error:{type(exc).__name__}", self.grader.version)
                grade_cpu_s += time.monotonic() - t_g0
                _record_outcome(item, g_res, tokens, lat, gpu_id)
            in_flight_grades.clear()
        finally:
            joiner.join(timeout=10.0)
            if self.state is not None and pending_db_rows:
                self.state.save_rollouts_batch(pending_db_rows)
                pending_db_rows.clear()
            poller.poll_once()
            poller.stop()

        finished = time.monotonic()
        eval_wall_s = max(1e-9, finished - started)
        budget_hit = stop_dispatch.is_set()

        per_gpu_wall = {g: max(0.0, per_gpu_finish[g] - started) for g in active_gpus}
        active_walls = [per_gpu_wall[g] for g in active_gpus if per_gpu_rollouts[g] > 0]
        tail_s = (max(active_walls) - min(active_walls)) if len(active_walls) >= 2 else 0.0

        total_tokens = sum(per_gpu_tokens.values())
        tok_per_s_total = total_tokens / eval_wall_s
        n_active = max(1, len(active_gpus))
        tok_per_s_per_gpu = tok_per_s_total / n_active

        m_complete = completed_paired_prefix(
            outcomes,
            all_models,
            len(draw.tasks),
            draw.samples_per_task,
        )

        return EvalRunResult(
            outcomes=outcomes,
            completed_paired_tasks=m_complete,
            total_rollouts_planned=total_planned,
            total_rollouts_executed=executed,
            resumed_rollouts=resumed_count,
            total_completion_tokens=total_tokens,
            eval_wall_s=eval_wall_s,
            grade_cpu_s=grade_cpu_s,
            tail_s=tail_s,
            per_gpu_wall_s=per_gpu_wall,
            per_gpu_rollouts=per_gpu_rollouts,
            per_gpu_tokens=per_gpu_tokens,
            tok_per_s_total=tok_per_s_total,
            tok_per_s_per_gpu=tok_per_s_per_gpu,
            kv_metrics=poller.summarize(),
            budget_hit=budget_hit,
            effective_concurrency_per_gpu=conc_ctrl.snapshot_limits(),
        )
