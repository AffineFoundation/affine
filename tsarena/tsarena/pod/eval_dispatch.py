"""Shared-queue eval dispatcher, generic RequestSource interface, and GPU utilization telemetry.

Designed for high-utilization multi-LoRA evaluation:
- ``RequestSource`` feeds waves of ``EvalRequest(player, task_index, task, seed)``
  into ``EvalDispatcher``. Adaptive schedulers (such as ``duel.py``) can implement
  the same interface; ``FullKRequestSource`` is the default (all players x all tasks).
- ``EvalDispatcher`` keeps each eval GPU's in-flight request count at
  ``target_inflight`` (default ``round(max_num_seqs * 1.25)``) across all active LoRAs
  with no static task->GPU sharding and no cross-player barriers.
- ``EvalUtilSampler`` polls ``nvidia-smi`` and each vLLM server's ``/metrics`` every
  ~2 s, writing ``eval_util.jsonl`` and summarizing per-GPU mean/p10 SM utilization,
  idle seconds (SM < 50%), and drain tail seconds.
"""

from __future__ import annotations

import asyncio
import heapq
import json
import math
import re
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class GpuLoraPlan:
    """Per-box LoRA-to-GPU assignment honoring a per-GPU ``l_max`` cap with >=2x replication."""

    l_max: int
    num_groups: int
    gpu_groups: tuple[tuple[int, ...], ...]
    gpu_loras: dict[int, tuple[str, ...]]
    player_gpus: dict[str, tuple[int, ...]]
    max_loras_per_gpu: int
    max_cpu_loras_per_gpu: int
    max_lora_rank: int


def assign_loras_to_gpus(
    loras: Sequence[str],
    gpus: Sequence[int],
    *,
    l_max: int = 8,
    min_replicas: int = 2,
    lora_rank: int = 16,
) -> GpuLoraPlan:
    """Assign a box's LoRAs to its eval GPUs so no GPU serves more than ``l_max`` adapters.

    - If ``len(loras) <= l_max``: every GPU serves all box LoRAs (1 group).
    - If ``len(loras) > l_max``: split LoRAs into ``G = ceil(len(loras) / l_max)``
      balanced groups, each served by a disjoint GPU group of size ``>= min_replicas``
      (raises ``ValueError`` if ``len(gpus) < G * min_replicas`` when ``len(gpus) >= min_replicas``).
    - Sets ``max_loras_per_gpu`` and ``max_cpu_loras_per_gpu`` from the assignment.
    """
    gpu_list = [int(g) for g in gpus]
    lora_list = list(loras)
    if not gpu_list:
        raise ValueError("need at least one eval GPU")
    if l_max < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max}")

    if len(lora_list) <= l_max:
        groups = (tuple(gpu_list),)
        gpu_loras = {g: tuple(lora_list) for g in gpu_list}
        player_gpus = {l: tuple(gpu_list) for l in lora_list}
        max_on_gpu = max(1, len(lora_list))
        return GpuLoraPlan(
            l_max=l_max,
            num_groups=1,
            gpu_groups=groups,
            gpu_loras=gpu_loras,
            player_gpus=player_gpus,
            max_loras_per_gpu=max_on_gpu + 1,
            max_cpu_loras_per_gpu=max_on_gpu + 1,
            max_lora_rank=int(lora_rank),
        )

    num_groups = math.ceil(len(lora_list) / l_max)
    eff_min_rep = min(min_replicas, len(gpu_list))
    if len(gpu_list) < num_groups * eff_min_rep:
        raise ValueError(
            f"cannot shard {len(lora_list)} LoRAs across {len(gpu_list)} GPUs with "
            f"l_max={l_max} (needs {num_groups} groups) and min_replicas={min_replicas}"
        )

    # Split GPUs evenly into num_groups disjoint groups (each >= eff_min_rep GPUs).
    gpu_groups_mut: list[list[int]] = [[] for _ in range(num_groups)]
    for idx, g in enumerate(gpu_list):
        gpu_groups_mut[idx % num_groups].append(g)
    gpu_groups = tuple(tuple(sorted(grp)) for grp in gpu_groups_mut)

    # Distribute LoRAs evenly across groups (each group <= l_max).
    group_loras: list[list[str]] = [[] for _ in range(num_groups)]
    for idx, l in enumerate(lora_list):
        group_loras[idx % num_groups].append(l)

    gpu_loras = {}
    player_gpus = {}
    for g_idx, grp in enumerate(gpu_groups):
        ls = tuple(group_loras[g_idx])
        for g in grp:
            gpu_loras[g] = ls
        for l in ls:
            player_gpus[l] = grp

    max_on_gpu = max(len(ls) for ls in group_loras)
    return GpuLoraPlan(
        l_max=l_max,
        num_groups=num_groups,
        gpu_groups=gpu_groups,
        gpu_loras=gpu_loras,
        player_gpus=player_gpus,
        max_loras_per_gpu=max_on_gpu + 1,
        max_cpu_loras_per_gpu=max_on_gpu + 1,
        max_lora_rank=int(lora_rank),
    )


@dataclass(frozen=True)
class EvalRequest:
    player: str
    task_index: int
    task: Any
    seed: int
    sample: int = 0
    issue_rank: int = 0


def sample_seed(base_seed: int | str, task_id: Any, sample: int, samples_per_task: int = 1) -> int:
    """Paired per-sample rollout seed: preserves tasks.json seed when S==1, uses v2 rollout_seed for S>1."""
    if samples_per_task <= 1 and sample == 0 and isinstance(base_seed, int):
        return base_seed
    from sn120_v2.sampling import rollout_seed

    return rollout_seed(str(base_seed), str(task_id), int(sample))


class RequestSource(Protocol):
    """Generic wave-based request source for EvalDispatcher."""

    def add_player(self, player: str) -> None: ...
    def finish_players(self) -> None: ...
    def on_result(self, req: EvalRequest, row: dict) -> None: ...
    def next_wave(self, want: int) -> list[EvalRequest]: ...
    def is_exhausted(self) -> bool: ...


class FullKRequestSource:
    """Default request source: task-major across ALL players (task 0 for every player, then task 1, ...).

    With ``samples_per_task > 1``, samples are interleaved within each task:
    ``(task 0, s=0, all players), (task 0, s=1, all players), ..., (task 1, s=0, all players)``.
    """
    def __init__(self, tasks: Sequence[tuple[Any, int]], *, samples_per_task: int = 1):
        self.tasks = list(tasks)
        self.samples_per_task = max(1, int(samples_per_task))
        self._slots: list[tuple[int, Any, int, int]] = []
        for i, (task, base_seed) in enumerate(self.tasks):
            tid = getattr(task, "task_id", str(i))
            for s in range(self.samples_per_task):
                seed = sample_seed(base_seed, tid, s, self.samples_per_task)
                self._slots.append((i, task, seed, s))
        self._players: list[str] = []
        self._cursor: dict[str, int] = {}
        self._players_finished = False

    def add_player(self, player: str) -> None:
        if player not in self._cursor:
            self._players.append(player)
            self._cursor[player] = 0

    def finish_players(self) -> None:
        self._players_finished = True

    def on_result(self, req: EvalRequest, row: dict) -> None:
        pass

    def next_wave(self, want: int) -> list[EvalRequest]:
        n = max(1, int(want))
        total = len(self._slots)
        if total == 0 or not self._players:
            return []
        out: list[EvalRequest] = []
        while len(out) < n:
            # Always advance the player(s) at the lowest (task, sample) cursor so
            # requests interleave task-major across all players and hot-loaded players catch up.
            active = [p for p in self._players if self._cursor[p] < total]
            if not active:
                break
            min_c = min(self._cursor[p] for p in active)
            for p in active:
                if len(out) >= n:
                    break
                if self._cursor[p] == min_c:
                    idx, task, seed, samp = self._slots[min_c]
                    self._cursor[p] = min_c + 1
                    out.append(
                        EvalRequest(
                            player=p,
                            task_index=idx,
                            task=task,
                            seed=seed,
                            sample=samp,
                            issue_rank=min_c,
                        )
                    )
        return out

    def is_exhausted(self) -> bool:
        total = len(self._slots)
        return self._players_finished and all(self._cursor[p] >= total for p in self._players)

    def pending_estimate(self) -> int:
        total = len(self._slots)
        return sum(max(0, total - self._cursor[p]) for p in self._players)


class DuelDispatcherSource:
    """Adapter wiring tsarena.duel.DuelRequestSource into EvalDispatcher's RequestSource protocol."""

    def __init__(
        self,
        tasks: Sequence[tuple[Any, int]],
        positions: dict[str, int] | None = None,
        *,
        on_retire: Callable[[list[str]], None] | None = None,
        wave_size: int = 16,
        min_waves: int = 2,
        delta: float = 0.05,
        wave_requests: int | None = None,
    ):
        self.tasks = list(tasks)
        self._task_by_id: dict[Any, tuple[int, Any, int]] = {}
        self._task_ids: list[Any] = []
        self._task_seeds: dict[Any, int] = {}
        for i, (task, seed) in enumerate(self.tasks):
            tid = getattr(task, "task_id", f"t{i}")
            self._task_by_id[tid] = (i, task, seed)
            self._task_ids.append(tid)
            self._task_seeds[tid] = seed
        self._positions = dict(positions or {})
        self._on_retire = on_retire
        self._wave_size = wave_size
        self._min_waves = min_waves
        self._delta = delta
        self._wave_requests = wave_requests

        self._players: list[str] = []
        self._players_finished = False
        self._duel_src: Any = None
        self._recorded_keys: set[tuple[Any, str]] = set()
        self._unit_ranks: dict[tuple[Any, int], int] = {}
        self.on_update: Callable[[list[str]], None] | None = None

    def add_player(self, player: str) -> None:
        if player not in self._players:
            self._players.append(player)

    def _init_duel(self) -> None:
        if self._duel_src is not None or not self._players:
            return
        from tsarena.duel import DuelRequestSource, DuelScheduler

        pos = {
            p: self._positions.get(p, idx)
            for idx, p in enumerate(self._players)
            if p != "base"
        }
        sched = DuelScheduler(
            self._task_ids,
            self._players,
            positions=pos,
            wave_size=self._wave_size,
            delta=self._delta,
            min_waves=self._min_waves,
        )

        def _handle_retire(retired: list[str]) -> None:
            if self._on_retire is not None:
                self._on_retire(retired)
            if self.on_update is not None:
                self.on_update(retired)

        self._duel_src = DuelRequestSource(
            sched,
            task_seeds=self._task_seeds,
            wave_requests=self._wave_requests,
            on_retire=_handle_retire,
        )

    def finish_players(self) -> None:
        self._players_finished = True
        self._init_duel()

    def on_result(self, req: EvalRequest, row: dict) -> None:
        # Record immediately if already graded (e.g. length-capped or errored or unit tests).
        if row and (row.get("correct") is not None or row.get("error")):
            self.record_outcome(row)

    def record_outcome(self, row: dict) -> None:
        if self._duel_src is None:
            return
        key = (row.get("task_id"), row.get("player"))
        if key in self._recorded_keys:
            return
        self._recorded_keys.add(key)
        self._duel_src.record(row)
        if self.on_update is not None:
            self.on_update([])

    def next_wave(self, want: int) -> list[EvalRequest]:
        if self._duel_src is None:
            return []
        pulled = self._duel_src.pull(max(1, int(want)))
        out: list[EvalRequest] = []
        for tid, seed, player in pulled:
            idx, task, _ = self._task_by_id[tid]
            unit_key = (tid, 0)
            rank = self._unit_ranks.get(unit_key)
            if rank is None:
                rank = len(self._unit_ranks)
                self._unit_ranks[unit_key] = rank
            out.append(
                EvalRequest(
                    player=player,
                    task_index=idx,
                    task=task,
                    seed=seed,
                    sample=0,
                    issue_rank=rank,
                )
            )
        return out

    def is_exhausted(self) -> bool:
        if not self._players_finished:
            return False
        if self._duel_src is None:
            return True
        return self._duel_src.done() or not self._duel_src.has_budget()

    def state(self) -> dict[str, Any]:
        return self._duel_src.state() if self._duel_src is not None else {}

    def winner(self) -> str | None:
        return self._duel_src.winner() if self._duel_src is not None else None


class EvalDispatcher:
    """Dynamic shared-queue dispatcher keeping every eval GPU saturated."""

    def __init__(
        self,
        eval_gpus: Sequence[int],
        source: RequestSource,
        answer_fn: Callable[..., Awaitable[dict | None]],
        *,
        target_inflight: int = 32,
        expected_gpus: int | None = None,
        expected_players: int | None = None,
        low_water: int | None = None,
        wave_size: int | None = None,
        priority_mode: str = "none",
        time_limit_s: float | None = None,
        on_time_limit: Callable[[], None] | None = None,
        player_gpus: Mapping[str, Sequence[int]] | None = None,
        gate_until_players_ready: bool = False,
        stop_policy: Any = None,
        watchdog_s: float = 20.0,
        log_interval_s: float = 30.0,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.eval_gpus = list(eval_gpus)
        self.expected_gpus = max(len(self.eval_gpus), int(expected_gpus) if expected_gpus is not None else len(self.eval_gpus), 1)
        self.expected_players = int(expected_players) if expected_players is not None else 0
        self.source = source
        self.answer_fn = answer_fn
        self.target_inflight = max(1, int(target_inflight))
        total_cap = self.target_inflight * self.expected_gpus
        self.low_water = max(1, total_cap if low_water is None else int(low_water))
        self.wave_size = max(1, total_cap if wave_size is None else int(wave_size))
        if priority_mode not in ("none", "task", "submit"):
            raise ValueError(f"invalid priority_mode: {priority_mode!r}")
        self.priority_mode = priority_mode
        self.time_limit_s = float(time_limit_s) if time_limit_s is not None else None
        self.on_time_limit = on_time_limit
        self.player_gpus: dict[str, tuple[int, ...]] | None = (
            {str(p): tuple(int(g) for g in gs) for p, gs in player_gpus.items()}
            if player_gpus is not None
            else None
        )
        self.gate_until_players_ready = bool(gate_until_players_ready)
        self._players_ready = not self.gate_until_players_ready
        self._gate_open_event = asyncio.Event()
        if self._players_ready:
            self._gate_open_event.set()
        self.stop_policy = stop_policy
        self.stop_reason: str = ""
        self.watchdog_s = max(0.05, float(watchdog_s))
        self.log_interval_s = max(0.1, float(log_interval_s))
        self.log_fn = log_fn

        # Min-heap keyed by (task_index, sample, push_seq, req) so task-major fairness
        # holds even when players are hot-loaded mid-eval.
        self._queue: list[tuple[int, int, int, EvalRequest]] = []
        self._push_seq = 0
        self._submit_seq = 0
        self._cond = asyncio.Condition()
        self._inflight: dict[int, int] = {g: 0 for g in self.eval_gpus}
        self._players_seen: set[str] = set()
        self._unit_players: dict[tuple[int, int], set[str]] = {}
        self._completed = 0
        self._censored = 0
        self._submit_seq = 0
        self._timed_out = False
        self._started_t: float | None = None
        self._finished_t: float | None = None
        self._gpu_last_done: dict[int, float] = {}
        self._gpu_idle_at: dict[int, float] = {}
        self._gpu_zero_since: dict[int, float] = {}
        self._in_flight_tasks: set[asyncio.Task] = set()
        self._rr_cursor = 0
        self._running = False
        self.watchdog_respawns = 0

    def _push_req_locked(self, req: EvalRequest) -> None:
        heapq.heappush(self._queue, (req.task_index, req.sample, self._push_seq, req))
        self._push_seq += 1

    def _refill_locked(self) -> int:
        # Defer pulling from source until the dispatcher is running, players gate is open,
        # and at least one GPU is active so all players interleave task-major from task 0.
        if self._timed_out or not self._running or not self._players_ready or not self.eval_gpus:
            return 0
        added = 0
        if len(self._queue) < self.low_water and not self.source.is_exhausted():
            want = max(self.wave_size, self.low_water - len(self._queue))
            wave = self.source.next_wave(want)
            if wave:
                for req in wave:
                    self._push_req_locked(req)
                added = len(wave)
        return added

    def _effective_gpu_cap_locked(self) -> int:
        """While servers are still starting up, cap early GPUs to their fair share of remaining work
        so they cannot drain the entire queue before slower-starting GPUs join.
        """
        n_active = len(self.eval_gpus)
        if n_active >= self.expected_gpus:
            return self.target_inflight
        pending_src = 0
        est_fn = getattr(self.source, "pending_estimate", None)
        if callable(est_fn):
            pending_src = int(est_fn())
        total_work = len(self._queue) + pending_src + sum(self._inflight.values())
        if total_work <= 0:
            return self.target_inflight
        fair_share = max(1, math.ceil(total_work / self.expected_gpus))
        return min(self.target_inflight, fair_share)

    async def add_gpu(self, gpu: int) -> None:
        """Dynamically attach an eval GPU to the shared queue (no barrier on other GPUs)."""
        g = int(gpu)
        async with self._cond:
            if g not in self._inflight:
                self.eval_gpus.append(g)
                self._inflight[g] = 0
                self._gpu_zero_since[g] = time.monotonic()
            self._cond.notify_all()

    async def mark_gpu_unavailable(self) -> None:
        """Decrement expected_gpus if a server fails to start so remaining GPUs take its share."""
        async with self._cond:
            self.expected_gpus = max(len(self.eval_gpus), self.expected_gpus - 1, 1)
            self._cond.notify_all()

    async def add_player(self, player: str) -> None:
        async with self._cond:
            self._players_seen.add(player)
            self.source.add_player(player)
            # If already running (and fairness gate open) with active GPUs, immediately pull early
            # tasks for the new player into the task-major heap so it catches up ahead of later tasks.
            if not self._timed_out and self._running and self._players_ready and self.eval_gpus and not self.source.is_exhausted():
                wave = self.source.next_wave(self.wave_size)
                for req in wave:
                    self._push_req_locked(req)
            self._cond.notify_all()

    async def finish_players(self) -> None:
        async with self._cond:
            self.source.finish_players()
            self._players_ready = True
            self._gate_open_event.set()
            if self._running:
                self._refill_locked()
            self._cond.notify_all()

    async def notify_update(self, retired: Sequence[str] = ()) -> None:
        """Prune retired players from the shared queue, refill waves, and wake dispatcher."""
        ret_set = set(retired)
        async with self._cond:
            if ret_set and self._queue:
                self._queue = [item for item in self._queue if item[3].player not in ret_set]
                heapq.heapify(self._queue)
            self._refill_locked()
            self._cond.notify_all()

    def _priority_for_locked(self, req: EvalRequest) -> int | None:
        if self.priority_mode == "none":
            return None
        if self.priority_mode == "task":
            return int(req.task_index)
        val = self._submit_seq
        self._submit_seq += 1
        return val

    def _pick_gpu_locked(self, allowed_gpus: Sequence[int] | None = None) -> int | None:
        """Pick the active GPU (optionally filtered to ``allowed_gpus``) with fewest in-flight requests below cap."""
        candidates = (
            [g for g in self.eval_gpus if g in allowed_gpus]
            if allowed_gpus is not None
            else self.eval_gpus
        )
        if not candidates:
            return None
        cap = self._effective_gpu_cap_locked()
        n = len(candidates)
        best_gpu = None
        best_load = cap
        for offset in range(n):
            g = candidates[(self._rr_cursor + offset) % n]
            load = self._inflight[g]
            if load < best_load:
                best_load = load
                best_gpu = g
        if best_gpu is not None:
            self._rr_cursor = (self._rr_cursor + 1) % max(1, len(self.eval_gpus))
        return best_gpu

    def _allowed_gpus_for(self, player: str) -> tuple[int, ...] | None:
        if self.player_gpus is None or player == "base":
            return None
        return self.player_gpus.get(player)

    def _check_stop_policy_locked(self) -> bool:
        if self.stop_policy is None or self._timed_out or not self._running or not self._players_ready:
            return False
        from tsarena.policy import PolicyState

        elapsed = (time.monotonic() - self._started_t) if self._started_t is not None else 0.0
        paired_units, paired_tasks = self._paired_counts_locked()
        state = PolicyState(
            elapsed_s=elapsed,
            completed=self._completed,
            censored=self._censored,
            paired_complete_units=paired_units,
            paired_complete_tasks=paired_tasks,
            players_seen=tuple(sorted(self._players_seen)),
            source_exhausted=self.source.is_exhausted(),
        )
        should_stop, reason = self.stop_policy.should_stop(state)
        if should_stop:
            self._timed_out = True
            self.stop_reason = reason or "stop_policy"
            self._queue.clear()
            if self.on_time_limit is not None:
                self.on_time_limit()
            for t in list(self._in_flight_tasks):
                t.cancel()
            return True
        return False

    def _paired_counts_locked(self) -> tuple[int, int]:
        n_players = max(self.expected_players, len(self._players_seen))
        if n_players <= 0:
            return 0, 0
        complete_units = [u for u, ps in self._unit_players.items() if len(ps) >= n_players]
        return len(complete_units), len({u[0] for u in complete_units})

    def _spawn_request(self, req: EvalRequest, gpu: int, priority: int | None) -> None:
        async def run_one() -> None:
            row: dict | None = None
            try:
                if priority is None:
                    row = await self.answer_fn(req, gpu)
                else:
                    row = await self.answer_fn(req, gpu, priority)
            except asyncio.CancelledError:
                if not self._timed_out:
                    raise
                row = {"player": req.player, "task_index": req.task_index, "sample": req.sample, "finish_reason": "censored"}
            except Exception as exc:  # noqa: BLE001 - never kill dispatcher on single request error
                if self.log_fn:
                    self.log_fn(f"ERROR eval answer failed gpu={gpu} player={req.player}: {type(exc).__name__}: {exc}")
            finally:
                now = time.monotonic()
                async with self._cond:
                    self._inflight[gpu] -= 1
                    if self._inflight[gpu] == 0:
                        self._gpu_zero_since[gpu] = now
                    is_censored = bool(row and row.get("finish_reason") == "censored")
                    if is_censored:
                        self._censored += 1
                    else:
                        self._completed += 1
                        self._unit_players.setdefault((req.task_index, req.sample), set()).add(req.player)
                    self._gpu_last_done[gpu] = now
                    if not is_censored:
                        self.source.on_result(req, row or {})
                        if not self._check_stop_policy_locked():
                            self._refill_locked()
                    self._cond.notify_all()

        t = asyncio.create_task(run_one())
        self._in_flight_tasks.add(t)
        t.add_done_callback(self._in_flight_tasks.discard)

    async def _dispatch_loop(self) -> None:
        while True:
            to_spawn: list[tuple[EvalRequest, int, int | None]] = []
            async with self._cond:
                if self._timed_out:
                    self._queue.clear()
                    break
                if not self._players_ready:
                    await self._cond.wait()
                    continue
                self._refill_locked()
                # Dispatch in task-major order across balanced least-loaded active GPUs.
                if self.player_gpus is None:
                    while self._queue and not self._timed_out:
                        gpu = self._pick_gpu_locked()
                        if gpu is None:
                            break
                        _, _, _, req = heapq.heappop(self._queue)
                        prio = self._priority_for_locked(req)
                        self._inflight[gpu] += 1
                        self._gpu_zero_since.pop(gpu, None)
                        to_spawn.append((req, gpu, prio))
                        self._refill_locked()
                else:
                    # LoRA-routed dispatch: pop the lowest task-major request whose allowed GPU group has capacity.
                    skipped: list[tuple[int, int, int, EvalRequest]] = []
                    while self._queue and not self._timed_out:
                        item = heapq.heappop(self._queue)
                        req = item[3]
                        allowed = self._allowed_gpus_for(req.player)
                        gpu = self._pick_gpu_locked(allowed)
                        if gpu is None:
                            skipped.append(item)
                            continue
                        prio = self._priority_for_locked(req)
                        self._inflight[gpu] += 1
                        self._gpu_zero_since.pop(gpu, None)
                        to_spawn.append((req, gpu, prio))
                    for item in skipped:
                        heapq.heappush(self._queue, item)
                    if to_spawn:
                        self._refill_locked()
                if to_spawn:
                    pass
                elif self._timed_out or (not self._queue and self.source.is_exhausted()):
                    break
                else:
                    await self._cond.wait()
            for req, gpu, prio in to_spawn:
                self._spawn_request(req, gpu, prio)
            if to_spawn:
                await asyncio.sleep(0)

    async def _time_limit_loop(self) -> None:
        assert self.time_limit_s is not None
        if self.gate_until_players_ready:
            await self._gate_open_event.wait()
        await asyncio.sleep(max(0.0, self.time_limit_s))
        async with self._cond:
            if not self._running or self._timed_out:
                return
            self._timed_out = True
            self._queue.clear()
            if self.on_time_limit is not None:
                self.on_time_limit()
            in_flight_count = len(self._in_flight_tasks)
            paired_units, paired_tasks = self._paired_counts_locked()
            if self.log_fn:
                self.log_fn(
                    f"eval time limit reached ({self.time_limit_s:.1f}s): stopping issue and aborting "
                    f"{in_flight_count} in-flight requests (completed={self._completed}, "
                    f"paired_complete_units={paired_units}, paired_complete_tasks={paired_tasks})"
                )
            for t in list(self._in_flight_tasks):
                t.cancel()
            self._cond.notify_all()

    async def _watchdog_loop(self) -> None:
        poll = min(5.0, max(0.05, self.watchdog_s / 4.0))
        while self._running:
            await asyncio.sleep(poll)
            now = time.monotonic()
            async with self._cond:
                if self._timed_out:
                    return
                has_work = bool(self._queue) or not self.source.is_exhausted()
                if not has_work:
                    continue
                for g in list(self.eval_gpus):
                    if self._inflight.get(g, 0) == 0:
                        since = self._gpu_zero_since.setdefault(g, now)
                        idle_s = now - since
                        if idle_s > self.watchdog_s:
                            self.watchdog_respawns += 1
                            self._gpu_zero_since[g] = now
                            if self.log_fn:
                                self.log_fn(
                                    f"ERROR eval watchdog: gpu={g} had 0 in-flight for {idle_s:.1f}s "
                                    f"with queue={len(self._queue)} active_gpus={len(self.eval_gpus)}; "
                                    f"re-spawning feeder"
                                )
                            self._refill_locked()
                            self._cond.notify_all()
                    else:
                        self._gpu_zero_since.pop(g, None)

    async def _inflight_log_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self.log_interval_s)
            if self.log_fn:
                async with self._cond:
                    snapshot = {g: self._inflight.get(g, 0) for g in sorted(self.eval_gpus)}
                    paired_units, paired_tasks = self._paired_counts_locked()
                    completed = self._completed
                    qlen = len(self._queue)
                self.log_fn(
                    f"eval inflight completed={completed} paired_complete_tasks={paired_tasks} "
                    f"paired_complete_units={paired_units} queue={qlen} per_gpu={snapshot}"
                )

    async def run(self) -> dict[str, Any]:
        self._started_t = time.monotonic()
        self._running = True
        now = self._started_t
        for g in self.eval_gpus:
            self._gpu_zero_since.setdefault(g, now)
        watchdog_task = asyncio.create_task(self._watchdog_loop())
        logger_task = asyncio.create_task(self._inflight_log_loop())
        timer_task = (
            asyncio.create_task(self._time_limit_loop())
            if self.time_limit_s is not None
            else None
        )
        try:
            await self._dispatch_loop()
            if self._in_flight_tasks:
                await asyncio.gather(*list(self._in_flight_tasks), return_exceptions=self._timed_out)
            done_t = time.monotonic()
            for g in self.eval_gpus:
                self._gpu_idle_at[g] = self._gpu_last_done.get(g, done_t)
        except BaseException:
            for t in list(self._in_flight_tasks):
                t.cancel()
            if self._in_flight_tasks:
                await asyncio.gather(*list(self._in_flight_tasks), return_exceptions=True)
            raise
        finally:
            self._running = False
            watchdog_task.cancel()
            logger_task.cancel()
            if timer_task is not None:
                timer_task.cancel()
            with suppress(asyncio.CancelledError):
                await watchdog_task
            with suppress(asyncio.CancelledError):
                await logger_task
            if timer_task is not None:
                with suppress(asyncio.CancelledError):
                    await timer_task
            self._finished_t = time.monotonic()
        return self.stats()

    def stats(self) -> dict[str, Any]:
        idle_times = list(self._gpu_idle_at.values())
        last_done_times = list(self._gpu_last_done.values())
        if len(idle_times) >= 2 and last_done_times:
            tail_s = max(0.0, max(last_done_times) - min(idle_times))
        else:
            tail_s = 0.0
        elapsed_s = (
            max(0.0, self._finished_t - self._started_t)
            if self._started_t is not None and self._finished_t is not None
            else 0.0
        )
        paired_units, paired_tasks = self._paired_counts_locked()
        return {
            "completed": self._completed,
            "censored": self._censored,
            "paired_complete_units": paired_units,
            "paired_complete_tasks": paired_tasks,
            "timed_out": self._timed_out,
            "time_limit_s": self.time_limit_s,
            "priority_mode": self.priority_mode,
            "elapsed_s": round(elapsed_s, 3),
            "tail_s": round(tail_s, 3),
            "target_inflight_per_gpu": self.target_inflight,
        }


_METRIC_RE = re.compile(
    r"^(?:vllm:)?("
    r"num_requests_running|"
    r"num_requests_waiting|"
    r"gpu_cache_usage_perc|"
    r"kv_cache_usage_perc|"
    r"prompt_tokens_total|"
    r"generation_tokens_total|"
    r"(?:gpu_)?prefix_cache_hits_total|"
    r"(?:gpu_)?prefix_cache_queries_total"
    r")(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\s+\S+)?$"
)


def parse_vllm_metrics(text: str) -> dict[str, float]:
    """Parse key vLLM Prometheus metrics from /metrics text (summing across label sets, ignoring *_created)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _METRIC_RE.match(s)
        if not m:
            continue
        key, raw_val = m.group(1), m.group(2)
        if key.endswith("_created"):
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if key in ("gpu_cache_usage_perc", "kv_cache_usage_perc"):
            norm_key = "kv_cache_usage"
        elif key in ("prefix_cache_hits_total", "gpu_prefix_cache_hits_total"):
            norm_key = "prefix_cache_hits_total"
        elif key in ("prefix_cache_queries_total", "gpu_prefix_cache_queries_total"):
            norm_key = "prefix_cache_queries_total"
        else:
            norm_key = key
        out[norm_key] = out.get(norm_key, 0.0) + val
    queries = out.get("prefix_cache_queries_total", 0.0)
    if queries > 0:
        out["prefix_hit_rate"] = round(out.get("prefix_cache_hits_total", 0.0) / queries, 4)
    return out


def parse_nvidia_smi_csv(text: str) -> dict[int, dict[str, float]]:
    """Parse ``nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,power.draw --format=csv,noheader,nounits``."""
    out: dict[int, dict[str, float]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            sm = float(parts[1])
            mem = float(parts[2])
            pwr = float(parts[3])
        except ValueError:
            continue
        out[idx] = {"sm_pct": sm, "mem_pct": mem, "power_w": pwr}
    return out


async def _query_nvidia_smi() -> dict[int, dict[str, float]]:
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,utilization.memory,power.draw",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        if proc.returncode != 0:
            return {}
        return parse_nvidia_smi_csv(stdout.decode("utf-8", errors="replace"))
    except Exception:
        return {}


class EvalUtilSampler:
    """Background 2 s sampler writing per-GPU nvidia-smi + vLLM /metrics to eval_util.jsonl."""

    def __init__(
        self,
        out_path: Path,
        eval_gpus: Sequence[int],
        http_session: Any = None,
        *,
        interval_s: float = 2.0,
        port_base: int = 8100,
    ):
        self.out_path = Path(out_path)
        self.eval_gpus = list(eval_gpus)
        self.http = http_session
        self._own_http: Any = None
        self.interval_s = max(0.2, float(interval_s))
        self.port_base = port_base
        self._task: asyncio.Task | None = None
        self._t0 = time.monotonic()
        self._prev_elapsed: float | None = None
        self._prev_gen_tokens: dict[int, float] = {}
        self.latest_running: dict[int, int] = {}

    async def _get_http(self) -> Any:
        if self.http is not None:
            return self.http
        if self._own_http is None:
            import aiohttp

            # Dedicated session so /metrics never queues behind generation connections.
            self._own_http = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=64, limit_per_host=8),
                timeout=aiohttp.ClientTimeout(total=3.0),
            )
        return self._own_http

    async def _fetch_metrics(self, gpu: int) -> dict[str, float]:
        try:
            sess = await self._get_http()
            async with sess.get(f"http://127.0.0.1:{self.port_base + gpu}/metrics", timeout=2.0) as r:
                if r.status == 200:
                    return parse_vllm_metrics(await r.text())
        except Exception:
            pass
        return {}

    async def sample_once(self) -> dict[str, Any]:
        smi_task = asyncio.create_task(_query_nvidia_smi())
        metric_tasks = {g: asyncio.create_task(self._fetch_metrics(g)) for g in self.eval_gpus}
        smi = await smi_task
        now_elapsed = time.monotonic() - self._t0
        dt = (now_elapsed - self._prev_elapsed) if self._prev_elapsed is not None else 0.0
        gpus_doc: dict[str, dict[str, float]] = {}
        for g in self.eval_gpus:
            entry: dict[str, float] = {}
            if g in smi:
                entry.update(smi[g])
            metrics = await metric_tasks[g]
            entry.update(metrics)
            if "num_requests_running" in metrics:
                self.latest_running[g] = int(round(metrics["num_requests_running"]))
            if "generation_tokens_total" in metrics:
                cur_tok = metrics["generation_tokens_total"]
                if g in self._prev_gen_tokens and dt > 0:
                    delta_tok = max(0.0, cur_tok - self._prev_gen_tokens[g])
                    entry["gen_tokens_s"] = round(delta_tok / dt, 1)
                self._prev_gen_tokens[g] = cur_tok
            gpus_doc[str(g)] = entry
        self._prev_elapsed = now_elapsed
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_s": round(now_elapsed, 3),
            "gpus": gpus_doc,
        }
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        return rec

    async def _loop(self) -> None:
        while True:
            with suppress(Exception):
                await self.sample_once()
            await asyncio.sleep(self.interval_s)

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._own_http is not None:
            with suppress(Exception):
                await self._own_http.close()
            self._own_http = None


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def summarize_eval_util(
    util_path: Path,
    *,
    interval_s: float = 2.0,
    tail_s: float = 0.0,
    gpu_tokens: dict[int, int] | None = None,
    eval_elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Compute per-GPU mean/p10 SM utilization, idle_s (sm < 50%), tail_s, and tokens/s."""
    samples_by_gpu: dict[str, list[dict[str, float]]] = {}
    dts: list[float] = []
    prev_elapsed: float | None = None
    if util_path.exists():
        for raw in util_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            elapsed = rec.get("elapsed_s")
            if isinstance(elapsed, (int, float)):
                if prev_elapsed is not None and elapsed > prev_elapsed:
                    dts.append(float(elapsed - prev_elapsed))
                prev_elapsed = float(elapsed)
            for g, metrics in (rec.get("gpus") or {}).items():
                if isinstance(metrics, dict):
                    samples_by_gpu.setdefault(str(g), []).append(metrics)

    step_s = (sum(dts) / len(dts)) if dts else interval_s
    per_gpu: dict[str, dict[str, float]] = {}
    for g in sorted(samples_by_gpu, key=lambda x: int(x) if x.isdigit() else x):
        rows = samples_by_gpu[g]
        sms = sorted(float(r["sm_pct"]) for r in rows if "sm_pct" in r)
        mean_sm = round(sum(sms) / len(sms), 2) if sms else 0.0
        p10_sm = round(_percentile(sms, 0.10), 2) if sms else 0.0
        idle_count = sum(1 for v in sms if v < 50.0)
        idle_s = round(idle_count * step_s, 2)
        toks = int((gpu_tokens or {}).get(int(g), 0)) if g.isdigit() else 0
        tok_s = round(toks / eval_elapsed_s, 1) if eval_elapsed_s > 0 and toks > 0 else 0.0
        runnings = [float(r["num_requests_running"]) for r in rows if "num_requests_running" in r]
        waitings = [float(r["num_requests_waiting"]) for r in rows if "num_requests_waiting" in r]
        gen_rates = [float(r["gen_tokens_s"]) for r in rows if "gen_tokens_s" in r]
        per_gpu[g] = {
            "samples": len(rows),
            "metrics_samples": len(runnings),
            "mean_sm_pct": mean_sm,
            "p10_sm_pct": p10_sm,
            "idle_s": idle_s,
            "mean_running": round(sum(runnings) / len(runnings), 1) if runnings else 0.0,
            "mean_waiting": round(sum(waitings) / len(waitings), 1) if waitings else 0.0,
            "mean_gen_tokens_s": round(sum(gen_rates) / len(gen_rates), 1) if gen_rates else 0.0,
            "tokens_s": tok_s,
        }
    return {
        "tail_s": round(float(tail_s), 3),
        "eval_elapsed_s": round(float(eval_elapsed_s), 3),
        "per_gpu": per_gpu,
    }


def paired_complete_crown(
    rows: Sequence[dict],
    players: Sequence[str],
    *,
    positions: dict[str, int] | None = None,
    base_player: str = "base",
) -> dict[str, Any]:
    """Compute crown using ONLY paired-complete (task_id, sample) units across all players."""
    player_list = list(players)
    player_set = set(player_list)
    total_rows = len(rows)
    censored_rows = 0
    completed_rows = 0
    units: dict[tuple[Any, int], dict[str, dict]] = {}

    for row in rows:
        if row.get("finish_reason") == "censored":
            censored_rows += 1
            continue
        completed_rows += 1
        p = row.get("player")
        if p not in player_set:
            continue
        key = (row["task_id"], int(row.get("sample", 0)))
        units.setdefault(key, {})[p] = row

    complete_keys = [k for k, by_p in units.items() if len(by_p) == len(player_set)]
    complete_tasks = len({k[0] for k in complete_keys})

    unit_rows: list[dict] = []
    for k in complete_keys:
        unit_tid = f"{k[0]}#s{k[1]}"
        for p in player_list:
            r = dict(units[k][p])
            r["task_id"] = unit_tid
            unit_rows.append(r)

    batch_players = [p for p in player_list if p != base_player]
    winner: str | None = None
    details: dict[str, Any] = {}
    if unit_rows and batch_players:
        from tsarena.duel import paired_advantage_winner

        winner, details = paired_advantage_winner(
            unit_rows,
            player_list,
            positions=positions,
            base_player=base_player,
        )

    return {
        "winner": winner,
        "players": player_list,
        "total_rows": total_rows,
        "completed_rows": completed_rows,
        "censored_rows": censored_rows,
        "paired_complete_units": len(complete_keys),
        "paired_complete_tasks": complete_tasks,
        "details": details,
    }
