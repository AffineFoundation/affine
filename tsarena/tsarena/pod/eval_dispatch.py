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
import json
import math
import re
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol, Sequence


@dataclass(frozen=True)
class EvalRequest:
    player: str
    task_index: int
    task: Any
    seed: int


class RequestSource(Protocol):
    """Generic wave-based request source for EvalDispatcher."""

    def add_player(self, player: str) -> None: ...
    def finish_players(self) -> None: ...
    def on_result(self, req: EvalRequest, row: dict) -> None: ...
    def next_wave(self, want: int) -> list[EvalRequest]: ...
    def is_exhausted(self) -> bool: ...


class FullKRequestSource:
    """Default request source: every added player answers all K tasks with paired seeds."""

    def __init__(self, tasks: Sequence[tuple[Any, int]]):
        self.tasks = list(tasks)
        self._pending: deque[EvalRequest] = deque()
        self._players_finished = False

    def add_player(self, player: str) -> None:
        for i, (task, seed) in enumerate(self.tasks):
            self._pending.append(EvalRequest(player=player, task_index=i, task=task, seed=seed))

    def finish_players(self) -> None:
        self._players_finished = True

    def on_result(self, req: EvalRequest, row: dict) -> None:
        pass

    def next_wave(self, want: int) -> list[EvalRequest]:
        n = max(1, int(want))
        out: list[EvalRequest] = []
        while len(out) < n and self._pending:
            out.append(self._pending.popleft())
        return out

    def is_exhausted(self) -> bool:
        return self._players_finished and not self._pending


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
            out.append(EvalRequest(player=player, task_index=idx, task=task, seed=seed))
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
        answer_fn: Callable[[EvalRequest, int], Awaitable[dict | None]],
        *,
        target_inflight: int = 32,
        low_water: int | None = None,
        wave_size: int | None = None,
    ):
        self.eval_gpus = list(eval_gpus)
        self.source = source
        self.answer_fn = answer_fn
        self.target_inflight = max(1, int(target_inflight))
        total_cap = self.target_inflight * max(1, len(self.eval_gpus))
        self.low_water = max(1, total_cap if low_water is None else int(low_water))
        self.wave_size = max(1, total_cap if wave_size is None else int(wave_size))

        self._queue: deque[EvalRequest] = deque()
        self._cond = asyncio.Condition()
        self._inflight: dict[int, int] = {g: 0 for g in self.eval_gpus}
        self._completed = 0
        self._started_t: float | None = None
        self._finished_t: float | None = None
        self._gpu_last_done: dict[int, float] = {}
        self._gpu_idle_at: dict[int, float] = {}
        self._worker_tasks: dict[int, asyncio.Task] = {}
        self._running = False

    def _refill_locked(self) -> int:
        added = 0
        if len(self._queue) < self.low_water and not self.source.is_exhausted():
            want = max(self.wave_size, self.low_water - len(self._queue))
            wave = self.source.next_wave(want)
            if wave:
                self._queue.extend(wave)
                added = len(wave)
        return added

    async def add_gpu(self, gpu: int) -> None:
        """Dynamically attach an eval GPU to the shared queue (no barrier on other GPUs)."""
        g = int(gpu)
        async with self._cond:
            if g not in self._inflight:
                self.eval_gpus.append(g)
                self._inflight[g] = 0
                if self._running and g not in self._worker_tasks:
                    self._worker_tasks[g] = asyncio.create_task(self._gpu_worker(g))
            self._cond.notify_all()

    async def add_player(self, player: str) -> None:
        async with self._cond:
            self.source.add_player(player)
            self._refill_locked()
            self._cond.notify_all()

    async def finish_players(self) -> None:
        async with self._cond:
            self.source.finish_players()
            self._refill_locked()
            self._cond.notify_all()

    async def notify_update(self, retired: Sequence[str] = ()) -> None:
        """Prune retired players from the shared queue, refill waves, and wake GPU workers."""
        ret_set = set(retired)
        async with self._cond:
            if ret_set and self._queue:
                self._queue = deque(req for req in self._queue if req.player not in ret_set)
            self._refill_locked()
            self._cond.notify_all()

    async def _gpu_worker(self, gpu: int) -> None:
        in_flight_tasks: set[asyncio.Task] = set()

        async def run_one(req: EvalRequest) -> None:
            row: dict | None = None
            try:
                row = await self.answer_fn(req, gpu)
            finally:
                now = time.monotonic()
                async with self._cond:
                    self._inflight[gpu] -= 1
                    self._completed += 1
                    self._gpu_last_done[gpu] = now
                    self.source.on_result(req, row or {})
                    self._refill_locked()
                    self._cond.notify_all()

        try:
            while True:
                async with self._cond:
                    self._refill_locked()
                    while True:
                        if self._inflight[gpu] < self.target_inflight and self._queue:
                            req = self._queue.popleft()
                            self._inflight[gpu] += 1
                            self._refill_locked()
                            break
                        if not self._queue and self.source.is_exhausted():
                            req = None
                            break
                        await self._cond.wait()
                if req is None:
                    break
                t = asyncio.create_task(run_one(req))
                in_flight_tasks.add(t)
                t.add_done_callback(in_flight_tasks.discard)
            if in_flight_tasks:
                await asyncio.gather(*in_flight_tasks)
            self._gpu_idle_at[gpu] = time.monotonic()
        except BaseException:
            for t in list(in_flight_tasks):
                t.cancel()
            if in_flight_tasks:
                await asyncio.gather(*in_flight_tasks, return_exceptions=True)
            raise

    async def run(self) -> dict[str, Any]:
        self._started_t = time.monotonic()
        async with self._cond:
            self._running = True
            for g in list(self.eval_gpus):
                if g not in self._worker_tasks:
                    self._worker_tasks[g] = asyncio.create_task(self._gpu_worker(g))
        try:
            while True:
                async with self._cond:
                    pending = [t for t in self._worker_tasks.values() if not t.done()]
                    done_all = not pending and not self._queue and self.source.is_exhausted()
                    if done_all:
                        break
                    if not pending:
                        # No GPUs have joined yet; wait for add_gpu() or finish_players().
                        await self._cond.wait()
                        continue
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            # Propagate any worker exception
            for t in self._worker_tasks.values():
                t.result()
        finally:
            self._running = False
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
        return {
            "completed": self._completed,
            "elapsed_s": round(elapsed_s, 3),
            "tail_s": round(tail_s, 3),
            "target_inflight_per_gpu": self.target_inflight,
        }


_METRIC_RE = re.compile(
    r"^(?:vllm:)?(num_requests_running|num_requests_waiting|gpu_cache_usage_perc|kv_cache_usage_perc|generation_tokens_total)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)"
)


def parse_vllm_metrics(text: str) -> dict[str, float]:
    """Parse key vLLM Prometheus metrics from /metrics text."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line.strip())
        if not m:
            continue
        key, raw_val = m.group(1), m.group(2)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if key in ("gpu_cache_usage_perc", "kv_cache_usage_perc"):
            out["kv_cache_usage"] = out.get("kv_cache_usage", 0.0) + val
        else:
            out[key] = out.get(key, 0.0) + val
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
        http_session: Any,
        *,
        interval_s: float = 2.0,
        port_base: int = 8100,
    ):
        self.out_path = Path(out_path)
        self.eval_gpus = list(eval_gpus)
        self.http = http_session
        self.interval_s = max(0.2, float(interval_s))
        self.port_base = port_base
        self._task: asyncio.Task | None = None
        self._t0 = time.monotonic()

    async def _fetch_metrics(self, gpu: int) -> dict[str, float]:
        if self.http is None:
            return {}
        try:
            async with self.http.get(
                f"http://127.0.0.1:{self.port_base + gpu}/metrics", timeout=1.5
            ) as r:
                if r.status == 200:
                    return parse_vllm_metrics(await r.text())
        except Exception:
            pass
        return {}

    async def sample_once(self) -> dict[str, Any]:
        smi_task = asyncio.create_task(_query_nvidia_smi())
        metric_tasks = {g: asyncio.create_task(self._fetch_metrics(g)) for g in self.eval_gpus}
        smi = await smi_task
        gpus_doc: dict[str, dict[str, float]] = {}
        for g in self.eval_gpus:
            entry: dict[str, float] = {}
            if g in smi:
                entry.update(smi[g])
            entry.update(await metric_tasks[g])
            gpus_doc[str(g)] = entry
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_s": round(time.monotonic() - self._t0, 3),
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
        per_gpu[g] = {
            "samples": len(rows),
            "mean_sm_pct": mean_sm,
            "p10_sm_pct": p10_sm,
            "idle_s": idle_s,
            "tokens_s": tok_s,
        }
    return {
        "tail_s": round(float(tail_s), 3),
        "eval_elapsed_s": round(float(eval_elapsed_s), 3),
        "per_gpu": per_gpu,
    }
