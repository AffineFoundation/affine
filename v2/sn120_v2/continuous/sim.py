"""Discrete-event simulator using the same DecisionEngine as live and replay."""
from __future__ import annotations

import heapq
import json
import random
import time
from pathlib import Path

from .config import ContinuousConfig
from .engine import Batch, DecisionEngine


def simulate(config: ContinuousConfig, *, n_batches: int = 12, max_draws: int = 2000,
             seed: int = 7, arrival_times=None, train_durations=None, effects=None,
             task_pass=None, draw_throughput: float = 1.0) -> dict:
    arrivals = list(arrival_times) if arrival_times is not None else [0.0] * n_batches
    durations = list(train_durations) if train_durations is not None else [0.0] * n_batches
    effects = list(effects) if effects is not None else [0.0] * n_batches
    if not all(len(rows) == n_batches for rows in (arrivals, durations, effects)):
        raise ValueError("arrival_times, train_durations and effects must cover every batch")
    if draw_throughput <= 0 or any(value < 0 for value in arrivals + durations):
        raise ValueError("times must be nonnegative and draw throughput positive")
    rng = random.Random(seed)
    task_p = task_pass or {f"task-{i}": .68 for i in range(64)}
    tasks = list(task_p)
    engine = DecisionEngine(config, list(range(config.king_gpus + config.seat_gpus)), clock=lambda: int(time.time()))
    engine.queued = n_batches
    arrivals_heap = [(arrivals[i], i) for i in range(n_batches)]
    heapq.heapify(arrivals_heap)
    training = []
    draw_end, next_draw, busy = 0.0, 0.0, 0.0
    waits, crown_times, retired = [], {}, set()

    while engine.draw + 1 < max_draws:
        active = any(seat.batch.batch_id not in retired for seat in engine.seats.values())
        events = [next_draw] if active else []
        if training:
            events.append(training[0][0])
        if arrivals_heap and engine.gpus.free:
            events.append(arrivals_heap[0][0])
        if not events:
            break
        now = max(draw_end, min(events))
        draw_end = now
        if training and training[0][0] <= now:
            done, i, gpu = heapq.heappop(training)
            busy += durations[i]
            waits.append(done - arrivals[i])
            engine.gpus.release(gpu)
            engine.add_seat(Batch(f"b{i}", f"hk{i}", i, i, f"lora{i}", effect=effects[i]), gpu, cursor=engine.draw)
            continue
        if arrivals_heap and arrivals_heap[0][0] <= now and engine.gpus.free:
            at, i = heapq.heappop(arrivals_heap)
            gpu = engine.gpus.free[0]
            engine.gpus.assign(gpu, "training", str(i))
            heapq.heappush(training, (at + durations[i], i, gpu))
            continue
        if not active:
            continue
        draw = engine.draw = engine.draw + 1
        task_id = rng.choice(tasks)
        kings = [int(rng.random() < task_p[task_id]) for _ in range(2)]
        king_rows = []
        for sample, passed in enumerate(kings):
            row = {"draw": draw, "task_id": task_id, "rollout_seed": draw, "sample": sample,
                   "model": "king", "model_version": engine.head_version, "generation": engine.generation,
                   "code": "P" if passed else "F", "pass": passed, "anchor": False, "gpu": engine.gpus.king_gpus[sample % len(engine.gpus.king_gpus)]}
            king_rows.append(row)
            engine.record_king(row)
        for seat in list(engine.seats.values()):
            passed = int(rng.random() < max(0, min(1, task_p[task_id] + seat.batch.effect)))
            row = {"draw": draw, "task_id": task_id, "rollout_seed": draw, "sample": 0,
                   "model": seat.batch.batch_id, "model_version": seat.model_version, "generation": seat.generation,
                   "code": "P" if passed else "F", "pass": passed, "anchor": False, "gpu": seat.gpu}
            retired_before = seat.batch.batch_id in retired
            engine.update(seat, row, *king_rows)
            if not retired_before and seat.batch.batch_id not in engine.seats:
                retired.add(seat.batch.batch_id)
        for seat in engine.signals():
            if seat.batch.batch_id in retired:
                continue
            crown_times[seat.batch.batch_id] = now
            retired.add(seat.batch.batch_id)
            engine.crown(seat)
            break
        engine.pending_king.pop(draw, None)
        next_draw = now + draw_throughput
        busy += draw_throughput * (2 + len(engine.seats))

    # Stop the shared stream at max_draws, then drain already-arrived work.
    # Each completed seat receives its own bounded evidence stream; this does
    # not fabricate paired rows or use a separate decision implementation.
    stream_draws = engine.draw + 1
    drain = 0
    while (arrivals_heap or training or engine.seats) and drain < n_batches * (task_cap_limit := config.task_cap) + n_batches + 2:
        drain += 1
        if training:
            done, i, gpu = heapq.heappop(training)
            draw_end = max(draw_end, done)
            busy += durations[i]
            waits.append(done - arrivals[i])
            engine.gpus.release(gpu)
            engine.add_seat(Batch(f"b{i}", f"hk{i}", i, i, f"lora{i}", effect=effects[i]), gpu, cursor=engine.draw)
            continue
        if engine.seats:
            for seat in list(engine.seats.values()):
                draw = engine.draw = engine.draw + 1
                task_id = rng.choice(tasks)
                king_rows = []
                for sample in range(2):
                    passed = int(rng.random() < task_p[task_id])
                    row = {"draw": draw, "task_id": task_id, "rollout_seed": draw, "sample": sample,
                           "model": "king", "model_version": engine.head_version, "generation": engine.generation,
                           "code": "P" if passed else "F", "pass": passed, "anchor": False, "gpu": engine.gpus.king_gpus[0]}
                    king_rows.append(row)
                    engine.record_king(row)
                passed = int(rng.random() < max(0, min(1, task_p[task_id] + seat.batch.effect)))
                row = {"draw": draw, "task_id": task_id, "rollout_seed": draw, "sample": 0,
                       "model": seat.batch.batch_id, "model_version": seat.model_version, "generation": seat.generation,
                       "code": "P" if passed else "F", "pass": passed, "anchor": False, "gpu": seat.gpu}
                engine.update(seat, row, *king_rows)
                for winner in engine.signals():
                    crown_times[winner.batch.batch_id] = draw_end
                    engine.crown(winner)
                    break
                engine.pending_king.pop(draw, None)
            continue
        if arrivals_heap and engine.gpus.free:
            at, i = heapq.heappop(arrivals_heap)
            draw_end = max(draw_end, at)
            gpu = engine.gpus.free[0]
            engine.gpus.assign(gpu, "training", str(i))
            heapq.heappush(training, (draw_end + durations[i], i, gpu))
    if arrivals_heap or training or engine.seats:
        raise RuntimeError("simulation drain did not quiesce")
    target = next((f"b{i}" for i, effect in enumerate(effects) if effect == .01), "")
    crown_at = next((crown_times.get(king["seat"]["batch_id"]) for king in engine.kings if king["seat"]["batch_id"] == target), None)
    horizon = max([draw_end, *arrivals, *(done for done, *_ in training)])
    return {"null_world_false_crowns": int(bool(engine.kings) and all(effect == 0 for effect in effects)),
            "time_to_crown_0_01": crown_at, "seat_churn": sum(engine.removed.values()),
            "queue_wait": sum(waits) / len(waits) if waits else 0.0,
            "gpu_utilization": min(1.0, busy / max(1e-9, horizon * len(engine.gpus.roles))),
            "crowns": len(engine.kings), "draws": stream_draws, "removed": dict(engine.removed)}


def load_inputs(path) -> dict:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("simulation input must be a JSON object")
    allowed = {"arrival_times", "train_durations", "effects", "task_pass", "n_batches"}
    return {key: raw[key] for key in allowed if key in raw}
