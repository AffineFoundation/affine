"""Replay a finished run's outcomes.jsonl through DuelScheduler.

Measures generations and estimated GPU-minutes to crown vs full (players x K),
agreement with the full-data argmax of paired advantage, and winner stability
under 200 random-order bootstrap replays and split-half partitions.
"""

from __future__ import annotations

import argparse
import heapq
import json
import random
from pathlib import Path
from statistics import fmean

from .duel import DuelRequestSource, DuelScheduler, paired_advantage_winner


def _load_outcomes(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_bytes().splitlines()
        if line.strip()
    ]


def _infer_full_gpu_minutes(outcomes_path: Path, rows: list[dict]) -> float | None:
    timings_path = outcomes_path.parent / "timings.json"
    if not timings_path.is_file():
        return None
    try:
        timings = json.loads(timings_path.read_bytes())
    except (OSError, ValueError):
        return None
    phases = timings.get("phases", {})
    gpu_durations = [
        v["duration_s"]
        for k, v in phases.items()
        if k.startswith("gpu/") and isinstance(v, dict) and "duration_s" in v
    ]
    if gpu_durations:
        return sum(gpu_durations) / 60.0
    gen = phases.get("generate")
    if isinstance(gen, dict) and "duration_s" in gen:
        gpus = {r["gpu"] for r in rows if "gpu" in r and r["gpu"] is not None}
        n_gpus = max(1, len(gpus))
        return gen["duration_s"] * n_gpus / 60.0
    return None


def _extract_order_and_players(
    rows: list[dict],
    *,
    base_player: str = "base",
    tasks_path: Path | None = None,
) -> tuple[list, list[str], dict[tuple, dict]]:
    by_key: dict[tuple, dict] = {}
    seen_tasks = []
    seen_task_set = set()
    seen_players = []
    seen_player_set = set()

    for row in rows:
        tid = row["task_id"]
        p = row["player"]
        by_key[(tid, p)] = row
        if tid not in seen_task_set:
            seen_task_set.add(tid)
            seen_tasks.append(tid)
        if p not in seen_player_set:
            seen_player_set.add(p)
            seen_players.append(p)

    if tasks_path is not None and tasks_path.is_file():
        try:
            doc = json.loads(tasks_path.read_bytes())
            ordered = [t["task_id"] for t in doc.get("tasks", []) if t["task_id"] in seen_task_set]
            if len(ordered) == len(seen_tasks):
                seen_tasks = ordered
        except (OSError, ValueError, KeyError):
            pass

    if base_player in seen_player_set:
        players = [base_player] + sorted(p for p in seen_players if p != base_player)
    else:
        players = sorted(seen_players)
    return seen_tasks, players, by_key


def _run_one_replay(
    task_ids: list,
    players: list[str],
    by_key: dict[tuple, dict],
    *,
    base_player: str,
    wave_size: int,
    delta: float,
    min_waves: int,
    seed: int,
) -> tuple[str, dict, list[dict]]:
    sched = DuelScheduler(
        task_ids,
        players,
        base_player=base_player,
        wave_size=wave_size,
        delta=delta,
        min_waves=min_waves,
        seed=seed,
    )
    used_rows: list[dict] = []
    while not sched.done():
        wave_tasks, active_players = sched.next_wave()
        if not wave_tasks:
            break
        batch = [
            by_key[(tid, p)]
            for tid in wave_tasks
            for p in active_players
            if (tid, p) in by_key
        ]
        if not batch:
            break
        used_rows.extend(batch)
        sched.record(batch)
    return sched.winner(), sched.state(), used_rows


def _run_one_saturating_replay(
    task_ids: list,
    players: list[str],
    by_key: dict[tuple, dict],
    *,
    base_player: str,
    wave_size: int,
    delta: float,
    min_waves: int,
    seed: int,
    slots: int,
    wave_requests: int | None = None,
) -> tuple[str, dict, list[dict], float, float]:
    """Event-driven replay through DuelRequestSource keeping ``slots`` in-flight."""
    sched = DuelScheduler(
        task_ids,
        players,
        base_player=base_player,
        wave_size=wave_size,
        delta=delta,
        min_waves=min_waves,
        seed=seed,
    )
    source = DuelRequestSource(
        sched,
        wave_requests=wave_requests if wave_requests is not None else max(slots, wave_size * len(players)),
    )
    in_flight: list[tuple[float, int, dict]] = []
    used_rows: list[dict] = []
    seq = 0
    t_now = 0.0
    idle_slot_time = 0.0
    total_slot_time = 0.0
    drain_idle_time = 0.0
    drain_total_time = 0.0

    while not source.done():
        if len(in_flight) < slots:
            reqs = source.pull(slots - len(in_flight))
            for tid, _req_seed, p in reqs:
                row = by_key.get((tid, p))
                if row is None:
                    continue
                lat = float(row.get("latency_s") or 1.0)
                if lat <= 0.0:
                    lat = 1e-3
                seq += 1
                heapq.heappush(in_flight, (t_now + lat, seq, row))
        if not in_flight:
            break
        t_next, _, row = heapq.heappop(in_flight)
        dt = max(0.0, t_next - t_now)
        active_before = len(in_flight) + 1
        idle_before = max(0, slots - active_before)
        if dt > 0.0:
            drain_idle_time += idle_before * dt
            drain_total_time += slots * dt
            if source.has_budget():
                idle_slot_time += idle_before * dt
                total_slot_time += slots * dt
        t_now = t_next
        used_rows.append(row)
        source.record(row)

    idle_frac = idle_slot_time / total_slot_time if total_slot_time > 0.0 else 0.0
    drain_idle_frac = drain_idle_time / drain_total_time if drain_total_time > 0.0 else 0.0
    return source.winner(), source.state(), used_rows, idle_frac, drain_idle_frac


def replay_rows(
    rows: list[dict],
    *,
    task_ids: list | None = None,
    players: list[str] | None = None,
    base_player: str = "base",
    wave_size: int = 64,
    delta: float = 0.05,
    min_waves: int = 2,
    seed: int = 0,
    bootstrap: int = 200,
    splits: int = 200,
    full_gpu_minutes: float | None = None,
    saturating: bool = False,
    slots: int = 64,
) -> dict:
    """Replay outcome rows through DuelScheduler (or DuelRequestSource) and compute stability metrics."""
    inferred_tasks, inferred_players, by_key = _extract_order_and_players(
        rows, base_player=base_player
    )
    if task_ids is None:
        task_ids = inferred_tasks
    if players is None:
        players = inferred_players

    full_winner, full_scores = paired_advantage_winner(
        rows, players, base_player=base_player
    )
    if saturating:
        duel_winner, st, used_rows, idle_frac, drain_idle_frac = _run_one_saturating_replay(
            task_ids,
            players,
            by_key,
            base_player=base_player,
            wave_size=wave_size,
            delta=delta,
            min_waves=min_waves,
            seed=seed,
            slots=slots,
        )
    else:
        duel_winner, st, used_rows = _run_one_replay(
            task_ids,
            players,
            by_key,
            base_player=base_player,
            wave_size=wave_size,
            delta=delta,
            min_waves=min_waves,
            seed=seed,
        )
        idle_frac = None
        drain_idle_frac = None

    gens_used = len(used_rows)
    gens_full = len(players) * len(task_ids)
    gens_saved_frac = 1.0 - (gens_used / gens_full) if gens_full > 0 else 0.0

    tokens_used = sum(int(r.get("output_tokens") or 0) for r in used_rows)
    tokens_full = sum(int(r.get("output_tokens") or 0) for r in rows)
    token_saved_frac = (
        1.0 - (tokens_used / tokens_full)
        if tokens_full > 0
        else gens_saved_frac
    )

    if full_gpu_minutes is not None:
        used_frac = (tokens_used / tokens_full) if tokens_full > 0 else (gens_used / max(1, gens_full))
        est_gpu_min_used = full_gpu_minutes * used_frac
        est_gpu_min_saved = full_gpu_minutes * (1.0 - used_frac)
    else:
        est_gpu_min_used = None
        est_gpu_min_saved = None

    # 200 random-order bootstrap replays.
    boot_winners: dict[str, int] = {}
    boot_flips = 0
    boot_gens: list[int] = []
    boot_token_saved: list[float] = []
    boot_idle_fracs: list[float] = []
    for b in range(bootstrap):
        rng = random.Random(seed + 1 + b)
        shuffled = list(task_ids)
        rng.shuffle(shuffled)
        if saturating:
            bw, _, brows, bif, _ = _run_one_saturating_replay(
                shuffled,
                players,
                by_key,
                base_player=base_player,
                wave_size=wave_size,
                delta=delta,
                min_waves=min_waves,
                seed=seed + 1 + b,
                slots=slots,
            )
            boot_idle_fracs.append(bif)
        else:
            bw, _, brows = _run_one_replay(
                shuffled,
                players,
                by_key,
                base_player=base_player,
                wave_size=wave_size,
                delta=delta,
                min_waves=min_waves,
                seed=seed + 1 + b,
            )
        boot_winners[bw] = boot_winners.get(bw, 0) + 1
        if bw != full_winner:
            boot_flips += 1
        boot_gens.append(len(brows))
        btok = sum(int(r.get("output_tokens") or 0) for r in brows)
        boot_token_saved.append(
            1.0 - (btok / tokens_full) if tokens_full > 0 else 1.0 - (len(brows) / max(1, gens_full))
        )

    # Split-half stability.
    split_duel_agree = 0
    split_full_agree = 0
    mid = len(task_ids) // 2
    effective_splits = splits if mid >= 2 else 0
    for s in range(effective_splits):
        rng = random.Random(seed + 100_000 + s)
        perm = list(task_ids)
        rng.shuffle(perm)
        half_a, half_b = perm[:mid], perm[mid : 2 * mid]
        wa, _, _ = _run_one_replay(
            half_a,
            players,
            by_key,
            base_player=base_player,
            wave_size=wave_size,
            delta=delta,
            min_waves=min_waves,
            seed=seed + 200_000 + 2 * s,
        )
        wb, _, _ = _run_one_replay(
            half_b,
            players,
            by_key,
            base_player=base_player,
            wave_size=wave_size,
            delta=delta,
            min_waves=min_waves,
            seed=seed + 200_000 + 2 * s + 1,
        )
        if wa == wb:
            split_duel_agree += 1
        rows_a = [by_key[(t, p)] for t in half_a for p in players if (t, p) in by_key]
        rows_b = [by_key[(t, p)] for t in half_b for p in players if (t, p) in by_key]
        fa, _ = paired_advantage_winner(rows_a, players, base_player=base_player)
        fb, _ = paired_advantage_winner(rows_b, players, base_player=base_player)
        if fa == fb:
            split_full_agree += 1

    return {
        "players": players,
        "tasks": len(task_ids),
        "full_winner": full_winner,
        "duel_winner": duel_winner,
        "same_winner_as_full": duel_winner == full_winner,
        "stop_reason": st["stop_reason"],
        "waves": st["wave"],
        "retired": st["retired"],
        "generations_used": gens_used,
        "generations_full": gens_full,
        "generations_saved_fraction": gens_saved_frac,
        "tokens_used": tokens_used,
        "tokens_full": tokens_full,
        "token_saved_fraction": token_saved_frac,
        "full_gpu_minutes": full_gpu_minutes,
        "estimated_gpu_minutes_used": est_gpu_min_used,
        "estimated_gpu_minutes_saved": est_gpu_min_saved,
        "saturating": saturating,
        "slots": slots if saturating else None,
        "idle_slot_fraction": idle_frac,
        "drain_idle_slot_fraction": drain_idle_frac,
        "bootstrap": {
            "replays": bootstrap,
            "winner_flip_rate": boot_flips / bootstrap if bootstrap else 0.0,
            "mean_generations_used": fmean(boot_gens) if boot_gens else 0.0,
            "mean_token_saved_fraction": fmean(boot_token_saved) if boot_token_saved else 0.0,
            "mean_idle_slot_fraction": fmean(boot_idle_fracs) if boot_idle_fracs else None,
            "winner_counts": boot_winners,
        },
        "split_half": {
            "splits": effective_splits,
            "duel_agreement": split_duel_agree / effective_splits if effective_splits else None,
            "full_agreement": split_full_agree / effective_splits if effective_splits else None,
        },
        "full_scores": full_scores,
    }


def replay_file(
    outcomes_path: Path,
    *,
    base_player: str = "base",
    wave_size: int = 64,
    delta: float = 0.05,
    min_waves: int = 2,
    seed: int = 0,
    bootstrap: int = 200,
    splits: int = 200,
    full_gpu_minutes: float | None = None,
    saturating: bool = False,
    slots: int = 64,
) -> dict:
    outcomes_path = Path(outcomes_path)
    rows = _load_outcomes(outcomes_path)
    tasks_path = outcomes_path.parent / "tasks.json"
    task_ids, players, _ = _extract_order_and_players(
        rows, base_player=base_player, tasks_path=tasks_path
    )
    if full_gpu_minutes is None:
        full_gpu_minutes = _infer_full_gpu_minutes(outcomes_path, rows)
    return replay_rows(
        rows,
        task_ids=task_ids,
        players=players,
        base_player=base_player,
        wave_size=wave_size,
        delta=delta,
        min_waves=min_waves,
        seed=seed,
        bootstrap=bootstrap,
        splits=splits,
        full_gpu_minutes=full_gpu_minutes,
        saturating=saturating,
        slots=slots,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay outcomes.jsonl through DuelScheduler.")
    parser.add_argument("outcomes", type=Path, help="Path to outcomes.jsonl")
    parser.add_argument("--wave-size", type=int, default=64)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--min-waves", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--splits", type=int, default=200)
    parser.add_argument("--full-gpu-minutes", type=float, default=None)
    parser.add_argument("--saturating", action="store_true")
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    res = replay_file(
        args.outcomes,
        wave_size=args.wave_size,
        delta=args.delta,
        min_waves=args.min_waves,
        seed=args.seed,
        bootstrap=args.bootstrap,
        splits=args.splits,
        full_gpu_minutes=args.full_gpu_minutes,
        saturating=args.saturating,
        slots=args.slots,
    )
    if args.as_json:
        print(json.dumps(res, indent=2))
        return

    print(
        f"full_winner={res['full_winner']} duel_winner={res['duel_winner']} "
        f"same={res['same_winner_as_full']} stop={res['stop_reason']} waves={res['waves']}"
    )
    print(
        f"generations={res['generations_used']}/{res['generations_full']} "
        f"({res['generations_saved_fraction']:.1%} saved) "
        f"tokens={res['tokens_used']}/{res['tokens_full']} "
        f"({res['token_saved_fraction']:.1%} saved)"
    )
    if res["saturating"]:
        print(
            f"saturating(slots={res['slots']}): idle_slot_fraction={res['idle_slot_fraction']:.4f} "
            f"drain_idle_slot_fraction={res['drain_idle_slot_fraction']:.4f}"
        )
    if res["full_gpu_minutes"] is not None:
        print(
            f"gpu_minutes={res['estimated_gpu_minutes_used']:.2f}/{res['full_gpu_minutes']:.2f} "
            f"(saved {res['estimated_gpu_minutes_saved']:.2f} GPU-min)"
        )
    b = res["bootstrap"]
    s = res["split_half"]
    print(
        f"bootstrap({b['replays']}): flip_rate={b['winner_flip_rate']:.3f} "
        f"mean_gens={b['mean_generations_used']:.1f} "
        f"mean_tok_saved={b['mean_token_saved_fraction']:.1%}"
    )
    if s["splits"]:
        print(
            f"split_half({s['splits']}): duel_agree={s['duel_agreement']:.3f} "
            f"full_agree={s['full_agreement']:.3f}"
        )


if __name__ == "__main__":
    main()
