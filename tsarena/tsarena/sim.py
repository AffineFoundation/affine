import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import fmean

from .duel import DuelScheduler, paired_advantage_winner
from .rating import rate, stability


def simulate(accuracies, k, seed=42):
    rng = random.Random(seed)
    names = ["base"] + [f"p{i}" for i in range(1, len(accuracies))]
    return names, [
        {"player": p, "task_id": i, "correct": int(rng.random() < a)}
        for i in range(k)
        for p, a in zip(names, accuracies)
    ]


def _sim_duel_chunk(args):
    accuracies, k, wave_size, delta, min_waves, seeds = args
    names = ["base"] + [f"p{i}" for i in range(1, len(accuracies))]
    batch_names = names[1:]
    true_best = max(batch_names, key=lambda p: (accuracies[names.index(p)], -names.index(p)))
    task_ids = list(range(k))

    gens = []
    duel_correct = 0
    full_correct = 0
    agree = 0
    glr_stops = 0

    for seed in seeds:
        rng = random.Random(seed)
        by_key = {}
        correct_counts = {p: 0 for p in batch_names}
        for tid in task_ids:
            for p, a in zip(names, accuracies):
                c = int(rng.random() < a)
                by_key[(tid, p)] = {"task_id": tid, "player": p, "correct": c}
                if p != "base":
                    correct_counts[p] += c

        # On complete paired data (all players answer all K tasks without errors),
        # net discordant paired advantage sum_j (w_ij - w_ji) is an exact affine
        # function of total correct answers, matching paired_advantage_winner.
        full_winner = max(batch_names, key=lambda p: (correct_counts[p], -names.index(p)))

        sched = DuelScheduler(
            task_ids,
            names,
            wave_size=wave_size,
            delta=delta,
            min_waves=min_waves,
            seed=seed,
        )
        while not sched.done():
            wave_tasks, active_players = sched.next_wave()
            if not wave_tasks:
                break
            sched.record([by_key[(tid, p)] for tid in wave_tasks for p in active_players])

        duel_winner = sched.winner()
        st = sched.state()
        gens.append(st["generations_used"])
        duel_correct += int(duel_winner == true_best)
        full_correct += int(full_winner == true_best)
        agree += int(duel_winner == full_winner)
        glr_stops += int(st["stop_reason"] == "glr_stop")

    return gens, duel_correct, full_correct, agree, glr_stops


def compare_duel(
    accuracies,
    *,
    k: int = 1024,
    epochs: int = 500,
    wave_size: int = 64,
    delta: float = 0.05,
    min_waves: int = 2,
    seed: int = 0,
    workers: int = 8,
) -> dict:
    """Compare DuelScheduler vs full paired evaluation across simulated epochs."""
    seeds = [seed + i for i in range(epochs)]
    eff_workers = max(1, min(workers, epochs))
    jobs = [
        (accuracies, k, wave_size, delta, min_waves, seeds[i::eff_workers])
        for i in range(eff_workers)
    ]
    if eff_workers > 1:
        with ProcessPoolExecutor(eff_workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_sim_duel_chunk, jobs))
    else:
        parts = [_sim_duel_chunk(jobs[0])]

    gens = [g for part in parts for g in part[0]]
    duel_correct = sum(part[1] for part in parts)
    full_correct = sum(part[2] for part in parts)
    agree = sum(part[3] for part in parts)
    glr_stops = sum(part[4] for part in parts)
    full_gens = len(accuracies) * k
    mean_gens = fmean(gens)
    return {
        "players": len(accuracies),
        "batches": len(accuracies) - 1,
        "k": k,
        "epochs": epochs,
        "wave_size": wave_size,
        "delta": delta,
        "min_waves": min_waves,
        "full_generations": full_gens,
        "mean_generations": mean_gens,
        "generations_saved_fraction": 1.0 - (mean_gens / full_gens),
        "p_duel_correct": duel_correct / epochs,
        "p_full_correct": full_correct / epochs,
        "agreement_with_full": agree / epochs,
        "glr_stop_rate": glr_stops / epochs,
    }


BENCHMARK_CASES = {
    "close-9": [0.60, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67],
    "spread-9": [0.55, 0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.66, 0.70],
    "batch-16": [0.55] + [round(0.50 + 0.012 * i, 3) for i in range(16)],
}


def _print_duel_result(label: str, r: dict) -> None:
    print(
        f"{label:10s} (N={r['batches']:2d}, K={r['k']}, epochs={r['epochs']}): "
        f"gens={r['mean_generations']:7.1f}/{r['full_generations']} "
        f"({r['generations_saved_fraction']:5.1%} saved)  "
        f"P(duel)={r['p_duel_correct']:.3f}  "
        f"P(full)={r['p_full_correct']:.3f}  "
        f"agree={r['agreement_with_full']:.3f}  "
        f"glr_stop={r['glr_stop_rate']:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--accuracies",
        type=float,
        nargs="+",
        default=[0.60, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67],
    )
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--compare-duel", action="store_true")
    parser.add_argument("--suite", action="store_true", help="Run all 3 duel benchmark cases")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--wave-size", type=int, default=64)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--min-waves", type=int, default=2)
    args = parser.parse_args()

    if args.suite:
        for label, accs in BENCHMARK_CASES.items():
            res = compare_duel(
                accs,
                k=args.k,
                epochs=args.epochs,
                wave_size=args.wave_size,
                delta=args.delta,
                min_waves=args.min_waves,
                seed=args.seed,
                workers=args.workers,
            )
            _print_duel_result(label, res)
    elif args.compare_duel:
        res = compare_duel(
            args.accuracies,
            k=args.k,
            epochs=args.epochs,
            wave_size=args.wave_size,
            delta=args.delta,
            min_waves=args.min_waves,
            seed=args.seed,
            workers=args.workers,
        )
        _print_duel_result("custom", res)
    else:
        names, rows = simulate(args.accuracies, args.k, args.seed)
        winner, scores = paired_advantage_winner(rows, names)
        result = rate(rows, names)
        s = stability(rows, names, workers=args.workers)
        print(f"duel_winner={winner}")
        print("player  acc    theta   sigma   ts_mu  ts_sig  top1")
        for name, sc in sorted(scores.items(), key=lambda x: -x[1]["theta"]):
            r = result["players"][name]
            print(
                f"{name:6} {r['accuracy']:.3f}  {sc['theta']:+.3f}  {sc['sigma']:.3f}  "
                f"{r['mu']:.3f}  {r['sigma']:.3f}  {s['bootstrap_top1'][name]:.3f}"
            )
        print(
            f"draw={result['draw_probability']:.4f} tau={s['kendall_tau']:.4f} agreement={s['top1_agreement']:.3f}"
        )
