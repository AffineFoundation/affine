import argparse
import random

from .rating import rate, stability


def simulate(accuracies, k, seed=42):
    rng = random.Random(seed)
    names = ["base"] + [f"p{i}" for i in range(1, len(accuracies))]
    return names, [
        {"player": p, "task_id": i, "correct": int(rng.random() < a)}
        for i in range(k)
        for p, a in zip(names, accuracies)
    ]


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
    args = parser.parse_args()
    names, rows = simulate(args.accuracies, args.k, args.seed)
    result = rate(rows, names)
    s = stability(rows, names, workers=args.workers)
    print("player  acc     mu     sigma  mu-3sigma  top1")
    for name, r in sorted(result["players"].items(), key=lambda x: -x[1]["mu"]):
        print(
            f"{name:6} {r['accuracy']:.3f}  {r['mu']:.3f}  {r['sigma']:.3f}  {r['conservative']:.3f}    {s['bootstrap_top1'][name]:.3f}"
        )
    print(
        f"draw={result['draw_probability']:.4f} tau={s['kendall_tau']:.4f} agreement={s['top1_agreement']:.3f}"
    )
