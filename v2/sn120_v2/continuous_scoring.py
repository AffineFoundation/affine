"""Affine continuous miner estimates. Inputs and outputs are fractions, not percent."""
import math

MODEL = "empirical-bayes-reml-v1"


def _pool(rows, extra):
    weights = [1.0 / (v + extra) for _, v in rows]
    total = math.fsum(weights)
    mean = math.fsum(w * x for w, (x, _) in zip(weights, rows)) / total
    # Restricted negative log likelihood, up to a constant and scale.
    loss = (math.log(total) - math.fsum(map(math.log, weights))
            + math.fsum(w * (x - mean)**2 for w, (x, _) in zip(weights, rows)))
    return mean, 1.0 / total, loss


def _variance(groups):
    """Fit one shared extra variance with a separate unknown mean per group."""
    groups = [g for g in groups if len(g) > 1]
    if not groups:
        return 0.0

    def loss(t):
        return math.fsum(_pool(g, t)[2] for g in groups)

    # Find a bracket on a geometric grid, refine it, and include exact zero.
    grid = [0.0] + [2.0**i for i in range(-32, 2)]
    best = min(range(len(grid)), key=lambda i: loss(grid[i]))
    lo, hi = grid[max(0, best-1)], grid[min(best+1, len(grid)-1)]
    for _ in range(32):
        left, right = (2*lo+hi)/3, (lo+2*hi)/3
        if loss(left) <= loss(right):
            hi = right
        else:
            lo = left
    return min((0.0, grid[best], (lo+hi)/2), key=loss)


def estimate(histories):
    """Map hotkey -> list of (gain, variance of gain, pairs) to active scores."""
    if not histories:
        return {}
    groups = {}
    for key, rows in histories.items():
        # A constant observed difference does not imply infinite precision.
        group = []
        for gain, variance, n in rows:
            if n < 2 or not -1 <= gain <= 1 or variance < 0 or not math.isfinite(variance):
                raise ValueError("invalid batch evidence")
            group.append((gain, max(variance, 1.0/(n*n))))
        groups[key] = group
    within = _variance(groups.values())
    pooled = {k: _pool(g, within)[:2] for k, g in groups.items()}
    population = list(pooled.values())
    between = _variance([population])
    center = _pool(population, between)[0]
    out = {}
    for key, (gain, variance) in pooled.items():
        # No cross-hotkey evidence is available for a singleton population.
        share = between / (between + variance) if len(population) > 1 else 1.0
        mean = center + share * (gain - center)
        sd = math.sqrt(share * variance)
        rows = histories[key]
        samples = sum(n for _, _, n in rows)
        raw = math.fsum(x*n for x, _, n in rows) / samples
        out[key] = dict(n=len(rows), samples=samples, observed=raw,
                        mean=mean, posterior_sd=sd, score=max(0.0, mean),
                        network_mean=center, network_sd=math.sqrt(between),
                        batch_sd=math.sqrt(within))
    return out
