"""Affine continuous miner estimates. Inputs and outputs are fractions, not percent."""
import math

MODEL = "bayesian-spread-v2"
PRIOR_SD = 0.02  # Half-normal scale for the between-hotkey SD, in gain units.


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


def _posterior(population):
    """Integrate the common mean analytically and the between-miner SD numerically."""
    grid = []
    # Midpoint quadrature in log(s) on [~7e-13, 2]. Include ds/dlog(s).
    for j in range(720):
        s = 2 * math.exp(-(j + .5) / 25)
        center, center_var, loss = _pool(population, s*s)
        log_mass = math.log(s) - .5 * (loss + (s/PRIOR_SD)**2)
        grid.append((log_mass, s, center, center_var))
    peak = max(row[0] for row in grid)
    mass = math.fsum(math.exp(row[0] - peak) for row in grid)
    return [(math.exp(log_mass - peak)/mass, s, center, center_var)
            for log_mass, s, center, center_var in grid if log_mass >= peak - 45]


def _moments(gain, variance, posterior):
    if not posterior:
        return gain, math.sqrt(variance)
    conditional = []
    for weight, s, center, center_var in posterior:
        share = s*s / (s*s + variance)
        mu = center + share * (gain - center)
        var = share * variance + (1 - share)**2 * center_var
        conditional.append((weight, mu, var))
    mean = math.fsum(w * m for w, m, _ in conditional)
    total = math.fsum(w * (v + (m - mean)**2) for w, m, v in conditional)
    return mean, math.sqrt(total)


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
    posterior = _posterior(population) if len(population) > 1 else []
    center = math.fsum(w*m for w, _, m, _ in posterior) if posterior else population[0][0]
    spread = math.fsum(w*s for w, s, _, _ in posterior) if posterior else None
    out = {}
    for key, (gain, variance) in pooled.items():
        mean, sd = _moments(gain, variance, posterior)
        rows = histories[key]
        samples = sum(n for _, _, n in rows)
        raw = math.fsum(x*n for x, _, n in rows) / samples
        out[key] = dict(n=len(rows), samples=samples, observed=raw,
                        mean=mean, posterior_sd=sd, score=max(0.0, mean),
                        network_mean=center, network_sd=spread,
                        batch_sd=math.sqrt(within))
    return out
