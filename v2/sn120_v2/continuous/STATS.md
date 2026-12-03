# Continuous paired statistics

## Scope

Each observation is a paired difference: the seat result minus the mean of the
two-copy king results. Differences are bounded in `[-1, 1]`. The crown tests
whether the mean difference exceeds `crown_threshold`.

`MixBetTest` is the default crown test. It mixes twelve fixed bets with
lambdas geometrically spaced from 0.01 to 0.5 and uniform mixture weights.
Every component is a nonnegative test martingale for bounded differences under
the boundary null; therefore the mixture is exactly Ville-valid. It computes
products in log space and uses logsumexp. The lower bound applies the same
mixture over the configured threshold grid.

On the real production paired differences, this fixed-bet mixture has more
power than aGRAPA for effects between 0.005 and 0.03: aGRAPA's early smoothing
can over-bet and lose power. `alpha = 0.2` per batch was rejected: simulation
crowned 8% of true-null batches within 8,000 draws, versus approximately 1.7%
at `alpha = 0.05`. The final default crown alpha is 0.02. The default futility
rule is fixed-z with `z = 0.5`, margin
0.005 and at least 1,000 draws; decisions are checked every 50 paired draws.

`BettingTest` is the retained aGRAPA finite-sample anytime test. Its
`signal` becomes true when crown capital reaches `1 / alpha`. The crown
capital is a nonnegative supermartingale under a null mean at or below the
threshold, so Ville's inequality gives an optional-stopping error probability
of at most `alpha`.

`NormalMixtureCS` is an asymptotic Gaussian-mixture comparison estimator.
`EmpiricalBernsteinCS` is a comparison boundary, not a replacement for the
production crown. Neither alternative inherits the exact crown guarantee.

The minimum-draw rule belongs to the scheduler, not `BettingTest.signal`.
Futility is a separate decision and does not turn a stopped negative result
into a crown.

## Predictable update

At update `n`, lambda is computed from the previous `n - 1` observations and
the fixed prior only. The new difference multiplies capital after lambda is
fixed. Lower and upper grid capitals test their respective one-sided boundary
nulls. The grid approximation is conservative; configured spacing is part of
the statistical configuration.

Each update visits every grid point once for the lower capital and once for
the upper capital. Runtime is `O(grid_points)` per observation and memory is
`O(grid_points)`. Only count, sum, sum of squares and capitals are retained;
observation history is not retained.

## Calibrated validation

`v2/tests/test_continuous_stats.py` uses fixed seeds and vectorized NumPy
replicas. It replays small deterministic batches through the scalar
`BettingTest` to check both crown and lower-bound behavior, independently
checks predictable lambda updates, and counts grid-capital writes.

The simulation uses 8,000 draws per path and an anytime crown decision at any
draw. Null crown tests use 6,000 paths with `alpha = 0.02`. The acceptance
limit is `alpha + 2 * sqrt(alpha * (1 - alpha) / 6000)`, approximately
`0.023612`: alpha plus two estimated Monte Carlo standard errors. Uniform
lower-bound coverage uses 1,200 paths, a 41-point grid and checks at 100, 500,
2,000 and 8,000 draws; coverage must hold at every check. Its limit is
`1 - alpha` minus two Monte Carlo standard errors, approximately `0.971915`.

Observed deterministic results:

| Synthetic source | Metric | Result |
| --- | --- | ---: |
| `Uniform(-0.2, 0.2)`, mean 0 | anytime false crowns | 0.008833 |
| uniform shifted to mean -0.01 | anytime false crowns | 0.000000 |
| paired Bernoulli `p = 0.68` | anytime false crowns | 0.011000 |
| uniform shifted to mean +0.02 | anytime crowns | 1.000000 |
| `Uniform(-0.2, 0.2)` | uniform lower-bound coverage | 1.000000 |

The paired Bernoulli observation is `Bernoulli(p) - mean(Bernoulli(p),
Bernoulli(p))`, with independent seat and king draws. Its mean is zero under
the null. Positive power requires at least 99% crowned paths.

These simulations are regression checks, not a new proof and not a blanket
validation of either non-exact comparison estimator.
