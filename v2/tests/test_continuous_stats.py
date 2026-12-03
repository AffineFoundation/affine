"""Finite-sample and update-cost checks for continuous paired statistics.

The simulations use a NumPy replicas for speed.  A small deterministic batch is
also replayed through BettingTest itself, so the replica cannot quietly test a
ifferent algorithm.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sn120_v2.continuous.stats import BettingTest, MixBetTest

ALPHA = .02
DRAWS = 8_000
PATHS = 6_000
SEED = 120_068
LOWER_CHECKS = (100, 500, 2_000, DRAWS)


def _crown_batch(source, *, paths: int = PATHS, draws: int = DRAWS) -> float:
    """Vectorize independent paths, retaining the exact scalar recurrences."""
    total = np.zeros(paths)
    sumsq = np.zeros(paths)
    capital = np.ones(paths)
    rejected = np.zeros(paths, dtype=bool)
    for step in range(draws):
        d = source(step)
        assert d.shape == (paths,) and np.all(np.abs(d) <= 1)
        mu = total / (step + 2.0)
        variance = np.maximum((sumsq + .5) / (step + 2.0) - mu * mu, 1e-6)
        lam = np.minimum(.5, np.maximum(0.0, mu / (variance + mu * mu)))
        capital *= np.maximum(0.0, 1.0 + lam * d)
        rejected |= capital >= 1.0 / ALPHA
        total += d
        sumsq += d * d
    return float(np.mean(rejected))


def _lower_batch(source, *, paths: int, draws: int = DRAWS, grid_points: int = 41) -> float:
    """Uniform(-.2,.2) lower-bound coverage at every audit sample size."""
    thetas = np.linspace(-.2, .2, grid_points)
    total = np.zeros(paths)
    sumsq = np.zeros(paths)
    log_capital = np.zeros((paths, grid_points))
    covered = np.ones(paths, dtype=bool)
    for step in range(draws):
        d = source(step)
        mu = total / (step + 2.0)
        variance = np.maximum((sumsq + .5) / (step + 2.0) - mu * mu, 1e-6)
        delta = mu[:, None] - thetas
        lam = np.minimum(.5 / (1.0 + thetas),
                         np.maximum(0.0, delta / (variance[:, None] + delta * delta)))
        factors = np.maximum(0.0, 1.0 + lam * (d[:, None] - thetas))
        # Log products avoid overflow for irrelevant, very negative grid means.
        log_capital += np.log(factors, out=np.full_like(factors, -np.inf), where=factors > 0)
        total += d
        sumsq += d * d
        if step + 1 in LOWER_CHECKS:
            # LB <= 0 exactly when theta zero has not been rejected.
            covered &= log_capital[:, np.where(thetas == 0.0)[0][0]] < math.log(1 / ALPHA)
    return float(np.mean(covered))


def _uniform_source(seed: int, paths: int, mean: float = 0.0):
    rng = np.random.default_rng(seed)

    def source(step: int) -> np.ndarray:
        del step
        return rng.uniform(-.2, .2, paths) + mean

    return source


def _paired_bernoulli_source(seed: int, paths: int, p: float = .68):
    """Seat minus the mean of two independent king Bernoulli outcomes."""
    rng = np.random.default_rng(seed)

    def source(step: int) -> np.ndarray:
        del step
        seat = rng.random(paths) < p
        kings = rng.random((2, paths)) < p
        return seat.astype(float) - kings.mean(axis=0)

    return source


def test_mixbet_null_crossing_over_8000_paired_bernoulli_draws():
    paths, alpha = 10_000, .05
    source = _paired_bernoulli_source(SEED + 30, paths)
    lambdas = np.geomspace(.01, .5, 12)
    capital = np.zeros((paths, len(lambdas)))
    crossed = np.zeros(paths, dtype=bool)
    for step in range(8_000):
        d = source(step)
        factors = 1 + d[:, None] * lambdas
        capital += np.log(factors, out=np.full_like(factors, -np.inf), where=factors > 0)
        top = capital.max(axis=1)
        mixture = top + np.log(np.exp(capital - top[:, None]).mean(axis=1))
        crossed |= mixture >= -math.log(alpha)
    # This acceptance bound allows two Monte Carlo standard errors at alpha.
    assert crossed.mean() <= alpha + 2 * math.sqrt(alpha * (1 - alpha) / paths)


def test_mixbet_matches_fixed_bet_mixture_and_lower_grid():
    test = MixBetTest(alpha=.05, grid_points=17)
    independent = np.zeros((17, 12))
    crown = np.zeros(12)
    for d in [.02, -.01, .03, .015]:
        test.update(d)
        independent += np.log(1 + np.array(test.thetas)[:, None] * 0 + (d - np.array(test.thetas)[:, None]) * np.array(test.lambdas))
        crown += np.log(1 + d * np.array(test.lambdas))
    assert math.log(test.crown_capital) == pytest.approx(float(np.log(np.exp(crown).mean())))
    assert math.log(test.crown_capital) >= test._mixture(test.log_crown) - 1e-12
    assert test.lower == max((theta for theta, row in zip(test.thetas, test.log_lower)
                              if test._mixture(row) >= -math.log(test.alpha)), default=test.thetas[0])


@pytest.fixture(scope="module")
def calibrated_simulation() -> dict[str, float]:
    # Independent seeds make each reported Monte Carlo estimate reproducible.
    null_zero = _crown_batch(_uniform_source(SEED, PATHS))
    null_negative = _crown_batch(_uniform_source(SEED + 1, PATHS, -.01))
    null_paired = _crown_batch(_paired_bernoulli_source(SEED + 2, PATHS))
    positive = _crown_batch(_uniform_source(SEED + 3, PATHS, .02))
    lower_coverage = _lower_batch(_uniform_source(SEED + 4, 1_200), paths=1_200)
    return {
        "zero": null_zero,
        "negative": null_negative,
        "paired": null_paired,
        "positive": positive,
        "lower_coverage": lower_coverage,
    }


def test_betting_lambda_is_predictable_and_matches_an_independent_update():
    prefix = [.012, -.007, .018, -.003]
    actual = BettingTest(alpha=ALPHA, grid_lo=-.04, grid_hi=.04, grid_points=17)
    for d in prefix:
        actual.update(d)
    old_sum, old_sumsq, old_n = actual.sum, actual.sumsq, actual.n
    mu = old_sum / (old_n + actual.prior_weight)
    variance = max((old_sumsq + actual.prior_weight * .25) /
                   (old_n + actual.prior_weight) - mu * mu, 1e-6)
    d = -.011
    expected = []
    for theta in actual.thetas:
        delta = mu - theta
        lam = min(.5 / (1 + theta), max(0.0, delta / (variance + delta * delta)))
        expected.append(max(0.0, 1 + lam * (d - theta)))
    before = actual.lower_capital.copy()
    actual.update(d)
    assert actual.lower_capital == pytest.approx([a * b for a, b in zip(before, expected)])
    assert (actual.n, actual.sum, actual.sumsq) == (old_n + 1, old_sum + d, old_sumsq + d * d)


def test_update_writes_exactly_two_capitals_per_grid_point():
    class CountingList(list):
        writes = 0

        def __setitem__(self, index, value):
            type(self).writes += 1
            super().__setitem__(index, value)

    for points in (11, 101):
        test = BettingTest(grid_points=points)
        test.lower_capital = CountingList(test.lower_capital)
        test.upper_capital = CountingList(test.upper_capital)
        CountingList.writes = 0
        for _ in range(9):
            test.update(.01)
        assert CountingList.writes == 2 * points * 9
        # Per-update work is O(grid); observations themselves are not retained.
        assert len(test.lower_capital) == len(test.upper_capital) == points
        assert not hasattr(test, "observations")


def test_vectorized_simulator_matches_scalar_betting_test():
    paths, draws, grid_points = 4, 120, 21
    source = _paired_bernoulli_source(SEED + 10, paths)
    samples = np.array([source(step) for step in range(draws)])
    tests = [BettingTest(alpha=ALPHA, grid_points=grid_points) for _ in range(paths)]
    ever_rejected = np.zeros(paths, dtype=bool)
    for row in samples:
        for index, (test, d) in enumerate(zip(tests, row)):
            test.update(float(d))
            ever_rejected[index] |= test.signal
    crown_rate = _crown_batch(_paired_bernoulli_source(SEED + 10, paths), paths=paths, draws=draws)
    assert crown_rate == pytest.approx(float(ever_rejected.mean()))
    for test in tests:
        assert test.n == draws
        assert -.5 <= test.mean <= .5

    paths, draws, grid_points = 4, max(LOWER_CHECKS), 41
    source = _uniform_source(SEED + 20, paths)
    samples = np.array([source(step) for step in range(draws)])
    tests = [BettingTest(alpha=ALPHA, grid_points=grid_points) for _ in range(paths)]
    all_covered = np.ones(paths, dtype=bool)
    for step, row in enumerate(samples, 1):
        for index, (test, d) in enumerate(zip(tests, row)):
            test.update(float(d))
        if step in LOWER_CHECKS:
            all_covered &= np.array([test.lower >= 0 for test in tests])
    # Use only these paths, exactly as the module's calibrated coverage run does.
    coverage = _lower_batch(_uniform_source(SEED + 20, paths), paths=paths, draws=draws)
    assert coverage == pytest.approx(float(all_covered.mean()))


def test_null_anytime_false_crown_rates_include_monte_carlo_error(calibrated_simulation):
    # A conservative two-standard-error allowance, rather than a loose fixed pad.
    mc_error = 2 * math.sqrt(ALPHA * (1 - ALPHA) / PATHS)
    for name in ("zero", "negative", "paired"):
        rate = calibrated_simulation[name]
        assert rate <= ALPHA + mc_error, (
            f"{name} null false-crown rate {rate:.6f} exceeds "
            f"alpha {ALPHA} + Monte Carlo error {mc_error:.6f}"
        )


def test_positive_synthetic_mean_crowns(calibrated_simulation):
    assert calibrated_simulation["positive"] >= .99


def test_uniform_lower_bound_anytime_coverage_at_audit_sizes(calibrated_simulation):
    paths = 1_200
    mc_error = 2 * math.sqrt(ALPHA * (1 - ALPHA) / paths)
    coverage = calibrated_simulation["lower_coverage"]
    assert coverage >= 1 - ALPHA - mc_error, (
        f"uniform LB coverage {coverage:.6f} is below the Monte Carlo allowance"
    )
