"""Incremental paired tests. Every observation is seat minus two-copy king mean.

Only BettingTest and MixBetTest are exact finite-sample anytime tests. The
normal-mixture method is a comparison estimator, not an exact crown test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist


def _grid(lo: float, hi: float, points: int) -> list[float]:
    return [lo + (hi - lo) * i / (points - 1) for i in range(points)]


class BettingTest:
    """Predictable aGRAPA capital for bounded paired differences.

    The lambda at update n depends only on the first n-1 observations. A grid
    stores independent capitals; lower and upper bounds reject the appropriate
    one-sided boundary null. Grid bounds are conservative approximations to
    their continuous counterparts (grid spacing is explicit in configuration).
    """

    exact = True

    def __init__(self, *, alpha: float = .01, theta: float = 0.0,
                 grid_lo: float = -.2, grid_hi: float = .2, grid_points: int = 401,
                 lambda_c: float = .5, prior_weight: float = 2.0):
        if not 0 < alpha < 1 or not -1 <= theta <= 1 or grid_points < 2 or not 0 < lambda_c <= 1:
            raise ValueError("invalid betting-test configuration")
        self.alpha, self.theta = alpha, theta
        self.thetas = _grid(grid_lo, grid_hi, grid_points)
        self.lambda_c, self.prior_weight = lambda_c, prior_weight
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.lower_capital = [1.0] * grid_points
        self.upper_capital = [1.0] * grid_points
        self.crown_capital = 1.0

    @property
    def mean(self) -> float:
        return self.sum / self.n if self.n else 0.0

    @property
    def variance(self) -> float:
        return max(0.0, self.sumsq / self.n - self.mean ** 2) if self.n else 0.0

    @property
    def se(self) -> float:
        return math.sqrt(self.variance / self.n) if self.n > 1 else 0.0

    def update(self, d: float) -> None:
        if not isinstance(d, (float, int)) or not math.isfinite(d) or not -1 <= d <= 1:
            raise ValueError("a paired difference must be finite and in [-1, 1]")
        weight = self.prior_weight
        mu = self.sum / (self.n + weight)
        variance = (self.sumsq + weight * .25) / (self.n + weight) - mu * mu
        variance = max(variance, 1e-6)
        n = self.n + 1
        for i, theta in enumerate(self.thetas):
            delta = mu - theta
            lam = min(self.lambda_c / (1 + theta), max(0.0, delta / (variance + delta * delta)))
            self.lower_capital[i] *= max(0.0, 1 + lam * (d - theta))
            lam = min(self.lambda_c / (1 - theta), max(0.0, -delta / (variance + delta * delta)))
            self.upper_capital[i] *= max(0.0, 1 - lam * (d - theta))
        delta = mu - self.theta
        lam = min(self.lambda_c / (1 + self.theta), max(0.0, delta / (variance + delta * delta)))
        self.crown_capital *= max(0.0, 1 + lam * (d - self.theta))
        self.n, self.sum, self.sumsq = n, self.sum + d, self.sumsq + d * d

    @property
    def signal(self) -> bool:
        return self.crown_capital >= 1 / self.alpha

    @property
    def lower(self) -> float:
        return next((t for t, k in zip(reversed(self.thetas), reversed(self.lower_capital)) if k < 1 / self.alpha), self.thetas[-1])

    @property
    def upper(self) -> float:
        return next((t for t, k in zip(self.thetas, self.upper_capital) if k < 1 / self.alpha), self.thetas[-1])

    def snapshot(self) -> dict[str, float | int | bool]:
        return {"n": self.n, "mean": self.mean, "var": self.variance, "se": self.se,
                "capital": self.crown_capital, "LB": self.lower, "UB": self.upper, "signal": self.signal}


class MixBetTest:
    """Uniform mixture of twelve fixed betting martingales.

    The lambda grid is fixed before any observation, hence every component is
    an exact nonnegative test martingale for bounded paired differences under
    the boundary null. The uniform mixture preserves Ville validity. Products
    are accumulated in log space and combined with logsumexp.
    """

    exact = True

    def __init__(self, *, alpha: float = .05, theta: float = 0.0,
                 grid_lo: float = -.2, grid_hi: float = .2, grid_points: int = 401,
                 lambda_lo: float = .01, lambda_hi: float = .5, lambda_points: int = 12):
        if not 0 < alpha < 1 or not -1 < theta < 1 or not 0 < lambda_lo <= lambda_hi:
            raise ValueError("invalid mixbet configuration")
        if lambda_points < 1 or lambda_hi > 1 / (1 + theta):
            raise ValueError("mixbet bets must keep every factor nonnegative")
        self.alpha, self.theta = alpha, theta
        self.thetas = _grid(grid_lo, grid_hi, grid_points)
        self.lambdas = [lambda_lo * (lambda_hi / lambda_lo) ** (i / max(1, lambda_points - 1)) for i in range(lambda_points)]
        self.n, self.sum, self.sumsq = 0, 0.0, 0.0
        self.log_lower = [[0.0] * lambda_points for _ in self.thetas]
        self.log_crown = [0.0] * lambda_points

    mean = BettingTest.mean
    variance = BettingTest.variance
    se = BettingTest.se

    @staticmethod
    def _mixture(log_capitals: list[float]) -> float:
        top = max(log_capitals)
        return top + math.log(math.fsum(math.exp(value - top) for value in log_capitals) / len(log_capitals))

    def update(self, d: float) -> None:
        if not isinstance(d, (float, int)) or not math.isfinite(d) or not -1 <= d <= 1:
            raise ValueError("a paired difference must be finite and in [-1, 1]")
        for row, theta in zip(self.log_lower, self.thetas):
            for j, lam in enumerate(self.lambdas):
                factor = 1 + lam * (d - theta)
                row[j] += math.log(factor) if factor > 0 else -math.inf
        for j, lam in enumerate(self.lambdas):
            factor = 1 + lam * (d - self.theta)
            self.log_crown[j] += math.log(factor) if factor > 0 else -math.inf
        self.n += 1
        self.sum += d
        self.sumsq += d * d

    @property
    def crown_capital(self) -> float:
        return math.exp(min(700, self._mixture(self.log_crown)))

    @property
    def signal(self) -> bool:
        return self.crown_capital >= 1 / self.alpha

    @property
    def lower(self) -> float:
        rejected = [theta for theta, row in zip(self.thetas, self.log_lower) if self._mixture(row) >= math.log(1 / self.alpha)]
        return rejected[-1] if rejected else self.thetas[0]

    def snapshot(self) -> dict[str, float | int | bool]:
        return {"n": self.n, "mean": self.mean, "var": self.variance, "se": self.se,
                "capital": self.crown_capital, "LB": self.lower, "signal": self.signal}


class NormalMixtureCS:
    """Robbins Gaussian-mixture confidence sequence; ASYMPTOTIC ONLY.

    A normal quadrature mixture over mean shifts uses rho in mean units and
    the current plug-in sample variance. This is deliberately not described as
    an exact non-asymptotic test, including for bounded observations.
    """

    exact = False

    def __init__(self, *, alpha: float = .01, theta: float = 0.0, rho: float = .01,
                 grid_lo: float = -.2, grid_hi: float = .2, grid_points: int = 401):
        if not 0 < alpha < 1 or rho <= 0:
            raise ValueError("invalid Gaussian-mixture configuration")
        self.alpha, self.theta, self.rho = alpha, theta, rho
        self.thetas = _grid(grid_lo, grid_hi, grid_points)
        self.n, self.sum, self.sumsq = 0, 0.0, 0.0
        self.lower_capital = [1.0] * grid_points
        self.upper_capital = [1.0] * grid_points
        self.crown_capital = 1.0

    mean = BettingTest.mean
    variance = BettingTest.variance
    se = BettingTest.se

    @staticmethod
    def _log_mixture(total: float, variance: float, rho: float) -> float:
        if total <= 0:
            return 0.0
        # 33 evenly spaced points, central weights proportional to N(0,rho).
        rows = []
        for i in range(33):
            mu = (i - 16) / 16 * 3 * rho
            rows.append(.5 * (total * mu - variance * mu * mu) - .5 * (mu / rho) ** 2)
        top = max(rows)
        return top + math.log(math.fsum(math.exp(row - top) for row in rows) / 33)

    def update(self, d: float) -> None:
        if not math.isfinite(d) or not -1 <= d <= 1:
            raise ValueError("a paired difference must be finite and in [-1, 1]")
        self.n += 1
        self.sum += d
        self.sumsq += d * d
        variance = max(self.variance * self.n, 1e-8)
        for i, theta in enumerate(self.thetas):
            total = self.sum - self.n * theta
            self.lower_capital[i] = math.exp(min(700, self._log_mixture(total, variance, self.rho)))
            self.upper_capital[i] = math.exp(min(700, self._log_mixture(-total, variance, self.rho)))
        self.crown_capital = math.exp(min(700, self._log_mixture(self.sum - self.n * self.theta, variance, self.rho)))

    signal = BettingTest.signal
    lower = BettingTest.lower
    upper = BettingTest.upper
    snapshot = BettingTest.snapshot


class EmpiricalBernsteinCS(BettingTest):
    """Howard/WSR-style predictable empirical-Bernstein comparison boundary.

    The bounded-range Popoviciu plug-in makes this conservative, at the cost
    of power versus a specialized Hoeffding-Bernstein implementation.
    """

    def update(self, d: float) -> None:
        if not math.isfinite(d) or not -1 <= d <= 1:
            raise ValueError("a paired difference must be finite and in [-1, 1]")
        mu = self.sum / (self.n + self.prior_weight)
        variance = max((self.sumsq + self.prior_weight * .25) / (self.n + self.prior_weight) - mu * mu, 1e-6)
        for i, theta in enumerate(self.thetas):
            span = 1 + theta
            lam = min(.5 / span, max(0.0, (mu - theta) / (variance + span)))
            self.lower_capital[i] *= math.exp(lam * (d - theta) - lam * lam * span * span * .5)
            span = 1 - theta
            lam = min(.5 / span, max(0.0, (theta - mu) / (variance + span)))
            self.upper_capital[i] *= math.exp(-lam * (d - theta) - lam * lam * span * span * .5)
        span = 1 + self.theta
        lam = min(.5 / span, max(0.0, (mu - self.theta) / (variance + span)))
        self.crown_capital *= math.exp(lam * (d - self.theta) - lam * lam * span * span * .5)
        self.n += 1
        self.sum += d
        self.sumsq += d * d


def make_test(method: str, **kwargs):
    methods = {"mixbet": MixBetTest, "betting": BettingTest, "normal_mixture": NormalMixtureCS, "empirical_bernstein": EmpiricalBernsteinCS}
    try:
        return methods[method](**kwargs)
    except KeyError:
        raise ValueError(f"unknown confidence-sequence method {method!r}") from None


def fixed_z_futile(mean: float, se: float, n: int, *, theta: float, margin: float,
                   z: float, min_draws: int) -> bool:
    return n >= min_draws and mean + z * se < theta + margin


def normal_z(alpha: float) -> float:
    return NormalDist().inv_cdf(1 - alpha)
