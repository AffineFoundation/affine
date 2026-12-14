"""Pure, chunk-prefix sequential decisions.

Only the default is enabled for an unannounced rule change: ``prod`` reproduces
prod's own looks/drop rule. Efficacy calibration is deterministic, depends only
on the look fractions, and targets the one-final-test false-crown rate.
"""
from __future__ import annotations

import dataclasses
import math
import os
from random import Random
from statistics import NormalDist
from typing import Mapping, Sequence

from .. import judging
from ..canonical import Record
from ..errors import ConfigError

PRESETS = ("prod", "sequential", "pooled")
NETWORK_LOOK_TASKS = 250
NETWORK_N_TOTAL = 2000
NETWORK_Z_CROWN = 1.5
NETWORK_FUTILITY_GAMMA = 0.01
NO_EARLY_STOP_ENV = "SN120_SEQ_NO_EARLY_STOP"


def no_early_stop(environ: Mapping[str, str] | None = None) -> bool:
    """Epoch mode: every batch runs the whole draw; no win/drop before the horizon."""
    return (os.environ if environ is None else environ).get(NO_EARLY_STOP_ENV, "") == "1"


@dataclasses.dataclass(frozen=True)
class DecisionSettings(Record):
    preset: str = "prod"
    gamma: float = 0.05
    efficacy_c: float | None = None
    futility_bounds: tuple[float, ...] = ()
    calibration_simulations: int = 20000
    calibration_seed: int = 120

    def __post_init__(self) -> None:
        if self.preset not in PRESETS:
            raise ConfigError(f"liquid decision preset must be one of {PRESETS}")
        if not 0 < self.gamma < 1:
            raise ConfigError("liquid futility gamma must be strictly between 0 and 1")
        if self.efficacy_c is not None and self.efficacy_c <= 0:
            raise ConfigError("liquid efficacy_c must be positive")
        if self.calibration_simulations < 1:
            raise ConfigError("liquid calibration needs at least one simulation")
        if any(a >= b for a, b in zip(self.futility_bounds, self.futility_bounds[1:])):
            raise ConfigError("liquid futility bounds must be strictly increasing")

    @classmethod
    def from_dict(cls, data: Mapping) -> "DecisionSettings":
        return super().from_dict(dict(data))


@dataclasses.dataclass(frozen=True)
class PrefixDecision(Record):
    status: str  # continue, win, drop
    reason: str
    z: float
    delta: float
    se: float
    n: int
    t: float
    conditional_power: float | None = None
    efficacy_bound: float | None = None


def look_fractions(n_total: int, params, chunk_tasks: int | None = None) -> tuple[float, ...]:
    """Chunk looks ending at prod's look sizes; every prefix is used exactly once."""
    if n_total < 1:
        raise ConfigError("liquid needs a nonempty draw")
    sizes = params.look_sizes(n_total)
    chunk = params.eval_chunk_tasks if chunk_tasks is None else chunk_tasks
    if chunk < 1:
        raise ConfigError("eval_chunk_tasks must be positive")
    points = sorted(set(range(chunk, n_total, chunk)) | set(sizes) | {n_total})
    return tuple(n / n_total for n in points)


def efficacy_thresholds(c: float, ts: Sequence[float]) -> tuple[float, ...]:
    return tuple(c / math.sqrt(t) for t in ts)


def _paths(ts: Sequence[float], *, simulations: int, seed: int, antithetic: bool) -> list[list[float]]:
    """Standardized Brownian prefixes, shared by calibration and its report."""
    rng = Random(seed)
    paths = []
    count = (simulations + 1) // 2 if antithetic else simulations
    for _ in range(count):
        previous, z, path = 0.0, 0.0, []
        for t in ts:
            z += rng.gauss(0.0, math.sqrt(t - previous))
            path.append(z / math.sqrt(t))
            previous = t
        paths.append(path)
        if antithetic:
            paths.append([-value for value in path])
    return paths[:simulations]


def false_crown_rate(thresholds: Sequence[float], ts: Sequence[float], *, simulations: int, seed: int, antithetic: bool = False) -> float:
    """Crossing rate under standardized Brownian prefix scores."""
    if len(thresholds) != len(ts) or not ts or not 0 < ts[-1] <= 1:
        raise ValueError("look times and thresholds must agree and end by t=1")
    paths = _paths(ts, simulations=simulations, seed=seed, antithetic=antithetic)
    return sum(any(value > bound for value, bound in zip(path, thresholds)) for path in paths) / len(paths)


def calibrate_efficacy(
    ts: Sequence[float],
    z_crown: float,
    *,
    simulations: int = 20000,
    seed: int = 120,
) -> float:
    """Find c whose any-look crossing rate equals the single final test's rate.

    Uses antithetic pairs and a fixed common random grid. The seed, path count
    and times determine c. The value is capped by the final single-test bound.
    """
    if not ts or any(not 0 < t <= 1 for t in ts) or any(a >= b for a, b in zip(ts, ts[1:])) or ts[-1] != 1:
        raise ConfigError("efficacy calibration needs strictly increasing look fractions ending at 1")
    if not z_crown > 0:
        raise ConfigError("liquid sequential efficacy needs a positive z_crown")
    target = NormalDist().cdf(-z_crown)
    paths = _paths(ts, simulations=simulations, seed=seed, antithetic=True)

    def rate(c: float) -> float:
        return sum(any(value > c / math.sqrt(t) for value, t in zip(path, ts)) for path in paths) / len(paths)

    low, high = 0.0, max(z_crown, 2.0 * math.sqrt(max(ts)))
    while rate(high) > target:
        high *= 2
    for _ in range(48):
        middle = (low + high) / 2
        if rate(middle) > target:
            low = middle
        else:
            high = middle
    return high


def conditional_power(z: float, t: float, z_crown: float) -> float:
    """Power at the final look under the drift estimated at this prefix.

    Z(t)=z*sqrt(t), with Z(1)|Z(t) ~ N(z*sqrt(t),1-t).
    """
    if not 0 < t < 1:
        return 0.0
    mean = z * math.sqrt(t)
    return NormalDist().cdf((mean - z_crown) / math.sqrt(1.0 - t))


def network_futility(
    score,
    *,
    n_total: int = NETWORK_N_TOTAL,
    z_crown: float = NETWORK_Z_CROWN,
    gamma: float = NETWORK_FUTILITY_GAMMA,
) -> float | None:
    """Final-test tail probability under the network's optimistic alternative.

    For a prefix at 250, 500, ... tasks, let ``s_n = se_n * sqrt(n)`` be the
    observed per-task standard deviation, ``delta_opt = delta_n + 2*se_n``,
    ``m = delta_n*n + delta_opt*(N-n)``, and
    ``v_projected = s_n**2*N/n``. Future tasks are independent of the prefix.
    This returns ``Phi((m-z_crown*sqrt(v_projected))/sqrt(v_projected))``, the
    probability of a final ``z > z_crown`` under that alternative. ``None``
    means futility: either that probability is below gamma or, with zero SE,
    even a zero-variance projection cannot crown. Zero-SE continue is ``1.0``.
    """
    n = score.n_tasks
    if n % NETWORK_LOOK_TASKS or not NETWORK_LOOK_TASKS <= n < n_total:
        return 1.0  # Final and off-schedule looks are never futility drops.
    if not 0 < gamma < 1 or not z_crown > 0:
        raise ValueError("network futility needs 0 < gamma < 1 and a positive crown bound")
    if score.se == 0:
        return 1.0 if score.delta * n_total > z_crown * math.sqrt(n_total) else None
    if not score.se > 0:
        raise ValueError("network futility needs a nonnegative standard error")
    delta_opt = score.delta + 2.0 * score.se
    m = score.delta * n + delta_opt * (n_total - n)
    v_projected = score.se**2 * n_total
    probability = NormalDist().cdf((m - z_crown * math.sqrt(v_projected)) / math.sqrt(v_projected))
    return None if probability < gamma else probability


def network_decision(score, *, n_total: int = NETWORK_N_TOTAL) -> PrefixDecision:
    """Fixed network looks: no early crowns; only optimistic futility may drop."""
    if score.n_tasks % NETWORK_LOOK_TASKS or not NETWORK_LOOK_TASKS <= score.n_tasks <= n_total or n_total != NETWORK_N_TOTAL:
        raise ConfigError("network decisions require 250-task looks through exactly 2000 tasks")
    common = dict(z=score.z, delta=score.delta, se=score.se, n=score.n_tasks, t=score.n_tasks / n_total)
    if score.n_tasks < n_total and no_early_stop():
        return PrefixDecision("continue", "epoch no-early-stop: full draw", **common, conditional_power=1.0)
    if score.n_tasks == n_total:
        if score.se > 0 and score.z > NETWORK_Z_CROWN:
            return PrefixDecision("win", "final network crown: positive se and z > 1.5", **common, conditional_power=1.0)
        return PrefixDecision("drop", "final network crown not reached", **common, conditional_power=0.0)
    power = network_futility(score, n_total=n_total)
    if power is None:
        return PrefixDecision("drop", "network optimistic final-z probability below 0.01", **common, conditional_power=0.0)
    return PrefixDecision("continue", "network early looks cannot crown", **common, conditional_power=power)


def prefix_decision(
    score,
    params,
    n_total: int,
    settings: DecisionSettings = DecisionSettings(),
    *,
    ts: Sequence[float] | None = None,
) -> PrefixDecision:
    """Decide on prod's scored prefix; never reimplement delta/se/z."""
    times = tuple(ts or look_fractions(n_total, params))
    t = score.n_tasks / n_total
    if t not in times:
        raise ConfigError(f"prefix {score.n_tasks}/{n_total} is not a configured liquid look")
    look = times.index(t)
    final = look == len(times) - 1
    common = dict(z=score.z, delta=score.delta, se=score.se, n=score.n_tasks, t=t)
    if final:
        return PrefixDecision("continue", "full draw: use prod judging.decide", **common)
    if no_early_stop():
        return PrefixDecision("continue", "epoch no-early-stop: full draw", **common)
    if settings.preset in ("prod", "pooled"):
        # Prod and the pooled public-rule experiment have drop-only early looks.
        # Sequential efficacy is confined to the separate experimental preset.
        # This delegates to live prod; notably argmax_symmetric has no early drop.
        if judging.drop_at_look(score, look, n_total, params):
            return PrefixDecision("drop", "prod early-look drop", **common)
        return PrefixDecision("continue", "prod early-look rule does not drop", **common)
    if not score.se > 0:
        return PrefixDecision("continue", "prefix has no positive standard error", **common)
    bounds = tuple(settings.futility_bounds)
    if len(bounds) not in (0, len(times) - 1):
        raise ConfigError("futility_bounds must have one value per nonfinal look")
    power = conditional_power(score.z, t, params.crown_bar)
    futile = power < settings.gamma or (bool(bounds) and score.z < bounds[look])
    c = settings.efficacy_c if settings.efficacy_c is not None else calibrate_efficacy(
        times, params.crown_bar, simulations=settings.calibration_simulations, seed=settings.calibration_seed)
    bound = c / math.sqrt(t)
    if not futile and score.z > bound:
        return PrefixDecision("win", "sequential efficacy bound crossed", **common, conditional_power=power, efficacy_bound=bound)
    if futile:
        return PrefixDecision("drop", "conditional power or futility bound", **common, conditional_power=power, efficacy_bound=bound)
    return PrefixDecision("continue", "neither sequential boundary crossed", **common, conditional_power=power, efficacy_bound=bound)


def seq_decision(score, params, n_total: int, settings: DecisionSettings = DecisionSettings(), *,
                 ts: Sequence[float] | None = None) -> PrefixDecision:
    """The sequential look decision; with SN120_SEQ_NO_EARLY_STOP=1 it only continues before the horizon."""
    return prefix_decision(score, params, n_total, settings, ts=ts)


def simulate_false_crown(ts: Sequence[float], z_crown: float, c: float, *, simulations: int = 20000, seed: int = 120) -> dict[str, float | int]:
    """A reproducible null simulation with its binomial Monte Carlo SE."""
    rate = false_crown_rate(efficacy_thresholds(c, ts), ts, simulations=simulations, seed=seed, antithetic=True)
    target = NormalDist().cdf(-z_crown)
    return {"rate": rate, "target": target, "mc_se": math.sqrt(rate * (1 - rate) / simulations), "simulations": simulations}


def simulate_power_loss(ts: Sequence[float], z_crown: float, gamma: float, *, effect: float, simulations: int = 4000, seed: int = 121) -> dict[str, float | int]:
    """Report, never hide, power lost by futility under Brownian drift ``effect``."""
    if not 0 < gamma < 1 or ts[-1] != 1:
        raise ValueError("invalid power simulation settings")
    rng = Random(seed)
    full = kept = 0
    for _ in range(simulations):
        z = previous = 0.0
        dropped = False
        for t in ts:
            z = previous + effect * (t - previous) + rng.gauss(0.0, math.sqrt(t - previous))
            previous = t
            if t < 1 and conditional_power(z / math.sqrt(t), t, z_crown) < gamma:
                dropped = True
                break
        full += z > z_crown
        kept += not dropped and z > z_crown
    return {"without_futility": full / simulations, "with_futility": kept / simulations, "power_loss": (full - kept) / simulations, "simulations": simulations}
