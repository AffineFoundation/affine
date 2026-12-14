# (code-seq-mc-20261214 / crown-atomic, Validator 2026-12-14)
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

PRESETS = ("prod", "sequential", "pooled", "seq_balanced")
NETWORK_LOOK_TASKS = 250
NETWORK_N_TOTAL = 2000
NETWORK_Z_CROWN = 1.5
NETWORK_FUTILITY_GAMMA = 0.01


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
    ln_lambda: float | None = None
    ln_fut: float | None = None


# ---------------------------------------------------------------------------
# SEQ-Balanced (Jacob 2026-12-11 21:49 UTC): ONE paired sequential test per model
# over a single 4000-task draw, replacing gate(2000, z>1.5) + confirmation
# (2000, z>0.5). Calibrated by Monte Carlo on real SN120 paired outcomes
# (/workspace/sn120-liquid-seqsim/RESULTS.md): false crown 2.0% at zero gain (original calibration; 2026-12-13 Option A retune: alpha_target 5%, L 1.002, theta_a 0.015; 2026-12-13 seq90 retune: alpha_target 10%, L 0.766).
#   crown:    ln Lambda >= SEQ_L, half-normal(tau) mixture e-process over gain > 0
#   futility: ln LR(theta=0 : theta=theta_a) >= ln K  -> drop (lost)
#   horizon:  neither by max_n -> lost
# Statistic inputs are prod's score_entry prefix delta/se (IRT weights honoured).
# code-seq-mc-20261214 (Validator 2026-12-14): family-wise multiplicity correction. M seats run against the same head at once;
# each seat's crown cutoff targets alpha_seat = FWER / M (M clamped 1..64). Refit 2026-12-14: Monte Carlo on the real K=8
# king-bank spread sd(d)=0.396, measured range 0.376-0.411; fitted at sd 0.376 so FWER <= 10% across the range;
# fit a+b ln M, 100k trials, M=1..64:
#   L(M) = max(0.91, round(0.91 + 0.383 * ln(0.10 / alpha_seat), 3))   -> M=1 0.91, M=8 1.706, M=32 2.237 (FWER 0.10)
# The dispatcher passes SN120_SEQ_M / SN120_SEQ_FWER (/ SN120_SEQ_L as a cross-check) to the runner; no env = M=1, L=0.91.
SEQ_PRESET = "seq_balanced"
SEQ_TAU = 0.005
SEQ_L_BASE = 0.91
SEQ_MC_SLOPE = 0.383
SEQ_MC_CODE = "code-seq-mc-20261214"
SEQ_MC_M_MAX = 64
SEQ_MC_FWER_DEFAULT = 0.10


def seq_l_for(m, fwer: float = SEQ_MC_FWER_DEFAULT) -> float:
    """Per-seat crown cutoff L for M seats on one head at family-wise false-crown rate ``fwer``."""
    m = min(max(int(m), 1), SEQ_MC_M_MAX)
    fwer = float(fwer)
    if not 0 < fwer < 1:
        raise ValueError("seq_l_for needs 0 < fwer < 1")
    return max(SEQ_L_BASE, round(SEQ_L_BASE + SEQ_MC_SLOPE * math.log(0.10 / (fwer / m)), 3))


def _seq_mc_from_env(env=os.environ) -> tuple[int, float, float, list[str]]:
    """(M, FWER, L, notes) from SN120_SEQ_M / SN120_SEQ_FWER / SN120_SEQ_L. Never raises: bad values fall back to defaults."""
    notes, m, fwer = [], 1, SEQ_MC_FWER_DEFAULT
    raw = env.get("SN120_SEQ_M")
    if raw not in (None, ""):
        try:
            m = min(max(int(raw), 1), SEQ_MC_M_MAX)
        except (TypeError, ValueError):
            notes.append("SN120_SEQ_M invalid; using M=1")
    raw = env.get("SN120_SEQ_FWER")
    if raw not in (None, ""):
        try:
            value = float(raw)
            if not 0.01 <= value <= 0.5:
                raise ValueError(raw)
            fwer = value
        except (TypeError, ValueError):
            notes.append("SN120_SEQ_FWER invalid or outside 0.01..0.5; using 0.10")
    level = seq_l_for(m, fwer)
    raw = env.get("SN120_SEQ_L")
    if raw not in (None, ""):
        try:
            given = float(raw)
            if not abs(given - level) <= 0.0015:
                notes.append("SN120_SEQ_L disagrees with seq_l_for(M, FWER); ignored")
        except (TypeError, ValueError):
            notes.append("SN120_SEQ_L invalid; ignored")
    return m, fwer, level, notes


SEQ_MC_M, SEQ_MC_FWER, SEQ_L, SEQ_MC_ENV_NOTES = _seq_mc_from_env()
SEQ_THETA_A = 0.015
SEQ_K = 10.0
SEQ_LN_K = math.log(SEQ_K)
SEQ_CHUNK = 128
SEQ_N_MIN = 256
SEQ_MAX_N = 4000
SEQ_SPEC = {"preset": SEQ_PRESET, "tau": SEQ_TAU, "L": SEQ_L, "theta_a": SEQ_THETA_A, "K": SEQ_K,
            "chunk": SEQ_CHUNK, "n_min": SEQ_N_MIN, "max_n": SEQ_MAX_N, "alpha_target": round(SEQ_MC_FWER / SEQ_MC_M, 6),
            "mc_m": SEQ_MC_M, "mc_fwer": SEQ_MC_FWER, "code": SEQ_MC_CODE}
_LN2 = math.log(2.0)
_HALF_LN_2PI = 0.5 * math.log(2.0 * math.pi)


def log_ndtr(x: float) -> float:
    """log Phi(x), finite for every finite x (no log(0), no NaN)."""
    if x != x:
        raise ValueError("log_ndtr of NaN")
    if x == math.inf:
        return 0.0
    if x == -math.inf:
        return -math.inf
    if x > 6.0:
        return math.log1p(-0.5 * math.erfc(x / math.sqrt(2.0)))
    if x > -30.0:
        return math.log(0.5 * math.erfc(-x / math.sqrt(2.0)))
    # Mills-ratio asymptotic tail: Phi(x) ~ phi(x)/|x| * (1 - 1/x^2 + 3/x^4 - 15/x^6)
    x2 = x * x
    return -0.5 * x2 - math.log(-x) - _HALF_LN_2PI + math.log1p(-1.0 / x2 + 3.0 / x2 ** 2 - 15.0 / x2 ** 3)


def seq_statistics(delta: float, se: float, *, tau: float = SEQ_TAU, theta_a: float = SEQ_THETA_A) -> tuple[float, float] | None:
    """(ln_lambda, ln_fut) from a prefix delta/se; None when se is not positive/finite."""
    if not (se > 0 and math.isfinite(se) and math.isfinite(delta)):
        return None
    info = 1.0 / (se * se)
    z = delta / se
    a = tau * tau * info
    r = a / (1.0 + a)
    ln_lambda = _LN2 + log_ndtr(z * math.sqrt(r)) - 0.5 * math.log1p(a) + 0.5 * z * z * r
    ln_fut = info * theta_a * (theta_a / 2.0 - delta)
    return ln_lambda, ln_fut


def seq_decision(score, n_total: int, *, n_min: int = SEQ_N_MIN, max_n: int = SEQ_MAX_N) -> PrefixDecision:
    """SEQ-Balanced decision at one chunk boundary (also the final look at n_total).

    Futility is checked first (ties drop, as in the calibration). A look at the
    horizon that crosses neither bound is a ``drop`` (verdict ``lost``).
    """
    n = int(score.n_tasks)
    horizon = min(int(n_total), int(max_n))
    if n < 1 or n > horizon:
        raise ConfigError(f"sequential look {n} is outside 1..{horizon}")
    common = dict(z=score.z, delta=score.delta, se=score.se, n=n, t=n / n_total)
    stats = seq_statistics(score.delta, score.se)
    if stats is None:
        if n >= horizon:
            return PrefixDecision("drop", f"sequential horizon {horizon} reached with no positive standard error", **common)
        return PrefixDecision("continue", "prefix has no positive standard error", **common)
    ln_lambda, ln_fut = stats
    common.update(ln_lambda=ln_lambda, ln_fut=ln_fut)
    if n < n_min and n < horizon:
        return PrefixDecision("continue", f"before the first sequential look at {n_min} tasks", **common)
    # code-epoch-20261214 (Jacob 2026-12-14 15:51 UTC, one crown per completed epoch): with SN120_SEQ_NO_EARLY_STOP=1 every
    # cohort batch runs the whole draw; no early win/drop, and the horizon look is a plain "full draw evaluated" (the epoch
    # scorer ranks by weighted pass rate; this verdict never crowns).
    if os.environ.get("SN120_SEQ_NO_EARLY_STOP") == "1":
        if n < horizon:
            return PrefixDecision("continue", "epoch mode: no early stop (full draw)", **common)
        return PrefixDecision("drop", f"epoch mode: full draw of {horizon} tasks evaluated (ranked by the epoch scorer)", **common)
    if ln_fut >= SEQ_LN_K:
        return PrefixDecision("drop", f"sequential futility: ln LR(0 vs +{SEQ_THETA_A:g}) {ln_fut:.3f} >= ln {SEQ_K:g} at {n} tasks", **common)
    if score.z > 0 and ln_lambda >= SEQ_L:
        return PrefixDecision("win", f"sequential crown: ln Lambda {ln_lambda:.3f} >= {SEQ_L:g} at {n} tasks", **common)
    if n >= horizon:
        return PrefixDecision("drop", f"sequential horizon {horizon} reached: ln Lambda {ln_lambda:.3f} < {SEQ_L:g}", **common)
    return PrefixDecision("continue", "neither sequential bound crossed", **common)


def seq_look_points(n_total: int, chunk: int = SEQ_CHUNK) -> tuple[int, ...]:
    """Task counts of every SEQ look: each full chunk, then the whole draw."""
    if n_total < 1 or chunk < 1:
        raise ConfigError("sequential looks need a nonempty draw and a positive chunk")
    return tuple(sorted(set(range(chunk, n_total, chunk)) | {n_total}))


def look_fractions(n_total: int, params, chunk_tasks: int | None = None, preset: str | None = None) -> tuple[float, ...]:
    """Chunk looks ending at prod's look sizes; every prefix is used exactly once."""
    if n_total < 1:
        raise ConfigError("liquid needs a nonempty draw")
    if preset == SEQ_PRESET:
        return tuple(n / n_total for n in seq_look_points(n_total, chunk_tasks or SEQ_CHUNK))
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
    if settings.preset == SEQ_PRESET:
        return seq_decision(score, n_total)
    times = tuple(ts or look_fractions(n_total, params))
    t = score.n_tasks / n_total
    if t not in times:
        raise ConfigError(f"prefix {score.n_tasks}/{n_total} is not a configured liquid look")
    look = times.index(t)
    final = look == len(times) - 1
    common = dict(z=score.z, delta=score.delta, se=score.se, n=score.n_tasks, t=t)
    if final:
        return PrefixDecision("continue", "full draw: use prod judging.decide", **common)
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


# ---------------------------------------------------------------------------
# Finite-K king bank (AFF-154, Jacob 2026-12-13 03:00 UTC). A bank holds K king samples per task, shared by every
# seat on the head. Per task, d_t = Y_t - mean_k X_tk, so Var(d_t) = Var(Y_t) + Var(X_t)/K - 2Cov. The design-based
# se in judging.estimate is the spread of the realised d_t over tasks, so it ALREADY contains the finite-K bank term
# sum_t w_t^2 s2_t / K / (sum w)^2 (verified by Monte Carlo at K=2/8/16 in tests-aff154). Adding it a second time would
# double-count and make crowns harder. What the per-seat se cannot see is that the bank realisation is shared:
# conditional on one bank every seat on the head carries the same bias b, sd(b) = king_bank_se. That is handled by
# K=8 banks (sd halves vs K=2) and the head-level deepening guard (bankguard.py), both of which read this value.
KING_BANK_K_DEFAULT = 8
KING_BANK_K_MAX = 16


def king_bank_se(weights, null_outcomes, n=None):
    """(K, se_bank) of a king bank's weighted mean pass rate over its first n tasks.

    se_bank^2 = sum_t w_t^2 * s2_t / K / (sum_t w_t)^2 with s2_t = S_t (K - S_t) / (K (K - 1)), the unbiased
    within-task variance of the K pass indicators (S_t passes). K = 1 has no within-task estimate: 0.0.
    """
    outs = [text for text in null_outcomes if text]
    k = len(outs)
    if k == 0:
        return 0, 0.0
    n = min(len(text) for text in outs) if n is None else int(n)
    if n < 1 or k < 2:
        return k, 0.0
    w = list(weights[:n])
    total = math.fsum(w)
    if not total > 0:
        return k, 0.0
    acc = []
    for t in range(n):
        s = sum(1 for text in outs if text[t] == "P")
        acc.append(w[t] * w[t] * (s * (k - s) / (k * (k - 1))) / k)
    return k, math.sqrt(math.fsum(acc)) / total
