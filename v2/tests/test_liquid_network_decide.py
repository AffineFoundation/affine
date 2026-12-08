"""Offline calibration of the fixed liquid-network decision rule (stdlib only)."""
from __future__ import annotations

import math
from random import Random
from statistics import NormalDist
from types import SimpleNamespace

from sn120_v2.liquid.decide import DecisionSettings, network_decision, network_futility, prefix_decision


def score(n: int, delta: float, se: float) -> SimpleNamespace:
    return SimpleNamespace(n_tasks=n, delta=delta, se=se, z=delta / se if se else math.inf)


def test_network_rule_has_no_early_crown_and_only_a_final_positive_se_crown():
    for n in range(250, 2000, 250):
        decision = network_decision(score(n, 1.0, 0.001))
        assert decision.status == "continue" and decision.conditional_power == 1.0
    assert network_decision(score(2000, 0.034, 0.02)).status == "win"  # z=1.7
    assert network_decision(score(2000, 0.03, 0.02)).status == "drop"  # z=1.5 is not enough
    assert network_decision(score(2000, 1.0, 0.0)).status == "drop"


def test_network_futility_uses_observed_variance_and_zero_se_guard():
    # At n=250, delta=0, se=.02: delta_opt=.04, m=70, projected variance=.8.
    projected_sd = math.sqrt(0.8)
    expected = NormalDist().cdf((70.0 - 1.5 * projected_sd) / projected_sd)
    power = network_futility(score(250, 0.0, 0.02))
    assert math.isclose(power, expected)
    assert network_decision(score(250, 0.0, 0.02)).status == "continue"
    assert network_decision(score(250, -0.1, 0.01)).status == "drop"
    assert network_decision(score(250, 0.04, 0.0)).status == "continue"
    assert network_decision(score(250, 0.01, 0.0)).status == "drop"
    # The old production preset remains unchanged: even z=100 cannot crown early.
    class Params:
        crown_bar = 1.5
        crown_gate = "argmax_symmetric"
        eval_chunk_tasks = 250

        @staticmethod
        def look_sizes(n):
            return tuple(range(250, n + 1, 250))

    early = prefix_decision(score(250, 1.0, 0.01), Params(), 2000, DecisionSettings(preset="pooled"), ts=(0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0))
    assert early.status == "continue" and "prod early-look" in early.reason


def false_futility(uplift: float, *, simulations: int = 2000, seed: int = 120) -> tuple[int, int]:
    """Paired Bernoulli tasks, king=.5, challenger=.5+uplift.

    Returns (otherwise-crowned trajectories, those stopped by futility). Uses
    the unbiased paired-sample variance and the actual 250-task network helper.
    """
    rng = Random(seed)
    crowned = stopped = 0
    for _ in range(simulations):
        differences = []
        dropped = False
        for n in range(1, 2001):
            king = rng.random() < 0.5
            challenger = king if rng.random() < 0.5 else rng.random() < 0.5 + uplift
            differences.append(float(challenger) - float(king))
            if n % 250 == 0:
                delta = sum(differences) / n
                variance = sum((value - delta)**2 for value in differences) / (n - 1)
                se = math.sqrt(variance / n)
                current = score(n, delta, se)
                if n == 2000:
                    if se > 0 and current.z > 1.5:
                        crowned += 1
                        stopped += dropped
                elif network_decision(current).status == "drop":
                    dropped = True
                    break
    return crowned, stopped


def test_seeded_bernoulli_mc_reports_false_futility_at_one_and_two_pp():
    for uplift, seed in ((0.01, 12001), (0.02, 12002)):
        crowned, stopped = false_futility(uplift, simulations=1000, seed=seed)
        rate = stopped / crowned if crowned else 0.0
        mc_se = math.sqrt(rate * (1.0 - rate) / crowned) if crowned else 0.0
        assert crowned > 0
        assert rate <= 0.02 + 3.0 * mc_se
        # Fixed seeds make both the sample and the calibration reproducible.
        assert (crowned, stopped) == false_futility(uplift, simulations=1000, seed=seed)
