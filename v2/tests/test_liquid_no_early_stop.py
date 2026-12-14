"""SN120_SEQ_NO_EARLY_STOP=1: epoch batches run the whole draw (no win/drop before max_n)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from sn120_v2.liquid import decide
from sn120_v2.liquid.decide import DecisionSettings, network_decision, no_early_stop, seq_decision

TS = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


class Params:
    crown_bar = 1.5
    crown_gate = "paired"
    eval_chunk_tasks = 500

    @staticmethod
    def look_sizes(n):
        return tuple(range(500, n + 1, 500))


def score(n, delta, se):
    return SimpleNamespace(n_tasks=n, delta=delta, se=se, z=delta / se if se else math.inf)


CASES = [(score(n, d, 0.01), preset) for n in range(500, 4000, 500)
         for d in (-0.5, 0.0, 0.5) for preset in ("prod", "sequential", "pooled")]


def decisions():
    out = []
    for s, preset in CASES:
        settings = DecisionSettings(preset=preset, efficacy_c=2.0)
        out.append(seq_decision(s, Params(), 4000, settings, ts=TS).status)
    return out


@pytest.fixture
def prod_drop(monkeypatch):
    monkeypatch.setattr(decide.judging, "drop_at_look", lambda s, look, n, p: s.delta < 0)


def test_unset_env_is_unchanged(monkeypatch, prod_drop):
    monkeypatch.delenv("SN120_SEQ_NO_EARLY_STOP", raising=False)
    assert not no_early_stop()
    got = decisions()
    assert "drop" in got and "win" in got  # the default early rules still act
    ref = [decide.prefix_decision(s, Params(), 4000, DecisionSettings(preset=p, efficacy_c=2.0), ts=TS).status
           for s, p in CASES]
    assert got == ref
    assert network_decision(score(250, -0.1, 0.01)).status == "drop"


def test_env_set_continues_at_every_look_before_max_n(monkeypatch, prod_drop):
    monkeypatch.setenv("SN120_SEQ_NO_EARLY_STOP", "1")
    assert set(decisions()) == {"continue"}
    for n in range(250, 2000, 250):
        assert network_decision(score(n, -0.5, 0.01)).status == "continue"
    # The horizon is untouched.
    assert network_decision(score(2000, 0.034, 0.02)).status == "win"
    assert network_decision(score(2000, -0.1, 0.02)).status == "drop"
    final = seq_decision(score(4000, 0.5, 0.01), Params(), 4000, DecisionSettings(), ts=TS)
    assert final.reason.startswith("full draw")


def test_only_exact_one_enables(monkeypatch):
    for value in ("", "0", "true"):
        monkeypatch.setenv("SN120_SEQ_NO_EARLY_STOP", value)
        assert not no_early_stop()
    assert no_early_stop({"SN120_SEQ_NO_EARLY_STOP": "1"})


def test_runner_scheduler_skips_early_judging(monkeypatch):
    LiquidSoloScheduler = pytest.importorskip("sn120_v2.liquid.runner").LiquidSoloScheduler
    calls = []
    fake = SimpleNamespace(job=SimpleNamespace(decision=DecisionSettings()))
    monkeypatch.setattr(LiquidSoloScheduler.__mro__[1], "judge", lambda self, pos, look: calls.append(look))
    monkeypatch.setenv("SN120_SEQ_NO_EARLY_STOP", "1")
    LiquidSoloScheduler.judge(fake, 0, 0)
    assert calls == []
    monkeypatch.delenv("SN120_SEQ_NO_EARLY_STOP")
    LiquidSoloScheduler.judge(fake, 0, 0)
    assert calls == [0]
