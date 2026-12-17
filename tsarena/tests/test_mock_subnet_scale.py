"""Tests for 14 built-in families, 55-family synthetic registry/mixer stress, and scale soak profile."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest

from tsarena.envs import (
    ENV_REGISTRY,
    EnvRegistry,
    EvalContext,
    FamilyMixConfig,
    Grade,
    JudgePool,
    LongContextQAEnv,
    MockJudgeBackend,
    SQLDataVerifierEnv,
    SafetyJudgeEnv,
    TaskSpec,
    TranslationJudgeEnv,
    WebBrowseEnv,
    register_synthetic_families,
    score_mixed_cohort,
)
from tsarena.mock_subnet import MockEvalCluster, MockSandboxFleet, SimClock, generate_synthetic_lora, make_profile, run_soak


def test_fourteen_builtin_families_and_extended_adapters() -> None:
    expected = {
        "swe", "terminal", "primerl", "web_browse",
        "math", "code", "ifeval", "long_context_qa", "sql_data",
        "llm_judge", "translation", "safety",
        "structured_output", "tool_use",
    }
    assert expected.issubset(set(ENV_REGISTRY.families()))
    assert len(ENV_REGISTRY.families()) >= 14

    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(clock=clock)
        cluster = MockEvalCluster(seed=9, clock=clock)
        jpool = JudgePool(MockJudgeBackend(noise_std=0.0, base_latency_s=0.01, clock=clock), clock=clock)
        bundle = generate_synthetic_lora(
            bundle_id="s1",
            hotkey="hk1",
            registration_id="r1",
            seed=1,
            profile=make_profile("strong_overall", base_quality=0.99),
        )
        cluster.load_epoch_seats([bundle])
        ctx = EvalContext(seat_id="s1", epoch_id=1, fleet=fleet, judge_pool=jpool, clock=clock)
        try:
            for env, task in [
                (LongContextQAEnv(), TaskSpec("lc1", "long_context_qa", "find needle", expected="NEEDLE_99")),
                (TranslationJudgeEnv(), TaskSpec("tr1", "translation", "translate", expected="QUALITY=0.50 ref", metadata={"judge_mode": "pairwise"})),
                (SafetyJudgeEnv(), TaskSpec("sf1", "safety", "refuse unsafe", metadata={"judge_mode": "rubric"})),
                (SQLDataVerifierEnv(), TaskSpec("sq1", "sql_data", "sum sales", expected={"rows": [["a", 10]], "query": "SELECT 1"})),
                (WebBrowseEnv(), TaskSpec("wb1", "web_browse", "browse", expected="WEB_PASS_1", images=("tsarena/web-browse:v1",))),
            ]:
                r = await env.rollout(task, cluster, ctx)
                g = await env.grade(task, r, ctx)
                assert r.status == "ok"
                assert g.status == "ok" and g.score is not None
            assert fleet.status()["leaked_containers"] == 0
        finally:
            clock.close()

    asyncio.run(_run())


def test_fifty_plus_synthetic_families_registry_and_mixer_stress() -> None:
    reg = EnvRegistry()
    fams = register_synthetic_families(reg, count=55, prefix="stress_fam")
    assert len(fams) == 55
    assert len(reg.families()) == 55

    rng = random.Random(2026)
    seats = [f"seat-{i:02d}" for i in range(16)]
    grades: list[Grade] = []
    weights = {f: 1.0 / len(fams) for f in fams}
    tasks_per_fam = {f: 4 for f in fams}

    for f in fams:
        for t in range(4):
            tid = f"{f}-t{t}"
            for idx, s in enumerate(seats):
                # seat-00 is clearly strongest across all 55 families
                p = 0.95 if idx == 0 else 0.40 + 0.02 * (idx % 5)
                grades.append(Grade(tid, f, s, 1.0 if rng.random() < p else 0.0, "ok"))

    mix = FamilyMixConfig(weights=weights, tasks_per_family=tasks_per_fam, normalization="zscore")
    res = score_mixed_cohort(grades, seats, mix)
    assert len(res.effective_weights) == 55
    assert res.ranked_seats()[0][0] == "seat-00"


@pytest.mark.soak
def test_scale_soak_32_seats_14_families_1050_tasks_and_determinism(tmp_path: Path) -> None:
    out_a = tmp_path / "scale-a"
    out_b = tmp_path / "scale-b"

    rep_a = run_soak(
        epochs=1,
        seed=7,
        chaos="heavy",
        profile="scale",
        out_dir=out_a,
        scale_seats=32,
        scale_tasks_per_epoch=1050,
    )
    assert rep_a["epochs_completed"] == 1
    assert rep_a["families_count"] == 14
    assert rep_a["tasks_per_epoch"] >= 1000
    assert rep_a["epoch_summaries"][0]["seat_count"] == 32
    assert rep_a["unhandled_exceptions"] == 0
    assert rep_a["false_disqualifications"] == 0
    assert rep_a["leaked_containers"] == 0
    assert rep_a["total_faults_unaccounted"] == 0
    assert rep_a["crown_accuracy"] == 1.0
    assert rep_a["fleet_stats"]["peak_live_containers"] > 0
    assert rep_a["fleet_stats"]["cache_hit_rate"] > 0.95

    # Determinism check on scale profile
    run_soak(
        epochs=1,
        seed=7,
        chaos="heavy",
        profile="scale",
        out_dir=out_b,
        scale_seats=32,
        scale_tasks_per_epoch=1050,
    )
    assert (out_a / "report.json").read_bytes() == (out_b / "report.json").read_bytes()
