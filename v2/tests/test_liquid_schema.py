"""Liquid job/result schemas and statistical decision tests; no GPU or I/O."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2.liquid.decide import (DecisionSettings, calibrate_efficacy, conditional_power, look_fractions,
                                   prefix_decision, simulate_false_crown, simulate_power_loss)
from sn120_v2.liquid.schema import Job, ResultRecord, VGpuLayout


def h(text):
    return sha256_hex(text.encode())


def job(tmp_path, build, **changes):
    contract = build.ticket()
    manifest = build.parent(contract.head).manifest
    doc = {"params": contract.params.to_dict(), "head": manifest.to_dict()}
    return Job(doc, "runner-0", "synthetic", 1, 2, h("batch"), str(tmp_path / "batch.json"), "seed", h("block"),
               {"snapshot_id": "synthetic"}, **changes)


def test_job_and_result_canonical_round_trips(tmp_path, build):
    made = job(tmp_path, build)
    assert Job.from_json(made.to_json()) == made
    record = ResultRecord("sn120-liquid-result-v1", made.runner_id, made.batch_sha256, made.hotkey, made.uid,
                          made.registration_block, made.contract["head"]["head"]["version_id"], "params", made.round_seed,
                          made.block_hash, h("draw"), "lost", z=1.25, delta=0.1, se=0.08, n=500)
    assert ResultRecord.from_json(record.to_json()) == record
    assert len(record.digest()) == 64


def test_strict_job_validation_and_vgpu_defaults(tmp_path, build):
    with pytest.raises(ConfigError):
        dataclasses.replace(job(tmp_path, build), king_mode="bank")
    with pytest.raises(ConfigError):
        dataclasses.replace(job(tmp_path, build), irt_snapshot=None)
    with pytest.raises(ConfigError):
        dataclasses.replace(job(tmp_path, build), serve_mode="lora")
    assert VGpuLayout().shares == (0.45, 0.45)
    assert VGpuLayout(slots=1, king_slot=0, shares=(1.0,)).slots == 1


def test_every_chunk_prefix_is_a_decision_point(build):
    params = build.params(n_tasks=2000, eval_chunk_tasks=500, looks=(0.25, 0.5, 1.0))
    assert look_fractions(2000, params) == (0.25, 0.5, 0.75, 1.0)


def test_sequential_calibration_matches_final_test_false_crown():
    ts = (0.25, 0.5, 0.75, 1.0)
    c = calibrate_efficacy(ts, 1.5, simulations=12000, seed=120)
    report = simulate_false_crown(ts, 1.5, c, simulations=12000, seed=120)
    assert abs(report["rate"] - report["target"]) <= 2 * report["mc_se"]
    assert conditional_power(3.0, 0.5, 1.5) > 0.8


def test_futility_power_loss_is_reported_and_prod_final_is_deferred(build):
    report = simulate_power_loss((0.25, 0.5, 1.0), 1.5, 0.05, effect=2.0, simulations=4000)
    assert 0 <= report["power_loss"] <= 1
    params = build.params(n_tasks=100, eval_chunk_tasks=25, looks=(0.25, 0.5, 1.0), crown_gate="argmax_symmetric", z_crown=1.5)
    score = SimpleNamespace(n_tasks=25, z=-4.0, delta=-0.1, se=0.025)
    decision = prefix_decision(score, params, 100, DecisionSettings(preset="sequential", calibration_simulations=100))
    assert decision.status == "drop"
    final = SimpleNamespace(n_tasks=100, z=3.0, delta=0.1, se=0.025)
    assert prefix_decision(final, params, 100, DecisionSettings(preset="sequential", calibration_simulations=100)).status == "continue"


def test_pooled_early_looks_use_prod_drop_rule_not_efficacy(build):
    params = build.params(n_tasks=100, eval_chunk_tasks=25, looks=(0.25, 0.5, 1.0),
                          crown_gate="argmax_symmetric", z_crown=1.5)
    score = SimpleNamespace(n_tasks=25, z=100.0, delta=0.5, se=0.005)
    decision = prefix_decision(score, params, 100, DecisionSettings(preset="pooled", calibration_simulations=100))
    assert decision.status == "continue" and "prod early-look" in decision.reason
