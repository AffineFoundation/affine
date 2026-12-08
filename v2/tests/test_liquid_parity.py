"""Parity uses sealed statistics and codes, never task text or external I/O."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2.irt import IRTSampler, draw_from_snapshot
from sn120_v2.judging import estimate, pass_rates
from sn120_v2.liquid.orchestrator import Seat
from sn120_v2.liquid.parity import compare, main, replay_job
from sn120_v2.liquid.schema import Job, ResultRecord
from sn120_v2.replicate import Contract
from sn120_v2.types import EntryDecision, HeadManifest, Score


def fixture(build, n=8):
    ticket = build.ticket(n_tasks=n, params=build.params(n_tasks=n))
    manifest = build.parent(ticket.head).manifest
    contract = Contract({"params": ticket.params.to_dict(), "head": manifest.to_dict()}, ticket.params, manifest)
    snapshot = dict(IRTSampler([f"t{i:03d}" for i in range(n)], build.params()).public_snapshot())
    draw = draw_from_snapshot(snapshot, ticket.draw.round_seed, n)
    score = Score(n, 0.125, 0.05, 2.5, 0.625, 0.5, 0, 0, 1, True)
    prod = EntryDecision(0, 0, "synthetic", 1, sha256_hex(b"batch"), "lost", lora_hash="a" * 64, score=score)
    record = ResultRecord("sn120-liquid-result-v1", "runner", prod.batch_sha256, "synthetic", 0, 1,
                          ticket.head.version_id, ticket.params.params_hash, ticket.draw.round_seed, sha256_hex(b"block"),
                          "draw", "lost", delta=0.125, se=0.05, z=2.5, n=n, pass_rate=0.625, king_pass_rate=0.5,
                          lora_hash=prod.lora_hash, cap_hit={"passed": True, "rate": 0, "null_rate": 0},
                          train_report={"seed": 3, "step_norm": 1.0},
                          null_outcomes=("PPPPFFFF",))
    return contract, snapshot, draw, prod, record


def test_exact_paired_difference_se_and_train_lora_evidence(build):
    contract, snapshot, draw, prod, record = fixture(build)
    report = compare(record, {"round_id": "r", "head_version_id": contract.head.version_id,
                              "draw": {"task_ids": list(draw.task_ids), "weights": list(draw.weights)}}, prod,
                     head=contract.head, draw=draw, prod_train_report=record.train_report,
                     liquid_outcomes=("PPPPPFFF",), prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))
    liquid_delta = [a - b for a, b in zip(pass_rates(("PPPPPFFF",), 8), pass_rates(record.null_outcomes, 8))]
    prod_delta = [a - b for a, b in zip(pass_rates(("PPPPFFFF",), 8), pass_rates(("PPPPFFFF",), 8))]
    _, expected = estimate(draw.weights, [a - b for a, b in zip(liquid_delta, prod_delta)])
    assert report["exact_per_task_difference_se"]
    assert report["delta_difference_se"] == expected
    assert report["pass"]
    assert report["train_step_norm_relative_difference"] == 0
    differing_lora = dataclasses.replace(record, lora_hash="b" * 64)
    report = compare(differing_lora, {}, prod, head=contract.head, draw=draw,
                     prod_train_report=record.train_report, liquid_outcomes=("PPPPPFFF",),
                     prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))
    assert report["pass"] and not report["lora_hash_matches"]
    drifted = dataclasses.replace(record, train_report={**record.train_report, "step_norm": 1.0005,
                                                       "losses": [1.0], "rows": 4, "trained_tokens": 8})
    report = compare(drifted, {}, prod, head=contract.head, draw=draw,
                     prod_train_report={**record.train_report, "losses": [1.0], "rows": 4, "trained_tokens": 8},
                     liquid_outcomes=("PPPPPFFF",), prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))
    assert report["train_report_matches"]
    assert report["train_step_norm_relative_difference"] == pytest.approx(0.0005)
    assert all(field["same"] for field in report["train_optional_fields"].values())
    report = compare(dataclasses.replace(drifted, train_report={**drifted.train_report, "step_norm": 1.01}), {},
                     prod, head=contract.head, draw=draw, prod_train_report=record.train_report,
                     liquid_outcomes=("PPPPPFFF",), prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))
    assert not report["train_report_matches"] and not report["pass"]
    with pytest.raises(ConfigError, match="tolerance"):
        compare(record, {}, prod, head=contract.head, draw=draw,
                prod_train_report=record.train_report, step_norm_rtol=-1,
                liquid_outcomes=("PPPPPFFF",), prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))
    with pytest.raises(ConfigError, match="prod train"):
        compare(record, {}, prod, head=contract.head, draw=draw,
                liquid_outcomes=("PPPPPFFF",), prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))


def test_parity_fails_closed_without_prod_train_report(build):
    contract, snapshot, draw, prod, record = fixture(build)
    with pytest.raises(ConfigError, match="prod train"):
        compare(record, {}, prod, head=contract.head, draw=draw,
                liquid_outcomes=("PPPPPFFF",), prod_outcomes=("PPPPFFFF",), prod_null_outcomes=("PPPPFFFF",))


def test_replay_job_pins_original_seed_and_job_cli_exits(build, tmp_path):
    contract, snapshot, draw, prod, record = fixture(build)
    seat = Seat("synthetic", 0, 1, record.batch_sha256)
    public = {"round_id": "r", "round_seed": draw.round_seed, "head_version_id": contract.head.version_id,
              "params_hash": contract.params.params_hash, "irt_snapshot_id": snapshot["snapshot_id"],
              "block_hash": sha256_hex(b"block")}
    job = replay_job(seat, contract, snapshot, public, batch_path="batch.json")
    assert job.round_seed == draw.round_seed
    assert job.decision.preset == "prod"
    assert job.king_mode == "own"
    paths = {}
    for name, value in (("contract", contract.doc), ("round", public), ("snapshot", snapshot)):
        paths[name] = tmp_path / f"{name}.json"
        import json
        paths[name].write_text(json.dumps(value))
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    out = tmp_path / "job.json"
    assert main(["job", "--out", str(out), "--contract", str(paths["contract"]), "--round", str(paths["round"]),
                 "--irt-snapshot", str(paths["snapshot"]), "--batch", str(batch), "--hotkey", "synthetic",
                 "--uid", "0", "--registration-block", "1"]) == 0
    assert Job.from_json(out.read_bytes()).round_seed == draw.round_seed
