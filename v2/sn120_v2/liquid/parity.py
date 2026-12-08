"""One-pod replay against a sealed prod round; no rentals or chain writes.

The CLI reads public round/head/params/snapshot files and a trusted journal
copy. It never acquires the journal lock. ``run --execute`` is deliberately
not a rental command: it runs the already-local batch on the local GPU.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..canonical import canonical_json, digest
from ..errors import ConfigError
from ..headfold import read_json
from ..irt import draw_from_snapshot
from ..judging import estimate, pass_rates
from ..params import Params
from ..replicate import Contract, against_box
from ..state import read_journal
from ..types import BoxResult, EntryDecision, RoundDecision
from .decide import DecisionSettings
from .runner import LiquidRunner
from .schema import Job, ResultRecord, VGpuLayout


def outcome_codes(value, n: int, name: str) -> tuple[str, ...]:
    from ..types import OUTCOME_CODES
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ConfigError(f"{name} must contain complete per-task outcome strings")
    rows = tuple(value)
    if any(not isinstance(row, str) or len(row) != n or any(code not in OUTCOME_CODES for code in row) for row in rows):
        raise ConfigError(f"{name} has an incomplete task prefix or invalid outcome code")
    return rows


def replay_job(seat, contract: Contract, snapshot: Mapping[str, Any], public_round: Mapping[str, Any],
               *, batch_path: str, vgpu: VGpuLayout = VGpuLayout()) -> Job:
    """Pin the original round's seed, not the liquid queue's replacement seed."""
    head, params = contract.head, contract.params
    if public_round.get("head_version_id") not in (None, head.version_id):
        raise ConfigError("replay mining.json head differs from the finished round")
    if public_round.get("params_hash") not in (None, params.params_hash):
        raise ConfigError("replay mining.json params differ from the finished round")
    if public_round.get("irt_snapshot_id") not in (None, snapshot.get("snapshot_id")):
        raise ConfigError("replay snapshot differs from the finished round")
    seed = str(public_round.get("round_seed") or "")
    if not seed:
        raise ConfigError("finished round has no round_seed")
    from .orchestrator import draw_seed  # runner_id only; not the replay draw seed
    from ..canonical import sha256_hex
    runner_id = sha256_hex(canonical_json(["parity", head.version_id, seat.batch_sha256, seed]))[:24]
    block_hash = str(public_round.get("block_hash") or public_round.get("start_block_hash") or sha256_hex(seed.encode()))
    return Job(contract.doc, runner_id, seat.hotkey, seat.uid, seat.registration_block,
               seat.batch_sha256, batch_path, seed, block_hash, irt_snapshot=dict(snapshot),
               decision=DecisionSettings(preset="prod"), king_mode="own", vgpu=vgpu)


def settled_decision(journal_path: str | Path, round_id: str) -> RoundDecision:
    """Find a sealed historical decision in a copy, without replaying or locking live state."""
    found = None
    for record in read_journal(journal_path):
        if record.kind == "round_settled" and record.data.get("decision", {}).get("round_id") == round_id:
            found = RoundDecision.from_dict(record.data["decision"])
    if found is None:
        raise ConfigError("journal copy has no settled decision for this round")
    return found


def prod_entry(decision: RoundDecision, *, hotkey: str, batch_sha256: str) -> EntryDecision:
    rows = [row for row in decision.entries if row.hotkey == hotkey and row.batch_sha256 == batch_sha256]
    if len(rows) != 1 or rows[0].score is None:
        raise ConfigError("sealed round has no unique scored decision for this batch")
    return rows[0]


def _gate(record: ResultRecord, entry: EntryDecision, field: str) -> dict[str, Any]:
    if field == "kl":
        liquid = {key: value for key, value in record.kl_gate.items() if key != "enabled"}
        prod = {key: getattr(entry, key) for key in ("kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens")
                if getattr(entry, key, None) is not None}
        return {"liquid": liquid, "prod": prod,
                "same": liquid.keys() == prod.keys() and all(math.isclose(liquid[key], prod[key], rel_tol=1e-9, abs_tol=1e-12) for key in liquid)}
    if field == "cap":
        liquid = record.cap_hit
        prod = {"passed": entry.score is not None and not any("cap-hit" in reason for reason in entry.score.reasons),
                "rate": entry.score.cap_rate, "null_rate": entry.score.null_cap_rate}
        return {"liquid": liquid, "prod": prod,
                "same": bool(liquid) and liquid.get("passed") == prod["passed"]}
    return {"liquid": liquid, "prod": prod,
            "same": bool(liquid) and liquid.get("passed") == prod["passed"]}


def compare(record: ResultRecord, public_round: Mapping[str, Any], prod: EntryDecision,
            *, head, draw, prod_train_report: Mapping[str, Any] | None = None,
            liquid_outcomes: Sequence[str] | None = None,
            prod_outcomes: Sequence[str] | None = None, prod_null_outcomes: Sequence[str] | None = None,
            step_norm_rtol: float = 1e-3) -> dict[str, Any]:
    """Compare sealed per-task deltas with their exact paired difference SE."""
    if prod.score is None:
        raise ConfigError("prod parity entry is not scored")
    difference_se = math.hypot(record.se, prod.score.se)
    paired = False
    if liquid_outcomes is None and prod_outcomes is None and prod_null_outcomes is None:
        raise ConfigError("parity requires both runs' sealed challenger and king outcomes; summary SE is insufficient")
    if prod_outcomes is not None or prod_null_outcomes is not None:
        n = min(record.n, prod.score.n_tasks)
        if record.n != prod.score.n_tasks:
            raise ConfigError("exact parity requires the same full task count in both runs")
        liquid_challenger = outcome_codes(liquid_outcomes, n, "liquid challenger outcomes")
        liquid_king = outcome_codes(record.null_outcomes, n, "liquid king outcomes")
        prod_challenger = outcome_codes(prod_outcomes, n, "prod challenger outcomes")
        prod_king = outcome_codes(prod_null_outcomes, n, "prod king outcomes")
        liquid_delta = [a - b for a, b in zip(pass_rates(liquid_challenger, n), pass_rates(liquid_king, n))]
        prod_delta = [a - b for a, b in zip(pass_rates(prod_challenger, n), pass_rates(prod_king, n))]
        _, difference_se = estimate(draw.weights[:n], [a - b for a, b in zip(liquid_delta, prod_delta)])
        paired = True
    train = record.train_report
    expected = dict(prod_train_report or {})
    if not math.isfinite(step_norm_rtol) or step_norm_rtol < 0:
        raise ConfigError("step-norm relative tolerance must be finite and nonnegative")
    required_train = ("seed", "step_norm")
    train_same = all(key in train and key in expected for key in required_train)
    step_norm_relative_difference = None
    if train_same:
        train_same = train["seed"] == expected["seed"]
        liquid_norm, prod_norm = float(train["step_norm"]), float(expected["step_norm"])
        step_norm_relative_difference = abs(liquid_norm - prod_norm) / max(abs(prod_norm), 1e-30)
        train_same = train_same and math.isclose(liquid_norm, prod_norm, rel_tol=step_norm_rtol, abs_tol=0.0)
    optional_train = {}
    for name, measure in (("losses", lambda value: len(value)), ("trained_tokens", float), ("rows", float)):
        if name in train and name in expected:
            liquid_value, prod_value = measure(train[name]), measure(expected[name])
            optional_train[name] = {"liquid": liquid_value, "prod": prod_value,
                                    "same": liquid_value == prod_value}
            train_same = train_same and liquid_value == prod_value
    if not expected:
        raise ConfigError("parity requires the prod train report; missing evidence cannot pass")
    report = {
        "schema": "sn120-liquid-parity-v1",
        "round_id": public_round.get("round_id"),
        "head_version_id": record.head_version_id,
        "batch_sha256": record.batch_sha256,
        "null_m": against_box(public_round, head, draw, record.null_outcomes),
        "liquid": {"status": record.status, "delta": record.delta, "se": record.se, "z": record.z,
                   "pass_rate": record.pass_rate, "king_pass_rate": record.king_pass_rate, "lora_hash": record.lora_hash},
        "prod": {"status": prod.status, "delta": prod.score.delta, "se": prod.score.se, "z": prod.score.z,
                 "pass_rate": prod.score.pass_rate, "king_pass_rate": prod.score.null_pass_rate, "lora_hash": prod.lora_hash},
        "delta_difference": record.delta - prod.score.delta,
        "delta_difference_se": difference_se,
        "exact_per_task_difference_se": paired,
        "within_two_se": abs(record.delta - prod.score.delta) < 2 * difference_se,
        "kl": _gate(record, prod, "kl"),
        "cap_hit": _gate(record, prod, "cap"),
        "invalid_matches": (record.status == "invalid") == (prod.status in ("no_decision", "not_scored", "not_trained")),
        "lora_hash_matches": record.lora_hash == prod.lora_hash,
        "train_report_matches": train_same,
        "train_step_norm_relative_difference": step_norm_relative_difference,
        "train_step_norm_rtol": step_norm_rtol,
        "train_optional_fields": optional_train,
    }
    report["pass"] = bool(report["within_two_se"] and report["invalid_matches"]
                          and report["kl"]["same"] and report["cap_hit"]["same"]
                          and report["train_report_matches"])
    return report


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.parity", description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)
    for name in ("job", "run", "compare"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--out", required=True)
        if name == "compare":
            cmd.add_argument("--record", required=True)
            cmd.add_argument("--round", required=True)
            cmd.add_argument("--journal", required=True)
            cmd.add_argument("--contract", required=True)
            cmd.add_argument("--irt-snapshot", required=True)
            cmd.add_argument("--prod-train-report", required=True)
            cmd.add_argument("--liquid-outcomes", required=True)
            cmd.add_argument("--prod-outcomes", required=True)
            cmd.add_argument("--prod-null-outcomes", required=True)
            cmd.add_argument("--step-norm-rtol", type=float, default=1e-3)
        else:
            cmd.add_argument("--contract", required=True)
            cmd.add_argument("--round", required=True)
            cmd.add_argument("--irt-snapshot", required=True)
            cmd.add_argument("--batch", required=True)
            cmd.add_argument("--hotkey", required=True)
            cmd.add_argument("--uid", type=int, required=True)
            cmd.add_argument("--registration-block", type=int, required=True)
            if name == "run":
                cmd.add_argument("--work", required=True)
                cmd.add_argument("--journal", required=True)
                cmd.add_argument("--prod-train-report", required=True)
                cmd.add_argument("--prod-outcomes", required=True)
                cmd.add_argument("--prod-null-outcomes", required=True)
                cmd.add_argument("--slots", type=int, choices=(1, 2), default=2)
    return top


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from .orchestrator import Seat
    from ..canonical import file_sha256
    contract = Contract.load(args.contract)
    public = read_json(args.round, "finished public round")
    snapshot = read_json(args.irt_snapshot, "IRT snapshot")
    if args.command == "compare":
        record = ResultRecord.from_json(Path(args.record).read_bytes())
        entry = prod_entry(settled_decision(args.journal, str(public["round_id"])), hotkey=record.hotkey, batch_sha256=record.batch_sha256)
        draw = draw_from_snapshot(snapshot, record.round_seed, contract.params.n_tasks)
        report = compare(record, public, entry, head=contract.head, draw=draw,
                         prod_train_report=read_json(args.prod_train_report, "prod train report"),
                         liquid_outcomes=read_json(args.liquid_outcomes, "liquid challenger outcomes"),
                         prod_outcomes=read_json(args.prod_outcomes, "prod challenger outcomes"),
                         prod_null_outcomes=read_json(args.prod_null_outcomes, "prod king outcomes"),
                         step_norm_rtol=args.step_norm_rtol)
    else:
        raw = Path(args.batch).read_bytes()
        seat = Seat(args.hotkey, args.uid, args.registration_block, file_sha256(args.batch))
        job = replay_job(seat, contract, snapshot, public, batch_path=str(Path(args.batch).resolve()),
                         vgpu=VGpuLayout() if args.command == "job" or args.slots == 2 else VGpuLayout(1, 0, 0, (1.0,)))
        Path(args.out).write_bytes(job.to_json() + b"\n")
        if args.command == "job":
            print(json.dumps({"out": args.out, "round_seed": job.round_seed}, sort_keys=True))
            return 0
        if args.command == "run":
            from .runner import LiquidSoloRunner, cleanup
            work = Path(args.work).resolve()
            work.mkdir(parents=True, exist_ok=True)
            runner = LiquidRunner(job, work)
            image, code = runner.prepare()
            box_runner = LiquidSoloRunner(runner.built.trainer, runner.built.evaluator, runner.clock, image)
            box_runner._liquid_job, box_runner._liquid_bank = job, None
            result = box_runner.run(runner.ticket)
            record = runner.record_from_box(result, code, image)
            entry = prod_entry(settled_decision(args.journal, str(public["round_id"])), hotkey=job.hotkey, batch_sha256=job.batch_sha256)
            report = compare(record, public, entry, head=contract.head, draw=runner.draw,
                             prod_train_report=read_json(args.prod_train_report, "prod train report"),
                             liquid_outcomes=result.entries[0].outcomes,
                             prod_outcomes=read_json(args.prod_outcomes, "prod challenger outcomes"),
                             prod_null_outcomes=read_json(args.prod_null_outcomes, "prod king outcomes"))
    Path(args.out).write_text(json.dumps(report, sort_keys=True, indent=1, allow_nan=False) + "\n")
    if args.command == "run":
        # The parity report and canonical record/digest are the only pod
        # artifacts needed after the comparison; model/rollout caches go away.
        from .schema import write_result
        record_path = work / "record.json"
        write_result(record, record_path)
        cleanup(work, keep=record_path)
    print(json.dumps({"pass": report["pass"], "out": args.out}, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
