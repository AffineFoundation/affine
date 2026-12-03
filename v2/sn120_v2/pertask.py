"""Optional per-task sidecar for sealed results; it never judges a result.

``at`` is the whole result's ``finished_at`` for every row: per-task timing is
not available without changing the sealed production GPU package. Anchor rows
have the current draw's unit anchor weight; pass is exactly ``judging.pass_rates``
semantics, so FAIL, CAP, ERROR and NOT_RUN all map to zero.

Backfill reads local files only. Calibrate uses the identical null model's two
samples, not an effect test; D = null sample 0 - null sample 1 per task.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

from .canonical import canonical_json
from .sampling import rollout_seed
from .seams import ObjectStore
from .types import BoxResult, PASS, RoundTicket

log = logging.getLogger(__name__)


def pertask_rows(ticket: RoundTicket, result: BoxResult) -> list[dict]:
    rows = []
    common = {"round_id": ticket.round_id, "lease_id": ticket.lease_id, "at": result.finished_at}
    anchors = set(ticket.draw.anchor_ids)
    models = [("null", ticket.head.version_id, result.null_outcomes)]
    by_pos = {entry.queue_pos: entry for entry in ticket.entries}
    for entry in result.entries:
        if entry.lora is None:
            continue
        seat = by_pos[entry.queue_pos]
        version = f"{entry.lora.lora_hash}:{entry.queue_pos}:{seat.reg.hotkey}"
        models.append((entry.lora.lora_hash, version, entry.outcomes))
    for model, version, outcomes in models:
        for sample, text in enumerate(outcomes):
            for pos, code in enumerate(text):
                task_id = ticket.draw.task_ids[pos]
                rows.append(common | {
                    "pos": pos, "task_id": task_id, "sample": sample,
                    "rollout_seed": rollout_seed(ticket.draw.round_seed, task_id, sample),
                    "model": model, "model_version": version, "code": code,
                    "pass": int(code == PASS),
                    "weight": 1.0 if task_id in anchors else ticket.draw.weights[pos],
                    "anchor": task_id in anchors,
                })
    return rows


def write_pertask(store: ObjectStore, ticket: RoundTicket, result: BoxResult, *, enabled: bool | None = None) -> bool:
    """Best-effort judged-result hook. Its failures cannot fail a round."""
    if not (os.environ.get("SN120_PERTASK_LOG") == "1" if enabled is None else enabled):
        return False
    try:
        raw = b"".join(canonical_json(row) + b"\n" for row in pertask_rows(ticket, result))
        store.put(f"private/rounds/{ticket.round_id}/{ticket.lease_id}/pertask.jsonl", raw)
        return True
    except Exception:
        log.exception("per-task sidecar failed for %s/%s", ticket.round_id, ticket.lease_id)
        return False


def _local_files(root: Path) -> list[tuple[RoundTicket, BoxResult]]:
    tickets = sorted(root.rglob("ticket.json"))
    if not tickets and (root / "ticket.json").is_file():
        tickets = [root / "ticket.json"]
    pairs = []
    for path in tickets:
        result_path = path.with_name("result.json")
        if result_path.is_file():
            pairs.append((RoundTicket.from_json(path.read_bytes()), BoxResult.from_json(result_path.read_bytes())))
    return pairs


def calibration(rows: list[dict], *, alpha: float = .01, n_draws: int | None = None) -> dict:
    from .continuous.stats import make_test
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["model"] == "null" and row["sample"] in (0, 1):
            grouped[row["round_id"]][row["pos"]].append(row)
    reports = {}
    for round_id, tasks in sorted(grouped.items()):
        stream = []
        for pos in sorted(tasks):
            pair = sorted(tasks[pos], key=lambda row: row["sample"])
            if len(pair) == 2:
                stream.append(pair[0]["pass"] - pair[1]["pass"])
        reports[round_id] = _crossing_report(stream, alpha, n_draws)
    all_stream = []
    for round_id in sorted(grouped):
        # Report a concatenated stream as specified, while retaining per-round reports.
        for pos in sorted(grouped[round_id]):
            pair = sorted(grouped[round_id][pos], key=lambda row: row["sample"])
            if len(pair) == 2:
                all_stream.append(pair[0]["pass"] - pair[1]["pass"])
    return {"alpha": alpha, "concatenated": _crossing_report(all_stream, alpha, n_draws), "rounds": reports}


def _crossing_report(stream, alpha, n_draws):
    from .continuous.stats import make_test
    test = make_test("betting", alpha=alpha, theta=0.0)
    crossings = 0
    for d in stream[:n_draws]:
        test.update(d)
        crossings += int(test.signal)
    return {"n": test.n, "crossing_rate": crossings / max(1, test.n), "alpha": alpha,
            "crossed": test.signal, "mean": test.mean, "capital": test.crown_capital}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.pertask")
    commands = parser.add_subparsers(dest="command", required=True)
    backfill = commands.add_parser("backfill")
    backfill.add_argument("--store-dir", required=True)
    backfill.add_argument("--out", required=True)
    calibrate = commands.add_parser("calibrate")
    calibrate.add_argument("rows")
    calibrate.add_argument("--alpha", type=float, default=.01)
    args = parser.parse_args(argv)
    if args.command == "backfill":
        with Path(args.out).open("wb") as out:
            for ticket, result in _local_files(Path(args.store_dir)):
                for row in pertask_rows(ticket, result):
                    out.write(canonical_json(row) + b"\n")
        return 0
    rows = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").splitlines() if line]
    print(json.dumps(calibration(rows, alpha=args.alpha), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
