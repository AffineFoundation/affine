"""Which epoch seat to dispatch next, and status updates from run records.

CLI:
  dispatch_gate.py --root R --assigned-file assignments.jsonl          # prints a seat or nothing
  dispatch_gate.py --root R env --seat S                                # env lines for the runner
  dispatch_gate.py --root R mark-running --seat S
  dispatch_gate.py --root R mark-done --seat S [--record record.json]   # default: results/S/seat.tgz
"""
from __future__ import annotations

if not __package__:  # run as a plain script
    import pathlib as _p, sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))
    __package__ = "sn120_epoch"

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

from . import state as st
from .score import tasks_done
from .util import read_json, read_jsonl

DISPATCHABLE = ("open", "running")
INVALID_STATUSES = ("invalid", "invalid_batch", "rejected", "gate_failed", "admission_failed", "bad_batch")
NO_EARLY_STOP_ENV = {"SN120_SEQ_NO_EARLY_STOP": "1"}


def next_seat(state: dict | None, assigned: set[str] | list[str]) -> str | None:
    if not state or state["status"] not in DISPATCHABLE:
        return None
    assigned = set(assigned)
    for item in sorted(state["cohort"], key=lambda e: e["queue_pos"]):
        if item["status"] == "waiting" and item["seat"] not in assigned:
            return item["seat"]
    return None


def seat_env(seat_json: dict) -> dict[str, str]:
    """Runner environment for a prepared seat: epoch seats never stop early."""
    return dict(NO_EARLY_STOP_ENV) if seat_json.get("no_early_stop") else {}


def classify(record: dict, n_tasks: int) -> str:
    status = str(record.get("status") or "").lower()
    if status == "infra":
        return "infra"
    if status in INVALID_STATUSES or status.startswith("invalid"):
        return "invalid"
    outcomes = record.get("challenger_outcomes") or []
    if isinstance(outcomes, str):
        outcomes = [outcomes]
    if outcomes and tasks_done(outcomes, n_tasks) == n_tasks:
        return "done"
    return "infra"


def read_record(path: Path) -> dict:
    """record.json, or ./record.json inside seat.tgz."""
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with tarfile.open(path, "r:gz") as tar:
        for name in ("./record.json", "record.json"):
            try:
                member = tar.getmember(name)
            except KeyError:
                continue
            return json.load(io.TextIOWrapper(tar.extractfile(member), encoding="utf-8"))
    raise FileNotFoundError(f"no record.json in {path}")


def mark_running(root, seat: str) -> dict:
    with st.lock(root):
        state = st.active(root)
        if state is None:
            raise st.EpochStateError("no open/running epoch")
        if state["status"] == "open":
            state = st.transition(state, "running")
        state = st.set_entry_status(state, seat, "running")
        st.entry(state, seat)["seats_run"].append(seat)
        st.save(root, state)
        st.event(root, state["epoch_id"], "seat_running", seat=seat)
        return state


def mark_done(root, seat: str, record: dict) -> dict:
    with st.lock(root):
        state = st.active(root)
        if state is None:
            raise st.EpochStateError("no open/running epoch")
        n = state["draw"]["n_tasks"]
        status = classify(record, n)
        outcomes = record.get("challenger_outcomes") or []
        outcomes = [outcomes] if isinstance(outcomes, str) else outcomes
        state = st.set_entry_status(state, seat, status, tasks_done=tasks_done(outcomes, n) if outcomes else 0,
                                    record_status=record.get("status"))
        st.save(root, state)
        st.event(root, state["epoch_id"], "seat_done", seat=seat, status=status)
        return state


def main(argv=None, out=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--assigned-file")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("env", "mark-running", "mark-done"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--seat", required=True)
        if name == "mark-done":
            cmd.add_argument("--record")
    args = parser.parse_args(argv)
    root = Path(args.root)
    if args.cmd is None:
        assigned = {r.get("seat") for r in read_jsonl(args.assigned_file)} if args.assigned_file else set()
        seat = next_seat(st.active(root), assigned)
        if seat:
            out(seat)
        return 0
    if args.cmd == "env":
        for key, value in seat_env(read_json(root / "seats" / args.seat / "seat.json", {}) or {}).items():
            out(f"{key}={value}")
        return 0
    if args.cmd == "mark-running":
        mark_running(root, args.seat)
        return 0
    record = read_record(Path(args.record) if args.record else root / "results" / args.seat / "seat.tgz")
    state = mark_done(root, args.seat, record)
    out(st.entry(state, args.seat)["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
