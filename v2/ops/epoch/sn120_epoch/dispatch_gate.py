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




def compute_job_draw_digest(job: dict, seat_dir: Path, *, v2_path: Path = Path("/home/const/sn120-liquid/current-code/v2")) -> tuple[str, int, int]:
    """Compute the exact draw digest the live runner will compute for job.json (same formula as runner.draw_for_job)."""
    import dataclasses
    if str(v2_path) not in sys.path:
        sys.path.insert(0, str(v2_path))
    from sn120_v2.canonical import digest
    from sn120_v2.irt import draw_from_snapshot

    snapshot = job.get("irt_snapshot")
    if snapshot is None:
        raw_path = job.get("irt_snapshot_path") or "irt.json"
        snap_path = Path(raw_path)
        local_candidate = seat_dir / snap_path.name
        seat_meta = read_json(seat_dir / "seat.json", {}) or {}
        irt_id = seat_meta.get("irt_snapshot_id")
        av_irt = seat_dir.parent.parent / "irt" / f"{irt_id}.json" if irt_id else None
        if local_candidate.exists():
            snap_path = local_candidate
        elif av_irt is not None and av_irt.exists():
            snap_path = av_irt
        elif not snap_path.is_absolute():
            snap_path = seat_dir / snap_path
        snapshot = read_json(snap_path)
    seed = str(job["round_seed"])
    task_start = int(job.get("task_start") or 0)
    task_stop = int(job.get("task_stop") or 0)
    params_n = int(((job.get("contract") or {}).get("params") or {}).get("n_tasks") or 0)
    n_draw = task_stop or params_n
    draw = draw_from_snapshot(snapshot, seed, n_draw)
    if task_stop:
        draw = dataclasses.replace(draw, task_ids=draw.task_ids[task_start:task_stop],
                                   weights=draw.weights[task_start:task_stop])
    return digest(draw.to_dict()), task_start, task_stop


def check_seat_draw(root: Path, seat: str, job_path: Path | None = None) -> tuple[bool, str]:
    """Verify that an epoch seat's job computes the exact draw digest of its epoch."""
    root = Path(root)
    seat_dir = root / "seats" / seat
    seat_json = read_json(seat_dir / "seat.json", {}) or {}
    epoch_id = seat_json.get("epoch")
    if epoch_id is None:
        return True, "non-epoch seat"
    state = st.load(root, int(epoch_id))
    expected_digest = state["draw"]["digest"]
    expected_n = int(state["draw"]["n_tasks"])
    jp = Path(job_path) if job_path else (seat_dir / "job.json")
    if not jp.exists():
        jp = seat_dir / "job.template.json"
    job = read_json(jp)
    actual_digest, task_start, task_stop = compute_job_draw_digest(job, seat_dir)
    if actual_digest != expected_digest:
        return False, (
            f"draw digest mismatch for epoch {epoch_id} seat {seat}: "
            f"job={actual_digest[:12]} (task_start={task_start}, task_stop={task_stop}) "
            f"!= epoch={expected_digest[:12]} (n_tasks={expected_n})"
        )
    if task_start != 0 or task_stop != expected_n:
        return False, (
            f"task range mismatch for epoch {epoch_id} seat {seat}: "
            f"task_start={task_start}, task_stop={task_stop} != 0..{expected_n}"
        )
    return True, f"ok epoch={epoch_id} n_tasks={expected_n} digest={actual_digest[:12]}"


def main(argv=None, out=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--assigned-file")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("env", "mark-running", "mark-done", "check-draw"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--seat", required=True)
        if name == "mark-done":
            cmd.add_argument("--record")
        if name == "check-draw":
            cmd.add_argument("--job")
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
    if args.cmd == "check-draw":
        ok, msg = check_seat_draw(root, args.seat, Path(args.job) if args.job else None)
        if not ok:
            print(f"dispatch refused: {msg}", file=sys.stderr)
            return 10
        out(msg)
        return 0
    record = read_record(Path(args.record) if args.record else root / "results" / args.seat / "seat.tgz")
    state = mark_done(root, args.seat, record)
    out(st.entry(state, args.seat)["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
