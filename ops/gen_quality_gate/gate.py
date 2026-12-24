#!/usr/bin/env python3
"""Fail-closed dual-judge consensus for SN120 generator tasks.

This module deliberately has no third-party dependencies.  It consumes request
and public-verdict JSONL files; it does not run judges or write the ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

ROW_KEYS = frozenset(
    {"category", "confidence", "content_sha", "guard_version", "id", "verdict"}
)
CONFIDENCE_RANK = {"medium": 0, "high": 1}
DEFAULT_MAX_UNDECIDED = 3
META_KEY = "_gate"


def utc_datetime() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(value: datetime | None = None) -> str:
    value = value or utc_datetime()
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(value: str) -> datetime | None:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=timezone.utc)


def is_pass(row: dict[str, Any] | None) -> bool:
    return bool(
        row
        and row.get("verdict") == "pass"
        and row.get("category") == "ok"
        and row.get("confidence") in CONFIDENCE_RANK
    )


def is_undecided(row: dict[str, Any] | None) -> bool:
    return bool(
        row
        and row.get("verdict") == "reject"
        and row.get("category") == "undecided"
    )


def policy(
    a_row: dict[str, Any] | None,
    b_row: dict[str, Any] | None,
    undecided_a: int,
    undecided_b: int,
    max_undecided: int,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve one task without performing I/O.

    Undecided attempt counters include the supplied rows.  A conclusive A pass
    is copied to the final pass row, with its confidence lowered if B is less
    confident.  Every other conclusive reject is returned unchanged.
    """
    if max_undecided < 1:
        raise ValueError("max_undecided must be at least 1")
    if a_row is None:
        return "pending", None
    if is_undecided(a_row):
        if undecided_a >= max_undecided:
            return "final", dict(a_row)
        return "pending", None
    if a_row.get("verdict") == "reject":
        return "final", dict(a_row)
    if not is_pass(a_row):
        # Invalid positive evidence must never become a pass.
        return "pending", None
    if b_row is None:
        return "pending", None
    if is_undecided(b_row):
        if undecided_b >= max_undecided:
            return "final", dict(b_row)
        return "pending", None
    if b_row.get("verdict") == "reject":
        return "final", dict(b_row)
    if not is_pass(b_row):
        return "pending", None
    final = dict(a_row)
    if CONFIDENCE_RANK[b_row["confidence"]] < CONFIDENCE_RANK[a_row["confidence"]]:
        final["confidence"] = b_row["confidence"]
    return "final", final


def valid_verdict(row: Any) -> bool:
    if not isinstance(row, dict) or set(row) != ROW_KEYS:
        return False
    if any(not isinstance(row[key], str) for key in ROW_KEYS):
        return False
    if not row["id"] or len(row["content_sha"]) != 64:
        return False
    try:
        int(row["content_sha"], 16)
    except ValueError:
        return False
    if row["verdict"] == "pass":
        return is_pass(row)
    return row["verdict"] == "reject" and row["category"] not in ("", "ok")


def read_jsonl(path: Path, *, tolerate_errors: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if not tolerate_errors:
                        raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                    print(
                        f"gate: ignoring torn verdict row {path}:{line_number}",
                        file=sys.stderr,
                    )
                    continue
                if not isinstance(row, dict):
                    if not tolerate_errors:
                        raise ValueError(f"{path}:{line_number}: expected an object")
                    print(
                        f"gate: ignoring non-object verdict row {path}:{line_number}",
                        file=sys.stderr,
                    )
                    continue
                rows.append(row)
    except (OSError, UnicodeDecodeError) as exc:
        if not tolerate_errors:
            raise
        print(f"gate: cannot read verdicts {path}: {exc}", file=sys.stderr)
        return []
    return rows


def request_key(row: dict[str, Any]) -> str:
    return f"{row['id']}|{row['content_sha']}"


def read_requests(path: Path) -> dict[str, dict[str, Any]]:
    requests: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        if not isinstance(row.get("id"), str) or not isinstance(row.get("content_sha"), str):
            raise ValueError("each request must have string id and content_sha")
        requests[request_key(row)] = row
    return requests


def empty_state() -> dict[str, Any]:
    return {
        META_KEY: {
            "version": 1,
            "version_mismatch": 0,
            "stale": 0,
            "outage_batches": 0,
            "pending_emission": [],
            "latest_batch": {
                "judge": None, "rows": 0, "undecided": 0, "outage": False, "at": None
            },
        }
    }


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return empty_state()
    try:
        with path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if not isinstance(state, dict):
            raise ValueError("state root is not an object")
        meta = state.get(META_KEY)
        if not isinstance(meta, dict):
            raise ValueError("state metadata is missing")
        for key, entry in state.items():
            if key == META_KEY:
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"state entry {key!r} is not an object")
            required = {"a", "b", "undecided_a", "undecided_b", "first_seen", "final", "finalized_at"}
            if not required.issubset(entry):
                raise ValueError(f"state entry {key!r} is incomplete")
        # Forward-compatible defaults for metadata introduced after schema v1.
        meta.setdefault("version_mismatch", 0)
        meta.setdefault("stale", 0)
        meta.setdefault("outage_batches", 0)
        meta.setdefault("pending_emission", [])
        meta.setdefault(
            "latest_batch", {"judge": None, "rows": 0, "undecided": 0, "outage": False, "at": None}
        )
        meta["latest_batch"].setdefault("outage", False)
        return state
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        suffix = utc_datetime().strftime("%Y%m%dT%H%M%S.%fZ")
        corrupt = path.with_name(path.name + f".corrupt-{suffix}")
        try:
            os.replace(path, corrupt)
            print(f"gate: moved corrupt state {path} to {corrupt}: {exc}", file=sys.stderr)
        except OSError as move_exc:
            # A vanished file is equivalent to a missing state.  Other rename
            # failures are fatal rather than overwriting the only state copy.
            if path.exists():
                raise RuntimeError(f"cannot preserve corrupt state {path}: {move_exc}") from move_exc
            print(f"gate: state {path} disappeared during recovery", file=sys.stderr)
        return empty_state()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = ""
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # The rename is already durable on filesystems without directory
            # fsync support; do not turn a successful write into a crash.
            pass
    finally:
        if temporary:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def write_json(path: Path, value: Any) -> None:
    atomic_write(path, (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode())


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> bytes:
    data = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )
    atomic_write(path, data)
    return data


def save_state(path: Path, state: dict[str, Any]) -> None:
    write_json(path, state)


def entry_for(state: dict[str, Any], key: str) -> dict[str, Any]:
    entry = state.get(key)
    if entry is None:
        entry = {
            "a": None,
            "b": None,
            "undecided_a": 0,
            "undecided_b": 0,
            "last_undecided_at": None,
            "first_seen": utc_iso(),
            "final": None,
            "finalized_at": None,
        }
        state[key] = entry
    return entry


def entries(state: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for key, entry in state.items():
        if key != META_KEY:
            yield key, entry


def apply_policy(entry: dict[str, Any], max_undecided: int) -> bool:
    if entry["final"] is not None:
        return False
    result, final = policy(
        entry["a"], entry["b"], entry["undecided_a"], entry["undecided_b"], max_undecided
    )
    if result == "pending":
        return False
    entry["final"] = final
    entry["finalized_at"] = utc_iso()
    return True


def max_undecided_from_env() -> int:
    value = os.environ.get("GEN_QUALITY_GATE_MAX_UNDECIDED", str(DEFAULT_MAX_UNDECIDED))
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GEN_QUALITY_GATE_MAX_UNDECIDED must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("GEN_QUALITY_GATE_MAX_UNDECIDED must be at least 1")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def cmd_plan(args: argparse.Namespace, judge: str) -> dict[str, Any]:
    requests = read_requests(args.req)
    state = load_state(args.state)
    meta = state[META_KEY]
    planned: list[dict[str, Any]] = []
    attempts: list[int] = []
    gave_up = 0
    for key, request in requests.items():
        entry = entry_for(state, key)
        if apply_policy(entry, args.max_undecided):
            if entry["final"]["category"] == "undecided":
                gave_up += 1
                meta["pending_emission"].append(key)
        if entry["final"] is not None:
            continue
        if judge == "a":
            needs = entry["a"] is None or is_undecided(entry["a"])
        else:
            needs = is_pass(entry["a"]) and (entry["b"] is None or is_undecided(entry["b"]))
        if needs:
            last = parse_utc(entry.get("last_undecided_at"))
            if last is not None and (utc_datetime() - last).total_seconds() < args.retry_gap_s:
                continue
            planned.append(request)
            attempts.append(entry[f"undecided_{judge}"])
    data = write_jsonl(args.out, planned)
    save_state(args.state, state)
    return {
        "n": len(planned),
        "tag": f"{hashlib.sha256(data).hexdigest()[:12]}-{max(attempts, default=0)}",
        "gave_up": gave_up,
    }


def cmd_absorb(args: argparse.Namespace, judge: str) -> dict[str, Any]:
    requests = read_requests(args.req)
    verdicts = read_jsonl(args.verdicts, tolerate_errors=True)
    state = load_state(args.state)
    meta = state[META_KEY]
    accepted = 0
    undecided = 0
    ignored = 0
    accepted_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in verdicts:
        if not valid_verdict(row):
            ignored += 1
            continue
        key = request_key(row)
        if key not in requests:
            meta["stale"] += 1
            continue
        if args.guard_version is not None and row["guard_version"] != args.guard_version:
            meta["version_mismatch"] += 1
            continue
        entry = entry_for(state, key)
        if entry["final"] is not None:
            ignored += 1
            continue
        entry[judge] = dict(row)
        accepted_entries.append((entry, row))
        if is_undecided(row):
            undecided += 1
        accepted += 1
    # Judge-wide failures are not evidence of a poison task: an outage batch
    # costs no per-task attempt and remains retryable.  The last undecided row
    # is still cached for observability, but a fresh attempt is not throttled.
    outage = accepted >= 10 and undecided * 2 >= accepted
    for entry, row in accepted_entries:
        if is_undecided(row) and not outage:
            entry[f"undecided_{judge}"] += 1
            entry["last_undecided_at"] = utc_iso()
        elif not is_undecided(row):
            entry[f"undecided_{judge}"] = 0
            entry["last_undecided_at"] = None
    # A conclusive row resolves immediately.  Queue it for one ordinary
    # finalize.  --all independently replays finalized rows in the current req.
    if outage:
        meta["outage_batches"] += 1
    newly_finalized: list[str] = []
    for key in requests:
        entry = entry_for(state, key)
        if apply_policy(entry, DEFAULT_MAX_UNDECIDED):
            newly_finalized.append(key)
    meta["pending_emission"] = list(dict.fromkeys(meta["pending_emission"] + newly_finalized))
    meta["latest_batch"] = {
        "judge": judge,
        "rows": accepted,
        "undecided": undecided,
        "outage": outage,
        "at": utc_iso(),
    }
    save_state(args.state, state)
    return {
        "absorbed": accepted,
        "undecided": undecided,
        "ignored": ignored,
        "version_mismatch": meta["version_mismatch"],
        "stale": meta["stale"],
        "outage": outage,
        "outage_batches": meta["outage_batches"],
    }


def pending_counts(state: dict[str, Any], now: datetime) -> tuple[int, int, int]:
    pending_a = 0
    pending_b = 0
    ages: list[int] = []
    for _key, entry in entries(state):
        if entry["final"] is not None:
            continue
        if is_pass(entry["a"]):
            pending_b += 1
        else:
            pending_a += 1
        first_seen = parse_utc(entry["first_seen"])
        if first_seen is not None:
            ages.append(max(0, int((now - first_seen).total_seconds())))
    return pending_a, pending_b, max(ages, default=0)


def category_verdict_counts(requests: dict[str, Any], state: dict[str, Any], judge: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key in requests:
        entry = state.get(key)
        row = entry.get(judge) if entry else None
        if row is None:
            continue
        for field in (row["category"], row["verdict"]):
            counts[field] = counts.get(field, 0) + 1
    return dict(sorted(counts.items()))


def cmd_finalize(args: argparse.Namespace) -> dict[str, Any]:
    requests = read_requests(args.req)
    state = load_state(args.state)
    meta = state[META_KEY]
    new_keys: list[str] = []
    for key in requests:
        entry = entry_for(state, key)
        if apply_policy(entry, DEFAULT_MAX_UNDECIDED):
            new_keys.append(key)
    if args.all:
        output_keys = [key for key in requests if state[key]["final"] is not None]
    else:
        # Ordinary finalize consumes the emission cursor only for the req set.
        # Other state entries remain queued and are never emitted here.
        queued = [key for key in meta["pending_emission"] if key in requests]
        output_keys = list(dict.fromkeys(new_keys + queued))
        output_keys = [key for key in output_keys if state[key]["final"] is not None]
    emitted = set(output_keys)
    meta["pending_emission"] = [
        key for key in meta["pending_emission"] if key not in emitted
    ]
    final_rows = [state[key]["final"] for key in output_keys]
    write_jsonl(args.out, final_rows)

    categories: dict[str, int] = {}
    for row in final_rows:
        categories[row["category"]] = categories.get(row["category"], 0) + 1
    n_pass = sum(is_pass(row) for row in final_rows)
    n_reject = len(final_rows) - n_pass
    b_disagree = 0
    b_conclusive = 0
    for key in requests:
        entry = state[key]
        if not is_pass(entry["a"]) or entry["b"] is None or is_undecided(entry["b"]):
            continue
        b_conclusive += 1
        if entry["b"]["verdict"] == "reject":
            b_disagree += 1
    now = utc_datetime()
    pending_a, pending_b, oldest = pending_counts(state, now)
    meta = state[META_KEY]
    judged = n_pass + n_reject
    summary = {
        "categories": dict(sorted(categories.items())),
        "counts": dict(sorted(categories.items())),
        "n_pass": n_pass,
        "n_reject": n_reject,
        "reject_rate": n_reject / judged if judged else 0.0,
        "a_counts": category_verdict_counts(requests, state, "a"),
        "b_counts": category_verdict_counts(requests, state, "b"),
        "b_disagree": b_disagree,
        "b_disagree_rate": b_disagree / b_conclusive if b_conclusive else 0.0,
        "undecided_a": sum(state[key]["undecided_a"] for key in requests),
        "undecided_b": sum(state[key]["undecided_b"] for key in requests),
        "pending_a": pending_a,
        "pending_b": pending_b,
        "oldest_pending_age_s": oldest,
        "version_mismatch": meta["version_mismatch"],
        "stale": meta["stale"],
        "outage_batches": meta["outage_batches"],
    }
    save_state(args.state, state)
    if args.stats:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        with args.stats.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"at": utc_iso(now), **summary}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    if args.status:
        reasons: list[str] = []
        batch = meta["latest_batch"]
        if batch.get("outage"):
            reasons.append("judge outage")
        if oldest > args.stall_s:
            reasons.append(f"oldest_pending_age_s>{args.stall_s}")
        batch_rows = int(batch.get("rows", 0))
        batch_undecided = int(batch.get("undecided", 0))
        if batch_rows >= 20 and batch_undecided / batch_rows > args.degraded_rate:
            reasons.append(
                f"latest_batch_undecided_rate>{args.degraded_rate} ({batch_undecided}/{batch_rows})"
            )
        status = {
            "status": "BREACH" if reasons else "OK",
            "checked_at": utc_iso(now),
            "reasons": reasons,
            "pending_a": pending_a,
            "pending_b": pending_b,
            "oldest_pending_age_s": oldest,
            "outage_batches": meta["outage_batches"],
        }
        write_json(args.status, status)
    return summary


def cmd_gc(args: argparse.Namespace) -> dict[str, Any]:
    state = load_state(args.state)
    cutoff = utc_datetime() - timedelta(days=args.keep_days)
    dropped = 0
    for key, entry in list(entries(state)):
        finalized_at = parse_utc(entry.get("finalized_at"))
        if entry["final"] is not None and finalized_at is not None and finalized_at < cutoff:
            del state[key]
            dropped += 1
    state[META_KEY]["pending_emission"] = [
        key for key in state[META_KEY]["pending_emission"] if key in state
    ]
    save_state(args.state, state)
    return {"dropped": dropped, "kept": sum(1 for _key, _entry in entries(state))}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, judge in (("plan-a", "a"), ("plan-b", "b")):
        sub = subparsers.add_parser(name)
        sub.add_argument("--req", type=Path, required=True)
        sub.add_argument("--state", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--max-undecided", type=positive_int, default=max_undecided_from_env())
        sub.add_argument("--retry-gap-s", type=int, default=900)
        sub.set_defaults(handler=cmd_plan, judge=judge)

    for name, judge in (("absorb-a", "a"), ("absorb-b", "b")):
        sub = subparsers.add_parser(name)
        sub.add_argument("--req", type=Path, required=True)
        sub.add_argument("--verdicts", type=Path, required=True)
        sub.add_argument("--state", type=Path, required=True)
        sub.add_argument("--guard-version")
        sub.set_defaults(handler=cmd_absorb, judge=judge)

    sub = subparsers.add_parser("finalize")
    sub.add_argument("--req", type=Path, required=True)
    sub.add_argument("--state", type=Path, required=True)
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--all", action="store_true")
    sub.add_argument("--stats", type=Path)
    sub.add_argument("--status", type=Path)
    sub.add_argument("--stall-s", type=int, default=21600)
    sub.add_argument("--degraded-rate", type=float, default=0.25)
    sub.set_defaults(handler=cmd_finalize)

    sub = subparsers.add_parser("gc")
    sub.add_argument("--state", type=Path, required=True)
    sub.add_argument("--keep-days", type=float, default=14)
    sub.set_defaults(handler=cmd_gc)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = args.handler(args, args.judge) if hasattr(args, "judge") else args.handler(args)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
