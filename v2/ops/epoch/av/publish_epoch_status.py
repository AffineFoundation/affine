#!/usr/bin/env python3
"""Publish a small, privacy-preserving view of the latest SN120 epoch."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

TERMINAL = frozenset({
    "done", "infra", "invalid", "interrupted", "infra_final", "timed_out", "failed",
})
ACTIVE = frozenset({"open", "running", "scoring"})
EPOCH_FILE = re.compile(r"epoch-(\d{4,})\.json\Z")


def waiting(epoch, last_closed=None):
    return {
        "schema": "sn120-epoch-status-v1",
        "epoch": epoch,
        "state": "waiting",
        "finished": 0,
        "total": 0,
        "text": f"Epoch {epoch} open for submissions — starts at the first paid batch",
        "last_closed": last_closed,
    }


def integer_uid(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def epoch_status(root):
    epoch_dir = Path(root) / "state" / "epochs"
    files = []
    for path in epoch_dir.iterdir():
        match = EPOCH_FILE.fullmatch(path.name)
        if match and path.is_file():
            files.append((int(match.group(1)), path))
    if not files:
        return waiting(1)

    epoch, path = max(files)
    record = json.loads(path.read_text(encoding="utf-8"))
    prefix = path.with_suffix("")
    crown_plan_path = Path(f"{prefix}.crown-plan.json")
    crowned = Path(f"{prefix}.crowned.json").exists()
    crown = None
    plan_uid = None
    if crown_plan_path.exists():
        plan = json.loads(crown_plan_path.read_text(encoding="utf-8"))
        crown = plan.get("crown") is True
        if crown:
            plan_uid = integer_uid(plan.get("uid"))

    last_closed = None
    if record.get("status") == "closed":
        result = record.get("result")
        if not isinstance(result, dict):
            result = {}
        winner = result.get("winner")
        winner_uid = integer_uid(result.get("winner_uid"))
        if winner_uid is None and isinstance(winner, dict):
            winner_uid = integer_uid(winner.get("uid"))
        if winner_uid is None:
            winner_uid = plan_uid
        last_closed = {
            "epoch": epoch,
            "closed_at": record.get("closed_at"),
            "crown": crowned or crown is True,
            "winner_uid": winner_uid,
        }
        if crowned or crown is not True:
            return waiting(epoch + 1, last_closed)
    elif record.get("status") not in ACTIVE:
        raise ValueError("unknown epoch status")

    cohort = record.get("cohort") or []
    finished = sum(entry.get("status") in TERMINAL for entry in cohort)
    if record.get("status") == "closed" or (cohort and finished == len(cohort)):
        return {
            "schema": "sn120-epoch-status-v1",
            "epoch": epoch,
            "state": "closing",
            "finished": finished,
            "total": len(cohort),
            "text": f"Epoch {epoch} closing: crowning the best batch",
            "last_closed": last_closed,
        }
    return {
        "schema": "sn120-epoch-status-v1",
        "epoch": epoch,
        "state": "running",
        "finished": finished,
        "total": len(cohort),
        "text": f"Epoch {epoch} running: {finished} of {len(cohort)} evaluations finished",
        "last_closed": None,
    }


def publish(root, site):
    status = epoch_status(root)
    status["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    destination = Path(site) / "public" / "epoch-status.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(status, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/const/sn120-liquid")
    parser.add_argument("--site", default="/home/const/subnet120/affine/website")
    args = parser.parse_args()
    publish(args.root, args.site)


if __name__ == "__main__":
    main()
