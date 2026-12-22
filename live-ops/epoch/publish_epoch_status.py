#!/usr/bin/env python3
"""Publish a small, privacy-preserving view of the latest SN120 epoch."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

SCORED = frozenset({"done"})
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
        "text": "Run 2 Epoch 4 intake OPEN (Qwen/Qwen4-35B-A3B). Upload your batch via the sealed URLs at https://affine.io/presigned/epoch_0004/manifest.json, then commit on Finney Channel 1. Miner emission is capped at 10% at launch (remainder burned to UID 0).",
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
            marker = Path(root) / "EPOCH_OPENING"
            try:
                fresh = marker.exists() and (datetime.now(timezone.utc).timestamp() - marker.stat().st_mtime) < 4 * 3600
            except OSError:
                fresh = False
            if fresh:  # epoch_auto is renting/booting nodes and starting the king bank for the next epoch (it opens by itself)
                return {"schema": "sn120-epoch-status-v1", "epoch": epoch + 1, "state": "starting", "finished": 0, "total": 0,
                        "text": f"Epoch {epoch + 1} is starting: preparing evaluation nodes and the king bank. It opens automatically.",
                        "last_closed": last_closed}
            return waiting(epoch + 1, last_closed)
    elif record.get("status") not in ACTIVE:
        raise ValueError("unknown epoch status")

    cohort = record.get("cohort") or []
    finished = sum(entry.get("status") in TERMINAL for entry in cohort)
    # AFF-237 (Dec 22 2026): "finished" counted infra/invalid failures as finished evaluations.
    # Report counts by outcome instead: scored, failed (infra or other failure), invalid, running, waiting.
    scored = sum(entry.get("status") in SCORED for entry in cohort)
    invalid = sum(entry.get("status") == "invalid" for entry in cohort)
    failed = sum(entry.get("status") in TERMINAL and entry.get("status") not in SCORED
                 and entry.get("status") != "invalid" for entry in cohort)
    running = sum(entry.get("status") == "running" for entry in cohort)
    # AFF-237 (Dec 22 2026): batches that failed on our side (infra, first time) or were interrupted carry
    # to the next epoch with their credit (close_epoch.carry_and_ledger). Count only, no identities.
    carried = sum(1 for entry in cohort if entry.get("status") == "interrupted"
                  or (entry.get("status") == "infra" and int(entry.get("carry_count") or 0) < 1))
    carry_text = (f" {carried} Epoch {epoch} batch{'es' if carried != 1 else ''} failed on our side and "
                  f"carr{'y' if carried != 1 else 'ies'} to Epoch {epoch + 1} with "
                  f"{'their' if carried != 1 else 'its'} credit.") if carried else ""
    waiting_n = len(cohort) - scored - invalid - failed - running
    if record.get("status") == "closed" or (cohort and finished == len(cohort)):
        return {
            "schema": "sn120-epoch-status-v1",
            "epoch": epoch,
            "state": "closing",
            "finished": scored,
            "total": len(cohort),
            "text": f"Epoch {epoch} closing: crowning the best batch",
            "last_closed": last_closed,
        }
    return {
        "schema": "sn120-epoch-status-v1",
        "epoch": epoch,
        "state": "running",
        "finished": scored,  # AFF-237: scored evaluations only; failures are in counts.failed
        "total": len(cohort),
        "text": (f"Epoch {epoch} running: {running} running, {scored} scored, {failed} failed, "
                 f"{invalid} invalid" + (f", {waiting_n} waiting" if waiting_n else "") + f" (of {len(cohort)} batches)." + carry_text),
        "last_closed": None,
        "counts": {"running": running, "scored": scored, "failed": failed, "invalid": invalid, "waiting": waiting_n,
                       "carried_to_next_epoch": carried},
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
    parser.add_argument("--root", default="/home/operator/sn120-liquid")
    parser.add_argument("--site", default="/home/operator/subnet120/affine/website")
    args = parser.parse_args()
    publish(args.root, args.site)


if __name__ == "__main__":
    main()
