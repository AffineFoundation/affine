#!/usr/bin/env python3
"""Publish only the training batches of promoted synchronous-round kings.

Runs on the validator after each pass of the synchronous publisher. Existing published
batches are left unchanged; any unpublished promoted king (including history) is published.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

PUBLIC = Path("/home/const/subnet120/affine/website/public")
STATE = Path("/home/const/sn120-liquid/sync/king_batches.json")
LOCK = Path("/home/const/sn120-liquid-publish/state/kings-index.lock")
BASE_URL = "https://affine.io/public/kings"

REMOTE_READ = """import sys, pathlib
for name in sys.argv[1:]:
    p = pathlib.Path(name)
    if p.is_file():
        sys.stdout.buffer.write(p.read_bytes())
        sys.exit(0)
sys.exit(3)
"""


def log(**kw):
    print(json.dumps(kw, sort_keys=True), flush=True)


@contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def atomic(path: Path, data: bytes, mode: int = 0o644):
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            os.fchmod(f.fileno(), mode)
        os.replace(name, path)
    except BaseException:
        if os.path.exists(name):
            os.unlink(name)
        raise


def promoted_kings(db: Path) -> tuple[list[dict], list[str]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        rows = con.execute(
            "SELECT round_id, status, report_json FROM rounds ORDER BY started_at"
        ).fetchall()
    finally:
        con.close()
    kings, errors = [], []
    for rid, status, raw in rows:
        if not re.fullmatch(r"sync_[0-9]+", str(rid)) or str(status).lower() != "completed" or not raw:
            continue
        try:
            report = json.loads(raw)
            scoring = report.get("scoring") or {}
            if scoring.get("promoted") is not True:
                continue
            promo = report.get("promotion") or {}
            if promo.get("mode") != "live_folded":
                continue
            winner = scoring.get("winner") or {}
            model = winner.get("model_id")
            vid = promo.get("new_head_version_id")
            if not isinstance(model, str) or not re.fullmatch(r"cand_[A-Za-z0-9]+_[0-9a-f]{10}", model):
                raise ValueError("invalid promoted winner")
            if not isinstance(vid, str) or not re.fullmatch(r"[0-9a-f]{64}", vid):
                raise ValueError("invalid promoted version")
            if promo.get("winner_model_id") != model or promo.get("round_id") != rid:
                raise ValueError("promotion does not match scoring winner")
            matches = [
                c for c in (report.get("intake") or {}).get("accepted", [])
                if f"cand_{str(c.get('hotkey', ''))[:10]}_{str(c.get('batch_sha256', ''))[:10]}" == model
                and c.get("model_id", model) == model
            ]
            if len(matches) != 1:
                raise ValueError("promoted winner does not match exactly one submission")
            c = matches[0]
            sha = c["batch_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError("invalid batch hash")
            if winner.get("hotkey") != c["hotkey"] or promo.get("winner_hotkey", c["hotkey"]) != c["hotkey"]:
                raise ValueError("promoted winner hotkey mismatch")
            job = Path(c.get("job_dir") or ".").name
            kings.append(dict(round_id=rid, model_id=model, version=vid, sha=sha,
                              hotkey=c["hotkey"], job=job))
        except Exception as exc:
            errors.append(f"{rid}: {type(exc).__name__}: {exc}")
    return kings, errors


def valid_batch(data: bytes, king: dict) -> bool:
    if hashlib.sha256(data).hexdigest() != king["sha"]:
        return False
    try:
        obj = json.loads(data)
    except ValueError:
        return False
    return isinstance(obj, dict) and obj.get("hotkey") == king["hotkey"]


def fetch_batch(king: dict, work: str, pod_ssh: str, queue: Path | None) -> bytes:
    rid, job = king["round_id"], king["job"]
    paths = [f"{work}/rounds/{rid}/adapters/{king['model_id']}/train_work/batch.json"]
    safe_job = bool(re.fullmatch(r"[A-Za-z0-9_-]+", job))
    if safe_job:
        # Prebuilt adapters and cleaned training directories retain the submitted batch here.
        paths.append(f"{work}/intake/{rid}/{job}/batch.json")
    if queue is not None and safe_job:
        local = queue / job / "batch.json"
        if local.is_file():
            data = local.read_bytes()
            if valid_batch(data, king):
                return data
    for path in paths:
        cmd = ["python3", "-c", REMOTE_READ, path]
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", *pod_ssh.split(), shlex.join(cmd)]
        try:
            result = subprocess.run(argv, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            continue
        if result.returncode == 0 and valid_batch(result.stdout, king):
            return result.stdout
    raise RuntimeError("promoted batch missing or does not match the winning submission")


def annotate(index: dict, published: dict, public: Path) -> bool:
    changed = False
    for row in index.get("kings", []):
        vid = row.get("head_version_id")
        entry = published.get(vid)
        if entry and (public / "kings" / vid / "batch.json").is_file():
            fields = {"batch": entry["batch"], "sync_round": entry["sync_round"]}
            for k, v in fields.items():
                if row.get(k) != v:
                    row[k] = v
                    changed = True
    return changed


def run(args) -> int:
    public, state_path, lock = Path(args.public), Path(args.state), Path(args.lock)
    kings, errors = promoted_kings(Path(args.db))
    published = {}
    queue = Path(args.queue) if args.queue else None
    with locked(state_path.with_suffix(".run.lock")):
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        for king in kings:
            vid = king["version"]
            dest = public / "kings" / vid / "batch.json"
            try:
                old = previous.get(vid)
                present = dest.is_file() and old is not None and old.get("batch_sha256") == king["sha"]
                if not present:
                    data = dest.read_bytes() if dest.is_file() else b""
                    if not valid_batch(data, king):
                        data = fetch_batch(king, args.work.rstrip("/"), args.pod_ssh, queue)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        os.chmod(dest.parent, 0o755)
                        atomic(dest, data)
                    log(event="king_batch_published", round=king["round_id"], head=vid,
                        sha256=king["sha"], bytes=len(data))
                published[vid] = {
                    "batch": f"{BASE_URL}/{vid}/batch.json",
                    "sync_round": king["round_id"],
                    "batch_sha256": king["sha"],
                }
            except Exception as exc:
                errors.append(f"{king['round_id']}: {type(exc).__name__}: {exc}")
                if vid in previous and dest.is_file():
                    published[vid] = previous[vid]
        if published != previous:
            with locked(lock):
                atomic(state_path, json.dumps(published, indent=1, sort_keys=True).encode(), 0o600)

        index_path = public / "kings" / "index.json"
        missing = False
        with locked(lock):
            if index_path.is_file():
                index = json.loads(index_path.read_text())
                if annotate(index, published, public):
                    atomic(index_path, json.dumps(index, indent=1).encode())
                listed = {row.get("head_version_id") for row in index.get("kings", [])}
                missing = any(vid not in listed for vid in published)
            else:
                missing = bool(published)

        if missing and args.refresh_kings:
            # The king index normally refreshes every 10 minutes. Refresh it now so a new
            # king and its batch are listed immediately; retry at most once every 2 minutes.
            import time
            stamp = state_path.with_suffix(".refresh")
            now = time.time()
            if published != previous or not stamp.exists() or now - stamp.stat().st_mtime >= 120:
                stamp.touch()
                subprocess.run(["systemctl", "--user", "start", "--no-block", "sn120-king-links.service"],
                               check=False, timeout=30)

    for e in errors:
        log(event="king_batch_error", error=e[:300])
    if args.verbose:
        log(event="king_batches", published=len(published), promoted=len(kings))
    return 1 if errors else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--work", default="/root/liq/sync_live/work")
    ap.add_argument("--pod-ssh", default="")
    ap.add_argument("--queue", default=None)
    ap.add_argument("--public", default=str(PUBLIC))
    ap.add_argument("--state", default=str(STATE))
    ap.add_argument("--lock", default=str(LOCK))
    ap.add_argument("--refresh-kings", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
