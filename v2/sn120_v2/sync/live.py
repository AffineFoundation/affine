"""Production wiring for synchronous rounds.

- finalized chain entropy (block number + hash) from the finney entrypoint;
- a persistent intake queue directory filled by a validator-side bridge with
  admitted Epoch 8 submissions, with evaluated/skipped tracking in sync_state.db;
- a persistent loop that never exits when the queue is empty;
- head manifest bookkeeping for real winner folding.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from .intake import scan_intake_dir
from .server import SyncEvalServer

FINNEY_WS = "wss://entrypoint-finney.opentensor.ai:443"
DONE_STATUSES = {"completed"}


def finalized_entropy(endpoint: str = FINNEY_WS, timeout_s: float = 30.0) -> dict[str, Any]:
    """Return the latest finalized block number and hash."""
    import websockets

    async def _run() -> dict[str, Any]:
        async with websockets.connect(endpoint, max_size=2**24, open_timeout=timeout_s) as ws:
            await ws.send(json.dumps({"id": 1, "jsonrpc": "2.0", "method": "chain_getFinalizedHead", "params": []}))
            block_hash = json.loads(await asyncio.wait_for(ws.recv(), timeout_s))["result"]
            await ws.send(json.dumps({"id": 2, "jsonrpc": "2.0", "method": "chain_getHeader", "params": [block_hash]}))
            header = json.loads(await asyncio.wait_for(ws.recv(), timeout_s))["result"]
            return {"block": int(header["number"], 16), "hash": str(block_hash).removeprefix("0x")}

    last: Exception | None = None
    for attempt in range(5):
        try:
            return asyncio.run(_run())
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not read finalized chain head: {type(last).__name__}: {last}")


SUBMISSIONS_SQL = """
CREATE TABLE IF NOT EXISTS submissions (
    submission_id TEXT PRIMARY KEY,
    hotkey TEXT,
    status TEXT NOT NULL,
    round_id TEXT,
    reason TEXT,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS round_entropy (
    round_id TEXT PRIMARY KEY,
    block INTEGER NOT NULL,
    block_hash TEXT NOT NULL,
    observed_at REAL NOT NULL
);
"""


def ensure_live_tables(state: Any) -> None:
    with state._lock:
        state._conn.executescript(SUBMISSIONS_SQL)
        state._conn.commit()


def submission_status(state: Any) -> dict[str, str]:
    with state._lock:
        rows = state._conn.execute("SELECT submission_id, status FROM submissions").fetchall()
    return {r[0]: r[1] for r in rows}


def mark_submissions(state: Any, ids: list[tuple[str, str | None]], status: str, round_id: str | None, reason: str = "") -> None:
    now = time.time()
    with state._lock:
        for sid, hotkey in ids:
            state._conn.execute(
                """INSERT INTO submissions (submission_id, hotkey, status, round_id, reason, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(submission_id) DO UPDATE SET status=excluded.status, round_id=excluded.round_id,
                     reason=excluded.reason, updated_at=excluded.updated_at""",
                (sid, hotkey, status, round_id, reason, now),
            )
        state._conn.commit()


def record_entropy(state: Any, round_id: str, block: int, block_hash: str) -> None:
    with state._lock:
        state._conn.execute(
            "INSERT OR REPLACE INTO round_entropy (round_id, block, block_hash, observed_at) VALUES (?, ?, ?, ?)",
            (round_id, int(block), block_hash, time.time()),
        )
        state._conn.commit()


def _link_or_copy(src: Path, dst: Path) -> None:
    src = src.resolve()
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_round_intake(queue_dir: Path, round_intake: Path, state: Any) -> tuple[list[str], list[tuple[str, str | None, str]]]:
    """Materialize eligible, not-yet-consumed submissions into ``round_intake``."""
    seen = submission_status(state)
    if round_intake.exists():
        shutil.rmtree(round_intake)
    round_intake.mkdir(parents=True, exist_ok=True)
    skipped: list[tuple[str, str | None, str]] = []
    present: list[str] = []
    if not queue_dir.is_dir():
        return present, skipped
    for sub in sorted(p for p in queue_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        sid = sub.name
        if not (sub / ".ready").exists() or sid in seen:
            continue
        if not (sub / "job.json").is_file() or not (sub / "batch.json").is_file():
            skipped.append((sid, None, "incomplete"))
            continue
        dst = round_intake / sid
        dst.mkdir()
        for name in ("job.json", "batch.json", "irt.json", "commitment.json"):
            if (sub / name).is_file():
                _link_or_copy(sub / name, dst / name)
        present.append(sid)
    return present, skipped


def install_genesis_manifest(server: SyncEvalServer, manifest_path: Path) -> None:
    """Record the starting king head manifest for training and serving."""
    cfg = server.config
    manifest = json.loads(Path(manifest_path).read_bytes())
    version = manifest["head"]["version_id"]
    heads = cfg.work_dir / "heads"
    heads.mkdir(parents=True, exist_ok=True)
    target = heads / f"{version}.json"
    if not target.exists():
        target.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    server.state.ensure_head(
        head_version_id=version,
        base_hash=manifest["head"]["base_hash"],
        fp32_master_digest=manifest["head"]["base_fp32_master_digest"],
        metadata={"genesis": True, "live": True},
    )
    with server.state._lock:
        server.state._conn.execute(
            "UPDATE heads SET base_hash=?, fp32_master_digest=? WHERE head_version_id=?",
            (manifest["head"]["base_hash"], manifest["head"]["base_fp32_master_digest"], version),
        )
        server.state._conn.commit()


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def serve_live(
    server: SyncEvalServer,
    *,
    queue_dir: Path,
    prefix: str,
    poll_s: float = 30.0,
    max_rounds: int | None = None,
    entropy_endpoint: str = FINNEY_WS,
) -> None:
    """Persistent synchronous-round loop. Never exits because the queue is empty."""
    state = server.state
    ensure_live_tables(state)
    done = 0
    counter_path = server.config.work_dir / "live_round_counter.json"
    idx = json.loads(counter_path.read_text())["next"] if counter_path.exists() else 0
    while max_rounds is None or done < max_rounds:
        unfinished = [r for r in state.list_rounds() if str(r.get("status")) not in DONE_STATUSES]
        if unfinished:
            rnd = sorted(unfinished, key=lambda r: r["started_at"])[0]
            rid = rnd["round_id"]
            intake_dir = server.config.work_dir / "intake" / rid
            if intake_dir.is_dir():
                print(json.dumps({"event": "resume", "round": rid, "at": _utc()}), flush=True)
                try:
                    report = _run_one(server, rid, intake_dir)
                except Exception as exc:  # noqa: BLE001
                    _round_failed(server, rid, exc, poll_s)
                    continue
                _finish_round(server, rid, report)
                done += 1
                continue
        staging = server.config.work_dir / "intake" / "_next"
        present, skipped = build_round_intake(queue_dir, staging, state)
        if skipped:
            mark_submissions(state, [(s, h) for s, h, _ in skipped], "skipped", None, "incomplete")
        scan = scan_intake_dir(staging, max_candidates=server.config.max_candidates) if present else None
        if scan is None or not scan.accepted:
            print(json.dumps({"event": "idle", "waiting": len(present), "at": _utc()}), flush=True)
            if max_rounds is not None and not present:
                # bounded smoke runs still wait, but respect the round cap only on completed rounds
                pass
            time.sleep(poll_s)
            continue
        rid = f"{prefix}_{idx:04d}"
        idx += 1
        counter_path.write_text(json.dumps({"next": idx}))
        round_intake = server.config.work_dir / "intake" / rid
        staging.rename(round_intake)
        ent = finalized_entropy(entropy_endpoint)
        record_entropy(state, rid, ent["block"], ent["hash"])
        print(json.dumps({"event": "round_open", "round": rid, "entropy_block": ent["block"],
                          "entropy_block_hash": ent["hash"], "candidates": len(scan.accepted), "at": _utc()}), flush=True)
        try:
            report = server.run_round(round_id=rid, intake_dir=round_intake, entropy=f"finalized:{ent['block']}:{ent['hash']}")
        except Exception as exc:  # noqa: BLE001
            _round_failed(server, rid, exc, poll_s)
            continue
        _finish_round(server, rid, report)
        done += 1


def _round_failed(server: SyncEvalServer, rid: str, exc: Exception, poll_s: float) -> None:
    """A round error must not end the persistent loop: release GPUs, log, back off, resume later."""
    print(json.dumps({"event": "round_error", "round": rid, "error": f"{type(exc).__name__}: {exc}"[:400], "at": _utc()}), flush=True)
    # Stop vLLM servers but keep the pool usable for the resumed round.
    release_all = getattr(server.pool, "release_all", None)
    if callable(release_all):
        try:
            release_all()
        except Exception:  # noqa: BLE001
            pass
    else:
        stop = getattr(server.pool, "_stop_server", None)
        handles = getattr(server.pool, "_handles", None)
        if callable(stop) and isinstance(handles, dict):
            for gpu_id in list(handles.keys()):
                try:
                    stop(gpu_id)
                except Exception:  # noqa: BLE001
                    pass
    time.sleep(max(poll_s, 30.0))


def _run_one(server: SyncEvalServer, rid: str, intake_dir: Path) -> dict[str, Any]:
    row = server.state.get_round(rid)
    entropy = row["entropy"] if row else None
    return server.run_round(round_id=rid, intake_dir=intake_dir, entropy=entropy)


def _finish_round(server: SyncEvalServer, rid: str, report: dict[str, Any]) -> None:
    state = server.state
    with state._lock:
        row = state._conn.execute("SELECT block, block_hash FROM round_entropy WHERE round_id=?", (rid,)).fetchone()
    if row:
        report["entropy_block"] = int(row[0])
        report["entropy_block_hash"] = row[1]
        path = server.config.work_dir / "rounds" / rid / f"round_{rid}_report.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        state.set_round_status(rid, "completed", report=report)
    # Infra training failures (for example CUDA OOM) are not the miner's fault: leave them queued.
    infra_failed = {
        j.get("model_id") for j in (report.get("training") or {}).get("jobs", [])
        if not j.get("ok") and "timed out" not in str(j.get("error") or "")
    }
    accepted_ids = []
    for c in report["intake"]["accepted"]:
        mid = f"cand_{c['hotkey'][:10]}_{c['batch_sha256'][:10]}"
        if mid in infra_failed:
            print(json.dumps({"event": "requeued_infra_failure", "round": rid, "submission": Path(c["job_dir"]).name[:12]}), flush=True)
            continue
        accepted_ids.append((Path(c["job_dir"]).name, c.get("hotkey")))
    mark_submissions(state, accepted_ids, "evaluated", rid)
    accepted_set = {a for a, _ in accepted_ids}
    for r in report["intake"]["rejected"]:
        sid = Path(r["job_dir"]).name
        reason = str(r.get("reason") or "rejected")
        if sid in accepted_set:
            continue
        if reason.startswith("exceeded_max_candidates"):
            continue  # stays queued for a later round
        mark_submissions(state, [(sid, r.get("hotkey") or None)], "skipped", rid, reason)
    out = server.config.work_dir / "latest_weights.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report.get("weights") or {}, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps({
        "event": "round_done",
        "round": rid,
        "serving": report.get("serving"),
        "promotion": (report.get("promotion") or {}).get("mode"),
        "new_head": (report.get("promotion") or {}).get("new_head_version_id"),
        "eval_s": report["timings"]["eval_s"],
        "at": _utc(),
    }, default=str), flush=True)
