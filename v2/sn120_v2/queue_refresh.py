"""Read-only refresh of the public miner queue, including while a round is RUNNING.

The run loop checks waiting files when it opens a round (that check picks the
entries) and does not read them on the scoring path. This module is the
separate path that rebuilds ``queue.files`` / ``files_checked_at`` / length on
a short interval so a mid-round registration with a valid file becomes visible
before the next open.

It never constructs ``Journal`` and never calls ``journal.pull``: both take the
journal lock. The journal is read with ``state.load`` only. A preview of chain
registrations that the journal has not synced yet is applied in memory only.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from .canonical import sha256_hex
from .errors import InfraError
from .journal import JOURNAL_FILE
from .layout import LLMS_TXT, MINING_JSON
from .params import Params
from .publisher import check_pair, refuse_private, render
from .queue import plan_sync, waiting
from .state import State, _registrations_synced, load
from .store import ObjectStore
from .types import ChainSnapshot, Verdict
from .admission import TRANSIENT

CACHE = "public-queue-refresh.json"  # local sidecar cache, next to the journal; not a public object
RUN_VERDICTS = "run-verdicts.json"  # the run process's last file check: public verdict fields only; not in the journal
INTERVAL_S = 300  # about five minutes; the operator script sleeps this long between runs


def cache_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / CACHE


def preview_queue(state: State, chain: ChainSnapshot | None, params: Params, now: int) -> tuple[State, int]:
    """A copy of ``state`` with an in-memory registration sync, or the original state.

    Returns the view and how many seats were added in the preview. A suspicious
    chain read leaves the journal queue as it is; nothing is written.
    """
    if chain is None:
        return state, 0
    try:
        plan = plan_sync(state.queue, state.served_regs, state.served_hotkeys, chain, params.netuid, params.burn_uid)
    except InfraError:
        return state, 0
    if plan.empty:
        return state, 0
    view = copy.deepcopy(state)
    _registrations_synced(view, {
        "block": chain.block,
        "added": [reg.to_dict() for reg in plan.added],
        "removed": [list(key) for key in plan.removed],
        "rehotkeyed": [reg.to_dict() for reg in plan.rehotkeyed],
    }, now)
    return view, len(plan.added)


def run_verdicts_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / RUN_VERDICTS


def write_run_verdicts(path: Path, verdicts: Mapping[str, Verdict], checked_at: int) -> None:
    """Atomically write the run process's verdicts: hotkey, valid, batch_sha256 and checked_at only."""
    payload = {
        "checked_at": checked_at,
        "verdicts": {
            hotkey: {"hotkey": hotkey, "valid": bool(v.valid), "batch_sha256": v.batch_sha256, "checked_at": v.checked_at}
            for hotkey, v in sorted(verdicts.items())
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read_run_verdicts(path: Path | None) -> dict[str, Verdict]:
    """The run process's last verdicts by hotkey, or none when the sidecar is missing or unreadable."""
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text())
        rows = payload["verdicts"]
        return {
            hotkey: Verdict(hotkey, row["valid"], batch_sha256=row["batch_sha256"], checked_at=row["checked_at"])
            for hotkey, row in rows.items()
            if isinstance(row, dict) and type(row.get("valid")) is bool and isinstance(row.get("batch_sha256"), str)
            and row["batch_sha256"] and type(row.get("checked_at")) is int
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def read_verdict_cache(path: Path | None, params_hash: str) -> dict[str, Verdict]:
    """Final verdicts made with the current admission params, or none."""
    cache = read_cache(path) if path is not None else None
    saved = (cache or {}).get("admission") or {}
    if not isinstance(saved, dict) or saved.get("params_hash") != params_hash or not params_hash:
        return {}
    rows = saved.get("verdicts")
    if not isinstance(rows, dict):
        return {}
    try:
        return {
            hotkey: Verdict.from_dict(row) for hotkey, row in rows.items()
            if isinstance(hotkey, str) and isinstance(row, dict) and row.get("hotkey") == hotkey
            and row.get("batch_sha256") and row.get("rule") not in TRANSIENT
        }
    except (ValueError, TypeError, KeyError, AttributeError):
        return {}


def check_waiting(admission: Any, state: State, now: int, run: Mapping[str, Verdict] | None = None,
                  cached: Mapping[str, Verdict] | None = None) -> Mapping[str, Verdict]:
    """Admission's verdict on the stored file of every waiting seat. Read-only for the journal.

    With ``run`` (the run process's last verdicts), a file whose bytes are those the run judged shows the
    run's verdict, so the public verdict is the verdict that admits seats; only a changed file shows this check.
    """
    if (run or cached) and hasattr(admission, "seed_verdicts"):
        admission.seed_verdicts({**(cached or {}), **(run or {})})
    verdicts = dict(admission.verdicts([seat.reg.hotkey for seat in waiting(state.queue)]))
    for hotkey, mine in verdicts.items():
        theirs = (run or {}).get(hotkey)
        if theirs is not None and mine.batch_sha256 and theirs.batch_sha256 == mine.batch_sha256:
            verdicts[hotkey] = theirs
    return verdicts


def write_cache(path: Path, snapshot: Mapping[str, Any], *, preview_added: int = 0,
                verdicts: Mapping[str, Verdict] | None = None, params_hash: str = "",
                final_hotkeys: frozenset[str] = frozenset()) -> None:
    """Atomically write the public queue cache and final same-byte verdicts.

    Transient failures are deliberately absent: their retry count and hold are
    in-memory state. A final verdict with no batch hash cannot skip a check.
    """
    queue = snapshot.get("queue") or {}
    saved = {
        hotkey: verdict for hotkey, verdict in (verdicts or {}).items()
        if hotkey in final_hotkeys and verdict.batch_sha256 and verdict.rule not in TRANSIENT
    }
    payload = {
        "files_checked_at": queue.get("files_checked_at"),
        "refreshed_at": snapshot.get("generated_at"),
        "phase": snapshot.get("phase"),
        "round_id": (snapshot.get("round") or {}).get("round_id") if snapshot.get("round") else None,
        "preview_added": preview_added,
        "queue": queue,
        "admission": {
            "params_hash": params_hash,
            "verdicts": {hotkey: verdict.to_dict() for hotkey, verdict in sorted(saved.items())},
        },
    }
    refuse_private(payload, "queue-refresh-cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read_cache(path: Path) -> dict[str, Any] | None:
    """The last sidecar cache, or None when it is missing or unreadable."""
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("queue"), dict):
        return None
    return payload


def merge_cached_queue(snapshot: dict[str, Any], path: Path) -> dict[str, Any]:
    """If the sidecar cache is a newer file check, use its ``queue`` on this snapshot.

    Phase, round and the rest of the snapshot stay those of the caller (the loop
    is the authority for the round). Only the public queue is replaced.
    """
    cache = read_cache(path)
    if cache is None:
        return snapshot
    cached_at = cache.get("files_checked_at")
    current = (snapshot.get("queue") or {}).get("files_checked_at")
    if not isinstance(cached_at, int):
        return snapshot
    if isinstance(current, int) and current >= cached_at:
        return snapshot
    snapshot["queue"] = cache["queue"]
    return snapshot


def publish_pair(store: ObjectStore, snapshot: Mapping[str, Any], public_url: str, links_url: str = "") -> None:
    """Write only the mining.json / llms.txt contract pair, with readback.

    This path does not verify public pool objects, so a mid-round queue refresh
    can still publish when a pool readback would refuse a full ``StorePublisher.publish``.
    """
    shown = {key: value for key, value in snapshot.items() if key != "winner_stats"}
    mining, llms = render(shown, public_url, links_url)
    problems = check_pair(mining, llms, whole_text=True)
    if problems:
        raise InfraError(f"refusing to publish a broken contract pair: {problems[0]}")
    for key, data in ((MINING_JSON, mining), (LLMS_TXT, llms)):
        store.put(key, data)
        if store.sha256(key) != sha256_hex(data):
            raise InfraError(f"{key} does not read back as written")


def publish_refresh(publisher: Any, snapshot: Mapping[str, Any]) -> str:
    """Publish only the mining.json / llms.txt contract pair.

    Never calls ``StorePublisher.publish`` and never verifies public pool
    objects, so a mid-round refresh cannot overwrite or trip readback on
    the objects the run loop verifies. Returns ``pair``.

    A test publisher with no ``store`` still receives ``publish`` so the
    in-memory sim can record the snapshot; that path writes no pool objects.
    """
    store = getattr(publisher, "store", None)
    public_url = getattr(publisher, "public_url", None)
    if store is not None and public_url is not None:
        publish_pair(store, snapshot, public_url, getattr(publisher, "links_url", "") or "")
        return "pair"
    publisher.publish(snapshot)
    return "pair"


def refresh(
    *,
    state: State,
    params: Params,
    admission: Any,
    now: int,
    chain: ChainSnapshot | None = None,
    head: Any = None,
    publisher: Any = None,
    cache: Path | None = None,
    irt_snapshot: Mapping[str, Any] | None = None,
    last_round_note: str = "",
    publish: bool = True,
    run_verdicts: Path | None = None,
) -> dict[str, Any]:
    """Check waiting files (and mid-round chain arrivals) and optionally publish.

    ``state`` is a read-only load of the journal. ``run_verdicts`` is the run process's verdict sidecar
    (``run_verdicts_path``): a file the run judged with the same bytes shows the run's verdict. Returns a report with the
    published snapshot's queue times and counts; it never writes the journal and never writes the judged-valid
    ledger: only the run loop's own file check records a verdict there, and the admission here judges against the same
    catalog as the loop (see ``catalog_view``) so that the public verdict is the verdict that seats.
    """
    from .controller import HeadPublish, public_snapshot

    checked_at = now
    view, preview_added = preview_queue(state, chain, params, now)
    verdicts = check_waiting(admission, view, now, read_run_verdicts(run_verdicts), read_verdict_cache(cache, params.params_hash))
    valid = sum(verdict.valid for verdict in verdicts.values())
    snapshot = public_snapshot(
        head if head is not None else HeadPublish(),
        view, params, now, verdicts, checked_at, chain,
        waiting_for_seats=valid < params.n_min_start,
        irt_snapshot=irt_snapshot, last_round_note=last_round_note,
    )
    if cache is not None:
        print("refresh-public-queue: writing public queue cache", file=sys.stderr, flush=True)
        write_cache(cache, snapshot, preview_added=preview_added, verdicts=verdicts,
                    params_hash=params.params_hash, final_hotkeys=getattr(admission, "final_hotkeys", frozenset()))
    mode = None
    if publish and publisher is not None:
        print("refresh-public-queue: publishing mining.json and llms.txt", file=sys.stderr, flush=True)
        mode = publish_refresh(publisher, snapshot)
    print("refresh-public-queue: complete", file=sys.stderr, flush=True)
    queue = snapshot["queue"]
    return {
        "published": mode,
        "phase": snapshot["phase"],
        "round_id": (snapshot.get("round") or {}).get("round_id") if snapshot.get("round") else None,
        "files_checked_at": queue["files_checked_at"],
        "length": queue["length"],
        "valid_files": valid,
        "preview_added": preview_added,
        "snapshot": snapshot,
    }


def load_journal(state_dir: str | Path) -> State:
    """Read-only load of the journal file. Safe while the controller is writing."""
    return load(Path(state_dir) / JOURNAL_FILE)
