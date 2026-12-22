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


def check_waiting(admission: Any, state: State, now: int, run: Mapping[str, Verdict] | None = None) -> Mapping[str, Verdict]:
    """Admission's verdict on the stored file of every waiting seat. Read-only for the journal.

    With ``run`` (the run process's last verdicts), a file whose bytes are those the run judged shows the
    run's verdict, so the public verdict is the verdict that admits seats; only a changed file shows this check.
    """
    verdicts = dict(admission.verdicts([seat.reg.hotkey for seat in waiting(state.queue)]))
    for hotkey, mine in verdicts.items():
        theirs = (run or {}).get(hotkey)
        if theirs is not None and mine.batch_sha256 and theirs.batch_sha256 == mine.batch_sha256:
            verdicts[hotkey] = theirs
    return verdicts


def write_cache(path: Path, snapshot: Mapping[str, Any], *, preview_added: int = 0) -> None:
    """Atomically write the public queue cache used by the run loop's later publish."""
    queue = snapshot.get("queue") or {}
    payload = {
        "files_checked_at": queue.get("files_checked_at"),
        "refreshed_at": snapshot.get("generated_at"),
        "phase": snapshot.get("phase"),
        "round_id": (snapshot.get("round") or {}).get("round_id") if snapshot.get("round") else None,
        "preview_added": preview_added,
        "queue": queue,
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


LIQUID_ROOT = Path("/home/operator/sn120-liquid")


def liquid_service(now: int | None = None) -> dict[str, Any] | None:
    """Public service status of the liquid eval system (2026-12-13 Validator), replacing the round loop's idle/between-rounds.

    Counts only: seats running on a GPU, prepared seats waiting for a GPU, the current head and whether a crown freeze / head
    swap is in progress. No hosts, ports, keys or batch data. Returns None when the liquid root is absent (round mode)."""
    import time as _t
    R = LIQUID_ROOT
    try:
        head = (R / "kingbank" / "CURRENT").read_text().strip()
    except OSError:
        return None
    try:
        eps = set((R / "allowed_endpoints.txt").read_text().split())
        cur, done, assigned = {}, set(), set()
        for line in (R / "assignments.jsonl").read_text().splitlines():
            try: d = json.loads(line)
            except ValueError: continue
            if d.get("event") == "seat_finished": done.add(d.get("seat")); continue
            if "event" in d or not d.get("seat"): continue
            assigned.add(d["seat"])
            if f"{d.get('host')}:{d.get('port')}" in eps: cur[(d.get("host"), d.get("port"), d.get("gpu"))] = d["seat"]
        running = len({s for s in cur.values() if s not in done})
        waiting = sum(1 for n in (R / "seats").iterdir() if n.is_dir() and not n.name.startswith((".", "c")) and n.name not in assigned)
    except OSError:
        return None
    frozen = (R / "DISPATCH_FROZEN").exists()
    state = "applying" if frozen else ("running" if running or waiting else "idle")
    reason = "crown freeze: new head being applied" if frozen else (None if state == "running" else "waiting for seats")
    return {"state": state, "reason": reason, "next_open_at": None, "mode": "liquid", "head": head,
            "running_seats": running, "waiting_seats": waiting,
            "updated_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(now if now is not None else _t.time()))}


def privacy_publish(mining: bytes, llms: bytes, rendered_digest: str | None = None) -> tuple[bytes, bytes]:
    """Filter queued and dropped identities from the public pair; keep the pair digest consistent.

    snapshot_digest is recomputed over the final filtered mining.json and the digest llms.txt names is
    replaced with it, so llms.txt and mining.json stay a pair. Fails closed: any error raises, and the
    last published pair stays.
    """
    import sys as _sys
    from .canonical import digest
    if "/home/operator/sn120-liquid-publish" not in _sys.path:
        _sys.path.insert(0, "/home/operator/sn120-liquid-publish")
    import privacy_filter as _pf
    doc = json.loads(mining)
    old_digest = rendered_digest if rendered_digest is not None else doc.get("snapshot_digest")
    _pf.enforce_mining(doc)
    if _pf.check_mining(doc):
        raise InfraError("refusing to publish mining.json: queued identities remain after the privacy filter")
    doc["snapshot_digest"] = digest({k: v for k, v in doc.items() if k not in ("snapshot_digest", "contract")})
    text = _pf.filter_llms(llms.decode("utf-8"))
    if _pf.check_llms(text):
        raise InfraError("refusing to publish llms.txt: queued identities remain after the privacy filter")
    if isinstance(old_digest, str) and old_digest and old_digest != doc["snapshot_digest"]:
        if old_digest not in text:
            raise InfraError("refusing to publish: llms.txt does not name the snapshot digest")
        text = text.replace(old_digest, doc["snapshot_digest"])
    out = (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    return out, text.encode("utf-8")


def publish_pair(store: ObjectStore, snapshot: Mapping[str, Any], public_url: str, links_url: str = "") -> None:
    """Write only the mining.json / llms.txt contract pair, with readback.

    This path does not verify public pool objects, so a mid-round queue refresh
    can still publish when a pool readback would refuse a full ``StorePublisher.publish``.
    """
    shown = {key: value for key, value in snapshot.items() if key != "winner_stats"}
    live = liquid_service()
    if live is not None:
        shown["service"] = live  # liquid mode: the round loop status is not the live state
    mining, llms = render(shown, public_url, links_url)
    problems = check_pair(mining, llms, whole_text=True)
    if problems:
        raise InfraError(f"refusing to publish a broken contract pair: {problems[0]}")
    # Run 2 (Dec 18): publish the Qwen/Qwen4-35B-A3B base model (switched from Qwen3.6-35B-A3B, Jacob 2026-12-18) and LoRA contract inside mining.json "contract".
    from . import run2_queue_reset
    rendered_digest = json.loads(mining).get("snapshot_digest")
    mining = run2_queue_reset.decorate_mining(mining)
    # AFF-237 (Dec 22 2026): the public pair is filtered before upload, so queued/dropped identities never
    # reach public/mining.json or public/llms.txt. The local cache (written before this) stays unfiltered.
    mining, llms = privacy_publish(mining, llms, rendered_digest)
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



def tag_fees(snapshot: dict[str, Any]) -> None:
    """Eval fee (prepaid SN51 gamma): add ``fee`` (exempt|charged|paid|unpaid) and the owner ``coldkey`` to each
    queue-line row. Read-only on the fee ledger; does nothing while ``eval_fee_gamma`` is 0. Never blocks a refresh."""
    try:
        from . import evalfee as ef
        cfg = ef.config()
        if ef.fee_nano(cfg) <= 0:
            if cfg.get("announced"):  # announced mode: the llms.txt section only; no fee tags, no seating gate
                snapshot.setdefault("queue", {})["eval_fee_announced"] = {
                    "gamma_per_batch": cfg.get("announced_fee_gamma", 30), "enforced": False, "netuid": ef.NETUID,
                    "dest_coldkey": ef.DEST_COLDKEY, "dest_hotkey": ef.DEST_HOTKEY,
                    "credits_url": "https://affine.io/public/fees/credits.json"}
            return
        kw = dict(cfg=cfg, accounts=ef.load(), exempt=ef.exempt_set() or set(), owner_map=ef.owners() or {},
                  charged=ef.charged_keys(), used=ef.used_exemptions(), fresh=ef.watcher_fresh())
        q = snapshot.get("queue") or {}
        for row in [*(q.get("line") or []), *(q.get("next") or [])]:
            if row.get("hotkey") is None or row.get("registration_block") is None:
                continue
            row["fee"], row["coldkey"] = ef.status(row, **kw)
        snapshot.setdefault("queue", {})["eval_fee"] = {
            "gamma_per_batch": cfg["eval_fee_gamma"], "netuid": ef.NETUID, "dest_coldkey": ef.DEST_COLDKEY,
            "dest_hotkey": ef.DEST_HOTKEY, "credits_url": "https://affine.io/public/fees/credits.json"}
    except Exception as exc:  # the fee tags are visibility only; the seating gate is in the prep scripts
        print(f"eval_fee tag skipped: {type(exc).__name__}: {str(exc)[:200]}", flush=True)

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
    # Run 2 pre-launch (Jacob 2026-12-18 9:31am): while intake is closed, do not download or grade any
    # waiting batch (legacy Run 1 batches included); the published Run 2 queue is empty.
    from . import run2_queue_reset
    _r2_dir = Path(cache).parent if cache is not None else Path("/home/operator/sn120-liquid/state")
    if run2_queue_reset.intake_closed(_r2_dir):
        verdicts = {}
    else:
        verdicts = check_waiting(admission, view, now, read_run_verdicts(run_verdicts))
    valid = sum(verdict.valid for verdict in verdicts.values())
    snapshot = public_snapshot(
        head if head is not None else HeadPublish(),
        view, params, now, verdicts, checked_at, chain,
        waiting_for_seats=valid < params.n_min_start,
        irt_snapshot=irt_snapshot, last_round_note=last_round_note,
    )
    tag_fees(snapshot)
    # Run 2 queue reset (Jacob 2026-12-18 9:19am): hide Run 1 carryover rows from the public queue and the cache.
    from . import run2_queue_reset
    run2_queue_reset.apply_to_snapshot(snapshot, Path(cache).parent if cache is not None else Path("/home/operator/sn120-liquid/state"))
    if cache is not None:
        write_cache(cache, snapshot, preview_added=preview_added)
    mode = None
    if publish and publisher is not None:
        mode = publish_refresh(publisher, snapshot)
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
