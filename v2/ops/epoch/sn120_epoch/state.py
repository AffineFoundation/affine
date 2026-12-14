"""Per-epoch state files, events and guarded transitions (schema sn120-epoch-v1)."""
from __future__ import annotations

import copy
import re
from pathlib import Path

from .util import append_jsonl, atomic_write_json, file_lock, read_json, read_jsonl, utcnow

SCHEMA = "sn120-epoch-v1"
ACTIVE = ("open", "running", "scoring")
TRANSITIONS = {
    "draft": {"open", "aborted"},
    "open": {"running", "scoring", "aborted"},
    "running": {"scoring", "aborted"},
    "scoring": {"closed", "aborted"},
    "closed": set(),
    "aborted": set(),
}
ENTRY_TRANSITIONS = {
    "waiting": {"running", "done", "infra", "invalid", "interrupted"},
    "running": {"done", "infra", "invalid", "interrupted", "waiting"},
    "infra": {"infra_final"},
    "done": set(), "invalid": set(), "interrupted": set(), "infra_final": set(),
}
ENTRY_TERMINAL = frozenset({"done", "infra", "invalid", "interrupted", "infra_final"})


class EpochStateError(RuntimeError):
    pass


def epochs_dir(root: Path | str) -> Path:
    return Path(root) / "state" / "epochs"


def state_path(root, epoch_id: int) -> Path:
    return epochs_dir(root) / f"epoch-{epoch_id:04d}.json"


def events_path(root, epoch_id: int) -> Path:
    return epochs_dir(root) / f"epoch-{epoch_id:04d}.events.jsonl"


def seed_path(root, epoch_id: int) -> Path:
    """Private (0600) until close; the public state carries only seed_commit."""
    return epochs_dir(root) / f"epoch-{epoch_id:04d}.seed"


def ledger_path(root) -> Path:
    return epochs_dir(root) / "credits.jsonl"


def lock(root):
    return file_lock(epochs_dir(root) / ".lock")


def new_state(epoch_id: int, *, head_version_id: str, king: dict, draw: dict, king_bank: dict,
              config: dict, now: str | None = None) -> dict:
    return {
        "schema": SCHEMA, "epoch_id": epoch_id, "status": "draft",
        "created_at": now or utcnow(), "opened_at": None, "closed_at": None,
        "head_version_id": head_version_id, "king": king, "draw": draw, "king_bank": king_bank,
        "config": config, "cohort": [], "overflow": [], "exclusions": [], "carry": [], "result": None,
    }


def save(root, state: dict) -> None:
    if state.get("schema") != SCHEMA:
        raise EpochStateError("refusing to write a state without schema sn120-epoch-v1")
    atomic_write_json(state_path(root, state["epoch_id"]), state)


def load(root, epoch_id: int) -> dict:
    state = read_json(state_path(root, epoch_id))
    if state is None:
        raise EpochStateError(f"epoch {epoch_id} has no state file")
    return state


def epoch_ids(root) -> list[int]:
    ids = []
    for path in epochs_dir(root).glob("epoch-*.json"):
        match = re.fullmatch(r"epoch-(\d{4})\.json", path.name)
        if match:
            ids.append(int(match.group(1)))
    return sorted(ids)


def latest(root) -> dict | None:
    ids = epoch_ids(root)
    return load(root, ids[-1]) if ids else None


def active(root) -> dict | None:
    state = latest(root)
    return state if state and state["status"] in ACTIVE else None


def transition(state: dict, new: str, now: str | None = None) -> dict:
    old = state["status"]
    if new not in TRANSITIONS.get(old, set()):
        raise EpochStateError(f"illegal epoch transition {old} -> {new}")
    out = copy.deepcopy(state)
    out["status"] = new
    if new == "open":
        out["opened_at"] = now or utcnow()
    if new in ("closed", "aborted"):
        out["closed_at"] = now or utcnow()
    return out


def entry(state: dict, seat: str) -> dict:
    for item in state["cohort"]:
        if item["seat"] == seat:
            return item
    raise EpochStateError(f"seat {seat} is not in epoch {state['epoch_id']}")


def set_entry_status(state: dict, seat: str, new: str, **fields) -> dict:
    out = copy.deepcopy(state)
    item = entry(out, seat)
    if new not in ENTRY_TRANSITIONS[item["status"]]:
        raise EpochStateError(f"illegal entry transition {item['status']} -> {new} for {seat}")
    item["status"] = new
    item.update(fields)
    return out


def all_terminal(state: dict) -> bool:
    return all(item["status"] in ENTRY_TERMINAL for item in state["cohort"])


def event(root, epoch_id: int, kind: str, **data) -> None:
    append_jsonl(events_path(root, epoch_id), {"at": utcnow(), "epoch": epoch_id, "kind": kind, **data})


def steps_done(root, epoch_id: int) -> set[str]:
    return {row["step"] for row in read_jsonl(events_path(root, epoch_id)) if row.get("kind") == "step"}
