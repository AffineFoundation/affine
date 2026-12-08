"""Public round-equivalent views of settled liquid seats.

The replayed production journal is the only source of seat facts. No outcome
reason, private object key, worker fact, active salt or unconfirmed candidate
crosses this boundary. Crown batches are read only from their already-public
content-checked path; this module never reads or promotes a private batch.
"""
from __future__ import annotations

from typing import Any, Mapping

from .. import layout
from ..canonical import canonical_json, is_sha256, sha256_hex
from ..errors import ConfigError, VerifyError
from ..publisher import mining_document, refuse_private
from ..state import State

SCHEMA = "sn120-liquid-seat-v1"
SETTLED = frozenset({"crowned", "loss", "invalid", "infrastructure"})
# A fixed schema, not a projection of arbitrary journal/outcome dictionaries.
SEAT_FIELDS = (
    "seat_id", "uid", "hotkey", "registration_block", "parent_head_version_id",
    "head_version_id", "n", "z", "opened_at", "settled_at", "crowned_at",
    "salt_revealed_at", "outcome", "round_seed", "salt", "batch_sha256",
)
CROWN_FIELDS = ("head_version_id", "crowned_at", "salt_revealed_at", "round_seed", "salt", "batch_sha256")


def _text(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise VerifyError(f"liquid public seat has no valid {field}")
    return value


def _integer(row: Mapping[str, Any], field: str) -> int:
    value = row.get(field)
    if type(value) is not int or value < 0:
        raise VerifyError(f"liquid public seat has no valid {field}")
    return value


def _number(row: Mapping[str, Any], field: str) -> int | float:
    value = row.get(field)
    if type(value) not in (int, float):
        raise VerifyError(f"liquid public seat has no valid {field}")
    return value


def _crown(state: State, seat: Mapping[str, Any]) -> tuple[Any, str]:
    seat_id = _text(seat, "seat_id")
    found = [king for king in state.kings if king.round_id == seat.get("king_round_id", seat_id)]
    if len(found) != 1:
        raise VerifyError("a crowned liquid seat needs exactly one canonical king")
    king = found[0]
    if (king.uid, king.hotkey, king.head_version_id) != (
            seat.get("uid"), seat.get("hotkey"), seat.get("head_version_id")):
        raise VerifyError("a liquid crown does not match its canonical king")
    folded = state.manifests.get(king.head_version_id)
    stacked = state.manifests.get(folded.head.parent_version_id) if folded is not None else None
    if folded is None or not folded.head.folded or stacked is None or not stacked.head.loras:
        raise VerifyError("a liquid crown lacks its canonical stacked/folded head lineage")
    ref = stacked.head.loras[-1]
    if ((ref.round_id, ref.miner_uid, ref.miner_hotkey, ref.batch_sha256) != (
            seat_id, seat.get("uid"), seat.get("hotkey"), seat.get("batch_sha256"))
            or folded.head.round_id != seat_id):
        raise VerifyError("a liquid crown's head lineage does not match its seat")
    return king, stacked.head.parent_version_id


def _revealed(state: State, parent_head: str) -> Mapping[str, Any] | None:
    rows = [row for row in state.liquid_salts if row.get("head_version_id") == parent_head]
    if not rows:
        return None
    if len(rows) != 1:
        raise VerifyError("a liquid head salt has more than one canonical revelation")
    salt = rows[0].get("salt")
    if not isinstance(salt, str) or len(salt) != 64:
        raise VerifyError("a revealed liquid salt is invalid")
    try:
        bytes.fromhex(salt)
    except ValueError:
        raise VerifyError("a revealed liquid salt is not hexadecimal") from None
    if salt != salt.lower() or parent_head == state.head.version_id:
        raise VerifyError("an active liquid salt cannot be public")
    return rows[0]


def seat_view(state: State, seat: Mapping[str, Any]) -> dict[str, Any] | None:
    """One exact-whitelist public record, or None while a seat is unsettled.

    Salts appear only after their canonical ``salt_revealed`` event. The
    round seed and batch digest then become reproducible public facts. A loss
    or infrastructure result never gains its batch digest through a later crown.
    """
    outcome = seat.get("status")
    if outcome in ("queued", "leased", "candidate", "confirming"):
        return None
    if outcome not in SETTLED:
        raise VerifyError("a liquid seat has an unknown outcome")
    seat_id = _text(seat, "seat_id")
    parent_head = _text(seat, "head_version_id")
    if not is_sha256(parent_head):
        raise VerifyError("a liquid seat has an invalid parent head")
    uid = _integer(seat, "uid")
    result: dict[str, Any] = {
        "seat_id": seat_id,
        "uid": uid,
        "hotkey": _text(seat, "hotkey"),
        "registration_block": _integer(seat, "registration_block"),
        "parent_head_version_id": parent_head,
        "head_version_id": None,
        "n": _integer(seat.get("outcome") or {}, "n"),
        "z": _number(seat.get("outcome") or {}, "z"),
        "opened_at": _integer(seat, "opened_at"),
        "settled_at": _integer(seat, "settled_at"),
        "crowned_at": None,
        "salt_revealed_at": None,
        "outcome": outcome,
        "round_seed": None,
        "salt": None,
        "batch_sha256": None,
    }
    revelation = _revealed(state, parent_head)
    if outcome == "crowned":
        king, parent_head = _crown(state, seat)
        result["parent_head_version_id"] = parent_head
        revelation = _revealed(state, parent_head)
        if revelation is None:
            raise VerifyError("a liquid crown cannot be public before its parent salt is revealed")
        seed = seat.get("round_seed")
        if not is_sha256(seed):
            raise VerifyError("a crowned liquid seat has an invalid round seed")
        result.update(head_version_id=king.head_version_id, crowned_at=king.applied_at,
                      salt_revealed_at=_integer(revelation, "revealed_at"), round_seed=seed,
                      salt=revelation["salt"], batch_sha256=_text(seat, "batch_sha256"))
        if not is_sha256(result["batch_sha256"]):
            raise VerifyError("a crowned liquid seat has an invalid batch digest")
    if set(result) != set(SEAT_FIELDS):
        raise VerifyError("a liquid public seat violates its field whitelist")
    return {"schema": SCHEMA, **result}


def seat_records(state: State, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Settled seats oldest first; ``limit`` retains the most recent records."""
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ConfigError("liquid public history limit must be a nonnegative integer")
    rows = [seat_view(state, seat) for seat in state.liquid_seats.values()]
    result = [row for row in rows if row is not None]
    result.sort(key=lambda row: (row["settled_at"], row["seat_id"]))
    return result[-limit:] if limit else [] if limit == 0 else result


def round_view(state: State, seat_id: str) -> dict[str, Any] | None:
    """A round-shaped metadata report, never the production outcome report.

    Unlike production ``round_report``, this report deliberately has no task
    draw, answers, gold, judge strings, per-task outcomes or training details.
    Its round ID remains the seat ID; the canonical king's payout round ID is
    deliberately separate from artifact and head lineage.
    """
    seat = state.liquid_seats.get(seat_id)
    if seat is None:
        return None
    row = seat_view(state, seat)
    if row is None:
        return None
    view = {
        "schema": SCHEMA,
        "round_id": row["seat_id"],
        "head_version_id": row["parent_head_version_id"],
        "new_head_version_id": row["head_version_id"],
        "round_seed": row["round_seed"],
        "n_tasks": row["n"],
        "opened_at": row["opened_at"],
        "closed_at": row["settled_at"],
        "outcome": "applied" if row["outcome"] == "crowned" else row["outcome"],
        "seats": 1,
        "entries": [{field: row[field] for field in SEAT_FIELDS}],
    }
    refuse_private(view, "liquid-round")
    return view


def round_report(state: State, seat_id: str) -> bytes | None:
    """Canonical bytes of :func:`round_view`, with no private batch read."""
    report = round_view(state, seat_id)
    return None if report is None else canonical_json(report)


def winner_batch(state: State, store: Any, seat_id: str) -> tuple[str, bytes] | None:
    """Read only an already-public, hash-verified crowned winner batch."""
    seat = state.liquid_seats.get(seat_id)
    row = None if seat is None else seat_view(state, seat)
    if row is None:
        return None
    if row["outcome"] != "crowned":
        raise VerifyError("only a crowned liquid seat has a public batch")
    key = layout.winner_batch(seat_id)
    try:
        raw = store.get(key)
    except KeyError:
        raise VerifyError("the crowned liquid batch is not public") from None
    if sha256_hex(raw) != row["batch_sha256"]:
        raise VerifyError("the crowned liquid public batch does not match its sha256")
    return key, raw


def extend_snapshot(snapshot: Mapping[str, Any], state: State) -> dict[str, Any]:
    """Add settled liquid records to a production ``public.snapshot`` result.

    The caller creates the base with the normal production helper. This keeps
    the existing publisher, winner-stats transport and mining.json contract.
    """
    if not isinstance(snapshot, Mapping):
        raise ConfigError("a liquid public snapshot needs the production snapshot")
    if "liquid_seats" in snapshot:
        raise ConfigError("a production snapshot already has liquid_seats")
    result = dict(snapshot)
    result["liquid_seats"] = seat_records(state)
    refuse_private(result["liquid_seats"], "liquid_seats")
    return result


def public_snapshot(state: State, params: Any, now: int, **kwargs: Any) -> dict[str, Any]:
    """Use production ``public.snapshot`` and add only the liquid whitelist."""
    from ..public import snapshot

    return extend_snapshot(snapshot(state, params, now, **kwargs), state)


def mining_json(snapshot: Mapping[str, Any], public_url: str = "", links_url: str = "") -> bytes:
    """Render with production's unchanged mining.json document helper."""
    return canonical_json(mining_document(snapshot, public_url, links_url))


__all__ = [
    "SCHEMA", "SEAT_FIELDS", "seat_view", "seat_records",
    "round_view", "round_report", "winner_batch", "extend_snapshot",
    "public_snapshot", "mining_json",
]

