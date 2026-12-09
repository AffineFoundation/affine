"""The controller's state, rebuilt from the journal.

``replay`` folds journal records into one ``State``. Nothing else changes a
``State``. So a restarted controller, the weights writer, the website and
the benchmark service all see the same head, queue and kings.

Every record kind has one handler below. A record that does not fit the
state (for example a second open round) raises ``JournalCorrupt``: the
controller refuses to run on a journal it does not understand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from . import layout
from .canonical import Record, sha256_hex
from .errors import JournalCorrupt, V2Error
from .journal import LEADER, JournalRecord, pull, read_journal
from .params import GenesisSpec, Params
from .seams import ObjectStore
from .types import Carried, Confirmation, Entry, EntryDecision, HeadManifest, HeadVersion, King, ParentEval, PendingKing, QueueEntry, Registration, RoundDecision, V1Import

RegKey = tuple[int, int]
HISTORY = 200  # closed rounds kept in memory for the public snapshot
DAY = 86400

# Journal record kinds.
GENESIS = "genesis"
PARAMS_SET = "params_set"
V1_IMPORTED = "v1_imported"
REGISTRATIONS_SYNCED = "registrations_synced"
SEATS_DEMOTED = "seats_demoted"
SEAT_RELEASED = "seat_released"
SEATS_FRONTED = "seats_fronted"
SEATS_RESTORED = "seats_restored"  # seats at the back with a valid file at a round open return to normal
SEATS_DROPPED = "seats_dropped"  # definitive no-file/not-valid evidence at a seat's turn
SEATS_REQUEUED = "seats_requeued"  # operator: put dropped seats back in registration order and clear their requeue ban
ROUND_OPENED = "round_opened"
LEASE_FAILED = "lease_failed"
ROUND_SETTLED = "round_settled"
APPLY_DEFERRED = "apply_deferred"
HEAD_APPLIED = "head_applied"
CONFIRMATION_RESOLVED = "confirmation_resolved"
HEAD_FOLDED = "head_folded"
CROWN_DEFERRED = "crown_deferred"  # merge_after_confirm: a crown awaits its re-test; the head does not move
ROUND_CLOSED = "round_closed"
HEAD_REVERTED = "head_reverted"  # operator: an earlier folded head is the head again; history is kept
# SPRT running score (Params.sprt_alpha, ``sn120_v2.sprt``). One ``sprt_settled`` record per close of an SPRT round
# holds every tracked entry's outcome and so the carried set after the round; ``sprt_dropped`` drops carried entries at
# an open (pinned copy missing or changed, or over a lowered carry cap). Only a crowned entry is ever applied and paid.
SPRT_SETTLED = "sprt_settled"
SPRT_DROPPED = "sprt_dropped"
CROWN_REARMED = "crown_rearmed"  # operator: a deferred crown whose confirmation had no decision awaits the next round again
SEAT_OPENED = "seat_opened"
SEAT_LEASED = "seat_leased"
SEAT_HEARTBEAT = "seat_heartbeat"
SEAT_REQUEUED = "seat_requeued"
SEAT_SETTLED = "seat_settled"
CONFIRMATION_OPENED = "confirmation_opened"
CONFIRMATION_REQUEUED = "confirmation_requeued"
SALT_REVEALED = "salt_revealed"
ACCOUNTING_ROUND_CLOSED = "accounting_round_closed"  # not accepted: liquid never creates judged-null rounds

REARM_MAX = 2  # re-arms of one deferred crown, in total

# How a round ended.
APPLIED = "applied"  # a winner was applied to the head; under merge_after_confirm, crowned as the deferred pending
NULL = "null"  # scored, and M stays
NO_DECISION = "no_decision"  # our infrastructure failed: nobody is charged
ABANDONED = "abandoned"  # a winner was named but its files could not be verified: nobody is charged


@dataclass(frozen=True)
class Lease(Record):
    """One box's part of a round."""

    lease_id: str
    box_id: str
    issued_at: int
    expires_at: int
    ticket_digest: str
    entries: tuple[Entry, ...]
    status: str = "open"  # open, done (result accepted) or failed (expired or box failure)
    result_digest: str = ""


@dataclass(frozen=True)
class RoundRecord(Record):
    """A round as the journal knows it."""

    round_id: str
    head_version_id: str
    params_hash: str
    recipe_id: str
    round_seed: str
    snapshot_id: str
    n_tasks: int
    opened_at: int
    leases: tuple[Lease, ...]
    skipped: tuple[tuple[int, int], ...] = ()
    decision: RoundDecision | None = None
    applied: bool = False  # the winner is on the head (merge_after_confirm: the winner is the deferred pending crown)
    apply_attempts: int = 0
    outcome: str = ""  # empty while the round is open
    closed_at: int = 0
    LEFT_OUT_AT_DEFAULT = ("rotation", "duplicate_decisions", "duplicate_clusters", "first_seen", "parent", "confirmation", "excluded_training_prompts",
                           "anchor_ids", "anchor_p", "sprt", "carried", "sprt_dropped", "sprt_settled",
                           "sprt_mixture_tau")
    OMIT_EMPTY_FACTORY_DEFAULTS = ("first_seen",)
    rotation: dict[str, Any] | None = None
    # Stage-A evidence and charged seats are fixed at open. This snapshot also drives stage-B priority at settlement.
    duplicate_decisions: tuple[EntryDecision, ...] = ()
    duplicate_clusters: tuple[dict[str, Any], ...] = ()
    first_seen: dict[str, int] = field(default_factory=dict)
    parent: ParentEval | None = None  # pinned at open; exactly the previous pending crown, when confirmation is enabled
    confirmation: Confirmation | None = None  # one settlement, journaled before this round's new winner is applied
    excluded_training_prompts: int = 0
    # The round's anchors and their measured head record pass rates at open (``Draw.anchor_ids``); empty when off.
    # ``n_tasks`` counts the gate draw only.
    anchor_ids: tuple[str, ...] = ()
    anchor_p: tuple[float, ...] = ()
    # SPRT running score: on for this round; the carried entries seated first (as they stood at open); the public rows
    # of carried entries dropped at an open since the last round; and the round's settlement (None until the close).
    sprt: bool = False
    carried: tuple[Carried, ...] = ()
    sprt_dropped: tuple[dict[str, Any], ...] = ()
    sprt_settled: tuple[dict[str, Any], ...] | None = None
    # The is-better test (Params.sprt_test mixture): its tau, pinned at open; None for the Wald test (left out).
    sprt_mixture_tau: float | None = None

    def lease(self, lease_id: str) -> Lease:
        return next(lease for lease in self.leases if lease.lease_id == lease_id)


@dataclass
class State:
    genesis: GenesisSpec | None = None
    params: Params | None = None  # the pinned parameters; every process reads them from here, not from a file
    heads: list[HeadVersion] = field(default_factory=list)  # every head, oldest first
    manifest: HeadManifest | None = None  # file maps of the current head; the store's pointer follows it
    manifests: dict[str, HeadManifest] = field(default_factory=dict)  # file maps of every head, by version id
    queue: dict[RegKey, QueueEntry] = field(default_factory=dict)  # seats that have not had their turn
    served_regs: set[RegKey] = field(default_factory=set)
    served_hotkeys: set[str] = field(default_factory=set)
    queue_cleanup_done: bool = False
    queue_dropped: list[dict[str, Any]] = field(default_factory=list)  # public drop history, newest last; capped at 500
    kings: list[King] = field(default_factory=list)  # confirmed payout winners, oldest first; pending crowns are never here
    pending_king: PendingKing | None = None  # one installed crown awaiting the next round's fresh paired comparison
    # Judged-null round ids, oldest first. Unlike rounds, this payout history is never trimmed by HISTORY.
    null_rounds: list[str] = field(default_factory=list)
    round: RoundRecord | None = None  # the open round
    rounds: list[RoundRecord] = field(default_factory=list)  # closed rounds, oldest first
    round_seq: int = 0
    turn_times: list[int] = field(default_factory=list)  # when each charged entry was served, last day only
    snapshot_id: str = ""
    rotation_state_sha: str = ""  # content id of the last committed rotation artifact
    failed_leases: int = 0  # lease failures in a row
    last_failure_at: int = 0
    demote_on_arrival: set[RegKey] = field(default_factory=set)  # flags carried over from v1
    front_on_arrival: set[RegKey] = field(default_factory=set)
    leader: str = ""
    last_seq: int = -1
    # Operator head reverts, oldest first: {"at", "from_version_id", "to_version_id", "reason", "reverted_version_ids"}.
    # The reverted-away heads leave ``heads`` (the head is the target again) and are kept in ``reverted_heads``.
    reverts: list[dict[str, Any]] = field(default_factory=list)
    reverted_heads: list[HeadVersion] = field(default_factory=list)
    # Deferred crowns put back after a no_decision confirmation, oldest first:
    # {"at", "confirmation_round_id", "crown_round_id", "new_version_id", "reason"}. Nothing else changes.
    rearmed: list[dict[str, Any]] = field(default_factory=list)
    # SPRT running score: the carried entries in seat order (highest score first), and public rows of carried entries
    # dropped at an open that no round record has shown yet. Both empty while the mode is off.
    carried: list[Carried] = field(default_factory=list)
    sprt_pending_drops: list[dict[str, Any]] = field(default_factory=list)
    # The is-better statistics (I, Y) of every carried entry, by (registration key, first round id), derived in replay
    # from each settlement: the row's sum_w/sum_wd when it has them, otherwise backfilled from the entry's own round
    # (its paired delta and se in the round's decision, clipped exactly as its step was). Never written anywhere.
    sprt_evidence: dict[tuple[RegKey, str], tuple[float, float]] = field(default_factory=dict)
    # Liquid seats are durable public metadata, never private batch bytes or an active salt.
    liquid_seats: dict[str, dict[str, Any]] = field(default_factory=dict)
    liquid_confirmation: dict[str, Any] | None = None
    liquid_confirmations: list[dict[str, Any]] = field(default_factory=list)
    liquid_salts: list[dict[str, Any]] = field(default_factory=list)
    liquid_last_settlement_at: int = 0
    liquid_pool_epochs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def head(self) -> HeadVersion:
        if not self.heads:
            raise V2Error("the journal has no genesis yet")
        return self.heads[-1]

    def turns_last_day(self, now: int) -> int:
        return sum(1 for at in self.turn_times if at > now - DAY)


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise JournalCorrupt(message)


def _keys(pairs: Iterable[Iterable[int]]) -> list[RegKey]:
    return [(int(uid), int(block)) for uid, block in pairs]


def _edit(state: State, key: RegKey, **changes: Any) -> None:
    if key in state.queue:
        state.queue[key] = replace(state.queue[key], **changes)


def _new_head(state: State, data: dict) -> HeadVersion:
    state.manifest = HeadManifest.from_dict(data["manifest"])
    state.heads.append(state.manifest.head)
    state.manifests[state.manifest.head.version_id] = state.manifest
    return state.manifest.head


def _genesis(state: State, data: dict, at: int) -> None:
    _need(not state.heads, "a second genesis record")
    state.genesis = GenesisSpec.from_dict(data["genesis"])
    head = _new_head(state, data)
    _need(head.parent_version_id is None and head.base_hash == state.genesis.base_hash, "genesis head does not match its spec")


def _params_set(state: State, data: dict, at: int) -> None:
    _need(state.round is None or state.round.decision is not None, "the parameters changed while a round was running")
    old = state.params
    was_on = old is not None and old.sprt
    state.params = Params.from_dict(data["params"])
    if state.params.queue_drop_at_turn != (old is not None and old.queue_drop_at_turn):
        _need(state.round is None, "the queue drop mode is turned on or off between rounds only")
        _need(state.pending_king is None, "the queue drop mode cannot change while a crown is pending")
    if state.params.sprt != was_on:
        _need(state.round is None, "the SPRT mode is turned on or off between rounds only")
        _need(not state.params.sprt or state.pending_king is None, "the SPRT mode was turned on while a crown is pending")
        # Turning it off ends every carried entry, unpaid; turning it on starts with none.
        state.carried, state.sprt_pending_drops, state.sprt_evidence = [], [], {}
    elif state.params.sprt_decision_changed(old):
        _need(state.round is None, "the SPRT test, tau, alpha, beta or round limit change between rounds only")
        _need(state.pending_king is None, "the SPRT test, tau, alpha, beta or round limit changed while a crown is pending")
        if (old.sprt_test, old.sprt_tau) != (state.params.sprt_test, state.params.sprt_tau):
            _switch_test(state)


def _switch_test(state: State) -> None:
    """The SPRT test (or its tau) changed between rounds: carried entries keep all their evidence. Under the is-better
    test each one holds its (I, Y), backfilled for a record written before they were kept; the seat order follows the
    new score (S, or M+)."""
    from . import sprt

    cfg = state.params.sprt_config()
    if cfg.mixture:
        state.carried = [c if c.sum_w is not None else c.with_track(sprt_track(state, c)) for c in state.carried]
    order = sorted(range(len(state.carried)), key=lambda i: sprt.rank(state.carried[i].track, state.carried[i].first_round_id, i,
                                                                    cfg if cfg.mixture else None))
    state.carried = [state.carried[i] for i in order]


def sprt_track(state: State, carried: Carried):  # -> sprt.Track
    """A carried entry's running evidence with I and Y: its own (a record written since they are kept) or the replay's
    backfill from its rounds since its last restart."""
    track = carried.track
    if track.sum_w is not None:
        return track
    found = state.sprt_evidence.get((carried.reg.key, carried.first_round_id))
    _need(found is not None, "a carried entry has no is-better evidence in the replay")
    return replace(track, sum_w=found[0], sum_wd=found[1])


def _v1_imported(state: State, data: dict, at: int) -> None:
    v1 = V1Import.from_dict(data["v1"])
    _need(not state.kings and not state.rounds and state.round is None, "v1 state can only be imported before the first round")
    state.kings.extend(v1.kings)
    state.served_regs.update(_keys(v1.served_regs))
    state.served_hotkeys.update(v1.served_hotkeys)
    state.demote_on_arrival.update(_keys(v1.demoted))
    state.front_on_arrival.update(_keys(v1.front))


def _registrations_synced(state: State, data: dict, at: int) -> None:
    for key in _keys(data["removed"]):
        state.queue.pop(key, None)
    for raw in data["rehotkeyed"]:
        reg = Registration.from_dict(raw)
        _edit(state, reg.key, reg=reg)
    for raw in data["added"]:
        reg = Registration.from_dict(raw)
        _need(reg.key not in state.served_regs and reg.key not in state.queue, f"registration {reg.key} is already known")
        state.queue[reg.key] = QueueEntry(reg, front=reg.key in state.front_on_arrival, demoted=reg.key in state.demote_on_arrival)


def _seats_demoted(state: State, data: dict, at: int) -> None:
    for key in _keys(data["keys"]):
        _edit(state, key, demoted=True)


def _seat_released(state: State, data: dict, at: int) -> None:
    (key,) = _keys([data["key"]])
    _edit(state, key, held=False, infra_attempts=0)


def _seats_fronted(state: State, data: dict, at: int) -> None:
    """An operator sent waiting seats to the front: a turn of theirs outside v2 was not charged. Nothing is charged or counted."""
    _need(state.round is None, "seats went to the front while a round was open")
    for key in _keys(data["keys"]):
        _need(key in state.queue, f"a seat that went to the front is not in the queue: {key}")
        _edit(state, key, front=True, demoted=False)
        state.front_on_arrival.add(key)  # as for the front seats of the import: a seat that leaves and comes back keeps the flag
        state.demote_on_arrival.discard(key)


def _seats_restored(state: State, data: dict, at: int) -> None:
    """Seats at the back had a valid file at a round open: they return to the normal zone. Front seats are never named."""
    _need(state.round is None, "seats were restored while a round was open")
    for key in _keys(data["keys"]):
        _need(key in state.queue, f"a restored seat is not in the queue: {key}")
        _need(not state.queue[key].front, f"a restored seat is at the front: {key}")
        _edit(state, key, demoted=False)
        state.demote_on_arrival.discard(key)


def _seats_dropped(state: State, data: dict, at: int) -> None:
    """Definitively invalid seats are served, not charged and not counted as turns; they never enter again."""
    _need(state.round is None and state.params is not None and state.params.queue_drop_at_turn, "queue seats are dropped at an open only")
    keys = _keys(data["keys"])
    reasons, carried = data["reasons"], {c.reg.key for c in state.carried}
    _need(set(reasons) == {f"{uid},{block}" for uid, block in keys}, "drop reasons do not name exactly the dropped seats")
    for key in keys:
        _need(key in state.queue, f"a dropped seat is not in the queue: {key}")
        _need(not state.queue[key].leased, f"a leased seat was dropped: {key}")
        _need(key not in carried, f"a carried entry's seat was dropped: {key}")
        seat = state.queue.pop(key)
        state.served_regs.add(key)
        state.served_hotkeys.add(seat.reg.hotkey)
        state.demote_on_arrival.discard(key)
        state.front_on_arrival.discard(key)
        state.queue_dropped.append({"uid": seat.reg.uid, "hotkey": seat.reg.hotkey, "registration_block": key[1],
                                    "round_id": data["round_id"], "reason": reasons[f"{key[0]},{key[1]}"],
                                    "cleanup": bool(data["cleanup"]), "at": at})
    state.queue_dropped = state.queue_dropped[-500:]
    state.queue_cleanup_done = state.queue_cleanup_done or bool(data["cleanup"])


def _seats_requeued(state: State, data: dict, at: int) -> None:
    """Operator put dropped seats back in the queue, in registration order, and cleared their requeue ban."""
    del at
    _need(state.round is None, "seats were requeued while a round was open")
    _need(str(data.get("reason") or "").strip(), "a requeue has no reason")
    raw_seats = data["seats"]
    _need(isinstance(raw_seats, list) and raw_seats, "a requeue names no seats")
    regs = [Registration.from_dict(raw) for raw in raw_seats]
    seen: set[RegKey] = set()
    for reg in regs:
        key = reg.key
        _need(key not in seen, f"a requeued seat is named twice: {key}")
        seen.add(key)
        _need(key in state.served_regs, f"a requeued seat was not served: {key}")
        _need(key not in state.queue, f"a requeued seat is already in the queue: {key}")
        dropped = [row for row in state.queue_dropped if row.get("uid") == reg.uid and row.get("registration_block") == key[1]]
        _need(bool(dropped), f"a requeued seat has no drop history: {key}")
        _need(all(row.get("hotkey") == reg.hotkey for row in dropped), f"a requeued seat does not match its drop history: {key}")
        state.served_regs.discard(key)
        state.served_hotkeys.discard(reg.hotkey)
        state.queue[key] = QueueEntry(reg, front=False, demoted=False)
        state.demote_on_arrival.discard(key)
        state.front_on_arrival.discard(key)
    drop_keys = {(reg.uid, reg.registration_block) for reg in regs}
    state.queue_dropped = [row for row in state.queue_dropped if (row.get("uid"), row.get("registration_block")) not in drop_keys]


def _round_opened(state: State, data: dict, at: int) -> None:
    record = RoundRecord.from_dict(data["round"])
    _need(state.round is None, "a round opened while another round is open")
    _need(record.head_version_id == state.head.version_id, "a round opened against a head that is not current")
    carried = _check_carried(state, record)
    for lease in record.leases:
        for entry in lease.entries:
            if entry.reg.key in carried:
                # A carried entry's registration was served in its first round; a carried seat is not a second turn.
                _need(carried.pop(entry.reg.key) == (entry.reg, entry.batch), "a carried seat is not its entry's pinned batch")
                continue
            _need(entry.reg.key in state.queue and not state.queue[entry.reg.key].leased, "a round took a seat that is not waiting")
            _edit(state, entry.reg.key, leased=True)
    for entry in record.duplicate_decisions:
        _need((entry.uid, entry.registration_block) in state.queue, "a duplicate seat was not waiting at round open")
    _need(not carried or not record.leases, "a carried entry has no seat in the round")
    state.sprt_pending_drops = [] if record.sprt else state.sprt_pending_drops
    state.round, state.round_seq = record, state.round_seq + 1
    if record.parent is not None:
        _need(state.pending_king is not None and record.parent.pending == state.pending_king,
              "a confirming round's parent does not match the one pending king")
        pending = record.parent.pending
        if pending.deferred:
            # The deferred crown's candidate is scored against this round's own head, which is still its parent.
            _need(pending.parent_version_id == record.head_version_id, "a deferred crown is re-tested on the confirming round's own head")
            _need(record.parent.manifest is None or record.parent.manifest == pending.candidate,
                  "a confirming round pinned another candidate manifest")
        elif record.parent.manifest is not None:
            _need(record.parent.manifest.head.version_id == pending.parent_version_id,
                  "a confirming round pinned another parent manifest")
    if record.rotation is not None:
        _need(bool(record.rotation.get("state_sha")) and record.rotation.get("active_sha"), "rotated round lacks pool artifact ids")
        state.rotation_state_sha = record.rotation["state_sha"]


def _check_carried(state: State, record: RoundRecord) -> dict[RegKey, tuple[Registration, Any]]:
    """SPRT: an SPRT round seats every carried entry, as the state holds them, first. Returns them by registration key."""
    if not record.sprt:
        _need(not record.carried and not record.sprt_dropped and record.sprt_settled is None and record.sprt_mixture_tau is None,
              "only an SPRT round carries entries")
        _need(not state.carried, "carried entries wait while the SPRT mode is on only")
        return {}
    params = state.params
    _need(params is not None and params.sprt, "an SPRT round needs the SPRT mode")
    _need(list(record.carried) == state.carried, "an SPRT round seats exactly the carried entries, in their order")
    _need(len(record.carried) <= params.sprt_carry_cap, "more carried entries than sprt_carry_cap were seated")
    _need(list(record.sprt_dropped) == state.sprt_pending_drops, "an SPRT round shows exactly the drops since the last round")
    _need(record.sprt_settled is None, "a round opens unsettled")
    _need(record.sprt_mixture_tau == (params.sprt_tau if params.sprt_mixture else None),
          "an SPRT round pins the is-better tau exactly when that test is on")
    seats = sorted((entry.queue_pos, entry.reg.key) for lease in record.leases for entry in lease.entries)
    _need([key for _, key in seats[:len(record.carried)]] == [c.reg.key for c in record.carried],
          "carried entries take the first seats, in their order")
    return {c.reg.key: (c.reg, c.batch) for c in record.carried}


def _sprt_dropped(state: State, data: dict, at: int) -> None:
    """SPRT: carried entries dropped at an open (pinned copy missing or changed, over the carry cap). Unpaid."""
    _need(state.round is None and state.params is not None and state.params.sprt, "carried entries are dropped at an open only")
    rows = [dict(row) for row in data["rows"]]
    _need(bool(rows), "a drop names no carried entry")
    for row in rows:
        found = [c for c in state.carried if (c.reg.uid, c.reg.registration_block, c.hotkey) == (row["uid"], row["registration_block"], row["hotkey"])]
        _need(len(found) == 1 and row["status"] == "dropped" and bool(row["reason"]), "a dropped entry is carried, with a reason")
        state.carried.remove(found[0])
        state.sprt_evidence.pop((found[0].reg.key, found[0].first_round_id), None)
        state.sprt_pending_drops.append(carried_public(state, found[0]) | {"at_round_id": data["round_id"], "reason": row["reason"]})


def carried_public(state: State, carried: Carried) -> dict[str, Any]:
    """A carried entry's public facts under the current test: its score is S (Wald) or M+ (is-better)."""
    params = state.params
    if params is not None and params.sprt_mixture:
        return carried.with_track(sprt_track(state, carried)).public(params.sprt_tau)
    return carried.public()


def _settled_core(row: dict) -> dict:
    """The decided part of a settlement row; the is-better fields only when the row has them."""
    from . import sprt

    return ({key: row[key] for key in ("queue_pos", "status", "reason", *sprt.TRACK_FIELDS)}
            | {key: row[key] for key in sprt.EVIDENCE_FIELDS if key in row})


def _sprt_settled(state: State, data: dict, at: int) -> None:
    """SPRT: one record per close. Every tracked entry's outcome, checked against the decision (or recomputed when the
    round had no usable decision), and the carried set after the round. The crowned entry is the round's winner."""
    from . import sprt

    record = _open_round(state, data)
    _need(record.sprt and record.sprt_settled is None, "an SPRT round settles once")
    params = state.params
    cfg = params.sprt_config()
    seats = {entry.queue_pos: entry for lease in record.leases for entry in lease.entries}
    carried = {c.reg.key: c for c in record.carried}
    positions = {entry.reg.key: pos for pos, entry in seats.items()}
    rows = [dict(row) for row in data["rows"]]
    core = [_settled_core(row) for row in rows]
    if data["infra"]:
        expected = [sprt.outcome_row(o) for o in sprt.no_decision(
            [(positions[c.reg.key], c.first_round_id, sprt_track(state, c)) for c in record.carried], data["reason"], cfg)]
        if len(expected) == len(core):  # a row written before the is-better fields were kept is checked without them
            expected = [{key: value for key, value in want.items() if key not in sprt.EVIDENCE_FIELDS or key in got}
                        for want, got in zip(expected, core)]
    else:
        _need(record.decision is not None, "a decided SPRT settlement needs the round's decision")
        expected = [dict(row) for row in record.decision.sprt]
        winner = record.decision.winner_queue_pos
        _need([row["queue_pos"] for row in expected if row["status"] == sprt.CROWNED] == ([] if winner is None else [winner]),
              "the crowned entry is exactly the round's winner")
    _need(core == expected, "an SPRT settlement does not follow from the round")
    scores = {entry.queue_pos: entry.score for entry in record.decision.entries} if record.decision is not None and not data["infra"] else {}
    evidence: dict[tuple[RegKey, str], tuple[float, float]] = {}
    alive = []
    for row in rows:
        _need(row["status"] in sprt.STATUSES, f"unknown SPRT status {row['status']!r}")
        seat = seats[row["queue_pos"]]
        before = carried.get(seat.reg.key)
        _need((row["uid"], row["hotkey"], row["registration_block"], row["batch_sha256"]) ==
              (seat.reg.uid, seat.reg.hotkey, seat.reg.registration_block, seat.batch.batch_sha256),
              "an SPRT row names another seat")
        _need(row["first_round_id"] == (before.first_round_id if before else record.round_id), "an SPRT row names another first round")
        if row["status"] in sprt.ALIVE:
            _need(row["uri"] == (before.batch.uri if before else _carried_uri(record.round_id, seat.reg.hotkey)),
                  "a carried entry keeps its private pinned copy")
            alive.append(Carried(seat.reg, replace(seat.batch, uri=row["uri"]), row["first_round_id"]).with_track(sprt.row_track(row)))
            evidence[(seat.reg.key, row["first_round_id"])] = _evidence(state, cfg, row, before, scores.get(row["queue_pos"]))
    _need(len(alive) <= cfg.carry_cap, "more entries carried than sprt_carry_cap")
    state.sprt_evidence = evidence
    alive.sort(key=lambda c: sprt.rank(sprt_track(state, c), c.first_round_id, positions[c.reg.key], cfg if cfg.mixture else None))
    state.carried = alive
    state.round = replace(record, sprt_settled=tuple(rows))


def _evidence(state: State, cfg, row: dict, before: Carried | None, score: Any) -> tuple[float, float]:
    """(I, Y) of an entry alive after a settlement. A row that has sum_w/sum_wd gives them. A row written before they
    were kept is backfilled: a restart is (0, 0); a round that scored the entry adds its clipped step, from the paired
    delta and se of the round's decision (or, without one, from the increments of sum_delta and sum_var); a round that
    did not score it (no decision) keeps them."""
    from . import sprt

    if row.get("sum_w") is not None and row.get("sum_wd") is not None:
        return float(row["sum_w"]), float(row["sum_wd"])
    if row["status"] == sprt.RESTARTED:
        return 0.0, 0.0
    prior = sprt_track(state, before) if before is not None else sprt.Track()
    if row["rounds"] == prior.rounds:
        return prior.sum_w, prior.sum_wd
    _need(row["rounds"] == prior.rounds + 1, "an SPRT row adds more than one round")
    if score is not None and score.se > 0:
        d, se = score.delta, score.se
    else:
        d, var = row["sum_delta"] - prior.sum_delta, row["sum_var"] - prior.sum_var
        _need(var > 0, "an SPRT row's round has no positive se")
        se = math.sqrt(var)
    w, wd = sprt.evidence_step(d, se, cfg)
    return prior.sum_w + w, prior.sum_wd + wd


def _carried_uri(round_id: str, hotkey: str) -> str:
    from .layout import carried_batch

    return carried_batch(round_id, hotkey)


def _open_round(state: State, data: dict) -> RoundRecord:
    _need(state.round is not None and state.round.round_id == data["round_id"], "a record names a round that is not open")
    return state.round


def _lease_failed(state: State, data: dict, at: int) -> None:
    record = _open_round(state, data)
    lease = record.lease(data["lease_id"])
    _need(lease.status == "open", "a lease failed twice or after its result")
    for entry in lease.entries:
        _edit(state, entry.reg.key, leased=False, front=True)
    leases = tuple(replace(l, status="failed") if l.lease_id == lease.lease_id else l for l in record.leases)
    state.round = replace(record, leases=leases)
    state.failed_leases, state.last_failure_at = state.failed_leases + 1, at


def _round_settled(state: State, data: dict, at: int) -> None:
    record = _open_round(state, data)
    _need(record.decision is None, "a round settled twice")
    digests = data["results"]
    leases = tuple(
        replace(l, status="done", result_digest=digests[l.lease_id]) if l.lease_id in digests else l for l in record.leases
    )
    _need(all(l.status != "open" for l in leases), "a round settled while a lease is still open")
    state.round = replace(record, leases=leases, decision=RoundDecision.from_dict(data["decision"]))
    if digests:
        state.failed_leases = 0
    # An empty result map means every lease failed: preserve the consecutive-failure count and last_failure_at.
    # Stage-A duplicate accounting does not turn a box outage into a successful round.


def _apply_deferred(state: State, data: dict, at: int) -> None:
    record = _open_round(state, data)
    state.round = replace(record, apply_attempts=record.apply_attempts + 1)
    state.last_failure_at = at


def _head_applied(state: State, data: dict, at: int) -> None:
    if "liquid_seat_id" in data:
        parent = state.head
        seat_id = str(data["liquid_seat_id"])
        seat = state.liquid_seats.get(seat_id)
        _need(seat is not None and seat["status"] == "candidate", "a liquid head needs its candidate seat")
        _need(state.liquid_confirmation is None and state.pending_king is None and state.round is None,
              "a liquid head needs resolved confirmation and an idle production round")
        head = _new_head(state, data)
        _need(not head.folded, "a liquid candidate needs its stacked manifest before its fold")
        _need(head.parent_version_id == parent.version_id, "a liquid candidate does not follow the current head")
        head = _new_head(state, {"manifest": data["folded_manifest"]})
        _need(head.parent_version_id == state.heads[-2].version_id and head.folded,
              "a confirmed liquid head is a CPU-verified fold of the candidate")
        king = King.from_dict(data["king"])
        _need((king.uid, king.hotkey, king.head_version_id) ==
              (seat["uid"], seat["hotkey"], head.version_id),
              "a liquid king does not match its confirmed seat")
        _need(len(king.round_id) == 7 and king.round_id.startswith("r") and king.round_id[1:].isdecimal(),
              "a liquid crown needs a canonical production round id")
        _need(data["batch_sha256"] == seat["batch_sha256"] and data["lora_hash"] == seat["outcome"]["lora_hash"],
              "a liquid head does not match its candidate artifacts")
        _need(head.base_hash == seat["outcome"]["merged_weights_sha256"],
              "a liquid head does not match the gate's verified merged weights")
        seat.update(status="crowned", head_version_id=head.version_id,
                    king_round_id=king.round_id,
                    confirmation_king_samples=list(data.get("king_samples", [])))
        state.liquid_pool_epochs.append({"old_head_version_id": parent.version_id, "head_version_id": head.version_id,
                                         "reset_at": at, "winner_round_id": seat_id, "winner_z": king.z,
                                         "round_seed": data["schedule_seed"], "reason": "confirmed_liquid_crown"})
        key = (seat["uid"], seat["registration_block"])
        state.queue.pop(key, None)
        state.served_regs.add(key)
        state.served_hotkeys.add(seat["hotkey"])
        # A confirmation invalidates all old-head work; it creates no null round.
        for other in state.liquid_seats.values():
            if other["status"] in ("queued", "leased", "candidate", "confirming"):
                other.update(status="queued", lease_id="", lease_seq=0, worker_id="", head_version_id=head.version_id)
                other.pop("outcome", None)
                other.pop("requeue_reason", None)
        state.kings.append(king)
        state.liquid_last_settlement_at = at
        return
    record, parent = _open_round(state, data), state.head
    winner = record.decision.winner if record.decision else None
    _need(winner is not None and not record.applied, "a head was applied without a settled winner, or twice")
    head = _new_head(state, data)
    _need(head.parent_version_id == parent.version_id and not head.folded, "an applied head does not follow the current head")
    if "pending" in data:
        pending = PendingKing.from_dict(data["pending"])
        _need(state.pending_king is None and "king" not in data, "a deferred crown needs a free pending slot and no immediate king")
        _need((pending.uid, pending.hotkey, pending.crown_round_id, pending.parent_version_id, pending.new_version_id) ==
              (winner.uid, winner.hotkey, record.round_id, parent.version_id, head.version_id), "pending king does not match the winner")
        state.pending_king = pending
    else:
        # Historical journals and confirm_next_round=false keep immediate apply-and-pay exactly.
        king = King.from_dict(data["king"])
        _need((king.uid, king.hotkey, king.head_version_id) == (winner.uid, winner.hotkey, head.version_id), "king does not match the winner")
        state.kings.append(king)
    state.round = replace(record, applied=True)


def _crown_deferred(state: State, data: dict, at: int) -> None:
    """merge_after_confirm: the round's winner becomes the pending crown. Nothing is installed and nothing is paid."""
    record, head = _open_round(state, data), state.head
    winner = record.decision.winner if record.decision else None
    _need(winner is not None and not record.applied, "a crown was deferred without a settled winner, or twice")
    _need(state.params is not None and state.params.merge_after_confirm, "a crown is deferred only under merge_after_confirm")
    pending = PendingKing.from_dict(data["pending"])
    _need(pending.deferred and state.pending_king is None, "a deferred crown needs a free pending slot")
    _need((pending.uid, pending.hotkey, pending.crown_round_id, pending.parent_version_id, pending.batch_sha256,
           pending.stacked.head.loras[0].lora_hash) ==
          (winner.uid, winner.hotkey, record.round_id, head.version_id, winner.batch_sha256, winner.lora_hash),
          "the deferred crown does not match the winner and the current head")
    _need(head.folded, "a deferred crown is re-tested on a folded head")
    state.pending_king = pending
    state.round = replace(record, applied=True)


def _confirmation_resolved(state: State, data: dict, at: int) -> None:
    if "liquid_confirmation_id" in data:
        active = state.liquid_confirmation
        _need(active is not None and active["confirmation_id"] == data["liquid_confirmation_id"],
              "liquid confirmation does not match the active lease")
        _need(data["passed"] is True or data["passed"] is False, "liquid confirmation needs a boolean resolution")
        seat = state.liquid_seats.get(active["seat_id"])
        _need(seat is not None and seat["status"] == "confirming", "liquid confirmation seat is not active")
        resolved = dict(active, passed=data["passed"], z=float(data["z"]), n=int(data["n"]), resolved_at=at,
                        reason=str(data.get("reason") or ""), king_samples=list(data.get("king_samples", [])))
        _need(resolved["n"] >= 0 and (not resolved["passed"] or resolved["n"] == 2000 and resolved["z"] > 0.5),
              "a passing liquid confirmation needs 2000 fresh tasks and z > 0.5")
        if resolved["passed"]:
            seat["status"] = "candidate"
            seat["prepared_digest"] = active["prepared_digest"]
        else:
            seat.update(status="loss", settled_at=at, outcome={"outcome": "loss", "reason": resolved["reason"] or "confirmation", "n": resolved["n"], "z": resolved["z"]})
            key = (seat["uid"], seat["registration_block"])
            state.queue.pop(key, None)
            state.served_regs.add(key)
            state.served_hotkeys.add(seat["hotkey"])
        state.liquid_last_settlement_at = at
        state.liquid_confirmations.append(resolved)
        state.liquid_confirmation = None
        return
    record, pending = _open_round(state, data), state.pending_king
    confirmation = Confirmation.from_dict(data["confirmation"])
    _need(pending is not None and record.confirmation is None and
          (record.parent is None or record.parent.pending == pending),
          "a confirmation does not answer the open round's pending king")
    _need(record.parent is not None or (not confirmation.confirmed and confirmation.reason.startswith(("no_decision", "failed: "))),
          "a confirmation without a pinned parent must be an unpaid no_decision or check failure")
    _need(not (confirmation.confirmed and confirmation.reason.startswith("failed: ")), "a failed confirmation cannot pay")
    _need((confirmation.pending_round_id, confirmation.pending_uid, confirmation.parent_version_id, confirmation.new_version_id) ==
          (pending.crown_round_id, pending.uid, pending.parent_version_id, pending.new_version_id),
          "confirmation identity does not match the pending king")
    _need(not confirmation.confirmed or confirmation.delta > 1e-12,
          "a confirmation requires a strictly positive fresh paired delta")
    _need(confirmation.merged == (pending.deferred and confirmation.confirmed),
          "a confirmation merges exactly a confirmed deferred crown")
    if confirmation.merged:
        # merge_after_confirm: this one record installs the re-tested candidate and pays it from now, with no back-payment.
        _need(state.head.version_id == pending.parent_version_id == record.head_version_id,
              "a confirmed deferred crown merges onto the head it was re-tested on")
        for manifest in (pending.stacked, pending.candidate):
            parent = state.head
            head = _new_head(state, {"manifest": manifest.to_dict()})
            _need(head.parent_version_id == parent.version_id, "a merged head does not follow the current head")
        state.kings.append(King(pending.uid, pending.hotkey, pending.crown_round_id, pending.new_version_id, at, pending.z))
    elif confirmation.confirmed:
        # applied_at remains the crown's install time; this record is the later payout commit, with no back-payment.
        state.kings.append(King(pending.uid, pending.hotkey, pending.crown_round_id, pending.new_version_id, pending.applied_at, pending.z))
    state.pending_king = None
    state.round = replace(record, confirmation=confirmation)


def _head_folded(state: State, data: dict, at: int) -> None:
    parent = state.head
    head = _new_head(state, data)
    _need(head.parent_version_id == parent.version_id and head.folded, "a folded head does not follow the current head")


def ancestors(state: State, version_id: str) -> list[str]:
    """Version ids from ``version_id``'s parent back to genesis."""
    parents = {head.version_id: head.parent_version_id for head in state.heads}
    out, at = [], parents.get(version_id)
    while at is not None:
        out.append(at)
        at = parents.get(at)
    return out


def revert_refusal(state: State, to_version_id: str) -> str:
    """Why a revert to ``to_version_id`` is refused now, or an empty text."""
    if state.round is not None:
        return f"round {state.round.round_id} is open; a head revert needs an idle controller"
    if state.pending_king is not None:
        return "a pending crown awaits confirmation; resolve it first"
    target = state.manifests.get(to_version_id)
    if target is None or not any(head.version_id == to_version_id for head in state.heads):
        return f"head {to_version_id[:12]} is not a head with a manifest in the journal"
    if not target.head.folded:
        return f"head {to_version_id[:12]} is not a folded head"
    if to_version_id == state.head.version_id or to_version_id not in ancestors(state, state.head.version_id):
        return f"head {to_version_id[:12]} is not an ancestor of the current head"
    return ""


def legacy_revert_refusal(state: State, round_id: str, to_version_id: str) -> str:
    """merge_after_confirm: why the open round may not revert the legacy crown it just failed, or an empty text.

    A legacy crown was installed at its crown. When its confirmation fails (or has no decision) under
    merge_after_confirm, the head goes back to the crown's parent, and only while that crown is still the tip.
    """
    record = state.round
    if state.params is None or not state.params.merge_after_confirm:
        return "merge_after_confirm is off"
    if record is None or record.round_id != round_id:
        return f"round {round_id} is not the open round"
    confirmation = record.confirmation
    if confirmation is None or confirmation.confirmed or confirmation.merged:
        return "the open round did not fail a legacy crown"
    if confirmation.new_version_id not in state.manifests or to_version_id != confirmation.parent_version_id:
        return "the revert target is not the failed legacy crown's parent"
    tip = state.head
    if confirmation.new_version_id not in (tip.version_id, tip.parent_version_id if tip.folded else None):
        return "the failed legacy crown is no longer the head tip"
    target = state.manifests.get(to_version_id)
    if target is None or not target.head.folded or to_version_id not in ancestors(state, tip.version_id):
        return f"head {to_version_id[:12]} is not a folded ancestor of the current head"
    return ""


def _head_reverted(state: State, data: dict, at: int) -> None:
    current, target = data["from_version_id"], data["to_version_id"]
    _need(current == state.head.version_id, "a head revert does not start at the current head")
    # Operator reverts are idle-only. The one in-round form reverts a failed legacy crown (merge_after_confirm).
    refusal = legacy_revert_refusal(state, data["round_id"], target) if "round_id" in data else revert_refusal(state, target)
    _need(not refusal, f"a head revert is invalid: {refusal}")
    _need(isinstance(data["reason"], str) and data["reason"].strip() != "", "a head revert needs a reason")
    keep = next(index for index, head in enumerate(state.heads) if head.version_id == target) + 1
    dropped = state.heads[keep:]
    del state.heads[keep:]
    state.reverted_heads.extend(dropped)
    state.manifest = state.manifests[target]  # manifests of the reverted-away heads stay, by id
    state.reverts.append({"at": at, "from_version_id": current, "to_version_id": target, "reason": data["reason"],
                          "reverted_version_ids": [head.version_id for head in dropped],
                          **({"round_id": data["round_id"]} if "round_id" in data else {})})


def _closed_round(state: State, round_id: str) -> RoundRecord | None:
    return next((record for record in reversed(state.rounds) if record.round_id == round_id), None)


def rearm_refusal(state: State, round_id: str) -> str:
    """Why the crown whose confirmation round ``round_id`` had no decision may not be re-armed now, or an empty text.

    The crown is the one the confirmation round pinned (``record.parent.pending``), as the journal holds it.
    """
    if state.round is not None:
        return f"round {state.round.round_id} is open; a re-arm needs an idle controller"
    if state.pending_king is not None:
        return "a pending crown already awaits confirmation"
    if state.params is None or not (state.params.merge_after_confirm and state.params.confirm_next_round):
        return "a re-arm needs merge_after_confirm and confirm_next_round"
    record = _closed_round(state, round_id)
    if record is None:
        return f"round {round_id} is not a closed round in the journal"
    confirmation = record.confirmation
    if confirmation is None:
        return f"round {round_id} resolved no confirmation"
    if confirmation.confirmed or confirmation.merged:
        return f"the confirmation of round {round_id} passed"
    if confirmation.n_tasks != 0 or not confirmation.reason.startswith("no_decision:"):
        return f"the confirmation of round {round_id} was decided, not a no_decision"
    if record.parent is None:
        return f"round {round_id} pinned no pending crown"
    pending = record.parent.pending
    if (confirmation.pending_round_id, confirmation.pending_uid, confirmation.parent_version_id, confirmation.new_version_id) != \
            (pending.crown_round_id, pending.uid, pending.parent_version_id, pending.new_version_id):
        return f"the confirmation of round {round_id} does not name the crown it pinned"
    if not pending.deferred or pending.stacked is None or pending.candidate is None:
        return f"the crown of {pending.crown_round_id} is not a deferred crown"
    if pending.parent_version_id != state.head.version_id:
        return f"the head moved since the crown of {pending.crown_round_id}"
    if any(king.round_id == pending.crown_round_id or king.head_version_id == pending.new_version_id for king in state.kings):
        return f"the crown of {pending.crown_round_id} is already a king"
    same = [entry for entry in state.rearmed
            if (entry["crown_round_id"], entry["new_version_id"]) == (pending.crown_round_id, pending.new_version_id)]
    if any(entry["confirmation_round_id"] == round_id for entry in same):
        return f"the crown of {pending.crown_round_id} was already re-armed after round {round_id}"
    if len(same) >= REARM_MAX:
        return f"the crown of {pending.crown_round_id} was already re-armed {len(same)} times"
    return ""


def rearm_batch_refusal(store: ObjectStore, pending: PendingKing) -> str:
    """Why the store does not hold the crown's winner batch as its batch sha256 names it, or an empty text."""
    try:
        raw = store.get(layout.winner_batch(pending.crown_round_id))
    except Exception as exc:  # noqa: BLE001 -- any read failure refuses the re-arm
        return f"the winner batch of {pending.crown_round_id} could not be read ({type(exc).__name__})"
    if sha256_hex(raw) != pending.batch_sha256:
        return f"the winner batch of {pending.crown_round_id} does not match its batch sha256"
    return ""


def _crown_rearmed(state: State, data: dict, at: int) -> None:
    """Operator: the deferred crown that a no_decision confirmation dropped is the pending crown again. Nothing is paid."""
    round_id, reason = data["confirmation_round_id"], data["reason"]
    refusal = rearm_refusal(state, round_id)
    _need(not refusal, f"a crown re-arm is invalid: {refusal}")
    _need(isinstance(reason, str) and reason.strip() != "", "a crown re-arm needs a reason")
    pending = PendingKing.from_dict(data["pending"])
    _need(pending == _closed_round(state, round_id).parent.pending, "a re-armed crown is not the crown its confirmation round pinned")
    state.pending_king = pending
    state.rearmed.append({"at": at, "confirmation_round_id": round_id, "crown_round_id": pending.crown_round_id,
                          "new_version_id": pending.new_version_id, "reason": reason})


def _round_closed(state: State, data: dict, at: int) -> None:
    record = _open_round(state, data)
    outcome = data["outcome"]
    _need(outcome in (APPLIED, NULL, NO_DECISION, ABANDONED), f"unknown round outcome {outcome!r}")
    _need((outcome == APPLIED) == record.applied, "a round can close as applied exactly when its winner is on the head")
    carried = {c.reg.key for c in record.carried}
    _need(not record.sprt or record.sprt_settled is not None, "an SPRT round closed before its settlement")
    _need(not any((uid, block) in carried for uid, block, _ in data["served"]), "a carried entry was charged a second turn")
    for uid, block, hotkey in data["served"]:
        state.queue.pop((uid, block), None)
        state.served_regs.add((uid, block))
        state.served_hotkeys.add(hotkey)
        state.turn_times.append(at)
    for key in _keys(data["front"]):
        _edit(state, key, leased=False, front=True)
    for key in _keys(data["attempted"]):
        _edit(state, key, infra_attempts=state.queue[key].infra_attempts + 1)
    for key in _keys(data["held"]):
        _edit(state, key, held=True)
    for key in _keys(data["released"]):
        _edit(state, key, leased=False)
    _need(not any(state.queue[e.reg.key].leased for l in record.leases for e in l.entries if e.reg.key in state.queue), "a closed round left a seat leased")
    state.rounds = (state.rounds + [replace(record, outcome=outcome, closed_at=at)])[-HISTORY:]
    if outcome == NULL:
        state.null_rounds.append(record.round_id)
    state.round = None
    state.snapshot_id = data.get("snapshot_id", state.snapshot_id)
    state.rotation_state_sha = data.get("rotation_state_sha", state.rotation_state_sha)
    state.turn_times = [t for t in state.turn_times if t > at - 2 * DAY]


def _seat_opened(state: State, data: dict, at: int) -> None:
    for key in _keys(data.get("demoted", [])):
        _edit(state, key, demoted=True)
    for key in _keys(data.get("restored", [])):
        _edit(state, key, demoted=False)
        state.demote_on_arrival.discard(key)
    for group, cleanup in (("cleanup_drops", True), ("turn_drops", False)):
        rows = data.get(group, [])
        keys = [key for key in _keys(row[0] for row in rows) if key in state.queue]
        if keys:
            by_key = {tuple(row[0]): row for row in rows}
            present = [by_key[key] for key in keys]
            _seats_dropped(state, {"keys": keys, "reasons": {f"{row[0][0]},{row[0][1]}": row[1] for row in present},
                               "round_id": data["seat_id"], "cleanup": cleanup}, at)
    if data.get("duplicate_reason"):
        key = (int(data["uid"]), int(data["registration_block"]))
        seat = state.queue.pop(key)
        state.served_regs.add(key)
        state.served_hotkeys.add(seat.reg.hotkey)
        state.queue_dropped.append({"uid": seat.reg.uid, "hotkey": seat.reg.hotkey, "registration_block": key[1],
                                    "round_id": data["seat_id"], "reason": data["duplicate_reason"], "cleanup": False, "at": at})
        state.liquid_last_settlement_at = at
        return
    seat_id = str(data["seat_id"])
    _need(seat_id and seat_id not in state.liquid_seats, "a liquid seat opened twice")
    _need(data["head_version_id"] == state.head.version_id, "a liquid seat opened against another head")
    key = (int(data["uid"]), int(data["registration_block"]))
    _need(key in state.queue and not state.queue[key].leased, "a liquid seat is not waiting in registration order")
    _need(data["batch_sha256"], "a liquid seat needs a frozen batch digest")
    _edit(state, key, leased=True)
    state.liquid_seats[seat_id] = {key: data[key] for key in (
        "seat_id", "head_version_id", "uid", "hotkey", "registration_block", "batch_sha256",
        "block_hash", "opened_at", "round_seed", "batch_uri", "train_seed")} | {"status": "queued", "lease_id": "", "infra_attempts": 0, "lease_seq": 0,
        "batch_format": data.get("batch_format", "affine-batch-v1"), "n_prompts": int(data.get("n_prompts", 0)),
        "n_rollouts": int(data.get("n_rollouts", 0)), "training_gpus": 1}


def _seat_leased(state: State, data: dict, at: int) -> None:
    seat = state.liquid_seats.get(str(data["seat_id"]))
    _need(seat is not None and seat["status"] in ("queued", "leased"), "a liquid lease names no queued seat")
    _need(seat["head_version_id"] == state.head.version_id, "a liquid lease uses an old head")
    _need(seat["status"] != "leased" or seat["lease_id"] != data["lease_id"], "a liquid lease repeated")
    seat.update(status="leased", lease_id=str(data["lease_id"]), worker_id=str(data["worker_id"]),
                leased_at=at, heartbeat_at=at, expected_duration_s=float(data["expected_duration_s"]),
                role=data.get("role", "gate"), lease_seq=seat["lease_seq"] + 1,
                task_start=int(data.get("task_start", 0)), task_stop=int(data.get("task_stop", 2000)))


def _seat_heartbeat(state: State, data: dict, at: int) -> None:
    lease_id, worker = str(data["lease_id"]), str(data["worker_id"])
    if data.get("role") == "confirmation":
        active = state.liquid_confirmation
        _need(active is not None and active["confirmation_id"] == lease_id and active["worker_id"] == worker,
              "a liquid confirmation heartbeat names no active lease")
        _need(at >= active["opened_at"], "a liquid confirmation heartbeat predates its lease")
        active["heartbeat_at"] = at
        seat = state.liquid_seats.get(active["seat_id"])
        if seat is not None and seat["status"] == "confirming":
            seat["confirmation_heartbeat_at"] = at
        return
    _need(data.get("role") == "gate", "unknown liquid heartbeat role")
    seat = state.liquid_seats.get(str(data.get("seat_id", "")))
    _need(seat is not None and seat["status"] == "leased" and seat.get("lease_id") == lease_id
          and seat.get("worker_id") == worker, "a liquid heartbeat names no active lease")
    _need(at >= seat["leased_at"], "a liquid heartbeat predates its lease")
    seat["heartbeat_at"] = at
    frontier = data.get("challenger_frontier", 0)
    _need(type(frontier) is int and 0 <= frontier <= 2000,
          "a liquid heartbeat frontier must be a bounded integer")
    if frontier:
        seat["challenger_frontier"] = max(seat.get("challenger_frontier", 0), frontier)


def _seat_settled(state: State, data: dict, at: int) -> None:
    seat = state.liquid_seats.get(str(data["seat_id"]))
    _need(seat is not None and seat["status"] == "leased", "a liquid settlement names no leased seat")
    outcome = data["outcome"]
    _need(outcome in ("candidate", "loss", "invalid", "infrastructure"), "unknown liquid settlement")
    if outcome == "candidate":
        _need(seat["role"] == "gate" and int(data["n"]) == 2000 and float(data["z"]) > 1.5 and float(data["se"]) > 0,
              "a liquid candidate needs a complete 2000-task gate and z > 1.5")
        _need(bool(data["lora_hash"]) and bool(data["merged_weights_sha256"]), "a liquid candidate lacks artifact hashes")
    elif outcome == "loss" and int(data["n"]) < 2000:
        _need(int(data["n"]) >= 250 and int(data["n"]) % 250 == 0 and
              data["reason"] in ("futility", "invalid", "kl", "cap", "anchor"),
              "an early liquid loss needs a configured futility or production guard")
    seat.update(status=outcome, settled_at=at, outcome=data)
    if outcome != "infrastructure":
        state.liquid_last_settlement_at = at
    key = (seat["uid"], seat["registration_block"])
    if outcome in ("loss", "invalid"):
        state.queue.pop(key, None)
        state.served_regs.add(key)
        state.served_hotkeys.add(seat["hotkey"])
    else:
        _edit(state, key, leased=False, infra_attempts=state.queue[key].infra_attempts + 1)
        if outcome == "candidate":
            _edit(state, key, leased=True)
    if outcome == "infrastructure" and key in state.queue and state.params is not None and state.queue[key].infra_attempts >= state.params.max_infra_attempts:
        _edit(state, key, held=True)


def _seat_requeued(state: State, data: dict, at: int) -> None:
    seat = state.liquid_seats.get(str(data["seat_id"]))
    _need(seat is not None and seat["status"] == "infrastructure" and data["reason"]
          or seat is not None and seat["status"] == "queued" and data.get("reason") == "confirmed_new_head",
          "an expired or old-head liquid seat cannot requeue")
    _need(data["head_version_id"] == state.head.version_id, "an old-head liquid seat cannot requeue")
    # Keep the retry sequence monotonic: re-dispatch of an old delivered lease
    # must never occur under a new worker's capacity capability.
    seat.update(status="queued", lease_id="", worker_id="", requeued_at=at, requeue_reason=data["reason"],
                training_gpus=max(int(seat.get("training_gpus", 1)), int(data.get("training_gpus", 1))))
    seat["round_seed"] = data["round_seed"]
    seat["train_seed"] = data["train_seed"]


def _confirmation_opened(state: State, data: dict, at: int) -> None:
    _need(state.liquid_confirmation is None, "only one liquid confirmation can be active")
    seat = state.liquid_seats.get(str(data["seat_id"]))
    _need(seat is not None and seat["status"] == "candidate", "confirmation needs a candidate")
    _need(state.queue.get((seat["uid"], seat["registration_block"])) is not None, "a confirming liquid seat left the production queue")
    _need(seat["head_version_id"] == state.head.version_id, "confirmation opened on another head")
    _need(data.get("different_node_required") is True
          and data["worker_id"].split(":", 1)[0] != seat.get("worker_id", "").split(":", 1)[0],
          "liquid confirmation requires a different node than its trainer")
    active = {"confirmation_id": str(data["confirmation_id"]), "seat_id": seat["seat_id"],
              "head_version_id": seat["head_version_id"], "worker_id": str(data["worker_id"]), "opened_at": at,
              "expected_duration_s": float(data.get("expected_duration_s", 3600.0)),
              "prepared_digest": str(data.get("prepared_digest", ""))}
    state.liquid_confirmation = active
    seat["status"] = "confirming"
    seat["confirmation_started_at"] = at
    seat["prepared_digest"] = active["prepared_digest"]


def _confirmation_requeued(state: State, data: dict, at: int) -> None:
    active = state.liquid_confirmation
    _need(active is not None and active["confirmation_id"] == data["confirmation_id"],
          "an expired liquid confirmation is not active")
    seat = state.liquid_seats[active["seat_id"]]
    _need(seat["status"] == "confirming" and data["reason"], "a liquid confirmation cannot requeue")
    resolved = dict(active, passed=False, infrastructure=True, resolved_at=at, reason=data["reason"])
    state.liquid_confirmations.append(resolved)
    state.liquid_confirmation = None
    seat["status"] = "candidate"
    seat["confirmation_started_at"] = at


def _salt_revealed(state: State, data: dict, at: int) -> None:
    _need(len(str(data["salt"])) == 64 and all(c in "0123456789abcdef" for c in data["salt"]),
          "a revealed liquid salt is not 32 bytes of lowercase hex")
    _need(data["head_version_id"] != state.head.version_id, "the active liquid salt cannot be revealed")
    _need(all(row["head_version_id"] != data["head_version_id"] for row in state.liquid_salts), "a liquid salt was revealed twice")
    state.liquid_salts.append({"head_version_id": data["head_version_id"], "salt": data["salt"], "revealed_at": at,
                               "new_head_version_id": state.head.version_id})


def _accounting_round_closed(state: State, data: dict, at: int) -> None:
    raise JournalCorrupt("liquid never creates accounting windows or synthetic null rounds")


HANDLERS: dict[str, Callable[[State, dict, int], None]] = {
    GENESIS: _genesis,
    PARAMS_SET: _params_set,
    V1_IMPORTED: _v1_imported,
    REGISTRATIONS_SYNCED: _registrations_synced,
    SEATS_DEMOTED: _seats_demoted,
    SEAT_RELEASED: _seat_released,
    SEATS_FRONTED: _seats_fronted,
    SEATS_RESTORED: _seats_restored,
    SEATS_DROPPED: _seats_dropped,
    SEATS_REQUEUED: _seats_requeued,
    ROUND_OPENED: _round_opened,
    LEASE_FAILED: _lease_failed,
    ROUND_SETTLED: _round_settled,
    APPLY_DEFERRED: _apply_deferred,
    HEAD_APPLIED: _head_applied,
    CROWN_DEFERRED: _crown_deferred,
    CONFIRMATION_RESOLVED: _confirmation_resolved,
    HEAD_FOLDED: _head_folded,
    ROUND_CLOSED: _round_closed,
    HEAD_REVERTED: _head_reverted,
    CROWN_REARMED: _crown_rearmed,
    SPRT_SETTLED: _sprt_settled,
    SPRT_DROPPED: _sprt_dropped,
    SEAT_OPENED: _seat_opened,
    SEAT_LEASED: _seat_leased,
    SEAT_HEARTBEAT: _seat_heartbeat,
    SEAT_REQUEUED: _seat_requeued,
    SEAT_SETTLED: _seat_settled,
    CONFIRMATION_OPENED: _confirmation_opened,
    CONFIRMATION_REQUEUED: _confirmation_requeued,
    CONFIRMATION_RESOLVED: _confirmation_resolved,
    SALT_REVEALED: _salt_revealed,
    ACCOUNTING_ROUND_CLOSED: _accounting_round_closed,
}


def apply(state: State, record: JournalRecord) -> None:
    """Fold one journal record into the state."""
    _need(record.seq == state.last_seq + 1, f"journal record {record.seq} is out of order")
    if record.kind == LEADER:
        state.leader = record.data.get("owner", "")
    else:
        handler = HANDLERS.get(record.kind)
        _need(handler is not None, f"unknown journal record kind {record.kind!r}")
        _need(record.kind == GENESIS or bool(state.heads), "the journal must start with a genesis record")
        try:
            handler(state, record.data, record.at)
        except (KeyError, StopIteration, TypeError) as exc:
            raise JournalCorrupt(f"journal record {record.seq} ({record.kind}) is malformed: {exc!r}") from exc
    state.last_seq = record.seq


def replay(records: Iterable[JournalRecord]) -> State:
    state = State()
    for record in records:
        apply(state, record)
    return state


def load(path: str | Path) -> State:
    """Read-only: the state of a journal file. Safe while a controller is writing to it."""
    return replay(read_journal(path))


def load_from_store(store: ObjectStore, cache_path: str | Path) -> State:
    """Read-only for the store: the state of the journal copy that the store holds.

    ``cache_path`` is a local journal file that only saves downloads. For a
    machine that does not run the controller, such as the host that sets weights.
    """
    return replay(pull(store, cache_path))
