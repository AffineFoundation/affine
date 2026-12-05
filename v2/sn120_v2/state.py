"""The controller's state, rebuilt from the journal.

``replay`` folds journal records into one ``State``. Nothing else changes a
``State``. So a restarted controller, the weights writer, the website and
the benchmark service all see the same head, queue and kings.

Every record kind has one handler below. A record that does not fit the
state (for example a second open round) raises ``JournalCorrupt``: the
controller refuses to run on a journal it does not understand.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from . import layout
from .canonical import Record, sha256_hex
from .errors import JournalCorrupt, V2Error
from .journal import LEADER, JournalRecord, pull, read_journal
from .params import GenesisSpec, Params
from .seams import ObjectStore
from .types import Candidate, Confirmation, Entry, EntryDecision, HeadManifest, HeadVersion, King, ParentEval, PendingKing, QueueEntry, Registration, RoundDecision, V1Import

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
ROUND_OPENED = "round_opened"
LEASE_FAILED = "lease_failed"
ROUND_SETTLED = "round_settled"
APPLY_DEFERRED = "apply_deferred"
HEAD_APPLIED = "head_applied"
CONFIRMATION_RESOLVED = "confirmation_resolved"
HEAD_FOLDED = "head_folded"
CROWN_DEFERRED = "crown_deferred"  # merge_after_confirm: a crown awaits its re-test; the head does not move
ROUND_CLOSED = "round_closed"
HEAD_REVERTED = "head_reverted"
# Symmetric z (Params.z_sym). Every entry that passes the round's bar advances as a private candidate; the next round
# re-tests it on a fresh draw against the same bar, and only the confirmed candidate with the highest pooled z merges.
CANDIDATES_ADVANCED = "candidates_advanced"
CANDIDATES_RESOLVED = "candidates_resolved"
CANDIDATE_MAX_TRIES = 2
SYM_DROPPED_SHOWN = 20  # dropped-at-open candidates kept for the public view  # confirming rounds with no decision for one candidate, in total; then it is dropped unpaid
CANDIDATE_STATUSES = ("confirmed", "failed", "dropped", "carried")  # operator: an earlier folded head is the head again; history is kept
CROWN_REARMED = "crown_rearmed"  # operator: a deferred crown whose confirmation had no decision awaits the next round again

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
                           "anchor_ids", "anchor_p", "sym_bar", "confirming", "candidate_results", "advanced")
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
    # Symmetric z: the bar pinned at open (None = the mode is off for this round), the candidates admitted first to
    # confirm, their resolution (journaled before any merge) and the public facts of this round's new candidates.
    sym_bar: float | None = None
    confirming: tuple[Candidate, ...] = ()
    candidate_results: tuple[dict[str, Any], ...] = ()
    advanced: tuple[dict[str, Any], ...] = ()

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
    # Symmetric z: candidates awaiting their confirmation, in admission order, and the number of decided rounds
    # closed since the last merge (or since the mode was turned on). Both empty/zero while the mode is off.
    candidates: list[Candidate] = field(default_factory=list)
    sym_k: int = 0
    # Symmetric z: the last candidates dropped at a round open (missing or changed pinned copy), newest last, with
    # only their public facts and the reason. A drop inside a round is on that round's record instead.
    sym_dropped: list[dict[str, Any]] = field(default_factory=list)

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
    was_on = state.params is not None and state.params.symmetric
    state.params = Params.from_dict(data["params"])
    if state.params.symmetric and not was_on:
        _need(state.pending_king is None, "symmetric z was turned on while a crown is pending")
        _need(state.round is None, "symmetric z was turned on inside a round")
        state.sym_k, state.candidates, state.sym_dropped = 0, [], []
    elif was_on and not state.params.symmetric:
        # Turning the mode off ends every waiting confirmation: the candidates are dropped, unpaid.
        _need(state.round is None or not state.round.confirming, "symmetric z was turned off inside a confirming round")
        state.sym_k, state.candidates = 0, []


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


def _round_opened(state: State, data: dict, at: int) -> None:
    record = RoundRecord.from_dict(data["round"])
    _need(state.round is None, "a round opened while another round is open")
    _need(record.head_version_id == state.head.version_id, "a round opened against a head that is not current")
    confirming = _check_confirming(state, record)
    for lease in record.leases:
        for entry in lease.entries:
            if entry.reg.key in confirming:
                # A candidate's registration was served at its crown round; its re-test is not a second turn.
                _need(confirming.pop(entry.reg.key) == (entry.reg, entry.batch), "a confirming seat is not its candidate's pinned batch")
                continue
            _need(entry.reg.key in state.queue and not state.queue[entry.reg.key].leased, "a round took a seat that is not waiting")
            _edit(state, entry.reg.key, leased=True)
    for entry in record.duplicate_decisions:
        _need((entry.uid, entry.registration_block) in state.queue, "a duplicate seat was not waiting at round open")
    _need(not confirming or not record.leases, "a confirming candidate has no seat in the round")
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


def _check_confirming(state: State, record: RoundRecord) -> dict[RegKey, tuple[Registration, Any]]:
    """Symmetric z: the round's bar and its confirming candidates fit the state. Returns them by registration key."""
    if record.sym_bar is None:
        _need(not record.confirming, "only a symmetric round admits candidates")
        return {}
    params = state.params
    _need(params is not None and params.symmetric and record.sym_bar == params.sym_bar(state.sym_k),
          "a symmetric round's bar does not follow from the parameters and the rounds since the last merge")
    waiting = {(c.crown_round_id, c.reg.key): c for c in state.candidates}
    out = {}
    for candidate in record.confirming:
        _need(waiting.get((candidate.crown_round_id, candidate.reg.key)) == candidate, "a confirming candidate is not waiting")
        _need(candidate.reg.key not in out, "a candidate is admitted twice")
        out[candidate.reg.key] = (candidate.reg, candidate.batch)
    keys = [c.reg.key for c in record.confirming]
    _need(len(keys) <= params.batch_cap, "more candidates than batch_cap were admitted")
    return out


def _candidates_resolved(state: State, data: dict, at: int) -> None:
    """Symmetric z: the outcome of each admitted (or dropped-at-open) candidate. Only a merged one is ever paid."""
    results = [dict(row) for row in data["results"]]
    _need(bool(results), "a candidate resolution names no candidate")
    record = state.round
    in_round = record is not None and record.round_id == data["round_id"]
    _need(in_round or record is None, "a candidate resolution names a round that is not open")
    waiting = {(c.crown_round_id, c.reg.uid, c.reg.registration_block): c for c in state.candidates}
    merged = [row for row in results if row.get("merged")]
    _need(len(merged) <= 1, "one merge per round")
    for row in results:
        _need(row["status"] in CANDIDATE_STATUSES, f"unknown candidate status {row['status']!r}")
        _need(not row.get("merged") or row["status"] == "confirmed", "only a confirmed candidate merges")
        key = (row["crown_round_id"], row["uid"], row["registration_block"])
        candidate = waiting.pop(key, None)
        _need(candidate is not None and candidate.hotkey == row["hotkey"], "a resolved candidate is not waiting")
        _need(in_round or row["status"] == "dropped", "outside a round a candidate can only be dropped")
        index = state.candidates.index(candidate)
        if row["status"] == "carried":
            _need(candidate.tries + 1 < CANDIDATE_MAX_TRIES, "a candidate was carried beyond its tries")
            state.candidates[index] = replace(candidate, tries=candidate.tries + 1)
        else:
            del state.candidates[index]
        if not in_round:
            state.sym_dropped = [*state.sym_dropped, candidate.public() | {"at_round_id": data["round_id"], "reason": row["reason"]}][-SYM_DROPPED_SHOWN:]
    if in_round:
        _need(record.sym_bar is not None and not record.candidate_results, "a round resolves its candidates once")
        _need(sorted((c.crown_round_id, c.reg.uid, c.reg.registration_block) for c in record.confirming) ==
              sorted((row["crown_round_id"], row["uid"], row["registration_block"]) for row in results),
              "a round resolves exactly the candidates it admitted")
        winner = record.decision.winner if record.decision else None
        _need((winner.uid, winner.hotkey) == (merged[0]["uid"], merged[0]["hotkey"]) if merged else winner is None,
              "the merged candidate is exactly the round's winner")
        state.round = replace(record, candidate_results=tuple(results))


def _candidates_advanced(state: State, data: dict, at: int) -> None:
    """Symmetric z: every new entry of the round that passed its bar waits for its confirmation. Nothing is paid."""
    record = _open_round(state, data)
    _need(record.sym_bar is not None and record.decision is not None and not record.advanced,
          "candidates advance once, from a settled symmetric round")
    _need(data["bar"] == record.sym_bar, "candidates advance at the round's own bar")
    rows = {entry.queue_pos: entry for entry in record.decision.entries}
    confirming = {c.reg.key for c in record.confirming}
    waiting = {c.hotkey for c in state.candidates}
    advanced = []
    for raw in data["candidates"]:
        candidate = Candidate.from_dict(raw)
        row = rows.get(candidate.queue_pos)
        _need(candidate.crown_round_id == record.round_id and candidate.bar == record.sym_bar and candidate.tries == 0,
              "a candidate names its crown round and bar")
        _need(row is not None and row.score is not None and row.status == "lost" and candidate.reg.key not in confirming
              and (row.uid, row.hotkey, row.registration_block, row.batch_sha256) ==
              (candidate.reg.uid, candidate.hotkey, candidate.reg.registration_block, candidate.batch_sha256)
              and (candidate.z, candidate.delta, candidate.se, candidate.n_tasks) ==
              (row.score.z, row.score.delta, row.score.se, row.score.n_tasks)
              and row.score.eligible and row.score.z >= record.sym_bar,
              "a candidate is an eligible new entry of the round at or above its bar")
        _need(candidate.hotkey not in waiting, "a hotkey waits as a candidate twice")
        waiting.add(candidate.hotkey)
        state.candidates.append(candidate)
        advanced.append(candidate.public())
    state.round = replace(record, advanced=tuple(advanced))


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
    confirming = {c.reg.key for c in record.confirming}
    _need(not confirming or bool(record.candidate_results), "a confirming round closed before its candidates were resolved")
    _need(not any((uid, block) in confirming for uid, block, _ in data["served"]), "a confirming candidate was charged a second turn")
    if record.sym_bar is not None:
        # The decay counter: decided rounds since the last merge. NO_DECISION, ABANDONED and duplicate-only closes
        # (no scored draw) do not count.
        decision = record.decision
        if outcome == APPLIED:
            state.sym_k = 0
        elif outcome == NULL and decision is not None and decision.n_tasks > 0 and any(e.charged for e in decision.entries):
            state.sym_k += 1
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


HANDLERS: dict[str, Callable[[State, dict, int], None]] = {
    GENESIS: _genesis,
    PARAMS_SET: _params_set,
    V1_IMPORTED: _v1_imported,
    REGISTRATIONS_SYNCED: _registrations_synced,
    SEATS_DEMOTED: _seats_demoted,
    SEAT_RELEASED: _seat_released,
    SEATS_FRONTED: _seats_fronted,
    SEATS_RESTORED: _seats_restored,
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
    CANDIDATES_RESOLVED: _candidates_resolved,
    CANDIDATES_ADVANCED: _candidates_advanced,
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
