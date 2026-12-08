"""The controller (sequencer).

It is the only process that leases seats, judges results, changes the head
or names a king. Every change is one journal record, and the state changes
only by applying that record. ``tick`` moves any unfinished step forward.
So a controller that restarts continues from the journal: it never applies
a winner twice and never loses a seat.

One round:

  open_round     freeze up to ``batch_cap`` valid files in queue order, pin
                 head, params and the public draw, and lease them to boxes
  submit_result  check a box's sealed result; when every lease has answered
                 or failed, judge the round
  finish         verify and promote the winner's LoRA, append the new head,
                 fold it when a fold is due, then close the round

Rules:

* An infrastructure failure is ``no_decision``: nobody is charged, the
  seats go back to the front of the queue, and nothing is promoted. A lease
  that times out is such a failure, and a late result is never used.
* A hash that does not match stops the apply. The round is then abandoned
  and nobody is charged.
* No round opens while a fold is due: boxes train and score on a folded head.
* The parameters are pinned in the journal at the first start. Every later
  process reads them from there, so two machines can never use two sets.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import layout, sprt
from .admission import FORMATS, SHA_SHOWN, freeze_log, verdict_log, verdict_note
from .afterking import PUBLISH, Beside, Overlap
from .anchors import eligible_records, gate_draw, gate_outcomes, interleave, select
from .canonical import canonical_json, is_sha256, sha256_hex, to_jsonable
from .dedup import cluster_entries, cluster_past_kings, normalized_rollouts, stage_b
from .errors import BatchRejected, ConfigError, HeadMismatchError, InfraError, LeaseError, V2Error, VerifyError
from .headlog import apply_lora, fold_due, fold_head, genesis_head, lora_ref
from .journal import JOURNAL_FILE, Journal, pull
from .judged_valid import append_judged_valid
from .judging import SprtRound, check_result, decide, duplicate_decision, legacy_parent_one_sample, score_confirmation
from .params import GenesisSpec, Params
from .payout import payees
from .public import phase as public_phase
from .public import last_round_view, public_text, round_report, snapshot, winner_stats
from .recite import PoolIndex, fail_reason as recite_fail_reason, measure_batch
from .queue import RegKey, SyncPlan, cleanup_drops, plan_sync, restore_valid, select_round, split_among_boxes, squat_trim, waiting
from .sampling import make_round_seed, train_seed
from .seams import Admission, Folder, ObjectStore, Publisher, RoundRunner, TaskSampler
from .state import (
    ABANDONED,
    APPLIED,
    APPLY_DEFERRED,
    CONFIRMATION_RESOLVED,
    CROWN_DEFERRED,
    GENESIS,
    HEAD_APPLIED,
    HEAD_FOLDED,
    HEAD_REVERTED,
    LEASE_FAILED,
    NO_DECISION,
    NULL,
    PARAMS_SET,
    REGISTRATIONS_SYNCED,
    ROUND_CLOSED,
    ROUND_OPENED,
    ROUND_SETTLED,
    SEAT_RELEASED,
    SEATS_DEMOTED,
    SEATS_DROPPED,
    SEATS_FRONTED,
    SEATS_REQUEUED,
    SEATS_RESTORED,
    SPRT_DROPPED,
    SPRT_SETTLED,
    V1_IMPORTED,
    Lease,
    RoundRecord,
    State,
    apply,
    legacy_revert_refusal,
    load,
    replay,
    revert_refusal,
    sprt_track,
)
from .store import delete_pending, get_record, log_time, promote_fold, promote_lora, publish_head, put_record, timed
from .types import NO_DECISION as ENTRY_NO_DECISION
from .types import (
    NOT_SCORED,
    NULL_MODEL,
    Carried,
    Confirmation,
    Entry,
    SCORED,
    EntryDecision,
    ParentEval,
    PendingKing,
    SKIP,
    TIMED_OUT,
    BoxResult,
    ChainSnapshot,
    Draw,
    FoldArtifact,
    FrozenBatch,
    HeadManifest,
    HeadVersion,
    King,
    LoRAArtifact,
    Registration,
    RoundTicket,
    V1Import,
    Verdict,
)

Leases = list[tuple[RoundTicket, BoxResult]]
# merge_after_confirm: automatic re-arms of one deferred crown after an infrastructure no_decision round. 0 is off.
# Each one is an ordinary CROWN_REARMED record. Both caps hold: at most AUTO_REARM_MAX automatic re-arms, and at most
# state.REARM_MAX re-arms per crown in total, operator and automatic together; after an operator re-arm only one
# automatic re-arm is left.
AUTO_REARM_MAX = 2
AUTO_REARM_REASON = "auto: infra no_decision"


@dataclasses.dataclass
class StackContext:
    """What a stack builder gets: where the state lives, the parameters, and the command that runs."""

    state_dir: Path
    params: Params  # after ``load``: the parameters pinned in the journal, when it has them
    command: str = "run"  # a builder may leave out the runner and the folder for any other command

    def load(self, store: ObjectStore | None = None) -> State:
        """The replayed state. Call it before ``params`` is read.

        Give the store when it keeps the journal copy (``Stack.mirror``):
        the local journal is first brought up to date from that copy.
        """
        path = self.state_dir / JOURNAL_FILE
        state = replay(pull(store, path)) if store is not None else load(path) if path.exists() else State()
        self.params = state.params or self.params
        return state


@dataclasses.dataclass
class HeadPublish:
    """How a folded head goes public, and what the box does for its local copy. The default is the full upload.

    ``headchain.py`` and ``headfold.py`` give the other form: the weights stay on the box, and the chain is public.
    """

    promote: Callable[[ObjectStore, FoldArtifact], None] = promote_fold  # what goes from pending/ to public/ after a fold
    chain: Callable[[State], Mapping[str, Any]] | None = None  # writes the chain file; returns the part that mining.json shows
    prepare: Callable[[State], None] | None = None  # at the start of ``run``: prove the local head, or rebuild it
    after_round: Callable[[State], None] | None = None  # after each pass of the loop of ``run``, with a new round or with none
    checkpoint: Callable[[State], Mapping[str, Any]] | None = None  # the command ``checkpoint``: upload the full files of the head now
    proven: Callable[[bool], None] | None = None  # the order ``overlap``: raises HeadLost when the local head did not read back as folded; with True it first waits for that read


@dataclasses.dataclass
class Stack:
    """Every part the controller needs. ``python -m sn120_v2 run --stack module:function`` builds one."""

    store: ObjectStore
    admission: Admission
    sampler: TaskSampler
    runner: RoundRunner | None = None  # needed by ``run`` only
    folder: Folder | None = None
    publisher: Publisher | None = None
    entropy: Callable[[], str] | None = None  # a value the validator cannot choose, such as the latest block hash
    chain: Callable[[], ChainSnapshot] | None = None  # when set, the queue is synced before each round
    mirror: bool = False  # keep the durable copy of the journal in ``store``, one object per record
    pins: Callable[[Params], None] | None = None  # raises InfraError when this box has another image or code than the parameters pin
    pool: Any = None  # optional PoolRuntime, rotation only; the ordinary sampler remains untouched when absent
    prompt_pool: Any = None  # MathPool-compatible task_for_prompt mapping for next-round training-prompt exclusion
    head: HeadPublish = dataclasses.field(default_factory=HeadPublish)
    rollout_publisher: Any = None  # optional local/public gate rollout journal, never a scoring dependency
    settings: tuple[str, ...] = ()  # one line for each setting that the stack chooses to show, and where its value comes from; ``run`` prints them at its start
    overlap: bool = False  # ``run`` uses the order ``overlap`` after a king (``afterking.py``)
    entropy_now: Callable[[], str] | None = None  # the hash of the newest block, in one read: the round's entropy with ``overlap``


def public_snapshot(head: HeadPublish, state: State, params: Params, now: int, verdicts: Mapping[str, Verdict] | None = None,
                    checked_at: int | None = None, chain: ChainSnapshot | None = None, *, stop_asked: bool = False,
                    close_publish_pending: bool = False, waiting_for_seats: bool | None = None,
                    irt_snapshot: Mapping[str, Any] | None = None, last_round_note: str = "") -> dict[str, Any]:
    """The public snapshot. ``chain`` is an existing validated read; no chain I/O or journal lock happens here."""
    shown = snapshot(state, params, now, verdicts, checked_at, chain, stop_asked=stop_asked,
                     close_publish_pending=close_publish_pending, waiting_for_seats=waiting_for_seats)
    shown["last_round"] = last_round_view(state.rounds[-1] if state.rounds else None, last_round_note)
    # In-memory input for StorePublisher, removed before mining.json is rendered. It carries only the crowned
    # winner's already-public facts, never a private lease or batch location. No State reaches the publisher.
    shown["winner_stats"] = winner_stats(state, now)
    if irt_snapshot is not None and state.round is None:
        shown["irt_snapshot_id"] = irt_snapshot["snapshot_id"]
        shown["irt_head_ability"] = irt_snapshot.get("head_ability", 0.0)
    if head.chain is not None and state.heads:
        shown["head_chain"] = head.chain(state)
    return shown


def check_env_pin(params: Params) -> None:
    """Refuse a stack whose non-empty environment pin names another pool or grader."""
    if not params.env_pin:
        return
    # The default and the control plane stay independent of the grader packages.
    from .envs.math_grader import env_pin

    actual = env_pin()
    if params.env_pin != actual:
        raise ConfigError(f"params.env_pin is {params.env_pin}, but this pool and grader have env_pin {actual}")


def stored_irt_snapshot(store: ObjectStore, state: State) -> Mapping[str, Any] | None:
    """The task-table snapshot of the last closed round. Give it to the sampler after a restart."""
    key = layout.irt_snapshot(state.snapshot_id) if state.snapshot_id else ""
    return json.loads(store.get(key)) if key and store.exists(key) else None


class Controller:
    def __init__(
        self,
        journal: Journal,
        store: ObjectStore,
        admission: Admission,
        sampler: TaskSampler,
        params: Params,
        *,
        folder: Folder | None = None,
        publisher: Publisher | None = None,
        pins: Callable[[Params], None] | None = None,
        head: HeadPublish | None = None,
        pool: Any = None,
        prompt_pool: Any = None,
        rollout_publisher: Any = None,
    ) -> None:
        self.journal, self.store, self.admission, self.sampler, self._params = journal, store, admission, sampler, params
        self.folder, self.publisher, self.pins, self.head = folder, publisher, pins, head or HeadPublish()
        self.state: State = replay(journal.records)
        self.pool, self.prompt_pool = pool, prompt_pool
        self.rollout_publisher = rollout_publisher
        self._recite_cache: tuple[tuple[str, ...], PoolIndex] | None = None
        self._rotation: Any = None
        if pool is not None:
            if self.state.round is not None and pool.active_rotation is not None:
                self._rotation = pool.active_rotation
                # Restart reconstructs the exact table named by the open round.
                # It never calls pool.open and never rotates a second time.
                from .irt import IRTSampler
                from .pool_runtime import replay_rotation
                stored = json.loads(self.store.get(layout.irt_snapshot(self.state.round.snapshot_id)))
                source = stored
                if self._rotation.source_snapshot_id:
                    source = json.loads(self.store.get(layout.irt_snapshot(self._rotation.source_snapshot_id)))
                expected = replay_rotation(self.store, self.state.round.round_id, source, initial_ids=pool.initial_ids)
                if not expected["matches"]:
                    raise VerifyError("stored rotation does not recompute from its public inputs")
                self.sampler = IRTSampler(pool.active_rotation.active_ids, self.params, snapshot=stored,
                                         rotation=stored.get("rotation"))
        # HEAD_REVERTED is sufficient replay input: an old journal heals its stale IRT tag on load.
        if self.state.round is None and self.state.reverts:
            self._retag_irt(self.state.head.version_id, known_only=True)
        self.last_error = ""
        self._retry_at = 0
        self._verdicts: dict[str, Verdict] = {}  # admission's last check of the waiting files, for the public snapshot
        self._verdicts_at: int | None = None
        self._missing: frozenset[str] = frozenset()  # admission's last check: hotkeys with no object in the store
        self._final: frozenset[str] = frozenset()  # admission's last check: hotkeys whose verdict is final
        self._judged_valid: set[tuple[str, str]] | None = None  # (sha, params hash) pairs once valid; None: ledger unreadable
        self._valid_seen: set[tuple[str, str]] = set()  # the same pairs as judged valid by this process
        self._registrations: ChainSnapshot | None = None  # latest already-read chain view, for pending rows only
        self._stop_asked = False
        self._close_publish_pending = False
        self._waiting_for_seats: bool | None = None  # from the actual admission result; never inferred from batch_cap
        self._refused_at_open: set[RegKey] = set()  # definitive current-rule freeze refusals, reset for each open
        self._file_notes: dict[str, str] = {}  # what the log last said of each seat's file, by hotkey; this process only
        self._published: object = None  # what the last snapshot showed of the queue and its files
        self._published_at: int | None = None  # how many records the journal had at the last snapshot that reached the store
        self.overlap: Overlap | None = None  # ``run`` sets it for the order ``overlap``; None: each step in its turn (``serial``)
        self._pin()

    @property
    def params(self) -> Params:
        """The parameters pinned in the journal. Before the first start: the ones this process was given."""
        return self.state.params or self._params

    def _pin(self) -> None:
        if hasattr(self.admission, "params"):
            self.admission.params = self.params

    def _check_pins(self, not_started: str, first: str = "") -> None:
        """Stop before work that this box may not do: its image or its code is not what the parameters pin.

        The trainer makes the same check, but there it is too late: each
        refused training is a counted failure of a seat, and the next round
        opens at once. A box that differs from the pins would hold the whole
        queue in a few rounds, with nobody there. Here nothing has started,
        so nothing is counted, and ``run`` ends with a refusal.
        """
        if self.pins is None:
            return
        try:
            self.pins(self.params)
        except InfraError as exc:
            raise ConfigError(
                f"this box differs from the pinned digests, so {not_started}. The difference: {exc}. Nothing is counted for a seat. "
                f"Next: {first}the digest block, then set-params with the whole parameter file in which only the two digests are new "
                f"(set-params replaces every value: a key that the file does not hold goes back to its default), then start again"
            ) from None

    def _log(self, kind: str, data: dict[str, Any], now: int) -> None:
        apply(self.state, self.journal.append(kind, data, now))

    # ------------------------------------------------------------ the order ``overlap`` (afterking.py)

    def use_overlap(self, overlap: Overlap) -> None:
        """``run`` only: take the steps after a king out of the line. Every other command leaves the order as it is.

        The first kept steps are those that a ``run`` which stopped has possibly not made: the delete of what
        the last closed round left in ``pending/``, and the public files of the state as it is now.
        """
        self.overlap = overlap
        self._publish(int(time.time()))
        if self.state.rounds:
            last = self.state.rounds[-1].round_id
            overlap.keep(f"the delete of what round {last} left in pending/", lambda _: delete_pending(self.store, layout.pending_round_prefix(last)))
        overlap.keep("the public files at the start of run", self._publish, PUBLISH)

    def _after(self, step: str, work: Callable[[int], None], now: int, kind: str = "") -> None:
        """A step that the next open does not need. ``serial``: here, at ``now``. ``overlap``: after that open, while the box trains, at the time of then."""
        if self.overlap is None:
            with timed(step):
                work(now)
        else:
            self.overlap.keep(step, work, kind)

    def _kept_done(self, problems: Sequence[str]) -> None:
        if problems:
            self.last_error = f"after the open: {problems[-1]}"

    def _proven(self, wait: bool) -> None:
        """``overlap``: stop with ``HeadLost`` when the local head did not read back as the fold wrote it."""
        if self.overlap is not None and self.head.proven is not None:
            self.head.proven(wait)

    # ------------------------------------------------------------ bootstrap

    def bootstrap(
        self,
        genesis: GenesisSpec,
        base_files: Mapping[str, str],
        master_files: Mapping[str, str],
        now: int,
        v1: V1Import | None = None,
    ) -> HeadVersion:
        """Write the genesis head, and the state carried over from v1 if any. Only an empty journal accepts it."""
        if self.state.heads:
            raise V2Error("this journal already has a genesis; refusing to bootstrap again")
        manifest = HeadManifest(genesis_head(genesis, now), dict(base_files), dict(master_files), {})
        self._log(GENESIS, {"genesis": genesis.to_dict(), "manifest": manifest.to_dict()}, now)
        self._log(PARAMS_SET, {"params": self._params.to_dict()}, now)
        if v1 is not None:
            self._log(V1_IMPORTED, {"v1": v1.to_dict()}, now)
        self._sync_pointer()
        self._publish(now)
        return manifest.head

    def set_params(self, params: Params, now: int) -> None:
        """Operator action: pin new parameters. Refused while a round is open, because a round pins one set.

        One case is allowed in a round: the round is decided, and only the
        image and code digests change. Training, scoring and judging are done
        then; the digests only say which code may do the fold that is left.
        Without this, a fix to the fold code could never finish the round.
        """
        record = self.state.round
        if record is not None:
            old = self.params.recipe
            same = dataclasses.replace(params, recipe=dataclasses.replace(params.recipe, image_digests=old.image_digests, code_digest=old.code_digest))
            if record.decision is None or same != self.params:
                raise V2Error("a round is open; set the parameters when it has closed (a decided round takes new digests only)")
        if not self.state.heads:
            raise V2Error("the journal has no genesis yet; give the parameters to bootstrap")
        if params.sprt != self.params.sprt:
            if params.sprt and self.state.pending_king is not None:
                raise V2Error("the SPRT mode cannot be turned on while a crown is pending; wait for a round close that "
                              "leaves no pending crown")
            if record is not None:
                raise V2Error("the SPRT mode is turned on or off between rounds only")
        elif params.sprt_decision_changed(self.params):
            if record is not None:
                raise V2Error("the SPRT test, tau, alpha, beta or round limit change between rounds only")
            if self.state.pending_king is not None:
                raise V2Error("the SPRT test, tau, alpha, beta or round limit cannot change while a crown is pending; wait "
                              "for a round close that leaves no pending crown")
        if params.queue_drop_at_turn != self.params.queue_drop_at_turn:
            if record is not None:
                raise V2Error("the queue drop mode is turned on or off between rounds only")
            if self.state.pending_king is not None:
                raise V2Error("the queue drop mode cannot change while a crown is pending; wait for a round close that leaves no pending crown")
        self._log(PARAMS_SET, {"params": params.to_dict()}, now)
        # set-params runs in its own process, but a controller may also keep
        # running (the loop uses this method between rounds). Keep its live
        # sampler and rotation inputs in step with the newly pinned params;
        # otherwise the next open can seal an old-rule draw under a new hash.
        if self.pool is not None:
            self.pool.params = params
        from .irt import IRTSampler
        if isinstance(self.sampler, IRTSampler):
            snapshot = stored_irt_snapshot(self.store, self.state) or self.sampler.public_snapshot()
            self.sampler = IRTSampler(tuple(snapshot["tasks"]), params, snapshot=snapshot,
                                      rotation=snapshot.get("rotation"))
        self._pin()
        self._publish(now)

    def sync_registrations(self, chain: ChainSnapshot, now: int, force: bool = False) -> SyncPlan:
        """Bring the queue in line with the chain. A suspicious read is refused unless ``force``."""
        state = self.state
        plan = plan_sync(state.queue, state.served_regs, state.served_hotkeys, chain, self.params.netuid, self.params.burn_uid, force=force)
        # No new chain read, second queue, or extra publication. The normal publish cadence uses this
        # already-validated snapshot; registrations seated by this sync are waiting, not pending.
        self._registrations = chain
        if not plan.empty:
            data = {
                "block": chain.block,
                "added": [reg.to_dict() for reg in plan.added],
                "removed": [list(key) for key in plan.removed],
                "rehotkeyed": [reg.to_dict() for reg in plan.rehotkeyed],
            }
            self._log(REGISTRATIONS_SYNCED, data, now)
        return plan

    def release_seat(self, key: tuple[int, int], now: int) -> None:
        """Operator action: let a held seat take a turn again."""
        self._log(SEAT_RELEASED, {"key": list(key)}, now)

    def front_seats(self, keys: Sequence[tuple[int, int]], reason: str, now: int) -> None:
        """Operator action, between rounds only: waiting seats go to the front and are no longer demoted. Nothing is charged or counted."""
        if self.state.round is not None:
            raise V2Error(f"round {self.state.round.round_id} is open; seats go to the front only between rounds")
        missing = [key for key in keys if key not in self.state.queue]
        if missing or not keys or not reason.strip():
            raise V2Error(f"no seat went to the front: it needs a reason and seats of the queue (not in the queue: {missing})")
        self._log(SEATS_FRONTED, {"keys": [list(key) for key in keys], "reason": reason}, now)

    def requeue_seats(self, regs: Sequence[Registration], reason: str, now: int) -> None:
        """Operator action, between rounds only: put dropped seats back in registration order and clear their requeue ban.

        Nothing is charged or counted. Each seat must be a served, dropped registration that is not already
        in the queue. It returns as a normal-zone seat (not demoted, not at the front).
        """
        if self.state.round is not None:
            raise V2Error(f"round {self.state.round.round_id} is open; seats are requeued only between rounds")
        if not regs or not reason.strip():
            raise V2Error("no seat was requeued: it needs a reason and the dropped registrations")
        seen: set[RegKey] = set()
        for reg in regs:
            key = reg.key
            if key in seen:
                raise V2Error(f"no seat was requeued: seat {key} is named twice")
            seen.add(key)
            if key not in self.state.served_regs:
                raise V2Error(f"no seat was requeued: seat {key} was not served")
            if key in self.state.queue:
                raise V2Error(f"no seat was requeued: seat {key} is already in the queue")
            dropped = [row for row in self.state.queue_dropped if row.get("uid") == reg.uid and row.get("registration_block") == key[1]]
            if not dropped:
                raise V2Error(f"no seat was requeued: seat {key} has no drop history")
            if any(row.get("hotkey") != reg.hotkey for row in dropped):
                raise V2Error(f"no seat was requeued: seat {key} does not match its drop history")
        self._log(SEATS_REQUEUED, {"seats": [reg.to_dict() for reg in regs], "reason": reason.strip()}, now)

    # ------------------------------------------------------------ duplicate evidence (outside replayed State)

    def _dedup_note(self, text: str) -> None:
        print(f"round {self.state.round.round_id if self.state.round else '(open)'}: {text}", file=sys.stderr, flush=True)

    def _update_first_seen(self, verdicts: Mapping[str, Verdict], now: int) -> None:
        """Only absent SHAs are appended. Waiting files at deployment all receive this first check's UTC time."""
        try:
            raw = json.loads(self.store.get(layout.DEDUP_FIRST_SEEN))
        except KeyError:
            raw = {}
        except (ValueError, TypeError) as exc:
            # A known malformed local ledger can be rebuilt, retaining every valid row it still contains.
            self._dedup_note(f"first-seen ledger is malformed ({type(exc).__name__}); rebuilding valid rows")
            raw = {}
        except Exception as exc:
            # With the old values unavailable, replacing the object could overwrite them. Do not write at all.
            self._dedup_note(f"first-seen ledger cannot be read ({type(exc).__name__}); leaving it unchanged")
            return
        if not isinstance(raw, dict):
            self._dedup_note("first-seen ledger is not an object; rebuilding valid rows")
            raw = {}
        found = {
            sha: {"hotkey": row["hotkey"], "first_seen_unix": row["first_seen_unix"]}
            for sha, row in raw.items()
            if is_sha256(sha) and isinstance(row, dict)
            and isinstance(row.get("hotkey"), str) and type(row.get("first_seen_unix")) is int
        }
        changed = len(found) != len(raw)
        for hotkey, verdict in sorted(verdicts.items()):
            if verdict.valid and verdict.batch_sha256 and verdict.batch_sha256 not in found:
                found[verdict.batch_sha256] = {"hotkey": hotkey, "first_seen_unix": now}
                changed = True
        if changed:
            try:
                self.store.put(layout.DEDUP_FIRST_SEEN, canonical_json(found))
            except Exception as exc:
                # This private evidence is optional; its cache outage cannot reject an otherwise valid file.
                self._dedup_note(f"first-seen ledger cannot be written ({type(exc).__name__}); using queue ties")

    def _update_judged_valid(self, verdicts: Mapping[str, Verdict], now: int) -> set[tuple[str, str]] | None:
        """The (batch_sha256, params_hash) pairs once judged valid, after this check's valid pairs are appended.

        The ledger is private and only appended, like the first-seen ledger, and it never blocks a round. When
        it cannot be read, or is malformed, it is not written and None is returned: the squat and drop rules then
        move no seat for a not-valid verdict at this open. A failed write keeps the pairs read and this process's
        pairs. A sha is protected under every later parameters hash.
        """
        params_hash = self.params.params_hash
        current = {(v.batch_sha256, params_hash) for v in verdicts.values() if v.valid and is_sha256(v.batch_sha256)}
        self._valid_seen |= current
        known = append_judged_valid(self.store, self._valid_seen, now, note=self._dedup_note)
        if known is None:
            return None
        return known | self._valid_seen

    def _first_seen(self) -> dict[str, int]:
        try:
            raw = json.loads(self.store.get(layout.DEDUP_FIRST_SEEN))
            if not isinstance(raw, dict):
                raise ValueError("not an object")
            return {sha: row["first_seen_unix"] for sha, row in raw.items()
                    if is_sha256(sha) and isinstance(row, dict) and type(row.get("first_seen_unix")) is int}
        except KeyError:
            return {}
        except Exception as exc:
            # Never fail closed to a fabricated timestamp. Ignore the private cache; stage A gives missing
            # entries one post-deployment check time and queue_pos breaks their ties.
            self._dedup_note(f"first-seen ledger is unusable ({type(exc).__name__}); using queue-position ties")
            return {}

    def _rollout_hashes(self, batch_sha256: str, frozen_uri: str = "") -> frozenset[str] | None:
        try:
            key = layout.dedup_rollout_hashes(batch_sha256)
            if self.store.exists(key):
                try:
                    raw = json.loads(self.store.get(key))
                    if isinstance(raw, list) and raw and len(set(raw)) == len(raw) and all(is_sha256(value) for value in raw):
                        return frozenset(raw)
                except (ValueError, TypeError):
                    pass  # rebuild a damaged disposable cache from the frozen bytes
            if not frozen_uri or not self.store.exists(frozen_uri):
                return None
            raw = self.store.get(frozen_uri)
            if sha256_hex(raw) != batch_sha256:
                raise VerifyError("frozen batch does not match its sha256 during duplicate detection")
            hashes = normalized_rollouts(raw)
            if hashes:
                try:
                    self.store.put(key, canonical_json(sorted(hashes)))
                except Exception as exc:
                    self._dedup_note(f"rollout-hash cache cannot be written ({type(exc).__name__}); using uncached evidence")
            return hashes
        except Exception as exc:
            # Exact batch-sha comparison still runs. Only this optional normalized-set evidence becomes unknown.
            self._dedup_note(f"rollout evidence for {batch_sha256[:SHA_SHOWN]} is unavailable ({type(exc).__name__}); exact SHA remains")
            return None

    def _past_king_batches(self, first_seen: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
        """Every payout-window winner's durable batch evidence, including after head folds.

        HEAD_APPLIED journals the applied manifest. Its LoRARef survives both a later fold and eviction of
        bounded public round history. Missing public batch bytes remove only rollout evidence, never exact SHA.
        """
        first_seen = self._first_seen() if first_seen is None else first_seen
        manifests = {manifest.head.version_id: manifest for manifest in self.state.manifests.values()}
        refs = {}
        for king in payees(self.state.kings, self.params.kings_window):
            manifest = manifests.get(king.head_version_id)
            if manifest is None:
                self._dedup_note(f"past king {king.round_id}: applied manifest is unavailable; comparison fails open")
                continue
            for ref in manifest.head.loras:
                if ref.round_id == king.round_id:
                    refs[king.round_id] = king, ref
                    break
            else:
                self._dedup_note(f"past king {king.round_id}: no matching LoRARef; comparison fails open")
        out = []
        for round_id, (king, ref) in refs.items():
            uri, hashes = layout.winner_batch(round_id), None
            try:
                frozen = self.store.get(uri)
                if sha256_hex(frozen) == ref.batch_sha256:
                    hashes = self._rollout_hashes(ref.batch_sha256, uri)
                else:
                    self._dedup_note(f"past king {round_id}: public batch SHA differs; rollout comparison fails open")
            except (KeyError, InfraError, VerifyError) as exc:
                self._dedup_note(f"past king {round_id}: no usable rollout bytes ({type(exc).__name__}); exact SHA remains")
            out.append({"round_id": round_id, "uid": king.uid, "hotkey": king.hotkey,
                        "batch_sha256": ref.batch_sha256,
                        "first_seen_unix": first_seen.get(ref.batch_sha256, 0), "rollouts": hashes})
        return out

    def _stage_a(self, entries: tuple[Entry, ...], now: int):
        if not self.params.dedup_enabled:
            return list(entries), [], [], self._first_seen()
        first = self._first_seen()
        # A valid file could be frozen without this process observing its verdict; its first check is now.
        missing = [entry.batch.hotkey for entry in entries if entry.batch.batch_sha256 not in first]
        if missing:
            self._update_first_seen({hotkey: Verdict(hotkey, True, batch_sha256=entry.batch.batch_sha256)
                                     for entry in entries for hotkey in [entry.batch.hotkey]
                                     if entry.batch.batch_sha256 not in first}, now)
            first = self._first_seen()
        hashes = {}
        for entry in entries:
            try:
                hashes[entry.batch.batch_sha256] = self._rollout_hashes(
                    entry.batch.batch_sha256, entry.batch.uri
                )
            except Exception as exc:
                self._dedup_note(
                    f"rollout evidence for queue_pos {entry.queue_pos} failed open "
                    f"({type(exc).__name__}); exact SHA remains"
                )
                hashes[entry.batch.batch_sha256] = None
        try:
            kept, king_drops, king_clusters = cluster_past_kings(
                entries, first, hashes, self._past_king_batches(first), self.params
            )
        except Exception as exc:
            self._dedup_note(f"past-king comparison failed open ({type(exc).__name__}); no past-king drops")
            kept, king_drops, king_clusters = list(entries), [], []
        try:
            kept, drops, clusters = cluster_entries(kept, first, hashes, self.params)
        except Exception as exc:
            self._dedup_note(f"stage A comparison failed open with no drops ({type(exc).__name__})")
            return list(entries), [], [], first
        return kept, king_drops + drops, king_clusters + clusters, first

    # ------------------------------------------------------------ open

    def _parent_slot(self) -> ParentEval | None:
        if not self.params.confirm_next_round or self.state.pending_king is None:
            return None
        pending = self.state.pending_king
        if pending.deferred:
            # merge_after_confirm: the slot scores the crown's folded candidate against this round's unchanged head.
            return ParentEval(pending, pending.candidate if pending.parent_version_id == self.state.head.version_id else None)
        # A missing manifest is an explicit unscoreable parent, not a reason to block this round's candidates.
        return ParentEval(pending, self.state.manifests.get(pending.parent_version_id))

    def _training_task_exclusions(self, parent: ParentEval | None) -> frozenset[str]:
        """Map the previous winner's real batch prompts to current pool ids. Bad/unmapped prompts never block open."""
        if parent is None or not self.params.confirm_next_round:
            return frozenset()
        pending = parent.pending
        return self._batch_task_exclusions(layout.winner_batch(pending.crown_round_id), pending.batch_sha256)

    def _batch_task_exclusions(self, key: str, batch_sha256: str) -> frozenset[str]:
        try:
            raw = self.store.get(key)
            if sha256_hex(raw) != batch_sha256:
                raise VerifyError("the pending crown's winner batch does not match its batch sha256")
            body = json.loads(raw)
            if body.get("version") not in FORMATS:
                raise ValueError("not an affine batch file")
            if body.get("version") == "affine-batch-v4":
                stages = body.get("stages")
                if not isinstance(stages, list):
                    raise ValueError("a v4 file has no stages")
                prompts = [row[name] for stage in stages if isinstance(stage, dict)
                           for key, name in (("groups", "prompt"), ("sft", "prompt"))
                           for row in stage.get(key, [])
                           if isinstance(row, dict) and isinstance(row.get(name), str)]
            else:
                if not isinstance(body.get("groups"), list):
                    raise ValueError("not an affine-batch-v1/v2/v3 groups file")
                prompts = [group["prompt"] for group in body["groups"]
                           if isinstance(group, dict) and isinstance(group.get("prompt"), str)]
        except Exception as exc:  # exclusion is best-effort; parent scoring still fails closed independently
            print(f"round open: pending training-prompt exclusion unavailable ({type(exc).__name__})", file=sys.stderr, flush=True)
            return frozenset()
        pool = self.prompt_pool or self.pool
        mapper = getattr(pool, "task_for_prompt", None)
        if mapper is None:
            return frozenset()
        excluded = set()
        for prompt in prompts:
            try:
                task = mapper(prompt)
                if task is not None:
                    excluded.add(task.task_id)
            except Exception:  # one unmapped/retired prompt never prevents round open
                continue
        return frozenset(excluded)

    def _freeze(self, reg: Registration, round_id: str) -> FrozenBatch | None:
        batch = self.admission.freeze(reg, round_id)
        if batch is None:
            return None
        try:
            self.params.recipe.for_miner(batch.train)
            refused = "" if batch.hotkey == reg.hotkey else "the hotkey test: the batch names another hotkey"
        except BatchRejected as exc:
            refused = f"the recipe step: {' '.join(str(exc).split())}"
        if not refused:
            return batch
        read = f"{batch.batch_sha256[:SHA_SHOWN]} valid, then refused by {refused}"
        checked = self._verdicts.get(reg.hotkey)
        same = checked.batch_sha256 == batch.batch_sha256 if checked is not None and checked.batch_sha256 else None
        print(freeze_log(reg.uid, round_id, verdict_note(checked), read, same), file=sys.stderr, flush=True)
        self._refused_at_open.add(reg.key)
        return None

    def check_files(self, now: int) -> Mapping[str, Verdict]:
        """Admission's verdict on the stored file of every waiting seat, kept for the public snapshot.

        It reads every waiting file from the store. So it runs before a round's
        lease starts or between rounds, never inside a round's time.
        """
        seats = [(seat.reg.uid, seat.reg.hotkey) for seat in waiting(self.state.queue)]
        verdicts = dict(self.admission.verdicts([hotkey for _, hotkey in seats]))
        lines, self._file_notes = verdict_log(seats, verdicts, self._file_notes, now)
        print("\n".join(lines), file=sys.stderr, flush=True)
        self._verdicts, self._verdicts_at = verdicts, now
        self._missing = frozenset(getattr(self.admission, "missing_hotkeys", frozenset()))
        self._final = frozenset(getattr(self.admission, "final_hotkeys", frozenset()))
        self._update_first_seen(verdicts, now)
        self._judged_valid = self._update_judged_valid(verdicts, now)
        self._write_run_verdicts(verdicts, now)
        return verdicts

    def _write_run_verdicts(self, verdicts: Mapping[str, Verdict], now: int) -> None:
        """Keep this check's public verdict fields beside the journal, so the queue refresh shows the same verdicts."""
        from .queue_refresh import run_verdicts_path, write_run_verdicts

        path = getattr(self.journal, "path", None)
        if path is None:
            return
        try:
            write_run_verdicts(run_verdicts_path(Path(path).parent), verdicts, now)
        except Exception as exc:
            print(f"run verdicts sidecar cannot be written ({type(exc).__name__})", file=sys.stderr, flush=True)

    def open_round(
        self, now: int, entropy: str | Callable[[], str], boxes: Sequence[str] = ("box-0",), clock: Callable[[], int] | None = None
    ) -> list[RoundTicket]:
        """Start a round with the seats that are ready now. Returns no ticket when nothing can start.

        With ``clock``, the lease time is read after the waiting files are read
        and checked, so that work does not use the round's time limit.

        ``entropy`` as a call is read after the batches of the round are frozen, so the value is not
        older than the files that it draws tasks for.
        """
        state, params = self.state, self.params
        self._refused_at_open = set()
        if state.round is not None:
            raise V2Error("a round is already open")
        if not params.recipe.image_digests:
            raise ConfigError("no worker image is pinned in the recipe; refusing to open a round")
        if fold_due(state.head, params) or now < self._retry_at:
            return []
        if state.failed_leases and now < state.last_failure_at + params.apply_retry_s:
            return []
        started = time.monotonic()
        with timed("open: the check of the waiting files"):
            verdicts = self.check_files(now)
        moved = [] if params.queue_drop_at_turn else squat_trim(state.queue, verdicts, now, state.turns_last_day(now), params.squat_min_wait_s, params.squat_age_factor,
                           missing=self._missing, final=self._final, judged_valid=self._judged_valid, params_hash=params.params_hash)
        restored = restore_valid(state.queue, verdicts)
        if set(moved) & set(restored):
            raise V2Error(f"a seat would be moved back and restored in one open: {sorted(set(moved) & set(restored))}")
        if moved:
            self._log(SEATS_DEMOTED, {"keys": [list(key) for key in moved]}, now)
        if restored:
            self._log(SEATS_RESTORED, {"keys": [list(key) for key in restored], "reason": "valid file at the open check"}, now)
        round_id = f"r{state.round_seq + 1:06d}"
        cleanup = (cleanup_drops(state.queue, verdicts, missing=self._missing, final=self._final, judged_valid=self._judged_valid,
                                params_hash=params.params_hash) if params.queue_drop_at_turn and not state.queue_cleanup_done else [])
        # SPRT: carried entries take the first seats, highest score first; the queue fills the rest exactly as before.
        carried = self._admit_carried(round_id, now) if params.sprt else ()
        seats = [Entry(pos, c.reg, c.batch) for pos, c in enumerate(carried)]
        picked = select_round(state.queue, verdicts, lambda reg: self._freeze(reg, round_id), params.batch_cap - len(seats),
                              **({"skip_hotkeys": {c.hotkey for c in carried}, "first_pos": len(seats)} if params.sprt else {}),
                              **({"drop_at_turn": True, "missing": self._missing, "final": self._final,
                                  "judged_valid": self._judged_valid, "params_hash": params.params_hash,
                                  "refused": self._refused_at_open.__contains__} if params.queue_drop_at_turn else {}))
        pending_cleanup, pending_walk = [], []
        if params.queue_drop_at_turn:
            # No state is changed by selection or cleanup until a round is definitely written.
            pending_cleanup = [row for row in cleanup if row[0] not in {c.reg.key for c in carried}]
            cleanup_keys = {key for key, _ in cleanup}
            pending_walk = [row for row in picked.dropped if row[0] not in cleanup_keys]
        def journal_drops() -> None:
            if not params.queue_drop_at_turn:
                return
            for rows, flag in ((pending_cleanup, True), (pending_walk, False)):
                if flag and state.queue_cleanup_done:
                    continue
                if not flag and not rows:
                    continue
                self._log(SEATS_DROPPED, {"keys": [list(key) for key, _ in rows],
                                          "reasons": {f"{key[0]},{key[1]}": reason for key, reason in rows},
                                          "round_id": round_id, "cleanup": flag}, now)
        self._waiting_for_seats = len(seats) + len(picked.entries) < params.n_min_start
        if len(seats) + len(picked.entries) < params.n_min_start:
            return []
        parent = self._parent_slot()
        excluded = self._training_task_exclusions(parent)
        # Stage A: immediately after freeze and before entropy, tickets and any training GPU work.
        # Carried entries passed it in their first round; only the new queue seats run it.
        with timed(f"dedup stage A of {round_id}"):
            kept, duplicate_rows, duplicate_clusters, first_seen = self._stage_a(picked.entries, now)
        picked = dataclasses.replace(picked, entries=(*seats, *kept))
        if len(picked.entries) < params.n_min_start and not seats:
            if duplicate_rows:
                # No undersized ticket: charge the copies, return genuine survivors to the front, and preserve the
                # ordinary ROUND_CLOSED accounting. This also closes an all-past-king selection with no lease.
                head = state.head
                uncharged = tuple(EntryDecision(entry.queue_pos, entry.reg.uid, entry.reg.hotkey,
                                                entry.reg.registration_block, entry.batch.batch_sha256, ENTRY_NO_DECISION,
                                                reason="fewer than n_min_start genuine entries remained after duplicate removal")
                                  for entry in picked.entries)
                rows = tuple(sorted((*duplicate_rows, *uncharged), key=lambda row: row.queue_pos))
                decision = duplicate_decision(head.version_id, round_id, rows)
                record = RoundRecord(round_id, head.version_id, params.params_hash, params.recipe_id, "", "", 0,
                                     now, (), picked.skipped, decision, duplicate_decisions=tuple(duplicate_rows),
                                     duplicate_clusters=tuple(duplicate_clusters), first_seen=first_seen,
                                     parent=parent, excluded_training_prompts=len(excluded), **self._sprt_open(params))
                journal_drops()
                self._log(ROUND_OPENED, {"round": record.to_dict()}, now)
                self._close(NULL, [], now)
                return []
            return []
        if callable(entropy):
            entropy = entropy()
        if clock is not None:
            now = clock()  # the lease starts here
        head = state.head
        # A reverted head must own the masses before the draw or its journal record exists.
        retagged = self._retag_irt(head.version_id, known_only=True) if state.reverts else False
        # Replay may already have healed the table; rotation must not fall back to its stale stored source.
        from .irt import IRTSampler
        live = self.sampler.public_snapshot() if isinstance(self.sampler, IRTSampler) else {}
        retagged_source = state.reverts and live.get("head_version_id") == head.version_id and live.get("snapshot_id") != state.snapshot_id
        rotation = None
        if self.pool is not None:
            snapshot = live if retagged_source else stored_irt_snapshot(self.store, state)
            if snapshot is None:
                snapshot = self.sampler.public_snapshot()
            self._rotation, self.sampler, rotation = self.pool.open_and_publish(round_id, snapshot, state, retagged_source=retagged_source)
            if snapshot.get("snapshot_id"):
                self.store.put(layout.irt_snapshot(snapshot["snapshot_id"]), canonical_json(to_jsonable(snapshot)))
        round_seed = make_round_seed(round_id, head.version_id, entropy)
        # No pending crown: retain the original three-argument call and byte-for-byte draw behavior.
        draw = (self.sampler.draw(head, round_seed, params.n_tasks, excluded) if parent is not None
                else self.sampler.draw(head, round_seed, params.n_tasks))
        # The gate draw above is unchanged. Anchors are additional tasks, chosen from the same round seed.
        draw = self._with_anchors(draw, excluded)
        self._store_snapshot(draw.snapshot_id)
        tickets, leases = [], []
        for index, block in enumerate(split_among_boxes(picked.entries, len(boxes))):
            ticket = RoundTicket(round_id, f"{round_id}-l{index}", boxes[index], head, params, draw, block, now, now + params.lease_timeout_s, parent=parent)
            put_record(self.store, layout.ticket(round_id, ticket.lease_id), ticket)
            tickets.append(ticket)
            leases.append(Lease(ticket.lease_id, ticket.box_id, now, ticket.expires_at, ticket.digest(), block))
        record = RoundRecord(
            round_id, head.version_id, params.params_hash, params.recipe_id, draw.round_seed, draw.snapshot_id,
            len(draw.task_ids) - len(draw.anchor_ids), now, tuple(leases), picked.skipped,
            rotation=rotation, anchor_ids=draw.anchor_ids, anchor_p=draw.anchor_p, duplicate_decisions=tuple(duplicate_rows), duplicate_clusters=tuple(duplicate_clusters),
            first_seen=first_seen, parent=parent, excluded_training_prompts=len(excluded),
            **self._sprt_open(params, carried),
        )
        data = {"round": record.to_dict()}
        if rotation is not None:
            data["rotation"] = rotation
        journal_drops()
        self._log(ROUND_OPENED, data, now)
        log_time(f"open: round {round_id} is open, {len(picked.entries)} seats. From the file check to here", started)
        self._after(f"open: the public files of round {round_id}", self._publish, now, PUBLISH)
        return tickets

    def _sprt_open(self, params: Params, carried: Sequence[Carried] = ()) -> dict[str, Any]:
        """SPRT fields of a round record at open: on, the seated carried entries and the drops not yet shown."""
        if not params.sprt:
            return {}
        return {"sprt": True, "carried": tuple(carried), "sprt_dropped": tuple(self.state.sprt_pending_drops),
                **({"sprt_mixture_tau": params.sprt_tau} if params.sprt_mixture else {})}

    def _admit_carried(self, round_id: str, now: int) -> tuple[Carried, ...]:
        """SPRT: the carried entries that take the first seats of this round, in seat order (highest score first).

        A carried entry whose pinned copy is missing or does not match its sha256, or that is over a lowered carry cap,
        is dropped, unpaid, with a public reason (one ``sprt_dropped`` record).
        """
        dropped, admitted = [], []
        for c in self.state.carried:
            try:
                ok = self.store.exists(c.batch.uri) and self.store.sha256(c.batch.uri) == c.batch_sha256
            except Exception:  # noqa: BLE001 - any read failure of the pinned copy drops the entry
                ok = False
            reason = ("dropped: its pinned batch copy is missing or does not match its sha256" if not ok else
                      f"dropped: {sprt.OVER_CAP}" if len(admitted) >= self.params.sprt_carry_cap else "")
            if reason:
                dropped.append({"uid": c.uid, "hotkey": c.hotkey, "registration_block": c.reg.registration_block,
                                "status": sprt.DROPPED, "reason": reason})
            else:
                admitted.append(c)
        if dropped:
            self._log(SPRT_DROPPED, {"round_id": round_id, "rows": dropped}, now)
        return tuple(admitted)

    def _sprt_round(self, record: RoundRecord) -> SprtRound | None:
        """SPRT inputs of a round, from its record only: each carried seat's first round and running evidence."""
        if not record.sprt:
            return None
        positions = {entry.reg.key: entry.queue_pos for lease in record.leases for entry in lease.entries}
        return SprtRound(record.round_id, {positions[c.reg.key]: (c.first_round_id, sprt_track(self.state, c)) for c in record.carried})

    def _settle_sprt(self, record: RoundRecord, outcome: str, now: int, reason: str) -> None:
        """SPRT: journal the round's settlement once, before the close: every tracked entry's outcome and so the carried
        set. A new entry that carries gets a private pinned copy of its frozen batch first. No decision (or an abandoned
        apply): every carried entry missed the round and keeps its score."""
        if not record.sprt or record.sprt_settled is not None:
            return
        decision = record.decision
        seats = {entry.queue_pos: entry for lease in record.leases for entry in lease.entries}
        before = {c.reg.key: c for c in record.carried}
        infra = decision is None or outcome == ABANDONED or decision.n_tasks == 0
        why = public_text(reason or (decision.reason if decision is not None else "") or "no decision")
        if infra:
            positions = {entry.reg.key: pos for pos, entry in seats.items()}
            rows = [sprt.outcome_row(o) for o in sprt.no_decision(
                [(positions[c.reg.key], c.first_round_id, sprt_track(self.state, c)) for c in record.carried], why, self.params.sprt_config())]
        else:
            rows = [dict(row) for row in decision.sprt]
        full = []
        for row in rows:
            seat = seats[row["queue_pos"]]
            old = before.get(seat.reg.key)
            uri = old.batch.uri if old is not None else seat.batch.uri
            if old is None and row["status"] in sprt.ALIVE:
                uri = layout.carried_batch(record.round_id, seat.reg.hotkey)
                try:
                    self.store.copy(seat.batch.uri, uri)
                    if self.store.sha256(uri) != seat.batch.batch_sha256:
                        raise VerifyError("the pinned copy does not match its sha256")
                except Exception as exc:  # noqa: BLE001 - the next open drops an entry whose pinned copy is bad
                    print(f"carried entry of {record.round_id}: seat {row['queue_pos']} pinned copy failed ({type(exc).__name__})",
                          file=sys.stderr, flush=True)
            track = sprt.row_track(row)
            full.append({**row, "uid": seat.reg.uid, "hotkey": seat.reg.hotkey, "registration_block": seat.reg.registration_block,
                         "batch_sha256": seat.batch.batch_sha256, "uri": uri,
                         "first_round_id": old.first_round_id if old is not None else record.round_id,
                         "pooled_delta": track.pooled_delta, "pooled_se": track.pooled_se})
        self._log(SPRT_SETTLED, {"round_id": record.round_id, "infra": infra, "reason": why if infra else "", "rows": full}, now)

    def _with_anchors(self, draw: Draw, excluded: frozenset[str]) -> Draw:
        """Add the round's anchors (``sn120_v2.anchors``) to the gate draw. Off, or without a pool: the draw itself."""
        params = self.params
        if params.anchor_n <= 0 or self.pool is None or self._rotation is None:
            return draw
        rotation = self._rotation
        history = rotation.reserve_history or {}
        guard = getattr(self.pool, "guard", None)

        def resolvable(task_id: str) -> bool:
            try:
                self.pool.task(task_id)
            except Exception:  # noqa: BLE001 - a body the catalog cannot resolve is never an anchor
                return False
            return True

        records = eligible_records(
            rotation.retired_archive, rotation.retired_ledger, rotation.active_ids, params,
            withdrawn=[str(row.get("id")) for row in history.get("withdrawn", ())],
            rejected=tuple(guard.rejects) if guard is not None else (),
            reserve=history.get("queue", ()), exclude=set(excluded) | set(draw.task_ids), resolvable=resolvable,
        )
        chosen = select(records, draw.round_seed, params)
        return interleave(draw, chosen, [records[task] for task in chosen])

    def _ticket(self, record: RoundRecord, lease: Lease) -> RoundTicket:
        ticket = get_record(self.store, layout.ticket(record.round_id, lease.lease_id), RoundTicket)
        if ticket.digest() != lease.ticket_digest:
            raise VerifyError(f"the stored ticket of lease {lease.lease_id} does not match the journal")
        return ticket

    def tickets(self) -> list[RoundTicket]:
        """Tickets of the leases that are still open. Use it to hand work out again after a restart."""
        record = self.state.round
        return [self._ticket(record, lease) for lease in record.leases if lease.status == "open"] if record else []

    # ------------------------------------------------------------ results

    def submit_result(self, result: BoxResult, now: int) -> None:
        """Accept one box's sealed result. A result that fails any check raises and changes nothing."""
        record = self.state.round
        if record is None or record.round_id != result.round_id or record.decision is not None:
            raise LeaseError("no open round is waiting for this result")
        lease = next((l for l in record.leases if l.lease_id == result.lease_id), None)
        key = layout.sealed_result(record.round_id, result.lease_id)
        if lease is None or lease.status != "open" or self.store.exists(key):
            raise LeaseError("this lease is unknown, has failed, or already has a result")
        if now >= lease.expires_at:
            raise LeaseError("the lease has expired; a late result is never used")
        if record.head_version_id != self.state.head.version_id:
            raise HeadMismatchError("the round's head is no longer the current head")
        check_result(self._ticket(record, lease), result)
        put_record(self.store, key, result)
        self._settle(now)

    def fail_lease(self, lease_id: str, reason: str, now: int) -> None:
        """Record that a box failed. Its seats go back to the front of the queue, not charged."""
        record = self.state.round
        if record is None or record.decision is not None:
            raise LeaseError("no open round has a running lease")
        self._log(LEASE_FAILED, {"round_id": record.round_id, "lease_id": lease_id, "reason": reason}, now)
        self._settle(now)

    def _lease_failures(self) -> str:
        """Why the leases of the open round failed, from the journal: the note of a round that closes with no box result."""
        reasons: list[str] = []
        for item in reversed(self.journal.records):
            if item.kind == LEASE_FAILED and item.data["reason"] not in reasons:
                reasons.insert(0, item.data["reason"])
            if item.kind == ROUND_OPENED:
                break
        return "; ".join(reasons)

    def _leases(self, record: RoundRecord, status: str) -> Leases:
        pairs = []
        for lease in record.leases:
            key = layout.sealed_result(record.round_id, lease.lease_id)
            if lease.status == status and self.store.exists(key):
                pairs.append((self._ticket(record, lease), get_record(self.store, key, BoxResult)))
        return pairs

    def _settle(self, now: int) -> None:
        record = self.state.round
        if record is None or record.decision is not None:
            return
        open_leases = [lease for lease in record.leases if lease.status == "open"]
        pairs = self._leases(record, "open")
        if len(pairs) < len(open_leases):
            return
        if not pairs:
            if record.duplicate_decisions:
                # Preserve charged duplicates when every training lease failed. Any genuine survivor gets the
                # ordinary no-decision seat semantics; a duplicate-only close has no survivor rows to add.
                survivors = [
                    EntryDecision(
                        entry.queue_pos, entry.reg.uid, entry.reg.hotkey, entry.reg.registration_block,
                        entry.batch.batch_sha256, ENTRY_NO_DECISION,
                        reason="no box result arrived before the round closed",
                    )
                    for lease in record.leases for entry in lease.entries
                ]
                rows = tuple(sorted((*record.duplicate_decisions, *survivors), key=lambda row: row.queue_pos))
                decision = duplicate_decision(record.head_version_id, record.round_id, rows, ())
                # A no-result settlement preserves lease-failure backoff in state._round_settled.
                self._log(ROUND_SETTLED, {"round_id": record.round_id, "decision": decision.to_dict(), "results": {}}, now)
                return self._close(NULL, [], now, self._lease_failures())
            return self._close(NO_DECISION, [], now, self._lease_failures())
        gates = self._crown_gates(pairs)
        sprt_round = self._sprt_round(record)
        sym = {"sprt_round": sprt_round} if sprt_round is not None else {}
        decision = decide(pairs, gates=gates, **sym)
        # The null-only first pass supplies exclusions. The second pass consumes stage-B evidence before
        # creating any candidate or choosing a winner. It is deterministic and replays from the journal.
        seats = {entry.queue_pos: entry for ticket, _ in pairs for entry in ticket.entries}
        artifacts = {entry.queue_pos: entry.lora for _, result in pairs for entry in result.entries
                     if entry.status == "scored" and entry.lora is not None}
        excluded = {entry.queue_pos for entry in decision.entries if entry.status == "null_update"}
        expected = {pos: train_seed(ticket.draw.round_seed, seats[pos].batch.batch_sha256, ticket.params.train_seed_scope)
                    for ticket, _ in pairs for pos in [entry.queue_pos for entry in ticket.entries]}
        drops, clusters = [], []
        try:
            if pairs[0][0].params.dedup_enabled:
                # This is the exact snapshot used by stage A, including entries with no stage-A cluster.
                first = record.first_seen
                with timed(f"dedup stage B of {record.round_id}"):
                    drops, clusters = stage_b(list(seats.values()), artifacts, first, pairs[0][0].params,
                                              self.store.get, expected, excluded, self._dedup_note)
                decision = decide(pairs, drops, clusters, gates=gates, **sym)
        except Exception as exc:  # a whole-stage error must never block or crash the round
            self._dedup_note(f"dedup stage B failed open with no drops: {type(exc).__name__}: {exc}")
            drops, clusters = [], []
            decision = decide(pairs, gates=gates, **sym)
        decision = dataclasses.replace(
            decision,
            entries=tuple(sorted((*decision.entries, *record.duplicate_decisions), key=lambda row: row.queue_pos)),
            duplicate_clusters=tuple(clusters),
        )
        results = {ticket.lease_id: result.digest() for ticket, result in pairs}
        self._log(ROUND_SETTLED, {"round_id": record.round_id, "decision": decision.to_dict(), "results": results}, now)
        self._finish(now)

    # ------------------------------------------------------------ anti-recitation and the KL ceiling

    def _recite_index(self) -> PoolIndex | None:
        """The usable active-pool index (cached per active set), or ``None`` when too little resolves."""
        pool = self.pool if self.pool is not None else self.prompt_pool
        if pool is None or not hasattr(pool, "task"):
            print("anti-recitation: unusable index (no active pool is loaded; active=0, resolved=0, skipped=0)",
                  file=sys.stderr, flush=True)
            return None
        ids = tuple(getattr(pool, "active_ids", None) or getattr(pool, "task_ids", ()))
        if not ids:
            print("anti-recitation: unusable index (active=0, resolved=0, skipped=0)", file=sys.stderr, flush=True)
            return None
        cached = self._recite_cache
        if cached is not None and cached[0] == ids:
            return cached[1]
        tasks, skipped = [], []
        for task_id in ids:
            try:
                task = pool.task(task_id)
                if task is None:
                    skipped.append(task_id)
                    continue
                tasks.append((task.task_id, task.problem, task.answer))
            except Exception:
                skipped.append(task_id)
        if skipped:
            shown = ", ".join(repr(task_id) for task_id in skipped[:20])
            more = f", ... ({len(skipped) - 20} more)" if len(skipped) > 20 else ""
            print(f"anti-recitation: unresolved task ids skipped "
                  f"(active={len(ids)}, resolved={len(tasks)}, skipped={len(skipped)}): {shown}{more}",
                  file=sys.stderr, flush=True)
        if not skipped:
            print(f"anti-recitation: index built (active={len(ids)}, resolved={len(tasks)}, skipped=0)",
                  file=sys.stderr, flush=True)
        if len(tasks) < math.ceil(0.9 * len(ids)):
            print(f"anti-recitation: unusable index (active={len(ids)}, resolved={len(tasks)}, "
                  f"skipped={len(skipped)})", file=sys.stderr, flush=True)
            return None
        index = PoolIndex(tasks)
        self._recite_cache = (ids, index)
        return index

    def _recite_check(self, raw: bytes, index: PoolIndex | None = None) -> str:
        """The anti-recitation failure text of one batch file, or ``""``. Raises on internal error."""
        index = index if index is not None else self._recite_index()
        if index is None:
            raise ConfigError("anti-recitation index is unusable")
        report = measure_batch(raw, index)
        print(f"anti-recitation: batch {sha256_hex(raw)[:SHA_SHOWN]}: {json.dumps(report.to_dict(), sort_keys=True)}",
              file=sys.stderr, flush=True)
        return recite_fail_reason(report, self.params.recite_max_share)

    def _crown_gates(self, pairs: Leases) -> dict[int, str]:
        """Queue positions whose frozen batch fails anti-recitation. Per-entry errors fail open; an unusable index does not."""
        params = pairs[0][0].params
        if params.recite_max_share <= 0:
            return {}
        index = self._recite_index()
        if index is None:
            reason = "anti-recitation index is unusable"
            return {seat.queue_pos: reason for ticket, result in pairs for seat in ticket.entries
                    if seat.queue_pos in {entry.queue_pos for entry in result.entries if entry.status == "scored"}}
        gates: dict[int, str] = {}
        for ticket, result in pairs:
            scored = {entry.queue_pos for entry in result.entries if entry.status == "scored"}
            for seat in ticket.entries:
                if seat.queue_pos not in scored:
                    continue
                try:
                    raw = self.store.get(seat.batch.uri)
                    if sha256_hex(raw) != seat.batch.batch_sha256:
                        raise VerifyError("frozen batch does not match its sha256")
                    reason = self._recite_check(raw, index)
                except Exception as exc:  # the check fails open; the rest of the decision is unchanged
                    print(f"anti-recitation: check of entry {seat.queue_pos} failed open ({type(exc).__name__}: {exc})",
                          file=sys.stderr, flush=True)
                    continue
                if reason:
                    gates[seat.queue_pos] = reason
        return gates

    def _pending_fails_checks(self, pending: Any) -> str:
        """``failed: ...`` when the pending crown's own batch or recorded KL fails the current checks, else ``""``."""
        params = self.params
        if params.max_kl_tok > 0:
            crowned = next((record for record in reversed(self.state.rounds) if record.round_id == pending.crown_round_id), None)
            winner = crowned.decision.winner if crowned is not None and crowned.decision is not None else None
            kl_tok = getattr(winner, "kl_tok", None) if winner is not None else None
            if kl_tok is not None and kl_tok > params.max_kl_tok:
                return f"failed: behaviour KL {kl_tok:.3g} nats/token is above max_kl_tok {params.max_kl_tok:g}"
        if params.recite_max_share > 0:
            index = self._recite_index()
            if index is None:
                return "failed: anti-recitation index is unusable"
            try:
                raw = self.store.get(layout.winner_batch(pending.crown_round_id))
                if sha256_hex(raw) != pending.batch_sha256:
                    raise VerifyError("the pending crown's winner batch does not match its batch sha256")
                reason = self._recite_check(raw, index)
            except Exception as exc:  # fails open: the ordinary confirmation runs
                print(f"anti-recitation: confirmation check failed open ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
                reason = ""
            if reason:
                return "failed: " + reason
        return ""

    # ------------------------------------------------------------ apply, fold, close

    def _resolve_confirmation(self, pairs: Leases, now: int) -> None:
        """Settle the previous crown once; under merge_after_confirm then revert a failed legacy crown (idempotent)."""
        merged = self._resolve_confirmation_once(pairs, now)
        if merged:
            self._publish_merged(now)
        self._revert_failed_legacy(now)

    def _publish_merged(self, now: int) -> None:
        """A confirmation merged a deferred crown: its stacked manifest is public, then the head moves in public."""
        stacked = self.state.manifests[self.state.head.parent_version_id]
        try:
            put_record(self.store, layout.head_manifest(stacked.head.version_id), stacked)
        except (InfraError, VerifyError) as exc:
            self.last_error = f"head manifest not published yet: {exc}"
        self._publish_head_now(now)

    def _revert_failed_legacy(self, now: int) -> None:
        """merge_after_confirm: a legacy crown (installed at its crown) that failed or had no decision leaves the head.

        Only while it is still the head tip. ``HEAD_REVERTED`` names the open round; the fast head publish follows.
        """
        record = self.state.round
        if record is None or record.confirmation is None or not self.params.merge_after_confirm:
            return
        target = record.confirmation.parent_version_id
        if legacy_revert_refusal(self.state, record.round_id, target):
            return
        reason = f"merge_after_confirm: the legacy crown of {record.confirmation.pending_round_id} was not confirmed ({record.confirmation.reason or 'failed'})"
        self._log(HEAD_REVERTED, {"from_version_id": self.state.head.version_id, "to_version_id": target, "reason": reason,
                                  "round_id": record.round_id}, now)
        self._sync_pointer()
        self._publish_head_now(now)

    def _resolve_confirmation_once(self, pairs: Leases, now: int) -> bool:
        """Settle the previous crown once, before this round can install another one. True when a deferred crown merged.

        Only sealed fresh r+1 outcomes are read here. In particular round r's winner_outcomes are never an input.
        Any absent/failed parent evidence is an explicit no_decision and leaves the installed head untouched.
        """
        record = self.state.round
        if record is None or record.confirmation is not None or self.state.pending_king is None:
            return False
        pending = self.state.pending_king
        if pending.crown_round_id == record.round_id:
            return False  # the crown's own close installs its pending slot; only the next round can settle it
        request = record.parent
        failed = self._pending_fails_checks(pending)
        if failed:
            confirmation = Confirmation(
                parent_version_id=pending.parent_version_id,
                pending_round_id=pending.crown_round_id,
                pending_uid=pending.uid,
                new_version_id=pending.new_version_id,
                excluded_training_prompts=record.excluded_training_prompts,
                reason=failed,
            )
            self._log(CONFIRMATION_RESOLVED, {"round_id": record.round_id, "confirmation": confirmation.to_dict()}, now)
            return False
        # No clean parent slot means no usable comparison: expire the old crown before any immediate new crown.
        if request is None or request.pending != pending:
            confirmation = Confirmation(
                parent_version_id=pending.parent_version_id,
                pending_round_id=pending.crown_round_id,
                pending_uid=pending.uid,
                new_version_id=pending.new_version_id,
                excluded_training_prompts=record.excluded_training_prompts,
                reason="no_decision: confirmation was disabled or the round did not pin the pending parent",
            )
            self._log(CONFIRMATION_RESOLVED, {"round_id": record.round_id, "confirmation": confirmation.to_dict()}, now)
            return False
        if pending.deferred and self.state.head.version_id != pending.parent_version_id:
            fields = dict(reason="no_decision: the head moved since the crown; its candidate was not tested on this head")
        elif pending.deferred and request.manifest is not None and request.manifest != pending.candidate:
            fields = dict(reason="no_decision: the confirming round pinned another candidate")
        elif not pending.deferred and request.manifest is not None and request.manifest.head.version_id != pending.parent_version_id:
            fields = dict(reason="no_decision: the confirming round pinned another parent head")
        else:
            fields: dict[str, Any] = dict(reason="no_decision: no fresh parent result arrived")
            if request.manifest is None:
                fields["reason"] = "no_decision: the pending crown's parent manifest is unavailable"
            usable = [(ticket, result) for ticket, result in pairs if ticket.parent == request and result.parent_outcomes]
            if usable:
                ticket, result = usable[0]
                try:
                    if pending.deferred:
                        # merge_after_confirm: the parent slot scored the candidate (head + crown LoRA, folded); null is the unchanged head.
                        if not len(result.parent_outcomes) == ticket.params.null_samples == len(result.null_outcomes):
                            raise ValueError("the candidate and the head need the same full fresh draw")
                        new_outcomes, old_outcomes = result.parent_outcomes, result.null_outcomes
                    else:
                        new_outcomes = result.null_outcomes[:1] if legacy_parent_one_sample(ticket.params, len(result.parent_outcomes)) else result.null_outcomes
                        old_outcomes = result.parent_outcomes
                    # Confirmation uses the gate tasks only; anchors are cut out of both sides.
                    fields = score_confirmation(gate_draw(ticket.draw).weights, gate_outcomes(ticket.draw, new_outcomes),
                                                gate_outcomes(ticket.draw, old_outcomes),
                                                z_bar=ticket.params.z_bar if ticket.params.crown_gate == "argmax_symmetric" else 0.0,
                                                crown_z=pending.z)
                except Exception as exc:  # malformed/unavailable parent evidence can never silently confirm
                    fields = {"reason": f"no_decision: fresh parent comparison failed ({type(exc).__name__})"}
            elif request.manifest is not None:
                error = next((result.parent_error for ticket, result in pairs
                              if ticket.parent == request and result.parent_error), "")
                if error:
                    fields["reason"] = "no_decision: " + public_text(error)

        confirmation = Confirmation(
            parent_version_id=pending.parent_version_id,
            pending_round_id=pending.crown_round_id,
            pending_uid=pending.uid,
            new_version_id=pending.new_version_id,
            excluded_training_prompts=record.excluded_training_prompts,
            **fields,
        )
        merged = pending.deferred and confirmation.confirmed
        if merged:
            confirmation = dataclasses.replace(confirmation, merged=True)
        self._log(CONFIRMATION_RESOLVED, {"round_id": record.round_id, "confirmation": confirmation.to_dict()}, now)
        return merged

    def _finish(self, now: int) -> None:
        record = self.state.round
        pairs = self._leases(record, "done")
        self._resolve_confirmation(pairs, now)
        record = self.state.round
        if self.params.merge_after_confirm:
            return self._finish_deferred(record, pairs, now)
        winner = record.decision.winner
        tested = next((entry for _, result in pairs for entry in result.entries if winner is not None and entry.queue_pos == winner.queue_pos), None)
        made = None
        if winner is not None and not record.applied:
            if self.overlap is not None:  # the chain read of the next open starts here, beside the fold
                self.overlap.look_ahead(now)
            try:
                made = self._apply(record, pairs, now)
            except VerifyError as exc:
                return self._close(ABANDONED, pairs, now, str(exc))
            except InfraError as exc:
                if record.apply_attempts + 1 >= self.params.apply_max_attempts:
                    return self._close(ABANDONED, pairs, now, f"apply failed {self.params.apply_max_attempts} times: {exc}")
                return self._log(APPLY_DEFERRED, {"round_id": record.round_id, "reason": str(exc)}, now)
        if fold_due(self.state.head, self.params) and not self.fold_if_due(now, in_round=True, made=made, tested=tested):
            return
        charged = any(entry.charged for entry in record.decision.entries)
        self._close(APPLIED if winner else (NULL if charged else NO_DECISION), pairs, now)

    def _finish_deferred(self, record: RoundRecord, pairs: Leases, now: int) -> None:
        """merge_after_confirm: the confirmation (with its merge or revert) is settled; then this round's winner is deferred.

        The winner never touches the head here. Its LoRA is stacked on the head as it is now and folded into a
        candidate, which the next round re-tests against that head. Only a confirmation installs the candidate.
        """
        winner = record.decision.winner
        if winner is not None and not record.applied:
            if self.overlap is not None:  # the chain read of the next open starts here, beside the fold
                self.overlap.look_ahead(now)
            try:
                self._defer_crown(record, pairs, now)
            except (VerifyError, HeadMismatchError) as exc:
                return self._close(ABANDONED, pairs, now, str(exc))
            except InfraError as exc:
                if record.apply_attempts + 1 >= self.params.apply_max_attempts:
                    return self._close(ABANDONED, pairs, now, f"apply failed {self.params.apply_max_attempts} times: {exc}")
                self.last_error = f"crown candidate failed: {exc}"
                return self._log(APPLY_DEFERRED, {"round_id": record.round_id, "reason": str(exc)}, now)
        charged = any(entry.charged for entry in record.decision.entries)
        self._close(APPLIED if winner else (NULL if charged else NO_DECISION), pairs, now)

    def _defer_crown(self, record: RoundRecord, pairs: Leases, now: int) -> None:
        """Publish the winner's LoRA and batch, fold its candidate head, and journal it as the deferred pending crown."""
        from .gpu.merged import assert_tested_result

        winner = record.decision.winner
        ticket, result = next(pair for pair in pairs if any(e.queue_pos == winner.queue_pos for e in pair[0].entries))
        seat = next(e for e in ticket.entries if e.queue_pos == winner.queue_pos)
        tested = next(e for e in result.entries if e.queue_pos == winner.queue_pos)
        artifact = tested.lora
        assert_tested_result(ticket.params, tested)
        self._winner_to_public(record, seat, artifact)
        head = self.state.head
        # If the head moved in this round (a merged or reverted crown), the LoRA is stacked on the head of now; its
        # candidate is a plain fold, and the next round's fresh paired test of exactly that fold decides.
        stacked = apply_lora(head, dataclasses.replace(artifact, head_version_id=head.version_id), lora_ref(record.round_id, seat, artifact), now)
        params, proof = self.params, (tested if self.params.eval_merged else None)
        if head.version_id != record.head_version_id:
            params, proof = dataclasses.replace(params, eval_merged=False), None
        if self.folder is None:
            raise ConfigError("a crown candidate needs a folder")
        self._check_pins("the crown candidate was not folded")
        with timed(f"candidate of {record.round_id}: the fold (the sum, the upload to pending/ and its check)"):
            fold = self.folder.fold(stacked, params, layout.pending_fold_prefix(stacked.version_id), **({"tested": proof} if params.eval_merged else {}))
        with timed(f"candidate of {record.round_id}: the promotion of the base and the master"):
            self.head.promote(self.store, fold)
        candidate = fold_head(stacked, fold, now)
        parent = self.state.manifest
        stacked_manifest = HeadManifest(stacked, parent.base_files, parent.master_files, {artifact.lora_hash: artifact.files})
        candidate_manifest = HeadManifest(candidate, fold.base_files, fold.master_files, {})
        pending = PendingKing(seat.reg.uid, seat.reg.hotkey, record.round_id, head.version_id, stacked.version_id,
                              seat.batch.batch_sha256, now, winner.score.z, deferred=True,
                              stacked=stacked_manifest, candidate=candidate_manifest)
        self._log(CROWN_DEFERRED, {"round_id": record.round_id, "pending": pending.to_dict()}, now)
        with timed(f"candidate of {record.round_id}: the delete of its files in pending/"):
            delete_pending(self.store, fold.prefix)

    def _winner_to_public(self, record: RoundRecord, seat: Any, artifact: LoRAArtifact) -> None:
        """The winner's LoRA and its frozen batch to public/, the batch checked by sha256."""
        with timed(f"king of {record.round_id}: the winner's LoRA to public/"):
            promote_lora(self.store, artifact)
        started = time.monotonic()
        public_batch = layout.winner_batch(record.round_id)
        try:
            self.store.copy(seat.batch.uri, public_batch)
        except KeyError:
            raise VerifyError("the winner's frozen batch is missing") from None
        if self.store.sha256(public_batch) != seat.batch.batch_sha256:
            self.store.delete(public_batch)
            raise VerifyError("the winner's frozen batch does not match its sha256")
        log_time(f"king of {record.round_id}: the winner's batch file to public/", started)

    def _apply(self, record: RoundRecord, pairs: Leases, now: int) -> FoldArtifact | None:
        """Verify and promote the winner, then append the new head. The journal record is the commit point.

        ``overlap``: the fold of the new head runs while the winner's files go to ``public/``. It is returned for ``fold_if_due``.
        """
        winner = record.decision.winner
        ticket, result = next(pair for pair in pairs if any(e.queue_pos == winner.queue_pos for e in pair[0].entries))
        seat = next(e for e in ticket.entries if e.queue_pos == winner.queue_pos)
        artifact = next(e for e in result.entries if e.queue_pos == winner.queue_pos).lora
        from .gpu.merged import assert_tested_result

        assert_tested_result(ticket.params, next(e for e in result.entries if e.queue_pos == winner.queue_pos))

        def to_public() -> None:
            self._winner_to_public(record, seat, artifact)

        def stacked() -> HeadVersion:
            return apply_lora(self.state.head, artifact, lora_ref(record.round_id, seat, artifact), now)

        made = None
        if self.overlap is None:
            to_public()
            head = stacked()
        else:
            head = stacked()
            made = self._fold_beside(record, head, artifact, to_public, now, tested=next(e for e in result.entries if e.queue_pos == winner.queue_pos))
        parent = self.state.manifest
        manifest = HeadManifest(head, parent.base_files, parent.master_files, parent.lora_files | {artifact.lora_hash: artifact.files})
        king = King(seat.reg.uid, seat.reg.hotkey, record.round_id, head.version_id, now, winner.score.z)
        data: dict[str, Any] = {"round_id": record.round_id, "manifest": manifest.to_dict()}
        if self.params.confirm_next_round:
            pending = PendingKing(seat.reg.uid, seat.reg.hotkey, record.round_id, parent.head.version_id,
                                  head.version_id, seat.batch.batch_sha256, now, winner.score.z)
            data["pending"] = pending.to_dict()
        else:
            data["king"] = king.to_dict()  # disabled mode is exactly the historical immediate apply-and-pay
        self._log(HEAD_APPLIED, data, now)
        self._publish_head_now(now)
        return made

    def _fold_beside(self, record: RoundRecord, head: HeadVersion, artifact: LoRAArtifact, to_public: Callable[[], None], now: int, tested=None) -> FoldArtifact | None:
        """``overlap``: fold ``head`` here while a second thread puts the winner's files in ``public/``.

        ``head`` is not in the journal yet. The fold reads the winner's LoRA from ``pending/``; its hash is
        the proof of the bytes, as it is for the evaluator. Nothing of the fold is public or recorded before
        ``HEAD_APPLIED``. When the winner's files do not reach ``public/``, the fold is dropped and the error
        is raised as ``serial`` raises it. A fold that fails here waits for ``fold_if_due``, as a fold that fails there.
        """
        public = Beside(to_public, "sn120-v2-winner-to-public")
        made, ahead = None, getattr(self.folder, "fold_ahead", None)
        try:
            pinned = True
            try:
                if self.pins is not None:
                    self.pins(self.params)
            except InfraError:
                pinned = False  # ``fold_if_due`` stops ``run`` for it, after the apply as always
            if ahead is not None and pinned and fold_due(head, self.params) and now >= self._retry_at:
                try:
                    with timed(f"fold of {head.version_id[:12]}: the box, beside the winner's files (the sum, the upload to pending/ and its check)"):
                        kwargs = {"tested": tested} if self.params.eval_merged else {}
                        made = ahead(head, self.params, layout.pending_fold_ahead_prefix(record.round_id), {artifact.lora_hash: artifact.prefix}, **kwargs)
                except (InfraError, VerifyError, HeadMismatchError) as exc:
                    self.last_error, self._retry_at = f"fold failed: {exc}", now + self.params.apply_retry_s
        finally:
            public.wait()
        try:
            public.result()
        except BaseException:
            if made is not None:
                self.folder.drop(self.state.head)  # the head did not move: the files of the fold leave the box
            raise
        return made

    def fold_if_due(self, now: int, in_round: bool = False, made: FoldArtifact | None = None, tested=None) -> bool:
        """Fold the stacked LoRAs into a new base when a fold is due. Returns True when the head is folded.

        ``made``: the fold of this head is done already (``_fold_beside``). Its staged files are under the round's prefix.
        """
        head = self.state.head
        if not fold_due(head, self.params) or (self.state.round is not None and not in_round) or now < self._retry_at:
            return False
        if self.folder is None:
            raise ConfigError("a fold is due, but no folder is configured")
        self._check_pins("the fold was not started")
        try:
            if made is not None and made.parent_version_id == head.version_id:
                fold = made
            else:
                with timed(f"fold of {head.version_id[:12]}: the box (the sum, the upload to pending/ and its check)"):
                    fold = self.folder.fold(head, self.params, layout.pending_fold_prefix(head.version_id), **({"tested": tested} if self.params.eval_merged else {}))
            with timed(f"fold of {head.version_id[:12]}: the promotion of the base and the master, all steps"):
                self.head.promote(self.store, fold)
            folded = fold_head(head, fold, now)
        except (InfraError, VerifyError, HeadMismatchError) as exc:
            self.last_error, self._retry_at = f"fold failed: {exc}", now + self.params.apply_retry_s
            return False
        manifest = HeadManifest(folded, fold.base_files, fold.master_files, {})
        self._log(HEAD_FOLDED, {"manifest": manifest.to_dict()}, now)
        self._publish_head_now(now)
        if fold is not made:  # the delete of the round's prefix, at the close, removes the staged files of a fold made beside
            with timed(f"fold of {head.version_id[:12]}: the delete of its files in pending/"):
                delete_pending(self.store, fold.prefix)
        return True

    def _close(self, outcome: str, pairs: Leases, now: int, reason: str = "") -> None:
        # Includes no-result/no-decision and duplicate-only closes: an unscoreable pending crown is unpaid; after an
        # infrastructure no_decision it may be re-armed for a later round (_auto_rearm, state.REARM_MAX in total).
        self._resolve_confirmation(pairs, now)
        self._settle_sprt(self.state.round, outcome, now, reason)
        record, params, queue = self.state.round, self.params, self.state.queue
        decision = record.decision
        counted = {e.queue_pos for _, result in pairs for e in result.entries if e.counted_for_seat}
        served, front, attempted, held, released = [], [], [], [], []
        carried = {c.reg.key for c in record.carried}
        for entry in decision.entries if decision else ():
            key = [entry.uid, entry.registration_block]
            if tuple(key) in carried:
                continue  # SPRT: a carried entry's turn was charged in its first round; sprt_settled settles it
            if entry.status == SKIP:
                released.append(key)
            elif entry.charged and outcome != ABANDONED:
                served.append(key + [entry.hotkey])
            else:
                front.append(key)
                if entry.queue_pos in counted:
                    attempted.append(key)
                    if queue[tuple(key)].infra_attempts + 1 >= params.max_infra_attempts:
                        held.append(key)
        started = time.monotonic()
        snapshot_id = self.state.snapshot_id
        # A round whose every trained batch timed out scored no null M: there is no ledger to fold into the task table
        # or the rotation. It closes like an unscored round (pool_runtime.unscored_rotation). A round with no timed_out
        # entry keeps the rule it always had.
        unscored = bool(decision) and any(e.status == TIMED_OUT for e in decision.entries) and not any(result.null_outcomes for _, result in pairs)
        if outcome in (APPLIED, NULL) and pairs and not unscored:
            snapshot_id = self._update_sampler(pairs, outcome)
        closed = dataclasses.replace(record, outcome=outcome, closed_at=now)
        report = round_report(closed, pairs) | {"note": public_text(reason), "wall_s": self._wall(pairs, now)}
        # The public file holds the safe form of each text. The journal keeps the text as it was; so does the log of ``run``.
        texts = [reason, *((decision.reason, *(entry.reason for entry in decision.entries)) if decision else ())]
        for text in dict.fromkeys(text for text in texts if public_text(text) != text):
            print(f"round {record.round_id}: the public round file holds a changed form of this text. The full text: {text}", file=sys.stderr, flush=True)
        # merge_after_confirm: the head moves only by a merged confirmation or a legacy revert, never by this round's crown.
        moved = self.state.head.version_id != record.head_version_id if params.merge_after_confirm else outcome == APPLIED
        report["new_head_version_id"] = self.state.head.version_id if moved else None
        self.store.put(layout.round_file(record.round_id), canonical_json(report))
        data = {"round_id": record.round_id, "outcome": outcome, "reason": reason, "snapshot_id": snapshot_id}
        if self.pool is not None and self._rotation is not None and outcome in (APPLIED, NULL) and pairs and not unscored:
            closed_rotation = self._rotation
            for index, (ticket, result) in enumerate(pairs):
                closed_rotation = self.pool.close(closed_rotation, gate_draw(ticket.draw).task_ids,
                                                  gate_outcomes(ticket.draw, result.null_outcomes),
                                                  publish=index == len(pairs) - 1)
            data["rotation_state_sha"] = closed_rotation.digest()
            self._rotation = closed_rotation
        elif self.pool is not None and (outcome in (NO_DECISION, ABANDONED) or unscored) and record.rotation is not None:
            # ROUND_OPENED already advances replayed state to this exact artifact.
            # Advance the long-lived runtime too, but do not fold an unscored ledger.
            from .pool_runtime import load_rotation
            opened_rotation = load_rotation(self.store, record.rotation["state_sha"])
            self.pool.commit(opened_rotation)
            self._rotation = opened_rotation
        data |= {"served": served, "front": front, "attempted": attempted, "held": held, "released": released}
        self._log(ROUND_CLOSED, data, now)
        try:
            self._auto_rearm(record.round_id, outcome, now)
        except Exception as exc:  # a re-arm is never worth a broken close: the round is closed and journaled already
            self.last_error = f"automatic re-arm failed: {type(exc).__name__}: {exc}"
        if self.rollout_publisher is not None:
            # Side effect only: enqueue after the journal commit. The publisher
            # catches/retries all store failures and cannot delay round close.
            try:
                winner = decision.winner if outcome == APPLIED and decision else None
                self.rollout_publisher.close_round(pairs, winner.uid if winner else None, record.params_hash, record.round_seed, now)
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"public rollouts queued for retry: {type(exc).__name__}: {exc}"
                print(f"public rollouts: {self.last_error}", file=sys.stderr, flush=True)
        log_time(f"close of {record.round_id} ({outcome}): the task table, the round file and the record", started)
        with timed(f"close of {record.round_id}: the head pointer"):
            self._sync_pointer()
        if self.overlap is not None and self.head.chain is not None:
            # The chain file is the public record of a new head, and it is one small write. It stays at the close, as with ``serial``.
            try:
                with timed(f"close of {record.round_id}: the chain file"):
                    self.head.chain(self.state)
            except InfraError as exc:
                self.last_error = f"publish failed: {exc}"
        self._after(f"close of {record.round_id}: the delete of its files in pending/", lambda _: delete_pending(self.store, layout.pending_round_prefix(record.round_id)), now)
        self._after(f"close of {record.round_id}: the public files", self._publish, now, PUBLISH)

    def _wall(self, pairs: Leases, now: int) -> dict[str, int]:
        """Wall seconds of each phase of the open round. Box phases come from the box; the others from the journal."""
        at: dict[str, int] = {}
        for item in reversed(self.journal.records):
            at.setdefault(item.kind, item.at)
            if item.kind == ROUND_OPENED:
                break
        opened = at[ROUND_OPENED]
        wall = {name: max((result.phase_s.get(name, 0) for _, result in pairs), default=0) for name in ("training", "evaluation", "kl")}
        wall["total"] = now - opened
        if HEAD_APPLIED in at:
            wall["promote"] = at[HEAD_APPLIED] - at[ROUND_SETTLED]
            wall["lease_to_promotion"] = at[HEAD_APPLIED] - opened
        if HEAD_FOLDED in at:
            wall["fold"] = at[HEAD_FOLDED] - at[HEAD_APPLIED]
        return wall

    def _update_sampler(self, pairs: Leases, outcome: str) -> str:
        """Fold the round's outcomes into the task table and store the new public snapshot."""
        ticket, result = pairs[0]
        # The task table learns from the gate tasks only; anchors are retired tasks and stay out of IRT.
        outcomes = {NULL_MODEL: gate_outcomes(ticket.draw, result.null_outcomes)}
        outcomes |= {e.lora.lora_hash: gate_outcomes(ticket.draw, e.outcomes) for _, r in pairs for e in r.entries if e.lora is not None}
        record = self.state.round
        winner = record.decision.winner
        applied = outcome == APPLIED
        winner_lora_hash = winner.lora_hash if applied else ""
        if self.params.merge_after_confirm:
            # The head moved only if this round's confirmation merged the deferred crown: that candidate is the new head.
            winner_lora_hash, applied = "", record.confirmation is not None and record.confirmation.merged
            merged = record.parent.pending.stacked if applied and record.parent is not None else None
            scored = next((result.parent_outcomes for t, result in pairs if t.parent == record.parent and result.parent_outcomes), ())
            if merged is None or not scored:
                applied = False
            else:
                winner_lora_hash = merged.head.loras[0].lora_hash
                outcomes[winner_lora_hash] = gate_outcomes(ticket.draw, scored)
        try:
            snapshot_id = self.sampler.update(
                ticket.head,
                gate_draw(ticket.draw),
                outcomes,
                winner_lora_hash=winner_lora_hash if applied else "",
                new_head_version_id=self.state.head.version_id if applied else "",
            )
            self._store_snapshot(snapshot_id)
            return snapshot_id
        except InfraError as exc:
            self.last_error = f"task table update failed: {exc}"
            return self.state.snapshot_id

    def _store_snapshot(self, snapshot_id: str) -> None:
        """Publish the sampler's snapshot. The sampler does no I/O, so a restart reads the table back from here."""
        self.store.put(layout.irt_snapshot(snapshot_id), canonical_json(to_jsonable(self.sampler.public_snapshot())))

    def _retag_irt(self, to_version_id: str, *, known_only: bool = False) -> bool:
        """Idle-only table retag. No journal record: HEAD_REVERTED already supplies replay."""
        from .irt import IRTSampler

        if not isinstance(self.sampler, IRTSampler):
            return False
        if known_only and to_version_id not in self.sampler.public_snapshot()["heads"]:
            return False
        before = self.sampler.snapshot_id()
        snapshot_id = self.sampler.retag(to_version_id)
        if snapshot_id == before:
            return False
        self._store_snapshot(snapshot_id)
        return True

    def retag_irt(self, to_version_id: str, now: int) -> None:
        """Operator: retag an idle table, store it, then publish it."""
        if self.state.round is not None:
            raise V2Error(f"round {self.state.round.round_id} is open; retag IRT only between rounds")
        self._retag_irt(to_version_id)
        self._publish(now)

    # ------------------------------------------------------------ operator: head revert

    def revert_head(self, to_version_id: str, reason: str, now: int) -> HeadManifest:
        """Journal HEAD_REVERTED (idle only): the target is the head again. Then move the store pointer and the public files."""
        refusal = revert_refusal(self.state, to_version_id)
        if refusal:
            raise V2Error(refusal)
        if not reason.strip():
            raise V2Error("a head revert needs a reason")
        self._log(HEAD_REVERTED, {"from_version_id": self.state.head.version_id, "to_version_id": to_version_id, "reason": reason}, now)
        self._retag_irt(to_version_id)
        self._sync_pointer()
        self._publish_head_now(now)
        self._publish(now)
        return self.state.manifest

    # ------------------------------------------------------------ operator: crown re-arm

    def rearm_confirmation(self, round_id: str, reason: str, now: int) -> PendingKing:
        """Journal CROWN_REARMED (idle only): the deferred crown that round ``round_id`` failed to decide is pending again.

        The crown is read from the journal (that round's pinned parent), never from operator input. Its winner batch
        in the store must still hash to the crown's batch sha256. The next round to open pins it and confirms it as usual.
        """
        from .state import CROWN_REARMED, rearm_batch_refusal, rearm_refusal

        if self.state.round is not None:
            raise V2Error(f"round {self.state.round.round_id} is open; a re-arm needs an idle controller")
        if not reason.strip():
            raise V2Error("a crown re-arm needs a reason")
        refusal = rearm_refusal(self.state, round_id)
        if refusal:
            raise V2Error(refusal)
        pending = next(record for record in reversed(self.state.rounds) if record.round_id == round_id).parent.pending
        refusal = rearm_batch_refusal(self.store, pending)
        if refusal:
            raise V2Error(refusal)
        self._log(CROWN_REARMED, {"confirmation_round_id": round_id, "pending": pending.to_dict(), "reason": reason}, now)
        self._publish(now)
        return pending

    def _auto_rearm(self, round_id: str, outcome: str, now: int) -> None:
        """With ``AUTO_REARM_MAX`` > 0: re-arm the crown that this just-closed no_decision round could not confirm.

        Only for an unscored infrastructure no_decision of both the round and its confirmation, on the unchanged head,
        with the crown's winner batch intact; never for ``failed:`` or scored results. The rules are ``rearm_refusal``'s.
        """
        from .state import CROWN_REARMED, rearm_batch_refusal, rearm_refusal

        if AUTO_REARM_MAX <= 0 or outcome != NO_DECISION:
            return
        record = next((closed for closed in reversed(self.state.rounds) if closed.round_id == round_id), None)
        if record is None or record.confirmation is None or record.parent is None or rearm_refusal(self.state, round_id):
            return
        pending = record.parent.pending
        automatic = [entry for entry in self.state.rearmed
                     if (entry["crown_round_id"], entry["new_version_id"]) == (pending.crown_round_id, pending.new_version_id)
                     and entry["reason"].startswith("auto:")]
        if len(automatic) >= AUTO_REARM_MAX:
            return
        refusal = rearm_batch_refusal(self.store, pending)
        if refusal:
            self.last_error = f"automatic re-arm skipped: {refusal}"
            return
        self._log(CROWN_REARMED, {"confirmation_round_id": round_id, "pending": pending.to_dict(), "reason": AUTO_REARM_REASON}, now)

    # ------------------------------------------------------------ publish

    def stop_requested(self, asked: bool) -> None:
        """The one coarse stop fact the public service view may show; no file, environment or mechanism crosses here."""
        self._stop_asked = asked

    def _sync_pointer(self) -> None:
        """Make the store's head manifest and ``current`` pointer follow the journal."""
        manifest = self.state.manifest
        try:
            if manifest and not (self.store.exists(layout.CURRENT) and self.store.get(layout.CURRENT) == manifest.to_json()):
                publish_head(self.store, manifest)
        except (InfraError, VerifyError) as exc:
            self.last_error = f"head pointer not published yet: {exc}"

    def _publish_head_now(self, now: int) -> None:
        """Publish the journal's head without rendering the decided, still-open round."""
        if self.publisher is None or self.state.manifest is None or not hasattr(self.publisher, "publish_head_now"):
            return
        try:
            self._sync_pointer()
            chain = self.head.chain(self.state) if self.head.chain is not None and self.state.heads else None
            self.publisher.publish_head_now(self.state.manifest, chain, now)
        except Exception as exc:
            self.last_error = f"publish failed: {exc}"
            print(f"publish: {self.last_error}", file=sys.stderr, flush=True)

    def _shown(self) -> object:
        """What a snapshot shows of the queue, files and coarse service. A change here is a reason to publish between rounds."""
        seats = [(seat.reg.key, seat.front, seat.demoted, seat.held) for seat in waiting(self.state.queue)]
        return (self.params.params_hash, public_phase(self.state), self.state.round.round_id if self.state.round else None,
                seats, {hotkey: (verdict.valid, verdict.batch_sha256, verdict.checked_at) for hotkey, verdict in self._verdicts.items()},
                self._registrations, self._stop_asked, self._close_publish_pending, self._waiting_for_seats)

    def _last_round_note(self) -> str:
        """The note of the last closed round, from its public round file, when that round closed no_decision."""
        if not self.state.rounds or self.state.rounds[-1].outcome != NO_DECISION:
            return ""
        key = layout.round_file(self.state.rounds[-1].round_id)
        return str(json.loads(self.store.get(key)).get("note", "")) if self.store.exists(key) else ""

    def _publish(self, now: int) -> None:
        if self.publisher is None:
            return
        shown, records = self._shown(), len(self.journal.records)
        try:
            from .irt import IRTSampler

            from .queue_refresh import cache_path, merge_cached_queue

            snapshot = public_snapshot(
                self.head, self.state, self.params, now, self._verdicts, self._verdicts_at, self._registrations,
                stop_asked=self._stop_asked, close_publish_pending=self._close_publish_pending, waiting_for_seats=self._waiting_for_seats,
                irt_snapshot=self.sampler.public_snapshot() if isinstance(self.sampler, IRTSampler) else None,
                last_round_note=self._last_round_note(),
            )
            # A newer sidecar file-check (including mid-round) must not be overwritten by this publish.
            snapshot = merge_cached_queue(snapshot, cache_path(self.journal.path.parent))
            self.publisher.publish(snapshot)
            self._published, self._published_at = shown, records
        except Exception as exc:
            self.last_error = f"publish failed: {exc}"
            print(f"publish: {self.last_error}", file=sys.stderr, flush=True)

    def publish(self, now: int, check_files: bool = False, only_changes: bool = False) -> bool:
        """Publish the public snapshot outside a round's own steps. Returns True when it published.

        ``check_files`` reads the file of every waiting seat first; it is
        refused while a round is open. ``only_changes`` publishes only when
        the queue or a file verdict differs from the last published snapshot.
        """
        if check_files:
            if self.state.round is not None:
                raise V2Error("a round is open; the waiting files are not read inside a round's time")
            try:
                self.check_files(now)
            except InfraError as exc:
                self.last_error = f"file check failed: {exc}"
        if self.publisher is None:
            return False
        self._close_publish_pending = False
        if only_changes and self._shown() == self._published:
            return False
        self._publish(now)
        return True

    # ------------------------------------------------------------ a stop between two rounds (stopafter.py)

    def close_in_public(self, now: int) -> str:
        """No round is open and ``run`` stops here: bring to the store all that the close of a round writes.

        The record of the close and the round file are there: no round is open. This call makes sure of the rest:
        the head pointer, the delete of what the last round left in ``pending/``, and the public files (in chain
        mode the chain file is one of them). A ``run`` that closed the round itself and got no error has done all
        of it, so this call writes nothing. With ``overlap`` the delete and the public files wait for the next
        open: there is none now, so they are done here. A ``run`` that started after another one died in a close
        has written nothing of it. Returns what is not done yet, or an empty text.
        """
        if self.state.round is not None:
            raise V2Error(f"round {self.state.round.round_id} is open; its close is not complete")
        before, self.last_error, self._close_publish_pending = self.last_error, "", False
        journal_dirty = self._published_at != len(self.journal.records)
        dirty = journal_dirty or self._shown() != self._published
        try:
            self._sync_pointer()
            if self.overlap is not None:
                had_work = self.overlap.has_work
                self._kept_done(self.overlap.flush(now))
            else:
                had_work = False
            if self.state.rounds:
                delete_pending(self.store, layout.pending_round_prefix(self.state.rounds[-1].round_id))
            # A close never published in this process reports its own attempt as retrying. A normal service-only
            # refresh (including stop_requested) is not an error and must not turn a successful close into stalled.
            self._close_publish_pending = dirty and not had_work and (journal_dirty or bool(self.last_error))
            if self._close_publish_pending or (dirty and not had_work):
                self._publish(now)  # show an existing close error, or bring the public files up to the journal
        except InfraError as exc:
            self.last_error = f"the store did not answer: {exc}"
            self._close_publish_pending = True
        problem, self.last_error = self.last_error, self.last_error or before
        self._close_publish_pending = bool(problem)
        return problem

    def local_head_proven(self) -> None:
        """``overlap``: wait for the second sha256 of the local head, and raise ``HeadLost`` when it failed. ``serial``: nothing, the fold made it in its line."""
        self._proven(wait=True)

    # ------------------------------------------------------------ the loop

    def tick(self, now: int) -> None:
        """Move every unfinished step forward. Safe to call at any time, and first thing after a restart."""
        if not self.state.heads:
            return
        self._sync_pointer()
        record = self.state.round
        if record is not None and record.decision is None:
            for lease in record.leases:
                has_result = self.store.exists(layout.sealed_result(record.round_id, lease.lease_id))
                if lease.status == "open" and now >= lease.expires_at and not has_result:
                    self._log(LEASE_FAILED, {"round_id": record.round_id, "lease_id": lease.lease_id, "reason": "the lease expired"}, now)
            self._settle(now)
        elif record is not None:
            waiting_to_retry = record.apply_attempts and now < self.state.last_failure_at + self.params.apply_retry_s
            if not waiting_to_retry:
                self._finish(now)
        else:
            self.fold_if_due(now)

    def run_round(self, runner: RoundRunner, clock: Callable[[], int], entropy: str | Callable[[], str], hold: Callable[[], bool] | None = None) -> RoundRecord | None:
        """One round on one box, start to end. Returns the closed round, or None when no round could start.

        ``hold`` is asked before a round is opened, and never for a round that is open. True: no round is opened,
        and the call returns None (``stopafter.py``). What was not finished before this call is finished first.

        ``overlap`` (``afterking.py``): the kept steps run in a second thread while the box trains, and this
        thread waits for them before its next record. No box result is stored before the local head is proven:
        a head that did not read back fails the lease, and the next call raises ``HeadLost``, which stops ``run``.
        """
        overlap = self.overlap
        self._proven(wait=False)
        started = clock()
        self.tick(started)  # a stored result is judged first, whatever this box is: judging reads the pins of the round's ticket
        closed_without_lease = False
        if self.state.round is None:
            if hold is not None and hold():
                return None
            self._check_pins("no round was opened")
            started = clock()
            closed_before = len(self.state.rounds)
            tickets = self.open_round(started, entropy, clock=clock)
            closed_without_lease = not tickets and len(self.state.rounds) > closed_before
        else:
            tickets = self.tickets()
            if tickets:
                self._check_pins("the open round was not run", "end-round (the round pins the old digests), ")
        if overlap is not None and not tickets:
            self._kept_done(overlap.flush(started))
        for ticket in tickets:
            try:
                if overlap is not None:
                    overlap.release(ticket.issued_at)  # the time of the open: the public files of the round carry it, as with ``serial``
                try:
                    result = runner.run(ticket)
                finally:
                    if overlap is not None:
                        self._kept_done(overlap.settle())
                failed = [entry.reason for entry in result.entries if entry.status == ENTRY_NO_DECISION]
                if failed and not any(entry.status in (SCORED, NOT_SCORED, TIMED_OUT) for entry in result.entries):
                    # Not one batch trained, so the fault is taken as the box's, not a seat's: the lease fails, and no failure is counted for a seat.
                    # A timed_out batch trained for the whole training time: the box worked, so its result is used.
                    raise InfraError(f"no training finished in this round: {len(failed)} of {len(result.entries)} batches failed. The first: {failed[0]}")
                self._proven(wait=True)  # ``HeadLost`` here fails the lease as a fault of the box does: the result is not stored, nobody is charged
                self.submit_result(result, clock())
            except Exception as exc:  # a box failure of any kind must not stop the controller
                record = self.state.round
                running = record is not None and record.decision is None and record.lease(ticket.lease_id).status == "open"
                # With the result in the store the box did its work: what failed is the controller's own judging.
                # The round stays open with its result, and the next start judges it.
                if not running or self.store.exists(layout.sealed_result(record.round_id, ticket.lease_id)):
                    raise
                self.fail_lease(ticket.lease_id, f"{type(exc).__name__}: {exc}", clock())
        self.tick(clock())
        # A resumed round keeps the original ticket-based return rule. The separate marker covers only a new
        # duplicate-only round, which opens and closes without ever issuing a lease.
        return self.state.rounds[-1] if (tickets or closed_without_lease) and self.state.round is None else None
