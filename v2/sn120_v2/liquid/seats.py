"""Offline production admission for one liquid seat at a time.

The coordinator owns this object and supplies its production ``ObjectStore``,
``StoreAdmission`` and journal-owning open callback. This module never opens a
journal, writes a production state, transports bytes to a pod, or gives a pod
store credentials. Queue changes are returned as data; the callback must apply
all of them atomically with its ``SEAT_OPENED`` record.

``NetworkCoordinator.open_seat`` is the callback target. It journals the
complete :class:`QueueChanges` plan atomically with the seat-open record.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Collection, Protocol

from .. import layout
from ..admission import StoreAdmission
from ..errors import ConfigError, ContractError, VerifyError
from ..queue import RegKey, cleanup_drops, restore_valid, select_round, squat_trim, waiting
from ..seams import ObjectStore
from ..types import Entry, Registration

class DuplicateCheck(Protocol):
    """Production stage-A protection for one newly frozen entry.

    Return a nonempty public reason when the entry is a copy. ``None`` means
    both exact-SHA and configured rollout-copy checks found no duplicate. Any
    exception aborts the open: duplicate evidence is not allowed to fail open.
    """

    def __call__(self, entry: Entry, *, now: int) -> str | None: ...


# The coordinator's adapter wraps NetworkCoordinator.open_seat and journals the
# complete plan with the open. The returned ID is checked against frozen bytes.
OpenSeat = Callable[..., str]


@dataclasses.dataclass(frozen=True)
class QueueChanges:
    """Durable queue edits that the coordinator must journal, never apply here."""

    demoted: tuple[RegKey, ...] = ()
    restored: tuple[RegKey, ...] = ()
    cleanup_drops: tuple[tuple[RegKey, str], ...] = ()
    turn_drops: tuple[tuple[RegKey, str], ...] = ()
    skipped: tuple[RegKey, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.demoted or self.restored or self.cleanup_drops or self.turn_drops)


@dataclasses.dataclass(frozen=True)
class OpenedSeat:
    seat_id: str
    entry: Entry
    changes: QueueChanges


@dataclasses.dataclass(frozen=True)
class OpenResult:
    """A skip or duplicate is not opened and never consumes the predictable ID."""

    opened: OpenedSeat | None
    changes: QueueChanges
    duplicate_reason: str = ""


class _FrozenAtSeat:
    """Restrict StoreAdmission.freeze's destination to one liquid seat key.

    Only writes to the ordinary frozen-round key are redirected. Reads of the
    miner's object and all other store behavior remain the production store's.
    The original round-shaped key is never written or deleted.
    """

    def __init__(self, store: ObjectStore, source: str, destination: str) -> None:
        self.store, self.source, self.destination = store, source, destination

    def _key(self, key: str) -> str:
        return self.destination if key == self.source else key

    def put(self, key: str, data: bytes) -> None:
        self.store.put(self._key(key), data)

    def get(self, key: str) -> bytes:
        return self.store.get(self._key(key))

    def size(self, key: str) -> int:
        return self.store.size(self._key(key))

    def sha256(self, key: str) -> str:
        return self.store.sha256(self._key(key))

    def delete(self, key: str) -> None:
        self.store.delete(self._key(key))

    def exists(self, key: str) -> bool:
        return self.store.exists(self._key(key))


class SeatOpener:
    """One production queue admission per call, in the production turn order.

    ``duplicate_check`` is mandatory. It is the coordinator's one-entry
    production stage-A adapter (including past kings), not a pod callback. The
    once-valid ledger is injected read-only; this helper does not maintain or
    replace the production controller's durable evidence ledgers.
    """

    def __init__(
        self,
        state: Any,
        store: ObjectStore,
        admission: StoreAdmission,
        open_seat: OpenSeat,
        duplicate_check: DuplicateCheck,
        *,
        judged_valid: Collection[tuple[str, str]] | None,
    ) -> None:
        if not isinstance(admission, StoreAdmission):
            raise ConfigError("liquid admission requires the production StoreAdmission")
        if admission.store is not store:
            raise ConfigError("liquid admission and its frozen-byte destination must share the coordinator store")
        if not callable(open_seat) or not callable(duplicate_check):
            raise ConfigError("liquid admission needs injected open and duplicate-check callbacks")
        self.state, self.store, self.admission = state, store, admission
        if state.params is None:
            raise ConfigError("liquid admission needs production params")
        if state.params.params_hash != admission.params.params_hash:
            raise ConfigError("liquid admission params differ from the production journal params")
        self.open_seat, self.duplicate_check = open_seat, duplicate_check
        self.judged_valid = judged_valid
        # A queue file being replaced after verdicts but before freeze is an
        # ordinary skip, never an unearned definitive drop.
        self._refused_at_open: set[RegKey] = set()

    def predict_seat_id(self, registration: Registration) -> str:
        """Predict NetworkCoordinator's full ID without writing its journal."""
        seat_id = f"s{self.state.last_seq + 1:08d}-{registration.uid}-{registration.registration_block}"
        layout.liquid_seat_batch(seat_id)
        return seat_id

    def _freeze(self, registration: Registration):
        seat_id = self.predict_seat_id(registration)
        destination = layout.liquid_seat_batch(seat_id)
        try:
            existing = self.store.sha256(destination)
        except KeyError:
            pass
        else:
            raise ContractError(f"liquid frozen-byte destination {seat_id!r} already exists ({existing[:12]})")
        # StoreAdmission deliberately performs its own read, admission checks,
        # transient retry and post-copy SHA verification. Do not reproduce it.
        source = layout.frozen_batch(seat_id, registration.hotkey)
        redirected = _FrozenAtSeat(self.store, source, destination)
        admission = StoreAdmission.__new__(StoreAdmission)
        admission.__dict__ = dict(self.admission.__dict__, store=redirected)
        batch = admission.freeze(registration, seat_id)
        if batch is None:
            return None
        if self.store.sha256(destination) != batch.batch_sha256:
            raise VerifyError("liquid frozen bytes do not match their admitted sha256")
        # The production coordinator records this destination, not private/rounds.
        return dataclasses.replace(batch, uri=destination)

    def _changes(self, verdicts, *, now: int) -> tuple[QueueChanges, dict]:
        params = self.state.params
        if params is None:
            raise ConfigError("liquid admission needs production params")
        missing = frozenset(getattr(self.admission, "missing_hotkeys", ()))
        final = frozenset(getattr(self.admission, "final_hotkeys", ()))
        valid_seen = None if self.judged_valid is None else set(self.judged_valid) | {
            (verdict.batch_sha256, params.params_hash)
            for verdict in verdicts.values() if verdict.valid and verdict.batch_sha256
        }
        common = dict(missing=missing, final=final, judged_valid=valid_seen, params_hash=params.params_hash)
        demoted = () if params.queue_drop_at_turn else tuple(squat_trim(
            self.state.queue, verdicts, now, self.state.turns_last_day(now),
            params.squat_min_wait_s, params.squat_age_factor, **common,
        ))
        restored = tuple(restore_valid(self.state.queue, verdicts))
        if set(demoted) & set(restored):
            raise ContractError("a liquid queue seat would be demoted and restored in one open")
        cleanup = () if not params.queue_drop_at_turn or self.state.queue_cleanup_done else tuple(cleanup_drops(
            self.state.queue, verdicts, **common,
        ))
        return QueueChanges(demoted, restored, cleanup), common

    def open_next(self, *, now: int, block_hash: str, expected_duration_s: float = 3600.0) -> OpenResult:
        """Check, freeze and open at most one queue entry, or return a skip.

        The callback must synchronously journal all returned queue changes and
        the opened seat. If it raises, this helper removes only the newly made
        liquid batch copy; it never attempts to roll back coordinator state.
        """
        if not isinstance(block_hash, str) or not block_hash:
            raise ConfigError("a liquid seat needs its current block hash")
        if self.state.params is None:
            raise ConfigError("liquid admission needs production params")
        hotkeys = [seat.reg.hotkey for seat in waiting(self.state.queue)]
        verdicts = self.admission.verdicts(hotkeys)
        changes, common = self._changes(verdicts, now=now)
        self._refused_at_open.clear()
        selection_queue = dict(self.state.queue)
        for key in changes.demoted:
            selection_queue[key] = dataclasses.replace(selection_queue[key], demoted=True)
        for key in changes.restored:
            selection_queue[key] = dataclasses.replace(selection_queue[key], demoted=False)
        picked = select_round(
            selection_queue, verdicts, self._freeze, 1,
            drop_at_turn=self.state.params.queue_drop_at_turn,
            refused=self._refused_at_open.__contains__, **common,
        )
        changes = dataclasses.replace(
            changes, turn_drops=tuple(picked.dropped), skipped=tuple(picked.skipped),
        )
        if not picked.entries:
            return OpenResult(None, changes)
        entry = picked.entries[0]
        duplicate = self.duplicate_check(entry, now=now)
        if duplicate:
            self.open_seat(entry, changes=changes, block_hash=block_hash,
                           expected_duration_s=expected_duration_s, duplicate_reason=str(duplicate))
            self.store.delete(entry.batch.uri)
            return OpenResult(None, changes, str(duplicate))
        seat_id = self.predict_seat_id(entry.reg)
        try:
            returned_id = self.open_seat(
                entry, changes=changes, block_hash=block_hash, expected_duration_s=expected_duration_s,
            )
        except BaseException:
            self.store.delete(entry.batch.uri)
            raise
        if returned_id != seat_id:
            self.store.delete(entry.batch.uri)
            raise ContractError("the coordinator opened a different liquid seat ID than the frozen bytes")
        return OpenResult(OpenedSeat(seat_id, entry, changes), changes)
