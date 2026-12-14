"""The miner queue. Pure functions: no I/O and no clock.

A seat is one paid registration. Turn order has three zones:

  front   seats sent back, not charged: no_decision (our failure), not_trained or not_scored (the round's time ended);
          a timed_out seat is charged and does not come back
  normal  everyone else
  back    seats moved back because their file stayed missing or not valid for too long;
          at a round open, a seat at the back with a valid file returns to normal

Inside each zone the order is registration block, then UID. So seats that
return to the front keep their original order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Collection, Iterable, Mapping

from .errors import InfraError, V2Error
from .judged_valid import once_valid
from .types import ChainSnapshot, Entry, FrozenBatch, QueueEntry, Registration, Verdict

RegKey = tuple[int, int]
Queue = Mapping[RegKey, QueueEntry]

FRONT, NORMAL, BACK = 0, 1, 2
SECONDS_PER_DAY = 86400


def zone(seat: QueueEntry) -> int:
    if seat.front:
        return FRONT
    return BACK if seat.demoted else NORMAL


def turn_key(seat: QueueEntry) -> tuple[int, int, int]:
    return (zone(seat), seat.reg.registration_block, seat.reg.uid)


def waiting(queue: Queue) -> list[QueueEntry]:
    """Seats that are not in an open round, in turn order."""
    return sorted((seat for seat in queue.values() if not seat.leased), key=turn_key)


@dataclass(frozen=True)
class Selection:
    """The result of one walk of the queue."""

    entries: tuple[Entry, ...]  # admitted seats, in turn order
    skipped: tuple[RegKey, ...]  # seats passed over with no valid file: not charged, place kept
    dropped: tuple[tuple[RegKey, str], ...] = ()  # definitive refusal, in walk order


def select_round(
    queue: Queue,
    verdicts: Mapping[str, Verdict],
    freeze: Callable[[Registration], FrozenBatch | None],
    cap: int,
    *,
    skip_hotkeys: Collection[str] = (),
    first_pos: int = 0,
    drop_at_turn: bool = False,
    missing: Collection[str] = frozenset(),
    final: Collection[str] = frozenset(),
    judged_valid: Collection[tuple[str, str]] | None = None,
    params_hash: str = "",
    refused: Callable[[RegKey], bool] = lambda key: False,
) -> Selection:
    """Walk the queue and admit up to ``cap`` seats that have a valid frozen file.

    A seat with no valid file is skipped. A held seat is passed over. Each
    hotkey gets one entry per round: a second seat of the same hotkey waits
    for a later round.

    SPRT: carried entries take the first seats. ``first_pos`` is the number of those seats (queue
    positions start after them) and ``skip_hotkeys`` their hotkeys, which get no queue seat in the same round.
    """
    entries: list[Entry] = []
    skipped: list[RegKey] = []
    dropped: list[tuple[RegKey, str]] = []
    hotkeys: set[str] = set(skip_hotkeys)
    for seat in waiting(queue):
        if len(entries) >= cap:
            break
        reg = seat.reg
        if seat.held or reg.hotkey in hotkeys:
            continue
        verdict = verdicts.get(reg.hotkey)
        batch = freeze(reg) if verdict is not None and verdict.valid else None
        if batch is None:
            reason = invalid_reason(reg.hotkey, verdict, missing=missing, final=final,
                                    judged_valid=judged_valid, params_hash=params_hash) if drop_at_turn else None
            if drop_at_turn and refused(reg.key):
                reason = "batch refused at its turn"
            if reason is None:
                skipped.append(reg.key)
            else:
                dropped.append((reg.key, reason))
            continue
        entries.append(Entry(queue_pos=first_pos + len(entries), reg=reg, batch=batch))
        hotkeys.add(reg.hotkey)
    return Selection(tuple(entries), tuple(skipped), tuple(dropped))


def invalid_reason(hotkey: str, verdict: Verdict | None, *, missing: Collection[str], final: Collection[str],
                   judged_valid: Collection[tuple[str, str]] | None, params_hash: str, cleanup: bool = False) -> str | None:
    """Only store-proven absence or a final not-valid verdict of a never-valid sha drops a seat.

    A drop of a present file needs a final not-valid verdict from this check (the
    caller supplies the current ``params_hash`` and the verdicts of that check).
    A sha once judged valid under any parameters hash is kept: a later hash or a
    flaking official grade must not turn that file into a drop. Unknown evidence
    and an unreadable ledger keep the seat's place. ``params_hash`` is accepted so
    call sites stay explicit about the current check; once-valid is not keyed by it.
    """
    del params_hash
    if verdict is None:
        if hotkey in missing:
            return "cleanup at the switch: no batch file" if cleanup else "no batch file at its turn"
    elif not verdict.valid and hotkey in final and judged_valid is not None and not once_valid(verdict.batch_sha256, judged_valid):
        return "cleanup at the switch: batch not valid" if cleanup else "batch not valid at its turn"
    return None


def cleanup_drops(queue: Queue, verdicts: Mapping[str, Verdict], *, missing: Collection[str], final: Collection[str],
                  judged_valid: Collection[tuple[str, str]] | None, params_hash: str) -> list[tuple[RegKey, str]]:
    """The one switch cleanup: unheld waiting seats proven absent or not valid, in turn order, with no age cut."""
    out = []
    for seat in waiting(queue):
        if seat.held:
            continue
        reason = invalid_reason(seat.reg.hotkey, verdicts.get(seat.reg.hotkey), missing=missing, final=final,
                                judged_valid=judged_valid, params_hash=params_hash, cleanup=True)
        if reason is not None:
            out.append((seat.reg.key, reason))
    return out


def split_among_boxes(entries: tuple[Entry, ...], boxes: int) -> list[tuple[Entry, ...]]:
    """Give each box a block of consecutive seats. Earlier boxes get the earlier seats."""
    boxes = max(1, min(boxes, len(entries)))
    size, extra = divmod(len(entries), boxes)
    blocks, start = [], 0
    for index in range(boxes):
        stop = start + size + (1 if index < extra else 0)
        blocks.append(entries[start:stop])
        start = stop
    return blocks


def squat_trim(
    queue: Queue,
    verdicts: Mapping[str, Verdict],
    now: int,
    turns_last_day: int,
    min_wait_s: int,
    age_factor: float,
    *,
    missing: Collection[str] = frozenset(),
    final: Collection[str] = frozenset(),
    judged_valid: Collection[tuple[str, str]] | None = None,
    params_hash: str = "",
) -> list[RegKey]:
    """Normal seats with an age strictly over ``age_factor * min_wait_s`` whose file is proven absent or stays not valid.

    An aged normal seat moves to the back only when:

    * its hotkey is in ``missing``: the store said there is no object at this check, and the check gave no verdict; or
    * its verdict is not valid, the verdict is final (its hotkey is in ``final``: not a held transient fault, not a
      count short of the fault tries), and ``batch_sha256`` was never judged valid under any parameters hash.

    ``judged_valid`` is the set of (sha, params_hash) pairs once judged valid; a sha present under any hash is
    enough. None means the ledger could not be read, and then no not-valid verdict moves a seat. A seat with no
    verdict that is not proven missing never moves. With no turns in the last day the wait is unknown, so no seat
    is moved.
    """
    if turns_last_day <= 0:
        return []
    moved: list[RegKey] = []
    for seat in waiting(queue):
        if zone(seat) != NORMAL:
            continue
        age = now - seat.reg.registered_at
        if seat.reg.registered_at <= 0 or not age > age_factor * min_wait_s:
            continue
        hotkey = seat.reg.hotkey
        verdict = verdicts.get(hotkey)
        if verdict is None:
            demote = hotkey in missing
        elif verdict.valid:
            demote = False
        else:
            demote = hotkey in final and judged_valid is not None and not once_valid(verdict.batch_sha256, judged_valid)
        if demote:
            moved.append(seat.reg.key)
    return moved


def restore_valid(queue: Queue, verdicts: Mapping[str, Verdict]) -> list[RegKey]:
    """Waiting seats at the back (demoted, not at the front) whose file is valid at this check, in turn order.

    They return to the normal zone, where the turn order puts them by registration block, then UID.
    """
    return [
        seat.reg.key for seat in waiting(queue)
        if seat.demoted and not seat.front and (verdict := verdicts.get(seat.reg.hotkey)) is not None and verdict.valid
    ]


@dataclass(frozen=True)
class FrontMove:
    """One seat that the operator sends to the front: the seat as it is, and its place in the turn order before and after."""

    seat: QueueEntry
    position_before: int
    position_after: int

    @property
    def changed(self) -> bool:
        return not self.seat.front or self.seat.demoted


def plan_front(queue: Queue, served_hotkeys: Iterable[str], hotkeys: Iterable[str]) -> tuple[list[FrontMove], list[QueueEntry]]:
    """The seats of ``hotkeys`` at the front and not demoted: one move for each hotkey, and the turn order after.

    All or nothing: one hotkey with no waiting seat refuses the whole call.
    Inside the front zone the order stays registration block, then UID. No
    other flag of a seat changes, and no other seat changes its flags.
    """
    names = list(dict.fromkeys(hotkeys))
    served, problems, picked = set(served_hotkeys), [], []
    for hotkey in names:
        seats = [seat for seat in queue.values() if seat.reg.hotkey == hotkey]
        if len(seats) == 1 and not seats[0].leased:
            picked.append(seats[0])
        elif len(seats) == 1:
            problems.append(f"{hotkey}: its seat (UID {seats[0].reg.uid}) is in an open round")
        elif seats:
            problems.append(f"{hotkey}: {len(seats)} seats have this hotkey (UIDs {', '.join(str(seat.reg.uid) for seat in seats)})")
        else:
            problems.append(f"{hotkey}: " + ("it had its turn and was charged, so it has no seat" if hotkey in served else "no seat in the queue has this hotkey"))
    if problems:
        raise V2Error("nothing was changed: " + "; ".join(problems))
    before = {seat.reg.key: place for place, seat in enumerate(waiting(queue))}
    moved = {seat.reg.key: replace(seat, front=True, demoted=False) for seat in picked}
    order = waiting({**queue, **moved})
    after = {seat.reg.key: place for place, seat in enumerate(order)}
    return [FrontMove(seat, before[seat.reg.key], after[seat.reg.key]) for seat in picked], order


@dataclass(frozen=True)
class SyncPlan:
    """Changes that bring the queue in line with one chain snapshot."""

    added: tuple[Registration, ...]
    removed: tuple[RegKey, ...]
    rehotkeyed: tuple[Registration, ...]

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.rehotkeyed)


def plan_sync(
    queue: Queue,
    served_regs: Iterable[RegKey],
    served_hotkeys: Iterable[str],
    snapshot: ChainSnapshot,
    netuid: int,
    burn_uid: int,
    max_remove_frac: float = 0.25,
    force: bool = False,
) -> SyncPlan:
    """Compare the queue with the chain.

    A registration enters the queue once. A seat that already had its turn,
    or a hotkey that already had its turn, never enters again. A seat whose
    registration left the chain is removed, unless it is in an open round.

    A bad chain read must not empty the paid queue. So an empty snapshot, a
    snapshot of another subnet, or a plan that removes more than
    ``max_remove_frac`` of the queue raises ``InfraError`` unless ``force``.
    """
    if snapshot.netuid != netuid:
        raise InfraError(f"chain snapshot is for netuid {snapshot.netuid}, expected {netuid}")
    if not snapshot.registrations:
        raise InfraError("chain snapshot has no registrations; refusing to sync")
    used_regs, used_hotkeys = set(served_regs), set(served_hotkeys)
    on_chain: dict[RegKey, Registration] = {}
    for reg in snapshot.registrations:
        if reg.uid != burn_uid and reg.key not in used_regs and reg.hotkey not in used_hotkeys:
            on_chain[reg.key] = reg
    added = [reg for key, reg in on_chain.items() if key not in queue]
    rehotkeyed = [
        reg for key, reg in on_chain.items() if key in queue and not queue[key].leased and queue[key].reg.hotkey != reg.hotkey
    ]
    removed = [key for key, seat in queue.items() if key not in on_chain and not seat.leased]
    if not force and len(queue) >= 8 and len(removed) > max_remove_frac * len(queue):
        raise InfraError(
            f"sync would remove {len(removed)} of {len(queue)} seats; refusing without force (possible bad chain read). "
            "If the chain is right, an operator applies it with the force-sync command"
        )
    by_turn = lambda reg: (reg.registration_block, reg.uid)
    return SyncPlan(tuple(sorted(added, key=by_turn)), tuple(sorted(removed)), tuple(sorted(rehotkeyed, key=by_turn)))
