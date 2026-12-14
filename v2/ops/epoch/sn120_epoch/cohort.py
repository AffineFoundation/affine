"""Snapshot the eligible queue into an epoch cohort: FCFS order, credits, carries and swaps."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

ANCHOR_BLOCK, ANCHOR_UNIX, BLOCK_SECONDS = 9715469, 1797189900, 12
LIVE_CREDIT = ("credit_reserved", "credit_consumed", "credit_carried")


def block_to_unix(block: int) -> int:
    return ANCHOR_UNIX + (int(block) - ANCHOR_BLOCK) * BLOCK_SECONDS


def base_seat(uid, hotkey: str, batch: str) -> str:
    return f"{uid}-{hotkey[:8]}-{batch[:8]}"


def epoch_seat(uid, hotkey: str, batch: str, epoch_id: int) -> str:
    return f"{base_seat(uid, hotkey, batch)}-e{epoch_id:04d}"


def credit_id(debit: dict, index: int) -> str:
    return debit.get("seat") or f"{debit['hotkey']}:{debit['batch_sha256']}:{index}"


def pay_times(debits: list[dict], credits: list[dict]) -> dict[str, int | None]:
    """credit id -> unix time of the coldkey top-up that covered that debit, FIFO (None if uncovered)."""
    out: dict[str, int | None] = {}
    tops: dict[str, list[dict]] = defaultdict(list)
    for row in credits:
        tops[row["coldkey"]].append(row)
    by_cold: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, debit in enumerate(debits):
        if debit.get("exempt"):
            out[credit_id(debit, index)] = None
        else:
            by_cold[debit["coldkey"]].append((index, debit))
    for coldkey, rows in by_cold.items():
        funds = sorted(tops.get(coldkey, []), key=lambda r: int(r["block"]))
        paid, spent, pointer = 0, 0, 0
        for index, debit in sorted(rows, key=lambda r: (str(r[1].get("seated_utc") or ""), r[0])):
            spent += int(debit.get("nano") or 0)
            while paid < spent and pointer < len(funds):
                paid += int(funds[pointer].get("nano") or 0)
                pointer += 1
            covered = paid >= spent
            out[credit_id(debit, index)] = (block_to_unix(funds[max(pointer - 1, 0)]["block"])
                                            if covered and funds else (0 if covered else None))
    return out


def confirm_ts(upload_ts: int, pay_ts: int | None, exempt: bool) -> int:
    """FCFS key: max(upload, pay); free/exempt entries use the upload time."""
    return int(upload_ts) if exempt or pay_ts is None else max(int(upload_ts), int(pay_ts))


def order_key(entry: dict) -> tuple:
    return (entry["confirm_ts"], int(entry["uid"]), base_seat(entry["uid"], entry["hotkey"], entry["batch_sha256"]))


def ledger_status(ledger: Iterable[dict]) -> tuple[dict[str, str], set[str]]:
    status: dict[str, str] = {}
    swapped: set[str] = set()
    for row in ledger:
        if row.get("kind") == "credit_swapped":
            swapped.add(row["credit"])
        elif row.get("kind") in (*LIVE_CREDIT, "credit_released"):
            status[row["credit"]] = row["kind"]
    return status, swapped


def _rows(value) -> list[dict]:
    return list(value.values()) if isinstance(value, dict) else list(value or [])


def build_cohort(queue: dict, debits: list[dict], credits: list[dict], ledger: list[dict], *,
                 epoch_id: int, aborted: list[dict] = (), carry: list[dict] = (),
                 disqualified: dict | None = None, cap: int | None = None,
                 rollouts=lambda debit: int(debit.get("rollouts") or 1)) -> tuple[list, list, list]:
    """Return (cohort, overflow, exclusions).

    aborted: seat.json dicts of runs interrupted at freeze. carry: entries the
    previous epoch carried (infra once, or interrupted). Everyone is ordered by
    confirm_ts; carried entries keep their original confirm_ts.
    """
    q = queue.get("queue", queue)
    line = _rows(q.get("line"))
    verdicts = _rows((q.get("files") or {}).get("verdicts"))
    disq = set((disqualified or {}).get("seats", disqualified or {}) or {})
    disq_bases = {s.rsplit("-e", 1)[0] if s.count("-") >= 3 else s for s in disq}
    status, swapped = ledger_status(ledger)
    pays = pay_times(debits, credits)

    uploads: dict[tuple, int] = {}
    for row in line + verdicts:
        if row.get("hotkey") and row.get("batch_sha256") and row.get("checked_at") is not None:
            key = (row["hotkey"], row["batch_sha256"])
            uploads[key] = min(uploads.get(key, int(row["checked_at"])), int(row["checked_at"]))
    by_pair: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
    for index, debit in enumerate(debits):
        by_pair[(debit["hotkey"], debit["batch_sha256"])].append((credit_id(debit, index), debit))

    def free_credit(pair, prefer_seat=None):
        options = by_pair.get(pair, [])
        options = sorted(options, key=lambda o: o[0] != prefer_seat)
        for cid, debit in options:
            if status.get(cid) in LIVE_CREDIT:
                continue
            return cid, debit
        return None, None

    def dq(uid, hotkey, batch) -> bool:
        return base_seat(uid, hotkey, batch) in disq_bases

    exclusions: list[dict] = []
    newest_valid: dict[str, dict] = {}
    for row in line:
        if row.get("file_valid") is True and row.get("file_verdict") == "valid" and not row.get("held"):
            have = newest_valid.get(row["hotkey"])
            if have is None or int(row.get("checked_at") or 0) > int(have.get("checked_at") or 0):
                newest_valid[row["hotkey"]] = row

    entries: list[dict] = []
    taken: set[tuple] = set()

    def add_carried(item: dict) -> None:
        item = dict(item)
        hotkey, batch = item["hotkey"], item["batch_sha256"]
        newer = newest_valid.get(hotkey)
        if newer and newer["batch_sha256"] != batch and item["credit"] not in swapped \
                and not item.get("swapped_from") and not dq(newer["uid"], hotkey, newer["batch_sha256"]):
            item["swapped_from"], item["batch_sha256"] = batch, newer["batch_sha256"]
            taken.add((hotkey, batch))
        if dq(item["uid"], hotkey, item["batch_sha256"]):
            exclusions.append({"uid": item["uid"], "hotkey": hotkey, "reason": "disqualified"})
            return
        taken.add((hotkey, item["batch_sha256"]))
        entries.append(item)

    for item in carry:
        add_carried({**item, "status": "waiting", "seats_run": list(item.get("seats_run", []))})

    for seat in aborted:
        pair = (seat["hotkey"], seat["batch_sha256"])
        if pair in taken:
            continue
        cid, debit = free_credit(pair, prefer_seat=seat["seat"])
        if cid is None:
            exclusions.append({"uid": seat["uid"], "hotkey": seat["hotkey"], "reason": "interrupted_without_credit"})
            continue
        upload = uploads.get(pair, int(seat.get("checked_at") or 0))
        add_carried({"uid": seat["uid"], "hotkey": seat["hotkey"], "coldkey": debit.get("coldkey"),
                     "batch_sha256": seat["batch_sha256"], "credit": cid,
                     "credited_rollouts": max(1, rollouts(debit)),
                     "confirm_ts": confirm_ts(upload, pays.get(cid), bool(debit.get("exempt"))),
                     "source": "carry_interrupted", "carry_count": 0, "swapped_from": None,
                     "status": "waiting", "seats_run": [seat["seat"]]})

    seen: set[tuple] = set()
    for row in sorted(line, key=lambda r: int(r.get("position") or 0)):
        pair = (row["hotkey"], row["batch_sha256"])
        if pair in taken or pair in seen:
            continue
        seen.add(pair)
        reason = None
        if not (row.get("file_valid") is True and row.get("file_verdict") == "valid"):
            reason = "file_not_valid"
        elif row.get("held"):
            reason = "held"
        elif dq(row["uid"], *pair):
            reason = "disqualified"
        cid = debit = None
        if reason is None:
            cid, debit = free_credit(pair)
            if cid is None:
                reason = "credit_used" if by_pair.get(pair) else "no_fee_debit"
            elif not debit.get("exempt") and pays.get(cid) is None:
                reason = "fee_unpaid"
        if reason:
            exclusions.append({"uid": row["uid"], "hotkey": row["hotkey"], "reason": reason})
            continue
        entries.append({"uid": row["uid"], "hotkey": row["hotkey"], "coldkey": row.get("coldkey") or debit.get("coldkey"),
                        "batch_sha256": row["batch_sha256"], "credit": cid,
                        "credited_rollouts": max(1, rollouts(debit)),
                        "confirm_ts": confirm_ts(uploads[pair], pays.get(cid), bool(debit.get("exempt"))),
                        "source": "queue", "carry_count": 0, "swapped_from": None,
                        "status": "waiting", "seats_run": []})

    entries.sort(key=order_key)
    for pos, item in enumerate(entries, 1):
        item["queue_pos"] = pos
        item["seat"] = epoch_seat(item["uid"], item["hotkey"], item["batch_sha256"], epoch_id)
    if cap is None:
        return entries, [], exclusions
    return entries[:cap], entries[cap:], exclusions
