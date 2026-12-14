"""SN120 eval fee ledger (prepaid SN51 gamma). Pure, file-backed, no chain access, no secrets.

Credits come only from finalized ``SubtensorModule.GammaTransferred`` events to the funding deposit
(written by feewatch.py into credits.jsonl). Debits are written once per evaluation at seating.
All amounts are integer nano-gamma (1 gamma = 10**9). The switch is ``eval_fee_gamma`` in config.json
(0 = off: gate() lets every seat through and writes nothing).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

NANO = 10**9
NETUID = 51
DEST_COLDKEY = "5G3ZsTZyuzLdH6idqJrK6ABcMf3S4uPRUrfTbNUQhygzQ7vU"  # gitleaks:allow (public SS58 address that miners pay eval fees to)
DEST_HOTKEY = "5DvSji33NApDCCufiV891shB1Npzb8bCHDbPTTAaaXg79BFv"
OWNERS_MAX_AGE_S = 1800  # an owner map older than this is stale: non-exempt seats wait (never charge on stale data)
CURSOR_MAX_LAG_S = 1800  # a watcher that has not advanced for this long is stale: same rule

ROOT = Path(os.environ.get("EVALFEE_DIR", "/home/operator/sn120-liquid/evalfee"))

EXEMPT, CHARGED, PAID, UNPAID, OFF = "exempt", "charged", "paid", "unpaid", "off"


def paths(root: Path | None = None) -> dict[str, Path]:
    r = Path(root or ROOT)
    s = r / "state"
    return {"root": r, "state": s, "config": r / "config.json", "credits": s / "credits.jsonl",
            "uncredited": s / "uncredited.jsonl", "debits": s / "debits.jsonl", "refunds": s / "refunds.jsonl",
            "swaps": s / "swaps.jsonl", "cursor": s / "cursor.json", "owners": s / "owners.json",
            "exempt": s / "exempt.json", "lock": s / ".ledger.lock", "public": r / "public" / "fees" / "credits.json"}


def config(root: Path | None = None) -> dict[str, Any]:
    p = paths(root)["config"]
    c = json.loads(p.read_text()) if p.exists() else {}
    c.setdefault("eval_fee_gamma", 0)
    return c


def fee_nano(cfg: Mapping[str, Any]) -> int:
    return int(round(float(cfg.get("eval_fee_gamma", 0)) * NANO))


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _append(p: Path, row: Mapping[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------- event classification (used by feewatch) ----------

def event_fields(attrs: Any) -> dict[str, Any]:
    """GammaTransferred attributes (dict with named fields, or the positional list) -> named dict."""
    names = ("netuid", "origin_coldkey", "destination_coldkey", "origin_hotkey", "destination_hotkey", "amount")
    if isinstance(attrs, Mapping):
        d = dict(attrs)
        alias = {"originColdkey": "origin_coldkey", "destinationColdkey": "destination_coldkey",
                 "originHotkey": "origin_hotkey", "destinationHotkey": "destination_hotkey"}
        return {alias.get(k, k): v for k, v in d.items()}
    if isinstance(attrs, (list, tuple)) and len(attrs) >= 6:
        return dict(zip(names, attrs))
    raise ValueError(f"unexpected GammaTransferred attributes: {attrs!r}")


def classify(f: Mapping[str, Any]) -> tuple[bool, str]:
    """(credited, reason). Only netuid 51 -> our coldkey -> our funding hotkey counts. Payer = origin_coldkey."""
    if int(f.get("netuid", -1)) != NETUID:
        return False, "other netuid"
    if f.get("destination_coldkey") != DEST_COLDKEY:
        return False, "not our coldkey"
    if f.get("destination_hotkey") is None:
        return False, "no destination hotkey"
    if f.get("destination_hotkey") != DEST_HOTKEY:
        return False, "wrong destination hotkey"
    if int(f.get("amount") or 0) <= 0:
        return False, "zero amount"
    return True, "ok"


def credit_row(block: int, ext: int | None, idx: int, f: Mapping[str, Any]) -> dict[str, Any]:
    return {"key": f"{block}-{ext}-{idx}", "block": int(block), "ext": ext, "event_index": idx,
            "coldkey": f["origin_coldkey"], "origin_hotkey": f.get("origin_hotkey"), "nano": int(f["amount"])}


def record_events(rows: Iterable[tuple[int, int | None, int, Any]], root: Path | None = None) -> tuple[int, int]:
    """Append credited/uncredited rows idempotently (by block-ext-index key). Returns (credited, uncredited) added."""
    p = paths(root)
    seen = {r["key"] for r in _jsonl(p["credits"])} | {r["key"] for r in _jsonl(p["uncredited"])}
    a = b = 0
    for block, ext, idx, attrs in rows:
        f = event_fields(attrs)
        row = credit_row(block, ext, idx, {**f, "origin_coldkey": f.get("origin_coldkey"), "amount": int(f.get("amount") or 0)})
        if row["key"] in seen:
            continue
        ok, why = classify(f)
        if ok:
            _append(p["credits"], row); a += 1
        elif f.get("destination_coldkey") == DEST_COLDKEY:  # ours but not creditable: public, for support
            _append(p["uncredited"], {**row, "destination_hotkey": f.get("destination_hotkey"), "netuid": int(f.get("netuid", -1)), "reason": why}); b += 1
        seen.add(row["key"])
    return a, b


# ---------- ledger ----------

@dataclass
class Account:
    credited: int = 0
    charged: int = 0
    refunded: int = 0
    transfers: list = field(default_factory=list)
    charges: list = field(default_factory=list)

    @property
    def balance(self) -> int:
        return self.credited - self.charged + self.refunded


def charge_key(hotkey: str, registration_block: int, batch_sha256: str) -> str:
    """One charge per evaluation of one batch file of one registration. -rN infra requeues share it."""
    return f"{hotkey}|{int(registration_block)}|{batch_sha256}"


def exempt_key(uid: int, hotkey: str, registration_block: int) -> str:
    return f"{int(uid)}|{hotkey}|{int(registration_block)}"


def load(root: Path | None = None) -> dict[str, Account]:
    p = paths(root)
    acc: dict[str, Account] = {}
    swaps = {r["old"]: r["new"] for r in _jsonl(p["swaps"])}

    def who(ck: str) -> str:
        seen = set()
        while ck in swaps and ck not in seen:
            seen.add(ck); ck = swaps[ck]
        return ck

    for r in _jsonl(p["credits"]):
        a = acc.setdefault(who(r["coldkey"]), Account())
        a.credited += int(r["nano"]); a.transfers.append(r)
    refunded = {r["charge_key"] for r in _jsonl(p["refunds"])}
    for r in _jsonl(p["debits"]):
        if r.get("coldkey") is None:  # exempt rows taken while the owner was unknown carry no money
            continue
        a = acc.setdefault(who(r["coldkey"]), Account())
        a.charged += int(r["nano"]); a.charges.append(r)
        if r["charge_key"] in refunded and int(r["nano"]) > 0:
            a.refunded += int(r["nano"])
    return acc


def charged_keys(root: Path | None = None) -> set[str]:
    return {r["charge_key"] for r in _jsonl(paths(root)["debits"])}


def exempt_set(root: Path | None = None) -> set[str] | None:
    p = paths(root)["exempt"]
    if not p.exists():
        return None
    return set(json.loads(p.read_text())["keys"])


def owners(root: Path | None = None, now: float | None = None) -> dict[str, str] | None:
    """hotkey -> owner coldkey from feewatch's owners.json, or None when missing/stale."""
    p = paths(root)["owners"]
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if (now or time.time()) - float(d.get("updated_unix", 0)) > OWNERS_MAX_AGE_S:
        return None
    return d["owners"]


def watcher_fresh(root: Path | None = None, now: float | None = None) -> bool:
    p = paths(root)["cursor"]
    if not p.exists():
        return False
    return (now or time.time()) - float(json.loads(p.read_text()).get("updated_unix", 0)) <= CURSOR_MAX_LAG_S


@contextlib.contextmanager
def _locked(root: Path | None = None):
    p = paths(root)["lock"]
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        yield


def used_exemptions(root: Path | None = None) -> set[str]:
    return {exempt_key(r["uid"], r["hotkey"], r["registration_block"]) for r in _jsonl(paths(root)["debits"]) if r.get("exempt")}


def status(seat: Mapping[str, Any], root: Path | None = None, *, cfg=None, accounts=None, exempt=None,
           owner_map=None, charged=None, used=None, fresh=None) -> tuple[str, str | None]:
    """Read-only fee status of a queue row: (off|charged|exempt|paid|unpaid, owner coldkey).
    charged: this exact evaluation already has a debit row (re-prepare / -rN requeue: no second charge).
    exempt: the registration was in the line at cutover and has not used its one free evaluation yet."""
    cfg = cfg if cfg is not None else config(root)
    fee = fee_nano(cfg)
    owner_map = owner_map if owner_map is not None else (owners(root) or {})
    ck = owner_map.get(seat.get("hotkey") or "")
    if fee <= 0:
        return OFF, ck
    charged = charged if charged is not None else charged_keys(root)
    if charge_key(seat["hotkey"], seat["registration_block"], seat.get("batch_sha256") or "") in charged:
        return CHARGED, ck
    exempt = exempt if exempt is not None else (exempt_set(root) or set())
    used = used if used is not None else used_exemptions(root)
    ek = exempt_key(seat["uid"], seat["hotkey"], seat["registration_block"])
    if ek in exempt and ek not in used:
        return EXEMPT, ck
    fresh = watcher_fresh(root) if fresh is None else fresh
    if ck is None or not fresh:
        return UNPAID, ck
    accounts = accounts if accounts is not None else load(root)
    a = accounts.get(ck)
    return (PAID if a is not None and a.balance >= fee else UNPAID), ck


def gate(seat: Mapping[str, Any], sid: str, root: Path | None = None) -> tuple[bool, str]:
    """Seating gate for prep scripts. (may_prepare, status). Fee off -> (True, off), nothing written.
    Fee on: paid -> debit the fee; exempt -> 0-nano debit (uses the exemption); charged -> no new row;
    unpaid -> (False, unpaid), nothing written, the seat keeps its place. Runs under the ledger lock and
    re-reads the ledger inside it, so concurrent preps can neither overdraw nor double-charge."""
    cfg = config(root)
    fee = fee_nano(cfg)
    if fee <= 0:
        return True, OFF
    with _locked(root):
        st, ck = status(seat, root, cfg=cfg)
        if st == UNPAID:
            return False, UNPAID
        if st == CHARGED:
            return True, CHARGED
        _append(paths(root)["debits"], {
            "charge_key": charge_key(seat["hotkey"], seat["registration_block"], seat.get("batch_sha256") or ""),
            "seat": sid, "uid": int(seat["uid"]), "hotkey": seat["hotkey"], "registration_block": int(seat["registration_block"]),
            "batch_sha256": seat.get("batch_sha256"), "coldkey": ck, "nano": 0 if st == EXEMPT else fee,
            "exempt": st == EXEMPT, "seated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        return True, st


def refund(charge_key_: str, reason: str, root: Path | None = None) -> bool:
    """Return a charged fee to its coldkey's credit (infra void that cannot be re-run). Idempotent."""
    p = paths(root)
    with _locked(root):
        if charge_key_ in {r["charge_key"] for r in _jsonl(p["refunds"])}:
            return False
        if charge_key_ not in charged_keys(root):
            raise KeyError(charge_key_)
        _append(p["refunds"], {"charge_key": charge_key_, "reason": reason, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        return True


def public_doc(root: Path | None = None, finalized_block: int | None = None) -> dict[str, Any]:
    """The public credits.json object: chain-public transfers plus charge keys of public queue seats only."""
    p = paths(root)
    cfg = config(root)
    g = lambda n: f"{n / NANO:.9f}".rstrip("0").rstrip(".") if n else "0"
    accts = {}
    for ck, a in sorted(load(root).items()):
        accts[ck] = {"credited_gamma": g(a.credited), "charged_gamma": g(a.charged), "refunded_gamma": g(a.refunded),
                     "balance_gamma": g(a.balance), "batches_charged": sum(1 for c in a.charges if int(c["nano"]) > 0),
                     "transfers": [{"block": t["block"], "ext": t["ext"], "origin_hotkey": t.get("origin_hotkey"), "gamma": g(int(t["nano"]))} for t in a.transfers],
                     "charges": [{"uid": c["uid"], "hotkey": c["hotkey"], "batch_sha256": c.get("batch_sha256"), "gamma": g(int(c["nano"])),
                                  "exempt": bool(c.get("exempt")), "seated_utc": c.get("seated_utc")} for c in a.charges]}
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "finalized_block": finalized_block,
            "fee_gamma": g(fee_nano(cfg)) if fee_nano(cfg) > 0 else str(cfg.get("announced_fee_gamma", 0)),
            "enforced": fee_nano(cfg) > 0, "netuid": NETUID, "dest_coldkey": DEST_COLDKEY, "dest_hotkey": DEST_HOTKEY,
            "accounts": accts,
            "uncredited": [{"block": r["block"], "ext": r["ext"], "origin_coldkey": r["coldkey"], "destination_hotkey": r.get("destination_hotkey"),
                            "netuid": r.get("netuid"), "gamma": g(int(r["nano"])), "reason": r["reason"]} for r in _jsonl(p["uncredited"])]}
