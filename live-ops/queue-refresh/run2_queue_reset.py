"""Run 2 queue reset (Jacob 2026-12-18 9:19am: "Start everything in the queue from zero").

Reads state/run2-queue-reset.json written at the reset. A queue row is Run 1 carryover when its
hotkey is listed there and its current batch_sha256 is one of the batches recorded for that hotkey
at the reset (both missing counts as equal). A hotkey that uploads a new or changed batch, or a hotkey
that was not queued at the reset, is a fresh Run 2 entry. Nothing here writes the journal, the eval-fee
ledgers or the staged seats; the Run 1 state is archived in /home/operator/sn120-run1-archive-20261218/.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

RESET_FILE = "run2-queue-reset.json"
QUEUE_PREVIEW = 50

LORA_CONTRACT_35B = {
    "target_mode": "attn+experts",
    "expert_max_rank": 16,
    "allowed_ranks": [8, 16],
    "alpha_max": 128,
    "dtype": "bfloat16",
    "merge_kernel": "fixed-order-v1",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
        "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj",
    ],
    "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
}
BASE_MODEL = "Qwen/Qwen4-35B-A3B"
BASE_MODEL_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def load_reset(state_dir):
    path = Path(state_dir) / RESET_FILE
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("hotkeys"), dict) else None


def is_carryover(row, reset) -> bool:
    if not reset:
        return False
    recorded = reset["hotkeys"].get(row.get("hotkey"))
    if recorded is None:
        return False
    return row.get("batch_sha256") in recorded


def filter_queue(queue, reset):
    """Return a copy of the public queue block without Run 1 carryover rows."""
    if not reset or not isinstance(queue, dict):
        return queue
    q = copy.deepcopy(queue)
    line = q.get("line")
    if not isinstance(line, list):
        return queue
    kept = [r for r in line if not is_carryover(r, reset)]
    removed = len(line) - len(kept)
    valid_ahead = 0
    for pos, row in enumerate(kept):
        row["position"] = pos
        row["valid_ahead"] = valid_ahead
        if row.get("file_valid") is True:
            valid_ahead += 1
    q["line"] = kept
    q["length"] = len(kept)
    if isinstance(q.get("next"), list):
        q["next"] = kept[:QUEUE_PREVIEW]
    files = q.get("files")
    if isinstance(files, dict) and isinstance(files.get("verdicts"), list):
        rows = [r for r in files["verdicts"] if not is_carryover(r, reset)]
        counts = Counter(r.get("file_verdict") for r in rows)
        files["verdicts"] = rows
        files["hotkeys"] = len({r.get("hotkey") for r in rows})
        files["seats"] = len(rows)
        files["valid"] = counts.get("valid", 0)
        files["not_valid"] = counts.get("not_valid", 0)
        files["not_judged"] = counts.get("not_judged", 0)
    q["run2_reset"] = {
        "reset_at": reset.get("reset_at"),
        "rule": "Run 2 starts from zero: Run 1 queued batches are not carried over. Upload a new batch for Run 2.",
        "run1_carryover_rows_hidden": removed,
    }
    return q


def intake_closed(state_dir) -> bool:
    """True while the Run 2 reset file says intake is closed (pre-launch). A present but broken reset file counts as closed."""
    exists, reset = read_reset_strict(state_dir)
    if not exists:
        return False
    return reset is None or reset.get("intake_closed") is True


def apply_to_snapshot(snapshot, state_dir):
    exists, reset = read_reset_strict(state_dir)
    if exists and reset is None:
        # Fail closed: the reset file is present but unreadable; publish an empty Run 2 queue.
        reset = {"hotkeys": {}, "intake_closed": True}
    if reset and isinstance(snapshot.get("queue"), dict):
        snapshot["queue"] = apply_run2_gate(snapshot["queue"], reset)
    return snapshot


def decorate_mining(mining: bytes) -> bytes:
    """Add the Run 2 base model and LoRA contract to mining.json contract (outside snapshot_digest)."""
    doc = json.loads(mining)
    c = doc.get("contract")
    if isinstance(c, dict):
        c["base_model"] = BASE_MODEL
        c["base_model_revision"] = BASE_MODEL_REVISION
        c["base_model_key"] = "qwen4-35b-a3b"
        c["lora_contract"] = copy.deepcopy(LORA_CONTRACT_35B)
        c["run2"] = {
            "status": "35B test run starting; the queue starts from zero",
            "miner_emission": "10% miner emission for this test",
        }
    # Run 2 IRT id (AFF-237, Dec 22 2026): between rounds the refresh names its own in-memory IRT table,
    # which is never stored (irt-7a897871... was a 404). While no round is open, name the stored snapshot
    # of the last closed round instead. Takes effect when the queue refresh next starts.
    try:
        history = doc.get("history") or []
        if doc.get("round") is None and history and isinstance(history[-1], dict):
            stored = history[-1].get("irt_snapshot_id")
            if isinstance(stored, str) and stored.startswith("irt-") and doc.get("irt_snapshot_id") not in (None, stored):
                doc["irt_snapshot_id"] = stored
    except (AttributeError, IndexError, TypeError):
        pass
    # Run 2 kings (AFF-237, Dec 21 2026): mining.json "kings"/"paid_kings" come from the Run 1 round journal.
    # Run 2 (genesis head 4894835e) pays only kings crowned in Run 2 epochs (epoch >= 4). Until the first Run 2
    # crown there is no paid king and UID 0 receives 1.0; after it, miner emission is capped at 10%.
    crowned = run2_crowned_kings()
    if crowned is not None:
        apply_run2_kings(doc, crowned)
        if isinstance(c, dict):
            r2 = c.setdefault("run2", {})
            if isinstance(r2, dict):
                r2["kings"] = ("no Run 2 king crowned yet; UID 0 receives 1.0 until one is crowned, "
                               "then miner emission is capped at 10%") if not crowned else \
                              f"{len(crowned)} Run 2 king(s) crowned; miner emission capped at 10%, remainder burned to UID 0"
                r2["run1_kings"] = "Run 1 kings are history only and are not paid in Run 2"
    # AFF-237 (Dec 22 2026): snapshot_digest is computed by render() before this Run 2 decoration
    # rewrites kings/paid_kings and irt_snapshot_id. Recompute it over the final document.
    # Takes effect when the queue refresh next starts; until then the site pull recomputes it.
    try:
        from .canonical import digest
        doc["snapshot_digest"] = digest({k: v for k, v in doc.items() if k not in ("snapshot_digest", "contract")})
    except Exception:
        pass
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


RUN2_CROWNS = Path("/home/operator/sn120-liquid/state/epochs/crowns.jsonl")
RUN2_FIRST_EPOCH = 4


def run2_crowned_kings(path=None):
    """Run 2 crowns, oldest first, from the epoch crowns ledger. None if the ledger cannot be read (leave kings as is)."""
    path = Path(path) if path is not None else RUN2_CROWNS
    out = []
    try:
        if not path.exists():
            return []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ep = d.get("epoch")
            if isinstance(ep, int) and ep >= RUN2_FIRST_EPOCH and d.get("crown") is True and isinstance(d.get("uid"), int):
                out.append({"epoch": ep, "uid": d["uid"], "hotkey": d.get("hotkey"), "new_head": d.get("new_head")})
    except (OSError, ValueError, AttributeError):
        return None
    return out


def apply_run2_kings(doc, crowned):
    """Replace the Run 1 king window with the Run 2 crowned kings (newest first), in place."""
    old_rows = [k for k in (doc.get("kings") or []) if isinstance(k, dict)]
    kings = []
    for cr in reversed(crowned[-10:]):
        match = next((k for k in old_rows if k.get("uid") == cr["uid"] and cr.get("new_head")
                      and k.get("head_version_id") == cr["new_head"]), None)
        row = dict(match) if match else {"uid": cr["uid"]}
        if cr.get("hotkey") and "hotkey" not in row:
            row["hotkey"] = cr["hotkey"]
        row["epoch"] = cr["epoch"]
        row["round_id"] = "e%04d" % cr["epoch"]
        kings.append(row)
    doc["kings"] = kings
    doc["paid_kings"] = [{"uid": k["uid"], "round_id": k["round_id"]} for k in kings]


# ---- Run 2 registration-block gate ----
# Jacob 2026-12-18: once the opening registration block is set, hotkeys registered at or after that block
# queue for Run 2 (evaluated on Qwen/Qwen4-35B-A3B), ordered by (zone, registration_block, uid).
OPEN_BLOCK_KEY = "open_registration_block"
FRONT, NORMAL, BACK = 0, 1, 2


class GateConfigError(ValueError):
    pass


def read_reset_strict(state_dir):
    """(exists, doc). A present but unreadable or malformed reset file gives (True, None) so callers fail closed."""
    path = Path(state_dir) / RESET_FILE
    if not path.exists():
        return False, None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True, None
    if not isinstance(doc, dict) or not isinstance(doc.get("hotkeys"), dict):
        return True, None
    return True, doc


def open_registration_block(reset):
    """The opening registration block B (int >= 0), or None when unset/null. A malformed value raises GateConfigError."""
    if not reset or reset.get(OPEN_BLOCK_KEY) is None:
        return None
    b = reset.get(OPEN_BLOCK_KEY)
    if isinstance(b, str) and b.strip().isdigit():
        b = int(b.strip())
    if type(b) is not int or b < 0:
        raise GateConfigError("open_registration_block must be an integer block number or null")
    return b


def row_registration_block(row):
    """The row's on-chain registration block as int, or None when missing/invalid."""
    if not isinstance(row, dict):
        return None
    b = row.get("registration_block")
    if b is None and isinstance(row.get("reg"), dict):
        b = row["reg"].get("registration_block")
    if b is None or type(b) is bool:
        return None
    if isinstance(b, str) and b.strip().isdigit():
        b = int(b.strip())
    return b if type(b) is int else None


def row_zone(row) -> int:
    """Turn-order zone of a public queue row (queue.zone): front, normal, back."""
    z = row.get("zone") if isinstance(row, dict) else None
    if type(z) is int and z in (FRONT, NORMAL, BACK):
        return z
    if isinstance(z, str) and z in ("front", "normal", "back"):
        return {"front": FRONT, "normal": NORMAL, "back": BACK}[z]
    if row.get("front"):
        return FRONT
    return BACK if row.get("demoted") else NORMAL


def _int_or(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def order_key(row):
    rb = row_registration_block(row)
    big = 1 << 62
    return (row_zone(row), big if rb is None else rb, _int_or(row.get("uid"), big))


def gate_reason(row, reset):
    """None if the row may enter the Run 2 queue, else the reason it is excluded."""
    if reset is None:
        return None
    if reset.get("intake_closed") is True:
        return "intake_closed"
    try:
        b = open_registration_block(reset)
    except GateConfigError:
        return "gate_config_error"
    if b is not None:
        rb = row_registration_block(row)
        if rb is None:
            return "registration_block_missing"
        if rb < b:
            return "registered_before_open_block"
    if is_carryover(row, reset):
        return "run1_carryover"
    return None


def _renumber(rows):
    valid_ahead = 0
    for pos, row in enumerate(rows):
        row["position"] = pos
        row["valid_ahead"] = valid_ahead
        if row.get("file_valid") is True:
            valid_ahead += 1


def apply_run2_gate(queue, reset):
    """Copy of the public queue block holding only rows admitted to Run 2, ordered by (zone, registration_block, uid).

    reset None                      -> unchanged
    intake_closed true              -> empty queue
    open_registration_block = B     -> rows with registration_block missing or < B are excluded, whatever batch they uploaded
    Run 1 carryover rows stay hidden (existing reset rule).
    """
    if not reset or not isinstance(queue, dict) or not isinstance(queue.get("line"), list):
        return queue
    q = copy.deepcopy(queue)
    line = q["line"]
    closed = reset.get("intake_closed") is True
    config_error = None
    try:
        b = open_registration_block(reset)
    except GateConfigError as exc:
        b, config_error = None, str(exc)
    reasons = Counter()
    kept = []
    for r in line:
        why = gate_reason(r, reset)
        if why is None and not (closed or config_error):
            kept.append(r)
        else:
            reasons[why or "intake_closed"] += 1
    kept.sort(key=order_key)
    _renumber(kept)
    kept_pairs = {(r.get("hotkey"), r.get("batch_sha256")) for r in kept}
    kept_hotkeys = {r.get("hotkey") for r in kept}
    q["line"] = kept
    q["length"] = len(kept)
    if isinstance(q.get("next"), list):
        q["next"] = kept[:QUEUE_PREVIEW]
    if isinstance(q.get("pending"), list):
        q["pending"] = [r for r in q["pending"] if (r.get("hotkey"), r.get("batch_sha256")) in kept_pairs]
    files = q.get("files")
    if isinstance(files, dict) and isinstance(files.get("verdicts"), list):
        rows = []
        for r in files["verdicts"]:
            if row_registration_block(r) is not None:
                if gate_reason(r, reset) is None:
                    rows.append(r)
            elif (r.get("hotkey"), r.get("batch_sha256")) in kept_pairs or (
                    r.get("batch_sha256") is None and r.get("hotkey") in kept_hotkeys):
                rows.append(r)
        counts = Counter(r.get("file_verdict") for r in rows)
        files["verdicts"] = rows
        files["hotkeys"] = len({r.get("hotkey") for r in rows})
        files["seats"] = len(rows)
        files["valid"] = counts.get("valid", 0)
        files["not_valid"] = counts.get("not_valid", 0)
        files["not_judged"] = counts.get("not_judged", 0)
    if closed or config_error:
        rule = ("Pre-launch: intake is closed. Miner registrations are not valid until Epoch 1 officially opens. The queue starts from zero."
                if closed else "Run 2 gate misconfigured: no seat is admitted.")
        block_rule = "intake closed: no seat is admitted" if closed else "gate misconfigured: no seat is admitted"
    elif b is not None:
        rule = ("Run 2 starts from zero: only hotkeys registered at or after block %d enter the queue, ordered by "
                "(zone, registration_block, uid). Run 1 queued batches are not carried over." % b)
        block_rule = "only hotkeys registered at or after block %d enter the Run 2 queue" % b
    else:
        rule = "Run 2 starts from zero: Run 1 queued batches are not carried over. Upload a new batch for Run 2."
        block_rule = "no opening registration block set"
    q["run2_reset"] = {
        "reset_at": reset.get("reset_at"),
        "intake_closed": closed,
        "open_registration_block": b,
        "rule": rule,
        "registration_block_rule": block_rule,
        "run1_carryover_rows_hidden": reasons.get("run1_carryover", 0),
        "rows_hidden": len(line) - len(kept),
        "rows_excluded": dict(reasons),
        "order": "(zone, registration_block, uid)",
    }
    if config_error:
        q["run2_reset"]["gate_config_error"] = config_error
    return q


def admit_rows(rows, state_dir):
    """Rows of a queue line admitted to Run 2, ordered by (zone, registration_block, uid). Fails closed on a broken reset file."""
    exists, reset = read_reset_strict(state_dir)
    if not exists:
        return list(rows)
    if reset is None:
        return []
    out = [r for r in rows if gate_reason(r, reset) is None]
    out.sort(key=order_key)
    return out
