"""Pre-/post-open health: head agreement, inference, payout, evals.json and cohort dispatch."""
from __future__ import annotations

if not __package__:  # run as a plain script
    import pathlib as _p, sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))
    __package__ = "sn120_epoch"

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import config as cfgmod
from . import state as st
from .util import parse_utc, read_json, read_jsonl

HEAD_FIELDS = ("new_version_id", "head_version_id")


def head8(value) -> str:
    return str(value or "").strip()[:8].lower()


def journal_head(path: Path, kinds) -> str | None:
    """Last head version in the journal, from records of a head-changing kind.

    Tolerant: kind may be under "kind" or "type"; the version may be top level
    or nested under "data"/"payload"/"record".
    """
    found = None
    for row in read_jsonl(path):
        if not isinstance(row, dict):
            continue
        kind = row.get("kind", row.get("type"))
        if kinds and kind not in kinds:
            continue
        for scope in (row, row.get("data"), row.get("payload"), row.get("record")):
            if isinstance(scope, dict):
                value = next((scope[f] for f in HEAD_FIELDS if scope.get(f)), None)
                if value:
                    found = str(value)
                    break
    return found


def site_head(site: Path) -> dict:
    data = read_json(site / "head.json", {}) or {}
    return data.get("head", data) if isinstance(data, dict) else {}


def king_uid(head: dict, root=None):
    king = head.get("king") if isinstance(head.get("king"), dict) else {}
    uid = king.get("uid", head.get("uid"))
    if uid is None and root is not None:  # ops 2026-12-14: liquid head.json has no king fields; sidecar epoch/head_king.json
        side = read_json(Path(root) / "epoch" / "head_king.json", {}) or {}
        if side.get("version_id") and side["version_id"] == head.get("version_id"):
            uid = side.get("uid")
    return uid


def king_hotkey(head: dict, root=None):
    hk = (head.get("king") or {}).get("hotkey", head.get("hotkey"))
    if hk is None and root is not None:
        side = read_json(Path(root) / "epoch" / "head_king.json", {}) or {}
        if side.get("version_id") == head.get("version_id"):
            hk = side.get("hotkey")
    return hk


def roster(weights) -> dict[int, float]:
    if isinstance(weights, dict):
        return {int(k): float(v) for k, v in weights.items()}
    out = {}
    for item in weights or []:
        if isinstance(item, dict):
            out[int(item["uid"])] = float(item.get("weight", item.get("w", 0)))
        else:
            out[int(item[0])] = float(item[1])
    return out


def _check(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": detail}


def run(paths: dict, inference_status_cmd: list[str], *, crown_block: int | None = None,
        pre_open: bool = False, journal_kinds=(), runner=subprocess.run) -> dict:
    root, site = Path(paths["liquid_root"]), Path(paths["site"] or Path(paths["liquid_root"]) / "site")
    head = site_head(site)
    version = head8(head.get("version_id"))
    checks = []

    current = (root / "kingbank" / "CURRENT")
    bank = head8(current.read_text().strip()) if current.exists() else ""
    journal = head8(journal_head(root / "state" / "journal.jsonl", set(journal_kinds)))
    # ops 2026-12-14: liquid mode no longer writes head changes to the round journal; when it holds no head
    # record at all, agreement is site head.json == kingbank/CURRENT (journal reported as "n/a").
    journal = journal or "n/a"
    checks.append(_check("head", version and version == bank and journal in (version, "n/a"),
                         {"site": version, "kingbank_current": bank, "journal": journal}))

    if inference_status_cmd:
        try:
            out = runner(inference_status_cmd, capture_output=True, text=True, timeout=60)
            status = json.loads(out.stdout or "{}")
        except Exception as exc:  # noqa: BLE001 - report, never raise
            status = {"error": type(exc).__name__}
        ok = head8(status.get("serving_version")) == version and status.get("status") == "serving"
        checks.append(_check("inference", ok, {k: status.get(k) for k in ("serving_version", "status", "error")}))
    else:
        checks.append(_check("inference", False, "inference_status_cmd not configured"))

    ws = read_json(paths["weights_state"], {}) or {}
    weights = roster((ws.get("last_valid") or {}).get("weights"))
    receipt = ws.get("last_receipt") or {}
    uid = king_uid(head, root)
    block_ok = crown_block is None or int(receipt.get("block") or 0) > int(crown_block)
    total_w = sum(weights.values())
    norm_ok = bool(weights) and abs(total_w - 1.0) < 1e-4 and all(0.0 <= w <= 1.0 + 1e-6 for w in weights.values())
    legacy_shape_ok = len(weights) == 10 and all(abs(w - 0.1) < 1e-6 for w in weights.values())
    is_genesis = (head.get("round_id") == "genesis" and head.get("parent_version_id") is None and uid is None)
    if is_genesis:
        ok = receipt.get("status") == "set" and block_ok and norm_ok and (0 in weights)
    else:
        in_weights = uid is not None and (int(uid) in weights or (norm_ok and 0 in weights))
        ok = uid is not None and in_weights and receipt.get("status") == "set" and block_ok and (legacy_shape_ok or norm_ok)
    checks.append(_check("payout", ok, {"king_uid": uid, "genesis": is_genesis,
                                        "in_roster": (0 in weights) if is_genesis else (uid is not None and int(uid) in weights),
                                        "roster": len(weights), "receipt": receipt.get("status"),
                                        "block": receipt.get("block"), "crown_block": crown_block}))

    evals = read_json(site / "evals.json", {}) or {}
    refs = set()
    head_block = evals.get("head") or {}
    refs.add(head8(head_block.get("version_id")))
    refs.add(head8((head_block.get("king_bank") or {}).get("bank") or (evals.get("king_bank") or {}).get("bank")))
    refs.add(head8((evals.get("epoch") or {}).get("head8")))
    checks.append(_check("evals", bool(version) and version in refs, {"refs": sorted(r for r in refs if r)}))

    if not pre_open:
        state = st.active(root)
        ok, detail = False, "no open/running epoch"
        if state:
            suffix = f"-e{state['epoch_id']:04d}"
            opened = parse_utc(state["opened_at"])
            started = [r for r in read_jsonl(root / "assignments.jsonl")
                       if str(r.get("seat", "")).endswith(suffix) and _ts(r) >= opened]
            ok, detail = bool(started), {"epoch": state["epoch_id"], "assigned": len(started)}
        checks.append(_check("dispatch", ok, detail))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def _ts(row: dict) -> float:
    value = row.get("started_utc", row.get("started_at", row.get("assigned_at", row.get("at", row.get("ts")))))  # ops 2026-12-14: assignments.jsonl uses started_utc
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return parse_utc(str(value))
    except ValueError:
        return 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root")
    parser.add_argument("--crown-block", type=int)
    parser.add_argument("--pre-open", action="store_true")
    args = parser.parse_args(argv)
    cfg = cfgmod.load(args.config, {"paths": {"liquid_root": args.root}} if args.root else None)
    report = run(cfg["paths"], cfg["inference_status_cmd"], crown_block=args.crown_block or cfg["crown_block"],
                 pre_open=args.pre_open, journal_kinds=cfg["journal_head_kinds"])
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
