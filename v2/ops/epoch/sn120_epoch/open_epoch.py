"""Open the next epoch: snapshot the cohort, reserve credits, prepare seats, unfreeze dispatch.

Dry-run by default. --apply needs --i-have-owner-decision. Re-running resumes a
draft epoch from its last completed step (recorded in the events file).
"""
from __future__ import annotations

if not __package__:  # run as a plain script
    import pathlib as _p, sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))
    __package__ = "sn120_epoch"

import argparse
from typing import Any
import dataclasses
import hashlib
import json
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Callable

from . import config as cfgmod
from . import restart_check
from . import channel1_intake
from . import state as st
from .cohort import build_cohort
from .util import append_jsonl, atomic_write_json, atomic_write_text, read_json, read_jsonl, utcnow

V2 = Path(__file__).resolve().parents[3]
STEPS = ("created", "cohort", "credits", "prepared", "patched", "opened", "markers")


def production_draw(seed: str, cfg: dict) -> tuple[list[float], str]:
    """sn120_v2.irt draw over the head's IRT snapshot (from head_refjob); imported lazily."""
    if str(V2) not in sys.path:
        sys.path.insert(0, str(V2))
    from sn120_v2.canonical import digest  # the same function sn120_v2.liquid.runner.digest
    from sn120_v2.irt import draw_from_snapshot
    template_path = Path(cfg["head_refjob"])
    template = read_json(template_path)
    snapshot = template.get("irt_snapshot")
    if snapshot is None:
        snap_path = Path(template["irt_snapshot_path"])
        snapshot = read_json(snap_path if snap_path.is_absolute() else template_path.parent / snap_path)
    draw = draw_from_snapshot(snapshot, seed, cfg["n_tasks"])
    return list(draw.weights), digest(draw.to_dict())


@dataclasses.dataclass
class Hooks:
    draw: Callable[[str, dict], tuple[list[float], str]] = production_draw
    new_seed: Callable[[], str] = lambda: secrets.token_hex(32)
    run: Callable = subprocess.run
    check: Callable = restart_check.run
    now: Callable[[], str] = utcnow
    # Channel 1 intake (only used when intake.mode == "channel1"); all injectable for tests.
    channel1_reader: Any = None
    fetch_submission: Callable[[str], bytes | None] | None = None
    presign_put: Callable[[str, str], str] | None = None
    spawn: Callable | None = None
    alive: Callable | None = None
    put_public_json: Callable[[str, Any], None] | None = None


def seed_commit(seed: str) -> str:
    return hashlib.sha256(seed.encode("ascii")).hexdigest()


def fresh_seed(root: Path, cfg: dict, hooks, epoch_id: int) -> str:
    """Seed for an epoch after the first: its own, never the head's round_seed or an earlier epoch's seed.

    A seed file already present for this epoch id is a pre-drawn seed (bank built ahead of time) and is used as is.
    """
    pre = st.seed_path(root, epoch_id)
    if pre.exists() and pre.read_text().strip():
        return pre.read_text().strip()
    forbidden = {str((read_json(cfg["head_refjob"], {}) or {}).get("round_seed") or "")}
    for path in st.epochs_dir(root).glob("epoch-*.seed"):
        forbidden.add(path.read_text().strip())
    for _ in range(8):
        seed = hooks.new_seed()
        if seed and seed not in forbidden:
            return seed
    raise RuntimeError("could not draw a fresh epoch seed distinct from round_seed and earlier epoch seeds")


def find_bank(cfg: dict, digest: str, head8: str) -> dict:
    """The king bank for this draw: bank.json with the same draw_digest (and head)."""
    base = cfgmod.bank_dir(cfg)
    names = [cfg["king_bank_name"]] if cfg["king_bank_name"] else sorted(p.parent.name for p in base.glob("*/bank.json"))
    for name in names:
        bank = read_json(base / name / "bank.json")
        if not bank or bank.get("draw_digest") != digest:
            continue
        if str(bank.get("head_version_id", ""))[:8] not in ("", head8):
            continue
        return {"name": name, "K": len(bank.get("null_outcomes") or []), "ready": True}
    return {"name": cfg["king_bank_name"], "K": None, "ready": False}


def load_inputs(root: Path, head8: str, epoch_id: int) -> dict:
    aborted = []
    if epoch_id == 1:
        for seat in read_json(root / "state" / f"aborted-at-freeze-{head8}.json", []) or []:
            data = read_json(root / "seats" / seat / "seat.json")
            if data:
                aborted.append(data)
    previous = st.latest(root)
    return {
        "queue": read_json(root / "state" / "public-queue-refresh.json", {}) or {},
        "debits": read_jsonl(root / "evalfee" / "state" / "debits.jsonl"),
        "credits": read_jsonl(root / "evalfee" / "state" / "credits.jsonl"),
        "ledger": read_jsonl(st.ledger_path(root)),
        "disqualified": read_json(root / "disqualified_seats.json", {}) or {},
        "aborted": aborted,
        "carry": (previous or {}).get("carry", []) if previous and previous["status"] in ("closed", "aborted") else [],
        "queued_channel1": (previous or {}).get("queued_channel1", []) if previous and previous["status"] in ("closed", "aborted") else [],
    }


def scoring_config_digest(cfg: dict, draw_digest: str, head_version_id: str) -> str:
    """Everything the close scores with, fixed at open: sha256 of canonical JSON."""
    data = {"crown_bar": cfg["crown_bar"], "tie_break": cfg["tie_break"], "n_tasks": cfg["n_tasks"],
            "ref_K": cfg["ref_K"], "draw_digest": draw_digest, "head_version_id": head_version_id}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def frozen_config(cfg: dict, draw_digest: str | None = None, head_version_id: str | None = None) -> dict:
    keys = ("crown_bar", "fwer", "participant_cap", "n_tasks", "tie_break", "capacity", "decided_by", "seat_minutes")
    out = {k: cfg[k] for k in keys}
    if cfg.get("concurrent"):  # concurrent=false epochs keep the baseline state layout byte for byte
        out.update(concurrent=True, ref_K=cfg["ref_K"],
                   scoring_config_digest=scoring_config_digest(cfg, draw_digest or "", head_version_id or ""))
    return out



def _rekey_channel1_entry(item: dict, *, epoch_id: int, queue_pos: int) -> dict:
    uid = int(item["uid"])
    hk = str(item["hotkey"])
    sha = str(item["batch_sha256"])
    seat = f"{uid}-{hk[:8]}-{sha[:8]}-e{epoch_id:04d}"
    out = {
        "queue_pos": queue_pos,
        "seat": seat,
        "uid": uid,
        "hotkey": hk,
        "coldkey": item.get("coldkey"),
        "batch_sha256": sha,
        "credit": item["credit"],
        "credited_rollouts": int(item.get("credited_rollouts", 1)),
        "confirm_ts": item.get("confirm_ts"),
        "source": item.get("source", "channel1"),
        "carry_count": int(item.get("carry_count", 0)),
        "swapped_from": item.get("swapped_from"),
        "status": "waiting",
        "seats_run": list(item.get("seats_run") or []),
    }
    for opt in ("object_key", "commit_block"):
        if item.get(opt) is not None:
            out[opt] = item[opt]
    return out


def merge_channel1_cohort(carry: list[dict], prev_queued: list[dict], new_cohort: list[dict],
                          *, epoch_id: int, cap: int | None = None) -> tuple[list[dict], list[dict]]:
    """General carry + overflow queue merge for channel1 mode.

    Order:
    1. Previously queued Channel 1 entries (prev_queued) in original block order.
    2. Carried entries from the previous epoch (carry) in original order.
    3. New Channel 1 submissions (new_cohort) from the current block window in block order.

    Deduplication & capacity:
    - Each UID runs at most once per epoch. If a UID appears in both earlier and later lists
      (e.g. both queued/carried and a new submission), the earlier entry runs in this epoch and
      the later submission waits in queued_channel1 with its credit intact.
    - If cap is set, entries beyond cap wait in queued_channel1 with credit intact.
    """
    cohort: list[dict] = []
    queued: list[dict] = []
    used_uids: set[int] = set()
    ordered = list(carry) + list(prev_queued) + list(new_cohort)

    for item in ordered:
        uid = int(item["uid"])
        if uid in used_uids or (cap is not None and len(cohort) >= cap):
            q_item = dict(item)
            q_item.setdefault("queued_from_epoch", epoch_id)
            queued.append(q_item)
            continue
        cohort.append(_rekey_channel1_entry(item, epoch_id=epoch_id, queue_pos=len(cohort) + 1))
        used_uids.add(uid)

    return cohort, queued


def plan(cfg: dict, hooks: Hooks, *, skip_check: bool = False) -> dict:
    root = cfgmod.root(cfg)
    problems: list[str] = []
    latest = st.latest(root)
    if latest and latest["status"] in st.ACTIVE:
        return {"epoch_id": latest["epoch_id"], "problems": [f"epoch {latest['epoch_id']} is {latest['status']}"]}
    resume = latest if latest and latest["status"] == "draft" else None
    epoch_id = resume["epoch_id"] if resume else (latest["epoch_id"] + 1 if latest else 1)
    for key in cfgmod.undecided(cfg):
        problems.append(f"owner decision not recorded: decided_by.{key}")
    check = None
    if not skip_check:
        check = hooks.check(cfg["paths"], cfg["inference_status_cmd"], crown_block=cfg["crown_block"],
                            pre_open=True, journal_kinds=cfg["journal_head_kinds"])
        if not check["ok"]:
            problems.append("restart_check failed: " + ", ".join(c["name"] for c in check["checks"] if not c["ok"]))
    head = restart_check.site_head(cfgmod.site(cfg))
    head_version = str(head.get("version_id") or "")
    if not head_version:
        problems.append("no head version in site head.json")
    head8 = head_version[:8]
    if resume:
        seed = (st.seed_path(root, epoch_id).read_text().strip() if st.seed_path(root, epoch_id).exists() else None)
        source = resume["draw"]["source"]
    elif epoch_id == 1 and cfg["epoch1_seed_source"] == "head_refjob":
        seed, source = str((read_json(cfg["head_refjob"]) or {}).get("round_seed") or ""), "head_refjob"
    else:
        seed, source = fresh_seed(root, cfg, hooks, epoch_id), "fresh"
    if not seed:
        problems.append("no epoch seed (head_refjob round_seed missing?)")
        return {"epoch_id": epoch_id, "problems": problems, "check": check}
    weights, digest = hooks.draw(seed, cfg)
    if len(weights) != cfg["n_tasks"]:
        problems.append(f"draw has {len(weights)} tasks, expected {cfg['n_tasks']}")
    if cfg["concurrent"]:
        # The reference set is built during the epoch (refs.py); no bank is needed to open.
        bank = {"name": cfgmod.ref_bank_name(cfg, head=head_version, epoch=epoch_id), "K": cfg["ref_K"], "ready": False}
    else:
        bank = find_bank(cfg, digest, head8)
    if not cfg["concurrent"] and not bank["ready"] and not cfg["bank_building"]:
        problems.append("no king bank matches the epoch draw digest (set bank_building=true to open anyway)")
    if not cfg["concurrent"] and not bank["ready"] and not bank["name"]:
        problems.append("bank_building needs king_bank_name")
    if not cfg["concurrent"] and not bank["ready"] and bank["name"]:
        built = read_json(cfgmod.bank_dir(cfg) / bank["name"] / "bank.json", None)
        if built and built.get("draw_digest") != digest:
            problems.append(f"king_bank_name {bank['name']} is a bank for a different draw; this epoch's "
                            f"{source} draw needs its own bank")
    inputs = load_inputs(root, head8, epoch_id)
    intake = cfg.get("intake") or {"mode": "legacy"}
    channel1_doc = None
    if intake.get("mode") == "channel1":
        frozen = channel1_intake.frozen_snapshot(root, epoch_id)
        try:
            channel1_doc = frozen or channel1_intake.take_snapshot(
                root, epoch_id, intake, hooks.channel1_reader, hooks.fetch_submission)
        except channel1_intake.IntakeError as exc:
            problems.append(f"channel1 intake: {exc}")
            channel1_doc = {"cohort": [], "exclusions": [], "error": str(exc)}
        eff_cap = len(inputs["carry"]) if (epoch_id == 6 and inputs["carry"]) else cfg["participant_cap"]
        cohort, queued_channel1 = merge_channel1_cohort(
            inputs["carry"], inputs["queued_channel1"], channel1_doc["cohort"],
            epoch_id=epoch_id, cap=eff_cap)
        overflow, exclusions = queued_channel1, channel1_doc["exclusions"]
    elif resume and resume["cohort"]:
        cohort, overflow, exclusions = resume["cohort"], resume["overflow"], resume["exclusions"]
        queued_channel1 = resume.get("queued_channel1", [])
    else:
        cohort, overflow, exclusions = build_cohort(
                inputs["queue"], inputs["debits"], inputs["credits"], inputs["ledger"], epoch_id=epoch_id,
                aborted=inputs["aborted"], carry=inputs["carry"], disqualified=inputs["disqualified"],
                cap=cfg["participant_cap"])
        queued_channel1 = []
    king = {"uid": restart_check.king_uid(head, cfgmod.root(cfg)), "hotkey": restart_check.king_hotkey(head, cfgmod.root(cfg))}
    return {"epoch_id": epoch_id, "resume": bool(resume), "problems": problems, "check": check, "seed": seed,
            "draw": {"seed_commit": seed_commit(seed), "seed": None, "digest": digest,
                     "n_tasks": cfg["n_tasks"], "source": source,
                     # Epoch 1 reuses the head's own draw (head round_seed): that seed is never revealed.
                     "seed_private": source == "head_refjob"},
            "head_version_id": head_version, "king": king, "king_bank": bank,
            "cohort": cohort, "overflow": overflow, "queued_channel1": queued_channel1, "exclusions": exclusions,
            "intake_mode": intake.get("mode", "legacy"), "channel1_snapshot": channel1_doc}


def public_plan(p: dict) -> dict:
    """Printable plan: never the seed, coldkeys or credit ids."""
    keep = ("queue_pos", "seat", "uid", "source", "carry_count", "swapped_from", "credited_rollouts")
    return {"epoch_id": p["epoch_id"], "resume": p.get("resume"), "problems": p["problems"],
            "check": p.get("check"), "draw": p.get("draw"), "head_version_id": p.get("head_version_id"),
            "king_bank": p.get("king_bank"),
            "cohort": [{k: e.get(k) for k in keep} for e in p.get("cohort", [])],
            "overflow": len(p.get("overflow", [])), "queued_channel1": len(p.get("queued_channel1", [])), "exclusions": p.get("exclusions", []),
            "intake_mode": p.get("intake_mode", "legacy"),
            "channel1_snapshot": ({k: p["channel1_snapshot"].get(k) for k in
                                   ("open_block_exclusive", "close_block", "snapshot_block", "channel_rows")}
                                  | {"accepted": len(p["channel1_snapshot"].get("accepted", [])),
                                     "rejected": len(p["channel1_snapshot"].get("rejected", []))})
            if p.get("channel1_snapshot") else None}


def _step(root, epoch_id, name):
    st.event(root, epoch_id, "step", step=name)


def apply(cfg: dict, p: dict, hooks: Hooks, out=print) -> dict:
    root, epoch_id = cfgmod.root(cfg), p["epoch_id"]
    with st.lock(root):
        done = st.steps_done(root, epoch_id)
        if "created" not in done:
            atomic_write_text(st.seed_path(root, epoch_id), p["seed"] + "\n", mode=0o600)
            state = st.new_state(epoch_id, head_version_id=p["head_version_id"], king=p["king"], draw=p["draw"],
                                 king_bank=p["king_bank"], config=frozen_config(cfg, p["draw"]["digest"], p["head_version_id"]), now=hooks.now())
            st.save(root, state)
            _step(root, epoch_id, "created")
        state = st.load(root, epoch_id)
        if "cohort" not in done:
            if p.get("intake_mode") == "channel1":
                channel1_intake.save_snapshot(root, p["channel1_snapshot"])
                channel1_intake.record_next_window_start(root, epoch_id, p["channel1_snapshot"]["snapshot_block"])
                state["intake"] = {"mode": "channel1", "snapshot_block": p["channel1_snapshot"]["snapshot_block"]}
            state.update(cohort=p["cohort"], overflow=p["overflow"], queued_channel1=p.get("queued_channel1", []), exclusions=p["exclusions"])
            st.save(root, state)
            _step(root, epoch_id, "cohort")
        if "credits" not in done:
            reserve_credits(root, state)
            _step(root, epoch_id, "credits")
        if "prepared" not in done:
            for item in state["cohort"]:
                seat_dir = root / "seats" / item["seat"]
                if (seat_dir / "job.template.json").exists():
                    continue
                argv = cfgmod.fill(cfg["prepare_cmd"], uid=item["uid"], hotkey=item["hotkey"],
                                   batch=item["batch_sha256"], seat=item["seat"])
                if not argv:
                    raise RuntimeError("prepare_cmd is not configured")
                result = hooks.run(argv)
                if result.returncode != 0 or not (seat_dir / "job.template.json").exists():
                    raise RuntimeError(f"prepare_cmd failed for {item['seat']} (rc={result.returncode}); re-run resumes")
            _step(root, epoch_id, "prepared")
        if "patched" not in done:
            for item in state["cohort"]:
                patch_seat(root / "seats" / item["seat"], state, cfg)
            _step(root, epoch_id, "patched")
        intake = cfg.get("intake") or {}
        if "presigned" not in done and intake.get("mode") == "channel1" and intake.get("publish_presigned"):
            rec = channel1_intake.publish_next_presigned(root, epoch_id, intake, hooks.channel1_reader,
                                                         hooks.presign_put, hooks.put_public_json)
            out(f"published sealed presigned PUT URLs for epoch {rec['epoch']}: {rec['published_count']} "
                f"(skipped {rec['skipped_count']})")
            _step(root, epoch_id, "presigned")
        if "opened" not in done:
            state = st.transition(st.load(root, epoch_id), "open", hooks.now())
            st.save(root, state)
            _step(root, epoch_id, "opened")
        if "markers" not in done:
            atomic_write_text(root / "EPOCH_OPEN", f"{epoch_id}\n")
            out(f"wrote {root / 'EPOCH_OPEN'}")
            for name in ("EPOCH_PAUSED", "DISPATCH_FROZEN"):
                path = root / name
                if path.exists():
                    path.unlink()
                    out(f"removed {path}")
                else:
                    out(f"absent {path}")
            _step(root, epoch_id, "markers")
        return st.load(root, epoch_id)


def reserve_credits(root: Path, state: dict) -> None:
    """credit_reserved once per (credit, epoch); credit_swapped once per credit."""
    ledger = read_jsonl(st.ledger_path(root))
    reserved = {(r["credit"], r.get("epoch")) for r in ledger if r.get("kind") == "credit_reserved"}
    swapped = {r["credit"] for r in ledger if r.get("kind") == "credit_swapped"}
    for item in state["cohort"]:
        if (item["credit"], state["epoch_id"]) not in reserved:
            append_jsonl(st.ledger_path(root), {"kind": "credit_reserved", "credit": item["credit"],
                                                "epoch": state["epoch_id"], "seat": item["seat"], "at": utcnow()})
        if item.get("swapped_from") and item["credit"] not in swapped:
            append_jsonl(st.ledger_path(root), {"kind": "credit_swapped", "credit": item["credit"],
                                                "epoch": state["epoch_id"], "from_batch": item["swapped_from"],
                                                "to_batch": item["batch_sha256"], "at": utcnow()})


def patch_seat(seat_dir: Path, state: dict, cfg: dict) -> None:
    seed = (st.seed_path(cfgmod.root(cfg), state["epoch_id"])).read_text().strip()
    template = read_json(seat_dir / "job.template.json")
    n_tasks = int(state["draw"]["n_tasks"])
    template["round_seed"] = seed
    template["task_start"] = 0
    template["task_stop"] = n_tasks
    template["king_bank_path"] = f"{cfg['pod_king_bank_dir'].rstrip('/')}/{state['king_bank']['name']}.json"
    atomic_write_json(seat_dir / "job.template.json", template, mode=0o600)
    seat = read_json(seat_dir / "seat.json", {}) or {}
    seat.update(epoch=state["epoch_id"], no_early_stop=True, task_range=[0, state["draw"]["n_tasks"]])
    if state["config"].get("concurrent"):
        seat["defer_king"] = True  # dispatch: SN120_EPOCH_DEFER_KING=1, the pod never reads a king bank
    atomic_write_json(seat_dir / "seat.json", seat)


def main(argv=None, hooks: Hooks | None = None, out=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", help="override paths.liquid_root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--i-have-owner-decision", action="store_true")
    parser.add_argument("--skip-check", action="store_true", help="dry-run only")
    args = parser.parse_args(argv)
    injected = hooks is not None
    hooks = hooks or Hooks()
    cfg = cfgmod.load(args.config, {"paths": {"liquid_root": args.root}} if args.root else None)
    if not injected:
        channel1_intake.wire_live_hooks(cfg, hooks)
    if args.apply and args.skip_check:
        out("refusing: --skip-check is allowed only with --dry-run")
        return 2
    if args.apply and not args.i_have_owner_decision:
        out("refusing: --apply needs --i-have-owner-decision")
        return 2
    p = plan(cfg, hooks, skip_check=args.skip_check)
    out(json.dumps(public_plan(p), indent=2, default=str))
    if p["problems"]:
        out("preconditions failed; nothing written")
        return 1
    if not args.apply:
        out("dry-run: nothing written")
        return 0
    state = apply(cfg, p, hooks, out)
    out(f"epoch {state['epoch_id']} {state['status']}: {len(state['cohort'])} seats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
