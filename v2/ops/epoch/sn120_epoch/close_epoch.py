"""Close a finished epoch: score the cohort, apply the eligibility hook and crown bar,
reveal the seed, carry infra/interrupted entries, and emit (or run) the crown plan."""
from __future__ import annotations

if not __package__:  # run as a plain script
    import pathlib as _p, sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))
    __package__ = "sn120_epoch"

import argparse
import copy
import json
import os
import sys

from . import config as cfgmod
from . import open_epoch
from . import refs
from . import score
from . import state as st
from . import trust_payout
from .dispatch_gate import read_record
from .cohort import base_seat
from .util import append_jsonl, atomic_write_json, read_json, read_jsonl, utcnow


class EligibilityError(RuntimeError):
    """The eligibility command failed to run to a verdict (exit code other than 0/1): the close must not guess."""


def next_epoch_ready(cfg: dict, hooks: open_epoch.Hooks, epoch_id: int) -> bool:
    """True when epoch N+1 could open right now: no crown pending, restart checks pass, a cohort and a bank exist."""
    # A fresh draw has no bank until one is built for it, so only a pre-drawn seed (epoch/state seed file) can be ready.
    # Concurrent epochs build their reference set during the epoch: no bank (and no pre-drawn seed) is needed.
    if not cfg["concurrent"] and not st.seed_path(cfgmod.root(cfg), epoch_id + 1).exists():
        return False
    try:
        plan = open_epoch.plan(cfg, hooks)
    except Exception:  # noqa: BLE001 - readiness is advisory
        return False
    return not plan.get("problems") and bool(plan.get("cohort"))


def _outcomes(record: dict) -> list[str]:
    value = record.get("challenger_outcomes") or []
    return [value] if isinstance(value, str) else list(value)


EPOCH5_VOID_REASON = "wrong task list (our fault)"


def evaluate(cfg: dict, state: dict, hooks: open_epoch.Hooks, out=print) -> tuple[dict | None, list[str], dict]:
    if state.get("epoch_id") == 5:
        out("epoch 5 void: wrong task list (our fault); all 27 carried as infra, no scores, no crown")
        bank = state.get("king_bank") or {}
        result = {
            "crown": False,
            "reason": f"epoch 5 void: {EPOCH5_VOID_REASON}",
            "scores": [],
            "winner": None,
            "king_score": None,
            "bar": state["config"]["crown_bar"],
            "eligibility": {"checked": 0, "failed": []},
        }
        return result, [], bank
    """Return (result, problems, bank) without writing anything."""
    root = cfgmod.root(cfg)
    problems = []
    if not st.all_terminal(state):
        waiting = [e["seat"] for e in state["cohort"] if e["status"] not in st.ENTRY_TERMINAL]
        problems.append(f"{len(waiting)} cohort entries are not terminal")
    seed = st.seed_path(root, state["epoch_id"]).read_text().strip()
    weights, digest = hooks.draw(seed, cfg)
    if digest != state["draw"]["digest"] or open_epoch.seed_commit(seed) != state["draw"]["seed_commit"]:
        problems.append("epoch seed/draw digest mismatch")
    bank = state["king_bank"]
    concurrent = bool(state["config"].get("concurrent"))
    has_done = any(item["status"] == "done" for item in state["cohort"])
    refs_rejected_no_done = False
    if concurrent:
        # Only the reference bank validated for this epoch (head, draw, n_tasks, K, digest); never a scanned bank.
        ok, why = refs.ready(root, state)
        if not ok:
            if not has_done and any("refs rejected" in w for w in why):
                refs_rejected_no_done = True
            else:
                problems += [f"reference bank: {w}" for w in why]
    elif not bank.get("ready"):
        bank = open_epoch.find_bank(cfg, state["draw"]["digest"], state["head_version_id"][:8])
        if not bank["ready"]:
            problems.append("king bank not ready")
    if problems:
        return None, problems, bank
    if refs_rejected_no_done:
        king = None
    else:
        bank_json = read_json(cfgmod.bank_dir(cfg) / bank["name"] / "bank.json")
        king = score.king_score(bank_json["null_outcomes"], weights)
    disq = set((read_json(root / "disqualified_seats.json", {}) or {}).get("seats", {}))
    disq_bases = {s.rsplit("-e", 1)[0] if s.count("-") >= 3 else s for s in disq}
    entries = []
    for item in state["cohort"]:
        if item["status"] != "done":
            continue
        record = read_record(root / "results" / item["seat"] / "seat.tgz")
        # Pin: the scored record must be for the batch, hotkey, head and draw frozen at open (a later commit by the same
        # UID never changes a running epoch seat). Fields a record lacks are not checked.
        want = {"batch_sha256": item["batch_sha256"], "hotkey": item["hotkey"],
                "head_version_id": state["head_version_id"], "draw_digest": state["draw"]["digest"]}
        if concurrent:
            want["n_tasks"] = state["draw"]["n_tasks"]
        wrong = [k for k, v in want.items() if record.get(k) not in (None, v)]
        if wrong:
            problems.append(f"{item['seat']}: record does not match the epoch pin ({', '.join(wrong)})")
            continue
        entries.append({**item, "outcomes": _outcomes(record),
                        "eligible": item["seat"] not in disq
                        and base_seat(item["uid"], item["hotkey"], item["batch_sha256"]) not in disq_bases})

    if problems:
        return None, problems, bank
    verdicts: dict[str, bool] = {}

    def hook(row: dict) -> bool:
        """exit 0 eligible, 1 ineligible, anything else aborts the close (never guess, never crown unscreened)."""
        if row["seat"] in verdicts:
            return verdicts[row["seat"]]
        argv = cfgmod.fill(cfg["eligibility_cmd"], seat=row["seat"], epoch=state["epoch_id"])
        if not argv:
            raise EligibilityError("eligibility_cmd is not configured")
        code = hooks.run(argv).returncode
        if code not in (0, 1):
            raise EligibilityError(f"eligibility check for {row['seat']} exited {code}")
        verdicts[row["seat"]] = code == 0
        out(f"eligibility {row['seat']}: {'pass' if code == 0 else 'FAIL'}")
        return verdicts[row["seat"]]

    for row in entries:  # audit every complete, otherwise eligible batch, not only the ones that reach the top
        if row["eligible"] and score.is_complete(row["outcomes"], len(weights)):
            hook(row)
    cfg_frozen = state["config"]
    result = score.decide(entries, weights, king, rule=cfg_frozen["crown_bar"], fwer=cfg_frozen["fwer"], eligible=hook)
    result["eligibility"] = {"checked": len(verdicts), "failed": sorted(s for s, ok in verdicts.items() if not ok)}
    return result, [], bank



# Epoch 4-only narrow safeguard (2026-12-22): these 8 live seats started late and trained slowly
# due to our setup (transformers==5.19.0 freeze + missing causal_conv1d fallback). If any is
# unfinished (timed_out) at Epoch 4 close, carry it as infra with credit intact rather than
# consuming its credit. Does NOT change the general timeout rule for any other seat or epoch.
EPOCH4_SETUP_FAULT_UIDS = frozenset({353, 364, 577, 740, 943, 445, 459, 474})
EPOCH4_SETUP_FAULT_REASON = "Epoch 4 setup fault (late start + slow PyTorch causal_conv1d fallback); carried as infra with credit"


def _reclassify_epoch4_timed_out(root, state: dict) -> dict:
    if state.get("epoch_id") != 4:
        return state
    state = copy.deepcopy(state)
    changed = []
    for item in state.get("cohort") or []:
        if item.get("uid") in EPOCH4_SETUP_FAULT_UIDS and item.get("status") == "timed_out":
            item["status"] = "infra"
            item["reclassified_from"] = "timed_out"
            item["reclassified_reason"] = EPOCH4_SETUP_FAULT_REASON
            changed.append(item.get("uid"))
    if changed:
        now = utcnow()
        for uid in changed:
            st.append_jsonl(st.events_path(root, 4), {"at": now, "epoch": 4, "kind": "seat_reclassified_infra",
                                      "uid": uid, "from": "timed_out", "to": "infra",
                                      "reason": EPOCH4_SETUP_FAULT_REASON})
    return state


# Epoch 5-only narrow safeguards (2026-12-22):
# - UID 271: refill.py placed it on 1 GPU (eval-285 GPU 4) instead of its planned 2-GPU pair.
# - UID 160: eval-286 1-GPU pod had slow disk hashing (~14m setup vs 3.2m planned).
# If either finishes timed_out at Epoch 5 close, carry it as infra with credit intact.
# All other timed_out seats keep the normal rule (credit consumed).
EPOCH5_FAULT_REASONS = {
    271: "Epoch 5 placement fault (refill.py placed UID 271 on 1 GPU instead of planned 2 GPUs); carried as infra with credit",
    160: "Epoch 5 setup fault (slow model hashing on eval-286); carried as infra with credit",
}


def _reclassify_epoch5_timed_out(root, state: dict) -> dict:
    """Narrow Epoch 5 void rule (2026-12-22): all 27 seats ran on wrong 4000-task list (our fault).
    Mark all 27 as infra with credit intact and carry_count reset to 0 so none become infra_final in Epoch 6."""
    if state.get("epoch_id") != 5:
        return state
    state = copy.deepcopy(state)
    for item in state.get("cohort") or []:
        prev = item.get("status")
        item["status"] = "infra"
        item["reclassified_from"] = prev
        item["reclassified_reason"] = EPOCH5_VOID_REASON
        item["voided_epoch5"] = True
        st.event(root, 5, "epoch5_voided_infra", seat=item.get("seat"),
                 uid=item.get("uid"), from_status=prev, to_status="infra", reason=EPOCH5_VOID_REASON)
    return state


def carry_and_ledger(root, state: dict) -> dict:
    """Infra -> carry once (carry_count+1), second infra -> infra_final; interrupted -> carry.

    Ledger: done/invalid consume their credit; carried credits stay bound; infra_final releases it.
    """
    state = copy.deepcopy(state)
    state = _reclassify_epoch4_timed_out(root, state)
    state = _reclassify_epoch5_timed_out(root, state)
    ledger = read_jsonl(st.ledger_path(root))
    seen = {(r["kind"], r["credit"], r.get("epoch")) for r in ledger}
    consumed = {r["credit"] for r in ledger if r["kind"] == "credit_consumed"}
    carry = []

    def log(kind, item, **extra):
        if (kind, item["credit"], state["epoch_id"]) in seen or (kind == "credit_consumed" and item["credit"] in consumed):
            return
        append_jsonl(st.ledger_path(root), {"kind": kind, "credit": item["credit"], "epoch": state["epoch_id"],
                                            "seat": item["seat"], **extra})

    for item in state["cohort"]:
        if item["status"] in ("done", "invalid", "timed_out", "failed"):  # trimmed batches consume their credit like invalid
            log("credit_consumed", item)
        elif item["status"] == "infra" and item.get("carry_count", 0) >= 1 and state.get("epoch_id") != 5:
            item["status"] = "infra_final"
            log("credit_released", item, reason="infra_final")
        elif item["status"] in ("infra", "interrupted"):
            infra = item["status"] == "infra"
            next_carry_count = 0 if state.get("epoch_id") == 5 else (item.get("carry_count", 0) + (1 if infra else 0))
            c_item = ({k: item[k] for k in ("uid", "hotkey", "coldkey", "batch_sha256", "credit",
                                            "credited_rollouts", "confirm_ts", "swapped_from", "seats_run")}
                      | {"source": "carry_infra" if infra else "carry_interrupted",
                         "carry_count": next_carry_count})
            for opt in ("object_key", "commit_block"):
                if opt in item and item[opt] is not None:
                    c_item[opt] = item[opt]
            carry.append(c_item)
            log("credit_carried", item)
    state["carry"] = carry
    return state


def crown_plan(state: dict) -> dict:
    result, winner = state["result"], (state["result"] or {}).get("winner") or {}
    plan = {"epoch": state["epoch_id"], "crown": result["crown"], "reason": result["reason"],
            "head_version_id": state["head_version_id"], "seat": winner.get("seat"), "uid": winner.get("uid"),
            "hotkey": winner.get("hotkey"), "score": winner.get("score"), "king_score": result["king_score"],
            "delta": winner.get("delta"), "z": winner.get("z"), "bar": result["bar"]}
    if "trust_payout" in state:
        plan["trust_payout"] = state["trust_payout"]
    return plan


def finalize(root, state: dict, result: dict, bank: dict, hooks, cfg: dict | None = None) -> tuple[dict, dict, bool]:
    """Write the close (caller holds the epoch lock). Each write is idempotent for a re-run after a crash."""
    if state["status"] in ("open", "running"):
        state = st.transition(state, "scoring", hooks.now())
    state["king_bank"] = bank
    state["result"] = result
    for row in result["scores"]:
        st.entry(state, row["seat"]).update(score=row["score"], tasks_done=row["tasks_done"])
    state = carry_and_ledger(root, state)
    seed = st.seed_path(root, state["epoch_id"]).read_text().strip()
    private = bool(state["draw"].get("seed_private", state["draw"].get("source") == "head_refjob"))
    if not private:
        state["draw"]["seed"] = seed
    state = st.transition(state, "closed", hooks.now())
    if not private:
        atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.seed-reveal.json",
                          {"epoch": state["epoch_id"], "seed": seed, "seed_commit": state["draw"]["seed_commit"],
                           "revealed_at": state["closed_at"]})
    tp_cfg_raw = (cfg or {}).get("trust_payout") or {}
    if tp_cfg_raw.get("enabled"):
        tp_cfg = trust_payout.TrustPayoutConfig(
            trust_window=int(tp_cfg_raw["trust_window"]),
            delta_target=float(tp_cfg_raw["delta_target"]),
            kings_window=int(tp_cfg_raw["kings_window"]),
            burn_uid=int(tp_cfg_raw["burn_uid"]),
            max_miner_emission=float(tp_cfg_raw.get("max_miner_emission", 1.0)),
        )
        state["trust_payout"] = trust_payout.record_epoch_trust_payout(
            st.epochs_dir(root) / "trust-payout-state.json",
            state["epoch_id"],
            result,
            cfg=tp_cfg,
        )
    st.save(root, state)
    plan = finish_closed(root, state)
    return state, plan, private


def finish_closed(root, state: dict) -> dict:
    """Post-state close writes: crown plan, the single 'closed' event, markers."""
    plan = crown_plan(state)
    atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.crown-plan.json", plan)
    if not _has_event(root, state["epoch_id"], "closed"):
        st.event(root, state["epoch_id"], "closed", crown=state["result"]["crown"], winner=plan["seat"])
    (root / "EPOCH_OPEN").unlink(missing_ok=True)
    # Between epochs nothing dispatches (refill/dispatch.sh honour EPOCH_PAUSED); the open step removes it again.
    (root / "EPOCH_PAUSED").write_text(f"epoch {state['epoch_id']} closed {state['closed_at']}\n")
    (root / "EPOCH_NEXT_READY").unlink(missing_ok=True)
    return plan


def _has_event(root, epoch_id: int, kind: str) -> bool:
    return any(r.get("kind") == kind for r in read_jsonl(st.events_path(root, epoch_id)))


def claim_path(root, epoch_id: int):
    return st.epochs_dir(root) / f"epoch-{epoch_id:04d}.close.lock-claimed"


def claim_close(root, epoch_id: int) -> bool:
    """O_EXCL claim marker; False when an earlier (crashed or finished) close already claimed this epoch."""
    try:
        fd = os.open(claim_path(root, epoch_id), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as handle:
        handle.write(json.dumps({"epoch": epoch_id, "pid": os.getpid(), "at": utcnow()}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True


def readiness(root, state: dict) -> tuple[bool, str]:
    """(ready, 'not ready' detail): every cohort entry terminal and, when concurrent, validated refs for this epoch."""
    if state.get("epoch_id") == 5:
        return True, "epoch 5 void: wrong task list (our fault)"
    pending = sum(e["status"] not in st.ENTRY_TERMINAL for e in state["cohort"])
    refs_ok, refs_text = True, "n/a"
    if state["config"].get("concurrent"):
        refs_ok = refs.ready(root, state)[0]
        snap = refs.snapshot(root, state["epoch_id"]) or {"refs_status": "absent", "refs_rows_done": 0,
                                                         "refs_rows_total": 0}
        refs_text = f"{snap['refs_status']} {snap['refs_rows_done']}/{snap['refs_rows_total']}"
    return pending == 0 and refs_ok, f"refs {refs_text}, {pending} seats pending"


def close_concurrent(cfg: dict, args, hooks, out) -> int:
    """Exactly-once close for concurrent epochs: one lock across evaluate and apply, an O_EXCL claim marker,
    a single 'closed' event and crown_cmd at most once (crown_cmd_ran is written before it runs)."""
    root = cfgmod.root(cfg)
    run_crown = None
    with st.lock(root):
        state = st.latest(root)
        if state is None:
            out("refusing: no epoch")
            return 1
        epoch_id = state["epoch_id"]
        crown_due = lambda s: bool(s["result"] and s["result"]["crown"] and cfg["auto_crown"])  # noqa: E731
        if state["status"] == "closed":
            done = _has_event(root, epoch_id, "closed") and \
                (not crown_due(state) or _has_event(root, epoch_id, "crown_cmd_ran"))
            if done:
                out(f"epoch {epoch_id} already closed")
                return 0
            if not args.apply:
                out(f"epoch {epoch_id} closed; a close step is unfinished (re-run with --apply)")
                return 0
            out(f"epoch {epoch_id}: finishing an interrupted close")
            plan = finish_closed(root, state)
            private = bool(state["draw"].get("seed_private"))
        elif state["status"] not in st.ACTIVE:
            out(f"refusing: epoch {epoch_id} is {state['status']}")
            return 1
        else:
            ok, detail = readiness(root, state)
            if args.when_ready and not ok:
                out(f"not ready: {detail}")
                return 0
            try:
                result, problems, bank = evaluate(cfg, state, hooks, out)
            except EligibilityError as exc:
                out(json.dumps({"epoch": epoch_id, "problems": [f"eligibility: {exc}"]}, indent=2))
                return 1
            if problems:
                out(json.dumps({"epoch": epoch_id, "problems": problems}, indent=2))
                return 1
            out(json.dumps(crown_plan(dict(state, result=result)), indent=2, default=str))
            if not args.apply:
                out("dry-run: nothing written")
                return 0
            if not claim_close(root, epoch_id):
                out(f"epoch {epoch_id}: close was claimed earlier and did not finish; completing it")
            state, plan, private = finalize(root, state, result, bank, hooks, cfg)
            out(f"epoch {epoch_id} closed; crown plan written; seed {'kept private' if private else 'revealed'}")
        if crown_due(state) and not _has_event(root, epoch_id, "crown_cmd_ran"):
            run_crown = cfgmod.fill(cfg["crown_cmd"], seat=plan["seat"], epoch=epoch_id)
            st.event(root, epoch_id, "crown_cmd_ran", seat=plan["seat"])  # written first: at most once, even on a crash
    if not state["result"]["crown"] and not cfg["auto_next"] and next_epoch_ready(cfg, hooks, epoch_id):
        (root / "EPOCH_NEXT_READY").write_text(f"{hooks.now()}\n")
        out("next epoch is ready to open: EPOCH_NEXT_READY written (nodes are kept for a short window)")
    elif not cfg["auto_next"]:
        out("next epoch is not ready (crown pending, or no cohort): nodes are released by teardown once idle")
    if run_crown is not None:
        rc = hooks.run(run_crown).returncode
        st.event(root, epoch_id, "crown_cmd_exit", rc=rc)
        out(f"crown_cmd exit {rc}")
        if rc != 0:
            return 1
    if cfg["auto_next"]:
        next_args = ["--config", args.config] + (["--root", args.root] if args.root else [])
        next_args += ["--apply", "--i-have-owner-decision"] if args.apply else ["--dry-run"]
        return open_epoch.main(next_args, hooks, out)
    return 0


def main(argv=None, hooks: open_epoch.Hooks | None = None, out=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--when-ready", action="store_true",
                        help="if any seat is pending (or, concurrent, the refs are not validated) print 'not ready' and exit 0")
    args = parser.parse_args(argv)
    hooks = hooks or open_epoch.Hooks()
    cfg = cfgmod.load(args.config, {"paths": {"liquid_root": args.root}} if args.root else None)
    root = cfgmod.root(cfg)
    latest = st.latest(root)
    if latest is not None and latest["config"].get("concurrent"):
        return close_concurrent(cfg, args, hooks, out)
    state = st.active(root)
    if state is not None and args.when_ready:
        ok, detail = readiness(root, state)
        if not ok:
            out(f"not ready: {detail}")
            return 0
    if state is None:
        out("refusing: no open/running/scoring epoch")
        return 1
    try:
        result, problems, bank = evaluate(cfg, state, hooks, out)
    except EligibilityError as exc:
        out(json.dumps({"epoch": state["epoch_id"], "problems": [f"eligibility: {exc}"]}, indent=2))
        return 1
    if problems:
        out(json.dumps({"epoch": state["epoch_id"], "problems": problems}, indent=2))
        return 1
    preview = dict(state, result={k: v for k, v in result.items()})
    out(json.dumps(crown_plan(preview), indent=2, default=str))
    if not args.apply:
        out("dry-run: nothing written")
        return 0
    with st.lock(root):
        state, plan, private = finalize(root, st.load(root, state["epoch_id"]), result, bank, hooks, cfg)
    out(f"epoch {state['epoch_id']} closed; crown plan written; seed {'kept private' if private else 'revealed'}")
    # Teardown (box nodeteardown via epoch/hold_status.py) holds nodes only while batches are unfinished or EPOCH_NEXT_READY is fresh.
    if not result["crown"] and not cfg["auto_next"] and next_epoch_ready(cfg, hooks, state["epoch_id"]):
        (root / "EPOCH_NEXT_READY").write_text(f"{hooks.now()}\n")
        out("next epoch is ready to open: EPOCH_NEXT_READY written (nodes are kept for a short window)")
    elif not cfg["auto_next"]:
        out("next epoch is not ready (crown pending, or no cohort/bank): nodes are released by teardown once idle")
    if result["crown"] and cfg["auto_crown"]:
        argv = cfgmod.fill(cfg["crown_cmd"], seat=plan["seat"], epoch=state["epoch_id"])
        rc = hooks.run(argv).returncode
        out(f"crown_cmd exit {rc}")
        if rc != 0:
            return 1
    if cfg["auto_next"]:
        next_args = ["--config", args.config] + (["--root", args.root] if args.root else [])
        next_args += ["--apply", "--i-have-owner-decision"] if args.apply else ["--dry-run"]
        return open_epoch.main(next_args, hooks, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
