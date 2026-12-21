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
import sys

from . import config as cfgmod
from . import open_epoch
from . import score
from . import state as st
from . import trust_payout
from .dispatch_gate import read_record
from .cohort import base_seat
from .util import append_jsonl, atomic_write_json, read_json, read_jsonl


class EligibilityError(RuntimeError):
    """The eligibility command failed to run to a verdict (exit code other than 0/1): the close must not guess."""


def next_epoch_ready(cfg: dict, hooks: open_epoch.Hooks, epoch_id: int) -> bool:
    """True when epoch N+1 could open right now: no crown pending, restart checks pass, a cohort and a bank exist."""
    # A fresh draw has no bank until one is built for it, so only a pre-drawn seed (epoch/state seed file) can be ready.
    if not st.seed_path(cfgmod.root(cfg), epoch_id + 1).exists():
        return False
    try:
        plan = open_epoch.plan(cfg, hooks)
    except Exception:  # noqa: BLE001 - readiness is advisory
        return False
    return not plan.get("problems") and bool(plan.get("cohort"))


def _outcomes(record: dict) -> list[str]:
    value = record.get("challenger_outcomes") or []
    return [value] if isinstance(value, str) else list(value)


def evaluate(cfg: dict, state: dict, hooks: open_epoch.Hooks, out=print) -> tuple[dict | None, list[str], dict]:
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
    if not bank.get("ready"):
        bank = open_epoch.find_bank(cfg, state["draw"]["digest"], state["head_version_id"][:8])
        if not bank["ready"]:
            problems.append("king bank not ready")
    if problems:
        return None, problems, bank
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


def carry_and_ledger(root, state: dict) -> dict:
    """Infra -> carry once (carry_count+1), second infra -> infra_final; interrupted -> carry.

    Ledger: done/invalid consume their credit; carried credits stay bound; infra_final releases it.
    """
    state = copy.deepcopy(state)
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
        if item["status"] in ("done", "invalid"):
            log("credit_consumed", item)
        elif item["status"] == "infra" and item.get("carry_count", 0) >= 1:
            item["status"] = "infra_final"
            log("credit_released", item, reason="infra_final")
        elif item["status"] in ("infra", "interrupted"):
            infra = item["status"] == "infra"
            carry.append({k: item[k] for k in ("uid", "hotkey", "coldkey", "batch_sha256", "credit",
                                               "credited_rollouts", "confirm_ts", "swapped_from", "seats_run")}
                         | {"source": "carry_infra" if infra else "carry_interrupted",
                            "carry_count": item.get("carry_count", 0) + (1 if infra else 0)})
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


def main(argv=None, hooks: open_epoch.Hooks | None = None, out=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    hooks = hooks or open_epoch.Hooks()
    cfg = cfgmod.load(args.config, {"paths": {"liquid_root": args.root}} if args.root else None)
    root = cfgmod.root(cfg)
    state = st.active(root)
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
        state = st.load(root, state["epoch_id"])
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
        tp_cfg_raw = cfg.get("trust_payout") or {}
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
        plan = crown_plan(state)
        atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.crown-plan.json", plan)
        st.event(root, state["epoch_id"], "closed", crown=result["crown"], winner=plan["seat"])
        (root / "EPOCH_OPEN").unlink(missing_ok=True)
        # Between epochs nothing dispatches (refill/dispatch.sh honour EPOCH_PAUSED); the open step removes it again.
        (root / "EPOCH_PAUSED").write_text(f"epoch {state['epoch_id']} closed {state['closed_at']}\n")
        (root / "EPOCH_NEXT_READY").unlink(missing_ok=True)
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
