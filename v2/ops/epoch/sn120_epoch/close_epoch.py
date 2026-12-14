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
from .dispatch_gate import read_record
from .cohort import base_seat
from .util import append_jsonl, atomic_write_json, read_json, read_jsonl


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
        entries.append({**item, "outcomes": _outcomes(record),
                        "eligible": item["seat"] not in disq
                        and base_seat(item["uid"], item["hotkey"], item["batch_sha256"]) not in disq_bases})

    def hook(row: dict) -> bool:
        argv = cfgmod.fill(cfg["eligibility_cmd"], seat=row["seat"], epoch=state["epoch_id"])
        if not argv:
            return True
        ok = hooks.run(argv).returncode == 0
        out(f"eligibility {row['seat']}: {'pass' if ok else 'FAIL'}")
        return ok

    cfg_frozen = state["config"]
    result = score.decide(entries, weights, king, rule=cfg_frozen["crown_bar"], fwer=cfg_frozen["fwer"], eligible=hook)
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
    return {"epoch": state["epoch_id"], "crown": result["crown"], "reason": result["reason"],
            "head_version_id": state["head_version_id"], "seat": winner.get("seat"), "uid": winner.get("uid"),
            "hotkey": winner.get("hotkey"), "score": winner.get("score"), "king_score": result["king_score"],
            "delta": winner.get("delta"), "z": winner.get("z"), "bar": result["bar"]}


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
    result, problems, bank = evaluate(cfg, state, hooks, out)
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
        state["draw"]["seed"] = seed
        state = st.transition(state, "closed", hooks.now())
        atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.seed-reveal.json",
                          {"epoch": state["epoch_id"], "seed": seed, "seed_commit": state["draw"]["seed_commit"],
                           "revealed_at": state["closed_at"]})
        st.save(root, state)
        plan = crown_plan(state)
        atomic_write_json(st.epochs_dir(root) / f"epoch-{state['epoch_id']:04d}.crown-plan.json", plan)
        st.event(root, state["epoch_id"], "closed", crown=result["crown"], winner=plan["seat"])
        (root / "EPOCH_OPEN").unlink(missing_ok=True)
    out(f"epoch {state['epoch_id']} closed; crown plan written")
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
