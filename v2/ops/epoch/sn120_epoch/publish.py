"""Public epoch block for evals.json and the miner-facing llms section.

Privacy: never batch contents, coldkeys, credit ids, IPs/hosts, seeds before
close, block hashes or judge reasoning. Only whitelisted fields are copied.
"""
from __future__ import annotations

if not __package__:  # run as a plain script
    import pathlib as _p, sys as _s
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))
    __package__ = "sn120_epoch"

import argparse
import datetime as dt
import math
import sys
from pathlib import Path

from . import config as cfgmod
from . import state as st
from .util import atomic_write_json, atomic_write_text, read_json


def eta(state: dict, now: float | None = None) -> dict | None:
    cfg = state["config"]
    pending = sum(e["status"] in ("waiting", "running") for e in state["cohort"])
    if state["status"] not in ("open", "running") or not pending:
        return None
    gpus = cfg["capacity"]["target_gpus"]
    minutes = math.ceil(pending / gpus) * cfg.get("seat_minutes", 60)
    now = now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    at = dt.datetime.fromtimestamp(now + minutes * 60, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"pending_batches": pending, "target_gpus": gpus, "estimated_close": at}


def public_block(state: dict, now: float | None = None) -> dict:
    cfg = state["config"]
    closed = state["status"] == "closed"
    result = state.get("result") or {}
    bar = result.get("bar") or {}
    scores = {r["seat"]: r for r in result.get("scores", [])}
    cohort = []
    for e in sorted(state["cohort"], key=lambda e: e["queue_pos"]):
        row = {"queue_pos": e["queue_pos"], "uid": e["uid"], "hotkey": e["hotkey"], "status": e["status"],
               "tasks_done": e.get("tasks_done", 0)}
        if e["status"] == "done":
            row["score"] = scores.get(e["seat"], {}).get("score", e.get("score"))
        cohort.append(row)
    winner = result.get("winner") or {}
    return {
        "epoch_id": state["epoch_id"], "status": state["status"],
        "opened_at": state["opened_at"], "closed_at": state["closed_at"],
        "head8": state["head_version_id"][:8], "king_uid": (state.get("king") or {}).get("uid"),
        "rules": {"crown_bar": cfg["crown_bar"], "fwer": cfg["fwer"] if cfg["crown_bar"] == "bonferroni" else None,
                  "z_needed": bar.get("z_needed"), "n_tasks": cfg["n_tasks"],
                  "participant_cap": cfg["participant_cap"], "tie_break": cfg["tie_break"],
                  "seed_commit": state["draw"]["seed_commit"],
                  "seed_policy": "private (reuses the head's draw)" if state["draw"].get("seed_private", state["draw"].get("source") == "head_refjob")
                  else "revealed at close",
                  "seed": None if state["draw"].get("seed_private", state["draw"].get("source") == "head_refjob") else (state["draw"].get("seed") if closed else None)},
        "cohort": cohort,
        "overflow": len(state.get("overflow") or []),
        "result": None if not closed else {
            "winner_uid": winner.get("uid"), "winner_hotkey": winner.get("hotkey"), "score": winner.get("score"),
            "king_score": result.get("king_score"), "delta": winner.get("delta"), "z": winner.get("z"),
            "crown": result.get("crown"), "reason": result.get("reason")},
        "eta": eta(state, now),
    }


def rules_markdown(cfg: dict) -> str:
    bar = ("The highest score wins outright; there is no margin over the king."
           if cfg["crown_bar"] == "none" else
           f"The top batch must also beat the king: paired z >= Phi^-1(1 - {cfg['fwer']}/M), "
           "M = number of complete eligible batches in the epoch.")
    cap = "no cap" if cfg["participant_cap"] is None else f"the first {cfg['participant_cap']} in queue order"
    return f"""## Epochs: one crown per completed epoch

- An epoch opens with a snapshot of the eligible queue ({cap}); later arrivals join the next epoch.
- At open the validator fixes the head, one task draw ({cfg["n_tasks"]} tasks) shared by every batch, and each
  batch's credited rollouts. Each epoch's draw seed is committed (sha256) at open. Epochs after the first use their own
  fresh seed and reveal it at close. Epoch 1's seed stays private: it reuses the head's own draw, so its seed is never
  revealed.
- Every batch runs all {cfg['n_tasks']} tasks; there is no early stop.
- Score = draw-weighted pass rate: per task, the share of credited rollouts that pass (length cap and errors
  count as fail), weighted by the draw weight. A batch counts only if every task has an outcome.
- When the whole cohort is finished, the highest-scoring complete eligible batch becomes the head.
  {bar} Exact ties go to the earliest queue position.
- Eligibility is checked before a batch can win: copies of published king completions, eval-task contamination, and a batch
  that is byte-identical (apart from the hotkey) to an earlier-queued batch are ineligible. If a check cannot run, the
  epoch does not close until it can; it never crowns an unchecked batch.
- Infrastructure failure: the batch moves to the next epoch once at no extra charge; a second
  infrastructure failure ends it without a crown and the credit is kept. Invalid batches are removed.
"""


def llms_section(state: dict | None, cfg: dict) -> str:
    text = rules_markdown(cfg)
    if not state:
        return text + "\nNo epoch is open yet.\n"
    block = public_block(state)
    lines = [f"\nCurrent epoch {block['epoch_id']}: {block['status']}, head {block['head8']}, "
             f"{len(block['cohort'])} batches, seed commit {block['rules']['seed_commit']}."]
    if block["result"]:
        r = block["result"]
        lines.append(f"Result: {'crowned uid ' + str(r['winner_uid']) if r['crown'] else 'no crown'} ({r['reason']}).")
    return text + "\n".join(lines) + "\n"


def merge_into_evals(path: Path, block: dict) -> None:
    evals = read_json(path, {}) or {}
    evals["epoch"] = block
    atomic_write_json(path, evals)


def main(argv=None, out=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root")
    parser.add_argument("--evals", help="evals.json to merge the epoch block into")
    parser.add_argument("--write", action="store_true", help="write (default prints)")
    parser.add_argument("--llms-out", help="write the llms section here")
    args = parser.parse_args(argv)
    cfg = cfgmod.load(args.config, {"paths": {"liquid_root": args.root}} if args.root else None)
    state = st.latest(cfgmod.root(cfg))
    state = state if state and state["status"] != "draft" else None
    block = public_block(state) if state else None
    if args.evals and args.write and block:
        merge_into_evals(Path(args.evals), block)
        out(f"merged epoch {block['epoch_id']} into {args.evals}")
    elif block:
        import json
        out(json.dumps(block, indent=2))
    if args.llms_out:
        atomic_write_text(args.llms_out, llms_section(state, cfg))
        out(f"wrote {args.llms_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
