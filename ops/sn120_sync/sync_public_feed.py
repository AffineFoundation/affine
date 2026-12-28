#!/usr/bin/env python3
"""Publish the public SN120 synchronous-round feed, including the submission history.

Reads the sync eval server state DB (read-only) and writes sync-rounds.json
into the public telemetry directory.

Privacy rules:
- Only finished rounds are published in rounds. The round in progress appears only as
  aggregate current_round progress (counts, no candidate identities). Queued submissions are never listed.
- A candidate that was not scored is listed without hotkey, UID, model id or failure reason.
- No paths, hosts, batch contents or grader rule strings are published.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

DONE = {"done", "finished", "scored", "complete", "completed", "published"}
RULES = {
    "design": "synchronous-rounds",
    "candidates_per_round": 7,
    "paired_tasks_per_round": 2000,
    "samples_per_task": 1,
    "half_life_hours": 6.0,
    "drought_half_lives": 5.0,
    "scoring_rule": "rarity_1_over_k_mean",
    "effective_from_round": "sync_0000",
    "rarity": "r_j = sum over valid tasks t of s_j[t] / k_t, where k_t = number of models (king + challengers) passing t",
    "credit": "within-round mean baseline: raw_i = max(0, pass_i - mean_pass) * max(0, (r_i - mean_r) / M), normalized c_i = raw_i / sum(raw) to sum to 1.0 per round (solo challenger falls back to king baseline)",
    "promotion": "crown the challenger with the highest delta_i > 0 (tie-break: higher r_i - r_king, then earlier commit); no z / SE gate",
}


def _iso(ts):
    if ts is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(ts)))


def build(db_path: Path, limit: int = 500) -> dict:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rounds = con.execute(
        "SELECT round_id, head_version_id, status, started_at, finished_at, report_json "
        "FROM rounds ORDER BY started_at DESC"
    ).fetchall()
    history: list[dict] = []
    summaries: list[dict] = []
    latest_weights = None
    for rnd in rounds:
        if str(rnd["status"]).lower() not in DONE or not rnd["report_json"]:
            continue
        report = json.loads(rnd["report_json"])
        scoring = report.get("scoring") or {}
        timings = report.get("timings") or {}
        rid = rnd["round_id"]
        if latest_weights is None:
            latest_weights = report.get("weights")
        duration = None
        if rnd["started_at"] is not None and rnd["finished_at"] is not None:
            duration = round(float(rnd["finished_at"]) - float(rnd["started_at"]), 1)
        eval_s = timings.get("eval_s")
        models = list(scoring.get("models") or [])
        king = scoring.get("king") or {}
        winner = scoring.get("winner") if isinstance(scoring.get("winner"), dict) else None
        winner_id = winner.get("model_id") if winner else None
        promoted = bool(scoring.get("promoted"))
        summaries.append({
            "round": rid,
            "started_at": _iso(rnd["started_at"]),
            "finished_at": _iso(rnd["finished_at"]),
            "duration_s": duration,
            "eval_s": eval_s,
            "paired_tasks": scoring.get("n_paired_tasks") or king.get("n_tasks"),
            "king_pass_rate": scoring.get("king_pass_rate"),
            "winner_uid": winner.get("uid") if winner else None,
            "winner_hotkey": winner.get("hotkey") if winner else None,
            "credit": scoring.get("credit"),
            "scoring_rule": scoring.get("scoring_rule", "legacy_winner_z_gate"),
            "n_valid_tasks": scoring.get("n_valid_tasks"),
            "king_rarity_score": scoring.get("king_rarity_score"),
            "promoted": promoted,
            "head_before": rnd["head_version_id"],
            "entropy_block": report.get("entropy_block"),
            "entropy_block_hash": report.get("entropy_block_hash"),
            "head_after": ((report.get("promotion") or {}).get("new_head_version_id") or rnd["head_version_id"]),
            "promotion_mode": (report.get("promotion") or {}).get("mode"),
            "warm_reused_gpus": (report.get("serving") or {}).get("warm_reused_gpus"),
        })
        entries = [(king.get("model_id") or "null", king)] + [(m.get("model_id"), m) for m in models]
        train_by_model = {
            str(c["model_id"]): c["train_wall_s"]
            for c in con.execute("SELECT model_id, train_wall_s FROM candidates WHERE round_id=?", (rid,))
        }
        king_rate = scoring.get("king_pass_rate")
        if king_rate is None:
            king_rate = king.get("pass_rate")
        round_train_s = timings.get("train_s")
        scored_ids = {mid for mid, _ in entries}
        for mid, m in entries:
            counts = {"P": 0, "F": 0, "C": 0, "E": 0}
            for code, n in con.execute(
                "SELECT code, COUNT(*) FROM rollouts WHERE round_id=? AND model_id=? GROUP BY code",
                (rid, mid),
            ):
                counts[str(code)] = int(n)
            is_king = mid in ("king", "null") or mid == king.get("model_id")
            is_winner = (not is_king) and mid == winner_id
            if is_king:
                outcome = "king"
            elif is_winner and promoted:
                outcome = "winner_promoted"
            elif is_winner:
                outcome = "top_no_credit"
            else:
                outcome = "no_credit"
            history.append({
                "round": rid,
                "finished_at": _iso(rnd["finished_at"]),
                "uid": None if is_king else m.get("uid"),
                "hotkey": "king" if is_king else m.get("hotkey"),
                "role": "king" if is_king else "challenger",
                "eval_duration_s": round(float(eval_s), 1) if eval_s is not None else duration,
                "round_duration_s": duration,
                "train_duration_s": None if is_king or train_by_model.get(str(mid)) is None else round(float(train_by_model[str(mid)]), 1),
                "round_train_s": round(float(round_train_s), 1) if round_train_s is not None else None,
                "king_pass_rate": king_rate,
                "samples": sum(counts.values()),
                "tasks": m.get("n_tasks"),
                "right": counts["P"],
                "wrong": counts["F"],
                "capped": counts["C"],
                "errors": counts["E"],
                "pass_rate": m.get("pass_rate"),
                "delta": None if is_king else m.get("delta"),
                "se": None if is_king else m.get("se"),
                "credit": 0.0 if is_king else m.get("credit", 0.0),
            "rarity_score": m.get("rarity_score"),
            "king_rarity_score": m.get("king_rarity_score", scoring.get("king_rarity_score")),
            "rarity_diff": None if is_king else m.get("rarity_diff"),
                "winner": is_winner,
                "outcome": outcome,
                "status": "evaluated",
            })
        for c in con.execute("SELECT model_id, status, train_wall_s FROM candidates WHERE round_id=?", (rid,)):
            if c["model_id"] not in scored_ids:
                history.append({
                    "round": rid,
                    "finished_at": _iso(rnd["finished_at"]),
                    "uid": None,
                    "hotkey": None,
                    "role": "challenger",
                    "train_duration_s": round(float(c["train_wall_s"]), 1) if c["train_wall_s"] is not None else None,
                    "round_train_s": round(float(round_train_s), 1) if round_train_s is not None else None,
                    "status": "not_evaluated",
                    "outcome": "not_evaluated",
                })
        if len(history) >= limit:
            break
    current = _current_round(con, rounds)
    con.close()
    return {
        "schema": "sn120-sync-rounds-v1",
        "generated_at": _iso(time.time()),
        "rules": RULES,
        "rounds": summaries,
        "submission_history": history[:limit],
        "weights": latest_weights,
        "current_round": current,
    }


def _current_round(con: sqlite3.Connection, rounds) -> dict | None:
    """Aggregate progress of the round in progress (no candidate identities)."""
    live = [r for r in rounds if str(r["status"]).lower() not in DONE]
    if not live:
        return None
    rnd = max(live, key=lambda r: float(r["started_at"] or 0))
    rid = rnd["round_id"]
    try:
        cfg = json.loads(con.execute("SELECT config_json FROM rounds WHERE round_id=?", (rid,)).fetchone()[0] or "{}")
    except Exception:  # noqa: BLE001
        cfg = {}
    n_tasks = int(cfg.get("n_tasks") or RULES["paired_tasks_per_round"])
    samples = int(cfg.get("samples_per_task") or RULES["samples_per_task"])
    cands = con.execute("SELECT status, COUNT(*) FROM candidates WHERE round_id=? GROUP BY status", (rid,)).fetchall()
    by_status = {str(s): int(n) for s, n in cands}
    total = sum(by_status.values())
    trained = by_status.get("trained", 0)
    status = str(rnd["status"])
    # Once training is over only trained candidates (plus the king) are evaluated.
    if status.lower() in {"evaluating", "scoring"}:
        models = trained + 1
    else:
        models = total + 1
    done = int(con.execute("SELECT COUNT(*) FROM rollouts WHERE round_id=?", (rid,)).fetchone()[0])
    return {
        "round_id": rid,
        "status": status,
        "started_at": _iso(rnd["started_at"]),
        "candidates_total": total,
        "candidates_trained": trained,
        "rollouts_done": done,
        "rollouts_expected": models * n_tasks * samples,
    }


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".sync-rounds.")
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, separators=(",", ":"), allow_nan=False)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args()
    data = build(a.db, a.limit)
    write_atomic(a.out, data)
    print(json.dumps({"rounds": len(data["rounds"]), "history": len(data["submission_history"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
