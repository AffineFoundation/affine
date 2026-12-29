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
import math
import os
import sqlite3
import tempfile
import time
from pathlib import Path

DONE = {"done", "finished", "scored", "complete", "completed", "published"}
RULES = {
    "design": "synchronous-rounds",
    "candidates_per_round": 7,
    "paired_tasks_per_round": 1200,
    "samples_per_task": 1,
    "half_life_hours": 6.0,
    "drought_half_lives": 5.0,
    "scoring_rule": "rarity_1_over_k_mean",
    "weights_rule": "pooled_z_minus1_sq",
    "z_margin": 1.0,
    "effective_from_round": "sync_0000",
    "draw": {
        "rule": "mostly_active_with_easy_regression",
        "active_frac": 0.95,
        "regression_easy_frac": 0.05,
        "paired_tasks_per_round": 1200,
        "primary_tasks": 1140,
        "regression_easy_tasks": 60,
        "effective_from_round": "sync_0020",
    },
    "rarity": "r_j = sum over valid tasks t of s_j[t] / k_t, where k_t = number of models (king + challengers) passing t",
    "credit": "within-round mean baseline: raw_i = max(0, pass_i - mean_pass) * max(0, (r_i - mean_r) / M), normalized c_i = raw_i / sum(raw) to sum to 1.0 per round (solo challenger falls back to king baseline)",
    "weights": "precision-weighted pooled paired delta across recent rounds (6h half-life, 5 half-lives cutoff): w_ir = 0.5^(age_h/6) / se_ir^2, mu_i = sum(w d)/sum(w), se_i = 1/sqrt(sum w), z_i = mu_i / se_i; weight proportional to max(0, z_i - 1)^2 (falls back to 6h rarity credit ledger if no hotkey has z_i > 1)",
    "promotion": "crown the challenger with the highest delta_i > 0 (tie-break: higher r_i - r_king, then earlier commit); no z / SE gate",
}


def _iso(ts):
    if ts is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(ts)))


def _compute_pooled_z2_weights(
    delta_rows: list[tuple[str, int, float, float, float]],
    credit_rows: list[tuple[str, int, float, float]],
    *,
    now_ts: float,
    half_life_hours: float = 6.0,
    drought_half_lives: float = 5.0,
    burn_credit_floor: float = 1e-9,
    burn_uid: int = 0,
    head_version_id: str | None = None,
    z_margin: float = 1.0,
) -> dict:
    """Compute pooled max(0, z - z_margin)^2 miner weights with 6h rarity-credit ledger fallback."""
    max_age_hours = drought_half_lives * half_life_hours
    if abs(z_margin - 1.0) < 1e-12:
        rule_name = "pooled_z_minus1_sq"
    elif z_margin == 0.0:
        rule_name = "pooled_z2"
    else:
        rule_name = f"pooled_z_minus{z_margin:g}_sq"

    decayed_scores: dict[str, float] = {}
    ledger_uid: dict[str, int] = {}
    ledger_uid_ts: dict[str, float] = {}
    positive_credits = 0
    active_credits = 0
    expired_credits = 0
    for hk, uid, credit, awarded_at in credit_rows:
        if not hk or hk == "king" or credit is None or not math.isfinite(credit) or credit <= 0.0:
            continue
        positive_credits += 1
        dt_h = max(0.0, (now_ts - float(awarded_at)) / 3600.0)
        if dt_h > max_age_hours:
            expired_credits += 1
            continue
        active_credits += 1
        decayed = float(credit) * (2.0 ** (-dt_h / half_life_hours))
        decayed_scores[hk] = decayed_scores.get(hk, 0.0) + decayed
        if isinstance(uid, int) and uid >= 0 and (hk not in ledger_uid_ts or float(awarded_at) >= ledger_uid_ts[hk]):
            ledger_uid_ts[hk] = float(awarded_at)
            ledger_uid[hk] = uid

    total_decayed = sum(decayed_scores.values())
    if total_decayed <= burn_credit_floor:
        if positive_credits == 0:
            burn_reason = "no_credits"
        elif active_credits == 0 and expired_credits > 0:
            burn_reason = f"drought_cutoff_exceeded_{drought_half_lives:g}_half_lives"
        else:
            burn_reason = f"total_decayed_credit_below_floor_{burn_credit_floor:g}"
        ledger_w_hk: dict[str, float] = {"burn": 1.0}
        ledger_w_uid: dict[int, float] = {burn_uid: 1.0}
        ledger_is_burn = True
    else:
        burn_reason = ""
        ledger_w_hk = {hk: val / total_decayed for hk, val in sorted(decayed_scores.items())}
        ledger_w_uid = {}
        for hk, w in ledger_w_hk.items():
            uid = ledger_uid.get(hk, burn_uid)
            ledger_w_uid[uid] = ledger_w_uid.get(uid, 0.0) + w
        ledger_is_burn = False

    sum_w: dict[str, float] = {}
    sum_wd: dict[str, float] = {}
    rounds_count: dict[str, int] = {}
    pooled_uid: dict[str, int] = dict(ledger_uid)
    pooled_uid_ts: dict[str, float] = {}
    for hk, uid, delta, se, finished_at in delta_rows:
        if not hk or hk == "king":
            continue
        if delta is None or se is None:
            continue
        d_val = float(delta)
        s_val = float(se)
        if not (math.isfinite(d_val) and math.isfinite(s_val)) or s_val <= 0.0:
            continue
        dt_h = max(0.0, (now_ts - float(finished_at)) / 3600.0)
        if dt_h > max_age_hours:
            continue
        w = (2.0 ** (-dt_h / half_life_hours)) / (s_val * s_val)
        sum_w[hk] = sum_w.get(hk, 0.0) + w
        sum_wd[hk] = sum_wd.get(hk, 0.0) + w * d_val
        rounds_count[hk] = rounds_count.get(hk, 0) + 1
        if isinstance(uid, int) and uid >= 0 and (hk not in pooled_uid_ts or float(finished_at) >= pooled_uid_ts[hk]):
            pooled_uid_ts[hk] = float(finished_at)
            pooled_uid[hk] = uid

    raw_by_hk: dict[str, float] = {}
    temp_stats: dict[str, tuple[int, int, float, float, float, float]] = {}
    for hk, sw in sorted(sum_w.items()):
        if sw <= 0.0:
            continue
        mu = sum_wd[hk] / sw
        se = 1.0 / math.sqrt(sw)
        z = mu / se
        raw = max(0.0, z - z_margin) ** 2
        uid = pooled_uid.get(hk, burn_uid)
        temp_stats[hk] = (uid, rounds_count[hk], mu, se, z, raw)
        if raw > 0.0:
            raw_by_hk[hk] = raw

    total_raw = sum(raw_by_hk.values())
    if total_raw > 0.0:
        weights_by_hotkey = {hk: raw / total_raw for hk, raw in sorted(raw_by_hk.items())}
        weights_by_uid: dict[int, float] = {}
        for hk, w in weights_by_hotkey.items():
            uid = pooled_uid.get(hk, burn_uid)
            weights_by_uid[uid] = weights_by_uid.get(uid, 0.0) + w
        fallback_used = False
        is_burn_fallback = False
        final_burn_reason = ""
    else:
        weights_by_hotkey = dict(ledger_w_hk)
        weights_by_uid = dict(ledger_w_uid)
        fallback_used = True
        is_burn_fallback = ledger_is_burn
        final_burn_reason = burn_reason

    pooled_by_hotkey = {
        hk: {
            "uid": uid,
            "rounds": n_rnd,
            "mu": mu,
            "se": se,
            "z": z,
            "raw_weight": raw,
            "weight": weights_by_hotkey.get(hk, 0.0),
        }
        for hk, (uid, n_rnd, mu, se, z, raw) in sorted(temp_stats.items())
    }

    out = {
        "weights_rule": rule_name,
        "z_margin": z_margin,
        "fallback_used": fallback_used,
        "now_ts": now_ts,
        "half_life_hours": half_life_hours,
        "drought_half_lives": drought_half_lives,
        "burn_credit_floor": burn_credit_floor,
        "burn_uid": burn_uid,
        "decayed_scores": dict(sorted(decayed_scores.items())),
        "weights_by_hotkey": weights_by_hotkey,
        "weights_by_uid": {str(k): v for k, v in sorted(weights_by_uid.items())},
        "pooled_by_hotkey": pooled_by_hotkey,
        "ledger_weights_by_hotkey": ledger_w_hk,
        "ledger_weights_by_uid": {str(k): v for k, v in sorted(ledger_w_uid.items())},
        "total_decayed_score": total_decayed,
        "is_burn_fallback": is_burn_fallback,
        "burn_reason": final_burn_reason,
        "active_credits_count": active_credits,
        "expired_credits_count": expired_credits,
    }
    if head_version_id:
        out["head_version_id"] = head_version_id
    return out


def build(db_path: Path, limit: int = 500, now_ts: float | None = None) -> dict:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rounds = con.execute(
        "SELECT round_id, head_version_id, status, started_at, finished_at, report_json "
        "FROM rounds ORDER BY started_at DESC"
    ).fetchall()
    history: list[dict] = []
    summaries: list[dict] = []
    delta_rows: list[tuple[str, int, float, float, float]] = []
    credit_rows: list[tuple[str, int, float, float]] = []
    latest_head: str | None = None
    done_rounds = 0
    for rnd in rounds:
        if str(rnd["status"]).lower() not in DONE or not rnd["report_json"]:
            continue
        done_rounds += 1
        report = json.loads(rnd["report_json"])
        scoring = report.get("scoring") or {}
        timings = report.get("timings") or {}
        rid = rnd["round_id"]
        finished_ts = float(rnd["finished_at"]) if rnd["finished_at"] is not None else float(rnd["started_at"] or 0.0)
        head_after = (report.get("promotion") or {}).get("new_head_version_id") or rnd["head_version_id"]
        if latest_head is None and head_after:
            latest_head = str(head_after)
        models = list(scoring.get("models") or [])
        king = scoring.get("king") or {}
        king_mid = king.get("model_id")
        for m in models:
            mid = m.get("model_id")
            if mid in ("king", "null") or (king_mid is not None and mid == king_mid):
                continue
            hk = m.get("hotkey")
            uid = m.get("uid")
            if not hk or hk == "king":
                continue
            uid_int = int(uid) if isinstance(uid, int) else -1
            if m.get("delta") is not None and m.get("se") is not None:
                delta_rows.append((str(hk), uid_int, float(m["delta"]), float(m["se"]), finished_ts))
            if m.get("credit") is not None and float(m["credit"]) > 0.0:
                credit_rows.append((str(hk), uid_int, float(m["credit"]), finished_ts))

        if len(history) >= limit:
            continue
        duration = None
        if rnd["started_at"] is not None and rnd["finished_at"] is not None:
            duration = round(float(rnd["finished_at"]) - float(rnd["started_at"]), 1)
        eval_s = timings.get("eval_s")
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
            "head_after": head_after,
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
    current = _current_round(con, rounds)
    con.close()
    ts_now = time.time() if now_ts is None else float(now_ts)
    weights = (
        _compute_pooled_z2_weights(
            delta_rows,
            credit_rows,
            now_ts=ts_now,
            half_life_hours=float(RULES["half_life_hours"]),
            drought_half_lives=float(RULES["drought_half_lives"]),
            head_version_id=latest_head,
        )
        if done_rounds > 0
        else None
    )
    return {
        "schema": "sn120-sync-rounds-v1",
        "generated_at": _iso(ts_now),
        "rules": RULES,
        "rounds": summaries,
        "submission_history": history[:limit],
        "weights": weights,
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
