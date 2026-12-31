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
from collections import defaultdict
from typing import NamedTuple
import json
import math
from math import fsum, isfinite
import os
import sqlite3
from statistics import median
import tempfile
import time
from pathlib import Path

DONE = {"done", "finished", "scored", "complete", "completed", "published"}
REPEAT_PAIR_WINDOW = 16
REPEAT_PAIR_HALF_CREDIT_SE = 0.5

RULES = {
    "design": "synchronous-rounds",
    "candidates_per_round": 7,
    "paired_tasks_per_round": 1200,
    "samples_per_task": 1,
    "train_timeout_s": 3600,
    "training_time_limit": "Each submission has 3,600 seconds (60 minutes) for training. A submission that reaches this limit is stopped and marked as timed out; stopping and cleanup can add about 65 seconds.",
    "scoring_rule": "rarity_1_over_k_mean",
    "weights_rule": "repeat_pair",
    "weights_window_rounds": REPEAT_PAIR_WINDOW,
    "half_credit_se": REPEAT_PAIR_HALF_CREDIT_SE,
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
    "weights": (
        "repeat-pair weights over the last 16 completed nonempty eval rounds (including losses, deduped by hotkey): "
        "B = max(0, median paired delta in window); g = max(0, delta - B); "
        "q = (1 - age_in_rounds/16) * g^2 / (g^2 + (0.5 * paired_SE)^2) (0 when g = 0); "
        "each currently registered hotkey earns the max sum of pair minima over disjoint cross-round pairs "
        "(with one batch per round: sort q descending and sum 2nd, 4th, 6th, ...), normalized to 100% of training pool. "
        "Fallback: if no pairs score, distribute by eligible evaluated batch count; if no eligible results, keep previous eligible distribution. "
        "Registrations are rechecked at weight time."
    ),
    "promotion": "crown the challenger with the highest delta_i > 0 (tie-break: higher r_i - r_king, then earlier commit); no z / SE gate",
}


class RepeatResult(NamedTuple):
    key: str
    delta: float
    se: float
    batch_id: str


def _iso(ts):
    if ts is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(ts)))


def _max_weight_matching_pure(positive: list[tuple[float, int]]) -> float:
    """Exact maximum-weight matching on cross-round pairs without networkx."""
    n = len(positive)
    best = 0.0
    used = [False] * n

    def upper_bound(start: int) -> float:
        rem = [positive[k][0] for k in range(start, n) if not used[k]]
        return fsum(rem[1::2])

    def dfs(idx: int, acc: float) -> None:
        nonlocal best
        while idx < n and used[idx]:
            idx += 1
        if idx >= n:
            if acc > best:
                best = acc
            return
        if acc + upper_bound(idx) <= best + 1e-15:
            return
        _vi, ti = positive[idx]
        used[idx] = True
        seen_rounds: set[int] = set()
        for j in range(idx + 1, n):
            if used[j]:
                continue
            vj, tj = positive[j]
            if tj == ti or tj in seen_rounds:
                continue
            seen_rounds.add(tj)
            used[j] = True
            dfs(idx + 1, acc + vj)
            used[j] = False
        used[idx] = False
        dfs(idx + 1, acc)

    dfs(0, 0.0)
    return best


def _confirmed(entries: list[tuple[int, float]]) -> float:
    """Maximum sum of weaker credits across disjoint cross-round pairs."""
    positive = sorted(((float(v), int(t)) for t, v in entries if v > 0), reverse=True)
    if len(positive) < 2:
        return 0.0
    if len({t for _v, t in positive}) == len(positive):
        return fsum(v for v, _t in positive[1::2])
    try:
        import networkx as nx  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return _max_weight_matching_pure(positive)
    graph = nx.Graph()
    for j, (vj, tj) in enumerate(positive):
        for i, (_vi, ti) in enumerate(positive[:j]):
            if ti != tj:
                graph.add_edge(i, j, weight=vj)
    match = nx.max_weight_matching(graph)
    return fsum(graph[i][j]["weight"] for i, j in match)


def _repeat_pair_allocation(
    rounds: list[list[RepeatResult]],
    *,
    registered: set[str] | None = None,
    window: int = REPEAT_PAIR_WINDOW,
    half_credit_se: float = REPEAT_PAIR_HALF_CREDIT_SE,
) -> tuple[dict[str, float], float, str, dict[str, dict]]:
    """Return (weights_by_key, bar, mode, per_key_stats) over the last window nonempty rounds."""
    if not isfinite(half_credit_se) or half_credit_se <= 0:
        raise ValueError("The half-credit scale must be positive")
    if window < 2:
        raise ValueError("Need at least two rounds")
    recent = [r for r in rounds if r][-window:]
    results = [b for rnd in recent for b in rnd]
    if any(
        not b.key
        or not b.batch_id
        or not isfinite(b.delta)
        or not isfinite(b.se)
        or b.se < 0
        for b in results
    ):
        raise ValueError("Invalid result")
    if len({b.batch_id for b in results}) != len(results):
        raise ValueError("Duplicate batch ID")
    if not results:
        return {}, 0.0, "keep_previous", {}
    bar = max(0.0, float(median(b.delta for b in results)))
    by_key: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for age, rnd in enumerate(reversed(recent)):
        for b in rnd:
            if registered is not None and b.key not in registered:
                continue
            gain = max(0.0, b.delta - bar)
            quality = gain**2 / (gain**2 + (half_credit_se * b.se) ** 2) if gain else 0.0
            by_key[b.key].append((age, (1.0 - age / window) * quality))
    if not by_key:
        return {}, bar, "keep_previous", {}
    confirmed_vals = {k: _confirmed(p) for k, p in by_key.items()}
    mode = "confirmed"
    values: dict[str, float] = confirmed_vals
    if not any(values.values()):
        values = {k: float(len(p)) for k, p in by_key.items()}
        mode = "per_batch"
    total = fsum(values.values())
    weights = {k: v / total for k, v in sorted(values.items()) if v > 0}
    stats = {
        k: {
            "batches": len(p),
            "positive_batches": sum(1 for _a, q in p if q > 0),
            "confirmed_score": confirmed_vals[k],
            "weight": weights.get(k, 0.0),
        }
        for k, p in sorted(by_key.items())
    }
    return weights, bar, mode, stats


def _weights_by_uid(weights_by_hotkey: dict[str, float], uid_by_hk: dict[str, int], burn_uid: int = 0) -> dict[str, float]:
    by_uid: dict[int, float] = {}
    for hk, w in weights_by_hotkey.items():
        uid = uid_by_hk.get(hk, burn_uid)
        by_uid[uid] = by_uid.get(uid, 0.0) + w
    return {str(k): v for k, v in sorted(by_uid.items())}


def _build_weights_payload(
    chrono_rounds: list[tuple[str, list[RepeatResult]]],
    uid_by_hk: dict[str, int],
    *,
    now_ts: float,
    head_version_id: str | None = None,
    burn_uid: int = 0,
    window: int = REPEAT_PAIR_WINDOW,
    half_credit_se: float = REPEAT_PAIR_HALF_CREDIT_SE,
) -> dict:
    nonempty = [(rid, r) for rid, r in chrono_rounds if r]
    recent_pairs = nonempty[-window:]
    recent_results = [r for _rid, r in recent_pairs]
    weights_hk, bar, mode, stats = _repeat_pair_allocation(
        recent_results,
        window=window,
        half_credit_se=half_credit_se,
    )
    weights_uid = _weights_by_uid(weights_hk, uid_by_hk, burn_uid=burn_uid)
    for hk, st in stats.items():
        st["uid"] = uid_by_hk.get(hk, burn_uid)
    window_rounds_payload = [
        {
            "round": rid,
            "results": [
                {
                    "key": b.key,
                    "uid": uid_by_hk.get(b.key),
                    "delta": b.delta,
                    "se": b.se,
                    "batch_id": b.batch_id,
                }
                for b in r
            ],
        }
        for rid, r in recent_pairs
    ]
    out = {
        "weights_rule": "repeat_pair",
        "mode": mode,
        "fallback_used": mode != "confirmed",
        "window_rounds_limit": window,
        "half_credit_se": half_credit_se,
        "bar": bar,
        "bar_pp": bar * 100.0,
        "as_of_round": recent_pairs[-1][0] if recent_pairs else None,
        "nonempty_rounds_in_window": len(recent_pairs),
        "batches_in_window": sum(len(r) for r in recent_results),
        "now_ts": now_ts,
        "burn_uid": burn_uid,
        "weights_by_hotkey": weights_hk,
        "weights_by_uid": weights_uid,
        "hotkey_stats": stats,
        "window_rounds": window_rounds_payload,
        "is_burn_fallback": not bool(weights_hk),
        "burn_reason": "" if weights_hk else "no_eligible_results",
    }
    if head_version_id:
        out["head_version_id"] = head_version_id
    return out


def build(db_path: Path, limit: int = 500, now_ts: float | None = None) -> dict:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    # Process completed rounds in strictly chronological order so historical prefixes
    # have zero lookahead, then reverse summaries and submission_history to newest-first.
    rounds_asc = con.execute(
        "SELECT round_id, head_version_id, status, started_at, finished_at, report_json "
        "FROM rounds ORDER BY started_at ASC"
    ).fetchall()

    chrono_rounds: list[tuple[str, list[RepeatResult]]] = []
    uid_by_hk: dict[str, int] = {}
    seen_batch_ids: set[str] = set()
    summaries_asc: list[dict] = []
    history_by_round_asc: list[list[dict]] = []
    latest_head: str | None = None
    done_rounds = 0

    for rnd in rounds_asc:
        if str(rnd["status"]).lower() not in DONE or not rnd["report_json"]:
            continue
        done_rounds += 1
        report = json.loads(rnd["report_json"])
        scoring = report.get("scoring") or {}
        timings = report.get("timings") or {}
        rid = str(rnd["round_id"])
        head_after = (report.get("promotion") or {}).get("new_head_version_id") or rnd["head_version_id"]
        if head_after:
            latest_head = str(head_after)
        models = list(scoring.get("models") or [])
        king = scoring.get("king") or {}
        king_mid = king.get("model_id")

        round_results: list[RepeatResult] = []
        for idx, m in enumerate(models):
            mid = m.get("model_id")
            if mid in ("king", "null") or (king_mid is not None and mid == king_mid):
                continue
            hk = m.get("hotkey")
            uid = m.get("uid")
            if not hk or hk == "king":
                continue
            hk_str = str(hk)
            if isinstance(uid, int) and uid >= 0:
                uid_by_hk[hk_str] = int(uid)
            delta = m.get("delta")
            se = m.get("se")
            if delta is None or se is None:
                continue
            delta_f = float(delta)
            se_f = float(se)
            if not isfinite(delta_f) or not isfinite(se_f) or se_f < 0:
                continue
            batch_id = f"{rid}:{mid if mid is not None else idx}"
            if batch_id in seen_batch_ids:
                continue
            seen_batch_ids.add(batch_id)
            round_results.append(RepeatResult(key=hk_str, delta=delta_f, se=se_f, batch_id=batch_id))

        chrono_rounds.append((rid, round_results))

        # Historical-prefix replay at this round's cutoff (strictly no lookahead).
        prefix_weights_hk, prefix_bar, prefix_mode, _prefix_stats = _repeat_pair_allocation(
            [r for _id, r in chrono_rounds],
            window=REPEAT_PAIR_WINDOW,
            half_credit_se=REPEAT_PAIR_HALF_CREDIT_SE,
        )
        prefix_weights_uid = _weights_by_uid(prefix_weights_hk, uid_by_hk)

        duration = None
        if rnd["started_at"] is not None and rnd["finished_at"] is not None:
            duration = round(float(rnd["finished_at"]) - float(rnd["started_at"]), 1)
        eval_s = timings.get("eval_s")
        winner = scoring.get("winner") if isinstance(scoring.get("winner"), dict) else None
        winner_id = winner.get("model_id") if winner else None
        promoted = bool(scoring.get("promoted"))
        summaries_asc.append({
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
            "weights_rule": "repeat_pair",
            "weights_mode": prefix_mode,
            "weights_bar": prefix_bar,
            "weights_by_hotkey": prefix_weights_hk,
            "weights_by_uid": prefix_weights_uid,
            "paid_hotkeys": len(prefix_weights_hk),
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

        round_history: list[dict] = []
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
            hk_val = "king" if is_king else m.get("hotkey")
            round_history.append({
                "round": rid,
                "finished_at": _iso(rnd["finished_at"]),
                "uid": None if is_king else m.get("uid"),
                "hotkey": hk_val,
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
                "bar": None if is_king else prefix_bar,
                "projected_weight": None if is_king or not hk_val else prefix_weights_hk.get(str(hk_val), 0.0),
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
                round_history.append({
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
        history_by_round_asc.append(round_history)

    current = _current_round(con, rounds_asc)
    con.close()

    # Reverse to newest-round-first for public feed consumers.
    summaries = list(reversed(summaries_asc))
    history: list[dict] = []
    for rows in reversed(history_by_round_asc):
        history.extend(rows)
        if len(history) >= limit:
            break

    ts_now = time.time() if now_ts is None else float(now_ts)
    weights = (
        _build_weights_payload(
            chrono_rounds,
            uid_by_hk,
            now_ts=ts_now,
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
