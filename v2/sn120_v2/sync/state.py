"""SQLite persistence for the shadow synchronous eval server.

Persists rounds, candidates, completed rollouts, credits, and head lineage so
that a process restart resumes cleanly without re-running completed rollouts or
losing decayed credit history.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from .intake import Candidate
from .scoring import CreditEntry

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rounds (
    round_id TEXT PRIMARY KEY,
    head_version_id TEXT NOT NULL,
    round_seed TEXT NOT NULL,
    entropy TEXT NOT NULL,
    layout TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    config_json TEXT NOT NULL,
    draw_json TEXT,
    report_json TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    round_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    hotkey TEXT NOT NULL,
    uid INTEGER NOT NULL,
    commit_time REAL NOT NULL,
    batch_sha256 TEXT NOT NULL,
    job_dir TEXT NOT NULL,
    status TEXT NOT NULL,
    adapter_path TEXT,
    train_wall_s REAL,
    gpu_id INTEGER,
    error TEXT,
    PRIMARY KEY (round_id, model_id)
);

CREATE TABLE IF NOT EXISTS rollouts (
    round_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    task_idx INTEGER NOT NULL,
    sample_idx INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    code TEXT NOT NULL,
    reward REAL NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_s REAL NOT NULL,
    gpu_id INTEGER NOT NULL,
    cap_hit INTEGER NOT NULL DEFAULT 0,
    rule TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (round_id, model_id, task_idx, sample_idx)
);

CREATE TABLE IF NOT EXISTS credits (
    round_id TEXT PRIMARY KEY,
    hotkey TEXT NOT NULL,
    uid INTEGER NOT NULL,
    credit REAL NOT NULL,
    awarded_at REAL NOT NULL,
    promoted INTEGER NOT NULL,
    new_head_version_id TEXT
);

CREATE TABLE IF NOT EXISTS credit_shares (
    round_id TEXT NOT NULL,
    hotkey TEXT NOT NULL,
    uid INTEGER NOT NULL,
    credit REAL NOT NULL,
    awarded_at REAL NOT NULL,
    promoted INTEGER NOT NULL,
    new_head_version_id TEXT,
    PRIMARY KEY (round_id, hotkey)
);

CREATE TABLE IF NOT EXISTS heads (
    head_version_id TEXT PRIMARY KEY,
    parent_head_version_id TEXT,
    base_hash TEXT NOT NULL,
    fp32_master_digest TEXT NOT NULL,
    adapter_path TEXT,
    round_id TEXT,
    created_at REAL NOT NULL,
    metadata_json TEXT
);
"""


class SyncStateStore:
    """Thread-safe SQLite store for synchronous eval rounds and resume state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- Heads ----

    def ensure_head(
        self,
        *,
        head_version_id: str,
        base_hash: str,
        fp32_master_digest: str,
        parent_head_version_id: str | None = None,
        adapter_path: str | None = None,
        round_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO heads (
                    head_version_id, parent_head_version_id, base_hash,
                    fp32_master_digest, adapter_path, round_id, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    head_version_id,
                    parent_head_version_id,
                    base_hash,
                    fp32_master_digest,
                    adapter_path,
                    round_id,
                    time.time(),
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

    def latest_head(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM heads ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row is not None else None

    def get_head(self, head_version_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM heads WHERE head_version_id = ?", (head_version_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    # ---- Rounds ----

    def upsert_round(
        self,
        *,
        round_id: str,
        head_version_id: str,
        round_seed: str,
        entropy: str,
        layout: str,
        status: str,
        config: dict[str, Any],
        started_at: float | None = None,
        draw: dict[str, Any] | None = None,
    ) -> None:
        now = time.time() if started_at is None else started_at
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO rounds (
                    round_id, head_version_id, round_seed, entropy, layout,
                    status, started_at, config_json, draw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(round_id) DO UPDATE SET
                    status=excluded.status,
                    draw_json=COALESCE(excluded.draw_json, rounds.draw_json)
                """,
                (
                    round_id,
                    head_version_id,
                    round_seed,
                    entropy,
                    layout,
                    status,
                    now,
                    json.dumps(config, sort_keys=True),
                    json.dumps(draw, sort_keys=True) if draw is not None else None,
                ),
            )
            self._conn.commit()

    def set_round_status(
        self,
        round_id: str,
        status: str,
        *,
        finished_at: float | None = None,
        report: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE rounds
                SET status = ?,
                    finished_at = COALESCE(?, finished_at),
                    report_json = COALESCE(?, report_json)
                WHERE round_id = ?
                """,
                (
                    status,
                    finished_at,
                    json.dumps(report, sort_keys=True) if report is not None else None,
                    round_id,
                ),
            )
            self._conn.commit()

    def get_round(self, round_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rounds WHERE round_id = ?", (round_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_rounds(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT round_id, head_version_id, layout, status, started_at, finished_at "
                "FROM rounds ORDER BY started_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Candidates ----

    def save_candidates(self, round_id: str, candidates: Sequence[Candidate]) -> None:
        with self._lock:
            for c in candidates:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO candidates (
                        round_id, model_id, hotkey, uid, commit_time,
                        batch_sha256, job_dir, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                    """,
                    (
                        round_id,
                        c.model_id,
                        c.hotkey,
                        c.uid,
                        c.commit_time,
                        c.batch_sha256,
                        str(c.job_dir),
                    ),
                )
            self._conn.commit()

    def update_candidate_train(
        self,
        round_id: str,
        model_id: str,
        *,
        status: str,
        adapter_path: str | None = None,
        train_wall_s: float | None = None,
        gpu_id: int | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE candidates
                SET status = ?, adapter_path = ?, train_wall_s = ?, gpu_id = ?, error = ?
                WHERE round_id = ? AND model_id = ?
                """,
                (status, adapter_path, train_wall_s, gpu_id, error, round_id, model_id),
            )
            self._conn.commit()

    def get_candidates(self, round_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM candidates WHERE round_id = ? ORDER BY commit_time ASC, hotkey ASC",
                (round_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Rollouts (for restart resume) ----

    def save_rollout(
        self,
        *,
        round_id: str,
        model_id: str,
        task_idx: int,
        sample_idx: int,
        task_id: str,
        code: str,
        reward: float,
        completion_tokens: int,
        latency_s: float,
        gpu_id: int,
        cap_hit: bool = False,
        rule: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO rollouts (
                    round_id, model_id, task_idx, sample_idx, task_id,
                    code, reward, completion_tokens, latency_s, gpu_id, cap_hit, rule
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    round_id,
                    model_id,
                    task_idx,
                    sample_idx,
                    task_id,
                    code,
                    reward,
                    completion_tokens,
                    latency_s,
                    gpu_id,
                    1 if cap_hit else 0,
                    rule,
                ),
            )
            self._conn.commit()

    def save_rollouts_batch(self, rows: Sequence[tuple[Any, ...]]) -> None:
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO rollouts (
                    round_id, model_id, task_idx, sample_idx, task_id,
                    code, reward, completion_tokens, latency_s, gpu_id, cap_hit, rule
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def load_rollouts(self, round_id: str) -> dict[tuple[str, int, int], dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM rollouts WHERE round_id = ?", (round_id,)
            ).fetchall()
        return {
            (r["model_id"], int(r["task_idx"]), int(r["sample_idx"])): dict(r)
            for r in rows
        }

    def load_task_length_history(self, *, exclude_round_id: str | None = None) -> dict[str, float]:
        """Return historical mean completion_tokens per task_id from prior rounds.

        Used strictly as a non-leaking length predictor for longest-first tail-aware
        scheduling (never touches answers or pass/fail outcomes).
        """
        with self._lock:
            if exclude_round_id:
                rows = self._conn.execute(
                    "SELECT task_id, AVG(completion_tokens) AS avg_tok "
                    "FROM rollouts WHERE round_id != ? AND completion_tokens > 0 "
                    "GROUP BY task_id",
                    (exclude_round_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT task_id, AVG(completion_tokens) AS avg_tok "
                    "FROM rollouts WHERE completion_tokens > 0 "
                    "GROUP BY task_id"
                ).fetchall()
        return {str(r["task_id"]): float(r["avg_tok"]) for r in rows}

    # ---- Credits ----

    def record_credit(
        self,
        *,
        round_id: str,
        hotkey: str,
        uid: int,
        credit: float,
        awarded_at: float,
        promoted: bool,
        new_head_version_id: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO credits (
                    round_id, hotkey, uid, credit, awarded_at, promoted, new_head_version_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    round_id,
                    hotkey,
                    uid,
                    credit,
                    awarded_at,
                    1 if promoted else 0,
                    new_head_version_id,
                ),
            )
            self._conn.commit()

    def record_credit_share(
        self,
        *,
        round_id: str,
        hotkey: str,
        uid: int,
        credit: float,
        awarded_at: float,
        promoted: bool,
        new_head_version_id: str | None = None,
    ) -> None:
        """Record one challenger's rarity credit for a round (multi-earner ledger).

        Stored in ``credit_shares`` (one row per round and hotkey) so the legacy
        one-row-per-round ``credits`` table and its historical rows stay untouched.
        """
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO credit_shares (
                    round_id, hotkey, uid, credit, awarded_at, promoted, new_head_version_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    round_id,
                    hotkey,
                    uid,
                    credit,
                    awarded_at,
                    1 if promoted else 0,
                    new_head_version_id,
                ),
            )
            self._conn.commit()

    def load_credits(self) -> list[CreditEntry]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT round_id, hotkey, uid, credit, awarded_at FROM credits
                UNION ALL
                SELECT round_id, hotkey, uid, credit, awarded_at FROM credit_shares
                ORDER BY awarded_at ASC
                """
            ).fetchall()
        return [
            CreditEntry(
                round_id=r["round_id"],
                hotkey=r["hotkey"],
                uid=int(r["uid"]),
                credit=float(r["credit"]),
                awarded_at=float(r["awarded_at"]),
            )
            for r in rows
        ]
