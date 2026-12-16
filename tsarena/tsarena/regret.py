"""Fixed-time regret evaluator and 8xB300 processor-sharing simulator.

Standing goal: minimize expected regret = E[1 - P_gt(best = crowned)] at a fixed
eval time budget T (default T in {10, 20, 30, 45, 60} min, optimized at 30 min)
on 8xB300 GPUs with N LoRAs (N in {8, 16, 32, 64}).

Pure Python stdlib (optional numpy acceleration for ground-truth bootstrap).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean, median
from typing import Iterable, Sequence

from . import duel

try:  # optional acceleration
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib fallback
    _np = None


# ---------------------------------------------------------------------------
# Helpers & data loading
# ---------------------------------------------------------------------------


def _valid_correct(row: dict) -> int | None:
    if row.get("error"):
        return None
    if row.get("finish_reason") == "length":
        return 0
    val = row.get("correct")
    return None if val is None else int(val)


def load_outcomes(paths: Sequence[Path | str]) -> list[dict]:
    """Load and concatenate one or more outcomes.jsonl files."""
    rows: list[dict] = []
    for p in paths:
        path = Path(p)
        with path.open("rb") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def parse_tokens_spec(val: str | int | None) -> int | None:
    """Parse token caps like '8k', '16k', '32768', 'none'."""
    if val is None:
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip().lower()
    if s in ("", "none", "inf", "unlimited"):
        return None
    if s.endswith("k"):
        return int(round(float(s[:-1]) * 1024))
    return int(s)


@dataclass(frozen=True)
class OutcomePool:
    """Task-paired pool of recorded (task_id, sample, player) outcomes."""

    players: list[str]
    batch_players: list[str]
    base_player: str
    task_ids: list
    # task_records[task_idx][player] -> list of (sample_id, correct_or_None, output_tokens)
    task_records: list[dict[str, list[tuple[int, int | None, int]]]]
    max_samples_per_task: int

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[dict],
        *,
        base_player: str = "base",
        players_subset: Sequence[str] | None = None,
    ) -> "OutcomePool":
        seen_tasks: dict = {}
        seen_players: set[str] = set()
        for row in rows:
            p = row["player"]
            if players_subset is not None and p not in players_subset:
                continue
            seen_players.add(p)
            tid = row["task_id"]
            sample = int(row.get("sample", 0))
            corr = _valid_correct(row)
            toks = int(row.get("output_tokens") or 0)
            if toks <= 0:
                toks = 1
            tdict = seen_tasks.setdefault(tid, {})
            tdict.setdefault(p, []).append((sample, corr, toks))

        if base_player in seen_players:
            players = [base_player] + sorted(p for p in seen_players if p != base_player)
        else:
            players = sorted(seen_players)
        batch_players = [p for p in players if p != base_player]
        task_ids = list(seen_tasks.keys())
        task_records: list[dict[str, list[tuple[int, int | None, int]]]] = []
        max_s = 1
        for tid in task_ids:
            tdict = seen_tasks[tid]
            clean: dict[str, list[tuple[int, int | None, int]]] = {}
            for p, entries in tdict.items():
                entries_sorted = sorted(entries, key=lambda x: x[0])
                clean[p] = entries_sorted
                if len(entries_sorted) > max_s:
                    max_s = len(entries_sorted)
            task_records.append(clean)
        return cls(
            players=players,
            batch_players=batch_players,
            base_player=base_player,
            task_ids=task_ids,
            task_records=task_records,
            max_samples_per_task=max_s,
        )

    def subset_batches(self, n_batches: int, *, seed: int = 0) -> "OutcomePool | None":
        """Return a pool restricted to ``n_batches`` batch players (+ base), or None if unavailable."""
        if n_batches > len(self.batch_players):
            return None
        if n_batches == len(self.batch_players):
            return self
        rng = random.Random(seed)
        chosen = sorted(rng.sample(self.batch_players, n_batches))
        keep = ([self.base_player] if self.base_player in self.players else []) + chosen
        keep_set = set(keep)
        sub_records = [
            {p: v for p, v in rec.items() if p in keep_set} for rec in self.task_records
        ]
        return OutcomePool(
            players=keep,
            batch_players=chosen,
            base_player=self.base_player,
            task_ids=list(self.task_ids),
            task_records=sub_records,
            max_samples_per_task=self.max_samples_per_task,
        )


# ---------------------------------------------------------------------------
# Part A: Ground truth from big outcomes runs
# ---------------------------------------------------------------------------


def compute_ground_truth(
    rows_or_pool: Sequence[dict] | OutcomePool,
    *,
    base_player: str = "base",
    bootstrap: int = 4000,
    seed: int = 0,
    tie_threshold: float = 0.10,
) -> dict:
    """Compute per-player accuracy CIs, Bayesian-bootstrap P(best), and tie flags.

    Uses Dirichlet(1, ..., 1) Bayesian bootstrap weights over tasks so task
    pairing across players and samples is strictly preserved.
    """
    pool = (
        rows_or_pool
        if isinstance(rows_or_pool, OutcomePool)
        else OutcomePool.from_rows(rows_or_pool, base_player=base_player)
    )
    if not pool.batch_players:
        raise ValueError("no batch players in ground-truth data")
    n_tasks = len(pool.task_ids)
    if n_tasks == 0:
        raise ValueError("no tasks in ground-truth data")

    # Per-player task-level mean accuracy matrix.
    per_player_stats: dict[str, dict] = {}
    task_means_by_player: dict[str, list[float | None]] = {}
    for p in pool.players:
        t_means: list[float | None] = []
        valid_means: list[float] = []
        n_samples = 0
        for rec in pool.task_records:
            entries = rec.get(p)
            if not entries:
                t_means.append(None)
                continue
            vals = [c for _, c, _ in entries if c is not None]
            if not vals:
                t_means.append(None)
                continue
            n_samples += len(vals)
            m = sum(vals) / len(vals)
            t_means.append(m)
            valid_means.append(m)
        task_means_by_player[p] = t_means
        n_valid = len(valid_means)
        if n_valid > 0:
            acc = sum(valid_means) / n_valid
            if n_valid > 1:
                var = sum((x - acc) ** 2 for x in valid_means) / (n_valid - 1)
                se = math.sqrt(var / n_valid)
            else:
                se = math.sqrt(acc * (1.0 - acc))
            ci_lo = max(0.0, acc - 1.96 * se)
            ci_hi = min(1.0, acc + 1.96 * se)
        else:
            acc, se, ci_lo, ci_hi = 0.0, 0.0, 0.0, 0.0
        per_player_stats[p] = {
            "accuracy": acc,
            "se": se,
            "ci95": [ci_lo, ci_hi],
            "n_tasks": n_valid,
            "n_samples": n_samples,
        }

    # Paired Bayesian bootstrap over tasks for batch players (base never crowned).
    batches = pool.batch_players
    m_batches = len(batches)
    wins = [0] * m_batches

    if _np is not None:  # pragma: no cover - optional fast path
        rng_np = _np.random.default_rng(seed)
        A = _np.zeros((n_tasks, m_batches), dtype=_np.float64)
        mask = _np.zeros((n_tasks, m_batches), dtype=_np.float64)
        for j, p in enumerate(batches):
            for t, val in enumerate(task_means_by_player[p]):
                if val is not None:
                    A[t, j] = val
                    mask[t, j] = 1.0
        chunk = 500
        done = 0
        while done < bootstrap:
            b = min(chunk, bootstrap - done)
            W = rng_np.exponential(1.0, size=(b, n_tasks))
            num = W @ A
            den = _np.maximum(W @ mask, 1e-12)
            means = num / den
            winners = _np.argmax(means, axis=1)
            for idx in winners:
                wins[int(idx)] += 1
            done += b
    else:
        rng = random.Random(seed)
        # Precompute compact per-task lists for fast inner loop.
        present_lists: list[list[tuple[int, float]]] = []
        for t in range(n_tasks):
            row_t = []
            for j, p in enumerate(batches):
                v = task_means_by_player[p][t]
                if v is not None:
                    row_t.append((j, v))
            present_lists.append(row_t)

        expovariate = rng.expovariate
        for _ in range(bootstrap):
            num = [0.0] * m_batches
            den = [0.0] * m_batches
            for row_t in present_lists:
                w = expovariate(1.0)
                for j, v in row_t:
                    num[j] += w * v
                    den[j] += w
            best_j = 0
            best_val = -1.0
            for j in range(m_batches):
                val = num[j] / den[j] if den[j] > 0.0 else -1.0
                if val > best_val:
                    best_val = val
                    best_j = j
            wins[best_j] += 1

    p_best = {p: wins[j] / bootstrap for j, p in enumerate(batches)}
    best_player = max(batches, key=lambda p: (p_best[p], per_player_stats[p]["accuracy"]))
    ties = sorted(
        [p for p in batches if p_best[p] > tie_threshold],
        key=lambda p: -p_best[p],
    )
    return {
        "players": per_player_stats,
        "batch_players": batches,
        "base_player": base_player,
        "n_tasks": n_tasks,
        "bootstrap": bootstrap,
        "p_best": p_best,
        "best_player": best_player,
        "ties": ties,
        "is_tie": len(ties) >= 2,
    }


def crown_regret(crowned: str | None, p_best: dict[str, float]) -> float:
    if crowned is None:
        return 1.0
    return 1.0 - float(p_best.get(crowned, 0.0))


# ---------------------------------------------------------------------------
# Part B: Time-faithful 8xB300 discrete-event processor-sharing simulator
# ---------------------------------------------------------------------------


class ThroughputCurve:
    """Per-GPU aggregate decode throughput R(n) tokens/s as a function of running count n.

    Default curve: (0 -> 0), (256 -> 7500 tok/s), (1024 -> 14500 tok/s),
    linearly interpolated between knots and saturating flat above the last knot.
    """

    def __init__(self, knots: Sequence[tuple[float, float]] | None = None):
        if knots is None:
            knots = [(0.0, 0.0), (256.0, 7500.0), (1024.0, 14500.0)]
        pts = sorted((float(x), float(y)) for x, y in knots)
        if not pts or pts[0][0] > 0.0:
            pts.insert(0, (0.0, 0.0))
        self.knots = pts

    def total_rate(self, n_running: int) -> float:
        """Aggregate GPU decode throughput R(n) in tokens/s."""
        if n_running <= 0:
            return 0.0
        x = float(n_running)
        knots = self.knots
        if x >= knots[-1][0]:
            return knots[-1][1]
        for i in range(1, len(knots)):
            x0, y0 = knots[i - 1]
            x1, y1 = knots[i]
            if x <= x1:
                if x1 <= x0:
                    return y1
                frac = (x - x0) / (x1 - x0)
                return y0 + frac * (y1 - y0)
        return knots[-1][1]

    def per_seq_rate(self, n_running: int) -> float:
        """Per-sequence decode rate r(n) = R(n) / n in tokens/s."""
        if n_running <= 0:
            return 0.0
        return self.total_rate(n_running) / n_running

    @classmethod
    def from_eval_util(cls, paths: Sequence[Path | str], *, n_bins: int = 8) -> "ThroughputCurve":
        """Fit a monotone saturating R(n) curve from eval_util.jsonl telemetry."""
        samples: list[tuple[float, float]] = []
        for p in paths:
            path = Path(p)
            with path.open("rb") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if "gpus" in rec and isinstance(rec["gpus"], dict):
                        entries = rec["gpus"].values()
                    else:
                        entries = [rec]
                    for g in entries:
                        if not isinstance(g, dict):
                            continue
                        run = g.get("running", g.get("num_requests_running"))
                        tps = g.get("gen_tokens_s", g.get("tok_s"))
                        if run is not None and tps is not None:
                            r_f, t_f = float(run), float(tps)
                            if r_f > 0.0 and t_f > 0.0:
                                samples.append((r_f, t_f))
        if len(samples) < 2:
            return cls()
        samples.sort(key=lambda x: x[0])
        bins = min(n_bins, max(2, len(samples) // 4))
        knots: list[tuple[float, float]] = [(0.0, 0.0)]
        best_y = 0.0
        for b in range(bins):
            lo = (b * len(samples)) // bins
            hi = ((b + 1) * len(samples)) // bins
            chunk = samples[lo:hi]
            if not chunk:
                continue
            mx = median(x for x, _ in chunk)
            my = median(y for _, y in chunk)
            best_y = max(best_y, my)
            if mx > knots[-1][0]:
                knots.append((mx, best_y))
            else:
                knots[-1] = (mx, max(knots[-1][1], best_y))
        return cls(knots)


class _RunningReq:
    __slots__ = ("v_finish", "req_id", "task_idx", "sample_idx", "player", "correct", "work", "cancelled")

    def __init__(
        self,
        v_finish: float,
        req_id: int,
        task_idx: int,
        sample_idx: int,
        player: str,
        correct: int | None,
        work: int,
    ):
        self.v_finish = v_finish
        self.req_id = req_id
        self.task_idx = task_idx
        self.sample_idx = sample_idx
        self.player = player
        self.correct = correct
        self.work = work
        self.cancelled = False


class _GPUServer:
    """Single GPU processor-sharing server using virtual-work min-heap (O(log C))."""

    __slots__ = ("gpu_id", "capacity", "curve", "t_last", "v_work", "n_running", "heap", "by_player")

    def __init__(self, gpu_id: int, capacity: int, curve: ThroughputCurve):
        self.gpu_id = gpu_id
        self.capacity = capacity
        self.curve = curve
        self.t_last = 0.0
        self.v_work = 0.0
        self.n_running = 0
        self.heap: list[tuple[float, int, _RunningReq]] = []
        self.by_player: dict[str, list[_RunningReq]] = {}

    def advance(self, t_now: float) -> None:
        dt = t_now - self.t_last
        if dt > 0.0 and self.n_running > 0:
            self.v_work += dt * self.curve.per_seq_rate(self.n_running)
        self.t_last = t_now

    def _clean_top(self) -> None:
        while self.heap and self.heap[0][2].cancelled:
            heapq.heappop(self.heap)

    def next_completion_time(self, t_now: float) -> float:
        self._clean_top()
        if not self.heap or self.n_running <= 0:
            return float("inf")
        rate = self.curve.per_seq_rate(self.n_running)
        if rate <= 0.0:
            return float("inf")
        rem = max(0.0, self.heap[0][0] - self.v_work)
        return self.t_last + rem / rate

    def add(self, req: _RunningReq, t_now: float) -> None:
        self.advance(t_now)
        req.v_finish = self.v_work + float(req.work)
        self.n_running += 1
        heapq.heappush(self.heap, (req.v_finish, req.req_id, req))
        self.by_player.setdefault(req.player, []).append(req)

    def pop_completed(self, t_now: float) -> _RunningReq | None:
        self.advance(t_now)
        self._clean_top()
        if not self.heap:
            return None
        _, _, req = heapq.heappop(self.heap)
        req.cancelled = True
        self.n_running -= 1
        return req

    def cancel_player(self, player: str, t_now: float) -> int:
        reqs = self.by_player.pop(player, None)
        if not reqs:
            return 0
        self.advance(t_now)
        freed = 0
        for req in reqs:
            if not req.cancelled:
                req.cancelled = True
                self.n_running -= 1
                freed += 1
        return freed


class ResampledEpisode:
    """Resampled (task, sample, player) episode preserving task pairing."""

    def __init__(
        self,
        pool: OutcomePool,
        *,
        seed: int,
        max_tokens: int | None = None,
    ):
        self.pool = pool
        self.max_tokens = max_tokens
        self._rng = random.Random(seed)
        self._task_map: dict[int, int] = {}
        self._sample_perm: dict[tuple[int, int], int] = {}
        self._n_pool_tasks = len(pool.task_ids)

    def lookup(self, task_idx: int, sample_idx: int, player: str) -> tuple[int | None, int]:
        """Return (correct_or_None, work_tokens) for (task_idx, sample_idx, player)."""
        src_task = self._task_map.get(task_idx)
        if src_task is None:
            src_task = self._rng.randrange(self._n_pool_tasks)
            self._task_map[task_idx] = src_task

        rec = self.pool.task_records[src_task]
        entries = rec.get(player)
        if not entries:
            return None, 1
        n_ent = len(entries)
        key = (task_idx, sample_idx)
        s_off = self._sample_perm.get(key)
        if s_off is None:
            s_off = self._rng.randrange(max(1, self.pool.max_samples_per_task))
            self._sample_perm[key] = s_off
        _, corr, toks = entries[(sample_idx + s_off) % n_ent]
        if self.max_tokens is not None and toks > self.max_tokens:
            return 0, self.max_tokens
        return corr, max(1, toks)


# ---------------------------------------------------------------------------
# Part C: Common policy interface & algorithms
# ---------------------------------------------------------------------------


class EvalPolicy:
    """Common interface for fixed-time eval algorithms."""

    def pull(self, n: int) -> list[tuple[int, int, str]]:
        raise NotImplementedError

    def record(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None
    ) -> list[str]:
        """Record one completed outcome; return list of newly eliminated players."""
        raise NotImplementedError

    def done(self) -> bool:
        return False

    def crown(self) -> str:
        raise NotImplementedError


class _PairedStatsMixin:
    """Tracks per-(task_idx, sample_idx) paired discordant wins and player totals."""

    def _init_stats(self, players: list[str], base_player: str, seed: int) -> None:
        self.players = list(players)
        self.base_player = base_player
        self._has_base = base_player in self.players
        self.batch_players = [p for p in self.players if p != base_player]
        self.positions = {p: i for i, p in enumerate(self.batch_players)}
        self._rng = random.Random(seed)
        self._wins: dict[str, dict[str, int]] = {
            p: {q: 0 for q in self.players if q != p} for p in self.players
        }
        self._pair_obs: dict[tuple[int, int], dict[str, int | None]] = {}
        self._correct_sum: dict[str, int] = {p: 0 for p in self.players}
        self._valid_cnt: dict[str, int] = {p: 0 for p in self.players}
        self._paired_units_done = 0

    def _record_obs(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None
    ) -> None:
        key = (task_idx, sample_idx)
        obs = self._pair_obs.setdefault(key, {})
        if player in obs:
            return
        if correct is not None:
            self._correct_sum[player] += correct
            self._valid_cnt[player] += 1
            for other, oval in obs.items():
                if oval is None:
                    continue
                if correct > oval:
                    self._wins[player][other] += 1
                elif oval > correct:
                    self._wins[other][player] += 1
        obs[player] = correct
        if len(obs) == 2:
            self._paired_units_done += 1

    def _empirical_leader(self, candidates: Sequence[str]) -> str | None:
        """Pick leader by net discordant advantage (fallback to raw accuracy)."""
        best_p = None
        best_key = None
        for p in candidates:
            if p == self.base_player:
                continue
            n = self._valid_cnt[p]
            if n == 0:
                continue
            w = sum(self._wins[p].values())
            l = sum(self._wins[q][p] for q in self.players if q != p)
            d = w + l
            adv = (w - l) / d if d > 0 else 0.0
            acc = self._correct_sum[p] / n
            key = (adv, acc, -self.positions[p])
            if best_key is None or key > best_key:
                best_key = key
                best_p = p
        return best_p

    def _crown_bt(self, candidates: Sequence[str]) -> str:
        cands = [p for p in candidates if p != self.base_player]
        if not cands:
            cands = list(self.batch_players)
        has_disc = any(
            sum(self._wins[p].values()) > 0 for p in cands
        )
        if has_disc:
            theta, _ = duel.bt_laplace(self._wins, self.players, ridge=0.05)
            idx_map = {p: i for i, p in enumerate(self.players)}
            return max(
                cands,
                key=lambda p: (
                    theta[idx_map[p]],
                    self._correct_sum[p] / max(1, self._valid_cnt[p]),
                    -self.positions[p],
                ),
            )
        return max(
            cands,
            key=lambda p: (
                self._correct_sum[p] / max(1, self._valid_cnt[p]),
                -self.positions[p],
            ),
        )


class UniformPolicy(_PairedStatsMixin, EvalPolicy):
    """Task-major uniform sampling across all players, optional anytime-valid GLR stop."""

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        glr_stop: bool = False,
        delta: float = 0.05,
        min_paired_units: int = 128,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.glr_stop = bool(glr_stop)
        self.delta = float(delta)
        self.min_paired_units = int(min_paired_units)
        self.glr_threshold = math.log(max(1, len(self.batch_players) - 1) / self.delta)
        self._pending: deque[tuple[int, int, str]] = deque()
        self._next_task = 0
        self._done = False
        self._since_check = 0
        self._check_every = max(16, 4 * len(self.players))

    def done(self) -> bool:
        return self._done

    def pull(self, n: int) -> list[tuple[int, int, str]]:
        if self._done or n <= 0:
            return []
        while len(self._pending) < n:
            tid = self._next_task
            self._next_task += 1
            for s in range(self.samples_per_task):
                for p in self.players:
                    self._pending.append((tid, s, p))
        out = []
        for _ in range(min(n, len(self._pending))):
            out.append(self._pending.popleft())
        return out

    def record(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None
    ) -> list[str]:
        self._record_obs(task_idx, sample_idx, player, correct)
        if not self.glr_stop or self._done:
            return []
        self._since_check += 1
        if self._since_check < self._check_every:
            return []
        self._since_check = 0
        if self._paired_units_done < self.min_paired_units:
            return []
        leader = self._empirical_leader(self.batch_players)
        if leader is None:
            return []
        contenders = [p for p in self.batch_players if p != leader]
        if not contenders:
            self._done = True
            return []
        min_glr = min(
            duel.mixture_glr(self._wins[leader][c], self._wins[c][leader])
            for c in contenders
        )
        if min_glr >= self.glr_threshold:
            self._done = True
        return []

    def crown(self) -> str:
        return self._crown_bt(self.batch_players)


class LUCBPolicy(_PairedStatsMixin, EvalPolicy):
    """Paired LUCB elimination: drops contenders with GLR >= log((N-1)/delta) & cancels in-flight."""

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        delta: float = 0.05,
        min_paired_units: int = 128,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.delta = float(delta)
        self.min_paired_units = int(min_paired_units)
        self.glr_threshold = math.log(max(1, len(self.batch_players) - 1) / self.delta)
        self._surviving = list(self.batch_players)
        self._pending: deque[tuple[int, int, str]] = deque()
        self._next_task = 0
        self._done = False
        self._since_check = 0
        self._check_every = max(16, 4 * len(self.players))

    def done(self) -> bool:
        return self._done

    def _active_players(self) -> list[str]:
        if self._has_base:
            return [self.base_player, *self._surviving]
        return list(self._surviving)

    def pull(self, n: int) -> list[tuple[int, int, str]]:
        if self._done or n <= 0:
            return []
        active = self._active_players()
        while len(self._pending) < n:
            tid = self._next_task
            self._next_task += 1
            for s in range(self.samples_per_task):
                for p in active:
                    self._pending.append((tid, s, p))
        out = []
        for _ in range(min(n, len(self._pending))):
            out.append(self._pending.popleft())
        return out

    def record(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None
    ) -> list[str]:
        self._record_obs(task_idx, sample_idx, player, correct)
        if self._done:
            return []
        self._since_check += 1
        if self._since_check < self._check_every:
            return []
        self._since_check = 0
        if self._paired_units_done < self.min_paired_units:
            return []
        leader = self._empirical_leader(self._surviving)
        if leader is None:
            return []
        eliminated = []
        for c in list(self._surviving):
            if c == leader:
                continue
            if duel.mixture_glr(self._wins[leader][c], self._wins[c][leader]) >= self.glr_threshold:
                eliminated.append(c)
        if eliminated:
            elim_set = set(eliminated)
            self._surviving = [p for p in self._surviving if p not in elim_set]
            self._pending = deque(r for r in self._pending if r[2] not in elim_set)
            if len(self._surviving) <= 1:
                self._done = True
                self._pending.clear()
        return eliminated

    def crown(self) -> str:
        return self._crown_bt(self._surviving)


class TTTSPolicy(_PairedStatsMixin, EvalPolicy):
    """Top-Two Thompson Sampling over paired discordant BT (reusing duel.bt_laplace).

    Focuses waves on sampled leader, sampled challenger, empirical leader, LUCB
    challenger, and close contenders, with LUCB elimination + in-flight cancellation.
    """

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        delta: float = 0.05,
        min_paired_units: int = 128,
        ttts_draws: int = 48,
        close_prob: float = 0.08,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.delta = float(delta)
        self.min_paired_units = int(min_paired_units)
        self.ttts_draws = int(ttts_draws)
        self.close_prob = float(close_prob)
        self.glr_threshold = math.log(max(1, len(self.batch_players) - 1) / self.delta)
        self._surviving = list(self.batch_players)
        self._pending: deque[tuple[int, int, str]] = deque()
        self._next_task = 0
        self._done = False
        self._theta = [0.0] * len(self.players)
        self._cov = [[20.0 if i == j else 0.0 for j in range(len(self.players))] for i in range(len(self.players))]
        self._since_update = 0
        self._update_every = max(32, 8 * len(self.players))

    def done(self) -> bool:
        return self._done

    def _refresh_bt(self) -> None:
        self._theta, self._cov = duel.bt_laplace(
            self._wins,
            self.players,
            init_theta=self._theta,
            ridge=0.05,
            max_iters=15,
        )

    def _choose_wave_players(self) -> list[str]:
        surv = self._surviving
        if self._paired_units_done < self.min_paired_units or len(surv) <= 2:
            return ([self.base_player] if self._has_base else []) + list(surv)

        idx_map = {p: i for i, p in enumerate(self.players)}
        s_idx = [idx_map[p] for p in surv]
        m = len(surv)
        mu_s = [self._theta[i] for i in s_idx]
        # Scale covariance by effective multiplicity (m-1)/2 for correlated paired games.
        mult = max(1.0, 0.5 * (len(self.players) - 1))
        cov_s = [[mult * self._cov[s_idx[i]][s_idx[j]] for j in range(m)] for i in range(m)]
        L_s = duel._cholesky(cov_s)

        gauss = self._rng.gauss
        top2 = [0] * m
        i1 = None
        i2 = None
        for d in range(self.ttts_draws):
            z = [gauss(0.0, 1.0) for _ in range(m)]
            samp = [mu_s[i] + sum(L_s[i][k] * z[k] for k in range(i + 1)) for i in range(m)]
            b1 = max(range(m), key=lambda i: samp[i])
            b2 = max((i for i in range(m) if i != b1), key=lambda i: samp[i])
            top2[b1] += 1
            top2[b2] += 1
            if d == 0:
                i1 = b1
            elif i2 is None and b1 != i1:
                i2 = b1

        assert i1 is not None
        selected = {surv[i1]}
        if i2 is not None:
            selected.add(surv[i2])
        leader = self._empirical_leader(surv)
        if leader is not None:
            selected.add(leader)
            others = [p for p in surv if p != leader]
            if others:
                lucb_chal = min(
                    others,
                    key=lambda c: duel.mixture_glr(self._wins[leader][c], self._wins[c][leader]),
                )
                selected.add(lucb_chal)
        min_hits = max(1, int(math.ceil(self.close_prob * self.ttts_draws)))
        for i, p in enumerate(surv):
            if top2[i] >= min_hits:
                selected.add(p)
        chosen = [p for p in surv if p in selected]
        return ([self.base_player] if self._has_base else []) + chosen

    def pull(self, n: int) -> list[tuple[int, int, str]]:
        if self._done or n <= 0:
            return []
        if len(self._pending) < n:
            wave_players = self._choose_wave_players()
            wave_tasks = max(1, math.ceil(n / max(1, len(wave_players) * self.samples_per_task)))
            for _ in range(wave_tasks):
                tid = self._next_task
                self._next_task += 1
                for s in range(self.samples_per_task):
                    for p in wave_players:
                        self._pending.append((tid, s, p))
        out = []
        for _ in range(min(n, len(self._pending))):
            out.append(self._pending.popleft())
        return out

    def record(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None
    ) -> list[str]:
        self._record_obs(task_idx, sample_idx, player, correct)
        if self._done:
            return []
        self._since_update += 1
        if self._since_update < self._update_every:
            return []
        self._since_update = 0
        self._refresh_bt()
        if self._paired_units_done < self.min_paired_units:
            return []
        leader = self._empirical_leader(self._surviving)
        if leader is None:
            return []
        eliminated = []
        for c in list(self._surviving):
            if c == leader:
                continue
            if duel.mixture_glr(self._wins[leader][c], self._wins[c][leader]) >= self.glr_threshold:
                eliminated.append(c)
        if eliminated:
            elim_set = set(eliminated)
            self._surviving = [p for p in self._surviving if p not in elim_set]
            self._pending = deque(r for r in self._pending if r[2] not in elim_set)
            if len(self._surviving) <= 1:
                self._done = True
                self._pending.clear()
        return eliminated

    def crown(self) -> str:
        return self._crown_bt(self._surviving)


class SuccessiveHalvingPolicy(_PairedStatsMixin, EvalPolicy):
    """Wave-based successive halving (especially for N > 8), cancelling eliminated LoRAs."""

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        base_wave_tasks: int = 64,
        min_survivors: int = 2,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.base_wave_tasks = max(8, int(base_wave_tasks))
        self.min_survivors = max(1, int(min_survivors))
        self._surviving = list(self.batch_players)
        self._pending: deque[tuple[int, int, str]] = deque()
        self._next_task = 0
        self._round = 0
        self._round_target_units = self.base_wave_tasks * self.samples_per_task
        self._round_start_units = 0

    def _active_players(self) -> list[str]:
        if self._has_base:
            return [self.base_player, *self._surviving]
        return list(self._surviving)

    def pull(self, n: int) -> list[tuple[int, int, str]]:
        if n <= 0:
            return []
        active = self._active_players()
        while len(self._pending) < n:
            tid = self._next_task
            self._next_task += 1
            for s in range(self.samples_per_task):
                for p in active:
                    self._pending.append((tid, s, p))
        out = []
        for _ in range(min(n, len(self._pending))):
            out.append(self._pending.popleft())
        return out

    def record(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None
    ) -> list[str]:
        self._record_obs(task_idx, sample_idx, player, correct)
        if len(self._surviving) <= self.min_survivors:
            return []
        if self._paired_units_done - self._round_start_units < self._round_target_units:
            return []

        # Execute halving cut using discordant BT MAP.
        theta, _ = duel.bt_laplace(self._wins, self.players, ridge=0.05, max_iters=15)
        idx_map = {p: i for i, p in enumerate(self.players)}
        ranked = sorted(
            self._surviving,
            key=lambda p: (
                -theta[idx_map[p]],
                -(self._correct_sum[p] / max(1, self._valid_cnt[p])),
                self.positions[p],
            ),
        )
        keep_n = max(self.min_survivors, math.ceil(len(ranked) / 2))
        kept_set = set(ranked[:keep_n])
        eliminated = [p for p in self._surviving if p not in kept_set]
        self._surviving = [p for p in self._surviving if p in kept_set]
        if eliminated:
            elim_set = set(eliminated)
            self._pending = deque(r for r in self._pending if r[2] not in elim_set)
        self._round += 1
        self._round_start_units = self._paired_units_done
        # Double tasks per round as pool halves (constant compute per round).
        self._round_target_units *= 2
        return eliminated

    def crown(self) -> str:
        return self._crown_bt(self._surviving)


@dataclass(frozen=True)
class AlgoConfig:
    """Parsed algorithm + serving configuration."""

    name: str
    algo: str
    samples_per_task: int = 1
    max_tokens: int | None = None
    concurrency: int = 1024
    delta: float = 0.05
    min_paired_units: int = 128

    @classmethod
    def parse(cls, spec: str) -> "AlgoConfig":
        """Parse specs like 'uniform', 'lucb:M=16k:S=2:C=1024', 'ttts:delta=0.05'."""
        parts = [x.strip() for x in spec.split(":") if x.strip()]
        if not parts:
            raise ValueError("empty algo spec")
        algo = parts[0].lower()
        if algo not in ("uniform", "uniform_glr", "ttts", "lucb", "sh"):
            raise ValueError(f"unknown algo: {algo}")
        S = 1
        M: int | None = None
        C = 1024
        delta = 0.05
        min_u = 128
        for kv in parts[1:]:
            k, v = kv.split("=", 1)
            k = k.strip().upper()
            v = v.strip()
            if k == "S":
                S = int(v)
            elif k == "M":
                M = parse_tokens_spec(v)
            elif k == "C":
                C = int(v)
            elif k == "DELTA":
                delta = float(v)
            elif k == "MIN":
                min_u = int(v)
            else:
                raise ValueError(f"unknown algo parameter: {kv}")
        return cls(
            name=spec,
            algo=algo,
            samples_per_task=S,
            max_tokens=M,
            concurrency=C,
            delta=delta,
            min_paired_units=min_u,
        )

    def make_policy(self, players: list[str], *, base_player: str = "base", seed: int = 0) -> EvalPolicy:
        if self.algo == "uniform":
            return UniformPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                glr_stop=False,
                seed=seed,
            )
        if self.algo == "uniform_glr":
            return UniformPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                glr_stop=True,
                delta=self.delta,
                min_paired_units=self.min_paired_units,
                seed=seed,
            )
        if self.algo == "lucb":
            return LUCBPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                delta=self.delta,
                min_paired_units=self.min_paired_units,
                seed=seed,
            )
        if self.algo == "ttts":
            return TTTSPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                delta=self.delta,
                min_paired_units=self.min_paired_units,
                seed=seed,
            )
        if self.algo == "sh":
            return SuccessiveHalvingPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                seed=seed,
            )
        raise ValueError(f"unknown algo: {self.algo}")


def simulate_trajectory(
    pool: OutcomePool,
    cfg: AlgoConfig,
    *,
    t_marks_s: Sequence[float],
    curve: ThroughputCurve | None = None,
    n_gpus: int = 8,
    seed: int = 0,
) -> list[dict]:
    """Run one 8xB300 processor-sharing episode, snapshotting metrics at each mark in ``t_marks_s``."""
    if curve is None:
        curve = ThroughputCurve()
    marks = sorted(float(x) for x in t_marks_s)
    if not marks:
        return []
    max_t = marks[-1]

    episode = ResampledEpisode(pool, seed=seed, max_tokens=cfg.max_tokens)
    policy = cfg.make_policy(pool.players, base_player=pool.base_player, seed=seed)
    servers = [_GPUServer(g, cfg.concurrency, curve) for g in range(n_gpus)]

    t_now = 0.0
    req_id = 0
    completed = 0
    cancelled_total = 0
    answered_tasks: dict[str, set[int]] = {p: set() for p in pool.players}
    idle_slot_time = 0.0
    total_slot_time = 0.0
    total_slots = n_gpus * cfg.concurrency
    snapshots: list[dict] = []
    mark_i = 0

    def record_snapshot(mark_t: float) -> None:
        crowned = policy.crown()
        mean_tasks = (
            fmean(len(answered_tasks[p]) for p in pool.batch_players)
            if pool.batch_players
            else 0.0
        )
        snapshots.append(
            {
                "T_s": mark_t,
                "crowned": crowned,
                "gens_used": completed,
                "cancelled": cancelled_total,
                "stop_time_s": min(t_now, mark_t),
                "stopped_early": policy.done(),
                "mean_answered_tasks": mean_tasks,
                "idle_slot_fraction": (
                    idle_slot_time / total_slot_time if total_slot_time > 0.0 else 0.0
                ),
            }
        )

    def refill() -> None:
        nonlocal req_id
        if policy.done():
            return
        free_slots = sum(s.capacity - s.n_running for s in servers)
        if free_slots <= 0:
            return
        reqs = policy.pull(free_slots)
        for task_idx, sample_idx, player in reqs:
            g = min(servers, key=lambda s: s.n_running)
            if g.n_running >= g.capacity:
                break
            corr, work = episode.lookup(task_idx, sample_idx, player)
            req_id += 1
            r = _RunningReq(0.0, req_id, task_idx, sample_idx, player, corr, work)
            g.add(r, t_now)

    refill()
    while mark_i < len(marks) and not policy.done():
        best_g: _GPUServer | None = None
        t_next = float("inf")
        for s in servers:
            tc = s.next_completion_time(t_now)
            if tc < t_next:
                t_next = tc
                best_g = s

        while mark_i < len(marks) and t_next > marks[mark_i]:
            dt = max(0.0, marks[mark_i] - t_now)
            if dt > 0.0:
                busy = sum(s.n_running for s in servers)
                idle_slot_time += max(0, total_slots - busy) * dt
                total_slot_time += total_slots * dt
                t_now = marks[mark_i]
            record_snapshot(marks[mark_i])
            mark_i += 1

        if mark_i >= len(marks) or best_g is None or t_next > max_t:
            break

        dt = max(0.0, t_next - t_now)
        if dt > 0.0:
            busy = sum(s.n_running for s in servers)
            idle_slot_time += max(0, total_slots - busy) * dt
            total_slot_time += total_slots * dt
        t_now = t_next

        req = best_g.pop_completed(t_now)
        if req is None:
            continue
        completed += 1
        answered_tasks[req.player].add(req.task_idx)
        eliminated = policy.record(req.task_idx, req.sample_idx, req.player, req.correct)
        if eliminated:
            for ep in eliminated:
                for s in servers:
                    cancelled_total += s.cancel_player(ep, t_now)
        if policy.done():
            break
        refill()

    while mark_i < len(marks):
        record_snapshot(marks[mark_i])
        mark_i += 1

    return snapshots


def simulate_fixed_time(
    pool: OutcomePool,
    cfg: AlgoConfig,
    *,
    time_limit_s: float,
    curve: ThroughputCurve | None = None,
    n_gpus: int = 8,
    seed: int = 0,
) -> dict:
    """Run one time-faithful 8xB300 processor-sharing eval episode up to ``time_limit_s``."""
    return simulate_trajectory(
        pool,
        cfg,
        t_marks_s=[time_limit_s],
        curve=curve,
        n_gpus=n_gpus,
        seed=seed,
    )[0]


# ---------------------------------------------------------------------------
# Part D: Multi-replay evaluation driver & leaderboard
# ---------------------------------------------------------------------------


def _eval_trajectory_chunk(args):
    pool, cfg, t_marks_s, curve_knots, n_gpus, p_best, best_player, seeds = args
    curve = ThroughputCurve(curve_knots)
    k = len(t_marks_s)
    regrets = [[] for _ in range(k)]
    wrongs = [0] * k
    gens = [[] for _ in range(k)]
    tasks_pp = [[] for _ in range(k)]
    stop_times = [[] for _ in range(k)]
    idles = [[] for _ in range(k)]
    for s in seeds:
        snaps = simulate_trajectory(
            pool, cfg, t_marks_s=t_marks_s, curve=curve, n_gpus=n_gpus, seed=s
        )
        for i, res in enumerate(snaps):
            c = res["crowned"]
            regrets[i].append(crown_regret(c, p_best))
            wrongs[i] += int(c != best_player)
            gens[i].append(res["gens_used"])
            tasks_pp[i].append(res["mean_answered_tasks"])
            stop_times[i].append(res["stop_time_s"])
            idles[i].append(res["idle_slot_fraction"])
    return regrets, wrongs, gens, tasks_pp, stop_times, idles


def evaluate_algo_curve(
    pool: OutcomePool,
    gt: dict,
    cfg: AlgoConfig,
    *,
    t_list_min: Sequence[float],
    replays: int = 2000,
    curve: ThroughputCurve | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
) -> list[dict]:
    """Evaluate one AlgoConfig across all ``t_list_min`` marks in a single pass per replay."""
    if curve is None:
        curve = ThroughputCurve()
    t_sorted = sorted(float(t) for t in t_list_min)
    t_marks_s = [t * 60.0 for t in t_sorted]
    p_best = gt["p_best"]
    best_player = gt["best_player"]
    seeds = [seed + i for i in range(replays)]
    eff_workers = max(1, min(workers, replays))
    jobs = [
        (
            pool,
            cfg,
            t_marks_s,
            curve.knots,
            n_gpus,
            p_best,
            best_player,
            seeds[i::eff_workers],
        )
        for i in range(eff_workers)
    ]
    if executor is not None and eff_workers > 1:
        parts = list(executor.map(_eval_trajectory_chunk, jobs))
    elif eff_workers > 1:
        with ProcessPoolExecutor(eff_workers, mp_context=get_context("spawn")) as ex:
            parts = list(ex.map(_eval_trajectory_chunk, jobs))
    else:
        parts = [_eval_trajectory_chunk(jobs[0])]

    out = []
    for i, t_min in enumerate(t_sorted):
        regrets = [x for p in parts for x in p[0][i]]
        wrongs = sum(p[1][i] for p in parts)
        gens = [x for p in parts for x in p[2][i]]
        tasks_pp = [x for p in parts for x in p[3][i]]
        stop_times = [x for p in parts for x in p[4][i]]
        idles = [x for p in parts for x in p[5][i]]
        out.append(
            {
                "algo": cfg.name,
                "base_algo": cfg.algo,
                "S": cfg.samples_per_task,
                "M": cfg.max_tokens,
                "C": cfg.concurrency,
                "T_min": t_min,
                "replays": replays,
                "expected_regret": fmean(regrets) if regrets else 1.0,
                "p_wrong": wrongs / max(1, replays),
                "mean_gens_used": fmean(gens) if gens else 0.0,
                "mean_answered_tasks_per_player": fmean(tasks_pp) if tasks_pp else 0.0,
                "mean_stop_time_min": (fmean(stop_times) / 60.0) if stop_times else 0.0,
                "mean_idle_slot_fraction": fmean(idles) if idles else 0.0,
            }
        )
    return out


def evaluate_algo(
    pool: OutcomePool,
    gt: dict,
    cfg: AlgoConfig,
    *,
    time_min: float,
    replays: int = 2000,
    curve: ThroughputCurve | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """Evaluate one AlgoConfig at a fixed eval time ``time_min`` over ``replays``."""
    return evaluate_algo_curve(
        pool,
        gt,
        cfg,
        t_list_min=[time_min],
        replays=replays,
        curve=curve,
        n_gpus=n_gpus,
        seed=seed,
        workers=workers,
    )[0]


def run_benchmark(
    outcomes_pool: OutcomePool,
    gt_pool: OutcomePool,
    *,
    n_list: Sequence[int] = (8,),
    t_list: Sequence[float] = (10.0, 20.0, 30.0, 45.0, 60.0),
    opt_t: float = 30.0,
    algos: Sequence[AlgoConfig] | None = None,
    replays: int = 2000,
    gt_bootstrap: int = 4000,
    curve: ThroughputCurve | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """Run full regret-vs-T benchmark across N values and algorithms."""
    if curve is None:
        curve = ThroughputCurve()
    if algos is None:
        algos = [
            AlgoConfig.parse("uniform"),
            AlgoConfig.parse("uniform_glr"),
            AlgoConfig.parse("ttts"),
            AlgoConfig.parse("lucb"),
            AlgoConfig.parse("sh"),
        ]

    t_sorted = sorted(float(t) for t in t_list)
    results_by_n: dict[str, dict] = {}
    eff_workers = max(1, min(workers, replays))
    ex = (
        ProcessPoolExecutor(eff_workers, mp_context=get_context("spawn"))
        if eff_workers > 1
        else None
    )
    try:
        for n_val in n_list:
            sub_out = outcomes_pool.subset_batches(n_val, seed=seed)
            sub_gt = gt_pool.subset_batches(n_val, seed=seed)
            if sub_out is None or sub_gt is None:
                results_by_n[str(n_val)] = {
                    "status": "not-available",
                    "requested_N": n_val,
                    "available_batches": min(
                        len(outcomes_pool.batch_players), len(gt_pool.batch_players)
                    ),
                    "reason": "not enough trained LoRAs in outcomes data",
                }
                continue

            gt = compute_ground_truth(sub_gt, bootstrap=gt_bootstrap, seed=seed)
            curves: dict[str, list[dict]] = {}
            for idx, cfg in enumerate(algos):
                curves[cfg.name] = evaluate_algo_curve(
                    sub_out,
                    gt,
                    cfg,
                    t_list_min=t_sorted,
                    replays=replays,
                    curve=curve,
                    n_gpus=n_gpus,
                    seed=seed + 10_000 * idx,
                    workers=eff_workers,
                    executor=ex,
                )

            target_t = min(t_sorted, key=lambda x: abs(x - opt_t))
            lb = []
            for cfg in algos:
                row = next(r for r in curves[cfg.name] if r["T_min"] == target_t)
                lb.append(row)
            lb.sort(key=lambda r: (r["expected_regret"], r["p_wrong"], r["mean_gens_used"]))
            results_by_n[str(n_val)] = {
                "status": "ok",
                "N": n_val,
                "opt_T_min": target_t,
                "ground_truth": gt,
                "leaderboard": lb,
                "curves": curves,
            }
    finally:
        if ex is not None:
            ex.shutdown()

    return {
        "n_gpus": n_gpus,
        "throughput_knots": curve.knots,
        "T_min": t_sorted,
        "opt_T_min": float(opt_t),
        "replays": replays,
        "results": results_by_n,
    }


def format_markdown(report: dict) -> str:
    """Render benchmark results as Markdown leaderboards and regret-vs-T curves."""
    lines = ["# Fixed-time eval regret benchmark", ""]
    t_list = report["T_min"]
    for n_key, entry in report["results"].items():
        lines.append(f"## N = {n_key} LoRAs")
        if entry["status"] != "ok":
            lines.append(
                f"Status: **not-available** (requested N={entry['requested_N']}, "
                f"available={entry['available_batches']}; {entry['reason']})."
            )
            lines.append("")
            continue
        gt = entry["ground_truth"]
        tie_note = f"YES ({', '.join(gt['ties'])})" if gt["is_tie"] else "no"
        lines.append(
            f"Ground truth best: `{gt['best_player']}` "
            f"(P_gt(best)={gt['p_best'][gt['best_player']]:.3f}, "
            f"tasks={gt['n_tasks']}, ties(>10%)={tie_note})."
        )
        lines.append("")
        lines.append(f"### Leaderboard at T = {entry['opt_T_min']:.0f} min")
        lines.append("")
        lines.append(
            "| Algo | Expected Regret | P(wrong) | Mean Gens | Mean Tasks/Player | Mean Stop (min) | Idle Slot % |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in entry["leaderboard"]:
            lines.append(
                f"| `{r['algo']}` | {r['expected_regret']:.4f} | {r['p_wrong']:.4f} | "
                f"{r['mean_gens_used']:.1f} | {r['mean_answered_tasks_per_player']:.1f} | "
                f"{r['mean_stop_time_min']:.1f} | {100.0 * r['mean_idle_slot_fraction']:.2f}% |"
            )
        lines.append("")
        lines.append("### Regret vs T (min)")
        lines.append("")
        header = "| Algo | " + " | ".join(f"T={t:.0f}m" for t in t_list) + " |"
        sep = "|---|" + "|".join("---:" for _ in t_list) + "|"
        lines.append(header)
        lines.append(sep)
        for cfg_name, pts in entry["curves"].items():
            by_t = {p["T_min"]: p["expected_regret"] for p in pts}
            vals = " | ".join(f"{by_t[t]:.4f}" for t in t_list)
            lines.append(f"| `{cfg_name}` | {vals} |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Part E: Live-run validation hook
# ---------------------------------------------------------------------------


def validate_live_run(
    rows: Sequence[dict],
    *,
    t_marks_min: Sequence[float] = (10.0, 20.0, 30.0, 45.0, 60.0),
    curve: ThroughputCurve | None = None,
    concurrency: int = 1024,
    n_gpus: int = 8,
) -> dict:
    """Compare simulated vs actual completed request counts at T marks from a live run.

    Uses ``t_done`` (and optional ``t_submit``) timestamps in ``outcomes.jsonl`` to
    compute actual completions by ``T * 60`` seconds after run start, then replays
    the exact same requests' ``output_tokens`` through the 8xB300 processor-sharing
    simulator and compares completed counts at every T mark.
    """
    if curve is None:
        curve = ThroughputCurve()
    timed = [r for r in rows if r.get("t_done") is not None]
    if not timed:
        raise ValueError("outcomes rows lack t_done timestamps")

    t_submits = [float(r["t_submit"]) for r in timed if r.get("t_submit") is not None]
    t_dones = [float(r["t_done"]) for r in timed]
    t0 = min(t_submits) if t_submits else min(t_dones)

    # Order requests by t_submit if available, else original order.
    if all(r.get("t_submit") is not None for r in timed):
        ordered = sorted(timed, key=lambda r: float(r["t_submit"]))
    else:
        ordered = list(timed)

    marks_s = sorted(float(m) * 60.0 for m in t_marks_min)
    actual_counts = {
        m: sum(1 for r in timed if (float(r["t_done"]) - t0) <= m) for m in marks_s
    }

    # Replay the exact sequence of requests through the discrete-event PS simulator.
    servers = [_GPUServer(g, concurrency, curve) for g in range(n_gpus)]
    idx = 0
    n_total = len(ordered)
    t_now = 0.0
    sim_completed = 0
    sim_counts: dict[float, int] = {}
    mark_i = 0

    def refill() -> None:
        nonlocal idx
        while idx < n_total:
            g = min(servers, key=lambda s: s.n_running)
            if g.n_running >= g.capacity:
                break
            row = ordered[idx]
            work = max(1, int(row.get("output_tokens") or 1))
            req = _RunningReq(0.0, idx + 1, idx, 0, str(row.get("player", "p")), 0, work)
            g.add(req, t_now)
            idx += 1

    refill()
    max_t = marks_s[-1]
    while mark_i < len(marks_s):
        best_g: _GPUServer | None = None
        t_next = float("inf")
        for s in servers:
            tc = s.next_completion_time(t_now)
            if tc < t_next:
                t_next = tc
                best_g = s
        while mark_i < len(marks_s) and t_next > marks_s[mark_i]:
            sim_counts[marks_s[mark_i]] = sim_completed
            mark_i += 1
        if best_g is None or t_next > max_t or mark_i >= len(marks_s):
            break
        t_now = t_next
        if best_g.pop_completed(t_now) is not None:
            sim_completed += 1
        refill()

    comparisons = []
    for m_min, m_s in zip(sorted(float(m) for m in t_marks_min), marks_s):
        act = actual_counts[m_s]
        sim_c = sim_counts.get(m_s, sim_completed)
        abs_err = sim_c - act
        rel_err = abs_err / act if act > 0 else (0.0 if sim_c == 0 else 1.0)
        comparisons.append(
            {
                "T_min": m_min,
                "actual_completed": act,
                "simulated_completed": sim_c,
                "abs_error": abs_err,
                "rel_error": rel_err,
            }
        )
    return {
        "n_rows": len(timed),
        "n_gpus": n_gpus,
        "concurrency": concurrency,
        "t0": t0,
        "marks": comparisons,
    }


# ---------------------------------------------------------------------------
# Synthetic data generator (for CLI demos & tests)
# ---------------------------------------------------------------------------


def make_synthetic_outcomes(
    accuracies: Sequence[float],
    *,
    n_tasks: int = 512,
    samples_per_task: int = 2,
    mean_tokens: float = 16384.0,
    seed: int = 0,
) -> list[dict]:
    """Generate realistic paired outcomes.jsonl rows with lognormal output_tokens."""
    rng = random.Random(seed)
    names = ["base"] + [f"p{i}" for i in range(1, len(accuracies))]
    rows: list[dict] = []
    # Shared per-task difficulty shift so task pairing is realistic.
    mu_log = math.log(mean_tokens) - 0.5 * (0.6 ** 2)
    for tid in range(n_tasks):
        task_diff = rng.gauss(0.0, 0.15)
        for s in range(samples_per_task):
            for p, base_acc in zip(names, accuracies):
                eff_acc = min(0.99, max(0.01, base_acc + task_diff))
                corr = int(rng.random() < eff_acc)
                toks = max(64, int(rng.lognormvariate(mu_log, 0.6)))
                rows.append(
                    {
                        "task_id": f"task-{tid:04d}",
                        "sample": s,
                        "seed": tid * 100 + s,
                        "player": p,
                        "correct": corr,
                        "output_tokens": toks,
                        "latency_s": toks / 20.0,
                        "finish_reason": "stop",
                        "gpu": tid % 8,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fixed-time eval regret evaluator and 8xB300 serving simulator."
    )
    parser.add_argument("--outcomes", nargs="+", type=Path, default=[])
    parser.add_argument("--gt", nargs="+", type=Path, default=[])
    parser.add_argument("--eval-util", nargs="+", type=Path, default=[])
    parser.add_argument("--N", default="8", help="Comma-separated N batch counts (e.g. 8,16,32,64)")
    parser.add_argument("--T", default="10,20,30,45,60", help="Comma-separated eval times in minutes")
    parser.add_argument("--opt-T", type=float, default=30.0)
    parser.add_argument(
        "--algos",
        default="uniform,uniform_glr,ttts,lucb,sh",
        help="Comma-separated algo specs (e.g. uniform,lucb:M=16k:S=2:C=1024)",
    )
    parser.add_argument("--replays", type=int, default=2000)
    parser.add_argument("--gt-bootstrap", type=int, default=4000)
    parser.add_argument("--n-gpus", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--validate-live", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=1024)
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic 9-player data")
    args = parser.parse_args()

    curve = (
        ThroughputCurve.from_eval_util(args.eval_util)
        if args.eval_util
        else ThroughputCurve()
    )
    t_list = _parse_float_list(args.T)

    if args.validate_live is not None:
        live_rows = load_outcomes([args.validate_live])
        val = validate_live_run(
            live_rows,
            t_marks_min=t_list,
            curve=curve,
            concurrency=args.concurrency,
            n_gpus=args.n_gpus,
        )
        print(json.dumps(val, indent=2))
        return

    if args.synthetic:
        accs = [0.55, 0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68]
        rows = make_synthetic_outcomes(accs, n_tasks=512, samples_per_task=2, seed=args.seed)
        outcomes_pool = OutcomePool.from_rows(rows)
        gt_pool = outcomes_pool
    else:
        if not args.outcomes:
            parser.error("supply --outcomes FILES (or --synthetic / --validate-live)")
        outcomes_pool = OutcomePool.from_rows(load_outcomes(args.outcomes))
        gt_pool = (
            OutcomePool.from_rows(load_outcomes(args.gt))
            if args.gt
            else outcomes_pool
        )

    n_list = _parse_int_list(args.N)
    algos = [AlgoConfig.parse(x) for x in args.algos.split(",") if x.strip()]
    report = run_benchmark(
        outcomes_pool,
        gt_pool,
        n_list=n_list,
        t_list=t_list,
        opt_t=args.opt_T,
        algos=algos,
        replays=args.replays,
        gt_bootstrap=args.gt_bootstrap,
        curve=curve,
        n_gpus=args.n_gpus,
        seed=args.seed,
        workers=args.workers,
    )

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2))
    md = format_markdown(report)
    if args.out_md is not None:
        args.out_md.write_text(md)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(md)


if __name__ == "__main__":
    main()
