"""Fixed-time regret evaluator and 8xB300 processor-sharing simulator.

Standing goal: minimize regret = P(not crowning the true best batch) at a fixed
eval time budget T (default T in {10, 20, 30, 45, 60} min, optimized at 30 min)
on 8xB300 GPUs with N LoRAs (N in {8, 16, 32, 64}).

Default evaluation uses world-sampling with Common Random Numbers (CRN):
for each replay r, draw a world w_r from the ground-truth Bayesian bootstrap
posterior (Dirichlet weights over tasks, and over samples within tasks), define
best_w = argmax_p acc_{w_r}(p) over batch players (base excluded), then run each
algorithm on tasks sampled from w_r's distribution. Regret = mean_r 1[crown_r != best_w].

Pure Python stdlib (optional numpy acceleration for ground-truth bootstrap).
"""

from __future__ import annotations

import argparse
import bisect
import gzip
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
from typing import Sequence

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


def _open_binary(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def load_outcomes(paths: Sequence[Path | str]) -> list[dict]:
    """Load and concatenate one or more outcomes.jsonl (or .jsonl.gz) files."""
    rows: list[dict] = []
    for p in paths:
        path = Path(p)
        with _open_binary(path) as f:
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
    if s in ("", "none", "inf", "unlimited", "full"):
        return None
    if s.endswith("k"):
        return int(round(float(s[:-1]) * 1024))
    return int(s)


@dataclass(frozen=True)
class OutcomePool:
    """Task-paired pool of recorded (task_id, sample, player) outcomes.

    ``none_policy`` controls explicit handling of ``correct=None`` outcomes
    (grader timeouts/errors or eval request timeouts):
    - ``"drop_task"`` (default): drop any task where any player has ``correct=None``
      so task pairing is preserved without selection bias.
    - ``"wrong"``: count ``correct=None`` as ``0`` (incorrect).
    """

    players: list[str]
    batch_players: list[str]
    base_player: str
    task_ids: list
    # task_records[task_idx][player] -> list of (sample_id, correct_or_None, output_tokens)
    task_records: list[dict[str, list[tuple[int, int | None, int]]]]
    max_samples_per_task: int
    none_policy: str = "drop_task"
    dropped_none_tasks: int = 0

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[dict],
        *,
        base_player: str = "base",
        players_subset: Sequence[str] | None = None,
        none_policy: str = "drop_task",
    ) -> "OutcomePool":
        if none_policy not in ("drop_task", "wrong"):
            raise ValueError(f"unknown none_policy: {none_policy!r} (expected 'drop_task' or 'wrong')")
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
            if corr is None and none_policy == "wrong":
                corr = 0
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
        task_ids: list = []
        task_records: list[dict[str, list[tuple[int, int | None, int]]]] = []
        max_s = 1
        dropped_none = 0
        for tid, tdict in seen_tasks.items():
            if none_policy == "drop_task":
                has_none = any(
                    corr is None
                    for entries in tdict.values()
                    for _, corr, _ in entries
                )
                if has_none:
                    dropped_none += 1
                    continue
            clean: dict[str, list[tuple[int, int | None, int]]] = {}
            for p, entries in tdict.items():
                entries_sorted = sorted(entries, key=lambda x: x[0])
                clean[p] = entries_sorted
                if len(entries_sorted) > max_s:
                    max_s = len(entries_sorted)
            task_ids.append(tid)
            task_records.append(clean)
        return cls(
            players=players,
            batch_players=batch_players,
            base_player=base_player,
            task_ids=task_ids,
            task_records=task_records,
            max_samples_per_task=max_s,
            none_policy=none_policy,
            dropped_none_tasks=dropped_none,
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

    def split_holdout(
        self, gt_fraction: float, *, seed: int = 0
    ) -> tuple["OutcomePool", "OutcomePool"]:
        """Split tasks into disjoint (sim_pool, gt_pool) with ``gt_fraction`` in gt_pool."""
        if not (0.0 < gt_fraction < 1.0):
            raise ValueError("gt_fraction must be in (0, 1)")
        n = len(self.task_ids)
        if n < 2:
            raise ValueError("need at least 2 tasks to split holdout")
        indices = list(range(n))
        random.Random(seed).shuffle(indices)
        n_gt = max(1, min(n - 1, int(round(n * gt_fraction))))
        gt_idx = sorted(indices[:n_gt])
        sim_idx = sorted(indices[n_gt:])

        def _make(idxs: list[int]) -> OutcomePool:
            return OutcomePool(
                players=list(self.players),
                batch_players=list(self.batch_players),
                base_player=self.base_player,
                task_ids=[self.task_ids[i] for i in idxs],
                task_records=[self.task_records[i] for i in idxs],
                max_samples_per_task=self.max_samples_per_task,
            )

        return _make(sim_idx), _make(gt_idx)


# ---------------------------------------------------------------------------
# Part A: Ground truth & world-sampling posterior
# ---------------------------------------------------------------------------


def compute_ground_truth(
    rows_or_pool: Sequence[dict] | OutcomePool,
    *,
    base_player: str = "base",
    bootstrap: int = 4000,
    seed: int = 0,
    tie_threshold: float = 0.10,
) -> dict:
    """Compute per-player accuracy CIs, hierarchical Bayesian-bootstrap P(best), and tie flags.

    Uses Dirichlet(1, ..., 1) Bayesian bootstrap weights over tasks (and over
    samples within each task when S > 1), preserving task/sample pairing across
    all players.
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

    batches = pool.batch_players
    m_batches = len(batches)
    wins = [0] * m_batches

    # Precompute per-task sample-level arrays for hierarchical bootstrap (tasks + samples).
    # For each task t: list of (sample_slot_count, [(j, [c_s0, c_s1, ...])]).
    task_sample_rows: list[tuple[int, list[tuple[int, list[int | None]]]]] = []
    for rec in pool.task_records:
        max_len = 1
        entries_t: list[tuple[int, list[int | None]]] = []
        for j, p in enumerate(batches):
            ent = rec.get(p)
            if ent:
                cs = [c for _, c, _ in ent]
                if len(cs) > max_len:
                    max_len = len(cs)
                entries_t.append((j, cs))
        task_sample_rows.append((max_len, entries_t))

    rng = random.Random(seed)
    expovariate = rng.expovariate
    for _ in range(bootstrap):
        num = [0.0] * m_batches
        den = [0.0] * m_batches
        for max_len, entries_t in task_sample_rows:
            wt = expovariate(1.0)
            if max_len == 1:
                for j, cs in entries_t:
                    v = cs[0]
                    if v is not None:
                        num[j] += wt * v
                        den[j] += wt
            else:
                sw = [expovariate(1.0) for _ in range(max_len)]
                for j, cs in entries_t:
                    s_num = 0.0
                    s_den = 0.0
                    for idx_s, v in enumerate(cs):
                        if v is not None:
                            u = sw[idx_s]
                            s_num += u * v
                            s_den += u
                    if s_den > 0.0:
                        num[j] += wt * (s_num / s_den)
                        den[j] += wt
        # Random tie-break among equal maxima.
        best_j = 0
        best_key = (-1.0, -1.0)
        for j in range(m_batches):
            val = num[j] / den[j] if den[j] > 0.0 else -1.0
            key = (val, rng.random())
            if key > best_key:
                best_key = key
                best_j = j
        wins[best_j] += 1

    p_best = {p: wins[j] / bootstrap for j, p in enumerate(batches)}
    best_player = max(batches, key=lambda p: (p_best[p], per_player_stats[p]["accuracy"]))
    empirical_best = max(batches, key=lambda p: per_player_stats[p]["accuracy"])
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
        "empirical_best": empirical_best,
        "oracle_floor": 1.0 - p_best[empirical_best],
        "ties": ties,
        "is_tie": len(ties) >= 2,
    }


def crown_regret(crowned: str | None, p_best: dict[str, float]) -> float:
    """Secondary metric: posterior expected regret 1 - P_gt(best = crowned)."""
    if crowned is None:
        return 1.0
    return 1.0 - float(p_best.get(crowned, 0.0))


@dataclass(frozen=True)
class SampledWorld:
    """A single world drawn from the ground-truth Bayesian bootstrap posterior."""

    world_id: int
    best_player: str
    task_cdf: list[float]  # cumulative probabilities over tasks in sim/gt pool
    sample_cdfs: list[list[float]]  # per-task cumulative probabilities over recorded samples
    same_pool: bool  # True if sim_pool is gt_pool (draw tasks from task_cdf directly)
    player_acc: dict[str, float]  # per-batch-player mean accuracy in this world


def sample_world(
    gt_pool: OutcomePool,
    sim_pool: OutcomePool,
    *,
    world_id: int,
    seed: int,
) -> SampledWorld:
    """Draw one world w from the GT posterior (Dirichlet over tasks and within-task samples).

    Deterministic from ``(seed, world_id)`` so all algorithms and all T marks
    share the exact same worlds (Common Random Numbers).
    """
    rng = random.Random(seed + world_id * 1_000_003)
    expovariate = rng.expovariate
    n_gt = len(gt_pool.task_ids)
    batches = gt_pool.batch_players
    m_batches = len(batches)

    gt_weights = [expovariate(1.0) for _ in range(n_gt)]
    gt_tot = sum(gt_weights)
    gt_probs = [w / gt_tot for w in gt_weights]

    num = [0.0] * m_batches
    den = [0.0] * m_batches
    gt_sample_cdfs: list[list[float]] = []

    for t, rec in enumerate(gt_pool.task_records):
        wt = gt_probs[t]
        max_len = 1
        for p in batches:
            ent = rec.get(p)
            if ent and len(ent) > max_len:
                max_len = len(ent)
        if max_len == 1:
            gt_sample_cdfs.append([1.0])
            for j, p in enumerate(batches):
                ent = rec.get(p)
                if ent and ent[0][1] is not None:
                    num[j] += wt * ent[0][1]
                    den[j] += wt
        else:
            sw = [expovariate(1.0) for _ in range(max_len)]
            sw_tot = sum(sw)
            sp = [u / sw_tot for u in sw]
            cdf = []
            acc = 0.0
            for u in sp:
                acc += u
                cdf.append(acc)
            cdf[-1] = 1.0
            gt_sample_cdfs.append(cdf)
            for j, p in enumerate(batches):
                ent = rec.get(p)
                if not ent:
                    continue
                s_num = 0.0
                s_den = 0.0
                for idx_s, (_, c, _) in enumerate(ent):
                    if c is not None:
                        u = sp[idx_s]
                        s_num += u * c
                        s_den += u
                if s_den > 0.0:
                    num[j] += wt * (s_num / s_den)
                    den[j] += wt

    best_j = 0
    best_key = (-1.0, -1.0)
    player_acc: dict[str, float] = {}
    for j in range(m_batches):
        val = num[j] / den[j] if den[j] > 0.0 else 0.0
        player_acc[batches[j]] = val
        key = (val if den[j] > 0.0 else -1.0, rng.random())
        if key > best_key:
            best_key = key
            best_j = j
    best_player = batches[best_j]

    same_pool = sim_pool is gt_pool
    if same_pool:
        task_cdf = []
        acc = 0.0
        for p_t in gt_probs:
            acc += p_t
            task_cdf.append(acc)
        task_cdf[-1] = 1.0
        sample_cdfs = gt_sample_cdfs
    else:
        n_sim = len(sim_pool.task_ids)
        sim_w = [expovariate(1.0) for _ in range(n_sim)]
        sim_tot = sum(sim_w)
        task_cdf = []
        acc = 0.0
        for w in sim_w:
            acc += w / sim_tot
            task_cdf.append(acc)
        task_cdf[-1] = 1.0
        sample_cdfs = []
        for rec in sim_pool.task_records:
            max_len = max((len(ent) for ent in rec.values()), default=1)
            if max_len <= 1:
                sample_cdfs.append([1.0])
            else:
                sw = [expovariate(1.0) for _ in range(max_len)]
                sw_tot = sum(sw)
                cdf = []
                acc_s = 0.0
                for u in sw:
                    acc_s += u / sw_tot
                    cdf.append(acc_s)
                cdf[-1] = 1.0
                sample_cdfs.append(cdf)

    return SampledWorld(
        world_id=world_id,
        best_player=best_player,
        task_cdf=task_cdf,
        sample_cdfs=sample_cdfs,
        same_pool=same_pool,
        player_acc=player_acc,
    )


def _binomial_se(p: float, n: int) -> float:
    if n <= 0:
        return 0.0
    return math.sqrt(max(0.0, p * (1.0 - p)) / n)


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

    def max_per_seq_rate(self) -> float:
        """Maximum achievable per-sequence decode rate across the curve."""
        best = 0.0
        for x, y in self.knots:
            if x > 0.0 and y > 0.0:
                best = max(best, y / x)
        return best if best > 0.0 else 1.0

    @classmethod
    def from_eval_util(cls, paths: Sequence[Path | str], *, n_bins: int = 8) -> "ThroughputCurve":
        """Fit a monotone saturating R(n) curve from eval_util.jsonl telemetry."""
        samples: list[tuple[float, float]] = []
        for p in paths:
            path = Path(p)
            with _open_binary(path) as f:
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
        # Group bins by their median running count so duplicate n_running values
        # (e.g. saturated at C=384) are pooled by median rather than taking max.
        grouped: list[tuple[float, list[float]]] = []
        for b in range(bins):
            lo = (b * len(samples)) // bins
            hi = ((b + 1) * len(samples)) // bins
            chunk = samples[lo:hi]
            if not chunk:
                continue
            mx = median(x for x, _ in chunk)
            ys = [y for _, y in chunk]
            if grouped and abs(mx - grouped[-1][0]) < 1e-6:
                grouped[-1][1].extend(ys)
            else:
                grouped.append((mx, ys))
        knots: list[tuple[float, float]] = [(0.0, 0.0)]
        best_y = 0.0
        for mx, ys in grouped:
            my = median(ys)
            best_y = max(best_y, my)
            if mx > knots[-1][0]:
                knots.append((mx, best_y))
            else:
                knots[-1] = (mx, max(knots[-1][1], best_y))
        return cls(knots)

    def with_mtp_k2(self) -> "ThroughputCurve":
        """Apply MTP k=2 speculative-decoding speedup curve calibrated to spec_bench.md + live v1.

        Anchors:
        - C=16  (spec_bench.md tail): 1.705x (8/9 LoRA 3910/2274 + 1/9 base 4996/3137)
        - C=384 (live v1-mtp2-c384-m32k vs g1b): 1.304x (~11.7k vs ~8.97k tok/s/GPU)
        Interpolated log-linearly in concurrency n, floored at 1.15x for large n.
        """
        m16 = (8.0 * (3910.0 / 2274.0) + 1.0 * (4996.0 / 3137.0)) / 9.0
        m384 = 1.304
        span = math.log2(384.0 / 16.0)
        slope = (m384 - m16) / span
        grid = sorted(
            {
                0.0,
                16.0,
                32.0,
                64.0,
                128.0,
                192.0,
                256.0,
                384.0,
                512.0,
                1024.0,
                *(x for x, _ in self.knots),
            }
        )
        new_knots: list[tuple[float, float]] = [(0.0, 0.0)]
        best_y = 0.0
        for x in grid:
            if x <= 0.0:
                continue
            mult = m16 if x <= 16.0 else max(1.15, m16 + slope * math.log2(x / 16.0))
            y = max(best_y, self.total_rate(int(round(x))) * mult)
            best_y = y
            new_knots.append((x, y))
        return ThroughputCurve(new_knots)

    @classmethod
    def mtp_k2_64k_measured(cls) -> "ThroughputCurve":
        """Direct measured MTP k=2 curve at max_tokens=65536 (9 players/GPU, C=320).

        Calibrated to 8 independent GPUs of measured 64k MTP k=2 telemetry:
        - tsarena-v3 (gt-n16, 2 GPUs, 3.2h): 11,027 tok/s median, peak KV 0.859-0.869
        - tsarena-gt64 (6 shards g2..g7, 6.4-7.0h, 58.8k samples): 10,862 tok/s median,
          10,914 mean, peak KV 0.901-0.968 (5/6 shards 11.15-11.21k over 0-30m)
        - n=16  (spec_bench.md tail): 4,030 tok/s/GPU
        - n=258 (gt_n16_eval_util):   9,738 tok/s/GPU
        - n=320 (8-GPU pooled med):  10,890 tok/s/GPU
        - n=384 (extrapolated cap):  11,300 tok/s/GPU
        """
        return cls([(0.0, 0.0), (16.0, 4030.0), (258.0, 9737.7), (320.0, 10890.0), (384.0, 11300.0)])

    def with_lora_count(self, n_loras: int) -> "ThroughputCurve":
        """Scale throughput for distinct active LoRA/player count loaded per GPU.

        Calibrated to live 8xB300 MTP k=2 measurements (C=320):
        - <= 9 players/GPU (8 LoRAs + base): 1.00x (10.8-13.4k tok/s/GPU)
        - 49 players/GPU (max-loras 49):     0.45x (5.5k tok/s/GPU)
        Interpolated linearly in log(n_loras) between 9 and 49, floored at 0.25x.
        """
        factor = lora_throughput_factor(n_loras)
        if factor == 1.0:
            return self
        return ThroughputCurve([(x, y * factor) for x, y in self.knots])


def lora_throughput_factor(n_loras: int) -> float:
    """Throughput multiplier as a function of distinct LoRAs/players served per GPU."""
    if n_loras <= 9:
        return 1.0
    slope = (0.45 - 1.0) / math.log(49.0 / 9.0)
    return max(0.25, 1.0 + slope * math.log(float(n_loras) / 9.0))


@dataclass(frozen=True)
class KVCapacity:
    """Per-GPU KV cache block capacity.

    Measured on B300 with fp8 KV: 13906 blocks x 1056 tokens (attention + mamba
    share block size) -> ~14.68M tokens per GPU. Each running sequence holds
    ``ceil((prompt + generated) / block_size) + mamba_blocks_per_seq`` blocks.
    """

    num_gpu_blocks: int = 13906
    block_size: int = 1056
    mamba_blocks_per_seq: int = 1
    default_prompt_tokens: int = 1024
    enabled: bool = True

    def blocks_for(self, prompt_tokens: int, generated_tokens: float) -> int:
        tot = prompt_tokens + (generated_tokens if generated_tokens > 0.0 else 0.0)
        return max(1, int(math.ceil(tot / self.block_size))) + self.mamba_blocks_per_seq


class _RunningReq:
    __slots__ = (
        "v_start",
        "v_finish",
        "req_id",
        "task_idx",
        "sample_idx",
        "player",
        "correct",
        "work",
        "prompt_tokens",
        "blocks",
        "in_running",
        "cancelled",
    )

    def __init__(
        self,
        v_finish: float,
        req_id: int,
        task_idx: int,
        sample_idx: int,
        player: str,
        correct: int | None,
        work: int,
        prompt_tokens: int = 1024,
    ):
        self.v_start = 0.0
        self.v_finish = v_finish
        self.req_id = req_id
        self.task_idx = task_idx
        self.sample_idx = sample_idx
        self.player = player
        self.correct = correct
        self.work = work
        self.prompt_tokens = prompt_tokens
        self.blocks = 0
        self.in_running = False
        self.cancelled = False


class _GPUServer:
    """Single GPU processor-sharing server using virtual-work min-heap (O(log C))."""

    __slots__ = (
        "gpu_id",
        "capacity",
        "curve",
        "t_last",
        "v_work",
        "n_running",
        "cur_rate",
        "t_next",
        "heap",
        "by_player",
    )

    def __init__(self, gpu_id: int, capacity: int, curve: ThroughputCurve):
        self.gpu_id = gpu_id
        self.capacity = capacity
        self.curve = curve
        self.t_last = 0.0
        self.v_work = 0.0
        self.n_running = 0
        self.cur_rate = 0.0
        self.t_next = float("inf")
        self.heap: list[tuple[float, int, _RunningReq]] = []
        self.by_player: dict[str, list[_RunningReq]] = {}

    def _recompute_next(self) -> None:
        h = self.heap
        while h and h[0][2].cancelled:
            heapq.heappop(h)
        if not h or self.n_running <= 0:
            self.cur_rate = 0.0
            self.t_next = float("inf")
            return
        rate = self.curve.per_seq_rate(self.n_running)
        self.cur_rate = rate
        if rate <= 0.0:
            self.t_next = float("inf")
            return
        rem = h[0][0] - self.v_work
        self.t_next = self.t_last + (rem / rate if rem > 0.0 else 0.0)

    def advance(self, t_now: float) -> None:
        dt = t_now - self.t_last
        if dt > 0.0 and self.n_running > 0:
            self.v_work += dt * self.cur_rate
        self.t_last = t_now

    def next_completion_time(self, t_now: float) -> float:
        return self.t_next

    def add(self, req: _RunningReq, t_now: float) -> None:
        self.advance(t_now)
        req.v_finish = self.v_work + float(req.work)
        self.n_running += 1
        heapq.heappush(self.heap, (req.v_finish, req.req_id, req))
        self.by_player.setdefault(req.player, []).append(req)
        self._recompute_next()

    def pop_completed(self, t_now: float) -> _RunningReq | None:
        self.advance(t_now)
        h = self.heap
        while h and h[0][2].cancelled:
            heapq.heappop(h)
        if not h:
            self._recompute_next()
            return None
        _, _, req = heapq.heappop(h)
        req.cancelled = True
        self.n_running -= 1
        self._recompute_next()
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
        if freed:
            self._recompute_next()
        return freed


class _FCFSServer:
    """Single GPU FCFS-preemptive priority server (prio=long) with slot capacity C.

    Admits up to ``capacity`` requests so aggregate throughput is ``R(n_running)``,
    and allocates that decode rate strictly to the oldest ``m`` requests first
    (where ``m = min(n_running, ceil(R(n_running) / r_max))`` so no sequence
    exceeds ``r_max = curve.max_per_seq_rate()``). Newer requests wait in FIFO
    order until older ones complete or are cancelled.
    """

    __slots__ = (
        "gpu_id",
        "capacity",
        "curve",
        "r_max",
        "t_last",
        "v_work",
        "n_running",
        "n_active",
        "cur_rate",
        "t_next",
        "heap",
        "waiting",
        "by_player",
    )

    def __init__(self, gpu_id: int, capacity: int, curve: ThroughputCurve):
        self.gpu_id = gpu_id
        self.capacity = capacity
        self.curve = curve
        self.r_max = curve.max_per_seq_rate()
        self.t_last = 0.0
        self.v_work = 0.0
        self.n_running = 0
        self.n_active = 0
        self.cur_rate = 0.0
        self.t_next = float("inf")
        self.heap: list[tuple[float, int, _RunningReq]] = []
        self.waiting: deque[_RunningReq] = deque()
        self.by_player: dict[str, list[_RunningReq]] = {}

    def _target_active(self) -> int:
        if self.n_running <= 0:
            return 0
        tot_r = self.curve.total_rate(self.n_running)
        if tot_r <= 0.0 or self.r_max <= 0.0:
            return self.n_running
        return min(self.n_running, max(1, int(math.ceil(tot_r / self.r_max))))

    def _promote_waiting(self) -> None:
        target = self._target_active()
        while self.n_active < target and self.waiting:
            req = self.waiting.popleft()
            if req.cancelled:
                continue
            req.v_finish = self.v_work + float(req.work)
            heapq.heappush(self.heap, (req.v_finish, req.req_id, req))
            self.n_active += 1

    def _recompute_next(self) -> None:
        self._promote_waiting()
        h = self.heap
        while h and h[0][2].cancelled:
            heapq.heappop(h)
        if not h or self.n_active <= 0:
            self.cur_rate = 0.0
            self.t_next = float("inf")
            return
        rate = self.curve.total_rate(self.n_running) / self.n_active
        self.cur_rate = rate
        if rate <= 0.0:
            self.t_next = float("inf")
            return
        rem = h[0][0] - self.v_work
        self.t_next = self.t_last + (rem / rate if rem > 0.0 else 0.0)

    def advance(self, t_now: float) -> None:
        dt = t_now - self.t_last
        if dt > 0.0 and self.n_active > 0:
            self.v_work += dt * self.cur_rate
        self.t_last = t_now

    def next_completion_time(self, t_now: float) -> float:
        return self.t_next

    def add(self, req: _RunningReq, t_now: float) -> None:
        self.advance(t_now)
        self.n_running += 1
        self.by_player.setdefault(req.player, []).append(req)
        self.waiting.append(req)
        self._recompute_next()

    def pop_completed(self, t_now: float) -> _RunningReq | None:
        self.advance(t_now)
        h = self.heap
        while h and h[0][2].cancelled:
            heapq.heappop(h)
        if not h:
            self._recompute_next()
            return None
        _, _, req = heapq.heappop(h)
        req.cancelled = True
        self.n_running -= 1
        self.n_active -= 1
        self._recompute_next()
        return req

    def cancel_player(self, player: str, t_now: float) -> int:
        reqs = self.by_player.pop(player, None)
        if not reqs:
            return 0
        self.advance(t_now)
        freed = 0
        for req in reqs:
            if not req.cancelled:
                was_active = req.v_finish > 0.0
                req.cancelled = True
                self.n_running -= 1
                if was_active:
                    self.n_active -= 1
                freed += 1
        if freed:
            self._recompute_next()
        return freed


class _KVGPUServer:
    """Single GPU server with KV block capacity, recompute preemption, and priority scheduling.

    - ``n_admitted`` (running + waiting) is capped at ``capacity`` (max-num-seqs).
    - ``n_running`` is additionally capped by ``kv.num_gpu_blocks``: each running
      sequence holds ``ceil((prompt + generated) / block_size) + 1`` blocks.
    - Decode throughput is ``R(n_running)`` (per-seq rate ``R(n_running)/n_running``).
    - When KV blocks are exhausted as running sequences grow, vLLM preempts the
      lowest-priority running sequence (recompute: discards generated tokens,
      frees its KV blocks, and returns it to the waiting priority queue).
    - Priority modes:
      - ``none``: FIFO admission; preempts newest running request (max ``req_id``).
      - ``task``: lowest ``(task_idx, sample_idx, req_id)`` admitted first;
        preempts highest ``(task_idx, sample_idx, req_id)`` (lowest-priority task).
      - ``long``: oldest ``req_id`` admitted first; preempts newest ``req_id``.
    """

    __slots__ = (
        "gpu_id",
        "capacity",
        "curve",
        "kv",
        "prio",
        "t_last",
        "v_work",
        "n_running",
        "n_admitted",
        "blocks_used",
        "peak_blocks_used",
        "preemptions",
        "cur_rate",
        "t_next",
        "v_last_kv",
        "v_next_kv",
        "running_set",
        "comp_heap",
        "waiting_heap",
        "by_player",
    )

    def __init__(
        self,
        gpu_id: int,
        capacity: int,
        curve: ThroughputCurve,
        kv: KVCapacity,
        prio: str = "none",
    ):
        self.gpu_id = gpu_id
        self.capacity = capacity
        self.curve = curve
        self.kv = kv
        self.prio = prio
        self.t_last = 0.0
        self.v_work = 0.0
        self.n_running = 0
        self.n_admitted = 0
        self.blocks_used = 0
        self.peak_blocks_used = 0
        self.preemptions = 0
        self.cur_rate = 0.0
        self.t_next = float("inf")
        self.v_last_kv = 0.0
        self.v_next_kv = float("inf")
        self.running_set: list[_RunningReq] = []
        self.comp_heap: list[tuple[float, int, _RunningReq]] = []
        self.waiting_heap: list[tuple[tuple, _RunningReq]] = []
        self.by_player: dict[str, list[_RunningReq]] = {}

    def _prio_key(self, req: _RunningReq) -> tuple:
        if self.prio == "task":
            return (req.task_idx, req.sample_idx, req.req_id)
        return (req.req_id,)

    def _sync_kv_and_preempt(self) -> None:
        """Recompute KV blocks for all running sequences; preempt lowest-priority if over cap."""
        if not self.kv.enabled or not self.running_set:
            self.v_last_kv = self.v_work
            return
        v = self.v_work
        self.v_last_kv = v
        bs = self.kv.block_size
        mb = self.kv.mamba_blocks_per_seq
        tot = 0
        alive: list[_RunningReq] = []
        for r in self.running_set:
            if r.cancelled or not r.in_running:
                continue
            gen = v - r.v_start
            if gen < 0.0:
                gen = 0.0
            b = int(math.ceil((r.prompt_tokens + gen) / bs))
            if b < 1:
                b = 1
            b += mb
            r.blocks = b
            tot += b
            alive.append(r)
        self.running_set = alive
        self.n_running = len(alive)
        self.blocks_used = tot
        if tot > self.peak_blocks_used:
            self.peak_blocks_used = min(tot, self.kv.num_gpu_blocks)

        cap_blocks = self.kv.num_gpu_blocks
        if self.blocks_used > cap_blocks and len(self.running_set) > 1:
            self.running_set.sort(key=self._prio_key)
            while self.blocks_used > cap_blocks and len(self.running_set) > 1:
                victim = self.running_set.pop()
                self.blocks_used -= victim.blocks
                victim.in_running = False
                victim.blocks = 0
                victim.v_start = 0.0
                victim.v_finish = 0.0
                self.n_running -= 1
                self.preemptions += 1
                heapq.heappush(self.waiting_heap, (self._prio_key(victim), victim))

    def _admit_waiting(self) -> None:
        """Admit highest-priority waiting requests that fit in capacity & KV blocks."""
        cap_blocks = self.kv.num_gpu_blocks
        kv_on = self.kv.enabled
        wh = self.waiting_heap
        while wh and self.n_running < self.capacity:
            _, req = wh[0]
            if req.cancelled or req.in_running:
                heapq.heappop(wh)
                continue
            start_b = self.kv.blocks_for(req.prompt_tokens, 0.0) if kv_on else 0
            if kv_on and self.blocks_used + start_b > cap_blocks:
                break
            if kv_on and self.preemptions > 0 and self.blocks_used + start_b + max(8, start_b) > cap_blocks:
                break
            heapq.heappop(wh)
            req.in_running = True
            req.v_start = self.v_work
            req.v_finish = self.v_work + float(req.work)
            req.blocks = start_b
            self.running_set.append(req)
            self.n_running += 1
            self.blocks_used += start_b
            if self.blocks_used > self.peak_blocks_used:
                self.peak_blocks_used = min(self.blocks_used, cap_blocks)
            heapq.heappush(self.comp_heap, (req.v_finish, req.req_id, req))

    def _recompute_next(self) -> None:
        self._admit_waiting()
        ch = self.comp_heap
        while ch and (ch[0][2].cancelled or not ch[0][2].in_running):
            heapq.heappop(ch)
        if not ch or self.n_running <= 0:
            self.cur_rate = 0.0
            self.t_next = float("inf")
            self.v_next_kv = float("inf")
            return
        rate = self.curve.per_seq_rate(self.n_running)
        self.cur_rate = rate
        if rate <= 0.0:
            self.t_next = float("inf")
            self.v_next_kv = float("inf")
            return
        rem_comp = ch[0][0] - self.v_work
        if rem_comp < 0.0:
            rem_comp = 0.0

        if self.kv.enabled:
            free_b = self.kv.num_gpu_blocks - self.blocks_used
            if free_b <= 0:
                kv_step = 0.5 * self.kv.block_size
            else:
                # Cap sync interval at 2 blocks/seq so peak KV tracking stays
                # accurate even at low concurrency (e.g. C=128) where free_b is large.
                safe_blocks_per_seq = max(0.5, min(2.0, (free_b / self.n_running) * 0.85))
                kv_step = safe_blocks_per_seq * self.kv.block_size
            self.v_next_kv = self.v_last_kv + kv_step
            rem_kv = self.v_next_kv - self.v_work
            if rem_kv < 0.0:
                rem_kv = 0.0
            rem = rem_comp if rem_comp <= rem_kv else rem_kv
        else:
            self.v_next_kv = float("inf")
            rem = rem_comp
        self.t_next = self.t_last + rem / rate

    def sync_kv(self, t_now: float) -> None:
        """Advance to ``t_now`` and refresh KV block usage / peak tracking."""
        self.advance(t_now)
        self._sync_kv_and_preempt()
        self._recompute_next()

    def advance(self, t_now: float) -> None:
        dt = t_now - self.t_last
        if dt > 0.0 and self.n_running > 0:
            self.v_work += dt * self.cur_rate
        self.t_last = t_now

    def next_completion_time(self, t_now: float) -> float:
        return self.t_next

    def add(self, req: _RunningReq, t_now: float) -> None:
        self.advance(t_now)
        if self.v_work + 1e-6 >= self.v_next_kv:
            self._sync_kv_and_preempt()
        self.n_admitted += 1
        self.by_player.setdefault(req.player, []).append(req)
        heapq.heappush(self.waiting_heap, (self._prio_key(req), req))
        self._recompute_next()

    def pop_completed(self, t_now: float) -> _RunningReq | None:
        self.advance(t_now)
        if self.v_work + 1e-6 >= self.v_next_kv:
            self._sync_kv_and_preempt()
        ch = self.comp_heap
        while ch and (ch[0][2].cancelled or not ch[0][2].in_running):
            heapq.heappop(ch)
        if not ch:
            self._recompute_next()
            return None
        if ch[0][0] > self.v_work + 1e-6:
            self._recompute_next()
            return None
        _, _, req = heapq.heappop(ch)
        req.cancelled = True
        req.in_running = False
        self.blocks_used = max(0, self.blocks_used - req.blocks)
        req.blocks = 0
        self.n_running -= 1
        self.n_admitted -= 1
        self._recompute_next()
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
                self.n_admitted -= 1
                if req.in_running:
                    req.in_running = False
                    self.n_running -= 1
                    self.blocks_used = max(0, self.blocks_used - req.blocks)
                    req.blocks = 0
                freed += 1
        if freed:
            if self.v_work + 1e-6 >= self.v_next_kv:
                self._sync_kv_and_preempt()
            self._recompute_next()
        return freed


class ResampledEpisode:
    """CRN resampled (task, sample, player) episode drawn from a SampledWorld."""

    def __init__(
        self,
        pool: OutcomePool,
        *,
        seed: int,
        world: SampledWorld | None = None,
        max_tokens: int | None = None,
    ):
        self.pool = pool
        self.world = world
        self.max_tokens = max_tokens
        self._rng = random.Random(seed)
        self._task_map: dict[int, int] = {}
        self._sample_map: dict[tuple[int, int], int] = {}
        self._n_pool_tasks = len(pool.task_ids)
        self.resampled_extra_samples = False

    def _draw_task(self, task_idx: int) -> int:
        src = self._task_map.get(task_idx)
        if src is not None:
            return src
        if self.world is not None:
            u = self._rng.random()
            src = bisect.bisect_left(self.world.task_cdf, u)
            if src >= self._n_pool_tasks:
                src = self._n_pool_tasks - 1
        else:
            src = self._rng.randrange(self._n_pool_tasks)
        self._task_map[task_idx] = src
        return src

    def lookup(
        self,
        task_idx: int,
        sample_idx: int,
        player: str,
        *,
        max_tokens_override: int | None = None,
        use_override: bool = False,
    ) -> tuple[int | None, int]:
        """Return (correct_or_None, work_tokens) for (task_idx, sample_idx, player)."""
        src_task = self._draw_task(task_idx)
        rec = self.pool.task_records[src_task]
        entries = rec.get(player)
        if not entries:
            return None, 1
        n_ent = len(entries)

        if sample_idx >= n_ent:
            self.resampled_extra_samples = True

        key = (task_idx, sample_idx)
        s_idx = self._sample_map.get(key)
        if s_idx is None:
            if self.world is not None and src_task < len(self.world.sample_cdfs):
                cdf = self.world.sample_cdfs[src_task]
                s_idx = bisect.bisect_left(cdf, self._rng.random())
                if s_idx >= len(cdf):
                    s_idx = len(cdf) - 1
            else:
                s_idx = self._rng.randrange(max(1, self.pool.max_samples_per_task))
            self._sample_map[key] = s_idx

        _, corr, toks = entries[s_idx % n_ent]
        cap = max_tokens_override if use_override else self.max_tokens
        if cap is not None and toks > cap:
            return 0, cap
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

    def on_time(self, t_now: float) -> list[str]:
        """Optional time-triggered transition (e.g. two-stage screening -> Stage 2)."""
        return []

    def current_max_tokens(self) -> tuple[bool, int | None]:
        """Return (use_override, max_tokens_cap) for newly pulled requests."""
        return False, None

    def done(self) -> bool:
        return False

    def paired_complete_count(self) -> int:
        return 0

    def crown(self) -> str:
        raise NotImplementedError


class _PairedStatsMixin:
    """Tracks per-(task_idx, sample_idx) paired discordant wins with unbiased random tie-break."""

    def _init_stats(self, players: list[str], base_player: str, seed: int) -> None:
        self.players = list(players)
        self.base_player = base_player
        self._has_base = base_player in self.players
        self.batch_players = [p for p in self.players if p != base_player]
        self._rng = random.Random(seed)
        # Unbiased per-replay random tie-break key (no player-index bias).
        self._tie_key = {p: self._rng.random() for p in self.batch_players}
        self._wins: dict[str, dict[str, int]] = {
            p: {q: 0 for q in self.players if q != p} for p in self.players
        }
        self._pair_obs: dict[tuple[int, int], dict[str, int | None]] = {}
        self._pair_toks: dict[tuple[int, int], dict[str, int]] = {}
        self._done_tok_corr: list[tuple[int, int]] = []
        self._inflight_progress: dict[tuple[int, int], dict[str, float]] = {}
        self.score_mode: str = "bt"
        self._correct_sum: dict[str, int] = {p: 0 for p in self.players}
        self._valid_cnt: dict[str, int] = {p: 0 for p in self.players}
        self._paired_units_done = 0

    def record_tokens(
        self, task_idx: int, sample_idx: int, player: str, correct: int | None, output_tokens: int
    ) -> None:
        if output_tokens <= 0:
            return
        key = (task_idx, sample_idx)
        tmap = self._pair_toks.setdefault(key, {})
        if player not in tmap:
            tmap[player] = int(output_tokens)
            if correct is not None and player != self.base_player:
                self._done_tok_corr.append((int(output_tokens), int(correct)))

    def set_inflight(self, inflight: dict[tuple[int, int], dict[str, float]]) -> None:
        self._inflight_progress = inflight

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
            key = (adv, acc, self._tie_key[p])
            if best_key is None or key > best_key:
                best_key = key
                best_p = p
        return best_p

    def _paired_complete_keys(self, active: Sequence[str], obs_map: dict | None = None) -> list[tuple[int, int]]:
        """Return (task_idx, sample_idx) keys with valid (non-None) outcomes for EVERY still-active batch player."""
        cands = [p for p in active if p != self.base_player]
        if not cands:
            return []
        src = self._pair_obs if obs_map is None else obs_map
        return [key for key, obs in src.items() if all(obs.get(p) is not None for p in cands)]

    def _solve_weighted_lfe(
        self,
        cands: list[str],
        task_rows: list[list[tuple[str, float, float]]],
        *,
        ridge: float = 0.5,
        iters: int = 15,
    ) -> dict[str, float]:
        """Weighted linear task-fixed-effects via alternating projections."""
        theta = {p: 0.0 for p in cands}
        if not task_rows:
            return theta
        for _ in range(iters):
            p_num = {p: 0.0 for p in cands}
            p_den = {p: ridge for p in cands}
            for row in task_rows:
                w_sum = 0.0
                r_sum = 0.0
                for p, y, w in row:
                    w_sum += w
                    r_sum += w * (y - theta[p])
                b_t = r_sum / w_sum if w_sum > 0.0 else 0.0
                for p, y, w in row:
                    p_num[p] += w * (y - b_t)
                    p_den[p] += w
            for p in cands:
                theta[p] = p_num[p] / p_den[p]
            mean_th = sum(theta.values()) / len(cands)
            for p in cands:
                theta[p] -= mean_th
        return theta

    def _estimate_tok_beta(
        self, cands: list[str], keys: list[tuple[int, int]], src: dict
    ) -> float:
        """Online within-task OLS slope of correct on (output_tokens / 65536)."""
        num = 0.0
        den = 1.0  # ridge prior toward 0
        for key in keys:
            obs = src[key]
            tmap = self._pair_toks.get(key)
            if not tmap:
                continue
            xs = []
            ys = []
            for p in cands:
                v = obs.get(p)
                t = tmap.get(p)
                if v is not None and t is not None:
                    xs.append(t / 65536.0)
                    ys.append(float(v))
            if len(xs) < 2:
                continue
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            for x, y in zip(xs, ys):
                dx = x - mx
                num += dx * (y - my)
                den += dx * dx
        beta = num / den
        return max(-0.5, min(0.5, beta))

    def _crown_scored(
        self, cands: list[str], src: dict, mode: str
    ) -> str:
        """Pluggable scoring rules targeting mean accuracy."""
        complete_keys = self._paired_complete_keys(cands, src)

        if mode == "mean":
            if complete_keys:
                pc_corr = {p: 0 for p in cands}
                for key in complete_keys:
                    obs = src[key]
                    for p in cands:
                        pc_corr[p] += int(obs[p])
                return max(cands, key=lambda p: (pc_corr[p], self._tie_key[p]))
            return max(
                cands,
                key=lambda p: (
                    round(self._correct_sum[p] / max(1, self._valid_cnt[p]), 10),
                    self._tie_key[p],
                ),
            )

        if mode == "tok":
            if complete_keys:
                beta = self._estimate_tok_beta(cands, complete_keys, src)
                scores = {p: 0.0 for p in cands}
                for key in complete_keys:
                    obs = src[key]
                    tmap = self._pair_toks.get(key, {})
                    xs = [tmap.get(p, 0) / 65536.0 for p in cands]
                    mx = sum(xs) / len(cands)
                    for p, x in zip(cands, xs):
                        scores[p] += float(obs[p]) + 0.5 * beta * (x - mx)
                return max(cands, key=lambda p: (round(scores[p], 10), self._tie_key[p]))
            return self._crown_scored(cands, src, "mean")

        if mode == "lfe":
            task_rows: list[list[tuple[str, float, float]]] = []
            for key, obs in src.items():
                row = [(p, float(obs[p]), 1.0) for p in cands if obs.get(p) is not None]
                if len(row) >= 2:
                    task_rows.append(row)
            if task_rows:
                theta = self._solve_weighted_lfe(cands, task_rows, ridge=0.5)
                return max(cands, key=lambda p: (round(theta[p], 10), self._tie_key[p]))
            return self._crown_scored(cands, src, "mean")

        if mode in ("surv", "surv1", "surv1b", "surv_tok"):
            w_cens = 1.0 if mode in ("surv1", "surv1b") else 0.5
            include_base = mode == "surv1b" and self._has_base and self.base_player not in cands
            lfe_players = ([self.base_player, *cands] if include_base else list(cands))
            # Build online empirical tail accuracy curve P(correct | toks >= g).
            done = self._done_tok_corr
            if done:
                done_sorted = sorted(done, key=lambda x: x[0])
                m_done = len(done_sorted)
                toks_arr = [x[0] for x in done_sorted]
                suf_corr = [0] * (m_done + 1)
                for idx in range(m_done - 1, -1, -1):
                    suf_corr[idx] = suf_corr[idx + 1] + done_sorted[idx][1]
                mu_0 = suf_corr[0] / m_done
            else:
                toks_arr = []
                suf_corr = [0]
                m_done = 0
                mu_0 = 0.5

            def _delta_g(g: float) -> float:
                if m_done < 20 or g <= 0.0:
                    return 0.0
                idx = bisect.bisect_left(toks_arr, g)
                n_ge = m_done - idx
                c_ge = suf_corr[idx]
                p_tail = (c_ge + 20.0 * mu_0) / (n_ge + 20.0)
                return p_tail - mu_0

            use_tok = mode == "surv_tok"
            beta = 0.0
            if use_tok:
                all_keys = [k for k, o in src.items() if sum(1 for p in lfe_players if o.get(p) is not None) >= 2]
                beta = self._estimate_tok_beta(lfe_players, all_keys, src)

            inflight = self._inflight_progress
            task_rows = []
            for key, obs in src.items():
                done_vals = [(p, float(obs[p])) for p in lfe_players if obs.get(p) is not None]
                if len(done_vals) < 2:
                    continue
                n_d = len(done_vals)
                mu_t = (sum(v for _, v in done_vals) + mu_0) / (n_d + 1.0)
                inf_t = inflight.get(key)
                tmap = self._pair_toks.get(key) if use_tok else None
                if use_tok and tmap:
                    xs_map = {}
                    for p, _ in done_vals:
                        if p in tmap:
                            xs_map[p] = tmap[p] / 65536.0
                    mx = sum(xs_map.values()) / len(xs_map) if xs_map else 0.0
                else:
                    xs_map = {}
                    mx = 0.0
                row: list[tuple[str, float, float]] = []
                for p, y in done_vals:
                    if use_tok and p in xs_map:
                        y_adj = y + 0.5 * beta * (xs_map[p] - mx)
                    else:
                        y_adj = y
                    row.append((p, y_adj, 1.0))
                if inf_t:
                    for p in lfe_players:
                        if obs.get(p) is None and p in inf_t:
                            g = inf_t[p]
                            if g > 0.0:
                                y_imp = min(1.0, max(0.0, mu_t + _delta_g(g)))
                                row.append((p, y_imp, w_cens))
                task_rows.append(row)
            if task_rows:
                theta = self._solve_weighted_lfe(lfe_players, task_rows, ridge=0.5)
                return max(cands, key=lambda p: (round(theta[p], 10), self._tie_key[p]))
            return self._crown_scored(cands, src, "mean")

        raise ValueError(f"unknown score_mode: {mode}")

    def _crown_bt(self, candidates: Sequence[str], obs_map: dict | None = None) -> str:
        """Paired-complete crowning (or pluggable ``self.score_mode`` estimator)."""
        cands = [p for p in candidates if p != self.base_player]
        if not cands:
            cands = list(self.batch_players)
        src = self._pair_obs if obs_map is None else obs_map
        mode = getattr(self, "score_mode", "bt")
        if mode != "bt":
            return self._crown_scored(cands, src, mode)
        complete_keys = self._paired_complete_keys(cands, src)

        if complete_keys:
            # Every player in cands answered every key in complete_keys (symmetric & uncensored).
            pc_wins = {p: {q: 0 for q in cands if q != p} for p in cands}
            pc_corr = {p: 0 for p in cands}
            pc_cnt = {p: 0 for p in cands}
            m = len(cands)
            for key in complete_keys:
                obs = src[key]
                vals = [obs[p] for p in cands]
                for i in range(m):
                    vi = vals[i]
                    if vi is None:
                        continue
                    pi = cands[i]
                    pc_corr[pi] += vi
                    pc_cnt[pi] += 1
                    for j in range(i + 1, m):
                        vj = vals[j]
                        if vj is None:
                            continue
                        if vi > vj:
                            pc_wins[pi][cands[j]] += 1
                        elif vj > vi:
                            pc_wins[cands[j]][pi] += 1
            has_disc = any(sum(pc_wins[p].values()) > 0 for p in cands)
            if has_disc and len(cands) >= 2:
                theta, _ = duel.bt_laplace(pc_wins, cands, ridge=0.05)
                idx_map = {p: i for i, p in enumerate(cands)}
                return max(
                    cands,
                    key=lambda p: (
                        round(theta[idx_map[p]], 10),
                        round(pc_corr[p] / max(1, pc_cnt[p]), 10),
                        self._tie_key[p],
                    ),
                )
            return max(
                cands,
                key=lambda p: (
                    round(pc_corr[p] / max(1, pc_cnt[p]), 10),
                    self._tie_key[p],
                ),
            )

        # Fallback when 0 paired-complete units exist yet.
        has_disc = any(sum(self._wins[p].values()) > 0 for p in cands)
        if has_disc:
            theta, _ = duel.bt_laplace(self._wins, self.players, ridge=0.05)
            idx_map = {p: i for i, p in enumerate(self.players)}
            return max(
                cands,
                key=lambda p: (
                    round(theta[idx_map[p]], 10),
                    round(self._correct_sum[p] / max(1, self._valid_cnt[p]), 10),
                    self._tie_key[p],
                ),
            )
        return max(
            cands,
            key=lambda p: (
                round(self._correct_sum[p] / max(1, self._valid_cnt[p]), 10),
                self._tie_key[p],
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
        self.skip_base = False

    def done(self) -> bool:
        return self._done

    def pull(self, n: int) -> list[tuple[int, int, str]]:
        if self._done or n <= 0:
            return []
        active = self.batch_players if self.skip_base else self.players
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

    def paired_complete_count(self) -> int:
        return len(self._paired_complete_keys(self.batch_players))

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

    def paired_complete_count(self) -> int:
        return len(self._paired_complete_keys(self._surviving))

    def crown(self) -> str:
        return self._crown_bt(self._surviving)


class TTTSPolicy(_PairedStatsMixin, EvalPolicy):
    """Top-Two Thompson Sampling over paired discordant BT (reusing duel.bt_laplace)."""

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
        self._cov = [
            [20.0 if i == j else 0.0 for j in range(len(self.players))]
            for i in range(len(self.players))
        ]
        self._since_update = 0
        self._update_every = max(128, 32 * len(self.players))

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
            min_tasks = max(16, math.ceil(n / max(1, len(wave_players) * self.samples_per_task)))
            for _ in range(min_tasks):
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

    def paired_complete_count(self) -> int:
        return len(self._paired_complete_keys(self._surviving))

    def crown(self) -> str:
        return self._crown_bt(self._surviving)


class SuccessiveHalvingPolicy(_PairedStatsMixin, EvalPolicy):
    """Wave-based successive halving with configurable reduction factor ``eta`` (2 or 3)."""

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        eta: float = 2.0,
        base_wave_tasks: int = 64,
        min_survivors: int = 2,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.eta = max(1.5, float(eta))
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

        theta, _ = duel.bt_laplace(self._wins, self.players, ridge=0.05, max_iters=15)
        idx_map = {p: i for i, p in enumerate(self.players)}
        ranked = sorted(
            self._surviving,
            key=lambda p: (
                -round(theta[idx_map[p]], 10),
                -round(self._correct_sum[p] / max(1, self._valid_cnt[p]), 10),
                -self._tie_key[p],
            ),
        )
        keep_n = max(self.min_survivors, math.ceil(len(ranked) / self.eta))
        kept_set = set(ranked[:keep_n])
        eliminated = [p for p in self._surviving if p not in kept_set]
        self._surviving = [p for p in self._surviving if p in kept_set]
        if eliminated:
            elim_set = set(eliminated)
            self._pending = deque(r for r in self._pending if r[2] not in elim_set)
        self._round += 1
        self._round_start_units = self._paired_units_done
        self._round_target_units = int(round(self._round_target_units * self.eta))
        return eliminated

    def paired_complete_count(self) -> int:
        return len(self._paired_complete_keys(self._surviving))

    def crown(self) -> str:
        return self._crown_bt(self._surviving)


class TwoStagePolicy(_PairedStatsMixin, EvalPolicy):
    """Two-stage screening: screen all players with cap M1 for fraction f of T, then top-k at M2 (full)."""

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        stage1_max_tokens: int = 16384,
        stage2_max_tokens: int | None = None,
        stage1_frac: float = 0.4,
        top_k: int = 2,
        time_limit_s: float = 1800.0,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.stage1_max_tokens = int(stage1_max_tokens)
        self.stage2_max_tokens = stage2_max_tokens
        self.switch_time_s = max(1.0, float(stage1_frac) * float(time_limit_s))
        self.top_k = max(1, min(int(top_k), len(self.batch_players)))
        self._stage = 1
        self._surviving = list(self.batch_players)
        self._pending: deque[tuple[int, int, str]] = deque()
        self._next_task = 0
        # Stage 2 maintains fresh paired full-length statistics for clean crowning.
        self._s2_wins: dict[str, dict[str, int]] = {
            p: {q: 0 for q in self.players if q != p} for p in self.players
        }
        self._s2_obs: dict[tuple[int, int], dict[str, int | None]] = {}
        self._s2_corr: dict[str, int] = {p: 0 for p in self.players}
        self._s2_cnt: dict[str, int] = {p: 0 for p in self.players}
        self._s2_start_task = 0

    def current_max_tokens(self) -> tuple[bool, int | None]:
        if self._stage == 1:
            return True, self.stage1_max_tokens
        return True, self.stage2_max_tokens

    def _active_players(self) -> list[str]:
        if self._has_base:
            return [self.base_player, *self._surviving]
        return list(self._surviving)

    def on_time(self, t_now: float) -> list[str]:
        if self._stage != 1 or t_now < self.switch_time_s:
            return []
        self._stage = 2
        # Rank all batch players from Stage 1 and keep top-k.
        has_disc = any(sum(self._wins[p].values()) > 0 for p in self.batch_players)
        if has_disc:
            theta, _ = duel.bt_laplace(self._wins, self.players, ridge=0.05, max_iters=15)
            idx_map = {p: i for i, p in enumerate(self.players)}
            ranked = sorted(
                self.batch_players,
                key=lambda p: (
                    -round(theta[idx_map[p]], 10),
                    -round(self._correct_sum[p] / max(1, self._valid_cnt[p]), 10),
                    -self._tie_key[p],
                ),
            )
        else:
            ranked = sorted(
                self.batch_players,
                key=lambda p: (
                    -round(self._correct_sum[p] / max(1, self._valid_cnt[p]), 10),
                    -self._tie_key[p],
                ),
            )
        kept = set(ranked[: self.top_k])
        eliminated = [p for p in self._surviving if p not in kept]
        self._surviving = [p for p in self._surviving if p in kept]
        self._pending.clear()
        self._s2_start_task = self._next_task
        return eliminated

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
        if self._stage == 2 and task_idx >= self._s2_start_task:
            key = (task_idx, sample_idx)
            obs = self._s2_obs.setdefault(key, {})
            if player not in obs:
                if correct is not None:
                    self._s2_corr[player] += correct
                    self._s2_cnt[player] += 1
                    for other, oval in obs.items():
                        if oval is None:
                            continue
                        if correct > oval:
                            self._s2_wins[player][other] += 1
                        elif oval > correct:
                            self._s2_wins[other][player] += 1
                obs[player] = correct
        return []

    def paired_complete_count(self) -> int:
        if self._stage == 2:
            s2_pc = len(self._paired_complete_keys(self._surviving, self._s2_obs))
            if s2_pc > 0:
                return s2_pc
        return len(self._paired_complete_keys(self._surviving))

    def crown(self) -> str:
        # Prefer Stage 2 paired-complete full-length evidence if available.
        if self._stage == 2 and self._paired_complete_keys(self._surviving, self._s2_obs):
            return self._crown_bt(self._surviving, obs_map=self._s2_obs)
        return self._crown_bt(self._surviving)


class ElimPolicy(_PairedStatsMixin, EvalPolicy):
    """Gentle confidence-based sequential elimination on paired-complete tasks.

    Runs task-major uniform over surviving players. Once at least
    ``min_paired_units`` paired-complete tasks accumulate among survivors,
    eliminates any player trailing the current leader by ``>= z_elim`` McNemar
    standard errors (with at least 20 discordant pairs), cancelling its
    in-flight requests while retaining all prior paired data among survivors.
    """

    def __init__(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        samples_per_task: int = 1,
        z_elim: float = 1.65,
        min_paired_units: int = 128,
        min_survivors: int = 2,
        skip_base: bool = False,
        seed: int = 0,
    ):
        self._init_stats(players, base_player, seed)
        self.samples_per_task = max(1, int(samples_per_task))
        self.z_elim = float(z_elim)
        self.min_paired_units = int(min_paired_units)
        self.min_survivors = max(2, int(min_survivors))
        self.skip_base = bool(skip_base)
        self._surviving: list[str] = list(self.batch_players)
        self._pending: deque[tuple[int, int, str]] = deque()
        self._next_task = 0
        self._since_check = 0
        self._check_every = max(96, 12 * len(self.players))

    def _active_players(self) -> list[str]:
        if self._has_base and not self.skip_base:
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
        self._since_check += 1
        if self._since_check < self._check_every or len(self._surviving) <= self.min_survivors:
            return []
        self._since_check = 0
        pc_keys = self._paired_complete_keys(self._surviving)
        if len(pc_keys) < self.min_paired_units:
            return []

        # Compute paired-complete score per survivor to identify current leader.
        pc_corr = {p: 0 for p in self._surviving}
        for key in pc_keys:
            obs = self._pair_obs[key]
            for p in self._surviving:
                pc_corr[p] += int(obs[p])
        ranked = sorted(self._surviving, key=lambda p: (-pc_corr[p], -self._tie_key[p]))
        leader = ranked[0]

        eliminated: list[str] = []
        max_drop = len(self._surviving) - self.min_survivors
        for p in ranked[1:]:
            if len(eliminated) >= max_drop:
                break
            w = 0
            l = 0
            for key in pc_keys:
                obs = self._pair_obs[key]
                vl = int(obs[leader])
                vp = int(obs[p])
                if vl > vp:
                    w += 1
                elif vp > vl:
                    l += 1
            d = w + l
            if d >= 20 and (w - l) / math.sqrt(d) >= self.z_elim:
                eliminated.append(p)

        if eliminated:
            elim_set = set(eliminated)
            self._surviving = [p for p in self._surviving if p not in elim_set]
            self._pending = deque(item for item in self._pending if item[2] not in elim_set)
            self._check_every = max(96, 12 * len(self._active_players()))
        return eliminated

    def paired_complete_count(self) -> int:
        return len(self._paired_complete_keys(self._surviving))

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
    eta: float = 2.0
    stage1_max_tokens: int = 16384
    stage1_frac: float = 0.4
    top_k: int = 2
    drain_min: float = 0.0
    prio: str = "none"
    mtp: int = 0
    score: str = "bt"
    z_elim: float = 1.65
    skip_base: bool = False
    shards: int = 1

    @property
    def time_dependent(self) -> bool:
        return self.algo == "two_stage" or self.drain_min > 0.0

    @classmethod
    def parse(cls, spec: str) -> "AlgoConfig":
        """Parse specs like 'uniform:C=320:M=48k:mtp=2:layout=shard', 'elim:z=1.8:shards=4'."""
        raw_parts = [x.strip() for x in spec.split(":") if x.strip()]
        if not raw_parts:
            raise ValueError("empty algo spec")
        raw_algo = raw_parts[0].lower().replace("-", "_")
        if raw_algo not in ("uniform", "uniform_glr", "ttts", "lucb", "sh", "two_stage", "elim"):
            raise ValueError(f"unknown algo: {raw_parts[0]}")
        S = 1
        M: int | None = None
        C = 1024
        delta = 0.05
        min_u = 128
        eta = 2.0
        m1 = 16384
        f1 = 0.4
        top_k = 2
        drain_min = 0.0
        prio = "none"
        mtp = 0
        score = "bt"
        z_elim = 1.65
        skip_base = False
        shards = 1

        # Support both key=val (e.g. drain=5, prio=long) and colon pairs (drain:5, prio:long).
        idx = 1
        while idx < len(raw_parts):
            tok = raw_parts[idx]
            if "=" in tok:
                k, v = tok.split("=", 1)
                idx += 1
            elif idx + 1 < len(raw_parts) and tok.lower() in ("drain", "prio", "mtp", "score"):
                k, v = tok, raw_parts[idx + 1]
                idx += 2
            else:
                raise ValueError(f"unknown algo parameter: {tok}")
            k = k.strip().upper()
            v = v.strip()
            if k == "S":
                S = int(v)
            elif k in ("M", "M2"):
                M = parse_tokens_spec(v)
            elif k == "M1":
                parsed_m1 = parse_tokens_spec(v)
                m1 = 16384 if parsed_m1 is None else parsed_m1
            elif k == "C":
                C = int(v)
            elif k == "DELTA":
                delta = float(v)
            elif k == "MIN":
                min_u = int(v)
            elif k == "ETA":
                eta = float(v)
            elif k == "F":
                f1 = float(v)
            elif k == "K":
                top_k = int(v)
            elif k == "DRAIN":
                drain_min = float(v)
                if drain_min < 0.0:
                    raise ValueError("drain must be >= 0")
            elif k == "PRIO":
                prio = v.lower()
                if prio not in ("none", "long", "task"):
                    raise ValueError(f"unknown prio mode: {v}")
            elif k == "MTP":
                mtp = int(v)
                if mtp not in (0, 2):
                    raise ValueError(f"unknown mtp mode: {v} (expected 0 or 2)")
            elif k == "SCORE":
                score = v.lower()
                if score not in ("bt", "mean", "lfe", "surv", "surv1", "surv1b", "tok", "surv_tok"):
                    raise ValueError(f"unknown score mode: {v}")
            elif k == "Z":
                z_elim = float(v)
            elif k == "NOBASE":
                skip_base = v.lower() in ("1", "true", "yes")
            elif k == "SHARDS":
                shards = int(v)
                if shards < 1:
                    raise ValueError(f"shards must be >= 1, got {v}")
            elif k == "LAYOUT":
                lv = v.lower()
                if lv in ("shared", "all", "multi"):
                    shards = 1
                elif lv in ("shard", "sharded", "split"):
                    shards = 8
                else:
                    raise ValueError(f"unknown layout mode: {v} (expected 'shared' or 'shard')")
            else:
                raise ValueError(f"unknown algo parameter: {k}={v}")
        return cls(
            name=spec,
            algo=raw_algo,
            samples_per_task=S,
            max_tokens=M,
            concurrency=C,
            delta=delta,
            min_paired_units=min_u,
            eta=eta,
            stage1_max_tokens=m1,
            stage1_frac=f1,
            top_k=top_k,
            drain_min=drain_min,
            prio=prio,
            mtp=mtp,
            score=score,
            z_elim=z_elim,
            skip_base=skip_base,
            shards=shards,
        )

    def make_policy(
        self,
        players: list[str],
        *,
        base_player: str = "base",
        time_limit_s: float = 1800.0,
        seed: int = 0,
    ) -> EvalPolicy:
        if self.algo == "uniform":
            pol = UniformPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                glr_stop=False,
                seed=seed,
            )
            pol.skip_base = self.skip_base
            return pol
        if self.algo == "elim":
            return ElimPolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                z_elim=self.z_elim,
                min_paired_units=self.min_paired_units,
                min_survivors=max(2, self.top_k),
                skip_base=self.skip_base,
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
                eta=self.eta,
                seed=seed,
            )
        if self.algo == "two_stage":
            return TwoStagePolicy(
                players,
                base_player=base_player,
                samples_per_task=self.samples_per_task,
                stage1_max_tokens=self.stage1_max_tokens,
                stage2_max_tokens=self.max_tokens,
                stage1_frac=self.stage1_frac,
                top_k=self.top_k,
                time_limit_s=time_limit_s,
                seed=seed,
            )
        raise ValueError(f"unknown algo: {self.algo}")


def simulate_trajectory(
    pool: OutcomePool,
    cfg: AlgoConfig,
    *,
    t_marks_s: Sequence[float],
    curve: ThroughputCurve | None = None,
    kv: KVCapacity | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    world: SampledWorld | None = None,
    startup_s: float = 0.0,
) -> list[dict]:
    """Run one 8xB300 serving episode, snapshotting metrics at each mark in ``t_marks_s``.

    Uses Common Random Numbers: ``seed`` determines the task/sample stream and
    policy tie-break RNG independently of algorithm identity.
    ``startup_s`` subtracts vLLM server boot/load time (e.g. 125s on 8xB300)
    from each mark so ``T_s = 1800`` matches live ``--eval-time-limit-s 1800``.
    """
    if curve is None:
        curve = ThroughputCurve()
    if kv is None:
        kv = KVCapacity()
    if cfg.mtp == 2:
        curve = curve.with_mtp_k2()
        # Calibrated to live v1-mtp2-c384-m32k (peak KV 0.82-0.88 vs 0.60 at 13906 blocks):
        # MTP head + draft buffers reduce effective KV blocks per GPU by ~31% (13906 -> 9600).
        if kv.enabled:
            kv = KVCapacity(
                num_gpu_blocks=max(1, int(round(kv.num_gpu_blocks * 0.69))),
                block_size=kv.block_size,
                mamba_blocks_per_seq=kv.mamba_blocks_per_seq,
                default_prompt_tokens=kv.default_prompt_tokens,
                enabled=True,
            )
    raw_marks = sorted(float(x) for x in t_marks_s)
    if not raw_marks:
        return []
    marks = [max(0.0, m - startup_s) for m in raw_marks]
    max_t = marks[-1]

    episode = ResampledEpisode(
        pool, seed=seed + 17, world=world, max_tokens=cfg.max_tokens
    )
    policy = cfg.make_policy(
        pool.players,
        base_player=pool.base_player,
        time_limit_s=max_t,
        seed=seed + 31,
    )
    policy.score_mode = cfg.score

    # Serve layout & LoRA-count throughput scaling:
    # Partition active players across K = min(cfg.shards, n_gpus) GPU shards.
    # Each GPU scales R(n) by lora_throughput_factor(n_players_on_shard).
    n_shards = max(1, min(cfg.shards, n_gpus))
    active_init = list(pool.batch_players)
    if not cfg.skip_base and pool.base_player in pool.players:
        active_init.append(pool.base_player)
    player_shard: dict[str, int] = {}
    shard_player_counts = [0] * n_shards
    for i, p in enumerate(active_init):
        s_idx = i % n_shards
        player_shard[p] = s_idx
        shard_player_counts[s_idx] += 1
    # Ensure any player in pool.players (even if skip_base) has a valid shard key.
    for p in pool.players:
        if p not in player_shard:
            player_shard[p] = 0

    shard_curves = [curve.with_lora_count(cnt) for cnt in shard_player_counts]
    shard_servers: list[list] = [[] for _ in range(n_shards)]
    servers = []
    for g in range(n_gpus):
        s_idx = g % n_shards
        g_curve = shard_curves[s_idx]
        if kv.enabled:
            srv = _KVGPUServer(g, cfg.concurrency, g_curve, kv, prio=cfg.prio)
        else:
            server_cls = _FCFSServer if cfg.prio == "long" else _GPUServer
            srv = server_cls(g, cfg.concurrency, g_curve)
        servers.append(srv)
        shard_servers[s_idx].append(srv)

    shard_backlog: list[deque[tuple[int, int, str]]] = [deque() for _ in range(n_shards)]
    drain_start_s = (
        max(0.0, max_t - cfg.drain_min * 60.0) if cfg.drain_min > 0.0 else float("inf")
    )

    t_now = 0.0
    req_id = 0
    completed = 0
    cancelled_total = 0
    total_busy = 0
    answered_tasks: dict[str, set[int]] = {p: set() for p in pool.players}
    idle_slot_time = 0.0
    total_slot_time = 0.0
    total_slots = n_gpus * cfg.concurrency
    snapshots: list[dict] = []
    mark_i = 0

    def _srv_load(s) -> int:
        return s.n_admitted if kv.enabled else s.n_running

    def record_snapshot(mark_t: float) -> None:
        if kv.enabled:
            for s in servers:
                s.sync_kv(mark_t)
        if cfg.score in ("surv", "surv1", "surv1b", "surv_tok"):
            inflight: dict[tuple[int, int], dict[str, float]] = {}
            for s in servers:
                if kv.enabled:
                    v = s.v_work
                    for r in s.running_set:
                        if not r.cancelled and r.in_running:
                            gen = max(0.0, v - r.v_start)
                            inflight.setdefault((r.task_idx, r.sample_idx), {})[r.player] = gen
                else:
                    s.advance(mark_t)
                    v = s.v_work
                    for _, _, r in s.heap:
                        if not r.cancelled:
                            gen = max(0.0, float(r.work) - max(0.0, r.v_finish - v))
                            inflight.setdefault((r.task_idx, r.sample_idx), {})[r.player] = gen
            policy.set_inflight(inflight)
        crowned = policy.crown()
        mean_tasks = (
            fmean(len(answered_tasks[p]) for p in pool.batch_players)
            if pool.batch_players
            else 0.0
        )
        tot_preempts = sum(s.preemptions for s in servers) if kv.enabled else 0
        peak_kv = (
            max((s.peak_blocks_used / kv.num_gpu_blocks for s in servers), default=0.0)
            if kv.enabled and kv.num_gpu_blocks > 0
            else 0.0
        )
        snapshots.append(
            {
                "T_s": mark_t,
                "crowned": crowned,
                "gens_used": completed,
                "cancelled": cancelled_total,
                "preemptions": tot_preempts,
                "peak_kv_util": peak_kv,
                "stop_time_s": min(t_now, mark_t),
                "stopped_early": policy.done(),
                "mean_answered_tasks": mean_tasks,
                "paired_complete_tasks": policy.paired_complete_count(),
                "idle_slot_fraction": (
                    idle_slot_time / total_slot_time if total_slot_time > 0.0 else 0.0
                ),
                "resampled_extra_samples": episode.resampled_extra_samples,
            }
        )

    def _admit_to_shard(s_idx: int, task_idx: int, sample_idx: int, player: str, cap_ov, use_ov: bool) -> bool:
        nonlocal req_id, total_busy
        srvs = shard_servers[s_idx]
        g = srvs[0]
        best_n = _srv_load(g)
        for s in srvs[1:]:
            sn = _srv_load(s)
            if sn < best_n:
                best_n = sn
                g = s
        if best_n >= g.capacity:
            return False
        corr, work = episode.lookup(
            task_idx,
            sample_idx,
            player,
            max_tokens_override=cap_ov,
            use_override=use_ov,
        )
        req_id += 1
        g.add(
            _RunningReq(0.0, req_id, task_idx, sample_idx, player, corr, work, kv.default_prompt_tokens),
            t_now,
        )
        total_busy += 1
        return True

    def refill(hint_server=None) -> None:
        nonlocal req_id, total_busy
        if policy.done() or t_now >= drain_start_s:
            return
        free_slots = total_slots - total_busy
        if free_slots <= 0:
            return
        use_ov, cap_ov = policy.current_max_tokens()
        prompt_tok = kv.default_prompt_tokens
        if n_shards == 1:
            reqs = policy.pull(free_slots)
            if free_slots == 1 and hint_server is not None and len(reqs) == 1 and _srv_load(hint_server) < hint_server.capacity:
                task_idx, sample_idx, player = reqs[0]
                corr, work = episode.lookup(
                    task_idx,
                    sample_idx,
                    player,
                    max_tokens_override=cap_ov,
                    use_override=use_ov,
                )
                req_id += 1
                hint_server.add(
                    _RunningReq(0.0, req_id, task_idx, sample_idx, player, corr, work, prompt_tok),
                    t_now,
                )
                total_busy += 1
                return
            for task_idx, sample_idx, player in reqs:
                if not _admit_to_shard(0, task_idx, sample_idx, player, cap_ov, use_ov):
                    break
            return

        # Sharded layout (n_shards > 1): drain per-shard backlogs first, then pull
        # until all shards with active players are saturated or backlog cap is reached.
        for s_idx in range(n_shards):
            bl = shard_backlog[s_idx]
            while bl:
                t_i, s_i, p_name = bl[0]
                if _admit_to_shard(s_idx, t_i, s_i, p_name, cap_ov, use_ov):
                    bl.popleft()
                else:
                    break

        max_backlog = max(256, 2 * total_slots)
        total_bl = sum(len(b) for b in shard_backlog)
        while total_busy < total_slots and total_bl < max_backlog:
            # Pull a batch sized to remaining free slots (min 16 so all shards get fed).
            want = max(16, total_slots - total_busy)
            reqs = policy.pull(want)
            if not reqs:
                break
            admitted_any = False
            for task_idx, sample_idx, player in reqs:
                s_idx = player_shard.get(player, 0)
                if not shard_backlog[s_idx] and _admit_to_shard(s_idx, task_idx, sample_idx, player, cap_ov, use_ov):
                    admitted_any = True
                else:
                    shard_backlog[s_idx].append((task_idx, sample_idx, player))
                    total_bl += 1
            if not admitted_any and total_bl >= max_backlog:
                break

    refill()
    while mark_i < len(marks) and not policy.done():
        best_g: _GPUServer | None = None
        t_next = float("inf")
        for s in servers:
            tc = s.t_next
            if tc < t_next:
                t_next = tc
                best_g = s

        while mark_i < len(marks) and t_next > marks[mark_i]:
            dt = marks[mark_i] - t_now
            if dt > 0.0:
                if total_busy < total_slots:
                    idle_slot_time += (total_slots - total_busy) * dt
                total_slot_time += total_slots * dt
                t_now = marks[mark_i]
            record_snapshot(marks[mark_i])
            mark_i += 1

        if mark_i >= len(marks) or best_g is None or t_next > max_t:
            break

        dt = t_next - t_now
        if dt > 0.0:
            if total_busy < total_slots:
                idle_slot_time += (total_slots - total_busy) * dt
            total_slot_time += total_slots * dt
        t_now = t_next

        # Time-triggered transition (e.g. TwoStagePolicy switching to Stage 2).
        time_elim = policy.on_time(t_now)
        if time_elim:
            elim_set = set(time_elim)
            if n_shards > 1:
                for s_idx in range(n_shards):
                    if shard_backlog[s_idx]:
                        shard_backlog[s_idx] = deque(
                            item for item in shard_backlog[s_idx] if item[2] not in elim_set
                        )
            for ep in time_elim:
                for s in servers:
                    freed = s.cancel_player(ep, t_now)
                    cancelled_total += freed
                    total_busy -= freed

        req = best_g.pop_completed(t_now)
        if req is None:
            continue
        total_busy -= 1
        completed += 1
        answered_tasks[req.player].add(req.task_idx)
        if hasattr(policy, "record_tokens"):
            policy.record_tokens(req.task_idx, req.sample_idx, req.player, req.correct, req.work)
        eliminated = policy.record(req.task_idx, req.sample_idx, req.player, req.correct)
        if eliminated:
            elim_set = set(eliminated)
            if n_shards > 1:
                for s_idx in range(n_shards):
                    if shard_backlog[s_idx]:
                        shard_backlog[s_idx] = deque(
                            item for item in shard_backlog[s_idx] if item[2] not in elim_set
                        )
            for ep in eliminated:
                for s in servers:
                    freed = s.cancel_player(ep, t_now)
                    cancelled_total += freed
                    total_busy -= freed
        if policy.done():
            break
        refill(best_g)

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
    kv: KVCapacity | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    world: SampledWorld | None = None,
    startup_s: float = 0.0,
) -> dict:
    """Run one time-faithful 8xB300 serving eval episode up to ``time_limit_s``."""
    return simulate_trajectory(
        pool,
        cfg,
        t_marks_s=[time_limit_s],
        curve=curve,
        kv=kv,
        n_gpus=n_gpus,
        seed=seed,
        world=world,
        startup_s=startup_s,
    )[0]


# ---------------------------------------------------------------------------
# Part D: World-sampling multi-replay evaluation driver & leaderboard
# ---------------------------------------------------------------------------


def _eval_worlds_chunk(args):
    sim_pool, gt_pool, cfg, t_marks_s, curve_knots, kv, n_gpus, p_best, base_seed, world_ids, startup_s = args
    curve = ThroughputCurve(curve_knots)
    k = len(t_marks_s)
    world_wrongs = [0] * k
    acc_gaps = [[] for _ in range(k)]
    within_05 = [0] * k
    post_regrets = [[] for _ in range(k)]
    gens = [[] for _ in range(k)]
    tasks_pp = [[] for _ in range(k)]
    pc_tasks = [[] for _ in range(k)]
    preempts = [[] for _ in range(k)]
    peak_kvs = [[] for _ in range(k)]
    stop_times = [[] for _ in range(k)]
    idles = [[] for _ in range(k)]
    extra_samp_flags = [False] * k

    for wid in world_ids:
        world = sample_world(gt_pool, sim_pool, world_id=wid, seed=base_seed)
        crn_seed = base_seed + wid * 1_000_003
        if cfg.time_dependent:
            snaps = [
                simulate_fixed_time(
                    sim_pool,
                    cfg,
                    time_limit_s=t_s,
                    curve=curve,
                    kv=kv,
                    n_gpus=n_gpus,
                    seed=crn_seed,
                    world=world,
                    startup_s=startup_s,
                )
                for t_s in t_marks_s
            ]
        else:
            snaps = simulate_trajectory(
                sim_pool,
                cfg,
                t_marks_s=t_marks_s,
                curve=curve,
                kv=kv,
                n_gpus=n_gpus,
                seed=crn_seed,
                world=world,
                startup_s=startup_s,
            )
        for i, res in enumerate(snaps):
            c = res["crowned"]
            world_wrongs[i] += int(c != world.best_player)
            best_acc = world.player_acc.get(world.best_player, 0.0)
            crowned_acc = world.player_acc.get(c, 0.0) if c is not None else 0.0
            gap_pts = max(0.0, 100.0 * (best_acc - crowned_acc))
            acc_gaps[i].append(gap_pts)
            if gap_pts <= 0.5 + 1e-12:
                within_05[i] += 1
            post_regrets[i].append(crown_regret(c, p_best))
            gens[i].append(res["gens_used"])
            tasks_pp[i].append(res["mean_answered_tasks"])
            pc_tasks[i].append(res["paired_complete_tasks"])
            preempts[i].append(res["preemptions"])
            peak_kvs[i].append(res["peak_kv_util"])
            stop_times[i].append(res["stop_time_s"])
            idles[i].append(res["idle_slot_fraction"])
            if res["resampled_extra_samples"]:
                extra_samp_flags[i] = True

    return (
        world_wrongs,
        post_regrets,
        gens,
        tasks_pp,
        pc_tasks,
        preempts,
        peak_kvs,
        stop_times,
        idles,
        extra_samp_flags,
        acc_gaps,
        within_05,
    )


def _compute_unweighted_full_data_regret(
    sim_pool: OutcomePool,
    gt_pool: OutcomePool,
    *,
    replays: int,
    seed: int,
) -> tuple[float, float, str]:
    """Expected regret of crowning the static unweighted argmax of sim_pool against best_w."""
    acc_by_p: dict[str, float] = {}
    for p in sim_pool.batch_players:
        t_means = []
        for rec in sim_pool.task_records:
            ent = rec.get(p)
            if ent:
                vals = [c for _, c, _ in ent if c is not None]
                if vals:
                    t_means.append(sum(vals) / len(vals))
        acc_by_p[p] = fmean(t_means) if t_means else 0.0
    static_crown = max(sim_pool.batch_players, key=lambda p: acc_by_p[p])
    wrongs = 0
    for wid in range(replays):
        w = sample_world(gt_pool, sim_pool, world_id=wid, seed=seed)
        if static_crown != w.best_player:
            wrongs += 1
    reg = wrongs / max(1, replays)
    return reg, _binomial_se(reg, replays), static_crown


def evaluate_algo_curve(
    sim_pool: OutcomePool,
    gt_pool: OutcomePool,
    gt: dict,
    cfg: AlgoConfig,
    *,
    t_list_min: Sequence[float],
    replays: int = 2000,
    curve: ThroughputCurve | None = None,
    kv: KVCapacity | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
    startup_s: float = 0.0,
) -> list[dict]:
    """Evaluate one AlgoConfig across all ``t_list_min`` marks using world-sampling CRN."""
    if curve is None:
        curve = ThroughputCurve()
    if kv is None:
        kv = KVCapacity()
    t_sorted = sorted(float(t) for t in t_list_min)
    t_marks_s = [t * 60.0 for t in t_sorted]
    p_best = gt["p_best"]
    world_ids = list(range(replays))
    eff_workers = max(1, min(workers, replays))
    jobs = [
        (
            sim_pool,
            gt_pool,
            cfg,
            t_marks_s,
            curve.knots,
            kv,
            n_gpus,
            p_best,
            seed,
            world_ids[i::eff_workers],
            startup_s,
        )
        for i in range(eff_workers)
    ]
    if executor is not None and eff_workers > 1:
        parts = list(executor.map(_eval_worlds_chunk, jobs))
    elif eff_workers > 1:
        with ProcessPoolExecutor(eff_workers, mp_context=get_context("spawn")) as ex:
            parts = list(ex.map(_eval_worlds_chunk, jobs))
    else:
        parts = [_eval_worlds_chunk(jobs[0])]

    out = []
    for i, t_min in enumerate(t_sorted):
        wrongs = sum(p[0][i] for p in parts)
        post_regs = [x for p in parts for x in p[1][i]]
        gens = [x for p in parts for x in p[2][i]]
        tasks_pp = [x for p in parts for x in p[3][i]]
        pc_t = [x for p in parts for x in p[4][i]]
        preempts = [x for p in parts for x in p[5][i]]
        peak_kvs = [x for p in parts for x in p[6][i]]
        stop_times = [x for p in parts for x in p[7][i]]
        idles = [x for p in parts for x in p[8][i]]
        extra_s = any(p[9][i] for p in parts)
        gaps = [x for p in parts for x in p[10][i]]
        w05 = sum(p[11][i] for p in parts)
        reg = wrongs / max(1, replays)
        mean_gap = fmean(gaps) if gaps else 0.0
        if len(gaps) > 1:
            gap_var = sum((x - mean_gap) ** 2 for x in gaps) / (len(gaps) - 1)
            gap_se = math.sqrt(gap_var / len(gaps))
        else:
            gap_se = 0.0
        p_w05 = w05 / max(1, replays)
        out.append(
            {
                "algo": cfg.name,
                "base_algo": cfg.algo,
                "S": cfg.samples_per_task,
                "M": cfg.max_tokens,
                "C": cfg.concurrency,
                "drain_min": cfg.drain_min,
                "prio": cfg.prio,
                "T_min": t_min,
                "replays": replays,
                "regret": reg,
                "regret_se": _binomial_se(reg, replays),
                "expected_acc_gap_pts": mean_gap,
                "expected_acc_gap_se": gap_se,
                "p_within_05_pts": p_w05,
                "p_within_05_pts_se": _binomial_se(p_w05, replays),
                "posterior_regret": fmean(post_regs) if post_regs else 1.0,
                "mean_gens_used": fmean(gens) if gens else 0.0,
                "mean_answered_tasks_per_player": fmean(tasks_pp) if tasks_pp else 0.0,
                "mean_paired_complete_tasks": fmean(pc_t) if pc_t else 0.0,
                "mean_preemptions": fmean(preempts) if preempts else 0.0,
                "mean_peak_kv_util": fmean(peak_kvs) if peak_kvs else 0.0,
                "mean_stop_time_min": (fmean(stop_times) / 60.0) if stop_times else 0.0,
                "mean_idle_slot_fraction": fmean(idles) if idles else 0.0,
                "resampled_extra_samples": extra_s,
            }
        )
    return out


def evaluate_algo(
    sim_pool: OutcomePool,
    gt: dict,
    cfg: AlgoConfig,
    *,
    gt_pool: OutcomePool | None = None,
    time_min: float,
    replays: int = 2000,
    curve: ThroughputCurve | None = None,
    kv: KVCapacity | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """Evaluate one AlgoConfig at a fixed eval time ``time_min`` over ``replays``."""
    return evaluate_algo_curve(
        sim_pool,
        sim_pool if gt_pool is None else gt_pool,
        gt,
        cfg,
        t_list_min=[time_min],
        replays=replays,
        curve=curve,
        kv=kv,
        n_gpus=n_gpus,
        seed=seed,
        workers=workers,
    )[0]


def _run_benchmark_split(
    sim_pool: OutcomePool,
    gt_pool: OutcomePool,
    *,
    n_list: Sequence[int],
    t_sorted: list[float],
    opt_t: float,
    algos: Sequence[AlgoConfig],
    replays: int,
    gt_bootstrap: int,
    curve: ThroughputCurve,
    kv: KVCapacity,
    n_gpus: int,
    seed: int,
    eff_workers: int,
    executor: ProcessPoolExecutor | None,
    startup_s: float = 0.0,
) -> dict[str, dict]:
    results_by_n: dict[str, dict] = {}
    for n_val in n_list:
        sub_sim = sim_pool.subset_batches(n_val, seed=seed)
        sub_gt = gt_pool.subset_batches(n_val, seed=seed)
        if sub_sim is None or sub_gt is None:
            results_by_n[str(n_val)] = {
                "status": "not-available",
                "requested_N": n_val,
                "available_batches": min(
                    len(sim_pool.batch_players), len(gt_pool.batch_players)
                ),
                "reason": "not enough trained LoRAs in outcomes data",
            }
            continue
        # Preserve exact same object identity when sim_pool is gt_pool.
        if sim_pool is gt_pool:
            sub_gt = sub_sim

        gt = compute_ground_truth(sub_gt, bootstrap=gt_bootstrap, seed=seed)
        unw_reg, unw_se, unw_crown = _compute_unweighted_full_data_regret(
            sub_sim, sub_gt, replays=replays, seed=seed
        )
        curves: dict[str, list[dict]] = {}
        for cfg in algos:
            # CRN: every algorithm uses the exact same ``seed`` and world IDs 0..replays-1!
            curves[cfg.name] = evaluate_algo_curve(
                sub_sim,
                sub_gt,
                gt,
                cfg,
                t_list_min=t_sorted,
                replays=replays,
                curve=curve,
                kv=kv,
                n_gpus=n_gpus,
                seed=seed,
                workers=eff_workers,
                executor=executor,
                startup_s=startup_s,
            )

        target_t = min(t_sorted, key=lambda x: abs(x - opt_t))
        lb = []
        for cfg in algos:
            row = next(r for r in curves[cfg.name] if r["T_min"] == target_t)
            lb.append(row)
        lb.sort(key=lambda r: (r["regret"], r["posterior_regret"], r["mean_gens_used"]))
        results_by_n[str(n_val)] = {
            "status": "ok",
            "N": n_val,
            "opt_T_min": target_t,
            "sim_tasks": len(sub_sim.task_ids),
            "gt_tasks": len(sub_gt.task_ids),
            "infinite_data_floor": 0.0,
            "unweighted_full_data_regret": unw_reg,
            "unweighted_full_data_regret_se": unw_se,
            "unweighted_full_data_crown": unw_crown,
            "ground_truth": gt,
            "leaderboard": lb,
            "curves": curves,
        }
    return results_by_n


def run_benchmark(
    outcomes_pool: OutcomePool,
    gt_pool: OutcomePool | None = None,
    *,
    n_list: Sequence[int] = (8,),
    t_list: Sequence[float] = (10.0, 20.0, 30.0, 45.0, 60.0),
    opt_t: float = 30.0,
    algos: Sequence[AlgoConfig] | None = None,
    replays: int = 2000,
    gt_bootstrap: int = 4000,
    gt_holdout: float = 0.0,
    curve: ThroughputCurve | None = None,
    kv: KVCapacity | None = None,
    n_gpus: int = 8,
    seed: int = 0,
    workers: int = 1,
    startup_s: float = 0.0,
) -> dict:
    """Run full world-sampling regret-vs-T benchmark across N values and algorithms.

    When ``gt_holdout > 0``, reports both full-data results (``results``) and
    disjoint holdout-split results (``holdout_results``).
    """
    if gt_pool is None:
        gt_pool = outcomes_pool
    if curve is None:
        curve = ThroughputCurve()
    if kv is None:
        kv = KVCapacity()
    if algos is None:
        algos = [
            AlgoConfig.parse("uniform"),
            AlgoConfig.parse("uniform_glr"),
            AlgoConfig.parse("ttts"),
            AlgoConfig.parse("lucb"),
            AlgoConfig.parse("sh:eta=2"),
            AlgoConfig.parse("two-stage"),
        ]

    t_sorted = sorted(float(t) for t in t_list)
    eff_workers = max(1, min(workers, replays))
    ex = (
        ProcessPoolExecutor(eff_workers, mp_context=get_context("spawn"))
        if eff_workers > 1
        else None
    )
    try:
        results_by_n = _run_benchmark_split(
            outcomes_pool,
            gt_pool,
            n_list=n_list,
            t_sorted=t_sorted,
            opt_t=opt_t,
            algos=algos,
            replays=replays,
            gt_bootstrap=gt_bootstrap,
            curve=curve,
            kv=kv,
            n_gpus=n_gpus,
            seed=seed,
            eff_workers=eff_workers,
            executor=ex,
            startup_s=startup_s,
        )
        holdout_by_n = None
        if gt_holdout > 0.0:
            sim_split, gt_split = outcomes_pool.split_holdout(gt_holdout, seed=seed)
            holdout_by_n = _run_benchmark_split(
                sim_split,
                gt_split,
                n_list=n_list,
                t_sorted=t_sorted,
                opt_t=opt_t,
                algos=algos,
                replays=replays,
                gt_bootstrap=gt_bootstrap,
                curve=curve,
                kv=kv,
                n_gpus=n_gpus,
                seed=seed + 777,
                eff_workers=eff_workers,
                executor=ex,
                startup_s=startup_s,
            )
    finally:
        if ex is not None:
            ex.shutdown()

    return {
        "n_gpus": n_gpus,
        "throughput_knots": curve.knots,
        "kv_capacity": {
            "enabled": kv.enabled,
            "num_gpu_blocks": kv.num_gpu_blocks,
            "block_size": kv.block_size,
            "mamba_blocks_per_seq": kv.mamba_blocks_per_seq,
        },
        "T_min": t_sorted,
        "opt_T_min": float(opt_t),
        "replays": replays,
        "gt_holdout": float(gt_holdout),
        "results": results_by_n,
        "holdout_results": holdout_by_n,
    }


def _format_section(title: str, results_by_n: dict[str, dict], t_list: list[float]) -> list[str]:
    lines = [f"# {title}", ""]
    for n_key, entry in results_by_n.items():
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
            f"gt_tasks={entry['gt_tasks']}, sim_tasks={entry['sim_tasks']}, "
            f"ties(>10%)={tie_note}).  "
        )
        lines.append(
            f"**Infinite-data floor:** `0.0000` (world-knowing oracle) | "
            f"**Unweighted full-data crown regret:** "
            f"`{entry['unweighted_full_data_regret']:.4f} ± {entry['unweighted_full_data_regret_se']:.4f}` "
            f"(static unweighted argmax: `{entry['unweighted_full_data_crown']}`)."
        )
        lines.append("")
        lines.append(f"### Leaderboard at T = {entry['opt_T_min']:.0f} min")
        lines.append("")
        lines.append(
            "| Algo | Regret ± SE | Acc Gap (pts) | P(≤0.5pt) | Mean Gens | Paired-Complete | Preempts | Peak KV% | Stop (min) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in entry["leaderboard"]:
            lines.append(
                f"| `{r['algo']}` | {r['regret']:.4f} ± {r['regret_se']:.4f} | "
                f"{r['expected_acc_gap_pts']:.3f} | {r['p_within_05_pts']:.4f} | "
                f"{r['mean_gens_used']:.1f} | {r['mean_paired_complete_tasks']:.1f} | "
                f"{r['mean_preemptions']:.0f} | "
                f"{100.0 * r['mean_peak_kv_util']:.1f}% | {r['mean_stop_time_min']:.1f} |"
            )
        lines.append("")
        lines.append("### Regret vs T (min)")
        lines.append("")
        header = "| Algo | " + " | ".join(f"T={t:.0f}m" for t in t_list) + " |"
        sep = "|---|" + "|".join("---:" for _ in t_list) + "|"
        lines.append(header)
        lines.append(sep)
        for cfg_name, pts in entry["curves"].items():
            by_t = {p["T_min"]: p["regret"] for p in pts}
            vals = " | ".join(f"{by_t[t]:.4f}" for t in t_list)
            lines.append(f"| `{cfg_name}` | {vals} |")
        lines.append("")
    return lines


def format_markdown(report: dict) -> str:
    """Render benchmark results as Markdown leaderboards and regret-vs-T curves."""
    t_list = report["T_min"]
    lines = _format_section("Fixed-time eval regret benchmark (world-sampling)", report["results"], t_list)
    if report.get("holdout_results") is not None:
        lines.extend(
            _format_section(
                f"Holdout split (gt_holdout={report['gt_holdout']:.2f})",
                report["holdout_results"],
                t_list,
            )
        )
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
    prio: str = "none",
    kv: KVCapacity | None = None,
    ref_rows: Sequence[dict] | None = None,
    max_tokens: int | None = None,
    rate_scale: float = 1.0,
) -> dict:
    """Compare simulated vs actual completed & paired-complete counts from a live run.

    When ``kv`` is provided (or ``prio != "none"``), replays the exact live
    arrival stream (``t_submit`` and ``gpu``) through ``_KVGPUServer``, tracking
    graded completions, paired-complete tasks (all players), peak KV%, and
    preemptions. Rows with ``finish_reason == "censored"`` take their work
    tokens from ``ref_rows`` (if supplied, capped at ``max_tokens``) else the
    80th-percentile completed token length.
    """
    if curve is None:
        curve = ThroughputCurve()
    if rate_scale != 1.0:
        curve = ThroughputCurve([(x, y * rate_scale) for x, y in curve.knots])
    timed = [r for r in rows if r.get("t_done") is not None]
    if not timed:
        raise ValueError("outcomes rows lack t_done timestamps")

    done_rows = [r for r in timed if r.get("finish_reason") != "censored"]
    done_toks = sorted(int(r.get("output_tokens") or 0) for r in done_rows if (r.get("output_tokens") or 0) > 0)
    cens_fallback_toks = done_toks[int(0.8 * (len(done_toks) - 1))] if done_toks else 16384

    ref_toks: dict[tuple, int] = {}
    tid_order: dict = {}
    if ref_rows:
        for r in ref_rows:
            tid = r["task_id"]
            if tid not in tid_order:
                tid_order[tid] = len(tid_order)
            toks = int(r.get("output_tokens") or 0)
            if toks > 0:
                if max_tokens is not None:
                    toks = min(max_tokens, toks)
                ref_toks[(tid, r["player"])] = toks
    for r in timed:
        tid = r.get("task_id")
        if tid is not None and tid not in tid_order:
            tid_order[tid] = len(tid_order)

    players_all = sorted({str(r.get("player", "p")) for r in timed})
    n_players = len(players_all)

    t_submits = [float(r["t_submit"]) for r in timed if r.get("t_submit") is not None]
    t_dones = [float(r["t_done"]) for r in done_rows] or [float(r["t_done"]) for r in timed]
    t0 = min(t_submits) if t_submits else min(t_dones)

    if all(r.get("t_submit") is not None for r in timed):
        ordered = sorted(timed, key=lambda r: (float(r["t_submit"]), tid_order.get(r.get("task_id"), 0)))
    else:
        ordered = list(timed)

    marks_s = sorted(float(m) * 60.0 for m in t_marks_min)
    use_kv_replay = kv is not None or prio != "none"
    if use_kv_replay:
        if kv is None:
            kv = KVCapacity()
        actual_counts = {
            m: sum(1 for r in done_rows if float(r["t_done"]) <= m) for m in marks_s
        }
        actual_pc = {}
        for m in marks_s:
            by_t: dict = {}
            for r in done_rows:
                if float(r["t_done"]) <= m and not r.get("error"):
                    by_t.setdefault(r["task_id"], set()).add(r["player"])
            actual_pc[m] = sum(1 for ps in by_t.values() if len(ps) == n_players)

        servers = [_KVGPUServer(g, concurrency, curve, kv, prio=prio) for g in range(n_gpus)]
        idx = 0
        n_total = len(ordered)
        sim_completed = 0
        sim_done_by_t: dict = {}
        sim_counts: dict[float, int] = {}
        sim_pc: dict[float, int] = {}
        mark_i = 0
        req_id = 0
        max_t = marks_s[-1]

        while mark_i < len(marks_s):
            t_arr = float(ordered[idx]["t_submit"]) if idx < n_total else float("inf")
            best_g = None
            t_comp = float("inf")
            for s in servers:
                if s.t_next < t_comp:
                    t_comp = s.t_next
                    best_g = s
            t_next = t_arr if t_arr < t_comp else t_comp
            while mark_i < len(marks_s) and t_next > marks_s[mark_i]:
                m = marks_s[mark_i]
                for s in servers:
                    s.sync_kv(m)
                sim_counts[m] = sim_completed
                sim_pc[m] = sum(1 for ps in sim_done_by_t.values() if len(ps) == n_players)
                mark_i += 1
            if mark_i >= len(marks_s) or t_next > max_t:
                break
            if t_arr <= t_comp:
                row = ordered[idx]
                idx += 1
                g_id = int(row["gpu"]) % n_gpus if row.get("gpu") is not None else (idx % n_gpus)
                tid = row.get("task_id", idx)
                tidx = tid_order.get(tid, idx)
                p_name = str(row.get("player", "p"))
                if row.get("finish_reason") == "censored":
                    work = ref_toks.get((tid, p_name), cens_fallback_toks)
                else:
                    work = max(1, int(row.get("output_tokens") or 1))
                prompt_tok = int(row.get("prompt_tokens") or kv.default_prompt_tokens)
                req_id += 1
                servers[g_id].add(_RunningReq(0.0, req_id, tidx, 0, p_name, 0, work, prompt_tok), t_next)
            else:
                req = best_g.pop_completed(t_next)
                if req is not None:
                    sim_completed += 1
                    sim_done_by_t.setdefault(req.task_idx, set()).add(req.player)

        peak_kv = max((s.peak_blocks_used / kv.num_gpu_blocks for s in servers), default=0.0) if kv.enabled else 0.0
        preempts = sum(s.preemptions for s in servers)
        comparisons = []
        for m_min, m_s in zip(sorted(float(m) for m in t_marks_min), marks_s):
            act = actual_counts[m_s]
            sim_c = sim_counts.get(m_s, sim_completed)
            abs_err = sim_c - act
            rel_err = abs_err / act if act > 0 else (0.0 if sim_c == 0 else 1.0)
            apc = actual_pc[m_s]
            spc = sim_pc.get(m_s, sum(1 for ps in sim_done_by_t.values() if len(ps) == n_players))
            pc_rel_err = (spc - apc) / apc if apc > 0 else (0.0 if spc == 0 else 1.0)
            comparisons.append(
                {
                    "T_min": m_min,
                    "actual_completed": act,
                    "simulated_completed": sim_c,
                    "abs_error": abs_err,
                    "rel_error": rel_err,
                    "actual_paired_complete": apc,
                    "simulated_paired_complete": spc,
                    "paired_complete_rel_error": pc_rel_err,
                }
            )
        return {
            "n_rows": len(timed),
            "n_gpus": n_gpus,
            "concurrency": concurrency,
            "prio": prio,
            "t0": t0,
            "peak_kv_util": peak_kv,
            "preemptions": preempts,
            "marks": comparisons,
        }

    actual_counts = {
        m: sum(1 for r in done_rows if (float(r["t_done"]) - t0) <= m) for m in marks_s
    }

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
            if row.get("finish_reason") == "censored":
                work = max(1, int(row.get("output_tokens") or cens_fallback_toks))
            else:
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


def make_synthetic_real_outcomes(
    *,
    n_tasks: int = 325,
    samples_per_task: int = 1,
    seed: int = 0,
) -> list[dict]:
    """Generate synthetic outcomes matching real 325-task p1b stats:
    mean ~26.7k tokens, p50 ~22.5k, p90 ~59.5k, ~7% capped at 65536,
    9 players (base + 8 batches) with accuracies 0.57-0.66 and realistic
    length-correctness correlation (longer / capped answers are harder).
    """
    rng = random.Random(seed)
    accs = [0.64, 0.61, 0.625, 0.64, 0.655, 0.67, 0.685, 0.695, 0.705]
    names = ["base"] + [f"p{i}" for i in range(1, len(accs))]
    mu_log = math.log(22500.0)
    sigma_log = (math.log(59500.0) - mu_log) / 1.2816
    cap = 65536
    rows: list[dict] = []
    for tid in range(n_tasks):
        # Shared task difficulty & length factor.
        task_z = rng.gauss(0.0, 1.0)
        for s in range(samples_per_task):
            for p, base_acc in zip(names, accs):
                # Task-correlated lognormal length; ~7% hit 65536 cap.
                log_len = mu_log + sigma_log * (0.55 * task_z + math.sqrt(1.0 - 0.55 ** 2) * rng.gauss(0.0, 1.0))
                raw_toks = int(math.exp(log_len))
                capped = raw_toks >= cap
                toks = cap if capped else max(256, raw_toks)
                # Longer tasks are harder; capped answers lose credit (finish_reason=length -> 0).
                eff_acc = min(0.98, max(0.02, base_acc - 0.14 * task_z))
                corr = 0 if capped else int(rng.random() < eff_acc)
                rows.append(
                    {
                        "task_id": f"gen-{tid:04d}",
                        "sample": s,
                        "seed": tid * 100 + s,
                        "player": p,
                        "correct": corr,
                        "output_tokens": toks,
                        "latency_s": toks / 20.0,
                        "finish_reason": "length" if capped else "stop",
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
        description="Fixed-time eval regret evaluator (world-sampling CRN) and 8xB300 simulator."
    )
    parser.add_argument("--outcomes", nargs="+", type=Path, default=[])
    parser.add_argument("--gt", nargs="+", type=Path, default=[])
    parser.add_argument("--gt-holdout", type=float, default=0.0, help="Holdout fraction of tasks for GT-only split")
    parser.add_argument("--eval-util", nargs="+", type=Path, default=[])
    parser.add_argument("--N", default="8", help="Comma-separated N batch counts (e.g. 8,16,32,64)")
    parser.add_argument("--T", default="10,20,30,45,60", help="Comma-separated eval times in minutes")
    parser.add_argument("--opt-T", type=float, default=30.0)
    parser.add_argument(
        "--algos",
        default="uniform,uniform:M=16k,uniform_glr,ttts,lucb:delta=0.05,sh:eta=2,sh:eta=3,two-stage",
        help="Comma-separated algo specs",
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
    parser.add_argument("--priority", choices=["none", "task", "long"], default=None, help="Default vLLM priority scheduling for algos without explicit prio=")
    parser.add_argument("--kv-blocks", type=int, default=13906, help="Per-GPU KV blocks (B300 fp8 default: 13906)")
    parser.add_argument("--kv-block-size", type=int, default=1056, help="Tokens per KV block (default: 1056)")
    parser.add_argument("--no-kv", action="store_true", help="Disable KV-capacity preemption modeling")
    parser.add_argument("--startup-s", type=float, default=0.0, help="vLLM boot/load overhead subtracted from eval time marks (e.g. 125s on 8xB300)")
    parser.add_argument("--validate-ref", type=Path, default=None, help="Optional reference outcomes (e.g. G1b) for censored row token lengths in --validate-live")
    parser.add_argument("--validate-max-tokens", type=int, default=None, help="Cap reference work tokens in --validate-live (e.g. 32768)")
    parser.add_argument("--validate-rate-scale", type=float, default=1.0, help="Optional throughput scale factor in --validate-live")
    parser.add_argument(
        "--none-policy",
        choices=["drop_task", "wrong"],
        default="drop_task",
        help="How to handle correct=None (grader timeout/error): drop_task (default, preserves pairing) or wrong (count as 0)",
    )
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic 9-player data")
    parser.add_argument(
        "--synthetic-real",
        action="store_true",
        help="Run on synthetic 325-task x 9-player data matching real p1b token/accuracy stats",
    )
    args = parser.parse_args()

    curve = (
        ThroughputCurve.from_eval_util(args.eval_util)
        if args.eval_util
        else ThroughputCurve()
    )
    t_list = _parse_float_list(args.T)

    if args.validate_live is not None:
        live_rows = load_outcomes([args.validate_live])
        ref_rows = load_outcomes([args.validate_ref]) if args.validate_ref is not None else None
        kv_val = (
            KVCapacity(
                num_gpu_blocks=args.kv_blocks,
                block_size=args.kv_block_size,
                enabled=not args.no_kv,
            )
            if (args.priority is not None or args.validate_ref is not None)
            else None
        )
        val = validate_live_run(
            live_rows,
            t_marks_min=t_list,
            curve=curve,
            concurrency=args.concurrency,
            n_gpus=args.n_gpus,
            prio=args.priority or "none",
            kv=kv_val,
            ref_rows=ref_rows,
            max_tokens=args.validate_max_tokens,
            rate_scale=args.validate_rate_scale,
        )
        print(json.dumps(val, indent=2))
        return

    if args.synthetic_real:
        rows = make_synthetic_real_outcomes(n_tasks=325, samples_per_task=1, seed=args.seed)
        outcomes_pool = OutcomePool.from_rows(rows)
        gt_pool = outcomes_pool
    elif args.synthetic:
        accs = [0.55, 0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68]
        rows = make_synthetic_outcomes(accs, n_tasks=1024, samples_per_task=2, seed=args.seed)
        outcomes_pool = OutcomePool.from_rows(rows)
        gt_pool = outcomes_pool
    else:
        if not args.outcomes:
            parser.error("supply --outcomes FILES (or --synthetic / --validate-live)")
        outcomes_pool = OutcomePool.from_rows(
            load_outcomes(args.outcomes), none_policy=args.none_policy
        )
        gt_pool = (
            OutcomePool.from_rows(load_outcomes(args.gt), none_policy=args.none_policy)
            if args.gt
            else outcomes_pool
        )

    n_list = _parse_int_list(args.N)
    kv = KVCapacity(
        num_gpu_blocks=args.kv_blocks,
        block_size=args.kv_block_size,
        enabled=not args.no_kv,
    )
    raw_specs = [x.strip() for x in args.algos.split(",") if x.strip()]
    algos = []
    for spec in raw_specs:
        cfg = AlgoConfig.parse(spec)
        if args.priority is not None and cfg.prio == "none" and "prio" not in spec.lower():
            cfg = AlgoConfig.parse(f"{spec}:prio={args.priority}")
        algos.append(cfg)
    report = run_benchmark(
        outcomes_pool,
        gt_pool,
        n_list=n_list,
        t_list=t_list,
        opt_t=args.opt_T,
        algos=algos,
        replays=args.replays,
        gt_bootstrap=args.gt_bootstrap,
        gt_holdout=args.gt_holdout,
        curve=curve,
        kv=kv,
        n_gpus=args.n_gpus,
        seed=args.seed,
        workers=args.workers,
        startup_s=args.startup_s,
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
