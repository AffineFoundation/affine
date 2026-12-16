"""Sequential dueling crown mechanism for SN120 arena epochs.

Pure Python (stdlib only). Replaces TrueSkill as the crowning mechanism:

1. Data: binary right/wrong per (task, model); surviving models answer the same
   tasks with the same seeds. Both-right (1, 1) and both-wrong (0, 0) pairs are
   draws and carry no information — only discordant pairs (1, 0) / (0, 1) count.
2. Model & Allocation: discordant-only regularized Bradley-Terry MAP with exact
   Laplace posterior covariance (Newton-Raphson + Cholesky). Each duel wave uses
   Top-Two Thompson Sampling (TTTS) to focus the wave on the sampled leader,
   sampled challenger, empirical leader, LUCB challenger, and close contenders.
3. Elimination: LUCB-style anytime-valid elimination drops a LoRA once its
   discordant paired advantage vs the empirical leader is confidently below 0.
4. Stopping: anytime-valid Beta(1, 1) mixture sequential GLR stop at error
   ``delta`` (default 0.05), union-bounded across contenders via Ville's
   inequality, capped at the K-task budget (default 1024).
5. Task selection: favors tasks with middle solve rate ``4 * r * (1 - r)``
   estimated from prior metadata or non-wave players, skipping tasks that look
   all-solve or none-solve.
6. Large pools (N > 8 batches): starts with successive-halving wave(s) down to
   at most 8 batches before entering the TTTS + LUCB + GLR duel phase.

``base`` remains a reference player only: it anchors the Bradley-Terry scale
but can never be crowned and is never the leader for elimination purposes.
"""

from __future__ import annotations

import math
import random
from collections import deque
from statistics import NormalDist

_NORMAL = NormalDist()


def _valid_outcome(row: dict) -> int | None:
    if row.get("error"):
        return None
    if row.get("finish_reason") == "length":
        return 0
    val = row["correct"]
    return None if val is None else int(val)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _cholesky(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            Li = L[i]
            Lj = L[j]
            for k in range(j):
                s += Li[k] * Lj[k]
            if i == j:
                Li[j] = math.sqrt(max(mat[i][i] - s, 1e-12))
            else:
                Li[j] = (mat[i][j] - s) / Lj[j]
    return L


def _cholesky_solve(L: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        s = b[i]
        Li = L[i]
        for k in range(i):
            s -= Li[k] * y[k]
        y[i] = s / Li[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def _cholesky_inverse(L: list[list[float]]) -> list[list[float]]:
    n = len(L)
    cols = []
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        cols.append(_cholesky_solve(L, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def bt_laplace(
    wins: dict[str, dict[str, int]],
    players: list[str],
    *,
    task_outcomes: dict | None = None,
    init_theta: list[float] | None = None,
    ridge: float = 0.05,
    max_iters: int = 25,
) -> tuple[list[float], list[list[float]]]:
    """Discordant-only Bradley-Terry MAP and Laplace/Godambe posterior covariance.

    Maximizes:
        sum_{i<j} [w_ij * log(sigmoid(t_i - t_j)) + w_ji * log(sigmoid(t_j - t_i))]
        - 0.5 * ridge * sum_i t_i^2

    When ``task_outcomes`` is provided, returns the task-clustered Godambe
    sandwich covariance ``H^{-1} J H^{-1}`` (with ``J = ridge*I + sum_t g_t g_t^T``)
    so within-task correlation across shared answers does not shrink posterior
    variance. Returns ``(theta_map, cov_matrix)`` aligned with ``players``.
    """
    n = len(players)
    if n == 0:
        return [], []
    w = [[0.0] * n for _ in range(n)]
    d = [[0.0] * n for _ in range(n)]
    for i, p in enumerate(players):
        wp = wins[p]
        for j, q in enumerate(players):
            if i == j:
                continue
            wij = float(wp[q])
            w[i][j] = wij
    for i in range(n):
        for j in range(i + 1, n):
            tot = w[i][j] + w[j][i]
            d[i][j] = tot
            d[j][i] = tot

    theta = list(init_theta) if init_theta is not None and len(init_theta) == n else [0.0] * n

    def log_post(th: list[float]) -> float:
        val = -0.5 * ridge * sum(x * x for x in th)
        for i in range(n):
            ti = th[i]
            for j in range(i + 1, n):
                if d[i][j] == 0.0:
                    continue
                diff = ti - th[j]
                # log(sigmoid(diff)) = -log1p(exp(-diff))
                if diff >= 0.0:
                    ls_pos = -math.log1p(math.exp(-diff))
                    ls_neg = -diff + ls_pos
                else:
                    ls_neg = -math.log1p(math.exp(diff))
                    ls_pos = diff + ls_neg
                val += w[i][j] * ls_pos + w[j][i] * ls_neg
        return val

    cur_lp = log_post(theta)
    H = [[ridge if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_iters):
        g = [-ridge * theta[i] for i in range(n)]
        H = [[ridge if i == j else 0.0 for j in range(n)] for i in range(n)]
        for i in range(n):
            ti = theta[i]
            for j in range(i + 1, n):
                dij = d[i][j]
                if dij == 0.0:
                    continue
                pij = _sigmoid(ti - theta[j])
                g[i] += w[i][j] - dij * pij
                g[j] += w[j][i] - dij * (1.0 - pij)
                info = dij * pij * (1.0 - pij)
                H[i][i] += info
                H[j][j] += info
                H[i][j] -= info
                H[j][i] -= info
        if max(abs(x) for x in g) < 1e-8:
            break
        L = _cholesky(H)
        step = _cholesky_solve(L, g)
        scale = 1.0
        for _ in range(10):
            cand = [theta[i] + scale * step[i] for i in range(n)]
            cand_lp = log_post(cand)
            if cand_lp >= cur_lp - 1e-12:
                theta = cand
                cur_lp = cand_lp
                break
            scale *= 0.5
        else:
            break

    # Final Hessian at MAP for Laplace covariance Sigma = H^{-1}.
    H = [[ridge if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        ti = theta[i]
        for j in range(i + 1, n):
            dij = d[i][j]
            if dij == 0.0:
                continue
            pij = _sigmoid(ti - theta[j])
            info = dij * pij * (1.0 - pij)
            H[i][i] += info
            H[j][j] += info
            H[i][j] -= info
            H[j][i] -= info
    L = _cholesky(H)
    h_inv = _cholesky_inverse(L)
    if not task_outcomes:
        return theta, h_inv

    # Task-clustered Godambe sandwich covariance: H^{-1} (ridge*I + sum_t g_t g_t^T) H^{-1}.
    idx_map = {p: i for i, p in enumerate(players)}
    J = [[ridge if i == j else 0.0 for j in range(n)] for i in range(n)]
    pij_cache = [
        [_sigmoid(theta[i] - theta[j]) if i != j else 0.5 for j in range(n)]
        for i in range(n)
    ]
    for obs in task_outcomes.values():
        present = [(idx_map[p], v) for p, v in obs.items() if v is not None]
        if len(present) < 2:
            continue
        gt = [0.0] * n
        for a in range(len(present)):
            i, vi = present[a]
            pi_row = pij_cache[i]
            for b in range(a + 1, len(present)):
                j, vj = present[b]
                if vi != vj:
                    pij = pi_row[j]
                    delta = (1.0 if vi > vj else 0.0) - pij
                    gt[i] += delta
                    gt[j] -= delta
        for i in range(n):
            gi = gt[i]
            if gi == 0.0:
                continue
            Ji = J[i]
            for j in range(i, n):
                gj = gt[j]
                if gj != 0.0:
                    Ji[j] += gi * gj
    for i in range(n):
        for j in range(i + 1, n):
            J[j][i] = J[i][j]

    tmp = [[sum(h_inv[i][k] * J[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    cov = [[sum(tmp[i][k] * h_inv[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return theta, cov


def mixture_glr(w_leader: int, w_contender: int) -> float:
    """Anytime-valid Beta(1, 1) mixture log-likelihood ratio against H0: p <= 0.5.

    For discordant counts ``(w_leader, w_contender)`` with ``n = w_leader + w_contender``:
        M_n = 2^n * Beta(w_leader + 1, w_contender + 1)
    Under H0: p = 0.5, M_n is an exact nonnegative martingale with E[M_n] = 1,
    so P(exists n >= 1: log M_n >= log(1 / alpha)) <= alpha by Ville's inequality.
    Returns 0.0 when ``w_leader <= w_contender``.
    """
    if w_leader <= w_contender:
        return 0.0
    n = w_leader + w_contender
    val = (
        n * math.log(2.0)
        + math.lgamma(w_leader + 1)
        + math.lgamma(w_contender + 1)
        - math.lgamma(n + 2)
    )
    return max(0.0, val)


def _kl_bernoulli(p: float, q: float) -> float:
    q = min(1.0 - 1e-12, max(1e-12, q))
    out = 0.0
    if p > 0.0:
        out += p * math.log(p / q)
    if p < 1.0:
        out += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return out


def lucb_interval(wins: int, losses: int, threshold: float) -> tuple[float, float]:
    """Anytime-valid KL-LUCB confidence interval [lcb, ucb] for p = P(win | discordant)."""
    n = wins + losses
    if n == 0:
        return 0.0, 1.0
    phat = wins / n
    rad = (threshold + 0.5 * math.log(n + 1.0)) / n

    # Upper confidence bound: largest q in [phat, 1] with kl(phat || q) <= rad.
    if phat >= 1.0 - 1e-12:
        ucb = 1.0
    else:
        lo, hi = phat, 1.0 - 1e-12
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if _kl_bernoulli(phat, mid) <= rad:
                lo = mid
            else:
                hi = mid
        ucb = lo

    # Lower confidence bound: smallest q in [0, phat] with kl(phat || q) <= rad.
    if phat <= 1e-12:
        lcb = 0.0
    else:
        lo, hi = 1e-12, phat
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if _kl_bernoulli(phat, mid) <= rad:
                hi = mid
            else:
                lo = mid
        lcb = hi
    return lcb, ucb


def paired_advantage_winner(
    rows,
    players: list[str],
    *,
    positions: dict[str, int] | None = None,
    base_player: str = "base",
    ridge: float = 0.05,
) -> tuple[str, dict]:
    """Compute full-data argmax of discordant paired advantage (BT MAP).

    ``base_player`` participates in the paired graph to anchor the scale but is
    never eligible to win the crown.
    """
    player_set = set(players)
    batch_players = [p for p in players if p != base_player]
    if not batch_players:
        raise ValueError("no batch players")
    if positions is None:
        positions = {p: i for i, p in enumerate(batch_players)}

    tasks: dict = {}
    for row in rows:
        p = row["player"]
        if p not in player_set:
            raise ValueError(f"unknown player: {p}")
        task = tasks.setdefault(row["task_id"], {})
        if p in task:
            raise ValueError(f"duplicate outcome for task={row['task_id']} player={p}")
        task[p] = _valid_outcome(row)

    wins = {p: {q: 0 for q in players if q != p} for p in players}
    draws = {p: {q: 0 for q in players if q != p} for p in players}
    for task in tasks.values():
        present = [(p, v) for p, v in task.items() if v is not None]
        for idx in range(len(present)):
            p, vp = present[idx]
            for jdx in range(idx + 1, len(present)):
                q, vq = present[jdx]
                if vp > vq:
                    wins[p][q] += 1
                elif vq > vp:
                    wins[q][p] += 1
                else:
                    draws[p][q] += 1
                    draws[q][p] += 1

    theta, cov = bt_laplace(wins, players, ridge=ridge)
    scores = {}
    for i, p in enumerate(players):
        w_tot = sum(wins[p].values())
        l_tot = sum(wins[q][p] for q in players if q != p)
        d_tot = sum(draws[p].values())
        scores[p] = {
            "theta": theta[i],
            "sigma": math.sqrt(max(cov[i][i], 1e-12)),
            "discordant_wins": w_tot,
            "discordant_losses": l_tot,
            "draws": d_tot,
            "paired_games": w_tot + l_tot + d_tot,
        }

    eligible = [p for p in batch_players if scores[p]["paired_games"] > 0]
    if not eligible:
        raise ValueError("no batch with paired evidence")
    winner = max(eligible, key=lambda p: (scores[p]["theta"], -positions[p]))
    return winner, scores


class DuelScheduler:
    """Adaptive dueling scheduler (TTTS + LUCB elimination + sequential GLR stop).

    Deterministic given ``seed``.
    """

    def __init__(
        self,
        task_ids,
        players,
        *,
        positions: dict[str, int] | None = None,
        base_player: str = "base",
        wave_size: int = 64,
        delta: float = 0.05,
        min_waves: int = 2,
        seed: int = 0,
        task_priors: dict | None = None,
        halving_cap: int = 8,
        ttts_draws: int = 64,
        close_prob: float = 0.05,
        skip_min_answers: int = 3,
        skip_extreme: tuple[float, float] = (0.05, 0.95),
        ridge: float = 0.05,
    ):
        if wave_size < 1:
            raise ValueError("wave_size must be >= 1")
        if not (0.0 < delta < 1.0):
            raise ValueError("delta must be in (0, 1)")
        if min_waves < 1:
            raise ValueError("min_waves must be >= 1")
        if halving_cap < 2:
            raise ValueError("halving_cap must be >= 2")
        if ttts_draws < 2:
            raise ValueError("ttts_draws must be >= 2")

        self.task_ids = list(task_ids)
        self._task_index = {tid: idx for idx, tid in enumerate(self.task_ids)}
        self.players = list(players)
        if len(set(self.players)) != len(self.players):
            raise ValueError("duplicate player name")
        self.base_player = base_player
        self._has_base = base_player in self.players
        self.batch_players = [p for p in self.players if p != base_player]
        if not self.batch_players:
            raise ValueError("at least one batch player is required")

        if positions is None:
            self.positions = {p: i for i, p in enumerate(self.batch_players)}
        else:
            self.positions = {p: positions[p] for p in self.batch_players}

        self.wave_size = int(wave_size)
        self.delta = float(delta)
        self.min_waves = int(min_waves)
        self.seed = int(seed)
        self.task_priors = dict(task_priors) if task_priors else {}
        self.halving_cap = int(halving_cap)
        self.ttts_draws = int(ttts_draws)
        self.close_prob = float(close_prob)
        self.skip_min_answers = int(skip_min_answers)
        self.skip_extreme = (float(skip_extreme[0]), float(skip_extreme[1]))
        self.ridge = float(ridge)

        self._rng = random.Random(self.seed)
        self._player_set = set(self.players)
        self._surviving_batches = list(self.batch_players)
        self._retired: dict[str, int] = {}
        self._newly_retired: list[str] = []
        self._phase = "halving" if len(self.batch_players) > self.halving_cap else "duel"
        self._waves_completed = 0
        self._stop_reason: str | None = "budget_exhausted" if not self.task_ids else None

        # Union-bounded anytime-valid GLR threshold across initial contenders.
        n_contenders = max(1, len(self.batch_players) - 1)
        self.glr_threshold = math.log(n_contenders / self.delta)

        self.outcomes: list[dict] = []
        self._task_outcomes: dict = {}
        self._wins: dict[str, dict[str, int]] = {
            p: {q: 0 for q in self.players if q != p} for p in self.players
        }
        self._draws: dict[str, dict[str, int]] = {
            p: {q: 0 for q in self.players if q != p} for p in self.players
        }

        self._theta: dict[str, float] = {p: 0.0 for p in self.players}
        self._sigma: dict[str, float] = {p: 1.0 / math.sqrt(self.ridge) for p in self.players}
        self._cov: list[list[float]] = [
            [1.0 / self.ridge if i == j else 0.0 for j in range(len(self.players))]
            for i in range(len(self.players))
        ]
        self._leader: str | None = None
        self._sampled_leader: str | None = None
        self._sampled_challenger: str | None = None
        self._glr_vs_leader: dict[str, float] = {}
        self._lucb_vs_leader: dict[str, tuple[float, float]] = {}
        self._min_glr: float | None = None
        self._skipped_tasks: int = 0
        self._history: list[dict] = []

    def done(self) -> bool:
        return self._stop_reason is not None

    def _choose_wave_batches(self) -> list[str]:
        """Select batch players for the next wave using halving or TTTS."""
        surviving = list(self._surviving_batches)
        if (
            self._phase == "halving"
            or self._waves_completed < self.min_waves
            or len(surviving) <= 2
        ):
            self._sampled_leader = self._leader
            self._sampled_challenger = (
                next((p for p in surviving if p != self._leader), None)
                if self._leader is not None
                else None
            )
            return surviving

        # Top-Two Thompson Sampling over the discordant-only BT Laplace posterior
        # restricted to surviving batch players (base excluded).
        idx_map = {p: i for i, p in enumerate(self.players)}
        s_idx = [idx_map[p] for p in surviving]
        m = len(surviving)
        mu_s = [self._theta[p] for p in surviving]
        cov_s = [[self._cov[s_idx[i]][s_idx[j]] for j in range(m)] for i in range(m)]
        L_s = _cholesky(cov_s)

        gauss = self._rng.gauss
        top1_counts = [0] * m
        top2_counts = [0] * m
        sampled_leader_idx: int | None = None
        sampled_challenger_idx: int | None = None

        for draw_i in range(self.ttts_draws):
            z = [gauss(0.0, 1.0) for _ in range(m)]
            sample = [
                mu_s[i] + sum(L_s[i][k] * z[k] for k in range(i + 1)) for i in range(m)
            ]
            # Argmax and runner-up in this Thompson draw.
            best = max(range(m), key=lambda i: sample[i])
            second = max((i for i in range(m) if i != best), key=lambda i: sample[i])
            top1_counts[best] += 1
            top2_counts[best] += 1
            top2_counts[second] += 1
            if draw_i == 0:
                sampled_leader_idx = best
            elif sampled_challenger_idx is None and best != sampled_leader_idx:
                sampled_challenger_idx = best

        assert sampled_leader_idx is not None
        self._sampled_leader = surviving[sampled_leader_idx]
        if sampled_challenger_idx is not None:
            self._sampled_challenger = surviving[sampled_challenger_idx]
        else:
            # Fallback to the most threatening LUCB challenger (lowest GLR vs leader).
            others = [p for p in surviving if p != self._sampled_leader]
            self._sampled_challenger = min(
                others,
                key=lambda p: (self._glr_vs_leader.get(p, 0.0), self.positions[p]),
            )

        selected = {self._sampled_leader, self._sampled_challenger}
        if self._leader in surviving:
            selected.add(self._leader)
            # Always include the LUCB most-threatening challenger against empirical
            # leader so no un-eliminated contender can starve.
            others = [p for p in surviving if p != self._leader]
            if others:
                lucb_chal = min(
                    others,
                    key=lambda p: (self._glr_vs_leader.get(p, 0.0), self.positions[p]),
                )
                selected.add(lucb_chal)
        # Include any surviving contender still close in Thompson top-2 frequency.
        min_hits = max(1, int(math.ceil(self.close_prob * self.ttts_draws)))
        for i, p in enumerate(surviving):
            if top2_counts[i] >= min_hits:
                selected.add(p)

        return [p for p in surviving if p in selected]

    def _select_wave_tasks(self, wave_players: list[str]) -> list:
        """Select up to wave_size tasks favoring mid-difficulty tasks that split the field.

        Only picks tasks unanswered by every player in ``wave_players`` so all
        players in the wave stay strictly paired and selection is symmetric
        (zero bias between wave players). Tasks whose solve rate among other
        players (or prior metadata) looks all-solve or none-solve are skipped.
        """
        wave_set = set(wave_players)
        lo_ext, hi_ext = self.skip_extreme
        candidates = []
        skipped = 0

        for idx, tid in enumerate(self.task_ids):
            obs = self._task_outcomes.get(tid)
            if obs is not None and any(p in obs for p in wave_set):
                continue

            # Estimate task difficulty from players NOT in this wave (symmetric
            # w.r.t. wave_players) or optional task_priors.
            other_vals = (
                [v for p, v in obs.items() if p not in wave_set and v is not None]
                if obs
                else []
            )
            if len(other_vals) >= self.skip_min_answers:
                r = sum(other_vals) / len(other_vals)
                if r <= 0.0 or r >= 1.0:
                    skipped += 1
                    continue
                score = 4.0 * r * (1.0 - r)
            elif other_vals:
                r = sum(other_vals) / len(other_vals)
                score = 0.5 + 0.5 * (4.0 * r * (1.0 - r))
            elif tid in self.task_priors:
                r = float(self.task_priors[tid])
                if r <= lo_ext or r >= hi_ext:
                    skipped += 1
                    continue
                score = 4.0 * r * (1.0 - r)
            else:
                score = 0.5

            candidates.append((-score, idx, tid))

        self._skipped_tasks = skipped
        if not candidates:
            return []
        candidates.sort()
        return [tid for _, _, tid in candidates[: self.wave_size]]

    def next_wave(self) -> tuple[list, list[str]]:
        """Return ``(task_ids, players)`` for the next wave, or ``([], [])`` if done."""
        if self.done():
            return [], []
        wave_batches = self._choose_wave_batches()
        wave_players = (
            [self.base_player, *wave_batches] if self._has_base else list(wave_batches)
        )
        wave_tasks = self._select_wave_tasks(wave_players)
        if not wave_tasks:
            self._stop_reason = "budget_exhausted"
            return [], []
        return wave_tasks, wave_players

    def _ingest(self, outcomes) -> None:
        for row in outcomes:
            p = row["player"]
            tid = row["task_id"]
            if p not in self._player_set:
                raise ValueError(f"unknown player: {p}")
            task = self._task_outcomes.setdefault(tid, {})
            if p in task:
                raise ValueError(f"duplicate outcome for task={tid} player={p}")
            val = _valid_outcome(row)
            if val is not None:
                for other, other_val in task.items():
                    if other_val is None:
                        continue
                    if val > other_val:
                        self._wins[p][other] += 1
                    elif other_val > val:
                        self._wins[other][p] += 1
                    else:
                        self._draws[p][other] += 1
                        self._draws[other][p] += 1
            task[p] = val
            self.outcomes.append(row)

    def _has_paired_evidence(self, p: str) -> bool:
        return (
            sum(self._wins[p].values())
            + sum(self._wins[q][p] for q in self.players if q != p)
            + sum(self._draws[p].values())
        ) > 0

    def _update_model(self) -> None:
        init_theta = [self._theta[p] for p in self.players]
        theta, cov = bt_laplace(
            self._wins,
            self.players,
            task_outcomes=self._task_outcomes,
            init_theta=init_theta,
            ridge=self.ridge,
        )
        self._cov = cov
        for i, p in enumerate(self.players):
            self._theta[p] = theta[i]
            self._sigma[p] = math.sqrt(max(cov[i][i], 1e-12))

        eligible = [p for p in self._surviving_batches if self._has_paired_evidence(p)]
        if not eligible:
            self._leader = None
        else:
            self._leader = max(
                eligible, key=lambda p: (self._theta[p], -self.positions[p])
            )

    def _has_remaining_tasks(self) -> bool:
        # Quick check if any task remains unanswered by all surviving batches.
        surv_set = set(self._surviving_batches)
        if self._has_base:
            surv_set.add(self.base_player)
        lo_ext, hi_ext = self.skip_extreme
        for tid in self.task_ids:
            obs = self._task_outcomes.get(tid)
            if obs is not None and any(p in obs for p in surv_set):
                continue
            if obs is None and tid in self.task_priors:
                r = float(self.task_priors[tid])
                if r <= lo_ext or r >= hi_ext:
                    continue
            return True
        return False

    def record(self, outcomes) -> dict:
        """Record graded outcomes for a wave, update posterior, eliminate & check stop."""
        self._ingest(outcomes)
        self._waves_completed += 1
        self._newly_retired = []

        self._update_model()

        if self._leader is None:
            self._glr_vs_leader = {}
            self._lucb_vs_leader = {}
            self._min_glr = None
            if not self._has_remaining_tasks():
                self._stop_reason = "budget_exhausted"
            st = self.state()
            self._history.append(self._wave_summary(st))
            return st

        # Phase 1: Successive halving when N > halving_cap (default 8).
        if self._phase == "halving":
            keep_n = max(self.halving_cap, math.ceil(len(self._surviving_batches) / 2))
            ranked = sorted(
                self._surviving_batches,
                key=lambda p: (-self._theta[p], self.positions[p]),
            )
            kept_set = set(ranked[:keep_n])
            for p in self._surviving_batches:
                if p not in kept_set:
                    self._retired[p] = self._waves_completed
                    self._newly_retired.append(p)
            self._surviving_batches = [p for p in self._surviving_batches if p in kept_set]
            if len(self._surviving_batches) <= self.halving_cap:
                self._phase = "duel"
            # Recompute leader among surviving after halving.
            self._leader = max(
                self._surviving_batches,
                key=lambda p: (self._theta[p], -self.positions[p]),
            )

        # Compute discordant GLR and LUCB intervals against empirical leader.
        contenders = [p for p in self._surviving_batches if p != self._leader]
        glrs: dict[str, float] = {}
        lucbs: dict[str, tuple[float, float]] = {}
        for c in contenders:
            wl = self._wins[self._leader][c]
            wc = self._wins[c][self._leader]
            glrs[c] = mixture_glr(wl, wc)
            lucbs[c] = lucb_interval(wc, wl, self.glr_threshold)
        self._glr_vs_leader = glrs
        self._lucb_vs_leader = lucbs
        self._min_glr = min(glrs.values()) if glrs else float("inf")

        # Phase 2: LUCB elimination & anytime-valid GLR stopping (only in duel phase).
        if self._phase == "duel" and self._waves_completed >= self.min_waves:
            for c in list(contenders):
                if glrs[c] >= self.glr_threshold:
                    self._retired[c] = self._waves_completed
                    self._newly_retired.append(c)
            if self._newly_retired:
                ret_set = set(self._newly_retired)
                self._surviving_batches = [
                    p for p in self._surviving_batches if p not in ret_set
                ]

            if len(self._surviving_batches) <= 1:
                self._stop_reason = "glr_stop"
            elif self._min_glr is not None and self._min_glr >= self.glr_threshold:
                self._stop_reason = "glr_stop"
            elif not self._has_remaining_tasks():
                self._stop_reason = "budget_exhausted"
        elif not self._has_remaining_tasks():
            self._stop_reason = "budget_exhausted"

        st = self.state()
        self._history.append(self._wave_summary(st))
        return st

    def _wave_summary(self, st: dict) -> dict:
        return {
            "wave": st["wave"],
            "phase": st["phase"],
            "tasks_touched": st["tasks_touched"],
            "generations_used": st["generations_used"],
            "leader": st["leader"],
            "sampled_leader": st["sampled_leader"],
            "sampled_challenger": st["sampled_challenger"],
            "min_glr": st["min_glr"],
            "surviving_batches": list(st["surviving_batches"]),
            "newly_retired": list(st["newly_retired"]),
            "stop_reason": st["stop_reason"],
        }

    def winner(self) -> str:
        """Return the crowned batch player (argmax of discordant BT MAP; never base)."""
        if not self.outcomes:
            raise ValueError("no outcomes recorded")
        eligible = [p for p in self._surviving_batches if self._has_paired_evidence(p)]
        if not eligible:
            eligible = [p for p in self.batch_players if self._has_paired_evidence(p)]
        if not eligible:
            raise ValueError("no batch with paired evidence")
        return max(eligible, key=lambda p: (self._theta[p], -self.positions[p]))

    def state(self) -> dict:
        """Return a JSON-serializable snapshot of scheduler state for logging."""
        players_info = {}
        for p in self.players:
            w_tot = sum(self._wins[p].values())
            l_tot = sum(self._wins[q][p] for q in self.players if q != p)
            d_tot = sum(self._draws[p].values())
            players_info[p] = {
                "theta": self._theta[p],
                "sigma": self._sigma[p],
                "discordant_wins": w_tot,
                "discordant_losses": l_tot,
                "draws": d_tot,
                "n_tasks": sum(
                    1 for t in self._task_outcomes.values() if t.get(p) is not None
                ),
            }
        return {
            "wave": self._waves_completed,
            "phase": self._phase,
            "tasks_touched": len(self._task_outcomes),
            "tasks_budget": len(self.task_ids),
            "skipped_tasks": self._skipped_tasks,
            "generations_used": len(self.outcomes),
            "generations_full": len(self.players) * len(self.task_ids),
            "done": self.done(),
            "stop_reason": self._stop_reason,
            "leader": self._leader,
            "sampled_leader": self._sampled_leader,
            "sampled_challenger": self._sampled_challenger,
            "glr_threshold": self.glr_threshold,
            "min_glr": None
            if self._min_glr is None or math.isinf(self._min_glr)
            else self._min_glr,
            "glr_vs_leader": dict(self._glr_vs_leader),
            "lucb_vs_leader": {k: list(v) for k, v in self._lucb_vs_leader.items()},
            "surviving_batches": list(self._surviving_batches),
            "retired": dict(self._retired),
            "newly_retired": list(self._newly_retired),
            "players": players_info,
            "history": list(self._history),
        }


async def run_duel_waves(
    scheduler: DuelScheduler,
    run_wave,
    *,
    on_retire=None,
    on_wave=None,
) -> dict:
    """Minimal async hook for run_pod to drive DuelScheduler wave by wave.

    ``run_wave(task_ids, active_players)`` generates and grades one wave across
    all GPUs and returns the wave's outcome rows. ``on_retire(retired_players)``
    unloads newly retired LoRAs via ``POST /v1/unload_lora_adapter``.
    ``on_wave(state)`` logs progress or updates ``heartbeat.json``.
    """
    while not scheduler.done():
        task_ids, active_players = scheduler.next_wave()
        if not task_ids:
            break
        outcomes = await run_wave(task_ids, active_players)
        st = scheduler.record(outcomes)
        if on_wave is not None:
            on_wave(st)
        if on_retire is not None and st["newly_retired"]:
            await on_retire(st["newly_retired"])
    return scheduler.state()


class DuelRequestSource:
    """Saturating request-source adapter around DuelScheduler for run_pod's work queue.

    Feeds a shared dispatcher that keeps each vLLM server's in-flight count at a
    target:
    - ``pull(n)`` returns up to ``n`` ``(task_id, seed, player)`` tuples and never
      returns empty while unissued task budget remains and ``not done()``.
    - Wave size in requests stays constant (``wave_requests``, defaulting to
      ``scheduler.wave_size * len(scheduler.players)``): as contenders retire,
      surviving contenders receive proportionally more tasks per wave.
    - Prefetches the next wave before the current wave drains so stragglers stay
      in-flight without idling GPU slots.
    - Every issued task is issued to all current survivors (+ ``base`` if present)
      with the exact same ``seed`` so pairs remain complete.
    - ``record(outcome)`` streams single completed outcomes, updating the
      discordant-only BT Laplace posterior incrementally and invoking
      ``on_retire(retired_players)`` (e.g. ``/v1/unload_lora_adapter``).
    """

    def __init__(
        self,
        scheduler: DuelScheduler,
        *,
        task_seeds: dict | None = None,
        wave_requests: int | None = None,
        update_every: int | None = None,
        on_retire=None,
    ):
        self.scheduler = scheduler
        if task_seeds is None:
            self.task_seeds = {tid: idx for idx, tid in enumerate(scheduler.task_ids)}
        else:
            self.task_seeds = dict(task_seeds)
        self.wave_requests = (
            int(wave_requests)
            if wave_requests is not None
            else scheduler.wave_size * len(scheduler.players)
        )
        if self.wave_requests < 1:
            raise ValueError("wave_requests must be >= 1")
        self.update_every = (
            int(update_every)
            if update_every is not None
            else max(1, len(scheduler.players))
        )
        if self.update_every < 1:
            raise ValueError("update_every must be >= 1")
        self.on_retire = on_retire

        self._pending: deque[tuple] = deque()
        self._in_flight: set[tuple] = set()
        self._issued_tasks: set = set()
        self._issued_waves: list[dict] = []
        self._outcomes_since_update = 0
        self._retired_queue: list[str] = []
        self._halving_min_tasks = min(scheduler.wave_size, len(scheduler.task_ids))
        self._duel_min_tasks = min(
            scheduler.min_waves * scheduler.wave_size, len(scheduler.task_ids)
        )

    def done(self) -> bool:
        return self.scheduler.done()

    def winner(self) -> str:
        return self.scheduler.winner()

    def in_flight_count(self) -> int:
        return len(self._in_flight)

    def pending_count(self) -> int:
        return len(self._pending)

    def drain_newly_retired(self) -> list[str]:
        out = list(self._retired_queue)
        self._retired_queue.clear()
        return out

    def _current_wave_players(self) -> list[str]:
        """All current survivors (+ base) so every issued task stays fully paired."""
        s = self.scheduler
        if s._has_base:
            return [s.base_player, *s._surviving_batches]
        return list(s._surviving_batches)

    def _select_unissued_tasks(self, n_tasks: int, wave_players: list[str]) -> list:
        """Select up to n_tasks unissued tasks favoring middle-difficulty splitters."""
        s = self.scheduler
        wave_set = set(wave_players)
        lo_ext, hi_ext = s.skip_extreme
        candidates = []
        skipped = 0

        for idx, tid in enumerate(s.task_ids):
            if tid in self._issued_tasks:
                continue
            obs = s._task_outcomes.get(tid)
            if obs is not None and any(p in obs for p in wave_set):
                continue

            other_vals = (
                [v for p, v in obs.items() if p not in wave_set and v is not None]
                if obs
                else []
            )
            if len(other_vals) >= s.skip_min_answers:
                r = sum(other_vals) / len(other_vals)
                if r <= 0.0 or r >= 1.0:
                    skipped += 1
                    continue
                score = 4.0 * r * (1.0 - r)
            elif other_vals:
                r = sum(other_vals) / len(other_vals)
                score = 0.5 + 0.5 * (4.0 * r * (1.0 - r))
            elif tid in s.task_priors:
                r = float(s.task_priors[tid])
                if r <= lo_ext or r >= hi_ext:
                    skipped += 1
                    continue
                score = 4.0 * r * (1.0 - r)
            else:
                score = 0.5
            candidates.append((-score, idx, tid))

        s._skipped_tasks = skipped
        if not candidates:
            return []
        candidates.sort()
        return [tid for _, _, tid in candidates[:n_tasks]]

    def has_budget(self) -> bool:
        """True if unissued non-skipped tasks or queued requests remain."""
        if self._pending:
            return True
        if self.done():
            return False
        return bool(self._select_unissued_tasks(1, self._current_wave_players()))

    def _enqueue_next_wave(self) -> bool:
        """Prefetch the next wave sized to keep request count constant = wave_requests."""
        if self.done():
            return False
        wave_players = self._current_wave_players()
        if not wave_players:
            return False
        tasks_per_wave = max(1, math.ceil(self.wave_requests / len(wave_players)))
        wave_tasks = self._select_unissued_tasks(tasks_per_wave, wave_players)
        if not wave_tasks:
            return False
        for tid in wave_tasks:
            self._issued_tasks.add(tid)
            seed = self.task_seeds.get(tid, self.scheduler._task_index[tid])
            for p in wave_players:
                self._pending.append((tid, seed, p))
        self._issued_waves.append(
            {
                "wave": len(self._issued_waves) + 1,
                "tasks": len(wave_tasks),
                "players": list(wave_players),
                "requests": len(wave_tasks) * len(wave_players),
            }
        )
        return True

    def pull(self, n: int) -> list[tuple]:
        """Pull up to ``n`` ``(task_id, seed, player)`` requests for dispatch.

        Prefetches new waves before the current wave drains so GPU slots stay
        saturated even with stragglers. Never returns empty while budget remains
        and ``not done()``.
        """
        if n <= 0 or self.done():
            return []
        while len(self._pending) < n and not self.done():
            if not self._enqueue_next_wave():
                break
        batch = []
        while len(batch) < n and self._pending:
            req = self._pending.popleft()
            self._in_flight.add((req[0], req[2]))
            batch.append(req)
        return batch

    def _prune_retired_from_pending(self, retired_set: set[str]) -> None:
        if not self._pending or not retired_set:
            return
        self._pending = deque(req for req in self._pending if req[2] not in retired_set)

    def _paired_tasks_completed(self) -> int:
        """Number of tasks with >= 2 valid batch-player outcomes."""
        s = self.scheduler
        batch_set = set(s.batch_players)
        count = 0
        for obs in s._task_outcomes.values():
            valid_batches = sum(
                1 for p, v in obs.items() if p in batch_set and v is not None
            )
            if valid_batches >= 2:
                count += 1
        return count

    def _refresh_posterior(self) -> None:
        s = self.scheduler
        s._newly_retired = []
        s._update_model()

        if s._leader is None:
            s._glr_vs_leader = {}
            s._lucb_vs_leader = {}
            s._min_glr = None
            return

        paired_done = self._paired_tasks_completed()
        newly_retired: list[str] = []

        # Successive-halving cut once halving_min_tasks have paired completions.
        if s._phase == "halving" and paired_done >= self._halving_min_tasks:
            keep_n = max(s.halving_cap, math.ceil(len(s._surviving_batches) / 2))
            ranked = sorted(
                s._surviving_batches,
                key=lambda p: (-s._theta[p], s.positions[p]),
            )
            kept_set = set(ranked[:keep_n])
            for p in s._surviving_batches:
                if p not in kept_set:
                    s._retired[p] = len(self._issued_waves)
                    newly_retired.append(p)
            s._surviving_batches = [p for p in s._surviving_batches if p in kept_set]
            if len(s._surviving_batches) <= s.halving_cap:
                s._phase = "duel"
            s._leader = max(
                s._surviving_batches,
                key=lambda p: (s._theta[p], -s.positions[p]),
            )

        # Discordant GLR and LUCB intervals against empirical leader.
        contenders = [p for p in s._surviving_batches if p != s._leader]
        glrs: dict[str, float] = {}
        lucbs: dict[str, tuple[float, float]] = {}
        for c in contenders:
            wl = s._wins[s._leader][c]
            wc = s._wins[c][s._leader]
            glrs[c] = mixture_glr(wl, wc)
            lucbs[c] = lucb_interval(wc, wl, s.glr_threshold)
        s._glr_vs_leader = glrs
        s._lucb_vs_leader = lucbs
        s._min_glr = min(glrs.values()) if glrs else float("inf")

        if s._phase == "duel" and paired_done >= self._duel_min_tasks:
            for c in list(contenders):
                if glrs[c] >= s.glr_threshold:
                    s._retired[c] = len(self._issued_waves)
                    newly_retired.append(c)
            if newly_retired:
                ret_set = set(newly_retired)
                s._surviving_batches = [
                    p for p in s._surviving_batches if p not in ret_set
                ]

            if len(s._surviving_batches) <= 1 or (
                s._min_glr is not None and s._min_glr >= s.glr_threshold
            ):
                s._stop_reason = "glr_stop"
                self._pending.clear()

        if newly_retired:
            s._newly_retired = list(newly_retired)
            self._prune_retired_from_pending(set(newly_retired))
            self._retired_queue.extend(newly_retired)
            if self.on_retire is not None:
                self.on_retire(list(newly_retired))

    def record(self, outcome: dict) -> dict:
        """Record one completed outcome as it streams in and update incrementally."""
        s = self.scheduler
        self._in_flight.discard((outcome["task_id"], outcome["player"]))
        s._ingest([outcome])
        self._outcomes_since_update += 1

        budget_drained = (
            not self._pending
            and not self._in_flight
            and not self._select_unissued_tasks(1, self._current_wave_players())
        )
        if self._outcomes_since_update >= self.update_every or budget_drained:
            self._outcomes_since_update = 0
            self._refresh_posterior()

        if budget_drained and s._stop_reason is None:
            s._stop_reason = "budget_exhausted"

        return self.state()

    def state(self) -> dict:
        st = self.scheduler.state()
        st.update(
            {
                "wave_requests": self.wave_requests,
                "issued_waves": len(self._issued_waves),
                "issued_wave_history": list(self._issued_waves),
                "issued_tasks": len(self._issued_tasks),
                "pending_requests": len(self._pending),
                "in_flight_requests": len(self._in_flight),
            }
        )
        return st

