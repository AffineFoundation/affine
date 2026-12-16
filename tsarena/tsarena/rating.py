"""Independent epoch ratings. A game is (left index, right index, sign)."""

import math
import random
from itertools import combinations
from statistics import NormalDist, fmean

MU = 25.0
SIGMA = MU / 3
BETA = SIGMA / 2


def margin(p):
    return math.sqrt(2) * BETA * NormalDist().inv_cdf((1 + p) / 2)


def _update(a, b, result, eps):
    ma, sa = a
    mb, sb = b
    va, vb = sa * sa, sb * sb
    c = math.sqrt(va + vb + 2 * BETA * BETA)
    d = (ma - mb) / c
    if result:
        x = result * d - eps / c
        v = math.sqrt(2 / math.pi) * math.exp(-x * x / 2) / math.erfc(-x / math.sqrt(2))
        w = v * (v + x)
        v *= result
    else:
        lo, hi = -eps / c - d, eps / c - d
        # Reflect into the left tail to avoid subtracting two CDFs near one.
        if d < 0:
            lo, hi = -hi, -lo
        z = math.erfc(-hi / math.sqrt(2)) - math.erfc(-lo / math.sqrt(2))
        l = math.sqrt(2 / math.pi) * math.exp(-lo * lo / 2) / z
        h = math.sqrt(2 / math.pi) * math.exp(-hi * hi / 2) / z
        v = l - h
        w = v * v + hi * h - lo * l
        if d < 0:
            v = -v
    return (
        (ma + va * v / c, sa * math.sqrt(1 - va * w / (c * c))),
        (mb - vb * v / c, sb * math.sqrt(1 - vb * w / (c * c))),
    )


def update(a, b, result, draw_probability=0.1):
    return _update(a, b, result, margin(draw_probability))


def expand(rows, players):
    tasks = {}
    for row in rows:
        task = tasks.setdefault(row["task_id"], {})
        p = row["player"]
        if p in task or p not in players:
            raise ValueError("duplicate or unknown player")
        task[p] = (
            None if row.get("error") else 0 if row.get("finish_reason") == "length" else row["correct"]
        )
    matrix = {
        p: {q: {"win": 0, "draw": 0, "loss": 0, "dropped": 0} for q in players if q != p}
        for p in players
    }
    games = []
    for key in sorted(tasks):
        task = tasks[key]
        group = []
        for i, j in combinations(range(len(players)), 2):
            p, q = players[i], players[j]
            a, b = task.get(p), task.get(q)
            if None in (a, b):
                matrix[p][q]["dropped"] += 1
                matrix[q][p]["dropped"] += 1
            else:
                result = int(a) - int(b)
                group.append((i, j, result))
                matrix[p][q][("draw", "win", "loss")[result]] += 1
                matrix[q][p][("draw", "loss", "win")[result]] += 1
        games.append(group)
    stats = {}
    for p in players:
        valid = [t[p] for t in tasks.values() if t.get(p) is not None]
        stats[p] = dict(
            accuracy=fmean(valid) if valid else None,
            errors=len(tasks) - len(valid),
            **{k: sum(m[k] for m in matrix[p].values()) for k in ("win", "draw", "loss", "dropped")},
        )
    return games, matrix, stats


def _games(groups):
    games = [g for group in groups for g in group]
    rate = sum(g[2] == 0 for g in games) / max(1, len(games))
    return games, min(0.98, max(0.05, rate))


def _play(games, n, rng, eps):
    ratings = [(MU, SIGMA)] * n
    rng.shuffle(games)
    for i, j, result in games:
        ratings[i], ratings[j] = _update(ratings[i], ratings[j], result, eps)
    return ratings


def rate(rows, players, seed=0, repeats=20):
    groups, matrix, stats = expand(rows, players)
    games, p = _games(groups)
    rng = random.Random(seed)
    runs = [_play(games, len(players), rng, margin(p)) for _ in range(repeats)]
    for name, samples in zip(players, zip(*runs), strict=True):
        mu, sigma = map(fmean, zip(*samples))
        stats[name].update(mu=mu, sigma=sigma, conservative=mu - 3 * sigma)
    return {
        "players": stats,
        "matrix": matrix,
        "draw_probability": p,
        "games": len(games),
        "shuffles": repeats,
    }


def crown(stats, positions):
    eligible = [
        p
        for p in positions
        if p != "base" and p in stats and stats[p]["win"] + stats[p]["draw"] + stats[p]["loss"]
    ]
    if not eligible:
        raise ValueError("no batch with paired evidence")
    return max(eligible, key=lambda p: (stats[p]["mu"], stats[p]["conservative"], -positions[p]))


def _resample(args):
    groups, n, seeds = args
    taus = []
    matches = []
    tops = [0] * n
    for seed, split in seeds:
        rng = random.Random(seed)

        def rank(sample, rng=rng):
            games, p = _games(sample)
            ratings = _play(games, n, rng, margin(p))
            order = list(range(n))
            rng.shuffle(order)
            return sorted(order, key=lambda index: ratings[index][0], reverse=True)

        if split:
            sample = rng.sample(groups, len(groups))
            mid = len(sample) // 2
            a, b = rank(sample[:mid]), rank(sample[mid:])
            matches.append(a[0] == b[0])
            taus.append(fmean(1 if b.index(i) < b.index(j) else -1 for i, j in combinations(a, 2)))
        else:
            tops[rank(rng.choices(groups, k=len(groups)))[0]] += 1
    return taus, matches, tops


def stability(rows, players, seed=1, splits=200, bootstrap=1000, workers=1):
    groups, _, _ = expand(rows, players)
    rng = random.Random(seed)
    seeds = [(rng.getrandbits(128), i < splits) for i in range(splits + bootstrap)]
    jobs = [(groups, len(players), seeds[i::workers]) for i in range(workers)]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_resample, jobs))
    else:
        results = [_resample(jobs[0])]
    tau, agreement, tops = zip(*results)
    return {
        "kendall_tau": fmean(x for r in tau for x in r),
        "top1_agreement": fmean(x for r in agreement for x in r),
        "bootstrap_top1": {p: sum(r[i] for r in tops) / bootstrap for i, p in enumerate(players)},
        "splits": splits,
        "bootstrap": bootstrap,
        "shuffles_per_resample": 1,
    }
