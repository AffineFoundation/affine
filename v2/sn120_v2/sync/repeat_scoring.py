"""SN120 repeat-pair training weights. Offline only, no chain or wallet access.

Ported from the approved Affine repeat-pair specification.

Input is a chronological list of completed rounds, each a list of uniquely
identified evaluated batches. Deltas and paired SEs must use the same units.
Use one entry per final result. Failed attempts and retried copies are excluded.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from statistics import median
from typing import Iterable, Mapping, Sequence

WINDOW = 16
HALF_CREDIT_SE = 0.5
WEIGHTS_RULE = "repeat_pair"


@dataclass(frozen=True)
class Result:
    key: str
    delta: float
    se: float
    batch_id: str


def _max_weight_matching_pure(positive: list[tuple[float, int]]) -> float:
    """Exact maximum-weight matching on cross-round pairs without networkx.

    Vertices are sorted descending by value (v, round_id). Edge (i, j) with i < j
    exists iff round_id[i] != round_id[j] and has weight min(v_i, v_j) = v_j.
    Uses branch-and-bound with the tight upper bound sum(remaining[1::2]).
    """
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
        vi, ti = positive[idx]
        used[idx] = True
        # Try matching idx with a later vertex from a different round.
        # Among unused vertices in the same round, matching the highest-value one
        # dominates matching a lower-value one when idx is already the higher endpoint.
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
        # Or leave idx unmatched.
        dfs(idx + 1, acc)

    dfs(0, 0.0)
    return best


def confirmed(entries: Iterable[tuple[int, float]]) -> float:
    """Maximum sum of weaker credits across disjoint cross-round pairs."""
    positive = sorted(((float(v), int(t)) for t, v in entries if v > 0), reverse=True)
    if len(positive) < 2:
        return 0.0
    if len({t for _v, t in positive}) == len(positive):
        # Adjacent descending pairs maximize the sum of pair minima.
        return fsum(v for v, _t in positive[1::2])
    # Only needed if a hotkey has multiple evaluated batches in one round.
    # The maximum is over disjoint pairs of submissions, never same-round pairs.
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


def allocation(
    rounds: Sequence[Sequence[Result]],
    registered: Iterable[str] | None = None,
    window: int = WINDOW,
    half_credit_se: float = HALF_CREDIT_SE,
) -> tuple[dict[str, float], float, str]:
    """Return (weights by key, current bar, allocation mode).

    Empty rounds do not age evidence. An empty weights dict signals that the
    caller must use the existing live miner distribution, restricted to eligible
    keys and renormalized, until there is an eligible result.
    """
    if not isfinite(half_credit_se) or half_credit_se <= 0:
        raise ValueError("The half-credit scale must be positive")
    if window < 2:
        raise ValueError("Need at least two rounds")
    recent = [list(r) for r in rounds if r][-window:]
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
        return {}, 0.0, "keep_previous"
    reg_set = None if registered is None else set(registered)
    # Never drop old evidence from the hurdle if its author deregisters.
    bar = max(0.0, float(median(b.delta for b in results)))
    by_key: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for age, rnd in enumerate(reversed(recent)):
        for b in rnd:
            if reg_set is not None and b.key not in reg_set:
                continue
            gain = max(0.0, b.delta - bar)
            # A genuine zero-variance result earns zero at or below the bar.
            quality = gain**2 / (gain**2 + (half_credit_se * b.se) ** 2) if gain else 0.0
            by_key[b.key].append((age, (1.0 - age / window) * quality))
    if not by_key:
        return {}, bar, "keep_previous"
    values: dict[str, float] = {k: confirmed(p) for k, p in by_key.items()}
    mode = "confirmed"
    if not any(values.values()):
        # Last resort. Counts paid, evaluated work, never the number of IDs.
        values = {k: float(len(p)) for k, p in by_key.items()}
        mode = "per_batch"
    total = fsum(values.values())
    return {k: v / total for k, v in values.items() if v > 0}, bar, mode


def distribute_units(weights: Mapping[str, float], budget: int) -> dict[str, int]:
    """Illustrative exact integer budget apportionment by largest remainder.

    The weight rule is continuous. Chain-specific rounding is separate and may
    differ from the illustration. Tie-break by key in the example.
    """
    if not weights or type(budget) is not int or budget < 0:
        raise ValueError("Need recipients and a nonnegative integer budget")
    if any(not isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("Invalid weight")
    exact = {k: Fraction(str(w)) for k, w in weights.items()}
    total = sum(exact.values())
    if total <= 0:
        raise ValueError("Weights must have positive sum")
    quotas = {k: v * budget / total for k, v in exact.items()}
    shares = {k: int(q) for k, q in quotas.items()}
    left = budget - sum(shares.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - shares[k]), k))[:left]:
        shares[k] += 1
    return shares
