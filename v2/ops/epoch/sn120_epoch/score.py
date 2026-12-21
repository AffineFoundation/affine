"""Pure scoring: draw-weighted pass rate, king score, paired z, ranking and the crown bar."""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Sequence

NOT_RUN = "-"


def task_rates(outcomes: Sequence[str], n: int) -> list[float | None]:
    """Per task mean of P over rollouts that ran; None when no rollout ran the task."""
    rates: list[float | None] = []
    for i in range(n):
        codes = [s[i] for s in outcomes if i < len(s) and s[i] != NOT_RUN]
        rates.append(sum(c == "P" for c in codes) / len(codes) if codes else None)
    return rates


def is_complete(outcomes: Sequence[str], n: int) -> bool:
    return bool(outcomes) and all(r is not None for r in task_rates(outcomes, n))


def tasks_done(outcomes: Sequence[str], n: int) -> int:
    return sum(r is not None for r in task_rates(outcomes, n))


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    total = sum(weights)
    if total <= 0:
        raise ValueError("draw weights must sum to a positive value")
    return sum(w * v for w, v in zip(weights, values)) / total


def score_batch(outcomes: Sequence[str], weights: Sequence[float]) -> dict:
    """Score = sum w_i x_i / sum w_i; only complete batches have a score."""
    n = len(weights)
    rates = task_rates(outcomes, n)
    complete = all(r is not None for r in rates)
    done = sum(r is not None for r in rates)
    partial = None
    if done:
        pairs = [(w, r) for w, r in zip(weights, rates) if r is not None]
        partial = weighted_mean([r for _, r in pairs], [w for w, _ in pairs])
    return {"complete": complete, "tasks_done": done, "rates": rates if complete else None,
            "score": weighted_mean(rates, weights) if complete else None, "score_so_far": partial}


def king_score(null_outcomes: Sequence[str], weights: Sequence[float]) -> dict:
    n, k = len(weights), len(null_outcomes)
    if k < 1 or any(len(s) < n or NOT_RUN in s[:n] for s in null_outcomes):
        raise ValueError("king bank must hold K>=1 complete outcome strings")
    p = [sum(s[i] == "P" for s in null_outcomes) / k for i in range(n)]
    return {"K": k, "rates": p, "var": [q * (1 - q) for q in p], "score": weighted_mean(p, weights)}


def paired(x: Sequence[float], king: dict, weights: Sequence[float]) -> dict:
    """delta = sum w d / sum w; se^2 = sum w^2 (d-delta)^2/(sum w)^2 + sum w^2 var_k/K/(sum w)^2."""
    total = sum(weights)
    d = [a - b for a, b in zip(x, king["rates"])]
    delta = sum(w * v for w, v in zip(weights, d)) / total
    var = (sum(w * w * (v - delta) ** 2 for w, v in zip(weights, d))
           + sum(w * w * vk / king["K"] for w, vk in zip(weights, king["var"]))) / total ** 2
    se = math.sqrt(var)
    z = delta / se if se > 0 else (math.copysign(math.inf, delta) if delta else 0.0)
    return {"delta": delta, "se": se, "z": z}


def z_needed(m: int, fwer: float) -> float:
    if m < 1:
        raise ValueError("Bonferroni needs M >= 1")
    return NormalDist().inv_cdf(1 - fwer / m)


def rank(scored: Sequence[dict]) -> list[dict]:
    """Highest score first; an exact tie goes to the earliest queue_pos."""
    return sorted(scored, key=lambda e: (-e["score"], e["queue_pos"]))


def decide(entries: Sequence[dict], weights: Sequence[float], king: dict | None, *, rule: str, fwer: float,
           eligible: Callable[[dict], bool] = lambda e: True) -> dict:
    """entries: {queue_pos, seat, uid, hotkey, outcomes, eligible(bool)}.

    Only complete, eligible batches compete; M counts them. The eligibility hook
    (copy check) runs on candidates in rank order; the first that passes is the
    winner. The crown bar applies to that winner only.
    """
    scores, candidates = [], []
    for e in entries:
        s = score_batch(e["outcomes"], weights)
        row = {"queue_pos": e["queue_pos"], "seat": e["seat"], "uid": e["uid"], "hotkey": e["hotkey"],
               "complete": s["complete"], "tasks_done": s["tasks_done"], "score": s["score"],
               "eligible": bool(e.get("eligible", True)) and s["complete"]}
        if s["complete"] and king is not None:
            row.update(paired(s["rates"], king, weights))
        scores.append(row)
        if row["eligible"]:
            candidates.append(row)
    m = len(candidates)
    bar = {"rule": rule, "M": m, "z_needed": z_needed(m, fwer) if rule == "bonferroni" and m else None,
           "z": None, "fwer": fwer if rule == "bonferroni" else None}
    result = {"scores": sorted(scores, key=lambda r: r["queue_pos"]), "winner": None, "crown": False,
              "bar": bar, "king_score": king["score"] if king else None, "rejected": [], "reason": ""}
    if not candidates:
        result["reason"] = "no complete eligible batch"
        return result
    for row in rank(candidates):
        if not eligible(row):
            result["rejected"].append({"seat": row["seat"], "reason": "eligibility hook failed"})
            continue
        result["winner"] = {k: row.get(k) for k in ("queue_pos", "seat", "uid", "hotkey", "score", "delta", "se", "z")}
        bar["z"] = row.get("z")
        if rule == "none":
            result["crown"], result["reason"] = True, "highest complete eligible score (crown_bar none)"
        elif rule == "positive_delta":
            if row.get("delta") is None:
                result["reason"] = "positive_delta bar needs the king bank"
            elif row["delta"] > 0:
                result["crown"], result["reason"] = True, f"delta {row['delta']:+.6f} > 0 (positive_delta floor)"
            else:
                result["reason"] = f"delta {row['delta']:+.6f} <= 0 (positive_delta floor); king keeps the crown"
        elif row.get("z") is None:
            result["reason"] = "bonferroni bar needs the king bank"
        elif row["z"] >= bar["z_needed"]:
            result["crown"], result["reason"] = True, f"z {row['z']:.3f} >= {bar['z_needed']:.3f} (bonferroni M={m})"
        else:
            result["reason"] = f"z {row['z']:.3f} < {bar['z_needed']:.3f} (bonferroni M={m}); king keeps the crown"
        return result
    result["reason"] = "every candidate failed the eligibility hook"
    return result
