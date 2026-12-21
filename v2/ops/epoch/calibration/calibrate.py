#!/usr/bin/env python3
"""Offline calibration for SN120 Run 2 trust payout (delta_target) and the Channel 1 commit-burn curve.

Read-only analysis; writes CALIBRATION_NOTES.md next to this script's parent directory.
Usage: python3 calibration/calibrate.py
"""
from __future__ import annotations

import json
import math
import random
import statistics as stats
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "run1_epoch_deltas.json").read_text())
OUT = HERE.parent / "CALIBRATION_NOTES.md"

W = 8
TARGETS = (0.002, 0.005, 0.01, 0.015, 0.02)
EPOCH_BLOCKS = 1000  # ~200 min at 12 s/block


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def trust(deltas_by_epoch: dict[int, float], epoch: int, target: float, window: int = W) -> float:
    lo = epoch - window + 1
    return clip(sum(v for e, v in deltas_by_epoch.items() if lo <= e <= epoch) / (window * target))


# ---------------------------------------------------------------- observed data
def observed() -> dict:
    per_epoch = []
    by_miner: dict[str, dict[int, float]] = {}
    all_d, all_se = [], []
    for ep in DATA["epochs"]:
        ds = [r["delta"] for r in ep["rows"]]
        pos = sorted((d for d in ds if d > 0), reverse=True)
        all_d += ds
        all_se += [r["se"] for r in ep["rows"]]
        for r in ep["rows"]:
            by_miner.setdefault(r["miner"], {})[ep["epoch"]] = r["delta"]
        per_epoch.append({"epoch": ep["epoch"], "n": len(ds), "crown_delta": ep["crown_delta"],
                          "top3_mean": sum(pos[:3]) / min(3, len(pos)), "median": stats.median(ds),
                          "sd": stats.pstdev(ds), "n_pos": len(pos), "median_se": stats.median(r["se"] for r in ep["rows"])})
    multi = {m: v for m, v in by_miner.items() if len(v) > 1}
    return {"per_epoch": per_epoch, "median_se": stats.median(all_se), "sd_all": stats.pstdev(all_d),
            "miners": len(by_miner), "multi": len(multi), "by_miner": by_miner}


# ---------------------------------------------------------------- scenario simulation
def simulate(scenario: str, target: float, trials: int = 4000, seed: int = 7) -> dict:
    rng = random.Random(seed)
    finals, first_full, wins = [], [], []
    for _ in range(trials):
        hist: dict[int, float] = {}
        full_at = None
        n_wins = 0
        for e in range(1, 25):
            if scenario == "early_steep":
                d = rng.uniform(0.010, 0.030)
            elif scenario == "mid_late":
                d = rng.uniform(0.002, 0.008)
            elif scenario == "noise_lucky":
                # lucky crown early, then the same miner scores around zero / regresses
                d = rng.uniform(0.001, 0.003) if e <= 2 else rng.gauss(-0.001, 0.003)
            elif scenario == "intermittent":
                d = rng.uniform(0.002, 0.008) if e % 2 == 1 else None  # submits every other epoch
            elif scenario == "sybil_one_shot":
                d = rng.uniform(0.010, 0.030) if e == 1 else None
            else:
                raise ValueError(scenario)
            if d is not None:
                hist[e] = d
            t = trust(hist, e, target)
            if full_at is None and t >= 0.999:
                full_at = e
        finals.append(trust(hist, 24, target))
        first_full.append(full_at if full_at is not None else math.inf)
    reached = [x for x in first_full if math.isfinite(x)]
    return {"target": target, "scenario": scenario, "median_T_e24": stats.median(finals),
            "median_epoch_full": stats.median(reached) if reached else None,
            "share_full_by_e24": len(reached) / trials}


def single_lucky(target: float, delta: float) -> float:
    return clip(delta / (W * target))


# ---------------------------------------------------------------- burn curve
def decay(price: float, blocks: int, half_life: int, min_burn: float) -> float:
    if blocks <= 0:
        return price
    return max(min_burn, price * 0.5 ** (blocks / half_life))


def burst_cost(n: int, min_burn: float, max_burn: float, mult: float, start: float) -> tuple[float, float]:
    """Cost of n commitments in one block (no decay between them). Returns (total, final price)."""
    price, total = start, 0.0
    for _ in range(n):
        total += price
        price = min(max_burn, max(min_burn, price * mult))
    return total, price


def equilibrium_price(min_burn: float, max_burn: float, mult: float, half_life: int, per_epoch: float = 8.0) -> float:
    """Fixed point when `per_epoch` commitments land evenly across one epoch and then decay one epoch."""
    p = min_burn
    for _ in range(2000):
        q = p
        for k in range(int(per_epoch)):
            q = decay(q, EPOCH_BLOCKS // int(per_epoch), half_life, min_burn)
            q = min(max_burn, q * mult)
        q = decay(q, 0, half_life, min_burn)
        if abs(q - p) < 1e-15:
            break
        p = q
    return p


def commits_to_cap(min_burn: float, max_burn: float, mult: float, start: float) -> int:
    """Number of back-to-back commitments until the price paid reaches max_burn."""
    price, n = start, 0
    while price < max_burn * (1 - 1e-12) and n < 100000:
        price = min(max_burn, price * mult)
        n += 1
    return n


def recovery_blocks(price: float, min_burn: float, half_life: int) -> int:
    """Blocks of no commitments until the price is back at min_burn (price decays multiplicatively, then clamps)."""
    if price <= min_burn:
        return 0
    return math.ceil(half_life * math.log2(price / min_burn))


CURVES = [
    ("baseline (Teutonic mirror)", 0.001, 10.0, 1.09, 1000),
    ("higher floor 0.01", 0.01, 10.0, 1.09, 1000),
    ("higher floor 0.05", 0.05, 10.0, 1.09, 1000),
    ("mult 1.15, half-life retuned", 0.001, 10.0, 1.15, round(1000 * math.log(1.09) / math.log(1.15))),
    ("mult 1.20, half-life retuned", 0.001, 10.0, 1.20, round(1000 * math.log(1.09) / math.log(1.20))),
    ("floor 0.01 + mult 1.15", 0.01, 10.0, 1.15, round(1000 * math.log(1.09) / math.log(1.15))),
    ("floor 0.01 + mult 1.20", 0.01, 10.0, 1.20, round(1000 * math.log(1.09) / math.log(1.20))),
    ("floor 0.05 + mult 1.20", 0.05, 10.0, 1.20, round(1000 * math.log(1.09) / math.log(1.20))),
    ("Teutonic option A: SN3-equivalent smoothness", 0.001, 10.0, 1.09, 1000),
    ("Teutonic option B: faster anti-DDoS snap", 0.001, 10.0, 1.19, 500),
]


def curve_rows() -> list[dict]:
    rows = []
    for name, mn, mx, mult, hl in CURVES:
        eq = equilibrium_price(mn, mx, mult, hl)
        saturated = eq >= mx * (1 - 1e-9)
        row = {"name": name, "min": mn, "max": mx, "mult": mult, "half_life": hl,
               "target_per_epoch": math.log(2) / math.log(mult) * EPOCH_BLOCKS / hl,
               "price_at_min_start": mn, "equilibrium_price": eq, "saturated": saturated}
        burst_start = mn if saturated else eq
        for n in (8, 10, 20, 50, 100):
            c_min, p_min = burst_cost(n, mn, mx, mult, mn)
            c_eq, p_eq = burst_cost(n, mn, mx, mult, burst_start)
            row[f"cost{n}_from_min"] = c_min
            row[f"cost{n}_from_eq"] = c_eq
            row[f"price{n}_from_eq"] = p_eq
            row[f"recover{n}_blocks"] = recovery_blocks(p_eq, mn, hl)
        rows.append(row)
    return rows


def fmt(x, nd=4):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> None:
    obs = observed()
    lines = []
    L = lines.append
    L("# SN120 Run 2 calibration notes: delta_target and Channel 1 commit-burn curve")
    L("")
    L("Private draft on branch `draft/channel1-trust-payout`. Nothing here was submitted on chain or published.")
    L("Reproduce: `python3 v2/ops/epoch/calibration/calibrate.py`.")
    L("")
    L("## Data used")
    L("")
    L("- **Qwen/Qwen4-35B-A3B:** Run 2 has not opened (public `epoch-status.json`: epoch 4, state `waiting`, pre-launch), and no Qwen4 epoch eval scores exist on the box. The only Qwen4 files found are serving/smoke checks (`/workspace/aff243-qwen4`), with no miner-vs-king deltas.")
    L("- **Proxy:** the three closed SN120 Run 1 epochs (Dec 14-15, 2026; previous base model), 28/31/35 complete scored batches. Deltas are score minus king score on the 4000-task draw. Anonymised extract: `calibration/run1_epoch_deltas.json`.")
    L("- Treat every number below as a prior for Qwen4; re-run this script on the first Qwen4 epochs before locking `delta_target`.")
    L("")
    L("| epoch | scored | crown delta | mean of top 3 positive | median delta | sd of deltas | positive deltas | median paired se |")
    L("|---|---|---|---|---|---|---|---|")
    for r in obs["per_epoch"]:
        L(f"| {r['epoch']} | {r['n']} | {r['crown_delta']:+.5f} | {r['top3_mean']:+.5f} | {r['median']:+.5f} | {r['sd']:.5f} | {r['n_pos']} | {r['median_se']:.5f} |")
    L("")
    L(f"Median paired standard error is about {obs['median_se']:.4f}. That is the key fact: a single epoch's delta is noise-dominated, and even the crown deltas (+0.006 to +0.012) are only about 1-1.8 se. The W = 8 window is what separates skill from luck: the standard error of an 8-epoch sum is about sqrt(8) x 0.0066 = {math.sqrt(8) * obs['median_se']:.4f}, so the sum resolves differences of roughly 0.02.")
    L("")
    L(f"Participation: {obs['miners']} distinct miners were scored across the 3 epochs, {obs['multi']} in more than one. Repeat miners' deltas swing sign between epochs (for example +0.0070 then -0.0072), which is consistent with noise-level per-epoch deltas.")
    L("")
    L("## delta_target sensitivity (W = 8)")
    L("")
    L("`T_i = clip(sum(delta_{i,t} over last 8 epochs) / (8 * delta_target), 0, 1)`. Simulated miners, 4000 trials each, T after epoch 24:")
    L("")
    scen = [("early_steep", "early steep: +0.010..+0.030 every epoch"),
            ("mid_late", "mid/late convergence: +0.002..+0.008 every epoch"),
            ("noise_lucky", "noise/lucky: +0.001..+0.003 for 2 epochs, then N(-0.001, 0.003)"),
            ("intermittent", "intermittent: +0.002..+0.008 every other epoch (missed = 0)"),
            ("sybil_one_shot", "one-shot: one +0.010..+0.030 batch, then absent")]
    L("| scenario | " + " | ".join(f"dt={t}" for t in TARGETS) + " |")
    L("|---|" + "---|" * len(TARGETS))
    results = {}
    for key, label in scen:
        cells = []
        for t in TARGETS:
            r = simulate(key, t)
            results[(key, t)] = r
            ep = r["median_epoch_full"] if key not in ("noise_lucky", "sybil_one_shot") else None
            cells.append(f"T={r['median_T_e24']:.2f}" + (f", full@{ep:.0f}" if ep else ", never full"))
        L(f"| {label} | " + " | ".join(cells) + " |")
    L("")
    L("Single lucky crown payout share (T after one epoch, `delta/(8*dt)`):")
    L("")
    L("| lucky delta | " + " | ".join(f"dt={t}" for t in TARGETS) + " |")
    L("|---|" + "---|" * len(TARGETS))
    for d in (0.003, 0.006, 0.012, 0.02):
        L(f"| {d:+.3f} | " + " | ".join(f"{single_lucky(t, d):.3f}" for t in TARGETS) + " |")
    L("")
    L("Observed Run 1 replay: each real miner's T at epoch 3 under the trust formula (missed epochs = 0):")
    L("")
    L("| delta_target | miners with T > 0 | max T | median T among T > 0 | epoch-3 crown winner T |")
    L("|---|---|---|---|---|")
    e3_winner = None
    for ep in DATA["epochs"]:
        if ep["epoch"] == 3:
            e3_winner = max(ep["rows"], key=lambda r: r["delta"])["miner"]
    for t in TARGETS:
        ts = {m: trust(v, 3, t) for m, v in obs["by_miner"].items()}
        pos = [v for v in ts.values() if v > 0]
        L(f"| {t} | {len(pos)} | {max(ts.values()):.3f} | {stats.median(pos):.3f} | {ts.get(e3_winner, 0.0):.3f} |")
    L("")
    L("### Reading")
    L("")
    L("- **dt = 0.002** is too low: a single lucky +0.003 epoch already gives T = 0.19, and noise miners reach high T quickly. Mid/late improvers saturate at 1.0 almost immediately, so trust stops distinguishing consistency.")
    L("- **dt = 0.005** lets an early steep improver reach full trust in about 3 epochs and a steady mid/late improver (+0.005/epoch) in about 8. A one-shot lucky +0.012 crown gets T = 0.30, and a +0.006 crown (epoch 3's) gets 0.15. Noise miners hover near 0.")
    L("- **dt = 0.01** (current default) makes mid/late convergence (+0.002..+0.008) unable to reach high trust: a steady +0.005/epoch miner tops out near T = 0.5, and +0.003/epoch near 0.3. Long-run convergence would leave most emission burned even for the best consistent miners.")
    L("- **dt = 0.015 / 0.02** burn even more during convergence; only early steep gains earn meaningfully.")
    L("- Missed epochs count 0, so a miner submitting every other epoch earns about half the trust of a steady submitter at the same per-batch delta; that is the intended decay.")
    L("")
    L("**Recommendation: `delta_target = 0.005`** (down from the 0.01 placeholder). It keeps a fresh lucky winner at roughly 0.15-0.30 of its slot for one epoch, lets consistent improvers reach T near 1 within one W = 8 window during mid/late convergence, and still rewards early steep gains quickly. Because W = 8 sums are still noisy (sum se about 0.019), do not go below 0.005. Re-check against the first 3-5 Qwen4 epochs: if Qwen4 crown deltas are much larger than Run 1's ~0.01, scale delta_target up proportionally.")
    L("")
    L("## Channel 1 commit-burn curve: anti-DDoS cost")
    L("")
    L("Chain rule (subtensor `pallets/commitments` + `subtensor/src/subnets/registration.rs`): a commitment pays the current `burn`; afterwards `burn = clamp(burn * increase_mult, min_burn, max_burn)`. Before pricing, `burn = clamp(burn * 2^(-elapsed/half_life), min_burn, max_burn)` using blocks since the last update. Decay is multiplicative on the whole price, so recovery to `min_burn` takes `half_life * log2(price / min_burn)` idle blocks.")
    L("")
    L("Attack model: N commitments in one block (no decay between them), starting from `min_burn` (quiet network) or from the equilibrium price of 8 commitments per 1000-block epoch. Cost is in TAO. \"target/epoch\" is the equilibrium commitments per 1000 blocks, `ln2/ln(mult) * 1000/half_life`. Retuned half-lives keep the ~8 per epoch target.")
    L("")
    L("| curve | min | mult | half_life | target/epoch | eq. price | 8 from eq | 10 from min | 10 from eq | 20 from eq | 50 from eq | 100 from eq | recovery after 100 (blocks / epochs) |")
    L("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = curve_rows()
    for r in rows:
        rec = r["recover100_blocks"]
        eqtxt = "saturates at max" if r["saturated"] else f"{r['equilibrium_price']:.4f}"
        nm = r["name"] + (" (burst from min)" if r["saturated"] else "")
        L(f"| {nm} | {r['min']} | {r['mult']} | {r['half_life']} | {r['target_per_epoch']:.2f} | {eqtxt} | "
          f"{r['cost8_from_eq']:.3f} | {r['cost10_from_min']:.3f} | {r['cost10_from_eq']:.3f} | {r['cost20_from_eq']:.3f} | "
          f"{r['cost50_from_eq']:.2f} | {r['cost100_from_eq']:.2f} | {rec} / {rec / EPOCH_BLOCKS:.1f} |")
    L("")
    base = rows[0]
    L(f"Baseline (0.001, 10, 1.09, 1000): a 100-commit burst from equilibrium costs about {base['cost100_from_eq']:.2f} TAO in total, and 50 commits about {base['cost50_from_eq']:.2f} TAO. The price climbs toward the 10 TAO cap, so large floods get expensive, but small floods (10-20) stay cheap because the floor is 0.001 TAO.")
    L("")
    L("### Reading")
    L("")
    L("- Raising `min_burn` raises the cost of every commitment linearly at low volume, including honest miners in quiet epochs. It is the most direct guard against cheap small floods.")
    L("- Raising `increase_mult` makes the price climb faster per extra commitment, which punishes bursts harder, but it also makes honest epochs with more than ~8 submissions more expensive. Retuning `half_life` proportionally keeps the ~8 per epoch target.")
    L("- Every Channel 1 commitment costs eval capacity only if it is admitted to the cohort; commitments that fail verification (missing object, hash mismatch, duplicate) still paid the burn.")
    L("")
    L("### Teutonic's SN120 curve options")
    L("")
    L("Teutonic suggested two curves, both with `min_burn = 1_000_000` rao (0.001 TAO) and `max_burn = 10_000_000_000` rao (10 TAO), and presigned PUT `--expires-in 3600` refreshed every 300 s:")
    L("")
    L("- Option A: `half_life = 1000`, `increase_mult = 1.09` (SN3-equivalent smoothness; identical to the baseline row).")
    L("- Option B: `half_life = 500`, `increase_mult = 1.19` (faster anti-DDoS snap, said to hit `max_burn` in ~40 spam commits, with 2x faster recovery).")
    L("")
    L("| curve | target/epoch | commits from min to reach max_burn | 10 from eq | 20 from eq | 50 from eq | 100 from eq | recovery after 100 (blocks / epochs) |")
    L("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["name"].startswith("Teutonic") or r["name"] == "floor 0.01 + mult 1.15":
            n_cap = commits_to_cap(r["min"], r["max"], r["mult"], r["min"])
            rec = r["recover100_blocks"]
            L(f"| {r['name']} | {r['target_per_epoch']:.2f} | {n_cap} | {r['cost10_from_eq']:.3f} | {r['cost20_from_eq']:.3f} | "
              f"{r['cost50_from_eq']:.2f} | {r['cost100_from_eq']:.2f} | {rec} / {rec / EPOCH_BLOCKS:.1f} |")
    L("")
    a = next(r for r in rows if r["name"].startswith("Teutonic option A"))
    b = next(r for r in rows if r["name"].startswith("Teutonic option B"))
    L(f"Check of the '~40 spam commits' claim: from `min_burn`, option B reaches `max_burn` after {commits_to_cap(b['min'], b['max'], b['mult'], b['min'])} commitments "
      f"(`ln(max/min)/ln(1.19)`), option A after {commits_to_cap(a['min'], a['max'], a['mult'], a['min'])}. Option B's equilibrium target is "
      f"{b['target_per_epoch']:.1f} commitments per 1000 blocks, well below the ~8 per epoch design point, so with 8 evenly spaced honest submissions per epoch the steady price drifts up toward the 10 TAO cap instead of settling near the floor as under option A. "
      f"Recovery after a 100-commit burst: {b['recover100_blocks']} blocks for B versus {a['recover100_blocks']} for A.")
    L("")
    pick = next(r for r in rows if r["name"] == "floor 0.01 + mult 1.15")
    L(f"**Recommendation:** keep `max_burn = 10 TAO`. For anti-DDoS, prefer `min_burn = 0.01 TAO`, `increase_mult = 1.15`, `half_life = {pick['half_life']}` blocks: 10 commits from equilibrium cost about {pick['cost10_from_eq']:.3f} TAO, 20 about {pick['cost20_from_eq']:.2f}, 50 about {pick['cost50_from_eq']:.2f}, 100 about {pick['cost100_from_eq']:.2f}, versus {base['cost10_from_eq']:.3f} / {base['cost20_from_eq']:.2f} / {base['cost50_from_eq']:.2f} / {base['cost100_from_eq']:.2f} for the baseline, while an honest 8-commit epoch costs about {pick['cost8_from_eq']:.3f} TAO total. If Jacob wants to mirror Teutonic exactly for launch, the baseline is workable against large floods but cheap to spam at 10-20 commits. Of Teutonic's two options, B (`half_life = 500`, `increase_mult = 1.19`) deters bursts better than A but still starts from the 0.001 TAO floor, so 10-20 commit floods stay cheap; and its steady price is not stable at 8 commitments per epoch: evenly spaced, 8 per epoch sits just above its ~7.97 equilibrium rate, so the price drifts up to the 10 TAO cap (its burst costs above are therefore measured from min_burn). No on-chain extrinsic was submitted from this draft; this is analysis only.")
    L("")
    OUT.write_text("\n".join(lines))
    print(OUT)
    for r in rows:
        print(r["name"], round(r["equilibrium_price"], 5), [round(r[f"cost{n}_from_eq"], 3) for n in (8, 10, 20, 50, 100)], r["recover100_blocks"])
    for key, _ in scen:
        print(key, [round(results[(key, t)]["median_T_e24"], 3) for t in TARGETS], [results[(key, t)]["median_epoch_full"] for t in TARGETS])


if __name__ == "__main__":
    main()
