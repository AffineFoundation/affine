"""SPRT running score: the pure decision functions of ``Params.sprt_alpha`` mode.

Each entry keeps a running log-likelihood ratio S over the rounds it plays. Every round it is trained again on the
current king and scored on fresh tasks; its paired delta d and standard error se against the king add one step:

    z    = clip(d / se, -clip_z, +clip_z)
    v    = se^2 + shared_sd^2                      (shared_sd: per-round noise common to every entry)
    step = (delta1 / v) * (z * se - delta1 / 2)    (H0: gain 0; H1: gain delta1)

Bounds (Wald): A = ln((1 - beta) / alpha) crowns, B = ln(beta / (1 - alpha)) drops. An entry crowns when S >= A after
at least ``min_rounds`` rounds (the highest S of the round, one crown at most), is dropped when S <= B or when it fails
a gate, and otherwise carries to the next round. At most ``carry_cap`` entries carry (highest S first); on a crown every
other surviving entry restarts at S = 0, k = 0 against the new king. A carried entry with no decision for infrastructure
reasons keeps S and k; after ``MISS_MAX`` such rounds in a row it is dropped.

Nothing here reads a clock, a store or the journal: the controller, the state replay, ``decide`` and
``ops/sprt_mc.py`` all call these same functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

CROWNED = "crowned"
CARRIED = "carried"
RESTARTED = "restarted"
DROPPED = "dropped"
STATUSES = (CROWNED, CARRIED, RESTARTED, DROPPED)
ALIVE = (CARRIED, RESTARTED)

SCORED = "scored"  # an eligible scored entry: its step is added
FAILED = "failed"  # a charged entry that fails a gate: dropped
MISSED = "missed"  # no decision for infrastructure reasons: S and k kept (carried) or back to the queue (new)

MISS_MAX = 2  # rounds in a row with no decision for a carried entry; then it is dropped
OVER_CAP = "over the carry cap"
ROUND_LIMIT = "reached the round limit"


def bounds(alpha: float, beta: float) -> tuple[float, float]:
    """(A, B): the crown bound ln((1 - beta) / alpha) and the drop bound ln(beta / (1 - alpha))."""
    return math.log((1.0 - beta) / alpha), math.log(beta / (1.0 - alpha))


def clip(z: float, limit: float) -> float:
    return max(-limit, min(limit, z))


@dataclass(frozen=True)
class Config:
    alpha: float
    beta: float
    delta1: float
    shared_sd: float
    min_rounds: int
    carry_cap: int
    clip_z: float
    test: str = "wald"  # Params.sprt_test; this checkout runs the Wald test only (Params refuses another)
    tau: float = 0.005  # Params.sprt_tau: not used by the Wald test
    max_rounds: int | None = None  # rounds since the last restart without a crown: dropped (None: no limit)
    futility_rounds: int | None = None  # Params.sprt_futility_rounds: the is-better early drop; always None here (Params refuses it with wald)
    futility_edge: float = 0.0025  # Params.sprt_futility_edge: not used by the Wald test

    @property
    def upper(self) -> float:
        return bounds(self.alpha, self.beta)[0]

    @property
    def lower(self) -> float:
        return bounds(self.alpha, self.beta)[1]


def llr_step(d: float, se: float, cfg: Config) -> float:
    """One round's log-likelihood-ratio step. ``se`` must be positive."""
    if not se > 0:
        raise ValueError("an SPRT step needs a positive se")
    z = clip(d / se, cfg.clip_z)
    v = se * se + cfg.shared_sd * cfg.shared_sd
    return (cfg.delta1 / v) * (z * se - cfg.delta1 / 2.0)


@dataclass(frozen=True)
class Track:
    """The running evidence of one entry since its first round (or since its last restart)."""

    score: float = 0.0  # S
    rounds: int = 0  # k
    sum_delta: float = 0.0
    sum_var: float = 0.0  # sum of se^2
    last_z: float | None = None  # the unclipped z of its last scored round
    misses: int = 0  # consecutive rounds with no decision for it
    # The is-better statistics I and Y, as a newer validator journals them. This checkout does not keep them: it reads
    # them, carries them through a round that does not score the entry, and leaves them out (None) once it scores it;
    # the newer validator backfills a missing pair from the entry's own rounds.
    sum_w: float | None = None
    sum_wd: float | None = None

    @property
    def pooled_delta(self) -> float:
        return self.sum_delta / self.rounds if self.rounds else 0.0

    @property
    def pooled_se(self) -> float:
        return math.sqrt(self.sum_var) / self.rounds if self.rounds else 0.0

    @property
    def pooled_z(self) -> float:
        se = self.pooled_se
        return self.pooled_delta / se if se > 0 else 0.0

    def scored(self, d: float, se: float, cfg: Config) -> "Track":
        return Track(self.score + llr_step(d, se, cfg), self.rounds + 1, self.sum_delta + d, self.sum_var + se * se,
                     d / se, 0, None, None)


@dataclass(frozen=True)
class Obs:
    """What one round says about one seat."""

    kind: str  # SCORED, FAILED or MISSED
    d: float = 0.0
    se: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class Seat:
    pos: int  # queue position in this round; carried entries take the first ones
    first_round_id: str
    track: Track
    carried: bool  # True: an entry carried from an earlier round; False: a new entry of this round
    obs: Obs


@dataclass(frozen=True)
class Outcome:
    pos: int
    status: str
    reason: str
    track: Track  # after this round (a restarted entry: the fresh Track)


def rank(track: Track, first_round_id: str, pos: int) -> tuple[float, float, str, int]:
    """Crown and seat order, lowest first: higher S, then higher pooled delta, then earlier first round, then lower position."""
    return (-track.score, -track.pooled_delta, first_round_id, pos)


def settle(seats: Sequence[Seat], cfg: Config) -> list[Outcome]:
    """One round: every tracked seat's status. A new seat with no decision has no outcome (it returns to the queue).

    Order: update (or keep) each track; crown the best entry with k >= min_rounds and S >= A; drop S <= B, gate failures
    and repeated no-decisions; keep the best ``carry_cap`` of the rest; on a crown restart the kept ones.
    """
    upper, lower = cfg.upper, cfg.lower
    out: dict[int, Outcome] = {}
    alive: list[tuple[Seat, Track, str]] = []
    scored: dict[int, tuple[Seat, Track]] = {}
    for seat in seats:
        obs = seat.obs
        if obs.kind == FAILED:
            out[seat.pos] = Outcome(seat.pos, DROPPED, f"dropped: {obs.reason}", seat.track)
        elif obs.kind == MISSED:
            if not seat.carried:
                continue
            misses = seat.track.misses + 1
            track = replace(seat.track, misses=misses)
            if misses >= MISS_MAX:
                out[seat.pos] = Outcome(seat.pos, DROPPED, f"dropped: no decision in {MISS_MAX} rounds in a row ({obs.reason})", track)
            else:
                alive.append((seat, track, f"carried: no decision this round ({obs.reason}); score and rounds kept"))
        elif obs.kind == SCORED:
            track = seat.track.scored(obs.d, obs.se, cfg)
            scored[seat.pos] = (seat, track)
        else:
            raise ValueError(f"unknown observation {obs.kind!r}")
    ready = [(seat, track) for seat, track in scored.values() if track.rounds >= cfg.min_rounds and track.score >= upper]
    crown = min(ready, key=lambda item: rank(item[1], item[0].first_round_id, item[0].pos), default=None)
    if crown is not None:
        seat, track = crown
        out[seat.pos] = Outcome(seat.pos, CROWNED, f"crowned: running score {track.score:.4f} reached the upper bound "
                                f"{upper:.4f} after {track.rounds} rounds", track)
    for seat, track in scored.values():
        if crown is not None and seat.pos == crown[0].pos:
            continue
        if track.score <= lower:
            out[seat.pos] = Outcome(seat.pos, DROPPED, f"dropped: running score {track.score:.4f} reached the lower bound {lower:.4f}", track)
        elif cfg.max_rounds is not None and track.rounds >= cfg.max_rounds:
            out[seat.pos] = Outcome(seat.pos, DROPPED, f"dropped: {ROUND_LIMIT}", track)
        elif track.score >= upper:
            alive.append((seat, track, f"carried: running score {track.score:.4f} is at the upper bound but "
                                       f"{track.rounds} of {cfg.min_rounds} rounds" if track.rounds < cfg.min_rounds else
                                       f"carried: running score {track.score:.4f}; another entry crowned with a higher score"))
        else:
            alive.append((seat, track, f"carried: running score {track.score:.4f} after {track.rounds} rounds"))
    alive.sort(key=lambda item: rank(item[1], item[0].first_round_id, item[0].pos))
    for index, (seat, track, reason) in enumerate(alive):
        if index >= cfg.carry_cap:
            out[seat.pos] = Outcome(seat.pos, DROPPED, f"dropped: {OVER_CAP}", track)
        elif crown is not None:
            out[seat.pos] = Outcome(seat.pos, RESTARTED, f"restarted against the new king (running score {track.score:.4f} "
                                    f"after {track.rounds} rounds before the crown)", Track())
        else:
            out[seat.pos] = Outcome(seat.pos, CARRIED, reason, track)
    return [out[pos] for pos in sorted(out)]


def crowned(outcomes: Sequence[Outcome]) -> int | None:
    found = [o.pos for o in outcomes if o.status == CROWNED]
    if len(found) > 1:
        raise ValueError("one crown per round")
    return found[0] if found else None


TRACK_FIELDS = ("score", "rounds", "sum_delta", "sum_var", "last_z", "misses")
EVIDENCE_FIELDS = ("sum_w", "sum_wd")  # written when known; a row without them is the same Wald outcome


def outcome_row(outcome: Outcome) -> dict:
    """The journal form of one outcome (``RoundDecision.sprt`` and the ``sprt_settled`` rows)."""
    track = outcome.track
    return {"queue_pos": outcome.pos, "status": outcome.status, "reason": outcome.reason,
            **{name: getattr(track, name) for name in TRACK_FIELDS},
            **({name: getattr(track, name) for name in EVIDENCE_FIELDS} if track.sum_w is not None and track.sum_wd is not None else {})}


def row_track(row: dict) -> Track:
    return Track(**{name: row[name] for name in TRACK_FIELDS}, **{name: row.get(name) for name in EVIDENCE_FIELDS})


def no_decision(carried: Sequence[tuple[int, str, Track]], reason: str, cfg: Config) -> list[Outcome]:
    """A round with no usable decision (no result, no decision or abandoned): every carried seat missed it."""
    return settle([Seat(pos, first, track, True, Obs(MISSED, reason=reason)) for pos, first, track in carried], cfg)


# ------------------------------------------------------------------ miner tools: read the live numbers, one step, odds
#
# Everything below reads the rule above and changes nothing in it. ``python -m sn120_v2.sprt`` runs it:
#
#     python -m sn120_v2.sprt show                                   # the live numbers and the carried entries
#     python -m sn120_v2.sprt step --delta 0.009 --se 0.005          # one round's step (and z)
#     python -m sn120_v2.sprt simulate --delta 0.01 --se 0.012       # odds for one entry with a true gain of +1 pp
#
# Each command reads https://affine.io/mining.json by default; ``--mining-json FILE`` reads a saved copy.

MINING_URL = "https://affine.io/mining.json"
CLIENT = {"User-Agent": "sn120-v2-sprt/1", "Cache-Control": "no-cache", "Pragma": "no-cache"}
CONFIG_KEYS = ("alpha", "beta", "delta1", "shared_sd", "min_rounds", "carry_cap", "clip_z")
SIM_PATHS = 200_000
SIM_ROUNDS = 100
SIM_SEED = 1
SIM_CHUNK = 10_000  # paths per seeded chunk: the result does not depend on --jobs
ONE_ENTRY = ("This models ONE entry that keeps its seat every round: no competing entries, no carry-cap eviction, no gate "
             "failures, no restart by another entry's crown, and the same se every round. Real odds are lower: other "
             "entries can crown first (and restart this one at S = 0) or push it over the carry cap.")


def config_from_params(params) -> Config | None:
    """``Params`` (any branch: only the ``sprt_*`` fields are read) to ``Config``; None when SPRT is off (no ``sprt_alpha``)."""
    if getattr(params, "sprt_alpha", None) is None:
        return None
    return Config(params.sprt_alpha, params.sprt_beta, params.sprt_delta1, params.sprt_shared_sd, params.sprt_min_rounds,
                  params.sprt_carry_cap, params.sprt_clip_z)


def config_from_mining(doc) -> Config | None:
    """A mining.json document to ``Config``: its ``sprt`` block, else its ``params``; None when SPRT is off."""
    block = doc.get("sprt")
    if isinstance(block, dict) and all(key in block for key in CONFIG_KEYS):
        return Config(float(block["alpha"]), float(block["beta"]), float(block["delta1"]), float(block["shared_sd"]),
                      int(block["min_rounds"]), int(block["carry_cap"]), float(block["clip_z"]))
    if isinstance(doc.get("params"), dict):
        from .params import Params

        return config_from_params(Params.from_public_dict(doc["params"]))
    return None


def load_mining(source: str = MINING_URL) -> dict:
    """mining.json from an http(s) address (named client, no-cache headers) or a file."""
    import json

    if source.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(urllib.request.Request(source, headers=CLIENT), timeout=60) as reply:  # noqa: S310 - public JSON
            return json.loads(reply.read())
    with open(source, "rb") as handle:
        return json.loads(handle.read())


def pp(x: float) -> str:
    return f"{100 * x:+.2f} pp"


# One entry with its seat kept (``simulate``, 200000 paths, seed 1) and the validator's crowded-queue model
# (``ops/sprt_mc.py``: 6 seats, carry cap 4, restarts on every crown), for exactly these numbers.
MEASURED = Config(alpha=0.08, beta=0.1, delta1=0.010, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0)
MEASURED_ODDS = ("For one entry with its seat kept (`python -m sn120_v2.sprt simulate`, se 1.0-1.2 pp), a true +1.00 pp entry "
                 "crowns in about 93% of runs, after about 7-9 rounds on average, and a true 0 entry in about 5%; with other "
                 "entries competing for the crown and the carried seats the odds are lower (the validator's crowded-queue "
                 "simulation: about 60% and about 2%).")


def screen_target(cfg: Config) -> str:
    """What a miner's local screen should target under these numbers (mining.json ``sprt.screen_target``, llms.txt)."""
    text = (f"Screen for a true gain over the king of about `sprt_delta1` = {pp(cfg.delta1)} pass rate, judged from the pooled "
            "delta and the summed running-score steps of repeated, disjoint screens (`python -m sn120_v2.sprt step`), not "
            "from a z bar; one screen's z is not a crown.")
    return f"{text} {MEASURED_ODDS}" if cfg == MEASURED else f"{text} `python -m sn120_v2.sprt simulate` gives the odds."


def step_line(d: float, se: float, cfg: Config) -> str:
    """One line for one round's (d, se): its step, z, and what a crown needs."""
    z = d / se
    shown = f"z {z:.2f}" + (f", clipped to {clip(z, cfg.clip_z):+g}" if abs(z) > cfg.clip_z else "")
    return (f"SPRT step this round: {llr_step(d, se, cfg):+.2f} ({shown}, d {100 * d:.2f} pp, se {100 * se:.2f} pp); a crown needs "
            f"the running score to reach A = {cfg.upper:.2f} after at least {cfg.min_rounds} rounds; one round's step is not a crown")


def _sim_chunk(job: tuple) -> tuple[list[int], list[int], int]:
    """Paths of one seeded chunk through the real ``settle``: crowns and drops per round, and paths still carried."""
    import random

    cfg, delta, se, paths, rounds, seed = job
    rng = random.Random(seed)
    sd = math.sqrt(se * se + cfg.shared_sd * cfg.shared_sd)
    crowns, drops = [0] * (rounds + 1), [0] * (rounds + 1)
    alive = 0
    for _ in range(paths):
        track = Track()
        for k in range(1, rounds + 1):
            d = rng.gauss(delta, sd)
            outcome = settle([Seat(0, "r000000", track, k > 1, Obs(SCORED, d, se))], cfg)[0]
            if outcome.status == CROWNED:
                crowns[k] += 1
                break
            if outcome.status == DROPPED:
                drops[k] += 1
                break
            track = outcome.track
        else:
            alive += 1
    return crowns, drops, alive


def simulate(cfg: Config, delta: float, se: float, paths: int = SIM_PATHS, rounds: int = SIM_ROUNDS, seed: int = SIM_SEED,
             jobs: int = 1) -> dict:
    """Odds for one entry whose true gain over the king is ``delta`` with per-round standard error ``se``.

    Each round its paired delta is d ~ Normal(delta, se^2 + shared_sd^2), the model of ``ops/sprt_mc.py`` (shared_sd: the
    per-round noise common to every entry), and the validator's own ``settle`` decides. Paths run in fixed seeded chunks
    of ``SIM_CHUNK``, so the result depends on ``seed`` and ``paths`` only, not on ``jobs``.
    """
    if not se > 0 or paths < 1 or rounds < 1:
        raise ValueError("simulate needs se > 0, paths >= 1 and rounds >= 1")
    work = [(cfg, delta, se, min(SIM_CHUNK, paths - start), rounds, f"sn120-sprt-simulate:{seed}:{index}")
            for index, start in enumerate(range(0, paths, SIM_CHUNK))]
    if jobs > 1 and len(work) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(jobs, len(work))) as pool:
            parts = list(pool.map(_sim_chunk, work))
    else:
        parts = [_sim_chunk(job) for job in work]
    crowns = [sum(part[0][k] for part in parts) for k in range(rounds + 1)]
    drops = [sum(part[1][k] for part in parts) for k in range(rounds + 1)]
    alive = sum(part[2] for part in parts)
    table, crowned, dropped = [], 0, 0
    for k in range(1, rounds + 1):
        crowned, dropped = crowned + crowns[k], dropped + drops[k]
        table.append({"round": k, "p_crown": crowns[k] / paths, "p_drop": drops[k] / paths,
                      "p_carried": (paths - crowned - dropped) / paths, "cum_crown": crowned / paths, "cum_drop": dropped / paths})
    decided = crowned + dropped
    return {
        "delta": delta, "se": se, "paths": paths, "max_rounds": rounds, "seed": seed,
        "p_crown": crowned / paths, "p_drop": dropped / paths, "p_carried": alive / paths,
        "mc_se": math.sqrt(max(crowned / paths * (1 - crowned / paths), 1e-12) / paths),
        "rounds_to_decision": sum(k * (crowns[k] + drops[k]) for k in range(rounds + 1)) / decided if decided else None,
        "rounds_to_crown": sum(k * crowns[k] for k in range(rounds + 1)) / crowned if crowned else None,
        "table": table,
    }


def rule_text(cfg: Config) -> str:
    return (f"alpha {cfg.alpha:g}, beta {cfg.beta:g}, delta1 {cfg.delta1:g} ({pp(cfg.delta1)}), shared_sd {cfg.shared_sd:g}, "
            f"A {cfg.upper:.4f}, B {cfg.lower:.4f}, min_rounds {cfg.min_rounds}, carry_cap {cfg.carry_cap}, clip_z {cfg.clip_z:g}")


def simulate_text(cfg: Config, result: dict, source: str) -> str:
    delta, se = result["delta"], result["se"]
    sd = math.sqrt(se * se + cfg.shared_sd * cfg.shared_sd)
    fmt = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
    lines = [
        f"SPRT simulate: one entry with a true gain over the king of {pp(delta)} and a per-round se of {100 * se:.2f} pp",
        f"rule ({source}): {rule_text(cfg)}",
        f"model: each round d ~ Normal({delta:+.4f}, se^2 + shared_sd^2 = {sd:.4f}^2); sn120_v2.sprt.settle decides every round",
        f"paths {result['paths']}, max rounds {result['max_rounds']}, seed {result['seed']}",
        "",
        f"P(crown)                         {result['p_crown']:.4f}  (Monte Carlo error +- {result['mc_se']:.4f})",
        f"P(drop)                          {result['p_drop']:.4f}",
        f"P(still carried after {result['max_rounds']} rounds) {result['p_carried']:.4f}",
        f"expected rounds to a decision    {fmt(result['rounds_to_decision'])}",
        f"expected rounds to crown | crown {fmt(result['rounds_to_crown'])}",
        "",
        "round  P(crown at k)  P(drop at k)  P(carried after k)  cum P(crown)  cum P(drop)",
    ]
    shown = [row for row in result["table"] if row["round"] <= max(cfg.min_rounds + 1, 10) or row["p_carried"] >= 0.001][:40]
    for row in shown:
        lines.append(f"{row['round']:>5}  {row['p_crown']:>13.4f}  {row['p_drop']:>12.4f}  {row['p_carried']:>18.4f}  "
                     f"{row['cum_crown']:>12.4f}  {row['cum_drop']:>11.4f}")
    if len(shown) < len(result["table"]):
        lines.append(f"  ... rounds {len(shown) + 1}-{result['max_rounds']} not shown (P(carried after {len(shown)}) = "
                     f"{shown[-1]['p_carried']:.4f}); the totals above include them")
    lines += ["", ONE_ENTRY]
    return "\n".join(lines)


def show_text(doc: dict, cfg: Config, source: str) -> str:
    block = doc.get("sprt") if isinstance(doc.get("sprt"), dict) else {}
    lines = [
        f"SPRT running score ({source}; params_hash {doc.get('params_hash', '?')})",
        f"alpha      {cfg.alpha:g}",
        f"beta       {cfg.beta:g}",
        f"delta1     {cfg.delta1:g}  (H1: a true gain over the king of {pp(cfg.delta1)} pass rate)",
        f"shared_sd  {cfg.shared_sd:g}  (per-round noise common to every entry)",
        f"A          {cfg.upper:.4f}  (crown: S >= A after at least min_rounds rounds; highest S; one crown per round)",
        f"B          {cfg.lower:.4f}  (drop: S <= B)",
        f"min_rounds {cfg.min_rounds}",
        f"carry_cap  {cfg.carry_cap}",
        f"clip_z     {cfg.clip_z:g}",
        "step       S += (delta1 / v) * (clip(d / se, -clip_z, +clip_z) * se - delta1 / 2), v = se^2 + shared_sd^2",
        "payment    the crown round's LoRA is applied and paid immediately; there is no confirm round",
    ]
    if block.get("screen_target"):
        lines.append(f"screen     {block['screen_target']}")
    carried = block.get("carried") or []
    lines.append(f"carried    {len(carried)} entr{'y' if len(carried) == 1 else 'ies'}")
    for row in carried:
        lines.append(f"  uid {row.get('uid')}: first round {row.get('first_round_id')}, rounds {row.get('rounds')}, "
                     f"score {row.get('score', 0):+.4f}, pooled delta {pp(row.get('pooled_delta') or 0.0)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import os
    import sys

    top = argparse.ArgumentParser(prog="python -m sn120_v2.sprt", description="The SPRT running score of SN120: live numbers, one round's step, and odds for one entry.")
    commands = top.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="the live numbers (A, B, ...) and the carried entries")
    step = commands.add_parser("step", help="one round's step S and z for a paired delta and se")
    step.add_argument("--delta", type=float, required=True, help="paired delta vs the king, pass-rate units (0.01 = +1 pp)")
    step.add_argument("--se", type=float, required=True, help="its standard error, pass-rate units")
    step.add_argument("--score", type=float, help="running score before this round (with --rounds: what settle decides)")
    step.add_argument("--rounds", type=int, default=0, help="rounds scored before this one (default 0)")
    sim = commands.add_parser("simulate", help="P(crown), P(drop) and rounds for one entry with a true gain --delta")
    sim.add_argument("--delta", type=float, required=True, help="true gain over the king, pass-rate units (0.01 = +1 pp)")
    sim.add_argument("--se", type=float, required=True, help="per-round standard error of its paired delta")
    sim.add_argument("--paths", type=int, default=SIM_PATHS, help="Monte Carlo paths (default %(default)s)")
    sim.add_argument("--max-rounds", type=int, default=SIM_ROUNDS, help="rounds per path (default %(default)s)")
    sim.add_argument("--seed", type=int, default=SIM_SEED, help="seed (default %(default)s)")
    sim.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="worker processes; the result does not depend on it (default %(default)s)")
    sim.add_argument("--json", action="store_true", help="print the result as JSON")
    for command in (show, step, sim):
        command.add_argument("--mining-json", default=MINING_URL, help="mining.json: an http(s) address or a file (default %(default)s)")
    args = top.parse_args(argv)
    try:
        doc = load_mining(args.mining_json)
    except (OSError, ValueError) as exc:
        print(f"cannot read {args.mining_json}: {exc}; pass --mining-json FILE with a saved copy", file=sys.stderr)
        return 2
    cfg = config_from_mining(doc)
    if cfg is None:
        print(f"SPRT is off in {args.mining_json}: no `sprt` block and no params.sprt_alpha", file=sys.stderr)
        return 1
    if args.command == "show":
        print(show_text(doc, cfg, args.mining_json))
    elif args.command == "step":
        if not args.se > 0:
            print("--se must be above 0", file=sys.stderr)
            return 2
        print(step_line(args.delta, args.se, cfg))
        if args.score is not None:
            track = Track(score=args.score, rounds=args.rounds)
            outcome = settle([Seat(0, "r000000", track, args.rounds > 0, Obs(SCORED, args.delta, args.se))], cfg)[0]
            print(f"running score {args.score:+.4f} -> {outcome.track.score:+.4f} after {outcome.track.rounds} rounds: "
                  f"{outcome.reason} (as the only entry of the round)")
    else:
        if not args.se > 0 or args.paths < 1 or args.max_rounds < 1:
            print("simulate needs --se > 0, --paths >= 1 and --max-rounds >= 1", file=sys.stderr)
            return 2
        result = simulate(cfg, args.delta, args.se, args.paths, args.max_rounds, args.seed, args.jobs)
        if args.json:
            import json

            print(json.dumps(result | {"config": {key: getattr(cfg, key) for key in CONFIG_KEYS} | {"A": cfg.upper, "B": cfg.lower},
                                       "model": ONE_ENTRY}, indent=1))
        else:
            print(simulate_text(cfg, result, args.mining_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
