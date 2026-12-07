"""Monte Carlo of the SPRT running-score rule, run through the validator's own pure functions (``sn120_v2.sprt``).

Model (z units, se = 0.01 so d = z * se): ``seats`` seats per round and an always-full queue. Carried entries take seats
first (``sn120_v2.sprt.settle`` keeps at most ``carry_cap``); new entries fill the rest. Each round draws one shared
noise R ~ N(0, shared_z) common to every entry; an entry's z = mu + R + N(0, 1). New entries' mu ~ N(mu_mean, mu_sd).
In ``plant_share`` of the rounds one new seat is a planted entry with mu drawn uniformly from (0, 0.5, 1.0, 1.5, 2.0).
After a crown the true effects are unchanged (restart of the others is the rule's, not the model's).

``--test mixture`` runs the is-better test (``GO_LIVE``: alpha 0.314, beta 0.10, tau 0.005, at most 4 rounds, early drop
after its first round below a running edge of 0.25 pt); ``--compare`` runs the live Wald rule and the is-better go-live numbers
on the same seed and prints both. Each report also counts the drops by reason and the rounds a planted mu = 0 entry
and a null entry (mu <= 0) play before they leave.

    python ops/sprt_mc.py --rounds 500000 --seed 1
    python ops/sprt_mc.py --rounds 500000 --seed 1 --compare
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sn120_v2.sprt import CROWNED, DROPPED, MISSED, SCORED, Config, Obs, Seat, Track, drop_kind, settle  # noqa: E402

SE = 0.01
PLANTED = (0.0, 0.5, 1.0, 1.5, 2.0)
LIVE = dict(alpha=0.08, beta=0.1, delta1=0.010, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0)
GO_LIVE = LIVE | dict(alpha=0.314, beta=0.10, test="mixture", tau=0.005, max_rounds=4, futility_rounds=1, futility_edge=0.0025)
PREVIOUS_GO_LIVE = GO_LIVE | dict(alpha=0.292, futility_rounds=2)
MODEL = dict(seats=6, shared_z=0.6, mu_mean=-0.02, mu_sd=0.30, plant_share=0.10)


@dataclass
class Entry:
    mu: float
    first: str
    planted: bool
    track: Track = field(default_factory=Track)
    played: int = 0  # rounds played since its first round


def simulate(rounds: int, seed: int, cfg: Config, seats: int = 6, shared_z: float = 0.6, mu_mean: float = -0.02,
             mu_sd: float = 0.30, plant_share: float = 0.10) -> dict:
    rng = random.Random(seed)
    carried: list[Entry] = []
    stats = {"rounds": rounds, "crowns": 0, "null_crowns": 0, "null_entries": 0, "entries": 0, "carried_seats": 0,
             "planted": {mu: {"n": 0, "crowned": 0, "rounds_to_crown": 0, "played_to_crown": 0, "left": 0, "played_to_leave": 0}
                         for mu in PLANTED},
             "drops": {}, "null_left": 0, "null_played_to_leave": 0}
    for r in range(rounds):
        rid = f"r{r:09d}"
        new: list[Entry] = []
        plant = rng.random() < plant_share
        for i in range(seats - len(carried)):
            if plant and i == 0:
                entry = Entry(rng.choice(PLANTED), rid, True)
                stats["planted"][entry.mu]["n"] += 1
            else:
                entry = Entry(rng.gauss(mu_mean, mu_sd), rid, False)
            stats["entries"] += 1
            stats["null_entries"] += entry.mu <= 0
            new.append(entry)
        stats["carried_seats"] += len(carried)
        shared = rng.gauss(0.0, shared_z)
        seated = [*carried, *new]
        rows = []
        for pos, entry in enumerate(seated):
            z = entry.mu + shared + rng.gauss(0.0, 1.0)
            entry.played += 1
            rows.append(Seat(pos, entry.first, entry.track, pos < len(carried), Obs(SCORED, z * SE, SE)))
        carried = []
        for outcome in settle(rows, cfg):
            entry = seated[outcome.pos]
            if outcome.status in (CROWNED, DROPPED):
                if entry.planted:
                    stats["planted"][entry.mu]["left"] += 1
                    stats["planted"][entry.mu]["played_to_leave"] += entry.played
                if entry.mu <= 0:
                    stats["null_left"] += 1
                    stats["null_played_to_leave"] += entry.played
            if outcome.status == DROPPED:
                kind = drop_kind(outcome.reason)
                stats["drops"][kind] = stats["drops"].get(kind, 0) + 1
            if outcome.status == CROWNED:
                stats["crowns"] += 1
                stats["null_crowns"] += entry.mu <= 0
                if entry.planted:
                    stats["planted"][entry.mu]["crowned"] += 1
                    stats["planted"][entry.mu]["rounds_to_crown"] += outcome.track.rounds  # k: rounds since its last restart
                    stats["planted"][entry.mu]["played_to_crown"] += entry.played
            elif outcome.status != DROPPED:
                entry.track = outcome.track
                carried.append(entry)
        carried.sort(key=lambda e: seated.index(e))  # settle already ranked and capped; keep seat order stable
    return stats


def report(stats: dict) -> dict:
    rounds = stats["rounds"]
    planted = stats["planted"]
    one = planted[1.0]
    return {
        "rounds": rounds,
        "P(crown | mu=0.5)": planted[0.5]["crowned"] / max(1, planted[0.5]["n"]),
        "P(crown | mu=1.0)": one["crowned"] / max(1, one["n"]),
        "P(crown | mu=1.5)": planted[1.5]["crowned"] / max(1, planted[1.5]["n"]),
        "P(crown | mu=2.0)": planted[2.0]["crowned"] / max(1, planted[2.0]["n"]),
        "P(crown | planted mu=0)": planted[0.0]["crowned"] / max(1, planted[0.0]["n"]),
        "null crowns per null entry": stats["null_crowns"] / max(1, stats["null_entries"]),
        "null crowns per 100 rounds": 100 * stats["null_crowns"] / rounds,
        "crowns per 100 rounds": 100 * stats["crowns"] / rounds,
        "mean rounds to crown at mu=1.0 (k at the crown)": one["rounds_to_crown"] / max(1, one["crowned"]),
        "mean rounds played to crown at mu=1.0 (incl. before restarts)": one["played_to_crown"] / max(1, one["crowned"]),
        "mean carried seats": stats["carried_seats"] / rounds,
        "mean rounds a planted mu=0 entry plays before it leaves": planted[0.0]["played_to_leave"] / max(1, planted[0.0]["left"]),
        "mean rounds a null entry (mu <= 0) plays before it leaves": stats["null_played_to_leave"] / max(1, stats["null_left"]),
        "drops per 100 rounds by reason": {kind: 100 * n / rounds for kind, n in sorted(stats["drops"].items())},
        "planted entries (0, 0.5, 1.0, 1.5, 2.0)": [planted[mu]["n"] for mu in PLANTED],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rounds", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=1)
    for name, value in (LIVE | MODEL).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument("--test", choices=("wald", "mixture"), default="wald")
    parser.add_argument("--previous-go-live", action="store_true", help="compare against the previous is-better go-live numbers: alpha 0.292, early drop after 2 rounds")
    parser.add_argument("--tau", type=float, default=GO_LIVE["tau"])
    parser.add_argument("--max-rounds", type=int, default=None, help="round limit (default none)")
    parser.add_argument("--futility-rounds", type=int, default=None, help="mixture: early drop from this many rounds on (default off)")
    parser.add_argument("--futility-edge", type=float, default=GO_LIVE["futility_edge"], help="mixture: early-drop cutoff on the running edge")
    parser.add_argument("--compare", action="store_true", help="the live Wald rule and the is-better go-live numbers, same seed and model")
    args = parser.parse_args(argv)
    model = {name: getattr(args, name) for name in MODEL}
    if args.compare:
        configs = {"wald (live)": Config(**LIVE), "mixture (go-live)": Config(**GO_LIVE)}
        if args.previous_go_live:
            configs["mixture (previous go-live)"] = Config(**PREVIOUS_GO_LIVE)
    else:
        configs = {args.test: Config(**{name: getattr(args, name) for name in LIVE}, test=args.test, tau=args.tau,
                                     max_rounds=args.max_rounds, futility_rounds=args.futility_rounds,
                                     futility_edge=args.futility_edge)}
    out = {"model": model}
    for name, cfg in configs.items():
        bounds = ({"crown_bound": cfg.crown_bound, "drop_bound": cfg.drop_bound} if cfg.mixture else {"A": cfg.upper, "B": cfg.lower})
        out[name] = {"config": {**{key: getattr(cfg, key) for key in LIVE}, "test": cfg.test, "tau": cfg.tau,
                                "max_rounds": cfg.max_rounds, "futility_rounds": cfg.futility_rounds,
                                "futility_edge": cfg.futility_edge, **bounds},
                     **report(simulate(args.rounds, args.seed, cfg, **model))}
    print(json.dumps(out if len(configs) > 1 else {"model": model, **next(iter(out[k] for k in configs))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
