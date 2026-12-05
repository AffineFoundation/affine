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
                     d / se, 0)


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


def outcome_row(outcome: Outcome) -> dict:
    """The journal form of one outcome (``RoundDecision.sprt`` and the ``sprt_settled`` rows)."""
    return {"queue_pos": outcome.pos, "status": outcome.status, "reason": outcome.reason,
            **{name: getattr(outcome.track, name) for name in TRACK_FIELDS}}


def row_track(row: dict) -> Track:
    return Track(**{name: row[name] for name in TRACK_FIELDS})


def no_decision(carried: Sequence[tuple[int, str, Track]], reason: str, cfg: Config) -> list[Outcome]:
    """A round with no usable decision (no result, no decision or abandoned): every carried seat missed it."""
    return settle([Seat(pos, first, track, True, Obs(MISSED, reason=reason)) for pos, first, track in carried], cfg)
