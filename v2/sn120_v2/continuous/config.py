"""One immutable configuration identity for every continuous-test decision."""
from __future__ import annotations

import dataclasses
import math
import tomllib
from pathlib import Path

from ..canonical import canonical_json, digest


@dataclasses.dataclass(frozen=True)
class ContinuousConfig:
    king_gpus: int = 2
    seat_gpus: int = 6
    cs_method: str = "mixbet"
    alpha_crown: float = .02
    crown_threshold: float = 0.0
    cs_grid_lo: float = -.2
    cs_grid_hi: float = .2
    cs_grid_points: int = 401
    mixture_rho: float = .01
    futility_rule: str = "fixed_z"
    alpha_futility: float = .05
    futility_margin: float = .005
    futility_z: float = 0.5
    futility_min_draws: int = 1000
    task_cap: int = 8000
    min_draws_crown: int = 500
    lag_window: int = 100
    anchor_rate: float = .02
    stream_seed: str = "continuous-local"
    log_rotate_bytes: int = 64 * 1024 * 1024
    repair_on_reset: bool = False
    first_port: int = 8100
    request_timeout_s: float = 300.0
    decision_every: int = 50
    inflight_per_gpu: int = 256
    poll_s: float = 120.0

    def __post_init__(self) -> None:
        if self.king_gpus < 1 or self.seat_gpus < 1 or self.task_cap < 1 or self.min_draws_crown < 1 or self.lag_window < 1:
            raise ValueError("GPU counts and draw limits must be positive")
        if self.cs_method not in ("mixbet", "betting", "normal_mixture", "empirical_bernstein"):
            raise ValueError("unknown cs_method")
        if not 0 < self.alpha_crown < 1 or not 0 < self.alpha_futility < 1:
            raise ValueError("alpha must be in (0,1)")
        if self.futility_rule not in ("cs_upper", "fixed_z"):
            raise ValueError("invalid futility rule")
        if not -1 <= self.crown_threshold <= 1 or self.cs_grid_points < 2:
            raise ValueError("invalid threshold or confidence grid")
        if not 0 <= self.anchor_rate < 1 or self.log_rotate_bytes < 1:
            raise ValueError("invalid stream configuration")

    @property
    def config_hash(self) -> str:
        return digest(self.to_dict())

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> "ContinuousConfig":
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
        if "continuous" in raw:
            raw = raw["continuous"]
        return cls(**raw)

    def stats_kwargs(self, *, alpha: float | None = None) -> dict:
        out = {"alpha": self.alpha_crown if alpha is None else alpha,
               "theta": self.crown_threshold, "grid_lo": self.cs_grid_lo,
               "grid_hi": self.cs_grid_hi, "grid_points": self.cs_grid_points}
        if self.cs_method == "normal_mixture":
            out["rho"] = self.mixture_rho
        return out
