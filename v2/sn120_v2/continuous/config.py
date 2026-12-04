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
    # One-hour training rule (TRAINING section of DESIGN.md, MINER_TRAINING_CONTRACT.md).
    train_wall_s: int = 3600  # training wall clock per seat, from READY; late load counts toward this
    load_cap_s: int = 300  # longest wait for /out/READY before the hour starts anyway (late load counts toward the hour)
    disk_check_s: float = 5.0  # how often /out is measured against sandbox_disk_bytes
    max_infra_requeues: int = 2  # infra ends that re-queue a batch; the next infra-classed end fails it
    kill_grace_s: float = 10.0  # SIGTERM to SIGKILL at the deadline
    bundle_max_bytes: int = 512 * 1024 * 1024  # data + code, uncompressed
    train_log_max_bytes: int = 64 * 1024 * 1024  # head + tail of the sandbox output
    sandbox_backend: str = "jail"  # jail | docker | none (tests only, refused unless allow_unsandboxed_for_tests)
    allow_unsandboxed_for_tests: bool = False
    sandbox_cpus: int = 16
    sandbox_mem_bytes: int = 256 * 1024 ** 3
    sandbox_disk_bytes: int = 200 * 1024 ** 3  # /out (watched) and /tmp (tmpfs) each
    sandbox_pids: int = 4096
    sandbox_uid: int = 65534
    pinned_image: str = ""  # docker: repo@sha256:<64 hex>; required for the docker backend
    pinned_install_digest: str = ""  # jail: install digest of the venv; "" = the recipe's pinned image_digests
    pinned_code_digest: str = ""  # jail: sn120_v2.gpu code digest; "" = recipe.code_digest
    pinned_cuda_driver: str = ""  # nvidia driver version; "" = journaled, not enforced
    pinned_torch: str = ""  # torch version of the sandbox python; "" = journaled, not enforced
    miner_code_enabled: bool = True  # accept affine-train-v1 bundles
    max_train_token_steps_override: int = 0  # replaces params.max_train_token_steps for continuous admission; 0 = no cap
    recipe_ckpt_min_interval_s: float = 60.0  # recipe path: a checkpoint after an update at most this often (0 = every update)
    probe_timeout_s: float = 120.0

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
        if self.train_wall_s < 1 or self.load_cap_s < 0 or self.kill_grace_s < 0 or self.probe_timeout_s <= 0:
            raise ValueError("invalid training clock")
        if self.disk_check_s <= 0 or self.max_infra_requeues < 0:
            raise ValueError("invalid disk_check_s or max_infra_requeues")
        if min(self.bundle_max_bytes, self.train_log_max_bytes, self.sandbox_cpus, self.sandbox_mem_bytes,
               self.sandbox_disk_bytes, self.sandbox_pids) < 1 or self.recipe_ckpt_min_interval_s < 0:
            raise ValueError("sandbox limits must be positive")
        if self.sandbox_backend not in ("jail", "docker", "none"):
            raise ValueError("sandbox_backend must be jail, docker or none")
        if self.sandbox_backend == "none" and not self.allow_unsandboxed_for_tests:
            raise ValueError("sandbox_backend none runs miner code unsandboxed; it is for tests only")
        if self.sandbox_backend == "docker" and not _pinned_ref(self.pinned_image):
            raise ValueError("the docker backend needs pinned_image = repo@sha256:<64 hex>")
        if self.sandbox_uid < 1 or self.max_train_token_steps_override < 0:
            raise ValueError("invalid sandbox uid or token-step override")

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

    def admission_params(self, params):
        """Params for continuous admission and training: the train_cost cap is replaced, every other rule is kept.

        Returns the params and the journal record of the override.
        """
        live = params.max_train_token_steps
        out = dataclasses.replace(params, max_train_token_steps=self.max_train_token_steps_override)
        return out, {"max_train_token_steps": {"live": live, "continuous": out.max_train_token_steps},
                     "params_hash_live": params.params_hash, "params_hash_continuous": out.params_hash}

    def stats_kwargs(self, *, alpha: float | None = None) -> dict:
        out = {"alpha": self.alpha_crown if alpha is None else alpha,
               "theta": self.crown_threshold, "grid_lo": self.cs_grid_lo,
               "grid_hi": self.cs_grid_hi, "grid_points": self.cs_grid_points}
        if self.cs_method == "normal_mixture":
            out["rho"] = self.mixture_rho
        return out


def _pinned_ref(ref: str) -> bool:
    import re
    return bool(re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref or ""))
