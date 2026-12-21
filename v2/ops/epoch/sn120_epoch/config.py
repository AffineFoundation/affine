"""Load and validate epoch_config.json. Two knobs are owner decisions gated by decided_by."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

CROWN_BARS = ("none", "bonferroni", "positive_delta")
SEED_SOURCES = ("fresh", "head_refjob")
TIE_BREAK = "earliest_queue_pos"
GATED = ("crown_bar", "participant_cap")
COMMAND_FIELDS = ("crown_cmd", "eligibility_cmd", "prepare_cmd", "inference_status_cmd")

DEFAULTS: dict[str, Any] = {
    "schema": "sn120-epoch-config-v1",
    "crown_bar": "none",
    "fwer": 0.10,
    "participant_cap": None,
    "capacity": {"target_gpus": 8, "max_nodes": 1},
    "decided_by": {"crown_bar": "", "participant_cap": ""},
    "n_tasks": 4000,
    "draw": "fresh_per_epoch",
    "epoch1_seed_source": "fresh",
    "head_refjob": None,          # job.template.json whose round_seed/snapshot define the head draw
    "tie_break": TIE_BREAK,
    "auto_crown": False,
    "auto_next": False,
    "crown_cmd": [],
    "eligibility_cmd": [],
    "prepare_cmd": [],
    "inference_status_cmd": [],
    "king_bank_dir": None,         # default <liquid_root>/kingbank
    "king_bank_name": None,        # e.g. "51f86a13-s4000-k8"; else scan for a digest match
    "bank_building": False,
    "pod_king_bank_dir": "/root/liq/kingbank",
    "seat_minutes": 60,            # ETA only
    "crown_block": None,           # restart_check payout: receipt block must exceed this
    "journal_head_kinds": ["crown", "head", "head_change", "promote", "promotion", "king"],
    "trust_payout": {
        "enabled": False,
        "trust_window": 8,
        "delta_target": 0.01,
        "kings_window": 5,
        "burn_uid": 0,
    },
    "paths": {
        "liquid_root": "/home/const/sn120-liquid",
        "site": None,              # default <liquid_root>/site
        "weights_state": "/home/const/sn120-v2-weights/weights_state.json",
    },
}


class ConfigError(ValueError):
    pass


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def validate(cfg: dict) -> dict:
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f"unknown config fields: {sorted(unknown)}")
    if cfg["crown_bar"] not in CROWN_BARS:
        raise ConfigError(f"crown_bar must be one of {CROWN_BARS}")
    if not (isinstance(cfg["fwer"], (int, float)) and 0 < cfg["fwer"] < 1):
        raise ConfigError("fwer must be in (0, 1)")
    cap = cfg["participant_cap"]
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
        raise ConfigError("participant_cap must be null or a positive int")
    capacity = cfg["capacity"]
    for key in ("target_gpus", "max_nodes"):
        if isinstance(capacity.get(key), bool) or not isinstance(capacity.get(key), int) or capacity[key] < 1:
            raise ConfigError(f"capacity.{key} must be a positive int")
    if not isinstance(cfg["decided_by"], dict):
        raise ConfigError("decided_by must be an object {crown_bar, participant_cap}")
    if cfg["n_tasks"] != 4000:
        raise ConfigError("n_tasks is fixed at 4000")
    if cfg["draw"] != "fresh_per_epoch":
        raise ConfigError("draw must be fresh_per_epoch")
    if cfg["epoch1_seed_source"] not in SEED_SOURCES:
        raise ConfigError(f"epoch1_seed_source must be one of {SEED_SOURCES}")
    if cfg["epoch1_seed_source"] == "head_refjob" and not cfg["head_refjob"]:
        raise ConfigError("epoch1_seed_source=head_refjob needs head_refjob (a job.template.json path)")
    if cfg["tie_break"] != TIE_BREAK:
        raise ConfigError(f"tie_break is fixed: {TIE_BREAK}")
    for key in ("auto_crown", "auto_next", "bank_building"):
        if not isinstance(cfg[key], bool):
            raise ConfigError(f"{key} must be a bool")
    for key in COMMAND_FIELDS:
        if not (isinstance(cfg[key], list) and all(isinstance(a, str) for a in cfg[key])):
            raise ConfigError(f"{key} must be an argv list of strings")
    if cfg["auto_crown"] and not cfg["crown_cmd"]:
        raise ConfigError("auto_crown needs crown_cmd")
    if not isinstance(cfg["seat_minutes"], (int, float)) or cfg["seat_minutes"] <= 0:
        raise ConfigError("seat_minutes must be positive")
    tp = cfg.get("trust_payout")
    if not isinstance(tp, dict):
        raise ConfigError("trust_payout must be an object")
    if not isinstance(tp.get("enabled"), bool):
        raise ConfigError("trust_payout.enabled must be a bool")
    for key in ("trust_window", "kings_window"):
        val = tp.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ConfigError(f"trust_payout.{key} must be a positive int")
    burn_uid = tp.get("burn_uid")
    if isinstance(burn_uid, bool) or not isinstance(burn_uid, int) or burn_uid < 0:
        raise ConfigError("trust_payout.burn_uid must be a non-negative int")
    dt = tp.get("delta_target")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or dt <= 0:
        raise ConfigError("trust_payout.delta_target must be positive")
    return cfg


def load(path: Path | str | None = None, overrides: dict | None = None) -> dict:
    data = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = _merge(DEFAULTS, data)
    if overrides:
        cfg = _merge(cfg, overrides)
    return validate(cfg)


def undecided(cfg: dict) -> list[str]:
    """Owner decisions not yet recorded; open_epoch refuses while this is nonempty."""
    return [key for key in GATED if not str(cfg["decided_by"].get(key) or "").strip()]


def root(cfg: dict) -> Path:
    return Path(cfg["paths"]["liquid_root"])


def site(cfg: dict) -> Path:
    return Path(cfg["paths"]["site"] or root(cfg) / "site")


def bank_dir(cfg: dict) -> Path:
    return Path(cfg["king_bank_dir"] or root(cfg) / "kingbank")


def fill(argv: list[str], **values: Any) -> list[str]:
    return [arg.format(**values) for arg in argv]
