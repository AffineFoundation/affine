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
COMMAND_FIELDS = ("crown_cmd", "eligibility_cmd", "prepare_cmd", "inference_status_cmd",
                  "ref_prepare_cmd", "ref_start_cmd", "ref_validate_cmd")
REF_K = 8                          # concurrent mode: king reference samples per task (fixed)
REF_PLACEHOLDERS = ("epoch", "bank", "bank_dir", "head", "head8", "refjob", "seed_file", "base_hash")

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
    "concurrent": False,
    "ref_K": REF_K,
    "ref_prepare_cmd": [],
    "ref_start_cmd": [],
    "ref_validate_cmd": [],
    "ref_bank_name_fmt": "{head8}-e{epoch:04d}-s4000-k8",
    "journal_head_kinds": ["crown", "head", "head_change", "promote", "promotion", "king"],
    "intake": {
        "mode": "legacy",           # "legacy" (queue + gamma fee credits) or "channel1" (Commitments channel 1)
        "netuid": 120,
        "mecid": 0,
        "channel": 1,
        "epoch1_open_block": None,  # first block of epoch 1's submission window (channel1 mode)
        "publish_presigned": False, # publish epoch N+1 sealed PUT URLs when epoch N opens
        "presigned_ttl_s": 172800,
        "max_batch_bytes": 268435456,
        "content_type": "application/json",
        "network": "finney",
        "submissions_bucket": None,
        "private_r2_credentials": None,
        "public_r2_env": None,
        "public_r2_endpoint": None,
        "public_r2_bucket": None,
        "burn_uid": 0,
    },
    "trust_payout": {
        "enabled": False,
        "trust_window": 8,
        "delta_target": 0.005,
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
    if isinstance(cfg["n_tasks"], bool) or not isinstance(cfg["n_tasks"], int) or cfg["n_tasks"] < 100:
        raise ConfigError("n_tasks must be an int >= 100")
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
    _validate_concurrent(cfg)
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
    if "max_miner_emission" in tp:
        mme = tp.get("max_miner_emission")
        if isinstance(mme, bool) or not isinstance(mme, (int, float)) or not 0 <= mme <= 1:
            raise ConfigError("trust_payout.max_miner_emission must be a number in [0, 1]")
    ik = cfg.get("intake")
    if not isinstance(ik, dict):
        raise ConfigError("intake must be an object")
    if ik.get("mode") not in ("legacy", "channel1"):
        raise ConfigError("intake.mode must be 'legacy' or 'channel1'")
    for key in ("netuid", "channel", "presigned_ttl_s", "max_batch_bytes"):
        val = ik.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ConfigError(f"intake.{key} must be a positive int")
    if isinstance(ik.get("mecid"), bool) or not isinstance(ik.get("mecid"), int) or ik["mecid"] < 0:
        raise ConfigError("intake.mecid must be a non-negative int")
    first = ik.get("epoch1_open_block")
    if first is not None and (isinstance(first, bool) or not isinstance(first, int) or first < 0):
        raise ConfigError("intake.epoch1_open_block must be null or a non-negative int")
    if not isinstance(ik.get("publish_presigned"), bool):
        raise ConfigError("intake.publish_presigned must be a bool")
    if ik["publish_presigned"] and ik["mode"] != "channel1":
        raise ConfigError("intake.publish_presigned needs intake.mode=channel1")
    if not isinstance(ik.get("content_type"), str) or not ik["content_type"]:
        raise ConfigError("intake.content_type must be a non-empty string")
    return cfg


def _check_placeholders(key: str, text: str) -> None:
    import string
    for _, field, _, _ in string.Formatter().parse(text):
        if field is not None and field.split(".")[0].split("[")[0] not in REF_PLACEHOLDERS:
            raise ConfigError(f"{key}: unknown placeholder {{{field}}}; allowed {list(REF_PLACEHOLDERS)}")


def _validate_concurrent(cfg: dict) -> None:
    if not isinstance(cfg["concurrent"], bool):
        raise ConfigError("concurrent must be a bool")
    if isinstance(cfg["ref_K"], bool) or not isinstance(cfg["ref_K"], int) or cfg["ref_K"] < 1:
        raise ConfigError("ref_K must be a positive int")
    if not isinstance(cfg["ref_bank_name_fmt"], str) or not cfg["ref_bank_name_fmt"]:
        raise ConfigError("ref_bank_name_fmt must be a nonempty string")
    for key in ("ref_prepare_cmd", "ref_start_cmd", "ref_validate_cmd"):
        for arg in cfg[key]:
            _check_placeholders(key, arg)
    _check_placeholders("ref_bank_name_fmt", cfg["ref_bank_name_fmt"])
    if not cfg["concurrent"]:
        return
    if isinstance(cfg["ref_K"], bool) or not isinstance(cfg["ref_K"], int) or cfg["ref_K"] < 1:
        raise ConfigError("ref_K must be a positive int when concurrent")
    for key in ("ref_prepare_cmd", "ref_start_cmd", "ref_validate_cmd"):
        if not cfg[key]:
            raise ConfigError(f"concurrent needs {key}")
    if not cfg["head_refjob"]:
        raise ConfigError("concurrent needs head_refjob (the reference job is the head refjob with the epoch seed)")
    name = ref_bank_name(cfg, head="0" * 64, epoch=1)
    if not name or "/" in name or name.startswith("."):
        raise ConfigError("ref_bank_name_fmt must give a plain directory name")


def ref_bank_name(cfg: dict, *, head: str, epoch: int) -> str:
    """Bank directory name for a concurrent epoch's reference set."""
    try:
        return cfg["ref_bank_name_fmt"].format(head8=head[:8], head=head, epoch=epoch)
    except (KeyError, IndexError, ValueError) as exc:
        raise ConfigError(f"ref_bank_name_fmt: {exc}") from exc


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
