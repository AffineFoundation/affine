"""Rolling hotkey trust score T_i and 5-king payout with UID 0 burn.

Design (SN120 Run 2):
1. Crowning uses the `> 0` non-regression floor (`delta_{i,e} = score_{i,e} - score_{king,e} > 0`).
   When no eligible complete batch beats king, the merge is skipped and a null/burn slot is pushed.
2. Rolling trust score over the last `W` epochs `[e - W + 1 .. e]`:
   - Missed epochs contribute `0.0` (natural decay).
   - Negative deltas subtract directly from the sum.
   - `T_i = clip(sum(delta_{i,t}) / (W * delta_target), 0.0, 1.0)`.
3. 5-king payout:
   - Keep the last `K = 5` crown slots (crowned winner + its trust score `T_winner`, or null/burn slot).
   - Each slot allocates `(1 / K) * T_winner` to that king's UID (summing if the same hotkey holds
     multiple slots), provided the hotkey is still registered on that UID and `uid != burn_uid`.
   - All remaining weight `1.0 - sum(miner_weights)` (including unfilled slots in early epochs
     `< 5`, null/burn slots, `1 - T_winner`, and deregistered hotkeys) burns to `burn_uid` (UID 0).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .util import atomic_write_json, read_json

DEFAULT_TRUST_WINDOW = 8
DEFAULT_DELTA_TARGET = 0.005
DEFAULT_KINGS_WINDOW = 5
DEFAULT_BURN_UID = 0
DEFAULT_MAX_MINER_EMISSION = 1.0


@dataclass(frozen=True)
class TrustPayoutConfig:
    trust_window: int = DEFAULT_TRUST_WINDOW
    delta_target: float = DEFAULT_DELTA_TARGET
    kings_window: int = DEFAULT_KINGS_WINDOW
    burn_uid: int = DEFAULT_BURN_UID
    max_miner_emission: float = DEFAULT_MAX_MINER_EMISSION

    def __post_init__(self) -> None:
        if isinstance(self.trust_window, bool) or not isinstance(self.trust_window, int) or self.trust_window < 1:
            raise ValueError(f"trust_window must be an int >= 1, got {self.trust_window!r}")
        if not isinstance(self.delta_target, (int, float)) or not math.isfinite(self.delta_target) or self.delta_target <= 0:
            raise ValueError(f"delta_target must be finite and > 0, got {self.delta_target!r}")
        if isinstance(self.kings_window, bool) or not isinstance(self.kings_window, int) or self.kings_window < 1:
            raise ValueError(f"kings_window must be an int >= 1, got {self.kings_window!r}")
        if isinstance(self.burn_uid, bool) or not isinstance(self.burn_uid, int) or self.burn_uid < 0:
            raise ValueError(f"burn_uid must be an int >= 0, got {self.burn_uid!r}")
        m = self.max_miner_emission
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m) or not 0.0 <= m <= 1.0:
            raise ValueError(f"max_miner_emission must be a finite number in [0, 1], got {m!r}")


@dataclass(frozen=True)
class EpochDeltaRecord:
    epoch_id: int
    hotkey: str
    uid: int
    delta: float


@dataclass(frozen=True)
class CrownSlot:
    epoch_id: int
    uid: Optional[int]
    hotkey: Optional[str]
    trust_score: float
    delta: Optional[float] = None

    @property
    def is_burn(self) -> bool:
        return self.uid is None or not self.hotkey


def _clip01(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"non-finite value: {value!r}")
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def compute_trust_score(
    hotkey: str,
    current_epoch: int,
    history: Sequence[EpochDeltaRecord],
    *,
    trust_window: int = DEFAULT_TRUST_WINDOW,
    delta_target: float = DEFAULT_DELTA_TARGET,
) -> float:
    """Compute `T_i = clip(sum_{t=e-W+1}^{e} delta_{i,t} / (W * delta_target), 0.0, 1.0)`.

    - Missed epochs in `[current_epoch - W + 1 .. current_epoch]` contribute `0.0`.
    - Negative deltas subtract directly from the sum.
    - At most one delta per `(hotkey, epoch_id)` is counted (if duplicates exist, the last record wins).
    """
    cfg = TrustPayoutConfig(trust_window=trust_window, delta_target=delta_target)
    min_epoch = current_epoch - cfg.trust_window + 1
    by_epoch: dict[int, float] = {}
    for rec in history:
        if rec.hotkey != hotkey:
            continue
        if min_epoch <= rec.epoch_id <= current_epoch:
            if not math.isfinite(rec.delta):
                raise ValueError(f"non-finite delta {rec.delta!r} for {hotkey} at epoch {rec.epoch_id}")
            by_epoch[rec.epoch_id] = float(rec.delta)
    total_delta = math.fsum(by_epoch.values())
    denom = cfg.trust_window * cfg.delta_target
    return _clip01(total_delta / denom)


def compute_all_trust_scores(
    current_epoch: int,
    history: Sequence[EpochDeltaRecord],
    *,
    trust_window: int = DEFAULT_TRUST_WINDOW,
    delta_target: float = DEFAULT_DELTA_TARGET,
) -> dict[str, float]:
    """Compute rolling trust scores `T_i` for every hotkey seen in the active window."""
    min_epoch = current_epoch - trust_window + 1
    hotkeys = sorted({r.hotkey for r in history if min_epoch <= r.epoch_id <= current_epoch})
    return {
        hk: compute_trust_score(hk, current_epoch, history, trust_window=trust_window, delta_target=delta_target)
        for hk in hotkeys
    }


def extract_epoch_deltas(epoch_id: int, decision: Mapping[str, Any]) -> list[EpochDeltaRecord]:
    """Extract evaluated complete-batch `EpochDeltaRecord` entries from a `score.decide` result."""
    records: list[EpochDeltaRecord] = []
    for row in decision.get("scores") or ():
        if not row.get("complete"):
            continue
        delta = row.get("delta")
        if delta is None or not math.isfinite(delta):
            continue
        if row.get("hotkey") and row.get("uid") is not None:
            records.append(
                EpochDeltaRecord(
                    epoch_id=int(epoch_id),
                    hotkey=str(row["hotkey"]),
                    uid=int(row["uid"]),
                    delta=float(delta),
                )
            )
    return records


def build_crown_slot(
    epoch_id: int,
    decision: Mapping[str, Any],
    trust_scores: Mapping[str, float],
) -> CrownSlot:
    """Create the crown slot for `epoch_id`: crowned winner with `T_winner`, or a null/burn slot."""
    winner = decision.get("winner")
    if decision.get("crown") and winner and winner.get("hotkey") and winner.get("uid") is not None:
        hotkey = str(winner["hotkey"])
        t_win = _clip01(float(trust_scores.get(hotkey, 0.0)))
        delta = winner.get("delta")
        return CrownSlot(
            epoch_id=int(epoch_id),
            uid=int(winner["uid"]),
            hotkey=hotkey,
            trust_score=t_win,
            delta=float(delta) if delta is not None else None,
        )
    return CrownSlot(epoch_id=int(epoch_id), uid=None, hotkey=None, trust_score=0.0, delta=None)


def compute_five_king_weights(
    crown_slots: Sequence[CrownSlot],
    registered_hotkeys: Mapping[int, str],
    *,
    kings_window: int = DEFAULT_KINGS_WINDOW,
    burn_uid: int = DEFAULT_BURN_UID,
    max_miner_emission: float = DEFAULT_MAX_MINER_EMISSION,
) -> dict[int, float]:
    """Compute normalized chain weights from the last `kings_window` (default 5) crown slots.

    - Each of the last `K` slots has budget `1 / K`.
    - A crowned slot allocates `(1 / K) * T_winner` to `slot.uid` if `registered_hotkeys.get(uid) == hotkey`
      and `uid != burn_uid`. Multiple slots held by the same hotkey sum together.
    - All leftover weight (unfilled slots when `len(crown_slots) < K`, null/burn slots, `1 - T_winner`,
      or deregistered hotkeys) goes to `burn_uid`.
    - Always sums to `1.0` (within floating-point tolerance) with no negative or non-finite weights.
    """
    cfg = TrustPayoutConfig(kings_window=kings_window, burn_uid=burn_uid, max_miner_emission=max_miner_emission)
    recent = list(crown_slots[-cfg.kings_window :])
    slot_share = 1.0 / cfg.kings_window

    miner_weights: dict[int, float] = {}
    for slot in recent:
        if slot.is_burn or slot.uid is None or slot.hotkey is None:
            continue
        if slot.uid == cfg.burn_uid:
            continue
        if registered_hotkeys.get(slot.uid) != slot.hotkey:
            continue
        payout_share = slot_share * _clip01(slot.trust_score)
        if payout_share > 0.0:
            miner_weights[slot.uid] = miner_weights.get(slot.uid, 0.0) + payout_share

    miner_total = math.fsum(miner_weights.values())
    cap = float(cfg.max_miner_emission)
    if cap < 1.0 and miner_total > cap:
        # Emission ramp (Jacob t1685u): scale all miner weights proportionally so their total is cap;
        # the remainder (always >= 1 - cap) burns to burn_uid.
        scale = cap / miner_total
        miner_weights = {uid: w * scale for uid, w in miner_weights.items()}
        miner_total = math.fsum(miner_weights.values())
    burn_weight = max(0.0, 1.0 - miner_total)

    table: dict[int, float] = {uid: w for uid, w in sorted(miner_weights.items()) if w > 0.0}
    if burn_weight > 1e-12 or not table:
        table[cfg.burn_uid] = burn_weight if table else 1.0
    else:
        # Absorb sub-1e-12 floating-point dust into the largest entry so total == 1.0 cleanly
        total = math.fsum(table.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
            table[cfg.burn_uid] = burn_weight

    total = math.fsum(table.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"weight table does not sum to 1.0: {total!r}")
    return table


def record_epoch_trust_payout(
    state_path: Path,
    epoch_id: int,
    decision: Mapping[str, Any],
    *,
    registered_hotkeys: Optional[Mapping[int, str]] = None,
    cfg: TrustPayoutConfig = TrustPayoutConfig(),
) -> dict[str, Any]:
    """Update persistent trust-payout state for `epoch_id` (idempotent per epoch) and return summary."""
    raw = read_json(state_path, {}) or {}
    history = [
        EpochDeltaRecord(
            epoch_id=int(r["epoch_id"]),
            hotkey=str(r["hotkey"]),
            uid=int(r["uid"]),
            delta=float(r["delta"]),
        )
        for r in raw.get("history", [])
        if int(r["epoch_id"]) != int(epoch_id)
    ]
    history.extend(extract_epoch_deltas(epoch_id, decision))
    history.sort(key=lambda r: (r.epoch_id, r.uid, r.hotkey))

    trust_scores = compute_all_trust_scores(
        epoch_id, history, trust_window=cfg.trust_window, delta_target=cfg.delta_target
    )
    new_slot = build_crown_slot(epoch_id, decision, trust_scores)

    slots = [
        CrownSlot(
            epoch_id=int(s["epoch_id"]),
            uid=int(s["uid"]) if s.get("uid") is not None else None,
            hotkey=str(s["hotkey"]) if s.get("hotkey") else None,
            trust_score=float(s.get("trust_score", 0.0)),
            delta=float(s["delta"]) if s.get("delta") is not None else None,
        )
        for s in raw.get("crown_slots", [])
        if int(s["epoch_id"]) != int(epoch_id)
    ]
    slots.append(new_slot)
    slots.sort(key=lambda s: s.epoch_id)

    reg: Mapping[int, str]
    if registered_hotkeys is not None:
        reg = registered_hotkeys
    else:
        # Default to assuming crowned hotkeys remain registered on their winning UIDs when no metagraph is passed.
        reg = {s.uid: s.hotkey for s in slots if s.uid is not None and s.hotkey is not None}

    weights = compute_five_king_weights(
        slots, reg, kings_window=cfg.kings_window, burn_uid=cfg.burn_uid,
        max_miner_emission=cfg.max_miner_emission,
    )

    state_doc = {
        "schema": "sn120-trust-payout-state-v1",
        "payout_mode": "trust_5king",
        "allow_burn_uid_weight": True,
        "config": asdict(cfg),
        "last_epoch": int(epoch_id),
        "history": [asdict(r) for r in history],
        "crown_slots": [asdict(s) for s in slots],
        "latest_trust_scores": trust_scores,
        "latest_weights": {str(uid): w for uid, w in sorted(weights.items())},
    }
    atomic_write_json(state_path, state_doc)
    return {
        "epoch_id": int(epoch_id),
        "crown_slot": asdict(new_slot),
        "trust_scores": trust_scores,
        "weights": weights,
    }
