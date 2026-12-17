"""Seeded fault injector with strict 1:1 fault-ID lifecycle accounting."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

FAULT_TYPES: tuple[str, ...] = (
    "sandbox_pod_kill_rollout",
    "sandbox_pod_kill_grading",
    "container_oom",
    "container_hang",
    "vllm_engine_restart",
    "judge_http_500",
    "judge_timeout",
    "corrupted_lora",
    "duplicate_hotkey",
    "orchestrator_crash",
)

FAULT_OUTCOMES: tuple[str, ...] = (
    "recovered",
    "absorbed_infra_error",
    "rejected_at_validation",
    "trimmed",
)


@dataclass(frozen=True)
class ChaosConfig:
    """Per-event fault injection probabilities (0.0 = disabled)."""

    sandbox_pod_kill_rollout_rate: float = 0.0
    sandbox_pod_kill_grading_rate: float = 0.0
    container_oom_rate: float = 0.0
    container_hang_rate: float = 0.0
    vllm_engine_restart_rate: float = 0.0
    judge_http_500_rate: float = 0.0
    judge_timeout_rate: float = 0.0
    corrupted_lora_rate: float = 0.0
    duplicate_hotkey_rate: float = 0.0
    orchestrator_crash_rate: float = 0.0
    guarantee_corrupt_per_epoch: bool = False
    guarantee_duplicate_per_epoch: bool = False

    @classmethod
    def off(cls) -> "ChaosConfig":
        return cls()

    @classmethod
    def heavy(cls) -> "ChaosConfig":
        return cls(
            sandbox_pod_kill_rollout_rate=0.06,
            sandbox_pod_kill_grading_rate=0.06,
            container_oom_rate=0.04,
            container_hang_rate=0.03,
            vllm_engine_restart_rate=0.03,
            judge_http_500_rate=0.10,
            judge_timeout_rate=0.05,
            corrupted_lora_rate=1.0,
            duplicate_hotkey_rate=1.0,
            orchestrator_crash_rate=0.50,
            guarantee_corrupt_per_epoch=True,
            guarantee_duplicate_per_epoch=True,
        )

    @classmethod
    def extreme(cls) -> "ChaosConfig":
        """High-rate chaos designed to exhaust some retries and exercise infra_error absorption."""
        return cls(
            sandbox_pod_kill_rollout_rate=0.22,
            sandbox_pod_kill_grading_rate=0.28,
            container_oom_rate=0.12,
            container_hang_rate=0.10,
            vllm_engine_restart_rate=0.06,
            judge_http_500_rate=0.28,
            judge_timeout_rate=0.18,
            corrupted_lora_rate=1.0,
            duplicate_hotkey_rate=1.0,
            orchestrator_crash_rate=0.60,
            guarantee_corrupt_per_epoch=True,
            guarantee_duplicate_per_epoch=True,
        )


@dataclass
class FaultRecord:
    fault_id: str
    fault_type: str
    outcome: str | None = None
    seat_id: str | None = None


class FaultInjector:
    """Deterministic seeded fault injector with strict 1:1 fault_id -> terminal outcome tracking."""

    def __init__(self, config: ChaosConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or ChaosConfig.off()
        self.rng = random.Random(seed)
        self._seq: int = 0
        self._records: dict[str, FaultRecord] = {}  # only in-flight (unresolved) faults!
        self._resolved_by_type: dict[str, dict[str, int]] = {
            ft: {
                "injected": 0,
                "recovered": 0,
                "absorbed_infra_error": 0,
                "rejected_at_validation": 0,
                "trimmed": 0,
            }
            for ft in FAULT_TYPES
        }
        self._trimmed_by_seat: dict[str, int] = {}
        self._total_injected_ever: int = 0
        self._rate_map: dict[str, float] = {
            "sandbox_pod_kill_rollout": self.config.sandbox_pod_kill_rollout_rate,
            "sandbox_pod_kill_grading": self.config.sandbox_pod_kill_grading_rate,
            "container_oom": self.config.container_oom_rate,
            "container_hang": self.config.container_hang_rate,
            "vllm_engine_restart": self.config.vllm_engine_restart_rate,
            "judge_http_500": self.config.judge_http_500_rate,
            "judge_timeout": self.config.judge_timeout_rate,
            "corrupted_lora": self.config.corrupted_lora_rate,
            "duplicate_hotkey": self.config.duplicate_hotkey_rate,
            "orchestrator_crash": self.config.orchestrator_crash_rate,
        }

    def inject(self, fault_type: str, *, seat_id: str | None = None) -> str:
        """Unconditionally record an injected fault and return its unique ``fault_id``."""
        self._seq += 1
        self._total_injected_ever += 1
        fid = f"flt-{self._seq:06d}"
        self._records[fid] = FaultRecord(fault_id=fid, fault_type=fault_type, outcome=None, seat_id=seat_id)
        return fid

    def maybe_inject(self, fault_type: str, *, seat_id: str | None = None) -> str | None:
        """Roll against the configured rate for ``fault_type``; return ``fault_id`` if injected."""
        rate = self._rate_map.get(fault_type, 0.0)
        if rate <= 0.0:
            return None
        if rate >= 1.0 or self.rng.random() < rate:
            return self.inject(fault_type, seat_id=seat_id)
        return None

    def should_inject(self, fault_type: str) -> bool:
        """Legacy boolean check (prefer ``maybe_inject`` for 1:1 fault_id tracking)."""
        return self.maybe_inject(fault_type) is not None

    def resolve(self, fault_id: str | None, outcome: str, *, seat_id: str | None = None) -> None:
        """Assign exactly one terminal outcome to ``fault_id`` and fold into bounded counters."""
        if fault_id is None:
            return
        if outcome not in FAULT_OUTCOMES:
            raise ValueError(f"Unknown fault outcome {outcome!r}; expected one of {FAULT_OUTCOMES}")
        rec = self._records.pop(fault_id, None)
        if rec is None:
            # Already resolved (idempotent)
            return
        final_seat = rec.seat_id if rec.seat_id is not None else seat_id
        bucket = self._resolved_by_type.setdefault(
            rec.fault_type,
            {
                "injected": 0,
                "recovered": 0,
                "absorbed_infra_error": 0,
                "rejected_at_validation": 0,
                "trimmed": 0,
            },
        )
        bucket["injected"] += 1
        bucket[outcome] += 1
        if outcome == "trimmed":
            sid = final_seat or "unknown"
            self._trimmed_by_seat[sid] = self._trimmed_by_seat.get(sid, 0) + 1

    def accounting(self) -> dict[str, Any]:
        """Return strict 1:1 per-type, total, and per-seat trimmed fault accounting."""
        by_type: dict[str, dict[str, int]] = {}
        for ft in sorted(set(FAULT_TYPES) | set(self._resolved_by_type.keys())):
            rb = self._resolved_by_type.get(ft, {})
            by_type[ft] = {
                "injected": rb.get("injected", 0),
                "recovered": rb.get("recovered", 0),
                "absorbed_infra_error": rb.get("absorbed_infra_error", 0),
                "rejected_at_validation": rb.get("rejected_at_validation", 0),
                "trimmed": rb.get("trimmed", 0),
                "unaccounted": 0,
            }
        for rec in self._records.values():
            bucket = by_type.setdefault(
                rec.fault_type,
                {
                    "injected": 0,
                    "recovered": 0,
                    "absorbed_infra_error": 0,
                    "rejected_at_validation": 0,
                    "trimmed": 0,
                    "unaccounted": 0,
                },
            )
            bucket["injected"] += 1
            bucket["unaccounted"] += 1

        totals = {
            k: sum(b[k] for b in by_type.values())
            for k in ("injected", "recovered", "absorbed_infra_error", "rejected_at_validation", "trimmed", "unaccounted")
        }
        return {
            "by_type": by_type,
            "totals": totals,
            "trimmed_by_seat": dict(sorted(self._trimmed_by_seat.items())),
        }

    def total_injected(self) -> int:
        return self._total_injected_ever

    def total_unaccounted(self) -> int:
        return len(self._records)

    def summary(self) -> dict[str, Any]:
        return self.accounting()
