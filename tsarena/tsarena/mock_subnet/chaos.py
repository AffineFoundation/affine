"""Seeded fault injector for end-to-end mock subnet chaos & soak testing."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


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
            corrupted_lora_rate=0.15,
            duplicate_hotkey_rate=0.15,
            orchestrator_crash_rate=0.50,  # ~50% of epochs crash mid-epoch and resume!
        )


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


class FaultInjector:
    """Deterministic seeded fault injector with per-type injection & recovery counters."""

    def __init__(self, config: ChaosConfig | None = None, *, seed: int = 0) -> None:
        self.config = config or ChaosConfig.off()
        self.rng = random.Random(seed)
        self.injected: dict[str, int] = {k: 0 for k in FAULT_TYPES}
        self.recovered: dict[str, int] = {k: 0 for k in FAULT_TYPES}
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

    def should_inject(self, fault_type: str) -> bool:
        rate = self._rate_map.get(fault_type, 0.0)
        if rate <= 0.0:
            return False
        hit = self.rng.random() < rate
        if hit:
            self.injected[fault_type] = self.injected.get(fault_type, 0) + 1
        return hit

    def record_injected(self, fault_type: str, count: int = 1) -> None:
        self.injected[fault_type] = self.injected.get(fault_type, 0) + count

    def record_recovered(self, fault_type: str, count: int = 1) -> None:
        self.recovered[fault_type] = self.recovered.get(fault_type, 0) + count

    def total_injected(self) -> int:
        return sum(self.injected.values())

    def total_recovered(self) -> int:
        return sum(self.recovered.values())

    def summary(self) -> dict[str, Any]:
        return {
            "injected_by_type": dict(self.injected),
            "recovered_by_type": dict(self.recovered),
            "total_injected": self.total_injected(),
            "total_recovered": self.total_recovered(),
        }
