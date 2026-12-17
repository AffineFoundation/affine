"""End-to-end CPU-only fault-tolerant mock SN120 subnet for tsarena."""

from __future__ import annotations

from .chaos import FAULT_TYPES, ChaosConfig, FaultInjector
from .clock import SchedulerPerturber, SimClock
from .cluster import MockEngine, MockEvalCluster
from .generator import TaskGeneratorService, build_synthetic_task
from .mock_fleet import MockSandboxFleet, MockSandboxPod, create_rate_per_s
from .orchestrator import (
    CHECKPOINT_SCHEMA_VERSION,
    EpochConfig,
    EpochController,
    EpochResult,
    MockSubnetOrchestrator,
    OrchestratorCrashError,
    SeatProgress,
)
from .submissions import (
    DEFAULT_BASE_MODEL,
    CrownRecord,
    KingLedger,
    MockChainQueue,
    QualityProfile,
    SubmissionRecord,
    SyntheticLoRABundle,
    generate_synthetic_lora,
    make_profile,
)


def __getattr__(name: str):
    if name in ("run_soak", "run_soak_async", "run_crown_race_study"):
        from . import soak

        return getattr(soak, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "ChaosConfig",
    "CrownRecord",
    "DEFAULT_BASE_MODEL",
    "EpochConfig",
    "EpochController",
    "EpochResult",
    "FAULT_TYPES",
    "FaultInjector",
    "KingLedger",
    "MockChainQueue",
    "MockEngine",
    "MockEvalCluster",
    "MockSandboxFleet",
    "MockSandboxPod",
    "MockSubnetOrchestrator",
    "OrchestratorCrashError",
    "QualityProfile",
    "SchedulerPerturber",
    "SeatProgress",
    "SimClock",
    "SubmissionRecord",
    "SyntheticLoRABundle",
    "TaskGeneratorService",
    "build_synthetic_task",
    "create_rate_per_s",
    "generate_synthetic_lora",
    "make_profile",
    "run_soak",
    "run_soak_async",
]
