"""Shadow synchronous parallel eval server for Bittensor SN120 (Affine)."""

from .bench import BenchCase, default_ab_matrix, run_benchmark_suite
from .config import (
    LAYOUT_HYBRID,
    LAYOUT_SHARED,
    LAYOUT_STATIC,
    QUEUE_INTERLEAVED,
    QUEUE_MODEL_MAJOR,
    QUEUE_TASK_MAJOR,
    ScoringConfig,
    SyncConfig,
    VllmServeConfig,
)
from .draw import LiveCatalogAdapter, RoundDraw, SyntheticCatalog, TaskItem, build_round_draw, derive_round_seed
from .grading import FakeGraderBackend, GradeResult, MathGraderBackend, final_answer
from .intake import Candidate, IntakeRejection, IntakeResult, scan_intake_dir
from .metrics import MetricsPoller, ServerMetricsSample, parse_prometheus_metrics
from .promotion import PromotionRecord, promote_winner
from .scheduler import (
    AdaptiveConcurrencyController,
    EvalRunResult,
    EvalScheduler,
    RolloutOutcome,
    SchedulePlan,
    build_schedule_plan,
)
from .scoring import (
    CandidateMeta,
    CreditEntry,
    ModelStats,
    RoundScoreResult,
    UngradableThresholdError,
    WeightsResult,
    analyze_variance,
    apply_symmetric_drop,
    compute_decayed_weights,
    score_round,
)
from .server import SyncEvalServer
from .state import SyncStateStore
from .trainer import (
    FakeTrainBackend,
    LiquidTrainBackend,
    TrainJobResult,
    build_liquid_train_env,
    stage_train_workdir,
    train_candidates_parallel,
    verify_adapter_dir,
)
from .vllm_pool import FakeVllmPool, VllmPool, build_vllm_argv, stage_directory

__all__ = [
    "AdaptiveConcurrencyController",
    "BenchCase",
    "Candidate",
    "CandidateMeta",
    "CreditEntry",
    "EvalRunResult",
    "EvalScheduler",
    "FakeGraderBackend",
    "FakeTrainBackend",
    "FakeVllmPool",
    "GradeResult",
    "IntakeRejection",
    "IntakeResult",
    "LAYOUT_HYBRID",
    "LAYOUT_SHARED",
    "LAYOUT_STATIC",
    "LiquidTrainBackend",
    "LiveCatalogAdapter",
    "MathGraderBackend",
    "MetricsPoller",
    "ModelStats",
    "PromotionRecord",
    "QUEUE_INTERLEAVED",
    "QUEUE_MODEL_MAJOR",
    "QUEUE_TASK_MAJOR",
    "RolloutOutcome",
    "RoundDraw",
    "RoundScoreResult",
    "SchedulePlan",
    "ScoringConfig",
    "ServerMetricsSample",
    "SyncConfig",
    "SyncEvalServer",
    "SyncStateStore",
    "SyntheticCatalog",
    "TaskItem",
    "TrainJobResult",
    "UngradableThresholdError",
    "VllmPool",
    "VllmServeConfig",
    "WeightsResult",
    "analyze_variance",
    "apply_symmetric_drop",
    "build_liquid_train_env",
    "build_round_draw",
    "build_schedule_plan",
    "build_vllm_argv",
    "compute_decayed_weights",
    "default_ab_matrix",
    "derive_round_seed",
    "final_answer",
    "parse_prometheus_metrics",
    "promote_winner",
    "run_benchmark_suite",
    "scan_intake_dir",
    "score_round",
    "stage_directory",
    "stage_train_workdir",
    "train_candidates_parallel",
    "verify_adapter_dir",
]
