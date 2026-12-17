"""Pluggable multi-category evaluation environments for tsarena."""

from __future__ import annotations

from . import agentic, extended, extra, judge, verifiers  # noqa: F401 - register built-in families
from .agentic import PrimeRLEnv, SWEEnv, TerminalEnv
from .extended import (
    LongContextQAEnv,
    SQLDataVerifierEnv,
    SafetyJudgeEnv,
    TranslationJudgeEnv,
    WebBrowseEnv,
    register_synthetic_families,
)
from .base import (
    ENV_REGISTRY,
    EnvAdapter,
    EnvRegistry,
    EvalContext,
    Grade,
    PolicyClientProtocol,
    PolicyResponse,
    Rollout,
    TaskSpec,
    register_env,
)
from .extra import StructuredOutputEnv, ToolUseEnv
from .fleet_protocol import (
    AcquireTimeoutError,
    ExecResult,
    FleetManifestProtocol,
    PreemptedError,
    SandboxFleetError,
    SandboxFleetProtocol,
    SandboxHandle,
    SandboxLost,
)
from .judge import (
    JudgeBackendProtocol,
    JudgeCircuitOpenError,
    JudgeError,
    JudgeHTTP500Error,
    JudgePool,
    JudgePoolConfig,
    JudgeRequest,
    JudgeTimeoutError,
    JudgeVerdict,
    LLMJudgeEnv,
    MockJudgeBackend,
)
from .mixing import CohortScoreResult, FamilyMixConfig, score_mixed_cohort
from .verifiers import CodeVerifierEnv, IFEvalEnv, MathEnv, math_equivalent

__all__ = [
    "AcquireTimeoutError",
    "CodeVerifierEnv",
    "CohortScoreResult",
    "ENV_REGISTRY",
    "EnvAdapter",
    "EnvRegistry",
    "EvalContext",
    "ExecResult",
    "FamilyMixConfig",
    "FleetManifestProtocol",
    "Grade",
    "IFEvalEnv",
    "JudgeBackendProtocol",
    "JudgeCircuitOpenError",
    "JudgeError",
    "JudgeHTTP500Error",
    "JudgePool",
    "JudgePoolConfig",
    "JudgeRequest",
    "JudgeTimeoutError",
    "JudgeVerdict",
    "LLMJudgeEnv",
    "LongContextQAEnv",
    "MathEnv",
    "MockJudgeBackend",
    "PolicyClientProtocol",
    "PolicyResponse",
    "PreemptedError",
    "PrimeRLEnv",
    "Rollout",
    "SQLDataVerifierEnv",
    "SWEEnv",
    "SafetyJudgeEnv",
    "SandboxFleetError",
    "SandboxFleetProtocol",
    "SandboxHandle",
    "SandboxLost",
    "StructuredOutputEnv",
    "TaskSpec",
    "TerminalEnv",
    "ToolUseEnv",
    "TranslationJudgeEnv",
    "WebBrowseEnv",
    "math_equivalent",
    "register_env",
    "register_synthetic_families",
    "score_mixed_cohort",
]
