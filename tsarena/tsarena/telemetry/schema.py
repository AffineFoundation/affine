"""Typed dataclass schemas for SN120 v2 public R2 telemetry feeds.

All public timestamps are UTC ISO-8601 strings ending in ``Z``.
Every top-level feed dataclass includes ``schema_version`` and serializes to
canonical UTF-8 JSON (``allow_nan=False``, ``sort_keys=True``).
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import hmac
import json
import re
from typing import Any, Mapping, Sequence

from .layout import DEFAULT_PUBLIC_BASE_URL, TELEMETRY_ENDPOINTS

SCHEMA_VERSION = "sn120-telemetry-v2.0"
NETWORK_VERSION = "sn120-v2"

_UTC_ISO_Z_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z\Z"
)


# ---------------------------------------------------------------------------
# Timestamp & serialization helpers
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 ending in ``Z``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def format_utc_iso(value: _dt.datetime | float | int | str) -> str:
    """Convert a datetime, unix timestamp, or ISO string to UTC ISO-8601 ending in ``Z``."""
    if isinstance(value, str):
        text = value.strip()
        if _UTC_ISO_Z_RE.fullmatch(text):
            return text
        if text.endswith("+00:00"):
            candidate = text[:-6] + "Z"
            if _UTC_ISO_Z_RE.fullmatch(candidate):
                return candidate
        dt = _dt.datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        else:
            dt = dt.astimezone(_dt.timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(value, (int, float)):
        dt = _dt.datetime.fromtimestamp(float(value), tz=_dt.timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(value, _dt.datetime):
        dt = value.replace(tzinfo=_dt.timezone.utc) if value.tzinfo is None else value.astimezone(_dt.timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    raise TypeError(f"unsupported timestamp value: {type(value).__name__}")


def is_utc_iso_z(value: object) -> bool:
    """True iff ``value`` is a valid UTC ISO-8601 timestamp string ending in ``Z``."""
    if not isinstance(value, str) or not _UTC_ISO_Z_RE.fullmatch(value):
        return False
    try:
        _dt.datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False
    return True


def require_utc_iso_z(value: str, *, field_name: str = "timestamp") -> str:
    if not is_utc_iso_z(value):
        raise ValueError(f"{field_name} must be UTC ISO-8601 ending in Z, got {value!r}")
    return value


def parse_utc_iso_unix(value: str) -> float:
    """Parse a UTC ISO-8601 string ending in ``Z`` to a Unix timestamp in seconds."""
    require_utc_iso_z(value, field_name="timestamp")
    return _dt.datetime.fromisoformat(value[:-1] + "+00:00").timestamp()


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a dict or dataclass to canonical UTF-8 JSON bytes."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def canonical_jsonl_bytes(rows: Sequence[Any]) -> bytes:
    """Serialize a sequence of dicts or dataclasses to UTF-8 JSONL bytes."""
    lines: list[str] = []
    for row in rows:
        item = dataclasses.asdict(row) if (dataclasses.is_dataclass(row) and not isinstance(row, type)) else row
        lines.append(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash_task(prompt: str, tests: Any, family: str) -> str:
    """Deterministic content hash for a task's prompt, tests, and family."""
    payload = json.dumps(
        {"family": family, "prompt": prompt, "tests": tests},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def anonymize_machine_id(raw_identifier: str, role: str, *, salt: str) -> str:
    """Derive a stable, non-reversible anonymized machine ID (never leaks raw IP/hostname)."""
    if not salt or len(salt) < 8:
        raise ValueError("machine ID anonymization salt must be at least 8 characters")
    role_clean = re.sub(r"[^a-z0-9-]", "", role.strip().lower()) or "node"
    digest = hmac.new(
        salt.encode("utf-8"),
        f"{role_clean}:{raw_identifier}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]
    return f"{role_clean}-{digest}"


# ---------------------------------------------------------------------------
# Base mixin for feed dataclasses
# ---------------------------------------------------------------------------
class _FeedMixin:
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)  # type: ignore[arg-type]

    def to_json_bytes(self) -> bytes:
        return canonical_json_bytes(self)


# ---------------------------------------------------------------------------
# 1. Task pools & active eval tasks
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TaskRecord:
    task_id: str
    family: str
    prompt: str
    tests: Any
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    content_hash: str = ""
    added_at: str = dataclasses.field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        require_utc_iso_z(self.added_at, field_name="added_at")
        if not self.content_hash:
            object.__setattr__(self, "content_hash", content_hash_task(self.prompt, self.tests, self.family))


@dataclasses.dataclass(frozen=True)
class GlobalEnvPoolFeed(_FeedMixin):
    pool_hash: str
    tasks: list[TaskRecord]
    families: dict[str, int] = dataclasses.field(default_factory=dict)
    total_tasks: int = 0
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.total_tasks == 0 and self.tasks:
            object.__setattr__(self, "total_tasks", len(self.tasks))
        if not self.families and self.tasks:
            counts: dict[str, int] = {}
            for t in self.tasks:
                counts[t.family] = counts.get(t.family, 0) + 1
            object.__setattr__(self, "families", dict(sorted(counts.items())))


@dataclasses.dataclass(frozen=True)
class EvalPoolFeed(_FeedMixin):
    pool_hash: str
    tasks: list[TaskRecord]
    families: dict[str, int] = dataclasses.field(default_factory=dict)
    total_tasks: int = 0
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.total_tasks == 0 and self.tasks:
            object.__setattr__(self, "total_tasks", len(self.tasks))
        if not self.families and self.tasks:
            counts: dict[str, int] = {}
            for t in self.tasks:
                counts[t.family] = counts.get(t.family, 0) + 1
            object.__setattr__(self, "families", dict(sorted(counts.items())))


@dataclasses.dataclass(frozen=True)
class ActiveTaskProgress:
    task_id: str
    family: str
    prompt: str
    tests: Any
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    content_hash: str = ""
    completed_seats: int = 0
    total_seats: int = 0
    infra_error_drops: int = 0
    status: str = "pending"  # "pending" | "running" | "completed" | "dropped"

    def __post_init__(self) -> None:
        if not self.content_hash:
            object.__setattr__(self, "content_hash", content_hash_task(self.prompt, self.tests, self.family))


@dataclasses.dataclass(frozen=True)
class ActiveEvalTasksFeed(_FeedMixin):
    epoch_id: str
    tasks: list[ActiveTaskProgress]
    total_tasks: int = 0
    completed_tasks: int = 0
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.total_tasks == 0 and self.tasks:
            object.__setattr__(self, "total_tasks", len(self.tasks))
        if self.completed_tasks == 0 and self.tasks:
            done = sum(1 for t in self.tasks if t.status == "completed")
            object.__setattr__(self, "completed_tasks", done)


# ---------------------------------------------------------------------------
# 2. Rollouts (JSONL per epoch/seat + manifest)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class RolloutRecord(_FeedMixin):
    epoch_id: str
    seat_id: str
    miner_hotkey: str
    task_id: str
    family: str
    sample_idx: int
    prompt_hash: str
    output: str
    passed: bool
    score: float
    stdout: str = ""
    stderr: str = ""
    tokens_generated: int = 0
    latency_s: float = 0.0
    error_kind: str | None = None
    created_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.created_at, field_name="created_at")


@dataclasses.dataclass(frozen=True)
class RolloutSeatRef:
    seat_id: str
    miner_hotkey: str
    key: str
    line_count: int
    sha256: str
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


@dataclasses.dataclass(frozen=True)
class RolloutsManifestFeed(_FeedMixin):
    epoch_id: str
    seats: list[RolloutSeatRef]
    finalized: bool = False
    total_rollouts: int = 0
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.total_rollouts == 0 and self.seats:
            object.__setattr__(self, "total_rollouts", sum(s.line_count for s in self.seats))


# ---------------------------------------------------------------------------
# 3. Scores
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TaskScoreEntry:
    task_id: str
    family: str
    score: float
    passed: bool
    infra_dropped: bool = False


@dataclasses.dataclass(frozen=True)
class SeatScoreSummary:
    seat_id: str
    miner_hotkey: str
    miner_uid: int
    status: str  # "evaluating" | "scored" | "crowned" | "trimmed" | "disqualified" | "duplicate"
    per_family_normalized: dict[str, float]
    composite_score: float
    margin_to_leader: float
    completed_tasks: int
    trim_reason: str | None = None
    dq_reason: str | None = None
    is_duplicate: bool = False
    duplicate_of_seat_id: str | None = None
    task_scores: list[TaskScoreEntry] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class ScoresFeed(_FeedMixin):
    epoch_id: str
    seats: list[SeatScoreSummary]
    common_completed_tasks: int = 0
    leader_seat_id: str | None = None
    finalized: bool = False
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


# ---------------------------------------------------------------------------
# 4. Hparams
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class HparamsFeed(_FeedMixin):
    base_model: str
    base_model_key: str
    lora_config: dict[str, Any]
    epoch_rules: dict[str, Any]
    env_weights: dict[str, float]
    judge_config: dict[str, Any]
    eval_boxes: dict[str, Any]
    network_version: str = NETWORK_VERSION
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


def default_sn120_v2_hparams(
    *,
    env_weights: Mapping[str, float] | None = None,
    updated_at: str | None = None,
) -> HparamsFeed:
    """Confirmed SN120 v2 network hyperparameters."""
    return HparamsFeed(
        base_model="Qwen/Qwen3.6-35B-A3B",
        base_model_key="qwen3.6-35b-a3b",
        lora_config={
            "target_mode": "attn+experts",
            "expert_max_rank": 16,
            "allowed_ranks": [8, 16],
            "alpha_max": 128,
            "dtype": "bfloat16",
            "merge_kernel": "fixed-order-v1",
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_b",
                "in_proj_a",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            "target_parameters": [
                "mlp.experts.gate_up_proj",
                "mlp.experts.down_proj",
            ],
        },
        epoch_rules={
            "per_batch_train_cap_min": 200,
            "stall_trim_min": 30,
            "king_emission_epochs": 5,
            "crown_rule": "highest_eligible_score",
            "duplicate_exclusion": "byte_identical_only",
            "min_common_tasks": 150,
            "speed_drift_alarm_ratio": 0.80,
            "epoch_k_min": 4,
            "epoch_k_max": 32,
        },
        env_weights=dict(env_weights) if env_weights is not None else {
            "code": 0.35,
            "math": 0.35,
            "reasoning": 0.30,
        },
        judge_config={
            "circuit_breaker_enabled": True,
            "infra_error_policy": "drop_task_no_penalty",
            "paired_common_set": True,
        },
        eval_boxes={
            "topology": "2x 8xB300",
            "box_count": 2,
            "gpus_per_box": 8,
            "gpu_model": "B300",
            "max_loras_per_gpu": 8,
            "sharding": "1/M",
        },
        updated_at=updated_at or utc_now_iso(),
    )


# ---------------------------------------------------------------------------
# 5. Machines (anonymized IDs only — never raw IPs/ports/hostnames/SSH)
# ---------------------------------------------------------------------------
VALID_MACHINE_ROLES = frozenset({"eval", "generator", "env-runner"})
VALID_MACHINE_STATUSES = frozenset({"alive", "degraded", "down"})


@dataclasses.dataclass(frozen=True)
class MachineStatusEntry:
    machine_id: str  # anonymized salted hash (e.g. eval-a1b2c3d4e5f60708)
    role: str  # "eval" | "generator" | "env-runner"
    status: str  # "alive" | "degraded" | "down"
    last_heartbeat_at: str
    last_heartbeat_age_s: float
    gpu_utilization_pct: float | None = None
    gpu_memory_pct: float | None = None
    container_count: int = 0
    cache_utilization_pct: float | None = None

    def __post_init__(self) -> None:
        require_utc_iso_z(self.last_heartbeat_at, field_name="last_heartbeat_at")
        if self.role not in VALID_MACHINE_ROLES:
            raise ValueError(f"invalid machine role {self.role!r}; expected one of {sorted(VALID_MACHINE_ROLES)}")
        if self.status not in VALID_MACHINE_STATUSES:
            raise ValueError(f"invalid machine status {self.status!r}; expected one of {sorted(VALID_MACHINE_STATUSES)}")


@dataclasses.dataclass(frozen=True)
class MachinesFeed(_FeedMixin):
    machines: list[MachineStatusEntry]
    counts_by_role: dict[str, int] = dataclasses.field(default_factory=dict)
    counts_by_status: dict[str, int] = dataclasses.field(default_factory=dict)
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if not self.counts_by_role:
            by_role = {r: 0 for r in sorted(VALID_MACHINE_ROLES)}
            for m in self.machines:
                by_role[m.role] = by_role.get(m.role, 0) + 1
            object.__setattr__(self, "counts_by_role", by_role)
        if not self.counts_by_status:
            by_status = {s: 0 for s in sorted(VALID_MACHINE_STATUSES)}
            for m in self.machines:
                by_status[m.status] = by_status.get(m.status, 0) + 1
            object.__setattr__(self, "counts_by_status", by_status)


# ---------------------------------------------------------------------------
# 6. Queue & training stats (NO queued/failed batch contents or URLs)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TrainingTimeStats:
    count: int = 0
    min_s: float | None = None
    p50_s: float | None = None
    mean_s: float | None = None
    p95_s: float | None = None
    max_s: float | None = None


@dataclasses.dataclass(frozen=True)
class QueueAndTrainingFeed(_FeedMixin):
    queued_hotkeys_count: int
    total_batches_trained: int
    in_flight_training_count: int = 0
    training_time_stats: TrainingTimeStats = dataclasses.field(default_factory=TrainingTimeStats)
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


# ---------------------------------------------------------------------------
# 7. Kings (crowned king manifests, index, batches, LoRAs)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class KingLoraFileRef:
    name: str
    key: str
    sha256: str
    size_bytes: int


@dataclasses.dataclass(frozen=True)
class KingManifest(_FeedMixin):
    king_id: str
    epoch_id: str
    miner_uid: int
    miner_hotkey: str
    crowned_at: str
    composite_score: float
    parent_base_hash: str
    expected_base_hash: str
    batch_sha256: str
    batch_key: str
    lora_sha256: str
    lora_files: list[KingLoraFileRef] = dataclasses.field(default_factory=list)
    emission_epochs_remaining: int = 5
    status: str = "crowned"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.crowned_at, field_name="crowned_at")


@dataclasses.dataclass(frozen=True)
class KingsIndexFeed(_FeedMixin):
    kings: list[dict[str, Any]]
    total_kings: int = 0
    latest_king_id: str | None = None
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.total_kings == 0 and self.kings:
            object.__setattr__(self, "total_kings", len(self.kings))
        if self.latest_king_id is None and self.kings:
            object.__setattr__(self, "latest_king_id", self.kings[-1].get("king_id"))


# ---------------------------------------------------------------------------
# 8. Network status, Epoch status & Explorer root index
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class JudgeCircuitBreakerHealth:
    state: str = "closed"  # "closed" | "half_open" | "open"
    failure_rate: float = 0.0
    consecutive_failures: int = 0
    last_tripped_at: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ("closed", "half_open", "open"):
            raise ValueError(f"invalid circuit-breaker state: {self.state!r}")
        if self.last_tripped_at is not None:
            require_utc_iso_z(self.last_tripped_at, field_name="last_tripped_at")


@dataclasses.dataclass(frozen=True)
class EpochStatusFeed(_FeedMixin):
    epoch_id: str
    phase: str  # "idle" | "training" | "evaluating" | "scoring" | "crowning" | "closed"
    opened_at: str
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    closed_at: str | None = None
    active_seats: int = 0
    completed_tasks: int = 0
    total_tasks: int = 0
    infra_error_drops: int = 0
    rollouts_per_min_1m: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.opened_at, field_name="opened_at")
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.closed_at is not None:
            require_utc_iso_z(self.closed_at, field_name="closed_at")
        rate = float(self.rollouts_per_min_1m)
        if rate < 0.0:
            raise ValueError(f"rollouts_per_min_1m must be non-negative, got {self.rollouts_per_min_1m!r}")
        object.__setattr__(self, "rollouts_per_min_1m", rate)


# ---------------------------------------------------------------------------
# 9. Live rolling series & cross-epoch evaluation history (72h capped)
# ---------------------------------------------------------------------------
LIVE_WINDOW_SECONDS = 72 * 3600
LIVE_SERIES_BUCKET_SECONDS = 60
LIVE_SERIES_MAX_POINTS = LIVE_WINDOW_SECONDS // LIVE_SERIES_BUCKET_SECONDS  # 4320
VALID_LIVE_EVAL_STATUSES = frozenset({"running", "finished", "won", "failed"})


@dataclasses.dataclass(frozen=True)
class LiveSeriesPoint:
    ts: str
    rollouts_per_min: float
    queued_hotkeys: int
    running_seats: int

    def __post_init__(self) -> None:
        require_utc_iso_z(self.ts, field_name="ts")
        rate = float(self.rollouts_per_min)
        if rate < 0.0:
            raise ValueError(f"rollouts_per_min must be non-negative, got {self.rollouts_per_min!r}")
        object.__setattr__(self, "rollouts_per_min", rate)


@dataclasses.dataclass(frozen=True)
class LiveSeriesFeed(_FeedMixin):
    points: list[LiveSeriesPoint] = dataclasses.field(default_factory=list)
    bucket_seconds: int = LIVE_SERIES_BUCKET_SECONDS
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")
        if self.bucket_seconds <= 0:
            raise ValueError(f"bucket_seconds must be positive, got {self.bucket_seconds!r}")


@dataclasses.dataclass(frozen=True)
class LiveKingChange:
    ts: str
    hotkey: str
    score: float
    epoch: str

    def __post_init__(self) -> None:
        require_utc_iso_z(self.ts, field_name="ts")
        object.__setattr__(self, "score", float(self.score))


@dataclasses.dataclass(frozen=True)
class LiveEvaluationEntry:
    epoch: str
    hotkey: str
    status: str  # "running" | "finished" | "won" | "failed"
    started_at: str
    uid: int | None = None
    finished_at: str | None = None
    score: float | None = None
    families: dict[str, float] | None = None
    rollouts: int | None = None

    def __post_init__(self) -> None:
        require_utc_iso_z(self.started_at, field_name="started_at")
        if self.finished_at is not None:
            require_utc_iso_z(self.finished_at, field_name="finished_at")
        if self.status not in VALID_LIVE_EVAL_STATUSES:
            raise ValueError(
                f"invalid live evaluation status {self.status!r}; expected one of {sorted(VALID_LIVE_EVAL_STATUSES)}"
            )


@dataclasses.dataclass(frozen=True)
class LiveHistoryFeed(_FeedMixin):
    king: list[LiveKingChange] = dataclasses.field(default_factory=list)
    evaluations: list[LiveEvaluationEntry] = dataclasses.field(default_factory=list)
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


@dataclasses.dataclass(frozen=True)
class NetworkStatusFeed(_FeedMixin):
    epoch_id: str | None
    epoch_phase: str
    current_king_id: str | None
    current_king_hotkey: str | None
    current_king_uid: int | None
    current_king_emission_epochs_remaining: int = 0
    crown_history: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    judge_health: JudgeCircuitBreakerHealth = dataclasses.field(default_factory=JudgeCircuitBreakerHealth)
    infra_error_drop_counts: dict[str, int] = dataclasses.field(default_factory=dict)
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


@dataclasses.dataclass(frozen=True)
class ExplorerIndexFeed(_FeedMixin):
    public_base_url: str
    feeds: dict[str, dict[str, Any]]
    network_version: str = NETWORK_VERSION
    updated_at: str = dataclasses.field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_utc_iso_z(self.updated_at, field_name="updated_at")


def build_explorer_index(
    *,
    public_base_url: str = DEFAULT_PUBLIC_BASE_URL,
    updated_at: str | None = None,
) -> ExplorerIndexFeed:
    """Build the root explorer ``index.json`` directly from ``layout.TELEMETRY_ENDPOINTS``."""
    base = public_base_url.rstrip("/")
    feeds: dict[str, dict[str, Any]] = {}
    for spec in TELEMETRY_ENDPOINTS:
        feeds[spec.name] = {
            "key": spec.key_template,
            "url": spec.public_url(base),
            "format": spec.format,
            "content_type": spec.content_type,
            "cache_control": spec.cache_control,
            "cadence": spec.cadence,
            "immutable": spec.immutable,
            "description": spec.description,
        }
    return ExplorerIndexFeed(
        public_base_url=base,
        feeds=feeds,
        updated_at=updated_at or utc_now_iso(),
    )
