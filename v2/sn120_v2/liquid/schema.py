"""Strict job and digest-only result records shared by pod and control host."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Mapping

from ..canonical import Record, is_sha256
from ..errors import ConfigError
from .decide import DecisionSettings

KING_MODES = ("own", "own1", "pooled", "box", "bank", "kingbox")
SERVE_MODES = ("merged", "lora")


@dataclasses.dataclass(frozen=True)
class VGpuLayout(Record):
    slots: int = 2
    train_slot: int = 0
    king_slot: int = 1
    # Own-king seats give the longer challenger stream the larger share.
    # Network pooled jobs replace this layout with their dedicated placement.
    shares: tuple[float, ...] = (0.55, 0.35)
    device: int = 0
    free_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if self.slots not in (1, 2) or len(self.shares) != self.slots:
            raise ConfigError("liquid vGPU needs one or two slots and one memory share per slot")
        if self.slots == 2 and (self.train_slot, self.king_slot) != (0, 1):
            raise ConfigError("two liquid slots must be train_slot=0 and king_slot=1")
        if self.slots == 1 and (self.train_slot, self.king_slot) != (0, 0):
            raise ConfigError("one liquid slot must be train_slot=king_slot=0")
        if self.device != 0 or any(not 0 < share <= 1 for share in self.shares):
            raise ConfigError("liquid vGPU uses physical device 0 and memory shares in (0,1]")


@dataclasses.dataclass(frozen=True)
class Job(Record):
    contract: dict[str, Any]
    runner_id: str
    hotkey: str
    uid: int
    registration_block: int
    batch_sha256: str
    batch_path: str
    round_seed: str
    block_hash: str
    irt_snapshot: dict[str, Any] | None = None
    irt_snapshot_path: str = ""
    decision: DecisionSettings = dataclasses.field(default_factory=DecisionSettings)
    king_mode: str = "own"
    king_bank_path: str = ""
    vgpu: VGpuLayout = dataclasses.field(default_factory=VGpuLayout)
    serve_mode: str = "merged"
    head_links_path: str = ""
    # Confirmation challenges a private stacked head but samples the confirmed
    # king. An explicit head manifest keeps those identities separate.
    evidence_contract: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Zero means the gate crown bar. Confirmation uses its independent fresh-
    # task bar while retaining the confirmed king's evidence identity.
    confirmation_z_bar: float = 0.0
    task_schedule: tuple[str, ...] = ()
    task_start: int = 0
    task_stop: int = 0  # 0 means the production full draw; 2000..4000 confirms
    schedule_salt_mode: str = "none"
    king_pool_path: str = ""
    king_pool_sha256: str = ""
    pod_id: str = ""
    vllm_version: str = ""
    king_pool_estimator: str = "cluster"
    # Execution-only: merged eligible rows required before a seat skips a task.
    king_pool_target: int = 8
    king_pool_min_pods: int = 2
    # Public smoke retries reuse a batch and need distinct coordinator seats.
    job_index: int = 0
    # Empty except for the explicitly opt-in public-batch smoke command.
    smoke_overrides: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Optional single-worker affinity for the eight-seat public smoke.
    worker_affinity: str = ""
    # Journal-derived execution capability. A timed-out one-GPU attempt must
    # never be charged or retried in the same one-GPU process.
    training_gpus: int = 1
    # Coordinator-assigned execution role. Challenger seats consume pooled
    # evidence; only dedicated king jobs produce it.
    execution_role: str = "gate"
    king_task_ids: tuple[str, ...] = ()
    king_samples_per_task: int = 8
    # Coordinator-reserved global king seed range [start, start + K). Local
    # result bookkeeping still uses 0..K-1 for this seat's own paired record.
    king_sample_start: int = 0
    king_execution_lease_s: int = 3600
    king_max_depth: int = 32
    # Hand-run confirmations may retain their exact adapter even without a win.
    keep_lora: bool = False

    def __post_init__(self) -> None:
        if self.execution_role not in ("gate", "challenger", "king"):
            raise ConfigError("unknown liquid execution role")
        if self.execution_role == "king":
            if (self.king_mode not in ("own", "box") or self.decision.preset != "pooled"
                    or self.vgpu != VGpuLayout(slots=1, king_slot=0, shares=(0.90,))
                    or not self.king_task_ids or len(set(self.king_task_ids)) != len(self.king_task_ids)):
                raise ConfigError("a dedicated king job needs one full engine and a unique assigned task prefix")
        elif self.execution_role == "challenger" and (
                self.king_mode not in ("pooled", "box", "kingbox")
                or self.vgpu != VGpuLayout(slots=1, king_slot=0, shares=(0.90,))):
            raise ConfigError("a network challenger needs one full engine and pooled king evidence")
        elif self.king_task_ids:
            raise ConfigError("only a dedicated king job has an assigned king prefix")
        if type(self.keep_lora) is not bool:
            raise ConfigError("liquid keep_lora must be an explicit boolean")
        if self.king_max_depth < self.king_samples_per_task:
            raise ConfigError("king deepening must include the initial coverage target")
        if self.king_samples_per_task != 8 or (self.execution_role != "king" and self.king_samples_per_task != self.king_pool_target):
            raise ConfigError("network king sampling must provide the complete eight-row coverage target")
        if self.king_sample_start < 0:
            raise ConfigError("king sample allocation must be nonnegative")
        if self.training_gpus not in (1, 2):
            raise ConfigError("liquid training capacity is one GPU or the two-GPU whole-node retry")
        if self.smoke_overrides:
            if set(self.smoke_overrides) - {"n_tasks", "train_time_budget_s", "train_steps"}:
                raise ConfigError("unknown liquid smoke override")
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                   for value in self.smoke_overrides.values()):
                raise ConfigError("liquid smoke overrides must be positive integers")
            if self.decision.preset != "pooled" or self.serve_mode != "merged":
                raise ConfigError("smoke overrides are confined to pooled merged serving")
        if self.job_index < 0:
            raise ConfigError("liquid job index must be nonnegative")
        if self.task_start < 0 or self.task_stop < 0 or (self.task_stop == 0 and self.task_start != 0) or (self.task_stop and self.task_start >= self.task_stop):
            raise ConfigError("liquid job task range is invalid")
        if not self.runner_id or not self.hotkey or not self.round_seed or not self.batch_path:
            raise ConfigError("liquid job needs runner_id, hotkey, round_seed and batch_path")
        if self.uid < 0 or self.registration_block < 0 or not is_sha256(self.batch_sha256) or not is_sha256(self.block_hash):
            raise ConfigError("liquid job identity, registration or sha256 is invalid")
        if (self.irt_snapshot is not None) == bool(self.irt_snapshot_path):
            raise ConfigError("liquid job needs exactly one inline IRT snapshot or snapshot path")
        if self.king_mode not in KING_MODES or self.serve_mode not in SERVE_MODES:
            raise ConfigError("unknown liquid king or serve mode")
        if (self.king_mode in ("bank", "kingbox")) != bool(self.king_bank_path):
            raise ConfigError("bank king mode needs a bank file; other modes must not have one")
        if self.decision.preset == "pooled":
            if self.king_pool_target < 1 or self.king_pool_min_pods < (1 if self.king_mode == "kingbox" else 2):
                raise ConfigError("pooled king coverage needs positive rows and at least two pods")
            if not self.task_schedule or self.schedule_salt_mode not in ("none", "secret"):
                raise ConfigError("pooled jobs need a common schedule and salt mode")
            if self.king_mode == "bank" or self.king_pool_estimator not in ("bernoulli", "cluster"):
                raise ConfigError("pooled jobs sample their own king and use a supported estimator")
            if self.execution_role not in ("king", "challenger") and self.king_mode not in ("own", "own1", "pooled", "bank"):
                raise ConfigError("only a dedicated king can execute central box sampling")
            if not self.pod_id or not self.vllm_version or self.vllm_version == "unspecified":
                raise ConfigError("pooled jobs need explicit pod and vLLM version identities")
            if bool(self.king_pool_path) != bool(self.king_pool_sha256):
                raise ConfigError("king pool snapshot path and sha256 must be supplied together")
        elif self.task_schedule or self.king_pool_path or self.king_pool_sha256 or self.pod_id:
            raise ConfigError("king pooling is opt-in through the pooled decision preset")
        if self.serve_mode == "lora" and self.vgpu.slots != 1:
            raise ConfigError("lora serve mode uses one server and one liquid slot")
        if not isinstance(self.contract, dict) or not isinstance(self.contract.get("params"), dict) or not isinstance(self.contract.get("head"), dict):
            raise ConfigError("liquid job contract is not a mining.json document")
        if self.evidence_contract:
            if (not isinstance(self.evidence_contract, dict)
                    or not isinstance(self.evidence_contract.get("params"), dict)
                    or not isinstance(self.evidence_contract.get("head"), dict)):
                raise ConfigError("liquid evidence contract is not a mining.json document")
            if (self.evidence_contract["params"] != self.contract["params"]
                    or self.evidence_contract == self.contract or not self.head_links_path
                    or not self.confirmation_z_bar > 0):
                raise ConfigError("liquid evidence head must be explicit and differ from the staged candidate")
        elif self.head_links_path or self.confirmation_z_bar:
            raise ConfigError("a staged candidate head needs its confirmed evidence head and confirmation bar")

    @property
    def snapshot(self) -> Mapping[str, Any]:
        if self.irt_snapshot is None:
            import json
            self_path = Path(self.irt_snapshot_path)
            data = json.loads(self_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ConfigError("the IRT snapshot is not an object")
            return data
        return self.irt_snapshot


@dataclasses.dataclass(frozen=True)
class ResultRecord(Record):
    LEFT_OUT_AT_DEFAULT = ("lora_kept",)

    schema: str
    runner_id: str
    batch_sha256: str
    hotkey: str
    uid: int
    registration_block: int
    head_version_id: str
    params_hash: str
    round_seed: str
    block_hash: str
    draw_digest: str
    status: str  # win, lost, invalid, infra, no_decision
    reason: str = ""
    z: float = 0.0
    delta: float = 0.0
    se: float = 0.0
    n: int = 0
    pass_rate: float = 0.0
    king_pass_rate: float = 0.0
    stopped_at_look: int | None = None
    stop_reason: str = ""
    kl_gate: dict[str, Any] = dataclasses.field(default_factory=dict)
    cap_hit: dict[str, Any] = dataclasses.field(default_factory=dict)
    lora_hash: str = ""
    # Metadata only: file names, hashes, sizes and production train report.
    # Candidate bytes still travel through authenticated coordinator SSH.
    lora_artifact: dict[str, Any] = dataclasses.field(default_factory=dict)
    train_report: dict[str, Any] = dataclasses.field(default_factory=dict)
    wall_s: float = 0.0
    gpu_hours: float = 0.0
    phase_wall_s: dict[str, float] = dataclasses.field(default_factory=dict)
    smoke_overrides: dict[str, Any] = dataclasses.field(default_factory=dict)
    code_digest: str = ""
    install_digest: str = ""
    # Recorded hardware identity only; never a pool-eligibility input.
    gpu_name: str = ""
    local_param_notes: tuple[dict[str, str], ...] = ()
    king_mode: str = "own"
    serve_mode: str = "merged"
    king_bank_digest: str = ""
    # Included for bank generation; never accepted as evidence by the orchestrator.
    null_outcomes: tuple[str, ...] = ()
    king_pool_sha256: str = ""
    king_pool_n_king: tuple[int, ...] = ()
    # Digest-only progress; no task text, prompts, answers or batch contents.
    challenger_frontier: int = 0
    king_pool_excluded_pods: tuple[str, ...] = ()
    king_pool_metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    king_pool_rerun: bool = False
    king_pool_identity: dict[str, Any] = dataclasses.field(default_factory=dict)
    king_pool_estimator: str = ""
    king_pool_cluster_se: float = 0.0
    king_pool_cluster_z: float = 0.0
    king_pool_bernoulli_se: float = 0.0
    king_pool_bernoulli_z: float = 0.0
    merged_weights_sha256: str = ""
    challenger_outcomes: tuple[str, ...] = ()
    # Digest-only location marker; adapter bytes never enter canonical JSON.
    lora_kept: str = ""

    def __post_init__(self) -> None:
        if self.lora_kept not in ("", "keep/lora"):
            raise ConfigError("liquid retained LoRA marker is invalid")
        if self.schema != "sn120-liquid-result-v1" or self.status not in ("win", "lost", "invalid", "infra", "no_decision"):
            raise ConfigError("not a sn120 liquid result record")
        if self.runner_id == "" or not is_sha256(self.batch_sha256) or not is_sha256(self.block_hash):
            raise ConfigError("liquid result identity is invalid")
        if self.uid < 0 or self.registration_block < 0 or self.n < 0:
            raise ConfigError("liquid result registration and sample count must be nonnegative")
        if self.stopped_at_look is not None and self.stopped_at_look < 0:
            raise ConfigError("liquid stopped look must be nonnegative")
        for value in (self.z, self.delta, self.se, self.pass_rate, self.king_pass_rate, self.wall_s, self.gpu_hours,
                      self.king_pool_cluster_se, self.king_pool_cluster_z,
                      self.king_pool_bernoulli_se, self.king_pool_bernoulli_z):
            if not math.isfinite(value):
                raise ConfigError("liquid result measurements must be finite")


def write_result(record: ResultRecord, path: Path) -> str:
    """Only this canonical JSON and its SHA survive cleanup on the pod."""
    raw = record.to_json()
    path.write_bytes(raw + b"\n")
    path.with_suffix(".sha256").write_text(record.digest() + "\n", encoding="ascii")
    return record.digest()
