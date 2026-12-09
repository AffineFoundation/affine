"""Opt-in shared king samples and a reproducible pooled paired test.

Rows contain only task ids and measurements, never prompts or answers. The
trusted host admits matching merged bf16 weights and environment identities;
a pod's claims are never signed or treated as credentials.

Estimator: for each scored task, ``d = mean(challenger) - weighted king mean``.
King weights are bias-correction weights (ordinary samples have weight one).
The default cluster SE treats a task as a cluster, exactly as prod's paired
estimator does: ``sum((d-delta)**2)/(n*(n-1))``. It includes both task-level
heterogeneity and rollout noise, including task difficulty shared by every
king sample. The opt-in Bernoulli diagnostic instead uses Jeffreys shrinkage,
``p=(successes+0.5)/(n+1)``, for each side and sums within-task variances.
Neither estimator changes prod's estimator or prod preset.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import threading
from statistics import NormalDist
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..canonical import Record, canonical_json, digest, is_sha256, sha256_hex
from ..errors import ConfigError
from .. import judging
from ..types import Draw, Params

POOL_SCHEMA = "sn120-liquid-king-pool-row-v1"
SNAPSHOT_SCHEMA = "sn120-liquid-king-pool-snapshot-v1"
SCHEDULE_MODES = ("none", "secret")


def schedule_seed(head_hash: str, *, mode: str = "none", salt: str = "") -> str:
    if mode not in SCHEDULE_MODES or not is_sha256(head_hash) or (mode == "secret") != bool(salt):
        raise ConfigError("liquid schedule needs a head hash and the selected salt mode")
    suffix = f"|{salt}" if mode == "secret" else ""
    return sha256_hex(f"liquid-sched|{head_hash}{suffix}".encode())


def shared_schedule(task_ids: Sequence[str], head_hash: str, *, mode: str = "none", salt: str = "") -> tuple[str, ...]:
    if len(set(task_ids)) != len(task_ids):
        raise ConfigError("liquid shared schedule needs unique task ids")
    order = list(task_ids)
    random.Random(int(schedule_seed(head_hash, mode=mode, salt=salt), 16)).shuffle(order)
    return tuple(order)


def reorder_draw(draw: Draw, order: Sequence[str]) -> Draw:
    positions = {task: index for index, task in enumerate(draw.task_ids)}
    if len(order) != len(positions) or set(order) != set(positions):
        raise ConfigError("liquid task schedule is not a permutation of the pinned draw")
    anchor = set(draw.anchor_ids)
    return dataclasses.replace(draw, task_ids=tuple(order), weights=tuple(draw.weights[positions[t]] for t in order),
                               anchor_ids=tuple(t for t in order if t in anchor),
                               anchor_p=tuple(draw.anchor_p[draw.anchor_ids.index(t)] for t in order if t in anchor))


def sampling_params_digest(params: Params) -> str:
    return digest({name: getattr(params, field) for name, field in (
        ("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
        ("max_output_tokens", "max_output_tokens"), ("kv_cache_dtype", "kv_cache_dtype"),
        ("max_context", "max_context_tokens"))})


@dataclasses.dataclass(frozen=True)
class PoolSample(Record):
    task_id: str
    sample_idx: int
    reward: float
    token_count: int
    capped: bool
    head_hash: str
    sampling_params_digest: str
    vllm_version: str
    image_digest: str
    pod_id: str
    runner_id: str
    weights_sha256: str
    serve_mode: str = "merged"
    source: str = "local"
    gpu_name: str = ""
    weight: float = 1.0
    bias_correction: float = 0.0
    schema: str = POOL_SCHEMA

    def __post_init__(self):
        if self.schema != POOL_SCHEMA or not self.task_id or self.sample_idx < 0 or self.token_count < 0:
            raise ConfigError("invalid liquid king pool row identity")
        if not all(is_sha256(value) for value in (self.head_hash, self.sampling_params_digest, self.weights_sha256)):
            raise ConfigError("liquid king pool row needs exact content hashes")
        if not self.vllm_version or not self.image_digest or not self.pod_id or not self.runner_id:
            raise ConfigError("liquid king pool row needs server and runner identities")
        if self.serve_mode not in ("merged", "lora") or self.source not in ("local", "crown", "confirmation"):
            raise ConfigError("invalid liquid king pool source or serve mode")
        if not 0 <= self.reward <= 1 or self.weight <= 0 or self.bias_correction < 0:
            raise ConfigError("invalid liquid king pool measurement")
        if not all(math.isfinite(value) for value in (self.reward, self.weight, self.bias_correction)):
            raise ConfigError("liquid king pool measurements must be finite")


@dataclasses.dataclass(frozen=True)
class PoolSnapshot(Record):
    head_hash: str
    rows: tuple[PoolSample, ...]
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    excluded_pods: tuple[str, ...] = ()
    schema: str = SNAPSHOT_SCHEMA

    def __post_init__(self):
        if self.schema != SNAPSHOT_SCHEMA or not is_sha256(self.head_hash) or any(row.head_hash != self.head_hash for row in self.rows):
            raise ConfigError("liquid king pool snapshot mixes heads or has an invalid schema")


@dataclasses.dataclass(frozen=True)
class PoolIdentity:
    head_hash: str
    sampling_params_digest: str
    vllm_version: str
    image_digest: str
    weights_sha256: str

    @classmethod
    def for_job(cls, job, *, image_digest: str, vllm_version: str) -> "PoolIdentity":
        from .runner import contract_for
        contract = contract_for(job)
        return cls(contract.head.version_id, sampling_params_digest(contract.params), vllm_version,
                   image_digest, contract.head.base_hash)


def eligibility_reason(row: PoolSample, identity: PoolIdentity) -> str:
    # A king_pool shard also holds challengers' merged-weight rows. The head's
    # king weights identity is an explicit admission condition at every merge.
    if row.weights_sha256 != identity.weights_sha256:
        return "weights_sha256"
    for field in ("head_hash", "sampling_params_digest", "vllm_version", "image_digest"):
        if getattr(row, field) != getattr(identity, field):
            return field
    if row.serve_mode != "merged":
        return "lora"
    if not is_sha256(row.weights_sha256):
        return "weights_sha256"
    return ""


def eligible_rows(rows: Iterable[PoolSample], identity: PoolIdentity) -> tuple[PoolSample, ...]:
    return tuple(row for row in rows if not eligibility_reason(row, identity))


def covered_tasks(rows: Iterable[PoolSample], *, target: int = 8, min_pods: int = 2) -> set[str]:
    """Globally distinct king measurements from enough independent pods."""
    if target < 1 or min_pods < 1:
        raise ConfigError("pooled king coverage needs positive row and pod targets")
    grouped: dict[str, dict[int, set[str]]] = {}
    for row in rows:
        grouped.setdefault(row.task_id, {}).setdefault(row.sample_idx, set()).add(row.pod_id)
    return {task for task, values in grouped.items()
            if len(values) >= target and len({pod for pods in values.values() for pod in pods}) >= min_pods}


def row_key(row: PoolSample) -> tuple[str, ...]:
    return row.pod_id, row.runner_id, row.task_id, str(row.sample_idx), row.source


def dedupe_samples(rows: Iterable[PoolSample]) -> tuple[PoolSample, ...]:
    """Keep one canonical measurement for each global (task, sample) seed.

    Conflicting claims at one seed never create additional statistical
    precision. Source rank and canonical row bytes make the winner independent
    of file traversal or input order.
    """
    unique: dict[tuple[str, int], tuple[tuple[int, bytes], PoolSample]] = {}
    for row in rows:
        key = row.task_id, row.sample_idx
        candidate = (("confirmation", "crown", "local").index(row.source), canonical_json(row.to_dict()))
        previous = unique.get(key)
        if previous is None or candidate < previous[0]:
            unique[key] = candidate, row
    return tuple(unique[key][1] for key in sorted(unique))


def merge_jsonl(paths: Iterable[Path], identity: PoolIdentity, *, excluded_pods: Iterable[str] = ()) -> tuple[PoolSample, ...]:
    """Keep one deterministic measurement for each global (task, sample) seed."""
    excluded, unique = set(excluded_pods), {}
    rejected: dict[str, int] = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = PoolSample.from_json(line)
            except Exception:
                rejected["malformed"] = rejected.get("malformed", 0) + 1
                continue
            reason = eligibility_reason(row, identity) or ("excluded_pod" if row.pod_id in excluded else "")
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            key = row_key(row)
            if key in unique and unique[key] != row:
                rejected["conflicting_duplicate"] = rejected.get("conflicting_duplicate", 0) + 1
                continue
            unique[key] = row
    return dedupe_samples(unique.values())


def append_rows(directory: Path, head_hash: str, runner_id: str, rows: Sequence[PoolSample]) -> Path:
    if not is_sha256(head_hash) or not runner_id or "/" in runner_id or any(row.head_hash != head_hash or row.runner_id != runner_id for row in rows):
        raise ConfigError("invalid liquid append-only king pool destination")
    directory = directory / "king_pool" / head_hash
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{runner_id}.jsonl"
    with path.open("a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row.to_dict(), sort_keys=True, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())
    return path


def _task_rates(rows: Sequence[PoolSample], *, corrected: bool = False) -> dict[str, tuple[float, float, float]]:
    grouped: dict[str, list[PoolSample]] = {}
    for row in rows:
        grouped.setdefault(row.task_id, []).append(row)
    result = {}
    for task, values in grouped.items():
        total = math.fsum(row.weight for row in values)
        mean = math.fsum(row.weight * (row.reward - row.bias_correction if corrected else row.reward) for row in values) / total
        effective = total * total / math.fsum(row.weight * row.weight for row in values)
        result[task] = mean, total, effective
    return result


def outlier_pods(rows: Sequence[PoolSample], *, sigma: float = 3.0) -> dict[str, dict[str, Any]]:
    """Leave-one-pod-out paired means; need two other pods and two overlaps."""
    if not sigma > 0:
        raise ConfigError("king pool outlier sigma must be positive")
    pods = sorted({row.pod_id for row in rows})
    flagged = {}
    for pod in pods:
        own = [row for row in rows if row.pod_id == pod]
        peers = [row for row in rows if row.pod_id != pod]
        other = _task_rates(peers)
        pairs = [(task, row.reward - other[task][0]) for task, row in ((row.task_id, row) for row in own) if task in other]
        # One mean per task prevents a prolific pod dominating its own check.
        grouped: dict[str, list[float]] = {}
        for task, difference in pairs:
            grouped.setdefault(task, []).append(difference)
        differences = [math.fsum(values) / len(values) for _, values in sorted(grouped.items())]
        if len(differences) < 2:
            continue
        mean = math.fsum(differences) / len(differences)
        se = math.sqrt(math.fsum((value - mean) ** 2 for value in differences) / (len(differences) * (len(differences) - 1)))
        if (se > 0 and abs(mean) > sigma * se) or (se == 0 and abs(mean) > 0):
            flagged[pod] = {"difference": mean, "se": se, "n_overlap_tasks": len(differences), "sigma": sigma}
    return flagged


def write_snapshot(snapshot: PoolSnapshot, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = snapshot.to_json() + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)
    path.with_suffix(path.suffix + ".sha256").write_text(sha256_hex(raw) + "\n", encoding="ascii")
    return sha256_hex(raw)


def read_snapshot(path: Path, expected_sha256: str = "") -> PoolSnapshot:
    raw = path.read_bytes()
    if expected_sha256 and sha256_hex(raw) != expected_sha256:
        raise ConfigError("king pool snapshot sha256 differs from its dispatch")
    snapshot = PoolSnapshot.from_json(raw)
    if expected_sha256 and path.with_suffix(path.suffix + ".sha256").exists() and path.with_suffix(path.suffix + ".sha256").read_text().strip() != expected_sha256:
        raise ConfigError("king pool snapshot sidecar differs from its dispatch")
    return snapshot


@dataclasses.dataclass(frozen=True)
class PoolScore:
    delta: float
    se: float
    z: float
    n: int
    n_king: tuple[int, ...]
    effective_n_king: tuple[float, ...]
    cluster_se: float
    cluster_z: float
    crowned: bool
    cluster_crowned: bool


def pooled_score(challenger: Sequence[float], king: Sequence[PoolSample], *, z_crown: float = 1.5,
                 estimator: str = "bernoulli") -> PoolScore:
    """Compatibility wrapper for already task-ordered synthetic rows."""
    tasks = tuple(dict.fromkeys(row.task_id for row in king))
    return pooled_score_tasks(tasks, challenger, king, z_crown=z_crown, estimator=estimator)


def pooled_score_tasks(task_ids: Sequence[str], challenger: Sequence[float], king: Sequence[PoolSample], *,
                       z_crown: float = 1.5, estimator: str = "cluster", challenger_samples: int = 1,
                       task_weights: Sequence[float] | None = None) -> PoolScore:
    if (not task_ids or len(task_ids) != len(challenger) or len(set(task_ids)) != len(task_ids)
            or any(not 0 <= x <= 1 for x in challenger) or challenger_samples < 1):
        raise ConfigError("pooled scoring needs one bounded challenger mean per unique scheduled task")
    if estimator not in ("bernoulli", "cluster"):
        raise ConfigError("unknown pooled king estimator")
    if task_weights is not None and (len(task_weights) != len(task_ids)
                                     or any(not math.isfinite(w) or w < 0 for w in task_weights)
                                     or not math.fsum(task_weights) > 0):
        raise ConfigError("pooled task weights must match the schedule and have positive mass")
    weights = tuple(task_weights or (1.0,) * len(task_ids))
    by_task: dict[str, list[PoolSample]] = {}
    for row in dedupe_samples(king):
        by_task.setdefault(row.task_id, []).append(row)
    differences, variances, counts, effective, sampled_weights = [], [], [], [], []
    for index, task in enumerate(task_ids):
        rows = by_task.get(task, [])
        if not rows:
            continue  # only tasks with an eligible king can enter the paired test
        total = math.fsum(row.weight for row in rows)
        successes = math.fsum(row.weight * row.reward for row in rows)
        king_mean = math.fsum(row.weight * (row.reward - row.bias_correction) for row in rows) / total
        mean_k = (successes + 0.5) / (total + 1.0)
        # Binary king rewards use their effective count; fractional weighted
        # aggregates retain a conservative bounded-Bernoulli approximation.
        var_k = mean_k * (1 - mean_k) * math.fsum(row.weight * row.weight for row in rows) / (total * total)
        p_c = (challenger[index] * challenger_samples + 0.5) / (challenger_samples + 1.0)
        differences.append(challenger[index] - king_mean)
        variances.append(p_c * (1 - p_c) / challenger_samples + var_k)
        counts.append(len(rows))
        effective.append(total * total / math.fsum(row.weight * row.weight for row in rows))
        sampled_weights.append(weights[index])
    n = len(differences)
    if not n:
        return PoolScore(0, 0, 0, 0, (), (), 0, 0, False, False)
    delta, cluster_se = judging.estimate(sampled_weights, differences)
    total_weight = math.fsum(sampled_weights)
    # This model-based diagnostic is not prod's weighted design estimator;
    # rescale per-task variance so equal weights recover the unweighted form.
    se = math.sqrt(math.fsum(w * w * var for w, var in zip(sampled_weights, variances)) / (total_weight * total_weight))
    selected = cluster_se if estimator == "cluster" else se
    z = delta / selected if selected > 0 else 0.0
    cluster_z = delta / cluster_se if cluster_se > 0 else 0.0
    return PoolScore(delta, se, z, n, tuple(counts), tuple(effective), cluster_se, cluster_z,
                     z > z_crown, cluster_z > z_crown)


def simulate_realistic_pool(*, trials: int = 2000, seed: int = 1200671,
                            n_tasks: int = 2000) -> dict[str, Any]:
    """CPU synthetic comparison using prod's exact early-drop equations.

    Earlier looks can only drop. The final test uses the same paired task-
    cluster SE for every arm; task difficulty is shared by all king samples,
    so an iid within-task Bernoulli SE would understate the null variance.
    No crown is possible before the final look. Each arm has its own fixed
    seed; these are synthetic draws, not measured production evidence.
    """
    if trials < 1 or n_tasks < 4 or n_tasks % 4:
        raise ConfigError("realistic simulation needs positive trials and a task count divisible by four")
    try:
        import numpy as np
    except ImportError as exc:
        raise ConfigError("the optional realistic simulation requires numpy") from exc
    looks = (n_tasks // 4, n_tasks // 2, n_tasks)
    margins = [NormalDist().inv_cdf(1 - (judging.spent_alpha(share, 0.05) -
                                         judging.spent_alpha(previous, 0.05)))
               for previous, share in zip((0.0, 0.25), (0.25, 0.5))]
    result = {}
    for effect in (0.0, 0.02):
        for arm, (runners, king_samples) in enumerate(((1, 2), (1, 1), (10, 1), (10, 2))):
            rng = np.random.default_rng(seed + arm)
            crowns, total_tasks, drops = 0, 0, [0, 0]
            for start in range(0, trials, 1000):
                count = min(1000, trials - start)
                difficulty = rng.beta(1.206, 0.594, (count, n_tasks))
                challenger = rng.binomial(2, np.minimum(1.0, difficulty + effect)) / 2
                king = rng.binomial(runners * king_samples, difficulty) / (runners * king_samples)
                active = np.ones(count, dtype=bool)
                decided = np.full(count, n_tasks)
                crowned = np.zeros(count, dtype=bool)
                for look, n in enumerate(looks):
                    differences = challenger[active, :n] - king[active, :n]
                    delta = differences.sum(axis=1) / n
                    se = np.sqrt(((differences * differences).sum(axis=1) - n * delta * delta) / (n * (n - 1)))
                    z = np.divide(delta, se, out=np.zeros_like(delta), where=se > 0)
                    indices = np.flatnonzero(active)
                    if look < 2:
                        # Prod Params.z_bar=1.0, drop_alpha=.05; final crown=1.5.
                        drop = (z + margins[look]) / math.sqrt(n / n_tasks) <= 1.0
                        decided[indices[drop]] = n
                        active[indices[drop]] = False
                        drops[look] += int(drop.sum())
                    else:
                        crowned[indices] = z > 1.5
                crowns += int(crowned.sum())
                total_tasks += int(decided.sum())
            rate = crowns / trials
            result[f"{'null' if effect == 0 else 'delta_0.02'}_pool_{runners}x{king_samples}"] = {
                "runners": runners, "king_samples_per_runner": king_samples, "effect": effect,
                "crown_probability": rate, "crown_probability_mc_se": math.sqrt(rate * (1 - rate) / trials),
                "mean_tasks_to_decision": total_tasks / trials, "early_drop_counts": drops,
                "trials": trials, "seed": seed + arm, "n_tasks": n_tasks}
    return {"p_mean": 0.67, "beta_concentration": 1.8, "chunk_tasks": n_tasks // 4,
            "looks": list(looks), "z_crown": 1.5, "z_bar_drop": 1.0, "drop_alpha": 0.05,
            "estimator": "paired_task_cluster", "crown_looks": ["final_only"],
            "normal_final_null": NormalDist().cdf(-1.5), "arms": result}


def crown_seed(crown: Sequence[PoolSample], confirmation: Sequence[PoolSample], identity: PoolIdentity, *,
               weight_cap: float = 0.5) -> tuple[tuple[PoolSample, ...], dict[str, Any]]:
    """Admit matching confirmation rows, then bias-correct selected crown rows.

    ``b`` is the paired crown-minus-confirmation mean over common tasks. Its
    positive James-Stein-style shrinkage is ``b*b^2/(b^2+se_b^2)``. Crown rows
    are downweighted by ``min(1,n_confirm_tasks/n_crown_tasks,weight_cap)``.
    With no confirmation data every crown row is held, never admitted.
    """
    if not 0 < weight_cap <= 1:
        raise ConfigError("crown pool weight cap must be in (0,1]")
    crown = eligible_rows(crown, identity)
    confirmation = eligible_rows(confirmation, identity)
    c, f = _task_rates(crown), _task_rates(confirmation)
    common = sorted(c.keys() & f.keys())
    held = not confirmation
    differences = [c[t][0] - f[t][0] for t in common]
    b = math.fsum(differences) / len(differences) if differences else 0.0
    se_b = math.sqrt(math.fsum((value - b) ** 2 for value in differences) / (len(differences) * (len(differences) - 1))) if len(differences) > 1 else 0.0
    b_hat = max(0.0, b * b * b / (b * b + se_b * se_b)) if b > 0 else 0.0
    weight = min(1.0, len(f) / len(c), weight_cap) if c else 0.0
    corrected = tuple(dataclasses.replace(row, weight=weight, bias_correction=b_hat) for row in crown) if not held and common and weight else ()
    metadata = {"seed_sources": {"crown": len(crown), "confirmation": len(confirmation)},
                "b": b, "se_b": se_b, "b_hat": b_hat, "lambda": weight if corrected else 0.0,
                "admitted": {"crown": len(corrected), "confirmation": len(confirmation)},
                "rejected": {"crown_held_until_confirmation": len(crown) if held or not common else 0}}
    return (*confirmation, *corrected), metadata


class TrustedKingPool:
    """Orchestrator-only mutable store. Published snapshots are immutable."""
    def __init__(self, root: Path, identity: PoolIdentity, *, outlier_sigma: float = 3.0):
        self.root, self.identity, self.outlier_sigma = Path(root), identity, outlier_sigma
        self.directory = self.root / "king_pool" / identity.head_hash
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.excluded: dict[str, dict[str, Any]] = {}
        self.seed_metadata: dict[str, Any] = {}

    def seed(self, crown: Sequence[PoolSample], confirmation: Sequence[PoolSample]) -> None:
        with self.lock:
            admitted, metadata = crown_seed(crown, confirmation, self.identity)
            self.seed_metadata = metadata
            path = self.directory / "trusted-seed.jsonl"
            temporary = path.with_suffix(".tmp")
            temporary.write_text("".join(json.dumps(row.to_dict(), sort_keys=True, allow_nan=False) + "\n" for row in admitted), encoding="utf-8")
            temporary.replace(path)

    def publish(self, rows: Sequence[PoolSample], *, pod_id: str, runner_id: str) -> tuple[PoolSnapshot, str]:
        with self.lock:
            path = self.directory / f"{pod_id}-{runner_id}.jsonl"
            with path.open("a", encoding="utf-8") as out:
                for row in rows:
                    if row.pod_id != pod_id or row.runner_id != runner_id:
                        raise ConfigError("pool channel pod/runner identity differs from its row")
                    out.write(json.dumps(row.to_dict(), sort_keys=True, allow_nan=False) + "\n")
            all_rows = merge_jsonl(self.directory.glob("*.jsonl"), self.identity)
            # Evaluate each leave-one-out hypothesis with every other pod as
            # reference. Greedily removing a flagged pod while it is itself a
            # reference can quarantine the honest majority instead.
            # Exclude only the largest disagreements which are significant
            # against every other pod's mean, not against an aggregate that
            # may contain the contaminating pod itself.
            per_pod = {pod: [row for row in all_rows if row.pod_id == pod]
                       for pod in sorted({row.pod_id for row in all_rows})}
            hypotheses = []
            for pod, own in per_pod.items():
                if len(per_pod) < 3:
                    continue  # one peer cannot distinguish an honest pod from its accuser
                own_tasks = {row.task_id for row in own}
                own_mean = _task_rates(own)
                differences = [own_mean[task][0] - _task_rates([row for row in peers if row.task_id == task])[task][0]
                               for other, peers in per_pod.items() if other != pod
                               for task in sorted(own_tasks & {row.task_id for row in peers})]
                if len(differences) < 2:
                    continue
                difference = math.fsum(differences) / len(differences)
                se = math.sqrt(math.fsum((value - difference) ** 2 for value in differences) /
                               (len(differences) * (len(differences) - 1)))
                if abs(difference) > self.outlier_sigma * se:
                    hypotheses.append((abs(difference) / max(se, 1e-15), pod, difference, se, len(differences)))
            if hypotheses:
                _, pod, difference, se, overlap = max(hypotheses)
                self.excluded = {pod: {"difference": difference, "se": se,
                                       "n_overlap_tasks": overlap, "sigma": self.outlier_sigma}}
            else:
                self.excluded = {}
            candidates = merge_jsonl(self.directory.glob("*.jsonl"), self.identity, excluded_pods=self.excluded)
            reasons = ("head_hash", "sampling_params_digest", "vllm_version", "image_digest", "weights_sha256", "lora", "excluded_pod")
            rejected = {reason: 0 for reason in reasons}
            for path in self.directory.glob("*.jsonl"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = PoolSample.from_json(line)
                    except Exception:
                        rejected["malformed"] = rejected.get("malformed", 0) + 1
                        continue
                    reason = eligibility_reason(row, self.identity) or ("excluded_pod" if row.pod_id in self.excluded else "")
                    if reason:
                        rejected[reason] = rejected.get(reason, 0) + 1
            metadata = {**self.seed_metadata, "excluded_pod_details": self.excluded,
                        "rejected_by_reason": rejected, "admitted_rows": len(candidates),
                        "pool_identity": dataclasses.asdict(self.identity)}
            snapshot = PoolSnapshot(self.identity.head_hash, candidates, metadata, tuple(sorted(self.excluded)))
            digest_value = write_snapshot(snapshot, self.directory / "snapshot.json")
            return snapshot, digest_value
