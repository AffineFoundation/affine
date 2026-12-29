"""Deterministic round seed derivation, task catalog loading, and paired draw.

Round seed derivation:
    round_seed = sn120_v2.sampling.make_round_seed(round_id, head_version_id, entropy)
    which computes SHA-256 over canonical JSON:
        {"entropy": entropy, "head_version_id": head_version_id, "round_id": round_id}

In production, ``entropy`` is a finalized chain block hash observed strictly
AFTER intake closes, so miners cannot predict the draw before committing.
In shadow replay mode, ``entropy`` defaults to ``f"shadow:{round_id}"`` unless
the operator supplies an explicit block hash via ``--entropy``.

Per-rollout seed:
    rollout_seed(round_seed, task_id, sample_idx)
    = int(sha256(f"{round_seed}|{task_id}|{sample_idx}"), 16) >> (256 - 63)

Every challenger LoRA and the king (``null``) share the exact same task list,
prompt ordering, and rollout seeds so per-task differences are strictly paired.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from ..gpu.batch import chat_messages
from ..sampling import draw_rank, make_round_seed, rollout_seed, uniform_draw


@dataclass(frozen=True)
class TaskItem:
    """One evaluation task (math, swe_patch_v1, or if_verify_v1)."""

    task_id: str
    prompt: str
    reference: str
    raw_task: Any = None  # Underlying catalog/math_pool task object if available
    env_id: str = ""
    task_slice: str = ""

    def resolved_env_id(self) -> str:
        if self.env_id:
            return self.env_id
        if self.raw_task is not None:
            raw_env = getattr(self.raw_task, "env_id", None) or getattr(self.raw_task, "env", None)
            if isinstance(raw_env, str) and raw_env:
                return raw_env
            if isinstance(self.raw_task, dict):
                raw_env = self.raw_task.get("env_id") or self.raw_task.get("env")
                if isinstance(raw_env, str) and raw_env:
                    return raw_env
        slc = self.resolved_slice()
        if slc in ("swe_patch_v1", "if_verify_v1"):
            return slc
        if self.task_id.startswith("swe:"):
            return "swe_patch_v1"
        if self.task_id.startswith(("if:", "if_", "ifv:")):
            return "if_verify_v1"
        return "math_v1"

    def resolved_slice(self) -> str:
        if self.task_slice:
            return self.task_slice
        if self.raw_task is not None:
            s = getattr(self.raw_task, "slice", None) or getattr(self.raw_task, "source", None)
            if isinstance(s, str) and s:
                return s
            if isinstance(self.raw_task, dict):
                s = self.raw_task.get("slice") or self.raw_task.get("source")
                if isinstance(s, str) and s:
                    return s
        return ""

    def messages(self) -> list[dict[str, str]]:
        if self.raw_task is not None and hasattr(self.raw_task, "messages"):
            return list(self.raw_task.messages())
        return chat_messages(self.prompt)


# Non-leaking slice/env priors for predicted output length (tokens).
# Derived strictly from public task source/slice metadata, NEVER from answers.
_SLICE_LENGTH_PRIOR: dict[str, float] = {
    "swe_patch_v1": 28000.0,
    "olympiad": 32000.0,
    "aime": 28000.0,
    "putnam": 35000.0,
    "arxiv": 30000.0,
    "hard": 28000.0,
    "competition": 26000.0,
    "math": 18000.0,
    "if_verify_v1": 6000.0,
    "gsm8k": 4000.0,
}


def predict_task_length_score(
    task: TaskItem,
    history_lengths: Mapping[str, float] | None = None,
) -> float:
    """Predict expected generation length (higher = start earlier) without answer leakage.

    Uses only pre-generation public signals:
    1. Prior-round empirical mean completion tokens for ``task_id`` (if available).
    2. Task ``env_id`` / ``slice`` length prior.
    3. Prompt character length (longer problem statements correlate with longer reasoning).
    """
    if history_lengths is not None and task.task_id in history_lengths:
        return float(history_lengths[task.task_id])

    env = task.resolved_env_id().lower()
    slc = task.resolved_slice().lower()
    prior = _SLICE_LENGTH_PRIOR.get(env, 16000.0)
    for key, val in _SLICE_LENGTH_PRIOR.items():
        if key in slc:
            prior = max(prior, val)
    # Prompt length tie-breaker / modifier (~2 tokens expected output per prompt char, capped).
    prompt_bonus = min(12000.0, len(task.prompt) * 2.0)
    return prior + prompt_bonus


@dataclass(frozen=True)
class RoundDraw:
    """The exact paired task set and seeds for one synchronous round."""

    round_id: str
    head_version_id: str
    entropy: str
    round_seed: str
    snapshot_id: str
    tasks: tuple[TaskItem, ...]
    samples_per_task: int = 1
    composition: dict[str, Any] | None = None

    def seed_for(self, task_idx: int, sample_idx: int) -> int:
        return rollout_seed(self.round_seed, self.tasks[task_idx].task_id, sample_idx)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(t.task_id for t in self.tasks)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "round_id": self.round_id,
            "head_version_id": self.head_version_id,
            "entropy": self.entropy,
            "round_seed": self.round_seed,
            "snapshot_id": self.snapshot_id,
            "n_tasks": len(self.tasks),
            "samples_per_task": self.samples_per_task,
            "task_ids": list(self.task_ids),
        }
        if self.composition is not None:
            out["composition"] = dict(self.composition)
        return out


class TaskCatalog(Protocol):
    def task_ids(self) -> Sequence[str]: ...
    def get_task(self, task_id: str) -> TaskItem: ...
    def snapshot_id(self) -> str: ...


class SyntheticCatalog:
    """Lightweight deterministic catalog for CPU unit tests and dry runs."""

    def __init__(self, n_tasks: int = 200) -> None:
        self._tasks: dict[str, TaskItem] = {}
        for i in range(n_tasks):
            tid = f"syn_{i:05d}"
            self._tasks[tid] = TaskItem(
                task_id=tid,
                prompt=f"Compute {i} + {i + 1}. Put your final answer in \\boxed{{}}.",
                reference=str(2 * i + 1),
            )
        self._ids = tuple(sorted(self._tasks))

    def task_ids(self) -> Sequence[str]:
        return self._ids

    def get_task(self, task_id: str) -> TaskItem:
        return self._tasks[task_id]

    def snapshot_id(self) -> str:
        return f"synthetic-{len(self._ids)}"


class JsonlCatalog:
    """Load tasks from a local JSONL file (id/task_id, prompt/question, answer/reference)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._tasks: dict[str, TaskItem] = {}
        with path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                tid = str(obj.get("task_id") or obj.get("id") or f"row_{idx:06d}")
                prompt = str(obj.get("prompt") or obj.get("question") or obj.get("problem") or "")
                ref = str(obj.get("reference") or obj.get("answer") or obj.get("solution") or "")
                self._tasks[tid] = TaskItem(task_id=tid, prompt=prompt, reference=ref)
        self._ids = tuple(sorted(self._tasks))

    def task_ids(self) -> Sequence[str]:
        return self._ids

    def get_task(self, task_id: str) -> TaskItem:
        return self._tasks[task_id]

    def snapshot_id(self) -> str:
        return f"jsonl-{self._path.name}-{len(self._ids)}"


class LiveCatalogAdapter:
    """Adapter around the live pod's ``sn120_v2.catalog_view.LiveCatalog``.

    Calls ``LiveCatalog(reserve_dir, allow_retired=True)`` directly like ``gpu_worker``
    and reads its ``task_ids`` and ``sha256`` properties. Never silently falls back
    to a different task pool. Withdrawn (quality-rejected) task ids listed in the
    reserve's ``withdrawn.jsonl`` are excluded from the drawable ``task_ids``.
    """

    def __init__(
        self,
        reserve_dir: Path | None = None,
        *,
        allow_retired: bool = True,
        catalog_cls: Any = None,
    ) -> None:
        self._reserve_dir = reserve_dir
        self._allow_retired = allow_retired
        self._catalog_cls = catalog_cls
        self._backend: Any = None
        self._snapshot = ""
        self._ids: tuple[str, ...] = ()
        self._retired_reasons_map: dict[str, str] = {}
        self._load()

    def _resolve_reserve_root(self) -> Path | None:
        if self._reserve_dir is not None:
            return Path(self._reserve_dir)
        env = os.environ.get("SN120_RESERVE_DIR")
        if env:
            return Path(env)
        try:
            from ..envs.reserve import reserve_dir  # type: ignore[import-not-found]

            return Path(reserve_dir())
        except Exception:
            return None

    def _load(self) -> None:
        if self._reserve_dir is not None:
            os.environ["SN120_RESERVE_DIR"] = str(self._reserve_dir)

        cls = self._catalog_cls
        if cls is None:
            from ..catalog_view import LiveCatalog  # type: ignore[import-not-found]

            cls = LiveCatalog

        cat = cls(self._reserve_dir, allow_retired=self._allow_retired)
        self._backend = cat
        withdrawn = self._withdrawn_ids()
        # ``Catalog.task_ids`` is catalog-wide and re-adds base-pool rows that were
        # withdrawn for quality (bad key, ambiguous, ill-posed, ...). Those must never
        # be drawn for a new round. ``get_task`` still resolves them so a saved draw
        # from an earlier round can resume unchanged.
        self._ids = tuple(str(x) for x in cat.task_ids if str(x) not in withdrawn)
        self._retired_reasons_map = self._retired_reasons()
        self._snapshot = str(cat.sha256)

    def _withdrawn_ids(self) -> frozenset[str]:
        root = self._resolve_reserve_root()
        if root is None:
            return frozenset()
        path = root / "withdrawn.jsonl"
        if not path.is_file():
            return frozenset()
        ids: set[str] = set()
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    ids.add(str(json.loads(line)["id"]))
        return frozenset(ids)

    def _retired_reasons(self) -> dict[str, str]:
        root = self._resolve_reserve_root()
        if root is None:
            return {}
        path = root / "retired.json"
        if not path.is_file():
            return {}
        rows = json.loads(path.read_text(encoding="utf-8"))
        # Latest retirement row per task id wins.
        reasons: dict[str, str] = {}
        for row in rows:
            tid = str(row.get("id", ""))
            if tid:
                reasons[tid] = str(row.get("reason") or "")
        return reasons

    def retirement_reasons(self) -> Mapping[str, str]:
        return self._retired_reasons_map

    def draw_pools(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Partition drawable tasks into (primary_informative, regression_easy).

        primary_informative: active (not retired) + displaced + low-retired tasks.
        regression_easy: retired-easy tasks whose latest retirement reason is 'high'.
        """
        reasons = self._retired_reasons_map
        primary: list[str] = []
        easy: list[str] = []
        for tid in self._ids:
            if reasons.get(tid) == "high":
                easy.append(tid)
            else:
                primary.append(tid)
        return tuple(primary), tuple(easy)

    def task_ids(self) -> Sequence[str]:
        return self._ids

    def get_task(self, task_id: str) -> TaskItem:
        raw = self._backend.task(task_id)
        prompt = str(getattr(raw, "problem", getattr(raw, "prompt", getattr(raw, "question", ""))))
        ref = str(getattr(raw, "answer", getattr(raw, "reference", "")))
        env_id = str(getattr(raw, "env_id", getattr(raw, "env", "")) or "")
        slc = str(getattr(raw, "slice", getattr(raw, "source", "")) or "")
        return TaskItem(task_id=task_id, prompt=prompt, reference=ref, raw_task=raw, env_id=env_id, task_slice=slc)

    def snapshot_id(self) -> str:
        return self._snapshot


def stratified_draw(
    pool_ids: Sequence[str],
    difficulty_by_task: Mapping[str, float],
    snapshot_id: str,
    round_seed: str,
    n_tasks: int,
    *,
    n_strata: int = 5,
) -> tuple[str, ...]:
    """Unbiased difficulty-stratified proportional draw using ``draw_rank``.

    Partitions ``pool_ids`` into ``n_strata`` equal-size difficulty quantile bins
    (based on pre-round IRT difficulty or historical pass rate), draws proportionally
    from each stratum using ``draw_rank(round_seed, task_id)``, and returns the
    selected task IDs in deterministic ``draw_rank`` order.
    """
    n_want = min(n_tasks, len(pool_ids))
    if n_want < 1:
        raise ValueError("n_tasks must be >= 1 and pool non-empty")
    ordered = sorted(pool_ids, key=lambda tid: (float(difficulty_by_task.get(tid, 0.5)), tid))
    k_strata = max(1, min(n_strata, n_want, len(ordered)))
    strata: list[list[str]] = [[] for _ in range(k_strata)]
    for idx, tid in enumerate(ordered):
        s_idx = min(k_strata - 1, (idx * k_strata) // len(ordered))
        strata[s_idx].append(tid)

    # Proportional allocation with largest-remainder rounding so sum == n_want.
    exact = [n_want * len(s) / len(ordered) for s in strata]
    alloc = [min(len(strata[i]), int(exact[i])) for i in range(k_strata)]
    rem = n_want - sum(alloc)
    remainders = sorted(range(k_strata), key=lambda i: -(exact[i] - alloc[i]))
    for i in remainders:
        if rem <= 0:
            break
        if alloc[i] < len(strata[i]):
            alloc[i] += 1
            rem -= 1

    chosen: list[str] = []
    for s_items, take in zip(strata, alloc):
        if take > 0:
            ranked = sorted(s_items, key=lambda tid: draw_rank(round_seed, tid))
            chosen.extend(ranked[:take])
    # Final order by draw_rank so any prefix under a wall-clock budget remains stratified!
    chosen.sort(key=lambda tid: draw_rank(round_seed, tid))
    _ = snapshot_id
    return tuple(chosen)


def derive_round_seed(round_id: str, head_version_id: str, entropy: str | None = None) -> tuple[str, str]:
    """Return ``(effective_entropy, round_seed)`` using ``sn120_v2.sampling.make_round_seed``."""
    effective_entropy = entropy if entropy else f"shadow:{round_id}"
    return effective_entropy, make_round_seed(round_id, head_version_id, effective_entropy)


def build_round_draw(
    *,
    round_id: str,
    head_version_id: str,
    catalog: TaskCatalog,
    n_tasks: int,
    samples_per_task: int = 1,
    entropy: str | None = None,
    irt_path: Path | None = None,
    regression_easy_frac: float | None = None,
) -> RoundDraw:
    """Build the exact paired draw for a synchronous round.

    If ``irt_path`` is provided and the pod's ``draw_for_job`` helper is importable,
    uses ``draw_for_job``. Otherwise, when ``regression_easy_frac`` is provided and
    ``catalog`` exposes ``draw_pools()``, draws ``1 - regression_easy_frac`` from the
    primary informative pool (active + displaced + low-retired) and
    ``regression_easy_frac`` from the retired-easy ('high') regression pool using
    deterministic ``draw_rank`` ordering. Falls back to ``uniform_draw`` when no
    pool partition is available.
    """
    if regression_easy_frac is not None and not (0.0 <= regression_easy_frac <= 1.0):
        raise ValueError("regression_easy_frac must be in [0.0, 1.0]")

    effective_entropy, rseed = derive_round_seed(round_id, head_version_id, entropy)
    pool_ids = tuple(catalog.task_ids())
    if not pool_ids:
        raise ValueError("task catalog is empty")

    chosen_ids: tuple[str, ...] | None = None
    composition: dict[str, Any] | None = None
    snapshot_id = catalog.snapshot_id()

    if irt_path is not None and irt_path.is_file():
        try:
            from ..sampling import draw_for_job  # type: ignore[attr-defined]

            irt_data = json.loads(irt_path.read_text(encoding="utf-8"))
            drawn = draw_for_job(pool_ids, irt_data, rseed, n_tasks)
            chosen_ids = tuple(drawn.task_ids if hasattr(drawn, "task_ids") else drawn)
            snapshot_id = getattr(drawn, "snapshot_id", snapshot_id)
        except (ImportError, AttributeError):
            chosen_ids = None

    if chosen_ids is None and regression_easy_frac is not None and hasattr(catalog, "draw_pools"):
        primary_ids, easy_ids = catalog.draw_pools()  # type: ignore[attr-defined]
        if primary_ids or easy_ids:
            n_total = min(n_tasks, len(primary_ids) + len(easy_ids))
            n_easy = min(len(easy_ids), max(0, min(n_total, int(round(n_total * regression_easy_frac)))))
            n_primary = min(len(primary_ids), n_total - n_easy)
            if n_primary + n_easy < n_total:
                n_easy = min(len(easy_ids), n_total - n_primary)
            picked_primary = (
                sorted(primary_ids, key=lambda tid: draw_rank(rseed, tid))[:n_primary]
                if n_primary > 0
                else []
            )
            picked_easy = (
                sorted(easy_ids, key=lambda tid: draw_rank(rseed, tid))[:n_easy]
                if n_easy > 0
                else []
            )
            combined = picked_primary + picked_easy
            combined.sort(key=lambda tid: draw_rank(rseed, tid))
            chosen_ids = tuple(combined)
            reasons = catalog.retirement_reasons() if hasattr(catalog, "retirement_reasons") else {}
            by_reason: dict[str, int] = {"active": 0, "displaced": 0, "low": 0, "high": 0, "other": 0}
            for tid in chosen_ids:
                r = reasons.get(tid)
                if not r:
                    by_reason["active"] += 1
                elif r in by_reason:
                    by_reason[r] += 1
                else:
                    by_reason["other"] += 1
            composition = {
                "rule": "mostly_active_with_easy_regression",
                "regression_easy_frac": float(regression_easy_frac),
                "active_frac": float(1.0 - regression_easy_frac),
                "n_total": len(chosen_ids),
                "n_primary": len(picked_primary),
                "n_regression_easy": len(picked_easy),
                "pool_primary": len(primary_ids),
                "pool_regression_easy": len(easy_ids),
                "by_reason": by_reason,
            }

    if chosen_ids is None:
        draw = uniform_draw(pool_ids, snapshot_id, rseed, min(n_tasks, len(pool_ids)))
        chosen_ids = draw.task_ids
        snapshot_id = draw.snapshot_id

    tasks = tuple(catalog.get_task(tid) for tid in chosen_ids)
    return RoundDraw(
        round_id=round_id,
        head_version_id=head_version_id,
        entropy=effective_entropy,
        round_seed=rseed,
        snapshot_id=snapshot_id,
        tasks=tasks,
        samples_per_task=samples_per_task,
        composition=composition,
    )
