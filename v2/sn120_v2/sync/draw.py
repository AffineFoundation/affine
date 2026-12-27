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
from typing import Any, Protocol, Sequence

from ..sampling import make_round_seed, rollout_seed, uniform_draw


@dataclass(frozen=True)
class TaskItem:
    """One math evaluation task."""

    task_id: str
    prompt: str
    reference: str
    raw_task: Any = None  # Underlying catalog/math_pool task object if available

    def messages(self) -> list[dict[str, str]]:
        if self.raw_task is not None and hasattr(self.raw_task, "messages"):
            return list(self.raw_task.messages())
        return [{"role": "user", "content": self.prompt}]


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

    def seed_for(self, task_idx: int, sample_idx: int) -> int:
        return rollout_seed(self.round_seed, self.tasks[task_idx].task_id, sample_idx)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(t.task_id for t in self.tasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "head_version_id": self.head_version_id,
            "entropy": self.entropy,
            "round_seed": self.round_seed,
            "snapshot_id": self.snapshot_id,
            "n_tasks": len(self.tasks),
            "samples_per_task": self.samples_per_task,
            "task_ids": list(self.task_ids),
        }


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
    """Adapter around ``sn120_v2.catalog_view.LiveCatalog`` (live pod) with fallback to ``math_pool``."""

    def __init__(self, reserve_dir: Path | None = None) -> None:
        self._reserve_dir = reserve_dir
        self._backend: Any = None
        self._snapshot = "unknown"
        self._ids: tuple[str, ...] = ()
        self._load()

    def _load(self) -> None:
        if self._reserve_dir is not None:
            os.environ.setdefault("SN120_RESERVE_DIR", str(self._reserve_dir))

        # 1. Try live pod's sn120_v2.catalog_view.LiveCatalog
        try:
            from ..catalog_view import LiveCatalog  # type: ignore[import-not-found]

            cat = LiveCatalog.from_env() if hasattr(LiveCatalog, "from_env") else LiveCatalog(str(self._reserve_dir))
            self._backend = cat
            if hasattr(cat, "task_ids"):
                raw_ids = cat.task_ids() if callable(cat.task_ids) else cat.task_ids
            elif hasattr(cat, "ids"):
                raw_ids = cat.ids() if callable(cat.ids) else cat.ids
            else:
                raw_ids = list(cat)
            self._ids = tuple(sorted(str(x) for x in raw_ids))
            self._snapshot = str(getattr(cat, "snapshot_id", "live-catalog"))
            return
        except ImportError:
            pass

        # 2. Fallback to repo's sn120_v2.envs.math_pool
        from ..envs.math_pool import MathPool

        pool = MathPool.default() if hasattr(MathPool, "default") else MathPool()
        self._backend = pool
        if hasattr(pool, "task_ids"):
            raw_ids = pool.task_ids() if callable(pool.task_ids) else pool.task_ids
        elif hasattr(pool, "ids"):
            raw_ids = pool.ids() if callable(pool.ids) else pool.ids
        else:
            raw_ids = list(getattr(pool, "_tasks", {}).keys())
        self._ids = tuple(sorted(str(x) for x in raw_ids))
        self._snapshot = f"math-pool-{len(self._ids)}"

    def task_ids(self) -> Sequence[str]:
        return self._ids

    def get_task(self, task_id: str) -> TaskItem:
        raw = self._backend.task(task_id)
        prompt = str(getattr(raw, "prompt", getattr(raw, "question", "")))
        ref = str(getattr(raw, "reference", getattr(raw, "answer", "")))
        return TaskItem(task_id=task_id, prompt=prompt, reference=ref, raw_task=raw)

    def snapshot_id(self) -> str:
        return self._snapshot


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
) -> RoundDraw:
    """Build the exact paired draw for a synchronous round.

    If ``irt_path`` is provided and the pod's ``draw_for_job`` helper is importable,
    uses ``draw_for_job``; otherwise uses ``sn120_v2.sampling.uniform_draw``.
    """
    effective_entropy, rseed = derive_round_seed(round_id, head_version_id, entropy)
    pool_ids = tuple(catalog.task_ids())
    if not pool_ids:
        raise ValueError("task catalog is empty")

    chosen_ids: tuple[str, ...] | None = None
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
    )
