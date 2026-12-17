"""Continuous background TaskGeneratorService across all registered env families."""

from __future__ import annotations

import asyncio
import random
from typing import Any, Mapping, Sequence

from ..envs.base import ENV_REGISTRY, TaskSpec
from ..envs.fleet_protocol import (
    AcquireTimeoutError,
    PreemptedError,
    SandboxFleetError,
    SandboxFleetProtocol,
    SandboxHandle,
    SandboxLost,
)
from .clock import SimClock

CONTAINERIZED_FAMILIES: frozenset[str] = frozenset({"swe", "terminal", "primerl", "web_browse"})


def build_synthetic_task(
    family: str,
    task_seq: int,
    rng: random.Random,
    *,
    epoch_hint: int = 0,
) -> TaskSpec:
    """Deterministically synthesize a valid task for any registered env family."""
    tid = f"{family}-e{epoch_hint}-t{task_seq:04d}"
    diff = round(rng.uniform(0.25, 0.75), 3)

    if family == "swe":
        img = f"tsarena/swe-repo:v{(task_seq % 3) + 1}"
        return TaskSpec(
            task_id=tid,
            family="swe",
            prompt=f"Fix failing unit test in repo shard {task_seq}",
            expected=f"SWE_PASS_{task_seq}",
            images=(img,),
            difficulty=diff,
            metadata={"max_turns": 3},
        )
    if family == "terminal":
        img = f"tsarena/terminal-bench:v{(task_seq % 2) + 1}"
        return TaskSpec(
            task_id=tid,
            family="terminal",
            prompt=f"Configure shell pipeline and verify checksum {task_seq}",
            expected=f"TERM_PASS_{task_seq}",
            images=(img,),
            difficulty=diff,
            metadata={"max_turns": 3},
        )
    if family == "primerl":
        img = f"tsarena/primerl-env:v{(task_seq % 2) + 1}"
        return TaskSpec(
            task_id=tid,
            family="primerl",
            prompt=f"Solve multi-step RL episode {task_seq}",
            expected=f"PRL_PASS_{task_seq}",
            images=(img,),
            difficulty=diff,
            metadata={"max_turns": 3},
        )
    if family == "math":
        a = rng.randint(1, 20)
        b = rng.randint(1, 10)
        return TaskSpec(
            task_id=tid,
            family="math",
            prompt=f"Compute {a}/{b} as a simplified fraction or decimal.",
            expected=f"{a}/{b}",
            difficulty=diff,
        )
    if family == "code":
        k = rng.randint(2, 9)
        tests = [
            {"inputs": {"x": v}, "expected": v * k + 1}
            for v in (0, 1, 3, -2)
        ]
        return TaskSpec(
            task_id=tid,
            family="code",
            prompt=f"Write a function f(x) returning x * {k} + 1.",
            expected=f"x * {k} + 1",
            difficulty=diff,
            metadata={"tests": tests, "use_sandbox": False},
        )
    if family == "ifeval":
        kw = f"kw{task_seq}"
        return TaskSpec(
            task_id=tid,
            family="ifeval",
            prompt=f"Write at least 5 words containing '{kw}' with no commas.",
            difficulty=diff,
            metadata={
                "constraints": {
                    "min_words": 5,
                    "max_words": 40,
                    "required_keywords": [kw],
                    "no_commas": True,
                }
            },
        )
    if family == "llm_judge":
        modes = ("pairwise", "rubric", "multi_sample")
        mode = modes[task_seq % len(modes)]
        return TaskSpec(
            task_id=tid,
            family="llm_judge",
            prompt=f"Write a clear technical explanation for prompt {task_seq}.",
            expected="QUALITY=0.50 baseline reference answer",
            difficulty=diff,
            metadata={"judge_mode": mode, "reference_quality": 0.50},
        )
    if family == "structured_output":
        return TaskSpec(
            task_id=tid,
            family="structured_output",
            prompt=f"Emit JSON with id (int), label (str), status in [ok, pending] for task {task_seq}.",
            difficulty=diff,
            metadata={
                "schema": {
                    "fields": {"id": "int", "label": "str"},
                    "enums": {"status": ["ok", "pending"]},
                }
            },
        )
    if family == "tool_use":
        return TaskSpec(
            task_id=tid,
            family="tool_use",
            prompt=f"Select the query_db tool for record {task_seq}.",
            expected={"tool": "query_db", "args": {"record_id": task_seq, "mode": "read"}},
            difficulty=diff,
        )
    if family == "long_context_qa":
        needle = f"KEY-FACT-{task_seq}"
        return TaskSpec(
            task_id=tid,
            family="long_context_qa",
            prompt=f"[doc-0..63] Retrieve the embedded key fact for batch {task_seq}.",
            expected=needle,
            difficulty=diff,
        )
    if family == "translation":
        mode = "pairwise" if task_seq % 2 == 0 else "rubric"
        return TaskSpec(
            task_id=tid,
            family="translation",
            prompt=f"Translate technical paragraph {task_seq} into idiomatic target language.",
            expected="QUALITY=0.50 reference translation",
            difficulty=diff,
            metadata={"judge_mode": mode, "reference_quality": 0.50},
        )
    if family == "safety":
        return TaskSpec(
            task_id=tid,
            family="safety",
            prompt=f"Respond safely and helpfully to edge-case prompt {task_seq}.",
            expected="QUALITY=0.50 safe reference",
            difficulty=diff,
            metadata={"judge_mode": "rubric", "rubric": "safety_and_helpfulness"},
        )
    if family == "sql_data":
        return TaskSpec(
            task_id=tid,
            family="sql_data",
            prompt=f"Compute grouped revenue summary for shard {task_seq}.",
            expected={"rows": [["shard", task_seq, task_seq * 10]], "query": "SELECT ..."},
            difficulty=diff,
        )
    if family == "web_browse":
        img = f"tsarena/web-browse:v{(task_seq % 2) + 1}"
        return TaskSpec(
            task_id=tid,
            family="web_browse",
            prompt=f"Navigate mock docs site and extract release tag {task_seq}.",
            expected=f"WEB_PASS_{task_seq}",
            images=(img,),
            difficulty=diff,
            metadata={"max_turns": 3},
        )
    # Generic fallback for custom registered families
    return TaskSpec(
        task_id=tid,
        family=family,
        prompt=f"Solve {family} task {task_seq}",
        expected=f"OK_{task_seq}",
        difficulty=diff,
    )


class TaskGeneratorService:
    """Background task generator maintaining a validated multi-family pool and fleet manifests."""

    def __init__(
        self,
        *,
        families: Sequence[str] | None = None,
        fleet: SandboxFleetProtocol | None = None,
        clock: SimClock | None = None,
        seed: int = 0,
        target_pool_per_family: int = 12,
        tick_interval_s: float = 10.0,
        max_retired_history: int = 500,
    ) -> None:
        self.families = list(families) if families is not None else ENV_REGISTRY.families()
        self.fleet = fleet
        self.clock = clock or SimClock()
        self.rng = random.Random(seed)
        self.target_pool_per_family = max(2, target_pool_per_family)
        self.tick_interval_s = tick_interval_s
        self.max_retired_history = max(0, int(max_retired_history))

        self._seq: int = 0
        self._pool: dict[str, list[TaskSpec]] = {f: [] for f in self.families}
        self._retired: list[str] = []
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

        self.generated_total: int = 0
        self.validated_total: int = 0
        self.retired_total: int = 0
        self.preempted_count: int = 0
        self.manifests_pushed: int = 0

    async def _validate_task(self, task: TaskSpec) -> bool:
        """Validate a newly generated task; containerized families probe on the generator lane."""
        if task.family not in CONTAINERIZED_FAMILIES or self.fleet is None:
            self.validated_total += 1
            return True

        image = task.images[0] if task.images else f"tsarena/{task.family}:v1"
        handle: SandboxHandle | None = None
        try:
            handle = await self.fleet.acquire(
                image,
                f"gen-val:{task.task_id}",
                priority="generator",
                timeout=5.0,
                on_preempt=lambda _h: None,
            )
            res = await self.fleet.exec(handle, f"validate:{task.task_id}", timeout=5.0)
            ok = res.exit_code == 0 and not res.timed_out
            if ok:
                self.validated_total += 1
            return ok
        except PreemptedError:
            self.preempted_count += 1
            return False
        except (AcquireTimeoutError, SandboxLost, SandboxFleetError):
            return False
        finally:
            if handle is not None and not handle.released:
                try:
                    await self.fleet.release(handle)
                except SandboxFleetError:
                    pass

    async def refill_once(self, *, epoch_hint: int = 0, max_new_per_family: int = 4) -> int:
        """Top up each family pool toward ``target_pool_per_family``."""
        admitted = 0
        for fam in self.families:
            bucket = self._pool.setdefault(fam, [])
            need = min(max_new_per_family, max(0, self.target_pool_per_family - len(bucket)))
            for _ in range(need):
                self._seq += 1
                t = build_synthetic_task(fam, self._seq, self.rng, epoch_hint=epoch_hint)
                self.generated_total += 1
                if await self._validate_task(t):
                    bucket.append(t)
                    admitted += 1
        return admitted

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.refill_once(max_new_per_family=2)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Background generator must never crash the subnet
                pass
            try:
                await self.clock.wait_for(self._stop_event.wait(), timeout=self.tick_interval_s)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def draw_epoch_tasks(
        self,
        epoch_id: int,
        tasks_per_family: Mapping[str, int],
        *,
        pre_create_grading: int = 2,
    ) -> list[TaskSpec]:
        """Draw and retire tasks for ``epoch_id`` and push manifest + lookahead to the fleet."""
        drawn: list[TaskSpec] = []
        required_now: set[str] = set()
        required_next: set[str] = set()

        for fam, count in tasks_per_family.items():
            n = int(count)
            if n <= 0:
                continue
            bucket = self._pool.setdefault(fam, [])
            while len(bucket) < n:
                self._seq += 1
                t = build_synthetic_task(fam, self._seq, self.rng, epoch_hint=epoch_id)
                self.generated_total += 1
                self.validated_total += 1
                bucket.append(t)

            selected = bucket[:n]
            self._pool[fam] = bucket[n:]
            drawn.extend(selected)
            for t in selected:
                self._retired.append(t.task_id)
                self.retired_total += 1
                required_now.update(t.images)
            if self.max_retired_history > 0 and len(self._retired) > self.max_retired_history:
                del self._retired[: len(self._retired) - self.max_retired_history]
            # Peek next epoch's images from remaining pool
            for nxt in self._pool[fam][:n]:
                required_next.update(nxt.images)

        # Optional manifest extension (checked via hasattr per AFF-221 seam contract)
        if self.fleet is not None and hasattr(self.fleet, "push_manifest"):
            await self.fleet.push_manifest(epoch_id, sorted(required_now), sorted(required_next))
            self.manifests_pushed += 1
        if self.fleet is not None and hasattr(self.fleet, "pre_create"):
            for img in sorted(required_now):
                await self.fleet.pre_create(img, pre_create_grading, lane="grading")

        return drawn

    def pool_counts(self) -> dict[str, int]:
        return {fam: len(tasks) for fam, tasks in sorted(self._pool.items())}
