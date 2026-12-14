"""SweScorer: the EnvScorer for swe_patch_v1 (PLAN.md 1.4). Same contract as envs.math_grader.GradePool.grade_many:
grade_many([(task, output, capped)]) -> [Grade] in job order, Grade(code, reward, cap_hit, answer, rule, machine_cause).

* C  : output hit the token cap (never graded), as math.
* F  : no edit blocks / a block does not apply / patch does not apply / any F2P or P2P test fails / test timeout.
* P  : every F2P and P2P test passes in a fresh deny_all Cathedral room.
* E  : infra (room create/exec/timeout) after 3 fresh-room attempts; machine_cause = "worker-died" (retryable elsewhere).
The grading data for a task is looked up by its ref.row_sha256 in the public grade-refs file (gold patch never in the prompt).
"""
from __future__ import annotations
import asyncio, gzip, json, os, threading
from dataclasses import dataclass
from typing import Sequence
from . import ENV_ID, VERSION
from .prompt import SWE_MANDATE, parse_files, parse_edits, edits_to_patch, EditError

CAP, FAIL, PASS, ERR = "C", "F", "P", "E"
WORKER_DIED = "worker-died"


@dataclass(frozen=True, slots=True)
class Grade:  # field-for-field the math Grade, so evaluator/judging code is unchanged
    code: str
    reward: float
    cap_hit: bool
    answer: str | None
    rule: str
    machine_cause: str | None = None


@dataclass(frozen=True, slots=True)
class SweTask:
    task_id: str
    slice: str          # "swe_patch_v1"
    problem: str        # issue + oracle files (the user message)
    answer: str         # row_sha256 (pointer, not an answer)

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": SWE_MANDATE}, {"role": "user", "content": self.problem}]

    def batch_prompt(self) -> str:
        return SWE_MANDATE + "\n\n" + self.problem


def load_pool(path: str) -> list[SweTask]:
    return [SweTask(r["id"], r["env"], r["problem"], r["ref"]["row_sha256"]) for r in map(json.loads, open(path))]


class SweScorer:
    env = ENV_ID
    version = VERSION

    def __init__(self, refs_path: str, concurrency: int = 256, grader=None) -> None:
        op = gzip.open if refs_path.endswith(".gz") else open
        self.refs = {r["row_sha256"]: r for r in map(json.loads, op(refs_path, "rt"))}
        self.concurrency = concurrency
        self._grader = grader  # injectable for tests: async (ref_task, patch) -> dict(reward, reason) or raises
        self._lock = threading.Lock()

    def task_for_prompt(self, tasks_by_problem: dict, prompt: str):
        return tasks_by_problem.get(prompt.removeprefix(SWE_MANDATE + "\n\n"))

    def to_patch(self, task: SweTask, output: str) -> tuple[str | None, str]:
        edits = parse_edits(output)
        if not edits:
            return None, "unresolved:no_edit_blocks"
        try:
            patch = edits_to_patch(parse_files(task.problem), edits)
        except EditError as e:
            return None, f"unresolved:{str(e).split(':')[0]}"
        if not patch.strip():
            return None, "unresolved:empty_patch"
        if len(patch) > 200_000:
            return None, "unresolved:patch_too_large"
        return patch, "patch"

    def grade_many(self, jobs: Sequence[tuple[SweTask, str, bool]]) -> list[Grade]:
        with self._lock:
            return asyncio.run(self._grade_many(jobs))

    async def _grade_many(self, jobs):
        out: list[Grade | None] = [None] * len(jobs)
        todo = []
        for i, (task, output, capped) in enumerate(jobs):
            if capped:
                out[i] = Grade(CAP, 0.0, True, None, "capped"); continue
            patch, why = self.to_patch(task, output)
            if patch is None:
                out[i] = Grade(FAIL, 0.0, False, None, why); continue
            todo.append((i, task, patch))
        if todo:
            sem = asyncio.Semaphore(self.concurrency)
            relay = os.environ.get("SN120_SWE_RELAY")
            if self._grader is not None:
                grader = self._grader
            elif relay:  # GPU pods: grade through the trusted host's relay (no key on the pod)
                from .relay import client
                grader = client(relay)
            else:  # trusted host with CONST_KEY: grade on Cathedral directly
                grader = await self._cathedral()
            async def one(i, task, patch):
                async with sem:
                    ref = self.refs[task.answer]
                    try:
                        r = await grader(ref, patch)
                    except Exception as e:  # noqa: BLE001
                        out[i] = Grade(ERR, 0.0, False, None, f"grader-exception:{type(e).__name__}", WORKER_DIED); return
                    if r.get("outcome") == "E":
                        out[i] = Grade(ERR, 0.0, False, None, "grade-infra-exhausted", WORKER_DIED)
                    elif r.get("reward") == 1.0:
                        out[i] = Grade(PASS, 1.0, False, None, "tests-pass")
                    else:
                        out[i] = Grade(FAIL, 0.0, False, None, "wrong:" + str(r.get("reason")))
            await asyncio.gather(*(one(*t) for t in todo))
            if hasattr(grader, "session_box") and grader.session_box.get("s"):
                await grader.session_box["s"].close()
            elif self._grader is None and getattr(self, "_rooms", None) is not None:
                await self._rooms.close(); self._rooms = None
        return out

    async def _cathedral(self):
        from .swegrade import Rooms, grade
        self._rooms = Rooms(self.concurrency)
        rooms = self._rooms
        async def g(ref, patch):
            t = dict(ref, id=ref["instance_id"])
            return await grade(rooms, t, patch, f"sn120-{ENV_ID}")
        return g
