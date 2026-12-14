"""MixedGrader: routes grade_many jobs by task env. Math jobs -> the math GradePool (unchanged); swe_patch_v1 jobs ->
SweScorer (Cathedral sealed rooms); if_verify_v1 jobs -> IfScorer (local deterministic verifier). Result order = job order.
reset/close pass through; any other attribute is the math pool's, so callers that held a GradePool see no difference.

SWE routing is on only when SN120_SWE_REFS points at the public grade-refs file. IF routing is always on: it is pure
local CPU and only ever sees if_verify_v1 tasks, which exist only once they are ingested into the reserve. A batch of
math-only jobs goes to the math pool exactly as before (one call, same jobs, same order).
"""
from __future__ import annotations
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence
from .registry import IF_ENV, SWE_ENV

SWE_REFS_ENV = "SN120_SWE_REFS"


class MixedGrader:
    def __init__(self, math: Any, swe: Any = None, ifv: Any = None) -> None:
        self.math, self.swe, self.ifv = math, swe, ifv
        self.by_env = {env: g for env, g in ((SWE_ENV, swe), (IF_ENV, ifv)) if g is not None}

    def __getattr__(self, name: str) -> Any:  # only called for attributes MixedGrader lacks
        if name in ("math", "swe", "ifv", "by_env"):
            raise AttributeError(name)
        return getattr(self.math, name)

    def grade_many(self, jobs: Sequence[tuple[Any, str, bool]]) -> list[Any]:
        routes: dict[str | None, list[int]] = {}
        for i, job in enumerate(jobs):
            env = getattr(job[0], "slice", None)
            routes.setdefault(env if env in self.by_env else None, []).append(i)
        if set(routes) <= {None}:
            return list(self.math.grade_many(jobs))
        out: list[Any] = [None] * len(jobs)
        with ThreadPoolExecutor(len(routes)) as ex:  # SWE (remote, slow) overlaps math and IF (local)
            futs = {env: ex.submit((self.math if env is None else self.by_env[env]).grade_many, [jobs[i] for i in idx])
                    for env, idx in routes.items()}
            for env, idx in routes.items():
                res = list(futs[env].result())
                if len(res) != len(idx):
                    raise RuntimeError(f"grader for {env or 'math'} returned {len(res)} grades for {len(idx)} jobs")
                for i, g in zip(idx, res):
                    out[i] = g
        return out

    def reset(self) -> None:
        getattr(self.math, "reset", getattr(self.math, "close", lambda: None))()

    def close(self) -> None:
        getattr(self.math, "close", lambda: None)()


def build_grader(make_math: Callable[[], Any]) -> Any:
    refs = os.environ.get(SWE_REFS_ENV)
    math = make_math()
    swe = None
    if refs:
        from .swe.scorer import SweScorer
        swe = SweScorer(refs, concurrency=int(os.environ.get("SN120_SWE_CONCURRENCY", "256")))
    from .ifv.scorer import IfScorer
    return MixedGrader(math, swe, IfScorer())
