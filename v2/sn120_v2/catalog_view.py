"""A read-only, lock-free view of the task catalog the run loop admits batches against.

The public queue refresh judges waiting files outside the run loop. It must judge them against the same
tasks as the loop (base pool plus the reserve, retired tasks allowed under the info rules), or a file with
reserve tasks looks valid in public and is refused when the loop seats it. This view loads the reserve
with ``load_reserve`` exactly as ``PoolRuntime`` does, but takes no ingest lock and writes nothing.

A reload that fails (for example while the run loop is rewriting the reserve) keeps the last good catalog.
With no good catalog yet, a lookup raises ``InfraError``: the refresh pass fails and is tried again later,
and nothing is published from a partial catalog.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

from .envs.math_pool import Task
from .envs.reserve import Catalog, load_reserve, reserve_dir
from .errors import InfraError

WATCHED = ("MANIFEST.jsonl", "withdrawn.jsonl", "retired.json", "retired_tasks.json", "guard.jsonl")
RECHECK_S = 60.0


class LiveCatalog:
    """``task_for_prompt`` / ``task`` over the live reserve, reloaded when its files change."""

    def __init__(self, root: str | Path | None = None, *, allow_retired: bool, recheck_s: float = RECHECK_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.root = Path(root) if root is not None else reserve_dir()
        self.allow_retired = allow_retired
        self.recheck_s, self.clock = recheck_s, clock
        self._catalog: Catalog | None = None
        self._stamp: tuple | None = None
        self._checked: float | None = None
        self._warned = False

    def _stat(self) -> tuple:
        out = []
        for name in WATCHED:
            try:
                info = (self.root / name).stat()
                out.append((name, info.st_mtime_ns, info.st_size))
            except OSError:
                out.append((name, None, None))
        return tuple(out)

    def catalog(self) -> Catalog:
        now = self.clock()
        if self._catalog is not None and self._checked is not None and now - self._checked < self.recheck_s:
            return self._catalog
        self._checked = now
        stamp = self._stat()
        if self._catalog is not None and stamp == self._stamp:
            return self._catalog
        try:
            _, loaded = load_reserve(self.root, with_catalog=True, allow_retired=self.allow_retired)
            if loaded is None:
                raise InfraError("the reserve has no catalog")
        except Exception as exc:
            if self._catalog is None:
                raise InfraError(f"the live task catalog cannot be loaded: {type(exc).__name__}: {exc}") from exc
            if not self._warned:
                print(f"live catalog reload refused; keeping the loaded one: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self._warned = True
            self._checked = None  # try again at the next lookup
            return self._catalog
        self._catalog, self._stamp, self._warned = loaded, stamp, False
        return loaded

    def task_for_prompt(self, prompt: str) -> Task | None:
        return self.catalog().task_for_prompt(prompt)

    def task(self, task_id: str) -> Task:
        return self.catalog().task(task_id)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return self.catalog().task_ids

    @property
    def sha256(self) -> str:
        return self.catalog().sha256
