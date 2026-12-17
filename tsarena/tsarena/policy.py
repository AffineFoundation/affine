"""Pluggable TaskPolicy / StopPolicy interface for EvalDispatcher.

Allows swapping next-task selection and stopping rules by name via
``--eval-policy <name>`` without modifying the dispatcher or the AFF-208
regret research loop (``tsarena/tsarena/regret.py``).

Default policy is ``fixed_t`` (task-major ``FullKRequestSource`` with fixed
wall-clock ``eval_time_limit_s`` or full-K exhaustion).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Protocol, Sequence


@dataclasses.dataclass(frozen=True)
class PolicyState:
    """Snapshot of evaluation progress passed to StopPolicy.should_stop()."""

    elapsed_s: float
    completed: int
    censored: int
    paired_complete_units: int
    paired_complete_tasks: int
    players_seen: tuple[str, ...]
    source_exhausted: bool


class TaskPolicy(Protocol):
    """Next-task selection policy (compatible with EvalDispatcher's RequestSource)."""

    def add_player(self, player: str) -> None: ...
    def finish_players(self) -> None: ...
    def on_result(self, req: Any, row: dict) -> None: ...
    def next_wave(self, want: int) -> list[Any]: ...
    def is_exhausted(self) -> bool: ...


class StopPolicy(Protocol):
    """Stop rule evaluated during an epoch."""

    def should_stop(self, state: PolicyState) -> tuple[bool, str]:
        """Return ``(stop_now, reason)``."""
        ...


@dataclasses.dataclass(frozen=True)
class FixedTimeStopPolicy:
    """Default stop policy: stop when wall-clock ``time_limit_s`` expires or source exhausts."""

    time_limit_s: float | None = None

    def should_stop(self, state: PolicyState) -> tuple[bool, str]:
        if self.time_limit_s is not None and state.elapsed_s >= self.time_limit_s:
            return True, f"fixed_t_elapsed:{self.time_limit_s:.1f}s"
        if state.source_exhausted:
            return True, "exhausted"
        return False, ""


@dataclasses.dataclass(frozen=True)
class EvalPolicy:
    """Named pair of (TaskPolicy, StopPolicy) consumed by EvalDispatcher."""

    name: str
    task_policy: TaskPolicy
    stop_policy: StopPolicy


PolicyFactory = Callable[..., EvalPolicy]
_POLICY_REGISTRY: dict[str, PolicyFactory] = {}


def register_policy(name: str, factory: PolicyFactory) -> None:
    """Register a named evaluation policy (e.g. a plateaued regret-minimizing policy)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("policy name must be non-empty")
    _POLICY_REGISTRY[key] = factory


def list_policies() -> tuple[str, ...]:
    return tuple(sorted(_POLICY_REGISTRY))


def get_policy(
    name: str | None,
    *,
    tasks: Sequence[tuple[Any, int]],
    samples_per_task: int = 1,
    time_limit_s: float | None = None,
    **kwargs: Any,
) -> EvalPolicy:
    """Instantiate a registered ``EvalPolicy`` by name (default: ``fixed_t``)."""
    key = (name or "fixed_t").strip().lower()
    if key not in _POLICY_REGISTRY:
        raise KeyError(f"unknown eval policy {name!r}; registered: {sorted(_POLICY_REGISTRY)}")
    return _POLICY_REGISTRY[key](
        tasks=tasks,
        samples_per_task=samples_per_task,
        time_limit_s=time_limit_s,
        **kwargs,
    )


def _build_fixed_t(
    *,
    tasks: Sequence[tuple[Any, int]],
    samples_per_task: int = 1,
    time_limit_s: float | None = None,
    **_kwargs: Any,
) -> EvalPolicy:
    from tsarena.pod.eval_dispatch import FullKRequestSource

    return EvalPolicy(
        name="fixed_t",
        task_policy=FullKRequestSource(tasks, samples_per_task=samples_per_task),
        stop_policy=FixedTimeStopPolicy(time_limit_s=time_limit_s),
    )


def _build_duel(
    *,
    tasks: Sequence[tuple[Any, int]],
    samples_per_task: int = 1,
    time_limit_s: float | None = None,
    positions: dict[str, int] | None = None,
    on_retire: Callable[[list[str]], None] | None = None,
    wave_size: int = 16,
    min_waves: int = 2,
    delta: float = 0.05,
    wave_requests: int | None = None,
    **_kwargs: Any,
) -> EvalPolicy:
    from tsarena.pod.eval_dispatch import DuelDispatcherSource

    return EvalPolicy(
        name="duel",
        task_policy=DuelDispatcherSource(
            tasks,
            positions=positions,
            on_retire=on_retire,
            wave_size=wave_size,
            min_waves=min_waves,
            delta=delta,
            wave_requests=wave_requests,
        ),
        stop_policy=FixedTimeStopPolicy(time_limit_s=time_limit_s),
    )


register_policy("fixed_t", _build_fixed_t)
register_policy("duel", _build_duel)
