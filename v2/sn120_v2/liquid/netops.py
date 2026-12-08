"""Production-network fleet notices and durable, metadata-only alert monitoring.

Provider effects remain in :mod:`sn120_v2.liquid.autoscaler`.  This module adds
whole-8x-B300 targeting and the network's notice schema; it never discovers or
removes provider resources itself.  Alert observations contain timestamps and
resource identifiers only, never batches, tasks, credentials, or model output.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..errors import ConfigError
from .autoscaler import Autoscaler, Config as AutoscalerConfig
from .orchestrator import utc_now

DEFAULT_RENTAL_PATH = Path("/workspace/sn120-pooled-rollout/rentals.jsonl")
DEFAULT_DEVOPS_PATH = Path("/var/tmp/sn120rt/runner/devops_events.jsonl")
DEFAULT_ALERT_DIR = Path("/home/const/sn120-liquid/alerts")
NOTICE_FIELDS = ("ts_utc", "event", "pod_id", "huid", "node", "tier", "usd_per_hour", "purpose")
# Capacity, not trust: every gate and confirmation uses this same policy.
# Secure is considered only after the spot listing offers no usable capacity.
TIER_PREFERENCE = ("spot", "secure")
ALERT_KINDS = frozenset(("no_live_runner", "queue_stalled", "rental_failures", "seat_stuck", "coordinator_heartbeat"))


def _timestamp(value: float | int) -> str:
    return datetime.datetime.fromtimestamp(float(value), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _seconds(value: Any) -> float:
    parsed = _datetime(value)
    return parsed.timestamp()


def _datetime(value: Any) -> datetime.datetime:
    if isinstance(value, bool):
        raise ConfigError("boolean is not a liquid observation timestamp")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ConfigError("liquid observation timestamp must be finite")
        return datetime.datetime.fromtimestamp(math.floor(value), datetime.timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ConfigError("invalid liquid observation timestamp") from exc
        if parsed.tzinfo is None:
            raise ConfigError("liquid observation timestamp needs a timezone")
        return parsed
    raise ConfigError("liquid observation requires a timestamp")


def _elapsed(now: float, value: Any) -> float:
    """Calendar-second subtraction avoids cancellation at production epochs."""
    return (_datetime(now) - _datetime(value)).total_seconds()


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        temporary.write_text(json.dumps(document, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_jsonl(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(document, sort_keys=True, allow_nan=False) + "\n")


def node_target(queue_depth: int, *, margin: float = 1.0, min_nodes: int = 0, max_nodes: int = 16) -> int:
    """Return clamp(ceil(queue_depth / 8 * margin), min_nodes, max_nodes)."""
    if isinstance(queue_depth, bool) or not isinstance(queue_depth, int) or queue_depth < 0:
        raise ConfigError("queue_depth must be a nonnegative integer")
    if not math.isfinite(margin) or margin <= 0:
        raise ConfigError("node margin must be finite and positive")
    if (isinstance(min_nodes, bool) or isinstance(max_nodes, bool)
            or not isinstance(min_nodes, int) or not isinstance(max_nodes, int)
            or min_nodes < 0 or max_nodes < min_nodes or max_nodes > 16):
        raise ConfigError("node bounds must satisfy 0 <= min_nodes <= max_nodes <= 16")
    return min(max_nodes, max(min_nodes, math.ceil(queue_depth / 8 * margin)))


@dataclass(frozen=True)
class FleetConfig:
    enabled: bool = False
    margin: float = 1.0
    min_nodes: int = 0
    max_nodes: int = 16
    max_usd_per_hour: float = 520.0
    lease_ttl_s: int = 28800
    purpose: str = "liquid-seat"

    def __post_init__(self) -> None:
        node_target(0, margin=self.margin, min_nodes=self.min_nodes, max_nodes=self.max_nodes)
        if not math.isfinite(self.max_usd_per_hour) or self.max_usd_per_hour <= 0:
            raise ConfigError("fleet budget cap must be finite and positive")
        if self.lease_ttl_s < 60 or not self.purpose:
            raise ConfigError("invalid fleet lease or purpose")


class _NoticeProvider:
    """Preserve an injected provider's HUID without changing its interface."""
    def __init__(self, provider):
        self.provider = provider
        self.huids: dict[str, str] = {}

    def nodes(self, *args, **kwargs):
        return self.provider.nodes(*args, **kwargs)

    def rent(self, *args, **kwargs):
        rental = self.provider.rent(*args, **kwargs)
        if isinstance(rental, Mapping) and isinstance(rental.get("id"), str):
            self.huids[rental["id"]] = str(rental.get("huid", rental["id"]))
        return rental

    def release(self, pod_id: str):
        return self.provider.release(pod_id)


class FleetManager:
    """Compose the existing exact-ID autoscaler with production node notices.

    Gate and confirmation capacity share one spot-first policy. Secure is only
    an availability fallback; neither tier is trusted. ``run`` remains gated
    by both ``enabled`` and ``execute``. Planning and tests need no provider.
    """
    def __init__(self, state_dir: str | Path, *, config: FleetConfig = FleetConfig(), provider=None,
                 clock: Callable[[], float] = time.time,
                 rental_path: str | Path = DEFAULT_RENTAL_PATH,
                 devops_path: str | Path = DEFAULT_DEVOPS_PATH):
        self.config = config
        self.rental_path, self.devops_path = Path(rental_path), Path(devops_path)
        self._notice_provider = _NoticeProvider(provider) if provider is not None else None
        self.autoscaler = Autoscaler(
            state_dir,
            config=AutoscalerConfig(
                enabled=config.enabled,
                # N whole nodes are exactly 8*N autoscaler workers.
                t_batch_h=1.0,
                target_drain_h=1.0,
                max_usd_per_hour=config.max_usd_per_hour,
                max_workers=config.max_nodes * 8,
                lease_ttl_s=config.lease_ttl_s,
                tier_preference=TIER_PREFERENCE,
            ),
            provider=self._notice_provider,
            notifier=self._notice,
            clock=clock,
        )

    @property
    def state(self):
        return self.autoscaler.state

    def target(self, queue_depth: int) -> int:
        return node_target(queue_depth, margin=self.config.margin, min_nodes=self.config.min_nodes,
                           max_nodes=self.config.max_nodes)

    def _autoscaler_queue(self, queue_depth: int) -> float:
        # Feed the composed controller an equivalent worker target, including
        # min_nodes and sub-unit margins that its old integer formula lacks.
        return self.target(queue_depth) * 8

    def plan(self, queue_depth: int, nodes: Sequence = ()) -> dict[str, Any]:
        result = self.autoscaler.plan(self._autoscaler_queue(queue_depth), nodes)
        result["queue_depth"] = queue_depth
        result["target_nodes"] = self.target(queue_depth)
        result["active_nodes"] = result["active_workers"] // 8
        result["budget_usd_per_hour"] = self.config.max_usd_per_hour
        return result

    def run(self, queue_depth: int, *, execute: bool = False) -> dict[str, Any]:
        result = self.autoscaler.run(self._autoscaler_queue(queue_depth), execute=execute)
        result["queue_depth"] = queue_depth
        result["target_nodes"] = self.target(queue_depth)
        result["active_nodes"] = result["active_workers"] // 8
        return result

    def _notice(self, event: Mapping[str, Any]) -> None:
        pod_id = str(event["pod_id"])
        record = {
            "ts_utc": event["at_utc"],
            "event": event["event"],
            "pod_id": pod_id,
            "huid": self._notice_provider.huids.get(pod_id, pod_id) if self._notice_provider else pod_id,
            "node": event["node"],
            "tier": event["tier"],
            "usd_per_hour": float(event["usd_per_hour"]),
            "purpose": self.config.purpose,
        }
        assert tuple(record) == NOTICE_FIELDS
        for path in (self.rental_path, self.devops_path):
            _append_jsonl(path, record)


# Descriptive alias for callers that prefer the network-specific class name.
ProductionFleet = FleetManager


class AlertMonitor:
    """Persist active alert onset, consecutive failures, and every-loop health.

    Observation keys:
      ``live_runners``: iterable of runner IDs, or a count;
      ``queue_depth``: nonnegative queue count;
      ``last_settlement_utc``: timestamp of the most recent settlement;
      ``rental_failed``: whether this iteration's rental operation failed;
      ``seats``: mappings with ``alive``, ``started_utc`` and
      ``expected_duration_s`` (or ``started_at``/``expected_s``);
      ``coordinator_heartbeat_utc``: last coordinator heartbeat timestamp.

    Thresholds are strict: a breach starts only after 600, 7200, or four
    expected durations respectively.  Missing heartbeat timestamps use this
    process's first observation as onset, retained across monitor restarts.
    """
    def __init__(self, directory: str | Path = DEFAULT_ALERT_DIR, *,
                 clock: Callable[[], float] = time.time,
                 coordinator_heartbeat_s: float = 600.0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        if not math.isfinite(coordinator_heartbeat_s) or coordinator_heartbeat_s <= 0:
            raise ConfigError("coordinator heartbeat threshold must be positive")
        self.coordinator_heartbeat_s = coordinator_heartbeat_s
        self.path = self.directory / "monitor-state.json"
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "schema": "sn120-liquid-netops-alerts-v1", "active": {}, "observed": {}, "rental_failures": 0}
        if (self.state.get("schema") != "sn120-liquid-netops-alerts-v1"
                or not isinstance(self.state.get("active"), dict)
                or not isinstance(self.state.get("observed"), dict)
                or not isinstance(self.state.get("rental_failures"), int)):
            raise ConfigError("invalid liquid alert monitor state")
        self._lock = threading.RLock()

    @staticmethod
    def _runner_count(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, bool):
            raise ConfigError("live_runners must be IDs or a count")
        if isinstance(value, int):
            if value < 0:
                raise ConfigError("live runner count cannot be negative")
            return value
        if isinstance(value, (str, bytes, Mapping)):
            raise ConfigError("live_runners must be an iterable of IDs or a count")
        return len(tuple(value))

    def _condition(self, observation: Mapping[str, Any], now: float) -> dict[str, tuple[bool, dict[str, Any]]]:
        previous = self.state["observed"]
        observed: dict[str, Any] = dict(previous)
        conditions: dict[str, tuple[bool, dict[str, Any]]] = {}

        runners = self._runner_count(observation.get("live_runners", 0))
        first_empty = previous.get("no_runners_since_utc") or _timestamp(now) if runners == 0 else None
        observed["no_runners_since_utc"] = first_empty
        conditions["no_live_runner"] = (runners == 0 and _elapsed(now, first_empty) > 600.0,
                                        {"live_runners": runners})

        queue_depth = observation.get("queue_depth", 0)
        if isinstance(queue_depth, bool) or not isinstance(queue_depth, int) or queue_depth < 0:
            raise ConfigError("queue_depth must be a nonnegative integer")
        settlement = observation.get("last_settlement_utc", observation.get("last_settled_utc"))
        if queue_depth == 0:
            observed["queue_since_utc"] = None
            settlement_s = now
        else:
            if settlement is None:
                if previous.get("queue_since_utc") is None:
                    observed["queue_since_utc"] = _timestamp(now)
                settlement_s = _seconds(observed["queue_since_utc"])
            else:
                settlement_s = _seconds(settlement)
                observed["queue_since_utc"] = _timestamp(settlement_s)
        conditions["queue_stalled"] = (queue_depth > 0 and _elapsed(now, settlement_s) > 7200.0,
                                        {"queue_depth": queue_depth})

        if "rental_failed" in observation:
            failed = observation["rental_failed"]
            if not isinstance(failed, bool):
                raise ConfigError("rental_failed must be boolean")
            self.state["rental_failures"] = self.state["rental_failures"] + 1 if failed else 0
        failures = self.state["rental_failures"]
        conditions["rental_failures"] = (failures >= 3, {"consecutive_failures": failures})

        stuck = []
        for seat in observation.get("seats", ()):
            if not isinstance(seat, Mapping) or not seat.get("alive", False):
                continue
            expected = seat.get("expected_duration_s", seat.get("expected_s"))
            if isinstance(expected, bool) or not isinstance(expected, (int, float)) or not math.isfinite(expected) or expected <= 0:
                raise ConfigError("alive seat needs a positive expected duration")
            started = _seconds(seat.get("started_utc", seat.get("started_at")))
            if _elapsed(now, started) > 4.0 * expected:
                stuck.append({"seat_id": str(seat.get("seat_id", seat.get("id", ""))),
                              "expected_duration_s": expected})
        conditions["seat_stuck"] = (bool(stuck), {"stuck_seats": stuck})

        heartbeat = observation.get("coordinator_heartbeat_utc", observation.get("coordinator_heartbeat"))
        if heartbeat is None:
            heartbeat_s = _seconds(previous.get("coordinator_since_utc", _timestamp(now)))
            observed["coordinator_since_utc"] = _timestamp(heartbeat_s)
        else:
            heartbeat_s = _seconds(heartbeat)
            observed["coordinator_since_utc"] = _timestamp(heartbeat_s)
        heartbeat_age = _elapsed(now, heartbeat_s)
        conditions["coordinator_heartbeat"] = (
            heartbeat_age > self.coordinator_heartbeat_s,
            {"heartbeat_age_s": max(0.0, heartbeat_age)},
        )
        self.state["observed"] = observed
        return conditions

    def observe(self, observation: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Evaluate one iteration, atomically replacing current alert state."""
        with self._lock:
            now = math.floor(self.clock())
            if not math.isfinite(now):
                raise ConfigError("alert clock must be finite")
            if observation is not None:
                if not isinstance(observation, Mapping) or kwargs:
                    raise ConfigError("use one observation mapping or keyword observations")
                observation = {**observation, **kwargs}
            else:
                observation = kwargs
            conditions = self._condition(observation, now)
            current = self.state["active"]
            active: dict[str, Any] = {}
            for kind in sorted(ALERT_KINDS):
                breached, detail = conditions[kind]
                if not breached:
                    continue
                since = current[kind]["since_utc"] if kind in current else _timestamp(now)
                active[kind] = {"kind": kind, "detail": detail, "since_utc": since}
                if kind not in current:
                    _append_jsonl(self.directory / "BREACH.jsonl", {
                        "ts_utc": _timestamp(now), "kind": kind, "detail": detail, "since_utc": since})
            self.state["active"] = active
            _atomic_json(self.path, self.state)
            _atomic_json(self.directory / "ALERT.json", {
                "ts_utc": _timestamp(now), "active": [active[kind] for kind in sorted(active)]})
            heartbeat = {"ts_utc": _timestamp(now), "active_kinds": sorted(active)}
            _atomic_json(self.directory / "heartbeat.json", heartbeat)
            return {"active": [active[kind] for kind in sorted(active)], "breaches": sorted(set(active) - set(current)),
                    "cleared": sorted(set(current) - set(active))}

    run_once = observe
