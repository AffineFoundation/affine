"""Opt-in liquid capacity control with an exact, local rental ledger.

The default configuration is disabled. ``run`` additionally requires an
explicit execute flag. Provider and notifier objects are injected; this module
has no notification transport and never posts to a network service itself.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..errors import ConfigError, InfraError
from .orchestrator import CliProvider, Node, check_budget, utc_now

DEVOPS = "devops:452a1cfd-9bb2-42a8-b0ed-96af482b202b"
ACTIVE = ("idle", "leased", "release_failed")


@dataclass(frozen=True)
class Config:
    enabled: bool = False
    t_batch_h: float = 1.0
    target_drain_h: float = 2.0
    max_usd_per_hour: float = 300.0
    max_workers: int = 32
    lease_ttl_s: int = 28800
    tier_preference: tuple[str, ...] = ("spot", "secure")

    def __post_init__(self):
        if not math.isfinite(self.t_batch_h) or self.t_batch_h <= 0:
            raise ConfigError("T_batch must be a positive number of hours")
        if not math.isfinite(self.target_drain_h) or self.target_drain_h <= 0:
            raise ConfigError("target_drain_h must be positive")
        if not math.isfinite(self.max_usd_per_hour) or self.max_usd_per_hour <= 0:
            raise ConfigError("max_usd_per_hour must be positive")
        if self.max_workers < 1 or self.lease_ttl_s < 60:
            raise ConfigError("invalid worker or lease limit")
        _validate_tiers(self.tier_preference)


@dataclass(frozen=True)
class Offer:
    node: Node
    gpus: int
    usd_per_hour: float


def worker_target(queue_depth: int, t_batch_h: float, target_drain_h: float, max_workers: int) -> int:
    """W = min(max_workers, ceil(Q * T_batch / target_drain_h))."""
    if queue_depth < 0 or max_workers < 1 or t_batch_h <= 0 or target_drain_h <= 0:
        raise ConfigError("invalid queue target inputs")
    if not all(math.isfinite(value) for value in (t_batch_h, target_drain_h)):
        raise ConfigError("queue target inputs must be finite")
    return min(max_workers, math.ceil(queue_depth * t_batch_h / target_drain_h))


def _validate_tiers(tiers: Sequence[str]) -> None:
    if not tiers or len(set(tiers)) != len(tiers) or any(tier not in ("spot", "secure") for tier in tiers):
        raise ConfigError("tier preference must contain unique spot/secure tiers")


def offers(nodes: Sequence[Node]) -> list[Offer]:
    """Only B300 1x/8x shapes, cheapest USD/GPU-hour within each tier."""
    result = []
    for node in nodes:
        if node.tier not in ("spot", "secure") or not node.gpu_type or "B300" not in node.gpu_type.upper():
            continue
        if node.free_gpus == 1:
            result.append(Offer(node, 1, node.usd_per_gpu_hour))
        elif node.free_gpus == 8 and node.splittable is False:
            result.append(Offer(node, 8, node.hourly_cost))
    return sorted(result, key=lambda offer: (offer.usd_per_hour / offer.gpus, offer.gpus != 1, offer.node.node))


def tiered_offers(nodes: Sequence[Node], tiers: Sequence[str]) -> list[Offer]:
    _validate_tiers(tiers)
    return [offer for tier in tiers for offer in offers(nodes) if offer.node.tier == tier]


def choose_offers(nodes: Sequence[Node], needed: int, *, active_workers: int,
                  active_usd_hour: float, config: Config) -> list[Offer]:
    chosen = []
    workers, cost = active_workers, active_usd_hour
    target = active_workers + needed
    for tier in config.tier_preference:
        available = [offer for offer in offers(nodes) if offer.node.tier == tier]
        fitting = [offer for offer in available if workers + offer.gpus <= config.max_workers
                   and check_budget(cost, offer.usd_per_hour, config.max_usd_per_hour).allowed]
        if not fitting:
            continue
        for offer in fitting:
            if workers >= target:
                break
            if workers + offer.gpus > config.max_workers:
                continue
            if not check_budget(cost, offer.usd_per_hour, config.max_usd_per_hour).allowed:
                continue
            chosen.append(offer)
            workers += offer.gpus
            cost += offer.usd_per_hour
        if chosen:
            break
    return chosen


def _timestamp(value: float) -> str:
    return datetime.datetime.fromtimestamp(value, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _seconds(value: str) -> float:
    try:
        parsed = datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    except (TypeError, ValueError) as exc:
        raise ConfigError("invalid lease expiry timestamp") from exc
    return parsed.timestamp()


class Autoscaler:
    def __init__(self, state_dir: str | Path, *, config: Config = Config(), provider=None,
                 notifier=None, clock: Callable[[], float] = time.time):
        self.directory = Path(state_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "autoscaler-state.json"
        self.config, self.provider, self.notifier, self.clock = config, provider, notifier, clock
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "schema": "sn120-liquid-autoscaler-v1", "pods": {}}
        if self.state.get("schema") != "sn120-liquid-autoscaler-v1" or not isinstance(self.state.get("pods"), dict):
            raise ConfigError("invalid liquid autoscaler ledger")
        self._lock = threading.RLock()

    def save(self):
        temporary = self.path.with_name(f".{self.path.name}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(self.state, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def _refresh(self):
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if state.get("schema") != "sn120-liquid-autoscaler-v1" or not isinstance(state.get("pods"), dict):
                raise ConfigError("invalid liquid autoscaler ledger")
            self.state = state

    def _transaction(self):
        """Serialize all local controllers/processes that share this ledger."""
        outer = self

        class Transaction:
            def __enter__(self):
                outer._lock.acquire()
                self.file = (outer.directory / "autoscaler.lock").open("a+")
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX)
                outer._refresh()
                return outer

            def __exit__(self, *exc):
                fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
                self.file.close()
                outer._lock.release()

        return Transaction()

    def _active(self):
        return {pod_id: pod for pod_id, pod in self.state["pods"].items() if pod["status"] in ACTIVE}

    def totals(self) -> tuple[int, float]:
        active = self._active().values()
        return (sum(int(pod["gpus"]) for pod in active),
                sum(float(pod["usd_per_hour"]) for pod in active))

    def _idle_or_expired(self, pod: Mapping[str, Any]) -> bool:
        if pod["status"] in ("idle", "release_failed"):
            return True
        return pod["status"] == "leased" and _seconds(pod["lease_expires_at"]) <= self.clock()

    def plan(self, queue_depth: int, nodes: Sequence[Node] = (), *, lambda_reg_h: float = 1.07,
             prod_rate_h: float = 2.0) -> dict[str, Any]:
        with self._lock:
            if queue_depth < 0 or not math.isfinite(lambda_reg_h) or not math.isfinite(prod_rate_h):
                raise ConfigError("invalid queue inflow rates or depth")
            workers, cost = self.totals()
            target = worker_target(queue_depth, self.config.t_batch_h, self.config.target_drain_h,
                                   self.config.max_workers)
            selected = choose_offers(nodes, max(0, target - workers), active_workers=workers,
                                     active_usd_hour=cost, config=self.config) if target > workers else []
            release = sorted(pod_id for pod_id, pod in self._active().items()
                             if workers > target and self._idle_or_expired(pod))
            drain_rate = workers / self.config.t_batch_h + prod_rate_h - lambda_reg_h
            return {"enabled": self.config.enabled, "queue_depth": queue_depth, "target_workers": target,
                    "active_workers": workers, "active_usd_per_hour": cost,
                    "steady_state_workers": max(0.0, (lambda_reg_h - prod_rate_h) * self.config.t_batch_h),
                    "target_drain_h": self.config.target_drain_h, "net_drain_rate_h": drain_rate,
                    "estimated_drain_h": queue_depth / drain_rate if drain_rate > 0 else None,
                    "rent": [{"node": offer.node.node, "gpus": offer.gpus, "usd_per_hour": offer.usd_per_hour,
                              "tier": offer.node.tier}
                             for offer in selected], "release": release}

    def _event(self, event: str, pod_id: str, pod: Mapping[str, Any]):
        record = {"at_utc": utc_now(self.clock), "event": event, "pod_id": pod_id,
                  "node": pod["node"], "to": DEVOPS,
                  "gpus": int(pod["gpus"]), "usd_per_hour": float(pod["usd_per_hour"]),
                  "tier": pod.get("tier", "spot")}
        for filename in ("rentals.jsonl", "notifications.jsonl"):
            with (self.directory / filename).open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        if self.notifier is not None:
            callback = getattr(self.notifier, "notify", self.notifier)
            callback(dict(record))

    def mark_leased(self, pod_id: str, *, lease_expires_at: str | None = None):
        with self._transaction():
            pod = self.state["pods"].get(pod_id)
            if pod is None or pod["status"] == "released":
                raise ConfigError("refusing to lease an ID outside the active autoscaler ledger")
            pod["status"] = "leased"
            pod["lease_expires_at"] = lease_expires_at or _timestamp(self.clock() + self.config.lease_ttl_s)
            self.save()

    def mark_idle(self, pod_id: str):
        with self._transaction():
            pod = self.state["pods"].get(pod_id)
            if pod is None or pod["status"] == "released":
                raise ConfigError("refusing to idle an ID outside the active autoscaler ledger")
            pod["status"] = "idle"
            pod["lease_expires_at"] = None
            self.save()

    def run(self, queue_depth: int, *, execute: bool = False) -> dict[str, Any]:
        if not self.config.enabled or not execute:
            raise ConfigError("autoscaler run requires enabled=true and --execute")
        if self.provider is None:
            raise ConfigError("autoscaler requires an injected provider")
        with self._transaction():
            workers, cost = self.totals()
            target = worker_target(queue_depth, self.config.t_batch_h, self.config.target_drain_h,
                                   self.config.max_workers)
            rented, released = [], []
            # Retain failed releases in the billable totals. Retry only exact
            # IDs already in this ledger; never discover or remove foreign pods.
            if workers > target:
                for pod_id, pod in sorted(self._active().items()):
                    if workers <= target:
                        break
                    if not self._idle_or_expired(pod):
                        continue
                    try:
                        self.provider.release(pod_id)
                    except Exception:
                        pod["status"] = "release_failed"
                        self.save()
                        raise
                    pod["status"] = "released"
                    pod["released_at"] = utc_now(self.clock)
                    self._event("released", pod_id, pod)
                    self.save()
                    released.append(pod_id)
                    workers -= int(pod["gpus"])
                    cost -= float(pod["usd_per_hour"])
            if workers < target:
                nodes = self.provider.nodes(tier_preference=self.config.tier_preference)
                for offer in choose_offers(nodes, target - workers, active_workers=workers,
                                           active_usd_hour=cost, config=self.config):
                    # Check immediately before each external side effect. The
                    # mutex makes concurrent local runs serialize at this cap.
                    if workers + offer.gpus > self.config.max_workers:
                        continue
                    if not check_budget(cost, offer.usd_per_hour, self.config.max_usd_per_hour).allowed:
                        continue
                    rental = self.provider.rent(offer.node, gpus=offer.gpus, name="sn120-liquid-autoscaler",
                                                ttl_s=self.config.lease_ttl_s)
                    pod_id = rental.get("id") if isinstance(rental, Mapping) else None
                    if not isinstance(pod_id, str) or not pod_id or any(char.isspace() for char in pod_id):
                        raise InfraError("rental did not return an exact pod ID")
                    if pod_id in self.state["pods"]:
                        raise InfraError("provider returned an autoscaler ledger ID twice")
                    pod = {"status": "idle", "node": offer.node.node, "gpus": offer.gpus,
                           "usd_per_hour": offer.usd_per_hour, "rented_at": utc_now(self.clock),
                           "lease_expires_at": None, "tier": offer.node.tier}
                    if isinstance(rental, Mapping):
                        pod["rental"] = dict(rental)
                    self.state["pods"][pod_id] = pod
                    # Durable exact ID precedes logging, notification or dispatch.
                    self.save()
                    self._event("rented", pod_id, pod)
                    rented.append(pod_id)
                    workers += offer.gpus
                    cost += offer.usd_per_hour
            return {"queue_depth": queue_depth, "target_workers": target, "active_workers": workers,
                    "active_usd_per_hour": cost, "rented": rented, "released": released}

    def release(self, pod_id: str, *, execute: bool = False):
        """Release one owned, idle/expired pod; foreign IDs are always refused."""
        if not self.config.enabled or not execute:
            raise ConfigError("release requires enabled=true and --execute")
        with self._transaction():
            if pod_id not in self._active():
                raise ConfigError("refusing to remove a foreign or non-active pod ID")
            pod = self.state["pods"][pod_id]
            if not self._idle_or_expired(pod):
                raise ConfigError("refusing to drain a pod in an unexpired lease")
            if self.provider is None:
                raise ConfigError("autoscaler requires an injected provider")
            self.provider.release(pod_id)
            pod["status"] = "released"
            pod["released_at"] = utc_now(self.clock)
            self._event("released", pod_id, pod)
            self.save()


def load_config(path: str | Path) -> Config:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("autoscaler config must be a JSON object")
    try:
        return Config(**data)
    except TypeError as exc:
        raise ConfigError("unknown or invalid autoscaler config") from exc


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.autoscaler", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, help="JSON Config; defaults to enabled=false")
        command.add_argument("--state-dir", required=True)
        command.add_argument("--queue-depth", type=int, required=True)
        if name == "run":
            command.add_argument("--execute", action="store_true")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    control = Autoscaler(args.state_dir, config=load_config(args.config), provider=CliProvider())
    result = control.plan(args.queue_depth) if args.command == "plan" else control.run(args.queue_depth, execute=args.execute)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
