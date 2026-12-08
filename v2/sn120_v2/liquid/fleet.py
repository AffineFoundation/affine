"""Small fleet bridge for liquid runtime; all provider effects stay in autoscaler."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .orchestrator import utc_now
from .orchestrator import _append_disappearance
from ..errors import ConfigError
from .alerts import AlertSink
from .autoscaler import Autoscaler
from .runtime import LiquidRuntime


class FleetManager:
    """One explicit fleet pass; no daemon, journal lock or weight writer."""

    def __init__(self, runtime: LiquidRuntime, *, autoscaler: Autoscaler,
                 alerts: AlertSink | None = None, provider=None,
                 clock: Callable[[], float] = time.time):
        self.runtime = runtime
        self.autoscaler = autoscaler
        self.alerts = alerts or AlertSink(runtime.directory, clock=clock)
        self.provider = provider
        self.clock = clock
        self.path = runtime.directory / "fleet-state.json"
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "schema": "sn120-liquid-fleet-v1", "alerted": []}
        if self.state.get("schema") != "sn120-liquid-fleet-v1":
            raise ConfigError("unrecognized liquid fleet state")

    def save(self) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def observe(self, live_pod_ids: Sequence[str]) -> list[str]:
        """Provider observation only. Never discover/remove unowned pod IDs."""
        live = set(live_pod_ids)
        disappeared = []
        for pod_id, pod in self.autoscaler.state["pods"].items():
            if pod.get("status") not in ("idle", "leased", "release_failed") or pod_id in live:
                continue
            requeued = self.runtime.coordinator.pod_disappeared(pod_id)
            for key in requeued:
                audit = self.runtime.audit.state["jobs"].get(key)
                if audit is not None:
                    attempts = self.runtime.coordinator.state["jobs"][key]["infra_attempts"]
                    audit.update(status="queued", infra_attempts=attempts, runner_id=None, pod_id=None)
            self.runtime.audit.save()
            pod["status"] = "disappeared"
            pod["disappeared_at_utc"] = utc_now(self.clock)
            self.autoscaler.save()
            event = "pod_disappeared_preempted" if pod.get("tier") == "spot" else "pod_disappeared"
            self.alerts.emit(event, pod_id=pod_id, detail={"requeued": requeued, "billing_stopped_verified": False})
            _append_disappearance(self.runtime.directory / "preemptions.jsonl", {
                "at_utc": pod["disappeared_at_utc"], "event": event, "pod_id": pod_id,
                "tier": pod.get("tier", ""), "requeued": requeued, "billing_stopped_verified": False})
            disappeared.append(pod_id)
        return disappeared

    def requeue_disappeared(self, live_pod_ids: Sequence[str]) -> dict[str, Any]:
        disappeared = self.observe(live_pod_ids)
        requeued = sum(row["status"] == "queued" and row.get("previous_worker", "").split(":", 1)[0] in disappeared
                       for row in self.runtime.coordinator.state["jobs"].values())
    def requeue_disappeared(self, live_pod_ids: Sequence[str]) -> dict[str, Any]:
        disappeared = self.observe(live_pod_ids)
        requeued = sum(row["status"] == "queued" and row.get("previous_worker", "").split(":", 1)[0] in disappeared
                       for row in self.runtime.coordinator.state["jobs"].values())
        return {"disappeared": disappeared, "requeued": requeued}

    def alert_failures(self) -> int:
        """Emit each terminal infrastructure alert once, with metadata only."""
        emitted = 0
        for key, row in sorted(self.runtime.coordinator.state["jobs"].items()):
            marker = row.get("previous_lease") or key
            if row["status"] != "infra_exhausted" or marker in self.state["alerted"]:
                continue
            self.alerts.emit("job_infra_exhausted", detail={"seat": key, "attempts": row["infra_attempts"]})
            audit = self.runtime.audit.state["jobs"].get(key)
            if audit is not None:
                audit.update(status="infra_exhausted", infra_attempts=row["infra_attempts"])
            self.state["alerted"].append(marker)
            emitted += 1
        if emitted:
            self.runtime.audit.save()
            self.save()
        return emitted

    def run_once(self, *, live_pod_ids: Sequence[str] | None = None,
                 execute: bool = False) -> dict[str, Any]:
        if execute and live_pod_ids is None:
            if self.provider is None:
                raise ConfigError("fleet provider observation requires an injected provider")
            live_pod_ids = self.provider.live_pod_ids()
        requeue = self.requeue_disappeared(live_pod_ids or ()) if live_pod_ids is not None else {
            "disappeared": [], "requeued": 0}
        queue = sum(row["status"] == "queued" for row in self.runtime.coordinator.state["jobs"].values())
        capacity = self.autoscaler.run(queue, execute=execute) if execute else self.autoscaler.plan(queue)
        return {**requeue, "alerts": self.alert_failures(), "capacity": capacity}
