"""Offline fleet bridge tests. No rentals, network, journal or weight writer."""
from __future__ import annotations

import json

from sn120_v2.liquid.alerts import AlertSink
from sn120_v2.liquid.autoscaler import Autoscaler, Config
from sn120_v2.liquid.coordinator import Coordinator, LocalWorkerTransport
from sn120_v2.liquid.fleet import FleetManager
from sn120_v2.liquid.orchestrator import Node
from sn120_v2.liquid.runtime import LiquidRuntime


class Clock:
    now = 1_800_000_000.0

    def __call__(self):
        return self.now


class Provider:
    def __init__(self):
        self.live = set()
        self.count = 0
        self.rentals = []

    def nodes(self, *, tier_preference=("spot", "secure")):
        return [Node("node", 1.0, 1, gpu_type="NVIDIA B300", secure=False)]

    def rent(self, node, *, gpus, name, ttl_s):
        self.count += 1
        pod_id = f"pod-{self.count}"
        self.live.add(pod_id)
        self.rentals.append(pod_id)
        return {"id": pod_id}

    def release(self, pod_id):
        self.live.remove(pod_id)

    def live_pod_ids(self):
        return tuple(sorted(self.live))


def runtime(tmp_path, clock):
    return LiquidRuntime(tmp_path, transport=LocalWorkerTransport(tmp_path / "remote"),
                         pool=None, signer=None, clock=clock)


def test_fleet_observation_fences_pod_and_records_idempotent_alerts(tmp_path, build):
    from test_liquid_coordinator import make_job
    clock = Clock()
    control = runtime(tmp_path, clock)
    job = make_job(tmp_path, build)
    control.enqueue([job])
    assert control.lease("pod-a:0") is not None
    pod = {"status": "leased", "gpus": 1, "usd_per_hour": 1.0, "node": "node", "tier": "spot"}
    autoscaler = Autoscaler(tmp_path, config=Config(), clock=clock)
    autoscaler.state["pods"]["pod-a"] = pod
    autoscaler.save()
    events = []
    fleet = FleetManager(control, autoscaler=autoscaler, alerts=AlertSink(tmp_path, notifier=events.append, clock=clock),
                         clock=clock)
    assert fleet.run_once(live_pod_ids=()) == {
        "disappeared": ["pod-a"], "requeued": 1, "alerts": 0,
        "capacity": fleet.autoscaler.plan(1)}
    assert next(iter(control.coordinator.state["jobs"].values()))["status"] == "queued"
    assert fleet.run_once(live_pod_ids=())["requeued"] == 0
    rows = [json.loads(line) for line in (tmp_path / "notifications.jsonl").read_text().splitlines()]
    assert [row["event"] for row in rows] == ["pod_disappeared_preempted"]
    assert all(row["detail"]["billing_stopped_verified"] is False for row in rows)
    preemption = json.loads((tmp_path / "preemptions.jsonl").read_text())
    assert preemption["billing_stopped_verified"] is False
    resumed = FleetManager(control, autoscaler=autoscaler, clock=clock)
    assert resumed.run_once(live_pod_ids=())["requeued"] == 0
    assert control.audit.state["jobs"][next(iter(control.audit.state["jobs"]))]["status"] == "queued"


def test_fleet_disabled_capacity_is_dry_run_and_execute_uses_provider(tmp_path):
    clock = Clock()
    control = runtime(tmp_path, clock)
    provider = Provider()
    autoscaler = Autoscaler(tmp_path, config=Config(enabled=True, max_workers=1), provider=provider, clock=clock)
    fleet = FleetManager(control, autoscaler=autoscaler, provider=provider, clock=clock)
    assert fleet.run_once()["capacity"]["enabled"] is True
    assert not provider.rentals
    # Coordinator rows are sufficient to size capacity; no job contents are logged.
    for index in range(3):
        control.coordinator.state["jobs"][f"seat-{index}"] = {"status": "queued"}
    assert fleet.run_once(execute=True)["capacity"]["rented"] == ["pod-1"]
    assert fleet.run_once(execute=True)["capacity"]["rented"] == []
    assert provider.rentals == ["pod-1"]


def test_infra_exhaustion_alert_is_durable_once(tmp_path, build):
    from test_liquid_coordinator import make_job
    clock = Clock()
    control = runtime(tmp_path, clock)
    control.enqueue([make_job(tmp_path, build)])
    control.lease("pod-a:0")
    clock.now += 1_000
    control.coordinator.reconcile()
    control.lease("pod-a:0")
    clock.now += 1_000
    control.coordinator.reconcile()
    control.lease("pod-a:0")
    clock.now += 1_000
    control.coordinator.reconcile()
    autoscaler = Autoscaler(tmp_path, clock=clock)
    fleet = FleetManager(control, autoscaler=autoscaler, clock=clock)
    assert fleet.alert_failures() == 1
    assert fleet.alert_failures() == 0
    resumed = FleetManager(control, autoscaler=autoscaler, clock=clock)
    assert resumed.alert_failures() == 0
    row = json.loads((tmp_path / "notifications.jsonl").read_text())
    assert row["event"] == "job_infra_exhausted"
    assert set(row["detail"]) == {"seat", "attempts"}
