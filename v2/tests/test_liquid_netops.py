"""Offline production netops tests: fake clocks, providers, and local paths."""
from __future__ import annotations

import json

import pytest

from sn120_v2.errors import ConfigError
from sn120_v2.liquid.netops import (
    ALERT_KINDS,
    DEFAULT_ALERT_DIR,
    DEFAULT_DEVOPS_PATH,
    DEFAULT_RENTAL_PATH,
    NOTICE_FIELDS,
    AlertMonitor,
    FleetConfig,
    FleetManager,
    ProductionFleet,
    TIER_PREFERENCE,
    node_target,
)
from sn120_v2.liquid.orchestrator import Node

T0 = 1_800_000_000.0


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


class Provider:
    def __init__(self, nodes):
        self._nodes = nodes
        self.rented = []
        self.released = []

    def nodes(self, *, tier_preference=("spot", "secure")):
        assert tier_preference == ("spot", "secure")
        return self._nodes

    def rent(self, node, *, gpus, name, ttl_s):
        pod_id = f"pod-{len(self.rented)}"
        self.rented.append((pod_id, node.node, gpus))
        return {"id": pod_id, "huid": f"huid-{len(self.rented) - 1}"}

    def release(self, pod_id):
        self.released.append(pod_id)


def node(name, price, *, secure=False):
    return Node(name, price / 8, 8, secure=secure, splittable=False,
                whole_node_usd_hour=price, gpu_type="NVIDIA B300")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_node_target_rounding_margin_minimum_and_hard_maximum():
    assert node_target(0) == 0
    assert node_target(1) == 1
    assert node_target(8) == 1
    assert node_target(9) == 2
    assert node_target(9, margin=1.2) == 2
    assert node_target(8, margin=1.1) == 2
    assert node_target(0, min_nodes=2) == 2
    assert node_target(10_000) == 16
    with pytest.raises(ConfigError):
        node_target(100, min_nodes=20, max_nodes=20)
    with pytest.raises(ConfigError):
        node_target(-1)
    with pytest.raises(ConfigError):
        node_target(1, margin=0)
    with pytest.raises(ConfigError):
        node_target(1, max_nodes=17)
    with pytest.raises(ConfigError):
        node_target(1, min_nodes=3, max_nodes=2)


def test_documented_defaults_and_disabled_execute_gates(tmp_path):
    assert DEFAULT_RENTAL_PATH.as_posix() == "/workspace/sn120-pooled-rollout/rentals.jsonl"
    assert DEFAULT_DEVOPS_PATH.as_posix() == "/var/tmp/sn120rt/runner/devops_events.jsonl"
    assert DEFAULT_ALERT_DIR.as_posix() == "/home/const/sn120-liquid/alerts"
    config = FleetConfig()
    assert (config.max_nodes, config.max_usd_per_hour) == (16, 520.0)
    assert ProductionFleet is FleetManager
    provider = Provider([node("spot", 20)])
    fleet = FleetManager(tmp_path / "disabled", provider=provider,
                         rental_path=tmp_path / "rentals", devops_path=tmp_path / "devops")
    with pytest.raises(ConfigError, match="enabled=true and --execute"):
        fleet.run(8, execute=True)
    fleet = FleetManager(tmp_path / "noexecute", config=FleetConfig(enabled=True), provider=provider,
                         rental_path=tmp_path / "rentals", devops_path=tmp_path / "devops")
    with pytest.raises(ConfigError, match="enabled=true and --execute"):
        fleet.run(8)
    assert provider.rented == []


def test_spot_then_secure_and_exact_notice_schema(tmp_path):
    assert TIER_PREFERENCE == ("spot", "secure")
    provider = Provider([node("secure", 16, secure=True), node("spot", 8)])
    fleet = FleetManager(tmp_path / "state", config=FleetConfig(enabled=True), provider=provider, clock=lambda: T0,
                         rental_path=tmp_path / "rentals.jsonl", devops_path=tmp_path / "devops.jsonl")
    assert fleet.run(8, execute=True)["rented"] == ["pod-0"]
    for path in (tmp_path / "rentals.jsonl", tmp_path / "devops.jsonl"):
        rows = read_jsonl(path)
        assert len(rows) == 1
        assert tuple(rows[0]) == tuple(sorted(NOTICE_FIELDS))
        assert set(rows[0]) == set(NOTICE_FIELDS)
        assert rows[0] == {
            "ts_utc": "2027-01-15T08:00:00Z", "event": "rented", "pod_id": "pod-0",
            "huid": "huid-0", "node": "spot", "tier": "spot", "usd_per_hour": 8.0,
            "purpose": "liquid-seat",
        }
    provider._nodes = [node("secure", 16, secure=True)]
    second = FleetManager(tmp_path / "second", config=FleetConfig(enabled=True), provider=provider, clock=lambda: T0,
                          rental_path=tmp_path / "second-rentals", devops_path=tmp_path / "second-devops")
    # The same whole-node policy supplies every role, including confirmations;
    # secure is used only when this listing has no spot capacity.
    second.run(16, execute=True)
    rows = read_jsonl(tmp_path / "second-rentals")
    assert [row["tier"] for row in rows] == ["secure"]
    assert rows[0]["purpose"] == "liquid-seat"


def test_budget_cap_is_inclusive_never_exceeded(tmp_path):
    provider = Provider([node(f"node-{index}", 130) for index in range(6)])
    fleet = FleetManager(tmp_path, config=FleetConfig(enabled=True), provider=provider,
                         rental_path=tmp_path / "r", devops_path=tmp_path / "d")
    result = fleet.run(8 * 6, execute=True)
    assert len(result["rented"]) == 4
    assert result["active_usd_per_hour"] == 520.0
    assert len(provider.rented) == 4
    capped = FleetManager(tmp_path / "capped", config=FleetConfig(enabled=True, max_usd_per_hour=7.99),
                          provider=Provider([node("expensive", 8)]),
                          rental_path=tmp_path / "cr", devops_path=tmp_path / "cd")
    assert capped.run(8, execute=True)["rented"] == []


def test_fractional_margin_min_nodes_and_partial_capacity_plan(tmp_path):
    provider = Provider([node(f"node-{index}", 1) for index in range(3)])
    fleet = FleetManager(tmp_path, config=FleetConfig(enabled=True, margin=0.5, min_nodes=1), provider=provider,
                         rental_path=tmp_path / "r", devops_path=tmp_path / "d")
    assert fleet.target(0) == 1
    assert fleet.target(17) == 2
    assert fleet.run(17, execute=True)["active_nodes"] == 2
    empty = FleetManager(tmp_path / "empty", config=FleetConfig(margin=0.5, min_nodes=1),
                         rental_path=tmp_path / "er", devops_path=tmp_path / "ed")
    assert empty.plan(17)["target_workers"] == 16


def test_release_notice_is_identical_in_both_records(tmp_path):
    provider = Provider([node("spot", 8)])
    fleet = FleetManager(tmp_path, config=FleetConfig(enabled=True), provider=provider, clock=lambda: T0,
                         rental_path=tmp_path / "r", devops_path=tmp_path / "d")
    pod_id = fleet.run(8, execute=True)["rented"][0]
    fleet.run(0, execute=True)
    assert provider.released == [pod_id]
    for path in (tmp_path / "r", tmp_path / "d"):
        rows = read_jsonl(path)
        assert [row["event"] for row in rows] == ["rented", "released"]
        assert all(set(row) == set(NOTICE_FIELDS) for row in rows)


def monitor(tmp_path, clock):
    return AlertMonitor(tmp_path / "alerts", clock=clock)


def healthy():
    return {"live_runners": ["runner"], "queue_depth": 0, "last_settlement_utc": T0,
            "rental_failed": False, "seats": [], "coordinator_heartbeat_utc": T0}


def active(monitor):
    return {row["kind"]: row for row in json.loads((monitor.directory / "ALERT.json").read_text())["active"]}


def test_no_live_runner_threshold_restart_dedup_and_clear(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    data = healthy()
    data.update(live_runners=[], coordinator_heartbeat_utc=clock.now)
    control.observe(data)
    clock.now += 600
    data["coordinator_heartbeat_utc"] = clock.now
    control.observe(data)
    assert "no_live_runner" not in active(control)
    clock.now += 1
    data["coordinator_heartbeat_utc"] = clock.now
    result = control.observe(data)
    assert result["breaches"] == ["no_live_runner"]
    since = active(control)["no_live_runner"]["since_utc"]
    restarted = monitor(tmp_path, clock)
    data["coordinator_heartbeat_utc"] = clock.now
    assert restarted.observe(data)["breaches"] == []
    assert active(restarted)["no_live_runner"]["since_utc"] == since
    assert len(read_jsonl(restarted.directory / "BREACH.jsonl")) == 1
    data["live_runners"] = ["new"]
    result = restarted.observe(data)
    assert result["cleared"] == ["no_live_runner"]
    assert active(restarted) == {}
    assert len(read_jsonl(restarted.directory / "BREACH.jsonl")) == 1


def test_queue_stall_requires_nonempty_and_survives_restart(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    data = healthy()
    data.update(queue_depth=1, last_settlement_utc=T0)
    control.observe(data)
    clock.now += 7200
    assert "queue_stalled" not in active(control)
    clock.now += 1
    control.observe(data)
    restarted = monitor(tmp_path, clock)
    assert "queue_stalled" in active(restarted)
    data["queue_depth"] = 0
    assert restarted.observe(data)["cleared"] == ["queue_stalled"]
    data.update(queue_depth=2, last_settlement_utc=clock.now)
    restarted.observe(data)
    clock.now += 7200
    assert "queue_stalled" not in active(restarted)


def test_missing_settlement_uses_persistent_nonempty_queue_onset(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    control.observe(live_runners=1, queue_depth=1, coordinator_heartbeat_utc=T0)
    clock.now += 7201
    restarted = monitor(tmp_path, clock)
    restarted.observe(live_runners=1, queue_depth=1, coordinator_heartbeat_utc=clock.now)
    assert "queue_stalled" in active(restarted)
    restarted.observe(live_runners=1, queue_depth=0, coordinator_heartbeat_utc=clock.now)
    assert active(restarted) == {}


def test_consecutive_rental_failures_reset_and_do_not_duplicate(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    data = healthy()
    for expected in (False, False, True):
        control.observe(data | {"rental_failed": True})
        assert ("rental_failures" in active(control)) is expected
    control.observe(data | {"rental_failed": True})
    assert len([row for row in read_jsonl(control.directory / "BREACH.jsonl")
                if row["kind"] == "rental_failures"]) == 1
    restarted = monitor(tmp_path, clock)
    assert "rental_failures" in active(restarted)
    restarted.observe(data | {"rental_failed": False})
    assert "rental_failures" not in active(restarted)
    for _ in range(2):
        restarted.observe(data | {"rental_failed": True})
    assert "rental_failures" not in active(restarted)
    restarted.observe(data | {"rental_failed": True})
    assert "rental_failures" in active(restarted)


def test_seat_stuck_strictly_beyond_four_expected_durations_and_clear(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    seat = {"seat_id": "seat-1", "alive": True, "started_utc": T0, "expected_duration_s": 100}
    data = healthy() | {"seats": [seat]}
    control.observe(data)
    clock.now += 400
    control.observe(data)
    assert "seat_stuck" not in active(control)
    clock.now += 1
    control.observe(data)
    detail = active(control)["seat_stuck"]["detail"]
    assert detail == {"stuck_seats": [{"seat_id": "seat-1", "expected_duration_s": 100}]}
    restarted = monitor(tmp_path, clock)
    assert "seat_stuck" in active(restarted)
    restarted.observe(data | {"seats": [seat | {"alive": False}]})
    assert "seat_stuck" not in active(restarted)


def test_coordinator_heartbeat_age_and_clear(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    data = healthy()
    control.observe(data)
    clock.now += 600
    assert "coordinator_heartbeat" not in active(control)
    clock.now += 1
    control.observe(data)
    assert "coordinator_heartbeat" in active(control)
    data["coordinator_heartbeat_utc"] = clock.now
    assert control.observe(data)["cleared"] == ["coordinator_heartbeat"]


def test_missing_heartbeat_onset_survives_restart(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    control.observe(live_runners=1)
    clock.now += 601
    restarted = monitor(tmp_path, clock)
    restarted.observe(live_runners=1)
    assert "coordinator_heartbeat" in active(restarted)


def test_heartbeat_written_every_loop_and_breach_schema_is_exact(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    control.observe(live_runners=1, coordinator_heartbeat_utc=T0)
    first = json.loads((control.directory / "heartbeat.json").read_text())
    clock.now += 10
    control.observe(live_runners=0, coordinator_heartbeat_utc=T0)
    second = json.loads((control.directory / "heartbeat.json").read_text())
    assert first["ts_utc"] != second["ts_utc"]
    assert second["active_kinds"] == []
    clock.now += 601
    result = control.observe(live_runners=0, coordinator_heartbeat_utc=clock.now)
    assert result["breaches"] == ["no_live_runner"]
    breach = read_jsonl(control.directory / "BREACH.jsonl")[0]
    assert set(breach) == {"ts_utc", "kind", "detail", "since_utc"}
    current = json.loads((control.directory / "ALERT.json").read_text())
    assert set(current) == {"ts_utc", "active"}
    assert set(current["active"][0]) == {"kind", "detail", "since_utc"}
    assert ALERT_KINDS == {"no_live_runner", "queue_stalled", "rental_failures", "seat_stuck", "coordinator_heartbeat"}


def test_all_alerts_clear_after_recovery_without_rewriting_breach_history(tmp_path):
    clock = Clock()
    control = monitor(tmp_path, clock)
    control.observe(live_runners=0, queue_depth=2, last_settlement_utc=T0,
                    rental_failed=True, coordinator_heartbeat_utc=T0)
    control.observe(live_runners=0, queue_depth=2, last_settlement_utc=T0,
                    rental_failed=True, coordinator_heartbeat_utc=T0)
    clock.now += 7201
    seat = {"seat_id": "s", "alive": True, "started_utc": T0, "expected_duration_s": 1}
    control.observe(live_runners=0, queue_depth=2, last_settlement_utc=T0,
                    rental_failed=True, coordinator_heartbeat_utc=T0, seats=[seat])
    assert set(active(control)) == ALERT_KINDS
    history = read_jsonl(control.directory / "BREACH.jsonl")
    assert {row["kind"] for row in history} == ALERT_KINDS
    result = control.observe(healthy() | {"last_settlement_utc": clock.now,
                                           "coordinator_heartbeat_utc": clock.now})
    assert set(result["cleared"]) == ALERT_KINDS
    assert active(control) == {}
    assert read_jsonl(control.directory / "BREACH.jsonl") == history
