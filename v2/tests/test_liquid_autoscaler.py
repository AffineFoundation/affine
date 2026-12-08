"""CPU-only liquid autoscaler tests; all rentals and notifications are fake."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from sn120_v2.errors import ConfigError
from sn120_v2.liquid.autoscaler import Autoscaler, Config, choose_offers, offers, worker_target
from sn120_v2.liquid.orchestrator import Node


class Provider:
    def __init__(self, nodes):
        self._nodes = nodes
        self.rented, self.released, self.live = [], [], set()
        self.lock = threading.Lock()

    def nodes(self, secure=None, *, tier_preference=("spot", "secure")):
        return self._nodes

    def rent(self, node, *, gpus, name, ttl_s):
        with self.lock:
            pod_id = f"own-{len(self.rented)}"
            self.rented.append((pod_id, node.node, gpus))
            self.live.add(pod_id)
            return {"id": pod_id}

    def release(self, pod_id):
        assert pod_id in self.live
        self.released.append(pod_id)
        self.live.remove(pod_id)


class Notifier:
    def __init__(self):
        self.events = []

    def notify(self, event):
        self.events.append(event)


def one(name="one", price=1.0):
    return Node(name, price, 1, gpu_type="NVIDIA B300")


def eight(name="eight", price=8.0):
    return Node(name, price / 8, 8, splittable=False, whole_node_usd_hour=price, gpu_type="NVIDIA B300")


def test_disabled_and_execute_are_independent_required_gates(tmp_path):
    provider = Provider([one()])
    for config, execute in ((Config(), True), (Config(enabled=True), False), (Config(), False)):
        control = Autoscaler(tmp_path / f"{config.enabled}-{execute}", config=config, provider=provider)
        with pytest.raises(ConfigError, match="enabled=true and --execute"):
            control.run(100, execute=execute)
    assert not provider.rented


def test_queue_formula_and_worker_cap():
    assert worker_target(5, 1.2, 2, 32) == 3
    assert worker_target(1000, 2, 1, 8) == 8
    assert worker_target(0, 2, 1, 8) == 0


def test_spot_first_then_secure_fallback_and_tier_events(tmp_path):
    spot = Node("spot", 2, 8, secure=False, splittable=False, whole_node_usd_hour=16, gpu_type="NVIDIA B300")
    secure = eight("secure", 8)
    config = Config(enabled=True, max_workers=8)
    selected = choose_offers([secure, spot], 8, active_workers=0, active_usd_hour=0, config=config)
    assert [offer.node.node for offer in selected] == ["spot"]
    provider = Provider([secure, spot])
    control = Autoscaler(tmp_path, config=config, provider=provider)
    assert control.run(8, execute=True)["rented"] == ["own-0"]
    assert json.loads((tmp_path / "rentals.jsonl").read_text())["tier"] == "spot"
    control.mark_leased("own-0", lease_expires_at="2027-01-15T08:00:00Z")
    control.clock = lambda: 1_800_000_001
    assert control.run(0, execute=True)["released"] == ["own-0"]
    provider._nodes = [secure]
    assert choose_offers(provider.nodes(), 8, active_workers=0, active_usd_hour=0, config=config)[0].node.tier == "secure"
    assert Config().tier_preference == ("spot", "secure")


def test_secure_1x_8x_cheapest_gpu_hour_and_tie_prefers_1x():
    foreign = Node("foreign", 0.01, 1, secure=False, gpu_type="NVIDIA B300")
    assert offers([eight(price=8), one(price=1)]) == offers([one(), eight(price=8)])
    with pytest.raises(ConfigError, match="B300"):
        Node("h200", 0.01, 1, gpu_type="NVIDIA H200")
    selected = choose_offers([eight(price=8), one(price=2)], 4,
                             active_workers=0, active_usd_hour=0, config=Config(max_workers=8))
    assert [(offer.gpus, offer.node.node) for offer in selected] == [(8, "eight")]
    assert choose_offers([eight(price=8)], 4, active_workers=0, active_usd_hour=0,
                         config=Config(max_workers=4)) == []


def test_concurrent_runs_include_all_inflight_rentals_in_both_caps(tmp_path):
    provider = Provider([one(str(i)) for i in range(20)])
    controls = [Autoscaler(tmp_path, config=Config(enabled=True, max_workers=4, max_usd_per_hour=4), provider=provider)
                for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda control: control.run(100, execute=True), controls))
    assert len(provider.rented) == 4
    assert len(set(provider.live)) == 4
    assert all(control.totals() == (4, 4.0) for control in controls)
    assert sum(len(result["rented"]) for result in results) == 4


def test_preflight_cap_skips_unaffordable_offer_without_renting(tmp_path):
    provider = Provider([eight(price=8)])
    control = Autoscaler(tmp_path, config=Config(enabled=True, max_workers=8, max_usd_per_hour=7.99), provider=provider)
    assert control.run(8, execute=True)["rented"] == []
    assert provider.rented == []


def test_foreign_id_is_never_removed_and_unexpired_lease_is_pinned(tmp_path):
    provider = Provider([one()])
    control = Autoscaler(tmp_path, config=Config(enabled=True), provider=provider, clock=lambda: 1_800_000_000)
    own = control.run(1, execute=True)["rented"][0]
    control.mark_leased(own)
    with pytest.raises(ConfigError, match="foreign"):
        control.release("foreign", execute=True)
    with pytest.raises(ConfigError, match="unexpired"):
        control.release(own, execute=True)
    assert control.run(0, execute=True)["released"] == []
    assert provider.released == []
    control.clock = lambda: 1_800_000_000 + control.config.lease_ttl_s
    control.release(own, execute=True)
    assert provider.released == [own]


def test_idle_downscale_logs_and_notifies_exact_rent_and_release(tmp_path):
    notifier = Notifier()
    provider = Provider([one("a"), one("b")])
    control = Autoscaler(tmp_path, config=Config(enabled=True, target_drain_h=0.5), provider=provider, notifier=notifier,
                         clock=lambda: 1_800_000_000)
    rented = control.run(2, execute=True)["rented"]
    control.mark_leased(rented[0])
    result = control.run(0, execute=True)
    assert result["released"] == [rented[1]]
    assert provider.released == [rented[1]]
    assert [event["event"] for event in notifier.events] == ["rented", "rented", "released"]
    assert all(event["to"] == "devops:452a1cfd-9bb2-42a8-b0ed-96af482b202b" for event in notifier.events)
    assert all(event["at_utc"] == "2027-01-15T08:00:00Z" for event in notifier.events)
    for filename, count in (("rentals.jsonl", 3), ("notifications.jsonl", 3)):
        rows = [json.loads(line) for line in (tmp_path / filename).read_text().splitlines()]
        assert len(rows) == count
        assert {row["pod_id"] for row in rows} == set(rented)
