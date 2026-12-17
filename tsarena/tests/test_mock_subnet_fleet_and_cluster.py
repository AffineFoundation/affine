"""Tests for MockSandboxFleet and MockEvalCluster."""

from __future__ import annotations

import asyncio

import pytest

from tsarena.envs import (
    FleetManifestProtocol,
    PreemptedError,
    SandboxFleetProtocol,
    SandboxLost,
)
from tsarena.mock_subnet import (
    MockEvalCluster,
    MockSandboxFleet,
    SimClock,
    create_rate_per_s,
    generate_synthetic_lora,
    make_profile,
)


def test_mock_fleet_protocol_and_create_rate_curve() -> None:
    fleet = MockSandboxFleet()
    assert isinstance(fleet, SandboxFleetProtocol)
    assert isinstance(fleet, FleetManifestProtocol)

    assert pytest.approx(create_rate_per_s(0), abs=1e-6) == 15.5
    assert pytest.approx(create_rate_per_s(128), abs=1e-6) == 15.5
    assert pytest.approx(create_rate_per_s(2048), abs=1e-6) == 5.3
    assert 5.3 < create_rate_per_s(1024) < 15.5


def test_mock_fleet_cache_first_manifest_gc_precreate_and_leaks() -> None:
    async def _run() -> None:
        clock = SimClock()
        fleet = MockSandboxFleet(num_eval_pods=3, num_grading_pods=2, image_replicas=2, clock=clock)
        try:
            # Push manifest with img-a (now) and img-b (next) -> 2 replicas each on eval & grading
            res1 = await fleet.push_manifest(1, ["img-a"], ["img-b"])
            assert res1["pulled"] == 8  # 2 images * 2 replicas * 2 roles
            assert res1["evicted"] == 0
            assert fleet.catalog_heartbeats == 1

            # Minimum-movement check: pushing img-b (now) and img-c (next) keeps img-b in place and GCs img-a
            res2 = await fleet.push_manifest(2, ["img-b"], ["img-c"])
            assert res2["pulled"] == 4  # only img-c needs pulling (2 eval + 2 grading)
            assert res2["evicted"] == 4  # img-a evicted on 2 eval + 2 grading pods
            assert fleet.gc_evictions == 4

            # Pre-create warm containers on grading lane
            created = await fleet.pre_create("img-b", 2, lane="grading")
            assert created == 2
            async with fleet.sandbox("img-b", "t-grade", priority="grading") as h_grade:
                assert h_grade.pod_id.startswith("grade-pod-")
                assert fleet.warm_hits == 1
                assert fleet.cache_hits == 1
                assert fleet.cold_pulls == 0

            # Cold pull fallback on uncached image
            async with fleet.sandbox("img-cold", "t-eval", priority="eval") as h_eval:
                assert h_eval.pod_id.startswith("eval-pod-")
                assert fleet.cold_pulls == 1

            # Zero leaked containers
            st = fleet.status()
            assert st["live_containers"] == 0
            assert st["leaked_containers"] == 0
            assert st["acquired_total"] == st["released_total"] == 2
        finally:
            clock.close()

    asyncio.run(_run())


def test_mock_fleet_preemption_and_pod_kill() -> None:
    async def _run() -> None:
        clock = SimClock()
        # Tiny eval pod (capacity=1) so eval MUST preempt generator
        fleet = MockSandboxFleet(
            num_eval_pods=1,
            num_grading_pods=1,
            pod_max_containers=1,
            clock=clock,
            pod_recovery_s=5.0,
        )
        try:
            preempted_ids: list[str] = []
            h_gen = await fleet.acquire(
                "img-1", "gen-task", priority="generator", on_preempt=lambda h: preempted_ids.append(h.handle_id)
            )
            h_eval = await fleet.acquire("img-1", "eval-task", priority="eval")
            assert h_gen.preempted is True
            assert preempted_ids == [h_gen.handle_id]
            assert fleet.preemptions == 1

            with pytest.raises(PreemptedError):
                await fleet.exec(h_gen, "echo hi")

            await fleet.release(h_gen)

            # Kill eval pod -> exec on h_eval raises SandboxLost
            fleet.kill_pod(h_eval.pod_id)
            with pytest.raises(SandboxLost):
                await fleet.exec(h_eval, "echo hi")
            await fleet.release(h_eval)

            assert fleet.status()["leaked_containers"] == 0
        finally:
            clock.close()

    asyncio.run(_run())


def test_mock_cluster_sharding_sticky_routing_restart_and_sleep_reload() -> None:
    async def _run() -> None:
        clock = SimClock()
        cluster = MockEvalCluster(
            num_boxes=2,
            gpus_per_box=8,
            max_loras_per_gpu=8,
            engine_restart_s=10.0,
            sleep_reload_s=21.8,
            seed=123,
            clock=clock,
        )
        try:
            # Test K=24 -> 12 per box -> split across GPU groups so every GPU holds <= 8 LoRAs
            bundles = [
                generate_synthetic_lora(
                    bundle_id=f"s-{i}",
                    hotkey=f"hk-{i}",
                    registration_id=f"reg-{i}",
                    seed=i + 1,
                    profile=make_profile("strong_overall"),
                )
                for i in range(24)
            ]
            shards = cluster.load_epoch_seats(bundles)
            assert len(shards["box-0"]) == 12
            assert len(shards["box-1"]) == 12
            for eng in cluster.engines.values():
                assert len(eng.loaded_loras) <= 8

            # Sticky routing: all turns of one rollout_id hit the exact same engine
            r0 = await cluster.generate("s-0", "p", rollout_id="r-sticky", family="swe", turn=0)
            r1 = await cluster.generate("s-0", "p", rollout_id="r-sticky", family="swe", turn=1)
            assert r0.engine_id == r1.engine_id

            # Simulated engine restart: turn waits for restart on the SAME engine
            t_before = clock.now
            cluster.trigger_engine_restart(r0.engine_id)
            r2 = await cluster.generate("s-0", "p", rollout_id="r-sticky", family="swe", turn=2)
            assert r2.engine_id == r0.engine_id
            assert clock.now - t_before >= 10.0

            # sleep_reload king swap (~21.8 s)
            t_swap = clock.now
            dur = await cluster.sleep_reload_king("s-0")
            assert pytest.approx(dur, abs=1e-6) == 21.8
            assert clock.now - t_swap >= 21.8
            assert cluster.current_king_id == "s-0"
            assert cluster.king_swaps == 1
        finally:
            clock.close()

    asyncio.run(_run())
