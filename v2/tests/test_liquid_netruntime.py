"""Persistent liquid adapter tests; synthetic bytes and in-memory SSH only."""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

import pytest

from sn120_v2.canonical import canonical_json, sha256_hex, manifest_digest
from sn120_v2.anchors import gate_draw
from sn120_v2.headlog import apply_lora, lora_ref
from sn120_v2 import layout
from sn120_v2.errors import ConfigError, InfraError
from sn120_v2.irt import IRTSampler
from sn120_v2.journal import Journal
from sn120_v2.liquid.net import NetworkCoordinator
from sn120_v2.liquid.netruntime import (JournalWorkers, LIQUID_PHASE, NetworkRuntime,
                                        NodeBootstrap, load_dry_nodes, liquid_job, rental_ssh)
from sn120_v2.liquid.runner import cleanup, draw_for_job
from sn120_v2.liquid.schema import Job, ResultRecord
from sn120_v2.params import Params
from sn120_v2.state import GENESIS, PARAMS_SET, REGISTRATIONS_SYNCED
from sn120_v2.types import HeadManifest, Entry, FrozenBatch

from test_liquid_net import bootstrap


class MemoryChannel:
    def __init__(self, root: Path):
        self.root = root
        self.commands = []
        self.reads = []

    def path(self, value):
        return self.root / PurePosixPath(value).relative_to("/")

    def put_bytes(self, pod_id, path, raw):
        target = self.path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, target)

    def put_json(self, pod_id, path, document):
        self.put_bytes(pod_id, path, canonical_json(document) + b"\n")

    def read_bytes(self, pod_id, path):
        self.reads.append(path)
        try:
            return self.path(path).read_bytes()
        except FileNotFoundError:
            return None

    def read_json(self, pod_id, path):
        raw = self.read_bytes(pod_id, path)
        return json.loads(raw) if raw else None

    def list_files(self, pod_id, path):
        return [path.name for path in self.path(path).glob("*.json")]

    def remove(self, pod_id, path):
        self.path(path).unlink(missing_ok=True)

    def remote(self, command, timeout=7200):
        self.commands.append(command)
        return ""


class Stack:
    def __init__(self, tmp_path, build):
        self.sampler = IRTSampler([f"task-{i:04d}" for i in range(4000)], build.params())
        self.store = type("Store", (), {"get": lambda self, key: b"synthetic batch"})()
        self.chain = None
        self.admission = None
        self.folder = None
        self.publisher = None
        self.pool = None
        self.prompt_pool = None
        self.head = None
        self.entropy = None
        self.entropy_now = None


def control(tmp_path, build, *, n_tasks=8):
    path, journal, state = bootstrap(tmp_path, build, registrations=1)
    if n_tasks != 8:
        journal.append(PARAMS_SET, {"params": build.params(n_tasks=n_tasks).to_dict()}, 101)
    entry = next(iter(state.queue.values()))
    raw = b"synthetic batch"
    entry = dataclasses.replace(entry, batch=dataclasses.replace(entry.batch, batch_sha256=sha256_hex(raw)))
    network = NetworkCoordinator(journal, random_bytes=lambda n: b"x" * n, clock=lambda: 1000.0)
    seat_id = network.open_seat(entry, block_hash="a" * 64)
    return network, seat_id


def test_first_dispatch_uses_seat_draw_and_survives_restart(tmp_path, build):
    network, seat_id = control(tmp_path, build)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0"], channels={"node-a": channel},
                             remote_root="/var/lib/sn120/liquid", lease_ttl_s=600, vllm_version="test-vllm")
    assert workers.dispatch("node-a:0")
    lease = network.state.liquid_seats[seat_id]
    delivered = Job.from_dict(channel.read_json("node-a", f"/var/lib/sn120/liquid/node-a:0/inbox/{lease['lease_id']}.json")["job"])
    draw = draw_for_job(delivered, network.state.params)
    assert delivered.task_start == 0 and delivered.task_stop == 2000
    assert len(draw.task_ids) == 2000
    assert set(delivered.task_schedule) == set(draw.task_ids)
    assert delivered.round_seed == network.state.liquid_seats[seat_id]["round_seed"]
    assert delivered.pod_id == "node-a"
    # A second adapter does not lease again or construct a different schedule.
    resumed = JournalWorkers(network, stack, workers=["node-a:0"], channels={"node-a": channel},
                             remote_root="/var/lib/sn120/liquid",
                             lease_ttl_s=600, vllm_version="test-vllm")
    assert resumed._job(lease["lease_id"]) == delivered
    assert not resumed.dispatch("node-a:0")  # no second lease for a busy GPU
    assert network.state.liquid_seats[seat_id]["lease_seq"] == 1
    assert workers.pool_sequences == {}


def test_central_box_leases_are_qualified_bounded_and_not_challengers(tmp_path, build):
    from sn120_v2.liquid.kingbox import BOX_RUNNER
    network, seat_id = control(tmp_path / "state", build, n_tasks=8)
    channel = MemoryChannel(tmp_path / "remote")
    names = [f"golden-orbit-6e:{gpu}" for gpu in range(8)] + ["node-a:0"]
    channels = {name.rsplit(":", 1)[0]: channel for name in names}
    with pytest.raises(ConfigError, match="qualified throughput"):
        JournalWorkers(network, Stack(tmp_path, build), workers=names, channels=channels,
                       box_enabled=True, box_workers=names[:8])
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=names, channels=channels,
                             vllm_version="test", clock=lambda: 1796774400.0,
                             box_enabled=True, box_workers=names[:8],
                             box_qualification={"rollouts_per_s": 3.15, "scorer_wall_s": 13500,
                                                "independent_coverage": 1})
    assert all(workers.dispatch(worker) for worker in names[:8])
    jobs = [workers._job(f"box-{worker}-1796774400-1") for worker in names[:8]]
    assert [job.king_task_ids for job in jobs] == [jobs[0].task_schedule[i::8] for i in range(8)]
    assert [job.king_sample_start for job in jobs] == list(range(0, 256, 32))
    assert JournalWorkers(network, Stack(tmp_path, build), workers=names, channels=channels,
                          vllm_version="test", clock=lambda: 1796774400.0,
                          box_enabled=True, box_workers=names[:8],
                          box_qualification={"rollouts_per_s": 3.15, "scorer_wall_s": 13500,
                                             "independent_coverage": 1}
                          )._allocate_king_samples(king_samples_per_task=8, king_max_depth=32) == 256
    assert jobs[0].task_schedule != workers.schedule
    assert all(job.runner_id == BOX_RUNNER and job.king_mode == "box" and job.execution_role == "king"
               for job in jobs)
    assert all(job.pod_id == "golden-orbit-6e" and job.king_max_depth == 32 for job in jobs)
    assert not any(job.evidence_contract or job.head_links_path for job in jobs)
    assert workers.dispatch("node-a:0")  # the challenger uses a separate GPU seat
    challenger = workers._job(network.state.liquid_seats[seat_id]["lease_id"])
    assert challenger.king_mode == "pooled"
    assert challenger.king_sample_start == 256
    assert all(not workers._dispatch_king(worker) for worker in names[:8])
    assert not workers._dispatch_king("node-a:0")
    workers.king_leases[next(iter(workers.king_leases))]["expires_at"] = 0.0
    assert not workers._dispatch_box("golden-orbit-6e:0")  # no hourly duplicate lease
    message = {"lease_id": jobs[0].runner_id, "sequence": 0, "rows": []}
    assert not workers.pool_exchange("node-a:0", message)
    lease_id = next(iter(workers.king_leases))
    workers.king_leases[lease_id]["lease"]["head"] = "0" * 64
    assert not workers.pool_exchange("golden-orbit-6e:0", {"lease_id": lease_id, "sequence": 0, "rows": []})
    assert not workers._heartbeat_king("golden-orbit-6e:0", lease_id)


def test_box_only_requires_current_frontier_and_independent_coverage(tmp_path, build):
    from sn120_v2.liquid.kingbox import BOX_RUNNER
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, sampling_params_digest
    network, seat_id = control(tmp_path, build, n_tasks=4000)
    network.pool_root = tmp_path / "pool"
    network.pool_identity = lambda state: PoolIdentity(
        state.head.version_id, sampling_params_digest(state.params), "test", install_digest(), state.head.base_hash)
    network._refresh_pool()
    assert network.lease_next("node-a:0")
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=["golden-orbit-6e:0", "node-a:0"],
                             channels={"golden-orbit-6e": MemoryChannel(tmp_path / "remote"),
                                       "node-a": MemoryChannel(tmp_path / "remote")},
                             vllm_version="test", box_enabled=True, box_workers=["golden-orbit-6e:0"],
                             box_qualification={"rollouts_per_s": 3.15, "scorer_wall_s": 13500,
                                                "independent_coverage": 1})
    identity = PoolIdentity(network.state.head.version_id, sampling_params_digest(network.state.params),
                            "test", install_digest(), network.state.head.base_hash)
    from sn120_v2.irt import draw_from_snapshot
    seat = network.state.liquid_seats[seat_id]
    tasks = network.schedule(draw_from_snapshot(workers.snapshot, seat["round_seed"], 2000).task_ids)[:2]
    local = [PoolSample(task, sample, 1.0, 17, False, *dataclasses.astuple(identity)[:4],
                        "golden-orbit-6e", BOX_RUNNER, identity.weights_sha256)
             for task in tasks for sample in range(8)]
    network.pool.publish(local, pod_id="golden-orbit-6e", runner_id=BOX_RUNNER)
    assert not workers._box_coverage_ready()
    assert not workers.dispatch("node-a:0")
    assert network.state.liquid_seats[seat_id]["status"] == "leased"
    independent = [dataclasses.replace(row, sample_idx=row.sample_idx + 32,
                                       pod_id="measurement-pod", runner_id="independent")
                   for row in local]
    network.pool.publish(independent, pod_id="measurement-pod", runner_id="independent")
    assert not workers._box_coverage_ready()
    assert network.heartbeat("node-a:0", network.state.liquid_seats[seat_id]["lease_id"],
                             progress={"challenger_frontier": 1})
    network._refresh_pool()
    assert network.state.liquid_seats[seat_id]["challenger_frontier"] == 1
    assert workers._gate_schedule(network.state.liquid_seats[seat_id])[:2] == tasks
    assert workers.network.state.liquid_seats[seat_id]["challenger_frontier"] == 1
    assert workers._box_coverage_ready()
    assert workers._box_coverage_ready()
    assert workers._make_job({**network.state.liquid_seats[seat_id], "task_stop": 2000},
                             network.state.liquid_seats[seat_id], pod_id="node-a").king_mode == "box"


def test_kingbox_dispatch_uses_pod_bank_and_add_node_copies_it_first(tmp_path, build):
    from sn120_v2.liquid.kingstream import head_bank_name
    network, seat_id = control(tmp_path / "state", build)
    channel = MemoryChannel(tmp_path / "remote")
    source = tmp_path / "av-banks" / head_bank_name(network.state.head.version_id)
    source.parent.mkdir()
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel},
                             remote_root="/var/lib/sn120/liquid", vllm_version="test",
                             king_bank_dir=source.parent)
    seat = network.state.liquid_seats[seat_id]
    lease = {**seat, "task_start": 0, "task_stop": 2000}
    assert workers._current_bank_path() is None
    assert workers._make_job(lease, seat, pod_id="node-b").king_mode == "pooled"
    source.write_bytes(b'{"synthetic": "bank"}\n')
    job = workers._make_job(lease, seat, pod_id="node-b")
    remote_bank = f"/root/liq/kingbank/{source.name}"
    assert job.king_mode == "kingbox" and job.king_bank_path == remote_bank
    assert job.king_pool_min_pods == 1
    node = NodeBootstrap(channel, pod_id="node-b", source=tmp_path, freeze=tmp_path / "freeze",
                         reserve=tmp_path, current_bank=source)
    node.worker = lambda gpu: channel.commands.append(f"start:{gpu}") or f"pid:{gpu}"
    assert len(node.ensure(bootstrap=False)) == 8
    assert channel.read_bytes("node-b", remote_bank) == source.read_bytes()
    assert channel.commands[1:] == ["start:0", "start:1", "start:2", "start:3",
                                "start:4", "start:5", "start:6", "start:7"]
    original_put = channel.put_bytes
    channel.put_bytes = lambda pod, path, raw: original_put(pod, path, b"corrupt")
    with pytest.raises(ConfigError, match="verification"):
        node.ensure(bootstrap=False)
    assert channel.commands[-1] == "start:7"  # no new worker starts after a bad bank
    channel.put_bytes = original_put
    workers.bootstrap = lambda pod, ssh: NodeBootstrap(ssh, pod_id=pod, source=tmp_path,
                                                       freeze=tmp_path / "freeze", reserve=tmp_path)
    assert workers.distribute_current_bank()
    assert channel.read_bytes("node-a", remote_bank) == source.read_bytes()
    assert channel.read_bytes("node-b", remote_bank) == source.read_bytes()


def test_king_box_launch_uses_separate_ports_and_reported_evidence(tmp_path, monkeypatch):
    channel = MemoryChannel(tmp_path / "remote")
    node = NodeBootstrap(channel, pod_id="golden-orbit-6e", source=tmp_path,
                         freeze=tmp_path / "freeze", reserve=tmp_path)
    node.worker(3, king_box_port=9103, generator_root="/srv/generator")
    assert "SN120_KING_BOX_PORT=9103" in channel.commands[-1]
    assert "SN120_GENERATOR_ROOT=/srv/generator" in channel.commands[-1]
    assert "SN120_LIQUID_PHYSICAL_GPU=3" in channel.commands[-1]
    monkeypatch.setenv("SN120_LIQUID_PHYSICAL_GPU", "3")
    monkeypatch.setenv("SN120_KING_BOX_PORT", "9103")
    from sn120_v2.liquid.worker import worker_evidence
    job = type("CentralJob", (), {"execution_role": "king", "king_mode": "box"})()
    assert worker_evidence(job) == {"physical_gpu": 3, "vllm_first_port": 9103}


def test_exact_range_schedule_is_not_a_permutation_of_another_slice(tmp_path, build):
    network, seat_id = control(tmp_path, build)
    lease = network.lease_next("node-a:0", expected_duration_s=600)
    seat = network.state.liquid_seats[seat_id]
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=["node-a:0"],
                             channels={"node-a": MemoryChannel(tmp_path / "remote")}, remote_root="/var/lib/sn120/liquid", vllm_version="test")
    job = workers._make_job(lease, seat, pod_id="node-a")
    full = workers.snapshot
    from sn120_v2.irt import draw_from_snapshot
    expected = draw_from_snapshot(full, seat["round_seed"], 2000)
    assert job.task_schedule == network.schedule(expected.task_ids)


def test_dedicated_king_covers_prefix_persists_and_never_settles(tmp_path, build):
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, sampling_params_digest
    from sn120_v2.liquid.coordinator import MESSAGE_SCHEMA

    network, seat_id = control(tmp_path / "state", build)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    assert workers.dispatch("node-a:0")
    seat = network.state.liquid_seats[seat_id]
    identity = PoolIdentity(network.state.head.version_id, sampling_params_digest(network.state.params),
                            "test", install_digest(), network.state.head.base_hash)
    network.pool_identity = lambda state: dataclasses.replace(identity, head_hash=state.head.version_id,
                                                              weights_sha256=state.head.base_hash)
    network._refresh_pool()
    assert workers.dispatch("node-b:0")
    assert not workers.dispatch("node-c:0")  # only one global king stream
    lease_id = next(iter(workers.king_leases))
    job = workers._job(lease_id)
    assert job.execution_role == "king" and job.king_mode == "own"
    assert job.vgpu.slots == 1 and job.vgpu.shares == (0.90,)
    assert len(job.king_task_ids) == len(job.task_schedule)
    assert job.king_task_ids == job.task_schedule
    assert job.king_samples_per_task == 8
    resumed = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0", "node-c:0"],
                             channels={"node-a": channel, "node-b": channel, "node-c": channel}, vllm_version="test")
    assert not resumed.dispatch("node-c:0")
    assert resumed._job(lease_id) == job
    completed_rows = [PoolSample(task, sample, 1.0, 17, False, identity.head_hash,
                                 identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                                 "node-b", lease_id, identity.weights_sha256)
                      for task in job.king_task_ids[:2]
                      for sample in range(job.king_sample_start, job.king_sample_start + 8)]
    assert not resumed._ack_king("node-b:0", lease_id)
    resumed.pool_exchange("node-b:0", {"lease_id": lease_id, "sequence": 0,
                                       "rows": [row.to_dict() for row in completed_rows]})
    assert not resumed._ack_king("node-b:0", lease_id)  # completion cannot abandon the uncovered tail
    # A king lease has no miner-record acknowledgement path.
    record = ResultRecord("sn120-liquid-result-v1", job.runner_id, job.batch_sha256, job.hotkey,
                          job.uid, job.registration_block, network.state.head.version_id,
                          network.state.params.params_hash, job.round_seed, job.block_hash, "0" * 64, "win")
    channel.put_json("node-b", f"/var/lib/sn120/liquid/node-b:0/outbox/{lease_id}-record.json",
                     {"schema": MESSAGE_SCHEMA, "kind": "record", "worker_id": "node-b:0",
                      "lease_id": lease_id, "record": record.to_dict()})
    assert resumed.poll() == 0
    assert network.state.liquid_seats[seat_id]["status"] == "leased"
    assert not resumed.king_leases[lease_id]["done"]
    rows = [PoolSample(task, sample, 1.0, 17, False, identity.head_hash,
                       identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                       "node-b", lease_id, identity.weights_sha256)
            for task in job.king_task_ids
            for sample in range(job.king_sample_start, job.king_sample_start + 8)]
    # Only assigned local measurements can use this authenticated lease.
    forged = dataclasses.replace(rows[0], runner_id="foreign")
    assert not resumed.pool_exchange("node-b:0", {"lease_id": lease_id, "sequence": 0,
                                                  "rows": [forged.to_dict()]})
    outside = dataclasses.replace(rows[0], sample_idx=job.king_sample_start + 8)
    assert not resumed.pool_exchange("node-b:0", {"lease_id": lease_id, "sequence": 0,
                                                  "rows": [outside.to_dict()]})
    assert not resumed.pool_exchange("node-b:0", {"lease_id": lease_id, "sequence": 0,
                                                  "rows": [rows[0].to_dict(), rows[0].to_dict()]})
    resumed.pool_exchange("node-b:0", {"lease_id": lease_id, "sequence": 0,
                                       "rows": [row.to_dict() for row in rows[:8]]})
    resumed.pool_exchange("node-b:0", {"lease_id": lease_id, "sequence": 1,
                                       "rows": [row.to_dict() for row in rows[8:]]})
    published = network.pool.load()[0].rows
    assert {(row.task_id, row.sample_idx, row.runner_id, row.token_count) for row in published} == {
        (task, sample, lease_id, 17) for task in job.king_task_ids
        for sample in range(job.king_sample_start, job.king_sample_start + 8)}
    complete = {"schema": MESSAGE_SCHEMA, "kind": "heartbeat", "worker_id": "node-b:0",
                "lease_id": lease_id, "progress": {"running": False, "completed": True}}
    channel.put_json("node-b", f"/var/lib/sn120/liquid/node-b:0/outbox/{lease_id}-heartbeat.json", complete)
    assert resumed.poll() == 1
    assert resumed.king_leases[lease_id]["done"]
    assert not channel.path(f"/var/lib/sn120/liquid/node-b:0/outbox/{lease_id}-heartbeat.json").exists()
    assert network.state.liquid_seats[seat_id]["status"] == "leased"
    assert network.state.liquid_seats[seat_id]["lease_id"] == seat["lease_id"]
    assert not workers.dispatch("node-b:0")
    assert not network.state.kings


def test_dedicated_king_incomplete_completion_waits_and_expired_lease_recovers(tmp_path, build):
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, sampling_params_digest
    clock = [1000.0]
    network, seat_id = control(tmp_path / "state", build)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test",
                             lease_ttl_s=600, clock=lambda: clock[0])
    workers.dispatch("node-a:0")
    identity = PoolIdentity(network.state.head.version_id, sampling_params_digest(network.state.params),
                            "test", install_digest(), network.state.head.base_hash)
    network.pool_identity = lambda state: identity
    network._refresh_pool()
    assert workers.dispatch("node-b:0")
    first = next(iter(workers.king_leases))
    job = workers._job(first)
    assert not workers._ack_king("node-b:0", first)
    clock[0] += 500
    assert workers._heartbeat_king("node-b:0", first)
    clock[0] += 500
    assert not workers.dispatch("node-b:0")  # live streams outlast one nominal TTL
    clock[0] += 601
    assert workers.dispatch("node-b:0")
    second = next(key for key in workers.king_leases if key != first)
    second_job = workers._job(second)
    assert second_job.king_task_ids == job.king_task_ids
    assert second_job.runner_id != job.runner_id
    rows = [PoolSample(task, sample, 1.0, 17, False, identity.head_hash,
                       identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                       "node-b", second, identity.weights_sha256)
            for task in second_job.king_task_ids
            for sample in range(second_job.king_sample_start, second_job.king_sample_start + 8)]
    assert workers.pool_exchange("node-b:0", {"lease_id": second, "sequence": 0,
                                              "rows": [row.to_dict() for row in rows]})
    assert workers._ack_king("node-b:0", second)
    assert workers.dispatch("node-b:0")  # the other pod is still required for K/two-pod coverage
    assert workers.king_leases[second]["done"]
    third = next(key for key in workers.king_leases if key not in (first, second))
    assert workers._job(third).runner_id != second_job.runner_id
    late = dataclasses.replace(rows[0], runner_id=first)
    assert not workers.pool_exchange("node-b:0", {"lease_id": first, "sequence": 0,
                                                  "rows": [late.to_dict()]})
    assert not workers._ack_king("node-b:0", first)
    assert not workers._ack_king("node-b:0", second)


def test_infrastructure_failure_only_requeues_its_lease(tmp_path, build):
    path, journal, state = bootstrap(tmp_path, build, registrations=2)
    network = NetworkCoordinator(journal, random_bytes=lambda n: b"x" * n)
    entries = []
    for entry in state.queue.values():
        entry = dataclasses.replace(entry, batch=dataclasses.replace(entry.batch, batch_sha256=sha256_hex(b"synthetic batch")))
        entries.append(network.open_seat(entry, block_hash="a" * 64))
    first, second = network.lease_next("node-a:0"), network.lease_next("node-b:0")
    assert network.heartbeat("node-a:0", first["lease_id"])
    assert network.state.liquid_seats[first["seat_id"]]["heartbeat_at"] == network.at
    assert network.heartbeat("node-a:0", first["lease_id"], progress={"challenger_frontier": 750})
    assert network.state.liquid_seats[first["seat_id"]]["challenger_frontier"] == 750
    assert network.heartbeat("node-a:0", first["lease_id"], progress={"challenger_frontier": 500})
    assert network.state.liquid_seats[first["seat_id"]]["challenger_frontier"] == 750
    with pytest.raises(ConfigError, match="exceeds"):
        network.heartbeat("node-a:0", first["lease_id"], progress={"challenger_frontier": 2001})
    with pytest.raises(ConfigError, match="nonnegative"):
        network.heartbeat("node-a:0", first["lease_id"], progress={"challenger_frontier": -1})
    assert network.fail_seat(first["seat_id"], lease_id=first["lease_id"], reason="synthetic")
    assert network.state.liquid_seats[first["seat_id"]]["status"] == "queued"
    assert network.state.liquid_seats[second["seat_id"]]["status"] == "leased"
    assert not network.fail_seat(first["seat_id"], lease_id=first["lease_id"], reason="stale")


def test_capacity_timeout_requeues_only_to_an_idle_multigpu_node(tmp_path, build):
    from sn120_v2.liquid.net import TRAIN_CAPACITY_REASON

    network, seat_id = control(tmp_path / "state", build)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    fixture = _result_fixture(network, workers, stack, build)
    record = dataclasses.replace(fixture["record"],
                                 status="infra", reason=TRAIN_CAPACITY_REASON, king_pool_sha256="")
    assert workers.receive("node-a:0", {"lease_id": fixture["seat"]["lease_id"], "record": record.to_dict()})
    seat = network.state.liquid_seats[seat_id]
    assert seat["status"] == "queued" and seat["training_gpus"] == 2
    assert not workers.dispatch("node-a:1")  # the old ordinary worker cannot retry
    bootstrap = NodeBootstrap(channel, pod_id="node-b", source=tmp_path, freeze=tmp_path / "freeze", reserve=tmp_path)
    workers.bootstrap = lambda pod_id, channel: bootstrap
    assert workers.prepare_capacity("node-b:0")
    assert workers.dispatch("node-b:0")
    retry = network.state.liquid_seats[seat_id]
    job = workers._job(retry["lease_id"])
    assert job.training_gpus == 2
    assert "CUDA_VISIBLE_DEVICES=0,1" in channel.commands[-1]
    assert "SN120_LIQUID_TRAINING_GPUS=0,1" in channel.commands[-1]


def test_capacity_requeue_survives_journal_restart(tmp_path, build):
    from sn120_v2.liquid.net import TRAIN_CAPACITY_REASON

    network, seat_id = control(tmp_path, build)
    lease = network.lease_next("node-a:0")
    assert network.fail_seat(seat_id, lease_id=lease["lease_id"], reason=TRAIN_CAPACITY_REASON)
    resumed = NetworkCoordinator(Journal(network.journal.path, "restart", 200), random_bytes=lambda n: b"x" * n)
    assert resumed.state.liquid_seats[seat_id]["training_gpus"] == 2


def test_dry_nodes_and_ttl_reject_ambiguous_or_short_configuration(tmp_path, build):
    path = tmp_path / "nodes"
    path.write_text("node-a\tssh root@127.0.0.1 -p 2222\n")
    assert load_dry_nodes(path) == [{"pod_id": "node-a", "ssh": "ssh root@127.0.0.1 -p 2222", "host": "root@127.0.0.1"}]
    path.write_text("node-a\tssh root@127.0.0.1 whoami\n")
    with pytest.raises(ConfigError):
        load_dry_nodes(path)
    network, _ = control(tmp_path / "state", build)
    with pytest.raises(ConfigError):
        JournalWorkers(network, Stack(tmp_path, build), workers=["node-a:0"],
                       channels={"node-a": MemoryChannel(tmp_path / "remote")}, lease_ttl_s=599)


def test_node_bootstrap_prewarms_before_starting_any_worker(tmp_path):
    channel = MemoryChannel(tmp_path / "remote")
    freeze = tmp_path / "freeze"
    freeze.write_text("synthetic pinned requirements")
    node = NodeBootstrap(channel, pod_id="node-a", source=tmp_path, freeze=freeze, reserve=tmp_path)
    assert len(node.run()) == 8
    prefetch = next(index for index, command in enumerate(channel.commands) if "bootstrap prefetch" in command)
    workers = [index for index, command in enumerate(channel.commands) if "sn120_v2.liquid.worker" in command]
    assert "--prewarm" in channel.commands[prefetch]
    assert len(workers) == 8 and prefetch < min(workers)


def test_bootstrap_guard_keeps_each_foreground_gpu_worker(tmp_path):
    channel = MemoryChannel(tmp_path / "remote")
    bootstrapper = NodeBootstrap(channel, pod_id="node-a", source=tmp_path, freeze=tmp_path / "freeze",
                                 reserve=tmp_path)
    for gpu in range(8):
        bootstrapper.worker(gpu)
    assert len(channel.commands) == 8
    for gpu, command in enumerate(channel.commands):
        assert "setsid" in command and f"node-a:{gpu}" in command
        assert "kill -0" in command and "CUDA_VISIBLE_DEVICES=" + str(gpu) in command
        assert "worker.pid" in command
        assert f"nvidia-smi --id={gpu} --query-compute-apps=pid" in command
        assert "kill -TERM" in command and "kill -KILL" in command


def test_candidate_lora_cleanup_matches_verified_keep_path(tmp_path, build):
    from sn120_v2 import layout
    from sn120_v2.liquid.netruntime import JournalWorkers
    from sn120_v2.liquid.runner import retain_lora_artifact
    from test_liquid_bootstrap import retained_result_fixture
    network, seat_id = control(tmp_path / "state", build)
    lease = network.lease_next("node-a:0")
    path = JournalWorkers(network, Stack(tmp_path, build), workers=["node-a:0"],
                          channels={"node-a": MemoryChannel(tmp_path / "remote")}).transport.root
    root = tmp_path / "remote"
    work = root / str(path).removeprefix("/") / "node-a:0/work" / lease["lease_id"]
    from test_liquid_runner import make_job
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = make_job(build, batch)
    record = retained_result_fixture(build, job, work)
    from sn120_v2.types import LoRAArtifact
    destination = retain_lora_artifact(work, LoRAArtifact.from_dict(record.lora_artifact))
    cleanup(work, retain_lora=True)
    assert all((destination / name).is_file() for name in record.lora_artifact["files"])
    assert not (work / "store").exists()
    cleanup(work)
    assert not (work / "keep/lora").exists()


def test_confirmation_job_uses_confirmed_evidence_and_private_stacked_head(tmp_path, build):
    from sn120_v2.canonical import manifest_digest
    from sn120_v2.liquid.artifacts import CandidatePublisher
    from sn120_v2.store import LocalStore
    from sn120_v2.types import FoldArtifact, LoRAArtifact

    network, seat_id = control(tmp_path / "state", build, n_tasks=4000)
    stack = Stack(tmp_path, build)
    store = LocalStore(tmp_path / "objects")
    store.put(network.state.liquid_seats[seat_id]["batch_uri"], b"synthetic batch")
    for prefix, files in ((layout.public_base_prefix(network.state.head.base_hash), network.state.manifest.base_files),
                          (layout.public_master_prefix(network.state.head.base_fp32_master_digest), network.state.manifest.master_files)):
        for name, digest in files.items():
            store.put(f"{prefix}/{name}", digest.encode())

    class Folder:
        def fold(self, head, params, prefix):
            base = {"model": sha256_hex(f"folded:{head.version_id}".encode())}
            master = {"master": sha256_hex(b"master")}
            store.put(f"{prefix}/base/model", f"folded:{head.version_id}".encode())
            store.put(f"{prefix}/master/master", b"master")
            return FoldArtifact(head.version_id, manifest_digest(base), base, manifest_digest(master), master, prefix, "test")
        def drop(self, head):
            pass

    channel = MemoryChannel(tmp_path / "remote")
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    from sn120_v2.liquid.pooled import PoolIdentity, sampling_params_digest
    network.pool_identity = lambda state: PoolIdentity(
        state.head.version_id, sampling_params_digest(state.params), "test", "test-image", state.head.base_hash)
    network._refresh_pool()
    network.artifacts = CandidatePublisher(store, Folder(), workers.pull_candidate)
    stack.store = store
    assert workers.dispatch("node-a:0")
    seat = network.state.liquid_seats[seat_id]
    from sn120_v2.types import Entry
    reg = build.reg(seat["uid"], seat["registration_block"])
    entry = Entry(0, reg, dataclasses.replace(build.batch(reg), batch_sha256=seat["batch_sha256"], uri=seat["batch_uri"]))
    artifact = build.artifact(network.state.head, entry, network.state.params)
    artifact = dataclasses.replace(artifact, prefix=layout.pending_lora_prefix("liquid", seat_id, 0), sizes={"adapter_config.json": 3, "adapter_model.safetensors": 4})
    pod_files = {"adapter_config.json": b"abc", "adapter_model.safetensors": b"defg"}
    files = {name: sha256_hex(raw) for name, raw in pod_files.items()}
    artifact = dataclasses.replace(artifact, files=files, lora_hash=manifest_digest(files))
    from sn120_v2.headlog import apply_lora, lora_ref
    stacked = apply_lora(network.state.head, dataclasses.replace(artifact, prefix=layout.pending_lora_prefix(seat_id, "confirmation", 0)),
                         lora_ref(seat_id, entry, dataclasses.replace(artifact, prefix=layout.pending_lora_prefix(seat_id, "confirmation", 0))), network.at)
    merged = manifest_digest({"model": sha256_hex(f"folded:{stacked.version_id}".encode())})
    for name, raw in pod_files.items():
        path = f"/var/lib/sn120/liquid/node-a:0/work/{seat['lease_id']}/store/{artifact.prefix}/{name}"
        channel.put_bytes("node-a", path, raw)
    network.artifacts.prepare(network.state, entry, artifact, seat_id=seat_id, merged_weights_sha256=merged, at=network.at)
    workers.release_candidate(seat)
    network.settle_gate(seat_id, lease_id=seat["lease_id"], outcome="candidate", n=2000, z=1.6, se=0.1,
                        lora_hash=artifact.lora_hash, merged_weights_sha256=merged)
    assert not workers.dispatch("node-a:1")  # trainer node is never leased
    assert network.artifacts.load(seat_id).stacked_manifest.head.version_id == stacked.version_id
    prepared = network.artifacts.load(seat_id)
    assert store.get(f"{prepared.fold.prefix}/base/model") == f"folded:{stacked.version_id}".encode()
    assert prepared.fold.base_files == prepared.manifest.base_files
    assert workers.dispatch("node-b:0")
    active = network.state.liquid_confirmation
    job = workers._job(active["confirmation_id"])
    assert job.task_start == 2000 and job.task_stop == 4000
    assert job.contract["head"] != job.evidence_contract["head"]
    assert job.evidence_contract["head"]["head"]["version_id"] == active["head_version_id"]
    assert len(draw_for_job(job, network.state.params).task_ids) == 2000
    # The confirmation's immutable pool is independent of the gate lease.
    from sn120_v2.liquid.pooled import PoolSample, sampling_params_digest
    row = PoolSample(next(iter(draw_for_job(job, network.state.params).task_ids)), job.king_sample_start, 1.0, 1, False,
                     active["head_version_id"], sampling_params_digest(network.state.params), "test", "test-image",
                     "node-b", seat_id, network.state.head.base_hash)
    message = {"kind": "king_pool", "lease_id": active["confirmation_id"], "sequence": 0, "rows": [row.to_dict()]}
    assert workers.pool_exchange("node-b:0", message)
    assert (network.directory / "lease-pools" / active["confirmation_id"] / "0.json").is_file()


def test_receive_gate_loss_futility_infra_and_stale_record(tmp_path, build):
    network, seat_id = control(tmp_path / "state", build, n_tasks=4000)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    fixture = _result_fixture(network, workers, stack, build)
    record, seat = fixture["record"], fixture["seat"]
    lost = dataclasses.replace(record, status="lost", stop_reason="")
    assert workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": lost.to_dict()})
    assert network.state.liquid_seats[seat_id]["status"] == "loss"
    assert not network.state.kings
    assert workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": lost.to_dict()})
    with pytest.raises(InfraError):
        workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": record.to_dict()})

    network, seat_id = control(tmp_path / "futility", build, n_tasks=4000)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    fixture = _result_fixture(network, workers, stack, build)
    record, seat = fixture["record"], fixture["seat"]
    futile = dataclasses.replace(record, status="no_decision", stop_reason="futility")
    assert workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": futile.to_dict()})
    assert network.state.liquid_seats[seat_id]["status"] == "loss"
    assert network.state.liquid_seats[seat_id]["outcome"]["reason"] == "futility"

    network, seat_id = control(tmp_path / "infra", build, n_tasks=4000)
    channel = MemoryChannel(tmp_path / "infra-remote")
    stack = Stack(tmp_path / "infra-stack", build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    fixture = _result_fixture(network, workers, stack, build)
    record, seat = fixture["record"], fixture["seat"]
    infra = dataclasses.replace(record, status="infra", reason="synthetic_transport")
    assert workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": infra.to_dict()})
    assert network.state.liquid_seats[seat_id]["status"] == "queued"
    assert network.state.queue[(seat["uid"], seat["registration_block"])].infra_attempts == 1
    assert not network.state.kings


def test_invalid_gate_result_does_not_settle(tmp_path, build):
    network, seat_id = control(tmp_path / "state", build, n_tasks=4000)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    fixture = _result_fixture(network, workers, stack, build)
    record, seat = fixture["record"], fixture["seat"]
    invalid = dataclasses.replace(record, status="invalid", reason="synthetic_invalid")
    assert not workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": invalid.to_dict()})
    assert network.state.liquid_seats[seat_id]["status"] == "leased"
    with pytest.raises(InfraError):
        workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": record.to_dict()})
    assert network.state.liquid_seats[seat_id]["status"] == "leased"


def test_rental_endpoint_is_exact_and_explicit():
    ssh, host = rental_ssh({"id": "pod-a", "host": "127.0.0.1", "ssh_port": 2222}, "pod-a")
    assert ssh == "ssh -p 2222 root@127.0.0.1" and host == "127.0.0.1"
    with pytest.raises(ConfigError):
        rental_ssh({"id": "other", "host": "127.0.0.1"}, "pod-a")


def _result_fixture(network, workers, stack, build, *, nodes=("node-a", "node-b")):
    """Return a verified, in-memory gate job and its delivered pool snapshot."""
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.artifacts import CandidatePublisher
    from sn120_v2.liquid.orchestrator import Ed25519Signer, Orchestrator
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, sampling_params_digest, reorder_draw
    from sn120_v2.store import LocalStore
    from sn120_v2.types import FoldArtifact

    from sn120_v2.store import LocalStore
    store = LocalStore(Path(tempfile.mkdtemp(prefix="netruntime-test-store-")))
    store.put(network.state.liquid_seats[next(iter(network.state.liquid_seats))]["batch_uri"], b"synthetic batch")
    network.artifacts = None  # avoid a synthetic get-only object colliding with the candidate key
    network.audit = Orchestrator(network.directory / "audit.json", signer=Ed25519Signer(b"s" * 32))
    identity = PoolIdentity(network.state.head.version_id, sampling_params_digest(network.state.params),
                            "test", install_digest(), network.state.head.base_hash)
    network.pool_identity = lambda state: PoolIdentity(
        state.head.version_id, sampling_params_digest(state.params), identity.vllm_version,
        identity.image_digest, state.head.base_hash)
    network._refresh_pool()

    class Folder:
        def fold(self, head, params, prefix):
            base = {"model": sha256_hex(f"folded:{head.version_id}".encode())}
            master = {"master": sha256_hex(b"master")}
            store.put(f"{prefix}/base/model", f"folded:{head.version_id}".encode())
            store.put(f"{prefix}/master/master", b"master")
            return FoldArtifact(head.version_id, manifest_digest(base), base,
                                manifest_digest(master), master, prefix, "test")
        def drop(self, head):
            pass

    network.artifacts = CandidatePublisher(store, Folder(), workers.pull_candidate)
    stack.store = store
    worker = nodes[0] + ":0"
    assert workers.dispatch(worker)
    seat_id = network.state.liquid_seats[next(iter(network.state.liquid_seats))]["seat_id"]
    seat = network.state.liquid_seats[seat_id]
    lease_id = seat["lease_id"]
    job = workers._job(lease_id)
    draw = reorder_draw(draw_for_job(job, network.state.params), job.task_schedule)
    rows = [PoolSample(task, sample, 0.0, 10, False, identity.head_hash, identity.sampling_params_digest,
                       identity.vllm_version, identity.image_digest, nodes[0], seat_id,
                       identity.weights_sha256) for task in draw.task_ids for sample in range(4)]
    rows += [PoolSample(task, sample, 0.0, 10, False, identity.head_hash, identity.sampling_params_digest,
                        identity.vllm_version, identity.image_digest, nodes[1], "peer-king",
                        identity.weights_sha256) for task in draw.task_ids for sample in range(4)]
    network.pool.publish(rows[len(rows) // 2:], pod_id=nodes[1], runner_id="peer-king")
    rows = rows[:len(rows) // 2]
    assert workers.pool_exchange(worker, {"lease_id": lease_id, "sequence": 0,
                                          "rows": [row.to_dict() for row in rows]})
    snapshot_path = network.directory / "lease-pools" / lease_id / "0.json"
    expected = dataclasses.replace(job, king_pool_path=str(snapshot_path),
                                   king_pool_sha256=sha256_hex(snapshot_path.read_bytes()))
    from sn120_v2.canonical import digest
    from sn120_v2.liquid.pooled import pooled_score_tasks, read_snapshot
    from sn120_v2.liquid.runner import contract_head
    challenger = ("".join("F" if i % 2 == 0 else "P" for i in range(2000)),)
    score = pooled_score_tasks(gate_draw(draw).task_ids, [0.0 if i % 2 == 0 else 1.0 for i in range(len(gate_draw(draw).task_ids))], read_snapshot(snapshot_path).rows,
                               task_weights=gate_draw(draw).weights, challenger_samples=1,
                               z_crown=network.state.params.crown_bar)
    record = ResultRecord("sn120-liquid-result-v1", seat_id, seat["batch_sha256"], seat["hotkey"],
                          seat["uid"], seat["registration_block"], contract_head(job),
                          network.state.params.params_hash, seat["round_seed"], seat["block_hash"],
                          digest(draw.to_dict()), "win", z=score.z, delta=score.delta, se=score.cluster_se,
                          n=score.n, king_pool_n_king=score.n_king, king_pool_estimator="cluster",
                          king_pool_cluster_se=score.cluster_se, king_pool_cluster_z=score.cluster_z,
                          king_pool_bernoulli_se=score.se,
                          king_pool_bernoulli_z=score.delta / score.se if score.se else 0.0,
                          king_pool_identity=dataclasses.asdict(identity),
                          king_pool_sha256=expected.king_pool_sha256,
                          challenger_outcomes=challenger, install_digest=install_digest())
    return locals()


def test_receive_candidate_prepares_av_fold_then_confirmation_crowns(tmp_path, build):
    network, seat_id = control(tmp_path / "state", build, n_tasks=4000)
    channel = MemoryChannel(tmp_path / "remote")
    stack = Stack(tmp_path, build)
    workers = JournalWorkers(network, stack, workers=["node-a:0", "node-b:0"],
                             channels={"node-a": channel, "node-b": channel}, vllm_version="test")
    fixture = _result_fixture(network, workers, stack, build)
    record = fixture["record"]
    seat = fixture["seat"]
    store = fixture["store"]
    queue_entry = network.state.queue[(seat["uid"], seat["registration_block"])]
    entry = Entry(0, queue_entry.reg, FrozenBatch(
        seat["hotkey"], seat["batch_sha256"], seat["batch_uri"], seat["batch_format"],
        seat["n_prompts"], seat["n_rollouts"], {}, ()))
    artifact = build.artifact(network.state.head, entry, network.state.params)
    artifact = dataclasses.replace(artifact, prefix=layout.pending_lora_prefix("liquid", seat_id, 0),
                                   batch_sha256=seat["batch_sha256"])
    report_json = canonical_json(artifact.report.to_dict()) + b"\n"
    pod_files = {"adapter_config.json": b"abc", "adapter_model.safetensors": b"defg",
                 "train_report.json": report_json}
    files = {name: sha256_hex(raw) for name, raw in pod_files.items()}
    artifact = dataclasses.replace(artifact, files=files, lora_hash=manifest_digest(files),
                                   sizes={name: len(raw) for name, raw in pod_files.items()})
    for name, raw in pod_files.items():
        path = f"/var/lib/sn120/liquid/node-a:0/work/{seat['lease_id']}/keep/lora/{name}"
        channel.put_bytes("node-a", path, raw)
    confirmation_artifact = dataclasses.replace(
        artifact, prefix=layout.pending_lora_prefix(seat_id, "confirmation", 0))
    stacked = apply_lora(network.state.head, confirmation_artifact,
                         lora_ref(seat_id, entry, confirmation_artifact), network.at)
    merged = manifest_digest({"model": sha256_hex(f"folded:{stacked.version_id}".encode())})
    record = dataclasses.replace(record, lora_hash=artifact.lora_hash,
                                 lora_artifact=artifact.to_dict(), merged_weights_sha256=merged,
                                 lora_kept="keep/lora")
    assert workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": record.to_dict()})
    seat = network.state.liquid_seats[seat_id]
    assert all((network.directory / "loras" / seat_id / name).read_bytes() == raw
               for name, raw in pod_files.items())
    release = next(command for command in channel.commands
                   if "type f -delete" in command)
    assert "/store " in release and "/keep/lora -type f -delete" in release
    assert seat["status"] == "candidate"
    assert store.sha256(seat["batch_uri"]) == seat["batch_sha256"]
    assert network.artifacts.load(seat_id).fold.base_hash == merged
    assert any("find" in command and "type f -delete" in command for command in channel.commands)
    # The existing audit record is idempotent across a delivery retry.
    assert workers.receive("node-a:0", {"lease_id": seat["lease_id"], "record": record.to_dict()})
    assert workers.dispatch("node-b:0")
    active = network.state.liquid_confirmation
    prepared = network.artifacts.load(seat_id)
    from sn120_v2.liquid.netpool import HeadPoolPaths
    assert HeadPoolPaths.under(network.pool_root, network.state.head.version_id).snapshot.is_file()
    fixture = _result_fixture_confirmation(network, workers, build, active, "node-b")
    confirmation_record = fixture
    assert workers.receive("node-b:0", {"lease_id": active["confirmation_id"],
                                        "record": confirmation_record.to_dict()})
    seat = network.state.liquid_seats[seat_id]
    assert seat["status"] == "crowned" and network.state.kings[-1].round_id == "r000001"
    assert network.state.head.version_id == prepared.manifest.head.version_id
    assert store.get(layout.CURRENT)
    assert network.state.liquid_confirmation is None


def _result_fixture_confirmation(network, workers, build, active, node):
    """The same production statistic, independently recomputed on fresh tasks."""
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.anchors import gate_draw
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, pooled_score_tasks, read_snapshot, sampling_params_digest, reorder_draw
    from sn120_v2.liquid.runner import contract_head
    job = workers._job(active["confirmation_id"])
    draw = reorder_draw(draw_for_job(job, network.state.params), job.task_schedule)
    identity = PoolIdentity(network.state.head.version_id, sampling_params_digest(network.state.params),
                            "test", install_digest(), network.state.head.base_hash)
    rows = [PoolSample(task, job.king_sample_start, 0.0, 10, False, identity.head_hash, identity.sampling_params_digest,
                       identity.vllm_version, identity.image_digest, node, job.runner_id,
                       identity.weights_sha256) for task in draw.task_ids]
    assert workers.pool_exchange(node + ":0", {"lease_id": active["confirmation_id"], "sequence": 0,
                                               "rows": [row.to_dict() for row in rows]})
    path = network.directory / "lease-pools" / active["confirmation_id"] / "0.json"
    score = pooled_score_tasks(gate_draw(draw).task_ids, [0.0 if i % 2 == 0 else 1.0 for i in range(len(gate_draw(draw).task_ids))], read_snapshot(path).rows,
                               task_weights=gate_draw(draw).weights, challenger_samples=1,
                               z_crown=job.confirmation_z_bar)
    from sn120_v2.canonical import digest
    return ResultRecord("sn120-liquid-result-v1", job.runner_id, job.batch_sha256, job.hotkey,
                        job.uid, job.registration_block, contract_head(job), network.state.params.params_hash,
                        job.round_seed, job.block_hash, digest(draw.to_dict()), "win",
                        z=score.z, delta=score.delta, se=score.cluster_se, n=score.n,
                        king_pool_n_king=score.n_king, king_pool_estimator="cluster",
                        king_pool_cluster_se=score.cluster_se, king_pool_cluster_z=score.cluster_z,
                        king_pool_bernoulli_se=score.se,
                        king_pool_bernoulli_z=score.delta / score.se if score.se else 0.0,
                        king_pool_identity=dataclasses.asdict(identity), king_pool_sha256=sha256_hex(path.read_bytes()),
                        challenger_outcomes=("".join("F" if i % 2 == 0 else "P" for i in range(2000)),), install_digest=install_digest())


def test_only_own_published_king_rows_seed_a_future_head(tmp_path, build):
    from sn120_v2.liquid.pooled import PoolSample, PoolSnapshot, read_snapshot
    network, seat_id = control(tmp_path / "state", build, n_tasks=4000)
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=["node-a:0", "node-b:0"],
                             channels={"node-a": MemoryChannel(tmp_path / "remote"),
                                       "node-b": MemoryChannel(tmp_path / "remote")}, vllm_version="test")
    fixture = _result_fixture(network, workers, Stack(tmp_path, build), build)
    job, record = fixture["expected"], fixture["record"]
    rows = list(read_snapshot(Path(job.king_pool_path), record.king_pool_sha256).rows)
    # A king-skipping seat may have received a peer's evidence but cannot seed
    # it under its own name. Its own published local rows survive a restart.
    path = Path(job.king_pool_path)
    peer_only = canonical_json(PoolSnapshot(record.king_pool_identity["head_hash"],
                                           tuple(dataclasses.replace(row, pod_id="node-b", runner_id="other-seat")
                                                 for row in rows)).to_dict()) + b"\n"
    path.write_bytes(peer_only)
    skipped = dataclasses.replace(record, king_pool_sha256=sha256_hex(peer_only))
    assert workers._verified_pool_rows(job, skipped, source="crown") == ()
    own = dataclasses.replace(rows[0], pod_id="node-a", runner_id=job.runner_id)
    peer = dataclasses.replace(rows[1], pod_id="node-b", runner_id="other-seat")
    raw = canonical_json(PoolSnapshot(record.king_pool_identity["head_hash"], (own, peer)).to_dict()) + b"\n"
    path.write_bytes(raw)
    record = dataclasses.replace(record, king_pool_sha256=sha256_hex(raw))
    seeded = workers._verified_pool_rows(job, record, source="crown")
    assert len(seeded) == 1 and seeded[0].runner_id == job.runner_id and seeded[0].source == "crown"
    restarted = JournalWorkers(network, Stack(tmp_path, build), workers=["node-a:0"],
                               channels={"node-a": MemoryChannel(tmp_path / "remote")}, vllm_version="test")
    assert restarted._verified_pool_rows(job, record, source="crown") == seeded


def test_poll_syncs_admits_and_publishes_liquid_phase(tmp_path, build):
    from sn120_v2.chain import FakeChain
    from sn120_v2.controller import HeadPublish
    from sn120_v2.types import ChainSnapshot, Verdict

    path, journal, state = bootstrap(tmp_path, build, registrations=9)
    network = NetworkCoordinator(journal, random_bytes=lambda n: b"x" * n)
    stack = Stack(tmp_path, build)
    stack.store = LocalStackStore()
    raw = b"synthetic batch"
    class Admission:
        def verdicts(self, hotkeys):
            return {hotkey: Verdict(hotkey, True, batch_sha256=sha256_hex(raw + hotkey.encode()), format="affine-batch-v2", n_prompts=5, n_rollouts=10)
                    for hotkey in hotkeys}
        def freeze(self, reg, round_id):
            key = f"batch/{reg.hotkey}"
            batch = dataclasses.replace(build.batch(reg), batch_sha256=sha256_hex(raw + reg.hotkey.encode()), uri=key)
            stack.store.put(key, raw + reg.hotkey.encode())
            return batch
    stack.admission = Admission()
    registrations = tuple(build.reg(uid, uid) for uid in range(1, 10))
    snapshot = ChainSnapshot(120, 200, network.at, registrations)
    stack.chain = lambda: snapshot
    class Publisher:
        def __init__(self):
            self.rows = []
        def publish(self, row):
            self.rows.append(row)
    stack.publisher = Publisher()
    stack.head = HeadPublish()
    stack.entropy_now = lambda: "0x" + "a" * 64
    runtime = NetworkRuntime(stack, network)
    result = runtime.pass_once()
    assert result["opened"] == 8
    assert len(network.state.liquid_seats) == 8
    assert all(row["status"] == "queued" for row in network.state.liquid_seats.values())
    assert sum(entry.leased for entry in network.state.queue.values()) == 8
    assert all(stack.store.sha256(f"batch/{row['hotkey']}") == row["batch_sha256"]
               for row in network.state.liquid_seats.values())
    assert stack.publisher.rows[-1]["phase"] == LIQUID_PHASE
    assert stack.publisher.rows[-1]["round"] is None
    assert not str(stack.publisher.rows[-1]["phase"]).startswith("RUNNING r")
    cache = json.loads((path.parent / "public-queue-refresh.json").read_text())
    assert cache["phase"] == LIQUID_PHASE
    # A second full poll does not duplicate already-active seats.
    assert runtime.registration_and_admission() == 0
    assert len(network.state.liquid_seats) == 8


def test_exact_rental_persists_before_registration_and_release_prunes(tmp_path, build):
    from sn120_v2.liquid.netops import FleetConfig, FleetManager
    from sn120_v2.liquid.orchestrator import Node

    network, _ = control(tmp_path / "state", build)
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=[], channels={})
    rental = {"id": "owned", "host": "127.0.0.1", "ssh_port": 2222}
    class Provider:
        def nodes(self, **kwargs):
            return [Node("offer", 1.0, 8, splittable=False, whole_node_usd_hour=8.0, gpu_type="NVIDIA B300")]
        def rent(self, node, **kwargs):
            return dict(rental)
        def release(self, pod_id):
            assert pod_id == "owned"
    fleet = FleetManager(tmp_path / "fleet", config=FleetConfig(enabled=True, max_nodes=1),
                         provider=Provider(), rental_path=tmp_path / "rentals.jsonl",
                         devops_path=tmp_path / "devops.jsonl")
    assert fleet.run(8, execute=True)["rented"] == ["owned"]
    # The immutable endpoint is durable before any notification or SSH setup.
    assert fleet.state["pods"]["owned"]["rental"] == rental
    restarted = FleetManager(tmp_path / "fleet", config=FleetConfig(enabled=True, max_nodes=1),
                             provider=Provider(), rental_path=tmp_path / "rentals.jsonl",
                             devops_path=tmp_path / "devops.jsonl")
    assert restarted.state["pods"]["owned"]["rental"] == rental
    runtime = NetworkRuntime(Stack(tmp_path, build), network, fleet=fleet, workers=workers)
    channels = []
    class Factory:
        def __init__(self, command, known_hosts):
            assert rental_ssh(rental, "owned")[0].split() == command
            self.pod_id = "owned"
            self.written = {}
            channels.append(self)
        def put_bytes(self, pod_id, path, raw):
            self.written[path] = raw
    from sn120_v2.liquid import netruntime
    original = netruntime.SshChannel
    netruntime.SshChannel = Factory
    prepared = []
    try:
        runtime.bootstrap = {"known_hosts": tmp_path / "known-hosts",
                             "bootstrap": lambda pod_id, channel, **kwargs: prepared.append(pod_id)}
        runtime.publish = lambda: {
            "params": network.state.params.to_dict(), "head": network.state.manifest.to_dict(),
            "round": None}
        runtime.refresh_nodes()
        assert workers.channels["owned"] is channels[0]
        assert workers.workers == tuple(f"owned:{gpu}" for gpu in range(8))
        assert not prepared  # a new node must receive mining.json before prefetch/bootstrap
        runtime.prepare_nodes()
    finally:
        netruntime.SshChannel = original
    assert prepared == ["owned"]
    assert workers.workers == tuple(f"owned:{gpu}" for gpu in range(8))
    assert workers.channels["owned"] is channels[0]
    with pytest.raises(ConfigError):
        fleet.autoscaler.release("foreign", execute=True)
    runtime.sync_idle_nodes()
    assert fleet.state["pods"]["owned"]["status"] == "idle"
    assert fleet.run(0, execute=True)["released"] == ["owned"]
    runtime.refresh_nodes()
    assert not workers.workers and not workers.channels


def test_run_publishes_before_first_node_bootstrap(tmp_path, build):
    network, _ = control(tmp_path / "state", build)
    workers = JournalWorkers(network, Stack(tmp_path, build), workers=[], channels={})
    runtime = NetworkRuntime(workers.stack, network, fleet=object(), workers=workers)
    runtime.bootstrap = {"known_hosts": tmp_path / "known-hosts", "bootstrap": lambda *args, **kwargs: None}
    order = []
    runtime.pass_once = lambda **kwargs: order.append("admit-publish") or {"opened": 0}
    runtime.refresh_nodes = lambda **kwargs: order.append("refresh")
    runtime.prepare_nodes = lambda **kwargs: order.append("prepare")
    runtime.run(once=True)
    assert order == ["admit-publish", "refresh", "prepare"]
    def failing_pass(**kwargs):
        order.append("admit-publish")
        raise InfraError("publication failed")
    runtime.pass_once = failing_pass
    with pytest.raises(InfraError):
        runtime.run(once=True)
    assert order == ["admit-publish", "refresh", "prepare", "admit-publish"]


class LocalStackStore:
    """Adapt a synthetic read-only source to the production object-store API."""
    def __init__(self, other=None):
        from sn120_v2.store import LocalStore
        self.local = LocalStore(Path(tempfile.mkdtemp(prefix="netruntime-test-store-")))
        self.other = other

    def get(self, key):
        try:
            return self.local.get(key)
        except KeyError:
            if self.other is None:
                raise
            return self.other.get(key)

    def put(self, key, raw):
        self.local.put(key, raw)

    def exists(self, key):
        if self.local.exists(key):
            return True
        if self.other is None:
            return False
        try:
            self.other.get(key)
        except KeyError:
            return False
        return True

    def sha256(self, key):
        return sha256_hex(self.get(key))

    def delete(self, key):
        self.local.delete(key)

    def copy(self, source, target):
        self.put(target, self.get(source))

    def list(self, prefix):
        keys = set(self.local.list(prefix))
        if self.other is not None:
            keys.update(self.other.list(prefix))
        return sorted(keys)