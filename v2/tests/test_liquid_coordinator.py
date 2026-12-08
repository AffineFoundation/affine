"""CPU-only liquid lease and file transport tests; all remote I/O is fake."""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import pytest

from sn120_v2.canonical import sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2.liquid.coordinator import (Coordinator, FileTransport, HttpPullConfig, TransportConfig,
                                         WorkerLoop, worker_id)
from sn120_v2.liquid.orchestrator import Limits, contract_head, seat_key
from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, PoolSnapshot
from sn120_v2.liquid.coordinator import CoordinatorPool, LocalWorkerTransport
from sn120_v2.liquid.schema import Job, ResultRecord


class Clock:
    def __init__(self):
        self.now = 1800000000.0

    def __call__(self):
        return self.now


class FakeSsh:
    def __init__(self):
        self.files = {}

    def put_json(self, pod_id, path, document):
        assert pod_id and path.startswith("/")
        self.files[path] = json.loads(json.dumps(document))

    def put_bytes(self, pod_id, path, raw):
        assert pod_id and path.startswith("/")
        self.files[path] = raw

    def read_json(self, pod_id, path):
        assert path.startswith(f"/liquid/{pod_id}:")
        return self.files.get(path)

    def list_files(self, pod_id, path):
        prefix = path + "/"
        return [key.removeprefix(prefix) for key in self.files if key.startswith(prefix)]


def h(value):
    return sha256_hex(value.encode())


def make_job(tmp_path, build, index=0):
    ticket = build.ticket(params=build.params(n_gpus=2))
    manifest = build.parent(ticket.head).manifest
    return Job({"params": ticket.params.to_dict(), "head": manifest.to_dict()}, f"runner-{index}", f"hotkey-{index}",
               index, 100 + index, h(f"batch-{index}"), str(tmp_path / f"batch-{index}.json"), f"seed-{index}",
               h("block"), {"snapshot_id": "synthetic"})


def result_for(job):
    return ResultRecord("sn120-liquid-result-v1", job.runner_id, job.batch_sha256, job.hotkey, job.uid,
                        job.registration_block, contract_head(job), "params", job.round_seed, job.block_hash,
                        h("draw"), "win", z=2.5)


def setup(tmp_path, build, *, attempts=3):
    clock, ssh = Clock(), FakeSsh()
    transport = FileTransport(ssh, remote_root="/liquid")
    control = Coordinator(tmp_path / "state.json", transport=transport, limits=Limits(max_infra_attempts=attempts),
                          lease_ttl_s=60, clock=clock)
    job = make_job(tmp_path, build)
    raw = b"private-test-bytes"
    Path(job.batch_path).write_bytes(raw)
    job = dataclasses.replace(job, batch_sha256=sha256_hex(raw))
    control.enqueue(job)
    return control, clock, ssh, job



def test_heartbeat_extends_then_expiry_requeues_and_fences_old_result(tmp_path, build):
    control, clock, _, job = setup(tmp_path, build, attempts=2)
    first = control.lease(pod_id="pod-a", gpu_idx=0)
    key = seat_key(job)
    assert first["worker_id"] == "pod-a:0" and first["batch_sha256"] == job.batch_sha256
    assert first["head"] == contract_head(job)
    old_expiry = first["expires_at"]
    clock.now += 30
    assert control.heartbeat({"schema": "sn120-liquid-worker-message-v1", "kind": "heartbeat",
                              "worker_id": "pod-a:0", "lease_id": first["lease_id"], "progress": {"step": 1}})
    assert control.state["jobs"][key]["expires_at"] > old_expiry
    clock.now += 31
    assert control.reconcile() == []
    clock.now += 30
    assert control.reconcile() == [key]
    assert control.state["jobs"][key]["status"] == "queued"
    assert control.state["jobs"][key]["infra_attempts"] == 1
    second = control.lease(pod_id="pod-b", gpu_idx=1)
    assert second["lease_id"] != first["lease_id"]
    stale = {"schema": "sn120-liquid-worker-message-v1", "kind": "record", "worker_id": "pod-a:0",
             "lease_id": first["lease_id"], "record": result_for(job).to_dict()}
    assert not control.receive(stale)
    assert not control.heartbeat({**stale, "kind": "heartbeat"})
    assert control.state["jobs"][key]["lease_id"] == second["lease_id"]
    assert control.state["results"] == {}
    clock.now += 60
    control.reconcile()
    assert control.state["jobs"][key]["status"] == "infra_exhausted"
    assert control.lease(pod_id="pod-c", gpu_idx=0) is None


def test_result_is_idempotent_and_restart_does_not_issue_duplicate_lease(tmp_path, build):
    control, _, ssh, job = setup(tmp_path, build)
    lease = control.lease(pod_id="pod-a", gpu_idx=2)
    resumed = Coordinator(control.path, transport=control.transport, clock=control.clock, lease_ttl_s=60)
    assert resumed.lease(pod_id="pod-a", gpu_idx=2) is None
    assert len([path for path in ssh.files if path.endswith(".json")]) == 2
    message = {"schema": "sn120-liquid-worker-message-v1", "kind": "record", "worker_id": "pod-a:2",
               "lease_id": lease["lease_id"], "record": result_for(job).to_dict()}
    assert resumed.receive(message)
    snapshot = (control.path.read_bytes(), dict(resumed.state))
    assert not resumed.receive(message)
    assert control.path.read_bytes() == snapshot[0]
    again = Coordinator(control.path, transport=control.transport, clock=control.clock, lease_ttl_s=60)
    assert again.state == snapshot[1]
    assert again.state["results"][seat_key(job)]["king_rows"] == []


def test_head_change_requeues_without_charging_infra_and_old_head_cannot_settle(tmp_path, build):
    control, _, _, job = setup(tmp_path, build)
    lease = control.lease(pod_id="pod-a", gpu_idx=0)
    key = seat_key(job)
    assert control.reconcile_head("new-head") == [key]
    assert control.lease(pod_id="pod-c", gpu_idx=0) is None
    assert control.state["jobs"][key]["infra_attempts"] == 0
    message = {"schema": "sn120-liquid-worker-message-v1", "kind": "record", "worker_id": "pod-a:0",
               "lease_id": lease["lease_id"], "record": result_for(job).to_dict()}
    assert not control.receive(message)
    control.enqueue(job, head="new-head")
    replacement = control.lease(pod_id="pod-b", gpu_idx=0)
    assert replacement["head"] == "new-head"
    # A valid old-head result cannot settle the reissued lease either.
    message["lease_id"] = replacement["lease_id"]
    message["worker_id"] = "pod-b:0"
    assert not control.receive(message)


def test_cancelled_or_completed_lease_is_not_repeated(tmp_path, build):
    control, _, _, job = setup(tmp_path, build)
    lease = control.lease(pod_id="pod-a", gpu_idx=0)
    worker = WorkerLoop(control.transport, pod_id="pod-a", gpu_idx=0)
    count = []
    assert worker.run_once(lambda job, lease: count.append(lease["lease_id"]) or result_for(job)) == 1
    assert worker.run_once(lambda job, lease: count.append(lease["lease_id"]) or result_for(job)) == 0
    assert len(count) == 1
    assert control.poll("pod-a:0") == 2
    second_job = make_job(tmp_path, build, 1)
    Path(second_job.batch_path).write_bytes(b"second-test-input")
    control.enqueue(second_job)
    lease2 = control.lease(pod_id="pod-b", gpu_idx=0)
    assert lease2 is not None
    control.reconcile_head("f" * 64)
    Path(job.batch_path).write_bytes(b"private-test-bytes")
    control.enqueue(job, head="f" * 64)
    stale_worker = WorkerLoop(control.transport, pod_id="pod-b", gpu_idx=0)
    assert stale_worker.run_once(lambda job, lease: result_for(job)) == 0
    assert worker.run_once(lambda job, lease: result_for(job)) == 0


def test_coordinator_exchanges_trusted_pool_snapshot_for_active_lease(tmp_path, build):
    job = make_job(tmp_path, build)
    head = contract_head(job)
    identity = PoolIdentity(head, h("sampling"), "vllm-test", h("image"), h("weights"))
    transport = LocalWorkerTransport(tmp_path / "remote")
    pool = CoordinatorPool(tmp_path / "trusted", identity)
    control = Coordinator(tmp_path / "coordinator.json", transport=transport, pool=pool)
    Path(job.batch_path).write_bytes(b"pool-test-input")
    control.enqueue(dataclasses.replace(job, decision=dataclasses.replace(job.decision, preset="pooled"),
                    pod_id="pod-a", vllm_version="vllm-test", task_schedule=("task",)))
    lease = control.lease(pod_id="pod-a", gpu_idx=0)
    assert lease is not None, control.last_delivery_error
    sample = PoolSample("task", 0, 1, 12, False, head, identity.sampling_params_digest,
                        identity.vllm_version, identity.image_digest, "pod-a", job.runner_id,
                        identity.weights_sha256, "merged")
    transport._write("pod-a:0", "outbox", f"{lease['lease_id']}-pool-request-0.json",
                     {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
                      "worker_id": "pod-a:0", "lease_id": lease["lease_id"], "sequence": 0, "rows": [sample.to_dict()]})
    assert control.poll() == 1
    resumed = Coordinator(control.path, transport=transport, pool=pool)
    assert resumed.poll() == 0
    request = {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
               "worker_id": "pod-a:0", "lease_id": lease["lease_id"], "sequence": 2, "rows": []}
    assert not resumed.exchange_pool(request)
    transport._write("pod-a:0", "outbox", f"{lease['lease_id']}-pool-request-1.json",
                     {**request, "sequence": 1, "rows": [dataclasses.replace(sample, pod_id="pod-b").to_dict()]})
    assert resumed.poll() == 0
    transport._write("pod-a:0", "outbox", f"{lease['lease_id']}-pool-request-2.json",
                     {**request, "sequence": 1, "rows": [dataclasses.replace(sample, source="confirmation").to_dict()]})
    assert resumed.poll() == 0
    from sn120_v2.liquid.worker import read_snapshot_envelope
    raw = read_snapshot_envelope(tmp_path / "remote" / "pod-a:0" / "inbox" / f"{lease['lease_id']}-pool-0.json",
                                lease["lease_id"], 0)
    assert PoolSnapshot.from_json(raw).rows == (sample,)
    assert sha256_hex(raw) == (pool.store.directory / "snapshot.json.sha256").read_text().strip()
    assert raw == pool.snapshot_path.read_bytes()


def test_file_inbox_outbox_worker_drain_and_poll(tmp_path, build):
    control, _, ssh, job = setup(tmp_path, build)
    lease = control.lease(pod_id="pod-a", gpu_idx=3)
    worker = WorkerLoop(control.transport, pod_id="pod-a", gpu_idx=3)
    processed = []

    def process(received, pinned):
        processed.append((received, pinned))
        return result_for(received)

    assert worker.run_once(process) == 1
    assert processed[0][0] == job and processed[0][1]["lease_id"] == lease["lease_id"]
    assert control.poll() == 2
    assert control.state["jobs"][seat_key(job)]["status"] == "terminal"
    before = control.path.read_bytes()
    assert control.poll() == 0
    assert control.path.read_bytes() == before
    assert any("/inbox/" in path for path in ssh.files)
    assert any(path.endswith("-heartbeat.json") for path in ssh.files)
    assert any(path.endswith("-record.json") for path in ssh.files)
    # A settled inbox lease is marked cancelled and will not run again.
    assert worker.run_once(process) == 0
    before = control.path.read_bytes()
    assert control.poll() == 0
    assert control.path.read_bytes() == before


def test_failed_delivery_is_requeued_and_http_pull_fails_closed(tmp_path, build):
    class FailedSsh(FakeSsh):
        def put_json(self, pod_id, path, document):
            raise OSError("offline")

    clock = Clock()
    control = Coordinator(tmp_path / "state.json", transport=FileTransport(FailedSsh()),
                          limits=Limits(max_infra_attempts=2), clock=clock, lease_ttl_s=60)
    failed_job = make_job(tmp_path, build)
    Path(failed_job.batch_path).write_bytes(b"delivery-test")
    control.enqueue(failed_job)
    control.lease(pod_id="pod-a", gpu_idx=0)
    assert next(iter(control.state["jobs"].values()))["infra_attempts"] == 1
    assert next(iter(control.state["jobs"].values()))["status"] == "queued"
    with pytest.raises(ConfigError, match="approval"):
        TransportConfig(HttpPullConfig(enabled=True, approved=False, scoped_tokens=("scoped",)))
    with pytest.raises(ConfigError, match="scoped"):
        HttpPullConfig(enabled=True, approved=True)
    assert not HttpPullConfig().enabled
    assert worker_id("pod", 0) == "pod:0"
    with pytest.raises(ConfigError):
        worker_id("../pod", 0)


def test_background_heartbeat_and_exception_release_active_lease(tmp_path, build):
    control, _, ssh, job = setup(tmp_path, build)
    control.lease(pod_id="pod-a", gpu_idx=0)
    worker = WorkerLoop(control.transport, pod_id="pod-a", gpu_idx=0)
    worker.run_once(lambda received, lease: time.sleep(0.06) or result_for(received), heartbeat_s=0.01)
    assert any(message.get("progress") == {"running": True}
               for _, _, message in control.transport.sent)
    first = next(message for _, _, message in control.transport.sent
                 if message.get("kind") == "heartbeat" and message.get("progress") == {"running": True})
    assert first["progress"] == {"running": True}

def test_direct_lease_acceptance_heartbeats_before_a_blocking_fetch(tmp_path, build):
    control, _, _, _ = setup(tmp_path, build)
    transport = LocalWorkerTransport(tmp_path / "remote")
    local = Coordinator(tmp_path / "local.json", transport=transport)
    original = make_job(tmp_path, build)
    Path(original.batch_path).write_bytes(b"private-test-bytes")
    local.enqueue(original)
    lease = local.lease(pod_id="pod-a", gpu_idx=0)
    worker = WorkerLoop(transport, pod_id="pod-a", gpu_idx=0)
    observed = []
    def blocking(received, current):
        observed.extend(document for document in transport._read_box("pod-a:0", "outbox")
                        if document.get("kind") == "heartbeat")
        raise RuntimeError("synthetic blocked fetch")
    with pytest.raises(RuntimeError, match="blocked fetch"):
        worker._process(blocking, original, lease, heartbeat_s=3600,
                        progress={"phase": "fetch", "physical_gpu": 0})
    assert observed[0]["progress"] == {"running": True, "phase": "fetch", "physical_gpu": 0}


def test_worker_loop_exception_releases_active_lease(tmp_path, build):
    control, _, _, _ = setup(tmp_path, build)
    control.lease(pod_id="pod-b", gpu_idx=0)
    failing = WorkerLoop(control.transport, pod_id="pod-b", gpu_idx=0)
    with pytest.raises(RuntimeError):
        failing.run_once(lambda received, lease: (_ for _ in ()).throw(RuntimeError("synthetic")))
    assert failing._active_lease == ""
    with pytest.raises(ConfigError, match="poll and heartbeat"):
        failing.run(lambda job, lease: None, heartbeat_s=0)


def test_local_worker_rewrites_delivered_input_path(tmp_path, build):
    control, _, _, original = setup(tmp_path, build)
    root = tmp_path / "remote"
    transport = LocalWorkerTransport(root)
    local = Coordinator(tmp_path / "local.json", transport=transport)
    local.enqueue(original)
    lease = local.lease(pod_id="pod-a", gpu_idx=0)
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "batch.json").write_bytes(Path(original.batch_path).read_bytes())
    from sn120_v2.liquid.worker import localized_job
    job = localized_job(original, root, lease["lease_id"])
    assert Path(job.batch_path) == root / "inputs" / "batch.json"
    assert Path(job.batch_path).read_bytes() == Path(original.batch_path).read_bytes()
    with pytest.raises(ConfigError, match="digest"):
        localized_job(dataclasses.replace(original, batch_sha256=h("other")), root, lease["lease_id"])
