"""Trusted liquid control tests. All provider, SSH and signer I/O is fake."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import digest, sha256_hex
from sn120_v2.errors import ConfigError, InfraError
from sn120_v2.irt import IRTSampler, draw_from_snapshot
from sn120_v2.liquid.orchestrator import (Limits, Node, Orchestrator, Seat, check_budget, draw_seed,
                                         lium_rm_argv, main, make_job, ordering_state, run_cli, seat_key, contract_head)
from sn120_v2.liquid.schema import Job, ResultRecord
from sn120_v2.replicate import Contract
from sn120_v2.types import HeadManifest


def contract(build):
    ticket = build.ticket(params=build.params(n_gpus=2))
    manifest = build.parent(ticket.head).manifest
    return Contract({"params": ticket.params.to_dict(), "head": manifest.to_dict()}, ticket.params, manifest)


def snapshot(build):
    return dict(IRTSampler([f"t{i:03d}" for i in range(8)], build.params()).public_snapshot())


def setup_control(tmp_path, build, *, limits=Limits(max_parallel=2), fail_first=False, n=2):
    class Provider:
        def __init__(self):
            self.rented, self.released, self.live, self.calls = [], [], set(), 0
        def rent(self, node, *, gpus, name, ttl_s):
            self.calls += 1
            pod_id = f"pod-{self.calls}"
            self.rented.append((pod_id, gpus, ttl_s))
            self.live.add(pod_id)
            return {"id": pod_id, "host": "127.0.0.1"}
        def release(self, pod_id):
            assert pod_id in self.live
            self.released.append(pod_id)
            self.live.remove(pod_id)
    provider = Provider()
    records, dispatches = [], []
    seats = [Seat(f"hk{i}", i, 100 + i, sha256_hex(f"batch-{i}".encode()), i) for i in range(n)]
    jobs = []
    for i, seat in enumerate(seats):
        path = tmp_path / f"batch-{i}.json"
        path.write_bytes(b"synthetic")
        jobs.append(make_job(seat, contract(build), snapshot(build), block_hash=sha256_hex(b"block"), batch_path=str(path)))
    class Dispatcher:
        def __call__(self, *, host, job_dir, remote_work, known_hosts, key_path):
            job = Job.from_json((job_dir / "job.json").read_bytes())
            dispatches.append((job.runner_id, host))
            if fail_first and len(dispatches) == 1:
                raise InfraError("synthetic transport failure")
            index = next(i for i, expected in enumerate(jobs) if expected.runner_id == job.runner_id)
            record = ResultRecord("sn120-liquid-result-v1", job.runner_id, job.batch_sha256, job.hotkey, job.uid,
                                  job.registration_block, contract(build).manifest.head.version_id, contract(build).params.params_hash,
                                  job.round_seed, job.block_hash,
                                  digest(draw_from_snapshot(snapshot(build), job.round_seed, 8).to_dict()),
                                  "win", z=2.0 + index, delta=0.2, se=0.05, n=8)
            return record.to_json()
    control = Orchestrator(tmp_path / "state" / "state.json", limits=limits, provider=provider,
                           dispatcher=Dispatcher(), signer=type("Signer", (), {
                               "sign": lambda self, payload: b"signature", "public_key": lambda self: b"public"})(),
                           clock=lambda: 1800000000)
    for seat, job in zip(seats, jobs):
        control.enqueue(seat)
    return control, provider, seats, jobs, dispatches


def test_cap_and_exact_id_release(tmp_path, build):
    assert not check_budget(295, 6, 300).allowed
    assert lium_rm_argv("exact-pod-id") == ["lium", "rm", "exact-pod-id"]
    control, provider, seats, jobs, _ = setup_control(tmp_path, build, limits=Limits(usd_per_hour_cap=10), n=1)
    with pytest.raises(ConfigError):
        control.dispatch_next(node=Node("node", 11, 1), expected=jobs[0], known_hosts=tmp_path / "hosts",
                              key_path=tmp_path / "key", execute=True)
    assert not provider.rented
    control.limits = dataclasses.replace(control.limits, usd_per_hour_cap=20)
    control.dispatch_next(node=Node("node", 11, 1), expected=jobs[0], known_hosts=tmp_path / "hosts",
                          key_path=tmp_path / "key", execute=True)
    assert provider.released == ["pod-1"]
    assert not provider.live
    assert control.state["pods"]["pod-1"]["status"] == "released"


def test_whole_node_runs_two_independent_jobs(tmp_path, build):
    control, provider, seats, jobs, dispatches = setup_control(tmp_path, build)
    # A direct whole-node rent uses the same persistent state as the CLI.
    node = Node("node", 5, 2, splittable=False, whole_node_usd_hour=10)
    pod = provider.rent(node, gpus=2, name="synthetic", ttl_s=100)
    control.state["pods"][pod["id"]] = {"status": "rented", "usd_per_hour": 10, "gpus": 2, "node": "node"}
    assignments = []
    for seat, job in zip(seats, jobs):
        key = seat_key(seat)
        control.state["jobs"][key].update(status="rented", pod_id=pod["id"], runner_id=job.runner_id,
                                           head=contract_head(job), job=job.to_dict())
        assignments.append((key, job))
    control.save()
    control.run_many(pod["id"], pod, assignments, tmp_path / "hosts", tmp_path / "key")
    control._release(pod["id"])
    assert len(dispatches) == 2
    assert len(provider.rented) == 1 and provider.rented[0][1] == 2
    assert all(control.state["jobs"][seat_key(seat)]["status"] == "winner" for seat in seats)


def test_infra_retry_uses_a_fresh_pod_and_head_change_requeues(tmp_path, build):
    control, provider, seats, jobs, dispatches = setup_control(tmp_path, build, fail_first=True, n=1)
    with pytest.raises(InfraError):
        control.dispatch_next(node=Node("node", 5, 1), expected=jobs[0], known_hosts=tmp_path / "hosts",
                              key_path=tmp_path / "key", execute=True)
    key = seat_key(seats[0])
    assert control.state["jobs"][key]["status"] == "queued"
    assert control.state["jobs"][key]["infra_attempts"] == 1
    control.dispatch_next(node=Node("node", 5, 1), expected=jobs[0], known_hosts=tmp_path / "hosts",
                          key_path=tmp_path / "key", execute=True)
    assert provider.released == ["pod-1", "pod-2"]
    assert len(set(host for _, host in dispatches)) == 1
    assert control.state["jobs"][key]["status"] == "winner"
    control.reconcile_head("new-head")
    assert control.state["jobs"][key]["status"] == "queued"


def test_restart_does_not_double_rent_active_pod_and_release_failure_recovers(tmp_path, build):
    control, provider, seats, jobs, _ = setup_control(tmp_path, build, n=1)
    control.state["pods"]["pod-existing"] = {"status": "release_failed", "usd_per_hour": 5, "gpus": 1, "node": "node"}
    control.state["jobs"][seat_key(seats[0])].update(status="dispatched", pod_id="pod-existing", runner_id=jobs[0].runner_id)
    control.save()
    provider.live.add("pod-existing")
    resumed = Orchestrator(control.path, provider=provider, limits=control.limits)
    assert resumed.resume(execute=True) == []
    assert resumed.state["jobs"][seat_key(seats[0])]["status"] == "dispatched"
    resumed.state["pods"]["pod-existing"]["status"] = "released"
    assert resumed.resume(execute=True) == [seat_key(seats[0])]
    assert resumed.state["jobs"][seat_key(seats[0])]["status"] == "queued"


def test_multiple_winners_are_z_ranked_and_old_heads_requeue(build):
    rows = []
    for i, (head, z) in enumerate((("head", 2.0), ("head", 4.0), ("old", 9.0))):
        rows.append(ResultRecord("sn120-liquid-result-v1", f"r{i}", sha256_hex(f"b{i}".encode()), f"hk{i}", i, 100,
                                 head, "params", "seed", sha256_hex(b"block"), "draw", "win", z=z))
    ordering = ordering_state(rows, "head")
    assert [row["runner_id"] for row in ordering.confirm] == ["r1", "r0"]
    assert ordering.confirm[0]["action"] == "confirm_next"
    assert ordering.confirm[1]["action"] == "wait_other_winner"
    assert ordering.requeue == (seat_key(rows[2]),)


def test_run_cli_split_failure_uses_whole_node_and_refuses_dry_run(tmp_path, build):
    control, provider, seats, jobs, dispatches = setup_control(tmp_path, build, n=2)
    signer = control.signer
    split_attempts = []
    original_rent = provider.rent
    def rent(node, *, gpus, name, ttl_s):
        split_attempts.append(gpus)
        if gpus == 1:
            raise InfraError("synthetic split unsupported")
        return original_rent(node, gpus=gpus, name=name, ttl_s=ttl_s)
    provider.rent = rent
    provider.nodes = lambda secure=True: [Node("node", 5, 2, splittable=None, whole_node_usd_hour=10)]
    mining = tmp_path / "mining.json"
    mining.write_text(json.dumps(jobs[0].contract))
    head = tmp_path / "head.json"
    head.write_text(json.dumps({"head_version_id": contract_head(jobs[0])}))
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot(build)))
    args = SimpleNamespace(contract=str(mining), irt_snapshot=str(snapshot_path), head=str(head),
                           cap=300, max_parallel=2, max_infra_attempts=3, state_dir=str(tmp_path / "cli"),
                           block_hash=jobs[0].block_hash, decision_preset="prod", king="own", king_bank=None, serve="merged")
    class Dispatcher:
        def __init__(self, batch_path):
            self.batch_path = batch_path
        def __call__(self, **kwargs):
            return control.dispatcher(**kwargs)
    result = run_cli(args, seats, batch_reader=lambda seat: b"synthetic", provider=provider,
                     dispatcher_factory=Dispatcher, signer=signer, known_hosts=tmp_path / "hosts", key_path=tmp_path / "key")
    assert result["executed"] == 2
    assert split_attempts == [1, 2]
    assert len(dispatches) == 2
    assert provider.rented[-1][1] == 2
    assert not provider.live
    saved = json.loads((tmp_path / "cli" / "orchestrator-state.json").read_text())
    assert all(job["status"] == "winner" for job in saved["jobs"].values())
    with pytest.raises(ConfigError, match="execute"):
        control.dispatch_next(node=Node("node", 5, 1), expected=jobs[0], known_hosts=tmp_path / "hosts",
                              key_path=tmp_path / "key")
    with pytest.raises(ConfigError, match="execute"):
        control.release_all()
