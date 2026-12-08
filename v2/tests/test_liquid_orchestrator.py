"""Trusted liquid control tests. All provider, SSH and signer I/O is fake."""
from __future__ import annotations

import dataclasses
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import digest, sha256_hex
from sn120_v2.errors import ConfigError, InfraError
from sn120_v2.irt import IRTSampler, draw_from_snapshot
from sn120_v2.liquid.orchestrator import (Limits, Node, Orchestrator, Seat, check_budget, draw_seed,
                                         lium_rm_argv, main, make_job, ordering_state, plan_costs, run_cli, seat_key, contract_head)
from sn120_v2.liquid.schema import Job, ResultRecord
from sn120_v2.liquid import runner as runner_module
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


def test_spot_preferred_then_secure_and_disappearance_requeues_without_billing_claim(tmp_path, build):
    secure = Node("secure", 1, 1, secure=True, gpu_type="NVIDIA B300")
    spot = Node("spot", 0.5, 1, secure=False, gpu_type="NVIDIA B300")
    limits = Limits()
    plan = plan_costs([secure, spot], [object()], limits)
    assert plan["nodes"][0]["tier"] == "spot"
    plan = plan_costs([secure], [object()], limits)
    assert plan["nodes"][0]["tier"] == "secure"
    control, provider, seats, jobs, _ = setup_control(tmp_path, build, n=1)
    key = seat_key(seats[0])
    control.state["pods"]["spot-pod"] = {"status": "rented", "usd_per_hour": 0.5, "gpus": 1,
                                          "node": "spot", "tier": "spot"}
    control.state["jobs"][key].update(status="running", pod_id="spot-pod")
    assert control.pod_disappeared("spot-pod") == [key]
    assert control.state["jobs"][key]["status"] == "queued"
    row = json.loads((tmp_path / "state/preemptions.jsonl").read_text())
    assert row["billing_stopped_verified"] is False
    rental = json.loads((tmp_path / "state/rentals.jsonl").read_text())
    assert rental["event"] == "pod_disappeared_preempted" and rental["tier"] == "spot"
    assert not provider.released



    assert not check_budget(295, 6, 300).allowed
    assert lium_rm_argv("exact-pod-id") == ["lium", "rm", "exact-pod-id"]
    control, provider, seats, jobs, _ = setup_control(tmp_path, build, limits=Limits(usd_per_hour_cap=10), n=1)
    with pytest.raises(ConfigError):
        control.dispatch_next(node=Node("node", 11, 1, gpu_type="NVIDIA B300"), expected=jobs[0], known_hosts=tmp_path / "hosts",
                              key_path=tmp_path / "key", execute=True)
    assert not provider.rented
    control.limits = dataclasses.replace(control.limits, usd_per_hour_cap=20)
    control.dispatch_next(node=Node("node", 11, 1, gpu_type="NVIDIA B300"), expected=jobs[0], known_hosts=tmp_path / "hosts",
                          key_path=tmp_path / "key", execute=True)
    assert provider.released == ["pod-1"]
    assert not provider.live
    assert control.state["pods"]["pod-1"]["status"] == "released"


def test_whole_node_runs_two_independent_jobs(tmp_path, build):
    control, provider, seats, jobs, dispatches = setup_control(tmp_path, build)
    # A direct whole-node rent uses the same persistent state as the CLI.
    node = Node("node", 5, 2, splittable=False, whole_node_usd_hour=10, gpu_type="NVIDIA B300")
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
        control.dispatch_next(node=Node("node", 5, 1, gpu_type="NVIDIA B300"), expected=jobs[0], known_hosts=tmp_path / "hosts",
                              key_path=tmp_path / "key", execute=True)
    key = seat_key(seats[0])
    assert control.state["jobs"][key]["status"] == "queued"
    assert control.state["jobs"][key]["infra_attempts"] == 1
    control.dispatch_next(node=Node("node", 5, 1, gpu_type="NVIDIA B300"), expected=jobs[0], known_hosts=tmp_path / "hosts",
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


def test_pooled_winner_must_recompute_from_trusted_snapshot(tmp_path, build):
    control, _, seats, jobs, _ = setup_control(tmp_path, build, n=1)
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.coordinator import CoordinatorPool
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, pooled_score_tasks, read_snapshot, sampling_params_digest
    expected = dataclasses.replace(jobs[0], decision=dataclasses.replace(jobs[0].decision, preset="pooled"),
                                   task_schedule=tuple(f"t{i:03d}" for i in range(8)), pod_id="pod-a",
                                   vllm_version="vllm-test")
    identity = PoolIdentity(contract_head(expected), sampling_params_digest(contract(build).params),
                            "vllm-test", install_digest(), contract(build).manifest.head.base_hash)
    pool = CoordinatorPool(tmp_path / "trusted", identity)
    pool.exchange(tuple(PoolSample(f"t{i:03d}", 0, float(i % 2), 10, False, identity.head_hash,
                                  identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                                  "pod-a", expected.runner_id, identity.weights_sha256, "merged") for i in range(8)))
    expected = dataclasses.replace(expected, king_pool_path=str(pool.snapshot_path),
                                   king_pool_sha256=sha256_hex(pool.snapshot_path.read_bytes()))
    from sn120_v2.liquid.pooled import reorder_draw
    draw = reorder_draw(draw_from_snapshot(snapshot(build), expected.round_seed, 8), expected.task_schedule)
    from sn120_v2.judging import pass_rates
    challenger = ("PPPPPPPP",)
    rates = pass_rates(tuple(text.replace("C", "F") for text in challenger), 8)
    score = pooled_score_tasks(draw.task_ids, rates, read_snapshot(pool.snapshot_path).rows,
                               task_weights=draw.weights, challenger_samples=len(challenger),
                               z_crown=contract(build).params.crown_bar)
    record = ResultRecord("sn120-liquid-result-v1", expected.runner_id, expected.batch_sha256, expected.hotkey,
                          expected.uid, expected.registration_block, contract_head(expected), contract(build).params.params_hash,
                          expected.round_seed, expected.block_hash, digest(draw.to_dict()), "win",
                          z=score.z, delta=score.delta, se=score.cluster_se, n=score.n,
                          king_pool_n_king=score.n_king, king_pool_estimator="cluster",
                          king_pool_cluster_se=score.cluster_se, king_pool_cluster_z=score.cluster_z,
                          king_pool_bernoulli_se=score.se, king_pool_bernoulli_z=score.delta / score.se,
                          king_pool_identity=dataclasses.asdict(identity), king_pool_sha256=expected.king_pool_sha256,
                          challenger_outcomes=challenger, install_digest=install_digest())
    key = seat_key(seats[0])
    control.state["jobs"][key]["runner_id"] = expected.runner_id
    accepted = control.collect(record, expected)
    assert accepted["record"]["status"] == "win"
    control.state["jobs"][key]["record_sha256"] = None
    with pytest.raises(InfraError, match="rerun"):
        control.collect(dataclasses.replace(record, king_pool_rerun=True), expected)
    control.state["jobs"][key]["record_sha256"] = None
    with pytest.raises(InfraError, match="cluster SE"):
        control.collect(dataclasses.replace(record, king_pool_cluster_se=1.0), expected)
    control.state["jobs"][key]["record_sha256"] = None
    with pytest.raises(InfraError, match="cannot be reproduced"):
        control.collect(dataclasses.replace(record, z=99.0), expected)


def test_small_runtime_leases_verifies_crown_and_persists_audit_records(tmp_path, build):
    from sn120_v2.liquid.runtime import LiquidRuntime
    control, _, _, jobs, _ = setup_control(tmp_path, build, n=1)
    expected = dataclasses.replace(jobs[0], decision=dataclasses.replace(jobs[0].decision, preset="pooled"),
                                   task_schedule=tuple(f"t{i:03d}" for i in range(8)), pod_id="pod-a",
                                   vllm_version="vllm-test")
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.coordinator import CoordinatorPool, LocalWorkerTransport
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, pooled_score_tasks, read_snapshot, reorder_draw, sampling_params_digest
    from sn120_v2.liquid.orchestrator import Limits
    identity = PoolIdentity(contract_head(expected), sampling_params_digest(contract(build).params),
                            "vllm-test", install_digest(), contract(build).manifest.head.base_hash)
    pool = CoordinatorPool(tmp_path / "runtime-trusted", identity)
    runtime = LiquidRuntime(tmp_path / "runtime", transport=LocalWorkerTransport(tmp_path / "remote"),
                            pool=pool, signer=control.signer, clock=control.clock)
    assert runtime.run_once(["pod-a:0"])["leases"] == 0
    runtime.enqueue([expected])
    assert runtime.run_once(["pod-a:0"])["leases"] == 1
    row = runtime.coordinator.state["jobs"][seat_key(expected)]
    lease = row["lease_id"]
    sample = PoolSample("t000", 0, 0, 10, False, identity.head_hash, identity.sampling_params_digest,
                        identity.vllm_version, identity.image_digest, "pod-a", expected.runner_id,
                        identity.weights_sha256)
    request = {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
               "worker_id": "pod-a:0", "lease_id": lease}
    assert runtime.coordinator.exchange_pool({**request, "sequence": 0, "rows": [sample.to_dict()]})
    row = runtime.coordinator.state["jobs"][seat_key(expected)]
    assert row["pool_snapshot_path"].endswith(f"{lease}-0.json")
    assert Path(row["pool_snapshot_path"]).read_bytes() == pool.snapshot_path.read_bytes()
    remaining = tuple(PoolSample(f"t{i:03d}", 0, float(i % 2), 10, False, identity.head_hash,
                                 identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                                 "pod-a", expected.runner_id, identity.weights_sha256) for i in range(1, 8))
    assert runtime.coordinator.exchange_pool(
        {**request, "sequence": 1, "rows": [sample.to_dict() for sample in remaining]})
    assert row["pool_snapshot_path"].endswith(f"{lease}-1.json")
    assert Path(row["pool_snapshot_path"]).read_bytes() == pool.snapshot_path.read_bytes()
    draw = reorder_draw(draw_from_snapshot(snapshot(build), expected.round_seed, 8), expected.task_schedule)
    from sn120_v2.judging import pass_rates
    challenger = ("PPPPPPPP",)
    score = pooled_score_tasks(draw.task_ids, pass_rates(challenger, 8), read_snapshot(pool.snapshot_path).rows,
                               task_weights=draw.weights, z_crown=contract(build).params.crown_bar)
    record = ResultRecord("sn120-liquid-result-v1", expected.runner_id, expected.batch_sha256, expected.hotkey,
                          expected.uid, expected.registration_block, contract_head(expected), contract(build).params.params_hash,
                          expected.round_seed, expected.block_hash, digest(draw.to_dict()), "win",
                          z=score.z, delta=score.delta, se=score.cluster_se, n=score.n,
                          king_pool_n_king=score.n_king, king_pool_estimator="cluster",
                          king_pool_cluster_se=score.cluster_se, king_pool_cluster_z=score.cluster_z,
                          king_pool_bernoulli_se=score.se, king_pool_bernoulli_z=score.delta / score.se,
                          king_pool_identity=dataclasses.asdict(identity), king_pool_sha256=expected.king_pool_sha256,
                          challenger_outcomes=challenger, install_digest=install_digest())
    record = dataclasses.replace(record, king_pool_sha256=sha256_hex(pool.snapshot_path.read_bytes()))
    runtime.coordinator.transport.result("pod-a:0", lease, record)
    assert Path(row["pool_snapshot_path"]).read_bytes() == pool.snapshot_path.read_bytes()
    assert runtime.poll() == {"messages": 1, "records": 1}
    assert runtime.poll() == {"messages": 0, "records": 0}
    proposals = json.loads((tmp_path / "runtime" / "proposals.json").read_text())
    assert proposals["confirm_next"][0]["record_sha256"] == record.digest()
    assert len((tmp_path / "runtime" / "liquid_results.jsonl").read_text().splitlines()) == 1
    resumed = LiquidRuntime(tmp_path / "runtime", transport=runtime.transport,
                            pool=pool, signer=control.signer, clock=control.clock)
    assert resumed.coordinator.state["jobs"][seat_key(expected)]["pool_rows"] == [
        sample.to_dict(), *(sample.to_dict() for sample in remaining)]
    assert resumed.audit.state["jobs"][seat_key(expected)]["status"] == "winner"
    # Deliberately no prod journal or assessment-writer state is created.


def test_ssh_pooled_two_chunk_exchange_and_final_snapshot(tmp_path, build):
    from sn120_v2.gpu.plan import install_digest
    from sn120_v2.liquid.coordinator import CoordinatorPool
    from sn120_v2.liquid.orchestrator import SshDispatcher
    from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, read_snapshot, sampling_params_digest
    from sn120_v2.liquid.runner import PodKingPool, file_pool_exchange
    original = setup_control(tmp_path, build, n=1)[3][0]
    job = dataclasses.replace(original,
                              decision=dataclasses.replace(original.decision, preset="pooled"),
                              task_schedule=tuple(f"t{i:03d}" for i in range(8)), pod_id="pod-a", vllm_version="vllm-test")
    identity = PoolIdentity(contract_head(job), sampling_params_digest(contract(build).params),
                            "vllm-test", install_digest(), contract(build).manifest.head.base_hash)
    pool = CoordinatorPool(tmp_path / "trusted", identity)
    remote = tmp_path / "remote"
    remote.mkdir()

    def runner():
        original_gpu_name = runner_module.gpu_name
        runner_module.gpu_name = lambda device=None: "NVIDIA B300"
        store = PodKingPool(job, remote, identity, exchange=file_pool_exchange(remote, timeout_s=5))
        runner_module.gpu_name = original_gpu_name
        for chunk in range(2):
            store.append([PoolSample(f"t{index:03d}", 0, float(index % 2), 10, False,
                                     identity.head_hash, identity.sampling_params_digest, identity.vllm_version,
                                     identity.image_digest, "pod-a", job.runner_id, identity.weights_sha256)
                          for index in range(chunk * 4, chunk * 4 + 4)])
            snapshot = store.refresh()
            assert snapshot.metadata["admitted_rows"] == (chunk + 1) * 4
        (remote / "record.json").write_bytes(b'{"result":"synthetic"}\n')

    errors = []
    def guarded_runner():
        try:
            runner()
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=guarded_runner)

    def command(argv, **kwargs):
        if argv[0] == "scp":
            source, destination = argv[-2:]
            if destination.startswith("root@pod:"):
                shutil.copyfile(source, destination.split(":", 1)[1])
            else:
                shutil.copyfile(source.split(":", 1)[1], destination)
        elif "ls " in argv[-1]:
            paths = sorted(remote.glob("pool-request-*.json"))
            return SimpleNamespace(returncode=0, stdout="".join(f"{path}\n" for path in paths))
        elif argv[-1].startswith("rm -- "):
            Path(argv[-1].removeprefix("rm -- ")).unlink(missing_ok=True)
        return SimpleNamespace(returncode=0, stdout="")

    class Process:
        returncode = None
        def poll(self):
            return None if thread.is_alive() else 0
        def kill(self):
            raise AssertionError("runner should finish cleanly")
        def wait(self):
            thread.join()
    thread.start()
    dispatcher = SshDispatcher(command, pool=pool, poll_s=0.01,
                               process_factory=lambda *args, **kwargs: Process())
    dispatcher._run_pooled(["ssh", "pod", "cd /work && python -m sn120_v2.liquid.runner"], str(remote))
    thread.join()
    assert not errors
    assert len(read_snapshot(pool.snapshot_path).rows) == 8
    assert not tuple(remote.glob("pool-request-*.json"))
    assert tuple(sorted(path.name for path in remote.glob("king-pool-response-*"))) == (
        "king-pool-response-0.json", "king-pool-response-0.json.sha256",
        "king-pool-response-1.json", "king-pool-response-1.json.sha256")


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
    provider.nodes = lambda secure=True, **kwargs: [Node("node", 5, 2, splittable=None, whole_node_usd_hour=10, gpu_type="NVIDIA B300")]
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
        control.dispatch_next(node=Node("node", 5, 1, gpu_type="NVIDIA B300"), expected=jobs[0], known_hosts=tmp_path / "hosts",
                              key_path=tmp_path / "key")
    with pytest.raises(ConfigError, match="execute"):
        control.release_all()
