"""Dedicated whole-GPU king sampling; synthetic tasks and CPU fakes only."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

from sn120_v2.gpu.solo import SoloSettings
from sn120_v2.liquid.decide import DecisionSettings
from sn120_v2.liquid.kingworker import king_ticket, run_king_job
from sn120_v2.liquid.pooled import PoolIdentity, PoolSnapshot
from sn120_v2.liquid.runner import PooledSoloScheduler, PodKingPool, contract_for
from sn120_v2.liquid.schema import Job, VGpuLayout
from sn120_v2.liquid.vgpu import VGpuEvaluator
from sn120_v2.sampling import rollout_seed
from sn120_v2.types import NULL_MODEL

from test_liquid_runner import make_job


def dedicated_job(build, batch: Path) -> Job:
    ticket = build.ticket(n_entries=1, n_tasks=8)
    job = make_job(build, batch)
    return dataclasses.replace(job, decision=DecisionSettings(preset="pooled"),
                               king_mode="own", execution_role="king",
                               task_schedule=ticket.draw.task_ids,
                               king_task_ids=(ticket.draw.task_ids[1], ticket.draw.task_ids[3]),
                               pod_id="pod-a", vllm_version="test-vllm",
                               vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))


def test_dedicated_job_samples_only_assigned_tasks_with_production_seed(build, tmp_path):
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dedicated_job(build, batch)
    contract, draw, ticket = king_ticket(job)
    assert draw.task_ids == job.king_task_ids
    assert ticket.params.n_gpus == 1
    assert ticket.params.null_samples_per_task == 8
    assert ticket.params.samples_per_task == contract.params.samples_per_task
    assert ticket.params.temperature == contract.params.temperature
    assert ticket.params.max_output_tokens == contract.params.max_output_tokens
    for task in ticket.draw.task_ids:
        for sample in range(ticket.params.null_samples):
            assert rollout_seed(ticket.draw.round_seed, task, sample) == rollout_seed(job.round_seed, task, sample)


def test_king_lifecycle_streams_measured_rows_without_training(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingworker as module
    from sn120_v2.liquid import runner as runner_module

    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(dedicated_job(build, batch), king_sample_start=24)
    monkeypatch.setattr(module, "fetch_head", lambda *args: None)
    monkeypatch.setattr(module, "install_digest", lambda: "synthetic-image")
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "synthetic")
    trained, served, publications = [], [], []

    class Trainer:
        def train(self, request):
            trained.append(request)
            raise AssertionError("king job must never train a miner")
        def close(self):
            pass

    class Evaluator:
        http = None
        _solo_servers = {0: SimpleNamespace(alive=lambda: True)}
        def _rollout(self, request, url, job, written):
            model, sample, index = job
            assert model == NULL_MODEL and 24 <= sample < 32
            task = request.task_ids[index]
            assert rollout_seed(request.round_seed, task, sample) == rollout_seed(job_seed, task, sample)
            written.append((17,))
            return ("synthetic",)
        def _grade(self, tasks, jobs, replies, request):
            return {job: "P" for job in jobs}
        def _serve_one(self, head, params, table, gpu, model=NULL_MODEL, base_dir=None):
            served.append((gpu, model))
            return "http://synthetic"
        def clients_for(self, params):
            return 1
        def solo_worker(self, ticket, trained, deadline, gpu):
            from sn120_v2.liquid.runner import PooledSoloWorker
            return PooledSoloWorker(self, ticket, trained, deadline, gpu)
        def close(self):
            pass

    built = SimpleNamespace(trainer=Trainer(), evaluator=Evaluator())
    job_seed = job.round_seed
    original_result = runner_module.LiquidSoloScheduler.result
    local_results = []
    def observed_result(scheduler, model, sample, index, code):
        if model == NULL_MODEL:
            local_results.append((sample, index, code))
        return original_result(scheduler, model, sample, index, code)
    monkeypatch.setattr(runner_module.LiquidSoloScheduler, "result", observed_result)
    run_king_job(job, tmp_path, lambda rows: publications.append(tuple(rows)) or PoolSnapshot(contract_for(job).head.version_id, ()), built=built)
    assert not trained and served == [(0, NULL_MODEL)]
    rows = tuple(row for publication in publications for row in publication)
    assert {(row.task_id, row.sample_idx, row.token_count, row.reward) for row in rows} == {
        (task, sample, 17, 1.0) for task in job.king_task_ids for sample in range(24, 32)}
    assert all(row.runner_id == job.runner_id and row.pod_id == job.pod_id for row in rows)
    assert {(sample, index) for sample, index, _ in local_results} == {
        (sample, index) for sample in range(8) for index in range(2)}


def test_challenger_and_king_launch_one_full_engine(build, tmp_path, monkeypatch):
    monkeypatch.setenv("SN120_LIQUID_SHARED", str(tmp_path / "shared"))
    from test_liquid_vgpu import public_model, fake_vllm_version
    public_model(tmp_path)
    fake_vllm_version(monkeypatch)
    ticket = build.ticket(n_entries=1, n_tasks=8)
    original = build.ticket()
    head = original.head
    for role, king_mode in (("challenger", "pooled"), ("king", "own")):
        layout = VGpuLayout(slots=1, king_slot=0, shares=(0.90,))
        spawns = []
        class Spawn:
            def __init__(self, argv, env, log):
                spawns.append((argv, env, log))
            def alive(self):
                return True
            def stop(self):
                pass
        class Store:
            root = tmp_path
            def get(self, key):
                return b"{}"
        evaluator = VGpuEvaluator(Store(), SimpleNamespace(work_dir=tmp_path, image_digest=build.image),
                                  None, None, spawn=Spawn, http=lambda url, body, timeout: {},
                                  settings=SimpleNamespace(first_port=8100, start_timeout_s=0,
                                                           free_timeout_s=0, clients_per_server=1),
                                  memory_reader=lambda device: (0, 200000), vgpu=layout)
        evaluator._liquid_job = SimpleNamespace(execution_role=role, king_mode=king_mode)
        evaluator._start_one(head, build.params(), 1, 0, base_dir=tmp_path)
        assert len(spawns) == 1
        argv, env, _ = spawns[0]
        if role == "challenger":
            assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.92"
            assert argv[argv.index("--max-num-seqs") + 1] == "1024"
            assert argv[argv.index("--compilation-config") + 1] == '{"max_cudagraph_capture_size":1024}'
            assert evaluator._solo_server_clients[0] == 1024
        else:
            assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.9"
            assert "--compilation-config" not in argv
        assert argv[-2:] == ["--no-enable-prefix-caching", "--scheduling-policy=priority"]
        assert argv.count("--scheduling-policy=priority") == 1
        assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_worker_loop_emits_king_completion_not_a_miner_record(tmp_path, build):
    import json
    from sn120_v2.liquid.coordinator import LocalWorkerTransport, WorkerLoop

    transport = LocalWorkerTransport(tmp_path)
    worker = WorkerLoop(transport, pod_id="pod-a", gpu_idx=0)
    # The execution role is immutable job metadata, not processor behavior.
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dedicated_job(build, batch)
    worker._process(lambda received, lease: None, job, {"lease_id": "king-local"}, heartbeat_s=60)
    message = json.loads((tmp_path / "pod-a:0" / "outbox" / "king-local-heartbeat.json").read_bytes())
    assert message["kind"] == "heartbeat"
    assert message["progress"] == {"running": False, "completed": True}
    assert not (tmp_path / "pod-a:0" / "outbox" / "king-local-record.json").exists()


def test_network_challenger_never_claims_local_king(build, tmp_path):
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(dedicated_job(build, batch), execution_role="challenger", king_mode="pooled", king_task_ids=())
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2))
    runner = SimpleNamespace(settings=SoloSettings(poll_s=0), evaluator=SimpleNamespace(http=None))
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, ()))
    pool.gpu_name = "synthetic"
    scheduler = PooledSoloScheduler(runner, ticket, 1000, job=job, pool_store=pool)
    scheduler.training_finished()
    assert scheduler.steal(0, NULL_MODEL, NULL_MODEL) is None
    assert not pool.rows
