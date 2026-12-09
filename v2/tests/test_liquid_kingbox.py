"""Central king-box production rollout tests; synthetic CPU fakes only."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from sn120_v2.gpu.plan import install_digest
from sn120_v2.liquid.kingbox import (BoxPlanner, BoxScorerActivity, box_job, claim_frontier,
                                     install_king_serving, sample_box_job, scorer_period)
from sn120_v2.liquid.pooled import PoolSample, PoolSnapshot, sampling_params_digest
from sn120_v2.liquid.runner import contract_for
from sn120_v2.sampling import rollout_seed
from sn120_v2.types import NULL_MODEL

from test_liquid_kingworker import dedicated_job as _dedicated_job


def dedicated_job(build, batch):
    batch.write_bytes(b"synthetic")
    job = _dedicated_job(build, batch)
    return dataclasses.replace(job, king_task_ids=job.task_schedule)


def rows(build, job, task_ids, *, pods=("golden-orbit-6e",), depth=8):
    contract = contract_for(job)
    identity = (contract.head.version_id, sampling_params_digest(contract.params),
                job.vllm_version, install_digest(), contract.head.base_hash)
    return [PoolSample(task, sample, 1.0, 17, False, *identity[:4], pod,
                       f"{pod}-runner", identity[4])
            for task in task_ids for pod in pods for sample in range(depth)]


def test_frontier_fills_positions_then_deepens_evenly(build, tmp_path):
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    tasks = job.task_schedule[:3]
    assert claim_frontier(tasks, {task: 0 for task in tasks}, set())[:5] == [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    initial = rows(build, job, tasks[:1])
    planner = BoxPlanner(tasks, initial, max_depth=12)
    assert planner.claims(4) == [(1, 0), (1, 1), (1, 2), (1, 3)]
    for position, sample in planner.claimed.copy():
        planner.publish(dataclasses.replace(initial[sample], task_id=tasks[position]), position)
    # Claimed work does not advance coverage; all other positions catch up first.
    assert claim_frontier(tasks, {tasks[0]: 8, tasks[1]: 0, tasks[2]: 0}, {(1, 0)})[0] == (1, 1)
    completed = rows(build, job, tasks)
    assert claim_frontier(tasks, {task: 8 for task in tasks}, {(0, 8)}, max_depth=12)[:2] == [
        (0, 9), (0, 10)]
    assert completed


def test_scorer_period_blocks_new_claims_and_resumes_after_budget():
    assert scorer_period(14400, 14400)
    assert scorer_period(14400, 27899)
    assert not scorer_period(14400, 27900)
    planner = BoxPlanner(("task",), (), max_depth=8)
    planner.set_scorer_active(True)
    assert planner.claims(8) == []
    planner.set_scorer_active(False)
    assert planner.claims(2) == [(0, 0), (0, 1)]


def test_one_physical_box_never_counts_as_two_pods(build, tmp_path):
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    task = job.task_schedule[0]
    planner = BoxPlanner(job.task_schedule, rows(build, job, (task,)))
    assert planner.covered() == set()
    assert planner.covered(min_pods=1) == {task}


def test_scorer_activity_resumes_on_done_or_failure_without_reading_rollouts(tmp_path):
    from sn120_v2.generator.epoch import epoch_id
    period = 1796774400  # a four-hour UTC boundary
    activity = BoxScorerActivity(tmp_path, clock=lambda: period)
    assert not activity()
    out = tmp_path / "jobs" / epoch_id(period - 1) / "out"
    out.mkdir(parents=True)
    assert activity()
    (out / "progress.json").write_text('{"epoch":"' + epoch_id(period - 1) + '","stage":"stopped"}')
    assert not activity()
    (out / "progress.json").write_text('{"epoch":"' + epoch_id(period - 1) + '","stage":"checkpointed"}')
    assert activity()
    (out / "DONE").write_bytes(b"marker")
    assert not activity()
    assert not list(tmp_path.rglob("*.jsonl"))


def test_box_sampler_uses_production_identity_and_never_trains(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.liquid import runner as runner_module

    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(dedicated_job(build, batch), pod_id="golden-orbit-6e", king_mode="box")
    monkeypatch.setattr(module, "fetch_head", lambda *args: None)
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "B300")
    trained, published, requests = [], [], []

    class Trainer:
        def train(self, request):
            trained.append(request)
            raise AssertionError("king box never trains")

        def close(self):
            pass

    class Evaluator:
        http = None
        settings = SimpleNamespace(first_port=8100)
        _solo_servers = {0: SimpleNamespace(alive=lambda: True)}

        def _rollout(self, request, url, key, written):
            model, sample, position = key
            task = request.task_ids[position]
            requests.append((position, task, sample, rollout_seed(request.round_seed, task, sample),
                             request.params.temperature, request.params.top_p,
                             request.params.max_output_tokens))
            assert model == NULL_MODEL
            written.append((17,))
            return ("synthetic",)

        def _grade(self, tasks, jobs, replies, request):
            return {key: "P" for key in jobs}

        def _serve_one(self, head, params, table, gpu, model=NULL_MODEL, base_dir=None):
            assert model == NULL_MODEL
            return "http://synthetic"

        def clients_for(self, params):
            return 2

        def close(self):
            pass

    job_seed = job.round_seed
    snapshot = sample_box_job(job, tmp_path / "work", lambda rows: published.append(tuple(rows))
                              or PoolSnapshot(contract_for(job).head.version_id, tuple(rows)),
                              built=SimpleNamespace(trainer=Trainer(), evaluator=Evaluator()),
                              max_claims=10, max_depth=8)
    assert not trained and len(requests) == 10
    assert all(seed == rollout_seed(job_seed, task, sample) for _, task, sample, seed, *_ in requests)
    assert all(temperature == 1.0 and top_p == 0.95 and cap == 65536
               for _, _, _, _, temperature, top_p, cap in requests)
    assert len({(request[0], request[2]) for request in requests}) == len(requests)
    # Concurrent claims open the next uncovered positions rather than waiting
    # for task zero to complete all K samples before admitting task one.
    assert [(request[0], request[2]) for request in requests[:4]] == [
        (0, 0), (0, 1), (1, 0), (1, 1)]
    assert not any((request[0], request[2]) in {(0, 0), (0, 1)}
                   for request in requests[4:])
    local = [row for publication in published for row in publication]
    assert len(local) == 10 and all(row.pod_id == "golden-orbit-6e" for row in local)
    assert snapshot.head_hash == contract_for(job).head.version_id


def test_box_recovers_durable_rows_and_drains_during_scoring(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.liquid import runner as runner_module
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(dedicated_job(build, batch), pod_id="golden-orbit-6e", king_mode="box")
    monkeypatch.setattr(module, "fetch_head", lambda *args: None)
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "B300")
    active = [False]
    completed = []
    submitted = []

    class Evaluator:
        http = None
        settings = SimpleNamespace(first_port=8100)
        _solo_servers = {0: SimpleNamespace(alive=lambda: True)}

        def _rollout(self, request, url, key, written):
            submitted.append(key)
            active[0] = True
            written.append((17,))
            return ("synthetic",)

        def _grade(self, tasks, jobs, replies, request):
            completed.extend(jobs)
            return {key: "P" for key in jobs}

        def _serve_one(self, *args, **kwargs):
            return "http://synthetic"

        def clients_for(self, params):
            return 2

        def close(self):
            pass

    sample_box_job(job, tmp_path / "work", lambda rows: PoolSnapshot(contract_for(job).head.version_id, tuple(rows)),
                   built=SimpleNamespace(trainer=SimpleNamespace(close=lambda: None), evaluator=Evaluator()),
                   scorer_active=lambda: active[0], max_claims=1, sleep=lambda seconds: None)
    assert len(submitted) == 1 and len(completed) == 1
    # The first uncovered position has frontier priority. Once every position
    # has a durable row, the next restart deepens the first position. Once all
    # positions reach sample zero, equal-depth rows preserve frontier order.
    submitted.clear()
    active[0] = False
    sample_box_job(job, tmp_path / "work", lambda rows: PoolSnapshot(contract_for(job).head.version_id, tuple(rows)),
                   built=SimpleNamespace(trainer=SimpleNamespace(close=lambda: None), evaluator=Evaluator()),
                   max_claims=1, sleep=lambda seconds: None)
    assert submitted[0][1:] == (0, 1)
    assert submitted[0][1:] != (0, 0)
    submitted.clear()
    for position in range(1, len(job.task_schedule)):
        sample_box_job(job, tmp_path / "work", lambda rows: PoolSnapshot(contract_for(job).head.version_id, tuple(rows)),
                       built=SimpleNamespace(trainer=SimpleNamespace(close=lambda: None), evaluator=Evaluator()),
                       max_claims=1, sleep=lambda seconds: None)
    submitted.clear()
    sample_box_job(job, tmp_path / "work", lambda rows: PoolSnapshot(contract_for(job).head.version_id, tuple(rows)),
                   built=SimpleNamespace(trainer=SimpleNamespace(close=lambda: None), evaluator=Evaluator()),
                   max_claims=1, sleep=lambda seconds: None)
    assert submitted[0][1:] == (1, 1)


def test_box_serving_is_separate_fp8_and_keeps_shared_compilation(tmp_path, monkeypatch):
    from sn120_v2.gpu.evaluator import server_argv
    from sn120_v2.liquid.schema import VGpuLayout
    calls = []
    evaluator = SimpleNamespace(settings=SimpleNamespace(first_port=8100),
                                spawn=lambda argv, env, log: calls.append((argv, env, log)))
    monkeypatch.setenv("SN120_LIQUID_PHYSICAL_GPU", "3")
    monkeypatch.setenv("SN120_LIQUID_SHARED", str(tmp_path / "shared"))
    from test_liquid_vgpu import fake_vllm_version, public_model
    fake_vllm_version(monkeypatch)
    model = public_model(tmp_path / "model")
    install_king_serving(evaluator, port=9100)
    params = __import__("sn120_v2.params", fromlist=["Params"]).Params()
    evaluator.spawn(server_argv(str(model), 9100, dataclasses.replace(params, eval_merged=True),
                                max_loras=0, merged=True), {}, tmp_path / "engine.log")
    argv, env, _ = calls[0]
    assert argv[argv.index("--dtype") + 1] == "fp8"
    assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.9"
    assert argv[argv.index("--served-model-name") + 1] == NULL_MODEL
    assert "--no-enable-prefix-caching" in argv and "--scheduling-policy=priority" in argv
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["VLLM_CACHE_ROOT"].endswith("compile-cache/0.32.0/Qwen3_5ForCausalLM/vllm")


def test_box_persistent_journal_survives_lease_cleanup(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import worker
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    seen = []
    monkeypatch.setattr("sn120_v2.liquid.kingbox.sample_box_job",
                        lambda job, lease, exchange, journal_work, scorer_active: seen.append(journal_work))
    worker.box_processor(job, tmp_path / "lease", pool_exchange=lambda rows: None,
                         persistent_work=tmp_path / "persistent", scorer_active=lambda: False)
    assert seen == [tmp_path / "persistent"]
    assert seen[0].is_dir() and not (tmp_path / "lease/king_pool").exists()


def test_box_run_once_routes_without_training_or_miner_record(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import worker
    from sn120_v2.liquid.coordinator import LocalWorkerTransport
    from sn120_v2.liquid.schema import VGpuLayout
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(dedicated_job(build, batch), king_mode="box",
                              vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))
    root = tmp_path / "root"
    transport = LocalWorkerTransport(root)
    inbox = root / "local-pod:0/inbox"
    inbox.mkdir(parents=True)
    localized = dataclasses.replace(job, batch_path=str(inbox / "lease-1-batch.json"),
                                    irt_snapshot=None,
                                    irt_snapshot_path=str(inbox / "lease-1-irt-snapshot.json"))
    (inbox / "lease-1-batch.json").write_bytes(b"synthetic")
    (inbox / "lease-1-irt-snapshot.json").write_bytes(b"{}")
    transport._write("local-pod:0", "inbox", "lease-1.json",
                     {"schema": "sn120-liquid-worker-message-v1", "kind": "lease",
                      "lease": {"lease_id": "lease-1", "worker_id": "local-pod:0"},
                      "job": localized.to_dict()})
    calls = []
    monkeypatch.setattr(worker, "reap_gpu", lambda gpu: None)
    monkeypatch.setenv("SN120_KING_BOX_PORT", "9100")
    monkeypatch.setattr(worker, "worker_evidence", worker.worker_evidence)
    monkeypatch.setattr("sn120_v2.liquid.kingbox.sample_box_job",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    worker.run_once(root, "local-pod:0", "lease-1")
    assert len(calls) == 1
    assert calls[0][1]["journal_work"] == root / "local-pod:0/work/box-journal"
    assert not (root / "local-pod:0/work/lease-1/record.json").exists()
    assert not any(message.get("kind") == "record" for message in transport.read("local-pod:0"))


def test_standalone_external_box_uses_priority_local_endpoints_and_pullable_rows(build, tmp_path, monkeypatch):
    import json
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.liquid import runner as runner_module
    from sn120_v2.liquid.pooled import read_snapshot

    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box",
                              pod_id="golden-orbit-6e")
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "B300")
    monkeypatch.setattr(module, "KING_MAX_INFLIGHT", 2)
    checked, requests, served = [], [], []
    peak = {url: 0 for url in module.external_endpoints()}
    active = dict.fromkeys(peak, 0)

    class Http:
        def check(self, url, timeout):
            checked.append(url)
        def reset(self):
            pass

    class Evaluator:
        def __init__(self):
            self.http = Http()
            self.capture = object()
        def _rollout(self, request, url, key, written):
            model, sample, position = key
            requests.append((url, key))
            active[url] += 1
            peak[url] = max(peak[url], active[url])
            written.append((17,))
            active[url] -= 1
            return "synthetic",
        def _grade(self, tasks, jobs, replies, request):
            return {key: "P" for key in jobs}

    evaluator = Evaluator()
    built = SimpleNamespace(evaluator=evaluator)
    snapshot = module.sample_external_job(job, tmp_path / "work", tmp_path / "store", built=built,
                                          max_claims=16, sleep=lambda seconds: None)
    assert all(row.pod_id == "golden-orbit-6e" and row.runner_id == module.BOX_RUNNER
               and row.weights_sha256 == contract_for(job).head.base_hash
               and row.token_count == 17 for row in snapshot.rows)
    assert len(checked) == 8 and all(url.startswith("http://127.0.0.1:810") for url in checked)
    assert evaluator._solo_clients == 2 and evaluator.capture is None
    assert all(value <= 2 for value in peak.values())
    assert not hasattr(built, "trainer")
    assert {url for url, key in requests} == {f"http://127.0.0.1:{8100 + i}" for i in range(8)}
    assert len(snapshot.rows) == 16
    assert all(row.pod_id == "golden-orbit-6e" and row.runner_id == module.BOX_RUNNER
               and row.weights_sha256 == contract_for(job).head.base_hash
               and row.token_count == 17 for row in snapshot.rows)
    pulled = read_snapshot(tmp_path / "store" / snapshot.head_hash / "snapshot.json")
    assert pulled.rows == snapshot.rows
    throughput = json.loads((tmp_path / "store" / snapshot.head_hash / "throughput.json").read_bytes())
    assert throughput["rows"] == 16 and throughput["tokens_per_s"] > 0
    restarted = module.sample_external_job(job, tmp_path / "work2", tmp_path / "store", built=built,
                                           max_claims=1, sleep=lambda seconds: None)
    assert len(restarted.rows) == 17
    assert read_snapshot(tmp_path / "store" / snapshot.head_hash / "snapshot.json").rows == restarted.rows


def test_external_parts_never_launch_vllm_and_check_null_models(build, tmp_path, monkeypatch):
    from sn120_v2.errors import ConfigError
    from sn120_v2.liquid import kingbox as module
    checks = []
    closed = []
    class Http:
        def check(self, url, timeout):
            checks.append(url)
    monkeypatch.setattr(module, "KING_MAX_INFLIGHT", 320)
    built = module.external_box_parts(tmp_path, http=Http(), grades=SimpleNamespace(close=lambda: closed.append(True)))
    assert len(checks) == 8
    assert built.evaluator._serve_one(None, None, None, 7) == "http://127.0.0.1:8107"
    assert built.evaluator.clients_for(build.params()) == 320
    built.evaluator.close()
    assert closed == [True]
    with pytest.raises(ConfigError, match="cannot launch"):
        built.evaluator._serve()
    with pytest.raises(ConfigError, match="KV room"):
        monkeypatch.setattr(module, "KING_MAX_INFLIGHT", 321)
        module.external_box_parts(tmp_path, http=Http(), grades=object())


def test_external_frontier_extends_prefix_and_drains_at_period(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.liquid import runner as runner_module
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "B300")
    monkeypatch.setattr(module, "KING_MAX_INFLIGHT", 2)
    frontier = tmp_path / "frontier.json"
    frontier.write_text("0\n")
    clock = [0.0]
    submitted = []
    class Http:
        def check(self, url, timeout):
            pass
        def reset(self):
            pass
    class Evaluator:
        http = Http()
        capture = None
        def _rollout(self, request, url, key, written):
            submitted.append(key)
            written.append((17,))
            return "synthetic",
        def _grade(self, tasks, jobs, replies, request):
            return {key: "P" for key in jobs}
    # An already observed file supplies a conservative prefix of F+1. Its
    # extension happens on the next admission pass, without changing row keys.
    module.sample_external_job(job, tmp_path / "work", tmp_path / "store",
                               built=SimpleNamespace(evaluator=Evaluator()), frontier_path=frontier,
                               stop=lambda: clock[0] > 0, max_claims=3, sleep=lambda seconds: None)
    assert all(key[2] == 0 for key in submitted[:2])
    assert all(key[2] <= 1 for key in submitted)


def test_external_parts_send_king_priority_with_exact_production_sampling(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.sampling import rollout_seed
    bodies = []

    class Http:
        def check(self, url, timeout):
            pass
        def __call__(self, url, body, timeout):
            bodies.append(body)
            return {"choices": [{"message": {"content": "synthetic"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 17}}

    built = module.external_box_parts(tmp_path, http=Http(), grades=object())
    evaluator = built.evaluator
    evaluator.capture = None
    evaluator.pool = SimpleNamespace(task=lambda task: SimpleNamespace(messages=lambda: []))
    params = build.params(n_tasks=2)
    request = SimpleNamespace(task_ids=("a", "b"), round_seed="0" * 64,
                              deadline=0, params=params)
    written = []
    reply = evaluator._rollout(request, module.external_endpoints()[0],
                               (NULL_MODEL, 3, 1), written)
    assert reply == ("synthetic", False) and written[0][0] == 17
    from sn120_v2.gpu.evaluator import chat_body
    expected = chat_body(NULL_MODEL, [], rollout_seed(request.round_seed, "b", 3), params)
    assert bodies[0]["priority"] == -10
    assert {key: value for key, value in bodies[0].items() if key != "priority"} == expected


def test_external_sampler_keeps_per_engine_cap_when_first_engine_blocks(build, tmp_path, monkeypatch):
    import threading
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.liquid import runner as runner_module
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "B300")
    monkeypatch.setattr(module, "KING_MAX_INFLIGHT", 1)
    gate = threading.Event()
    submitted, lock = [], threading.Lock()

    class Http:
        def check(self, url, timeout):
            pass
        def reset(self):
            pass

    class Evaluator:
        http = Http()
        capture = None
        def _rollout(self, request, url, key, written):
            with lock:
                submitted.append(key)
            if key[2] == 0:
                assert gate.wait(5)
            written.append((17,))
            return "synthetic",
        def _grade(self, tasks, jobs, replies, request):
            return {key: "P" for key in jobs}

    # First-engine saturation must not prevent admissions to the other seven.
    original_claims = module.BoxPlanner.claims
    def claims(self, limit):
        chosen = original_claims(self, limit)
        with lock:
            if len(submitted) + len(chosen) >= 8:
                gate.set()
        return chosen
    monkeypatch.setattr(module.BoxPlanner, "claims", claims)
    module.sample_external_job(job, tmp_path / "work", tmp_path / "store",
                               built=SimpleNamespace(evaluator=Evaluator()),
                               max_claims=8, sleep=lambda seconds: gate.set())
    gate.set()
    assert {(key[2], key[1]) for key in submitted} == {(position, 0) for position in range(8)}


def test_external_head_change_retains_old_store_and_starts_new(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.liquid import runner as runner_module
    from sn120_v2.liquid.pooled import read_snapshot
    from sn120_v2.types import HeadVersion
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    monkeypatch.setattr(runner_module, "gpu_name", lambda device=None: "B300")

    class Http:
        def check(self, url, timeout):
            pass
        def reset(self):
            pass
    class Evaluator:
        http = Http()
        capture = None
        def _rollout(self, request, url, key, written):
            written.append((17,))
            return "synthetic",
        def _grade(self, tasks, jobs, replies, request):
            return {key: "P" for key in jobs}

    built = SimpleNamespace(evaluator=Evaluator())
    old = module.sample_external_job(job, tmp_path / "work", tmp_path / "store", built=built,
                                     max_claims=1, sleep=lambda seconds: None)
    previous = contract_for(job).head
    head = HeadVersion.make(parent_version_id=previous.version_id, base_hash=previous.base_hash,
                            base_fp32_master_digest=previous.base_fp32_master_digest,
                            loras=(), round_id="r000002", applied_at=2000)
    contract = dict(job.contract)
    contract["head"] = {**contract["head"], "head": head.to_dict()}
    rotated = dataclasses.replace(job, contract=contract)
    new = module.sample_external_job(rotated, tmp_path / "work2", tmp_path / "store", built=built,
                                     max_claims=1, sleep=lambda seconds: None)
    assert new.head_hash != old.head_hash
    assert read_snapshot(tmp_path / "store" / old.head_hash / "snapshot.json").rows == old.rows
    assert read_snapshot(tmp_path / "store" / new.head_hash / "snapshot.json").rows == new.rows


def test_external_supervisor_drains_period_then_reloads_new_head(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as module
    from sn120_v2.types import HeadVersion
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"), king_mode="box")
    job_path = tmp_path / "job.json"
    job_path.write_bytes(job.to_json())
    previous = contract_for(job).head
    head = HeadVersion.make(parent_version_id=previous.version_id, base_hash=previous.base_hash,
                            base_fp32_master_digest=previous.base_fp32_master_digest,
                            loras=(), round_id="r000002", applied_at=2000)
    contract = dict(job.contract)
    contract["head"] = {**contract["head"], "head": head.to_dict()}
    rotated = dataclasses.replace(job, contract=contract)
    clock, seen, drained = [0.0], [], []

    class NextPeriod(Exception):
        pass

    def sample(current, work, store, *, stop, **kwargs):
        seen.append((contract_for(current).head.version_id, work))
        if len(seen) == 2:
            raise NextPeriod
        assert not stop()
        clock[0] = 14400.0
        assert stop()
        drained.append(True)
        job_path.write_bytes(rotated.to_json())
        return PoolSnapshot(seen[-1][0], ())

    monkeypatch.setattr(module, "sample_external_job", sample)
    with pytest.raises(NextPeriod):
        module.run_external(job_path, tmp_path / "work", tmp_path / "store",
                            clock=lambda: clock[0], sleep=lambda seconds: None)
    assert drained == [True]
    assert [work.name for _, work in seen] == ["0", "14400"]
    assert seen[1][0] == head.version_id
