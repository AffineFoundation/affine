"""CPU bootstrap planning tests; nvidia-smi and Popen are always fake."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.liquid.bootstrap import bootstrap, parse_gpu_count, runner_plan


def test_pure_plan_has_one_work_log_and_visible_device_per_gpu(tmp_path):
    plan = runner_plan(3, tmp_path / "work", tmp_path / "logs", lease_loop=tmp_path / "lease-loop")
    assert len(plan) == 3
    assert [item.gpu for item in plan] == [0, 1, 2]
    assert [item.cuda_visible_devices for item in plan] == ["0", "1", "2"]
    assert [item.work for item in plan] == [tmp_path / "work"] * 3
    assert [item.log for item in plan] == [tmp_path / "logs" / f"gpu-{i}.log" for i in range(3)]
    assert all(item.argv == (str(tmp_path / "lease-loop"), str(item.work / f"gpu-{item.gpu}"), str(item.log)) for item in plan)
    assert not (tmp_path / "work").exists()
    default = runner_plan(1, tmp_path / "work", tmp_path / "logs", python="python-test")[0]
    assert default.argv == ("python-test", "-m", "sn120_v2.liquid.worker", "--root",
                            str(tmp_path / "work"), "--poll-s", "30", "--pool-timeout-s", "900")
    assert "bootstrap.sh" not in default.argv


def test_bootstrap_exports_physical_worker_and_shared_cache(tmp_path):
    def command(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout="GPU 0: fake\nGPU 1: fake\n")
    spawns = []
    bootstrap(tmp_path / "work", tmp_path / "logs", command=command, reap=lambda gpu: None,
              spawn=lambda argv, **kwargs: spawns.append(kwargs["env"]) or SimpleNamespace(pid=len(spawns)))
    assert [env["SN120_LIQUID_PHYSICAL_GPU"] for env in spawns] == ["0", "1"]
    assert {env["SN120_LIQUID_SHARED"] for env in spawns} == {str(tmp_path / "work" / "shared")}
    assert [env["SN120_LIQUID_WORKER"] for env in spawns] == ["local-pod:0", "local-pod:1"]


def test_wipe_removes_batch_weights_rollouts_and_shared_cache(tmp_path):
    from sn120_v2.liquid.bootstrap import wipe
    work, shared = tmp_path / "work", tmp_path / "shared"
    for path in (work / "gpu-0/work/lease/batch.json", work / "gpu-0/work/lease/merged/model.bin",
                 work / "gpu-0/work/lease/rollouts/outcomes.json", shared / "cache/head/model.bin"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic bytes")
    outside = tmp_path / "keep"
    outside.write_text("sentinel")
    (work / "linked").symlink_to(outside)
    assert wipe(work, shared) == []
    assert list(work.iterdir()) == [] and list(shared.iterdir()) == []
    assert outside.read_text() == "sentinel"


def test_worker_fetches_verified_head_before_prepare(tmp_path, monkeypatch):
    from sn120_v2.liquid import worker
    calls = []
    monkeypatch.setattr(worker, "fetch_head", lambda job, work: calls.append("fetch"))
    class Runner:
        def __init__(self, job, work, **kwargs):
            calls.append("prepare")
        def run(self):
            return "record"
    monkeypatch.setattr(worker, "LiquidRunner", Runner)
    assert worker.process_job(object(), tmp_path) == "record"
    assert calls == ["fetch", "prepare"]


def test_shared_prefetch_and_worker_fetch_link_without_mutating_source(tmp_path, build, monkeypatch):
    import dataclasses
    from sn120_v2.canonical import sha256_hex
    from sn120_v2.liquid.runner import fetch_head
    from sn120_v2.replicate import Contract, manifest_digest
    ticket = build.ticket(params=build.params(eval_merged=True))
    contract = contract_for_build(build, ticket)
    source = tmp_path / "shared/cache" / contract.head.base_hash
    master = tmp_path / "shared/cache" / contract.head.base_fp32_master_digest
    # Replace only manifest identities/hashes in this synthetic public contract.
    base_raw = b"synthetic base bytes"
    master_raw = b"synthetic master bytes"
    base_files = {"base.bin": sha256_hex(base_raw)}
    master_files = {"master.bin": sha256_hex(master_raw)}
    base_id, master_id = manifest_digest(base_files), manifest_digest(master_files)
    source = tmp_path / "shared/cache" / base_id
    master = tmp_path / "shared/cache" / master_id
    source.mkdir(parents=True)
    master.mkdir(parents=True)
    (source / "base.bin").write_bytes(base_raw)
    (master / "master.bin").write_bytes(master_raw)
    body = dataclasses.asdict(contract.manifest.head)
    body.update(base_hash=base_id, base_fp32_master_digest=master_id)
    body.pop("version_id")
    from sn120_v2.canonical import digest
    head = type(contract.manifest.head)(version_id=digest(body), **body)
    manifest = dataclasses.replace(contract.manifest, head=head, base_files=base_files, master_files=master_files)
    contract = Contract({"params": contract.params.to_dict(), "head": manifest.to_dict()}, contract.params, manifest)
    from test_liquid_runner import make_job
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch), contract=contract.doc)
    monkeypatch.setenv("SN120_LIQUID_SHARED", str(tmp_path / "shared"))
    before = {path.relative_to(tmp_path / "shared"): path.read_bytes() for path in (tmp_path / "shared").rglob("*") if path.is_file()}
    report = fetch_head(job, tmp_path / "worker")
    assert Path(report["base_dir"]) == tmp_path / "worker/cache" / base_id
    assert Path(report["master_dir"]) == tmp_path / "worker/cache" / master_id
    assert (Path(report["base_dir"]) / "base.bin").samefile(source / "base.bin")
    assert (Path(report["master_dir"]) / "master.bin").samefile(master / "master.bin")
    after = {path.relative_to(tmp_path / "shared"): path.read_bytes() for path in (tmp_path / "shared").rglob("*") if path.is_file()}
    assert before == after
    fetched = []
    def verify(_contract, destination, **_kwargs):
        fetched.append(destination)
        return {"base_dir": str(destination / "cache" / base_id), "base_files": 1,
                "master_dir": str(destination / "cache" / master_id), "master_files": 1}
    monkeypatch.setattr("sn120_v2.replicate.fetch", verify)
    contract_path = tmp_path / "mining.json"
    from sn120_v2.canonical import canonical_json
    contract_path.write_bytes(canonical_json(contract.doc) + b"\n")
    from sn120_v2.liquid.bootstrap import main
    assert main(["prefetch", "--contract", str(contract_path),
                 "--shared", str(tmp_path / "shared")]) == 0
    assert fetched == [tmp_path / "shared"]


def contract_for_build(build, ticket):
    from sn120_v2.replicate import Contract
    manifest = build.parent(ticket.head).manifest
    return Contract({"params": ticket.params.to_dict(), "head": manifest.to_dict()}, ticket.params, manifest)


def test_prewarm_uses_real_start_path_shared_cache_and_always_stops(tmp_path, build, monkeypatch):
    import json
    from sn120_v2.errors import InfraError
    from sn120_v2.liquid.bootstrap import prewarm_compile_cache
    from test_liquid_vgpu import fake_vllm_version
    contract = contract_for_build(build, build.ticket())
    model = tmp_path / "shared/cache" / contract.head.base_hash
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForCausalLM"]}))
    fake_vllm_version(monkeypatch)
    monkeypatch.delenv("SN120_LIQUID_PHYSICAL_GPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("SN120_LIQUID_SHARED", str(tmp_path / "shared"))
    processes, requests, events = [], [], []

    class Process:
        def __init__(self, argv, env, log):
            self.argv, self.env, self.log = argv, env, log
            self.running = True
            processes.append(self)
            events.append("spawn")
        def alive(self):
            return self.running
        def stop(self):
            self.running = False
            events.append("stop")

    def http(url, body, timeout):
        requests.append((url, body))
        events.append("health")
        return {}

    prewarm_compile_cache(contract, tmp_path / "shared", spawn=Process, http=http,
                          memory_reader=lambda device: (0, 200000))
    assert events == ["spawn", "health", "stop"]
    assert len(processes) == 1 and not processes[0].alive()
    argv, env = processes[0].argv, processes[0].env
    assert argv[argv.index("--model") + 1] == str(model)
    assert argv[argv.index("--max-num-seqs") + 1] == "1024"
    assert argv[argv.index("--compilation-config") + 1] == '{"max_cudagraph_capture_size":1024}'
    assert argv[-2:] == ["--no-enable-prefix-caching", "--scheduling-policy=priority"]
    assert requests == [("http://127.0.0.1:18700/health", None)]
    assert env["VLLM_CACHE_ROOT"].endswith("compile-cache/0.32.0/Qwen3_5ForCausalLM/vllm")
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert "SN120_LIQUID_PHYSICAL_GPU" not in os.environ

    def failing_http(url, body, timeout):
        raise OSError("not ready")
    with pytest.raises(InfraError):
        from sn120_v2.gpu.evaluator import ServeSettings
        prewarm_compile_cache(contract, tmp_path / "shared", spawn=Process, http=failing_http,
                              memory_reader=lambda device: (0, 200000),
                              settings=ServeSettings(first_port=18700, start_timeout_s=0))
    assert len(processes) == 2 and not processes[-1].alive()
    assert events[-1] == "stop"
    assert all(body is None for url, body in requests)


def test_prefetch_prewarm_follows_verified_fetch_and_supports_cpu_default(tmp_path, build, monkeypatch):
    from sn120_v2.liquid import bootstrap as module
    contract = contract_for_build(build, build.ticket())
    from sn120_v2.canonical import canonical_json
    contract_path = tmp_path / "mining.json"
    contract_path.write_bytes(canonical_json(contract.doc) + b"\n")
    events = []
    monkeypatch.setattr("sn120_v2.replicate.fetch", lambda *args, **kwargs: events.append("fetch") or {
        "base_dir": str(tmp_path / "shared/cache" / contract.head.base_hash), "base_files": 1})
    monkeypatch.setattr(module, "prewarm_compile_cache", lambda actual, shared: events.append(("prewarm", actual.head.version_id)))
    assert module.main(["prefetch", "--contract", str(contract_path), "--shared", str(tmp_path / "shared")]) == 0
    assert events == ["fetch"]
    assert module.main(["prefetch", "--contract", str(contract_path), "--shared", str(tmp_path / "shared"), "--prewarm"]) == 0
    assert events[-2:] == ["fetch", ("prewarm", contract.head.version_id)]


def test_capacity_child_receives_explicit_devices_and_cleans_once(tmp_path, build, monkeypatch):
    from sn120_v2.liquid import worker
    from sn120_v2.liquid.runner import failure_record
    from test_liquid_runner import make_job
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch), training_gpus=2)
    root = tmp_path / "root"
    transport = worker.LocalWorkerTransport(root)
    inbox = root / "local-pod:0/inbox"
    inbox.mkdir(parents=True)
    localized = dataclasses.replace(job, batch_path=str(inbox / "lease-2-batch.json"))
    (inbox / "lease-2-batch.json").write_bytes(batch.read_bytes())
    transport._write("local-pod:0", "inbox", "lease-2.json",
                     {"schema": "sn120-liquid-worker-message-v1", "kind": "lease",
                      "lease": {"lease_id": "lease-2", "worker_id": "local-pod:0"},
                      "job": localized.to_dict()})
    record = failure_record(job, "synthetic", "no_decision")
    seen, cleaned = [], []
    def process(received, directory, **kwargs):
        seen.append(received)
        assert os.environ["SN120_LIQUID_TRAINING_GPUS"] == "0,1"
        assert os.environ["SN120_LIQUID_PHYSICAL_GPU"] == "0"
        return record
    monkeypatch.setattr(worker, "process_job", process)
    monkeypatch.setattr(worker, "reap_gpu", lambda devices: None)
    monkeypatch.setattr(worker, "reap_after_exit", lambda *args, **kwargs: cleaned.append((args, kwargs)))
    monkeypatch.setattr(worker, "cleanup", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "unlink_shared_links", lambda *args: None)
    monkeypatch.setenv("SN120_LIQUID_PHYSICAL_GPU", "0")
    monkeypatch.setenv("SN120_LIQUID_CAPACITY_CHILD", "1")
    monkeypatch.setenv("SN120_LIQUID_TRAINING_GPUS", "0,1")
    worker.run_once(root, "local-pod:0", "lease-2")
    assert seen[0].training_gpus == 2
    assert os.environ["SN120_LIQUID_TRAINING_GPUS"] == "0,1"
    assert len(cleaned) == 1


def test_run_once_reuses_runner_and_cleanup(tmp_path, build, monkeypatch):
    from sn120_v2.liquid import worker
    from sn120_v2.liquid.coordinator import LocalWorkerTransport
    from sn120_v2.liquid.runner import failure_record
    from sn120_v2.liquid.schema import ResultRecord
    from test_liquid_runner import make_job
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = make_job(build, batch)
    root = tmp_path / "root"
    transport = LocalWorkerTransport(root)
    lease_id = "lease-1"
    inbox = root / "local-pod:0/inbox"
    inbox.mkdir(parents=True)
    localized = dataclasses.replace(job, batch_path=str(inbox / f"{lease_id}-batch.json"))
    (inbox / f"{lease_id}-batch.json").write_bytes(batch.read_bytes())
    transport._write("local-pod:0", "inbox", f"{lease_id}.json",
                     {"schema": "sn120-liquid-worker-message-v1", "kind": "lease",
                      "lease": {"lease_id": lease_id, "worker_id": "local-pod:0"}, "job": localized.to_dict()})
    record = failure_record(job, "synthetic", "no_decision")
    monkeypatch.setattr(worker, "process_job", lambda job, work, **kwargs: record)
    monkeypatch.setattr(worker, "reap_after_exit", lambda work, gpu: None)
    monkeypatch.setattr(worker, "reap_gpu", lambda gpu: None)
    worker.run_once(root, "local-pod:0", lease_id, processor=worker.process_job)
    messages = transport.read("local-pod:0")
    assert any(row.get("kind") == "record" for row in messages)


def retained_result_fixture(build, job, work, status="win"):
    from sn120_v2.canonical import manifest_digest, sha256_hex
    from sn120_v2.liquid.runner import failure_record
    raw = {"adapter_config.json": b"synthetic public adapter config",
           "adapter_model.safetensors": b"synthetic public adapter weights",
           "train_report.json": b"{}"}
    files = {name: sha256_hex(data) for name, data in raw.items()}
    artifact = dataclasses.replace(build.artifact(build.ticket().head, build.ticket().entries[0], build.params()),
                                   files=files, lora_hash=manifest_digest(files),
                                   sizes={name: len(data) for name, data in raw.items()})
    for name, data in raw.items():
        path = work / "store" / artifact.prefix / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name in ("batch.json", "rollouts/outcomes.json", "merged/model.safetensors"):
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"disposable")
    return dataclasses.replace(failure_record(job, "synthetic", status),
                               lora_hash=artifact.lora_hash, lora_artifact=artifact.to_dict())


@pytest.mark.parametrize("status,keep_flag,kept", [("win", False, True), ("lost", False, False),
                                                   ("invalid", False, False), ("no_decision", False, False),
                                                   ("lost", True, True)])
def test_worker_retains_only_winner_or_explicit_confirmation_lora(tmp_path, build, monkeypatch,
                                                                 status, keep_flag, kept):
    from sn120_v2.canonical import file_sha256
    from sn120_v2.liquid import worker
    from sn120_v2.liquid.coordinator import LocalWorkerTransport
    from sn120_v2.liquid.schema import ResultRecord
    from test_liquid_runner import make_job
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    inbox = tmp_path / "transport/local-pod:0/inbox"
    inbox.mkdir(parents=True)
    (inbox / "lease-1-batch.json").write_bytes(batch.read_bytes())
    job = dataclasses.replace(make_job(build, batch), keep_lora=keep_flag,
                              batch_path=str(inbox / "lease-1-batch.json"))
    work = tmp_path / "work"
    record = retained_result_fixture(build, job, work / "lease-1", status)
    if not kept:
        stale = work / "lease-1/keep/lora/stale.bin"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"stale adapter")
    baseline = dataclasses.replace(record, status="lost", lora_artifact={}, lora_hash="")
    assert "lora_kept" not in baseline.to_dict()
    assert baseline.digest() == ResultRecord.from_dict(baseline.to_dict()).digest()
    monkeypatch.setattr(worker, "reap_after_exit", lambda work, gpu: None)
    monkeypatch.setattr(worker, "reap_gpu", lambda gpu: None)
    returned, _ = worker.process_one(job, work, LocalWorkerTransport(tmp_path / "transport"),
                                    "local-pod:0", "lease-1", processor=lambda *args: record)
    lease = work / "lease-1"
    assert returned.lora_kept == ("keep/lora" if kept else "")
    assert (lease / "keep/lora").is_dir() == kept
    for name, expected in record.lora_artifact["files"].items():
        source = lease / "store" / record.lora_artifact["prefix"] / name
        assert not source.exists()
        destination = lease / "keep/lora" / name
        assert destination.is_file() == kept
        if kept:
            assert file_sha256(destination) == expected
    assert not (lease / "rollouts").exists() and not (lease / "merged").exists()
    assert (lease / "record.json").is_file()
    if kept and status == "win":
        from sn120_v2.liquid.artifacts import collect_kept_lora
        seat_id = "seat-test"
        copied = collect_kept_lora(seat_id, returned, tmp_path / "loras", work=lease)
        assert copied == tmp_path / "loras" / seat_id
        assert all(file_sha256(copied / name) == expected for name, expected in record.lora_artifact["files"].items())


def test_retained_lora_hash_mismatch_fails_closed(tmp_path, build):
    from sn120_v2.errors import InfraError
    from sn120_v2.liquid.runner import retain_lora_artifact
    from sn120_v2.types import LoRAArtifact
    from test_liquid_runner import make_job
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = make_job(build, batch)
    work = tmp_path / "lease"
    record = retained_result_fixture(build, job, work)
    artifact = LoRAArtifact.from_dict(record.lora_artifact)
    (work / "store" / artifact.prefix / "adapter_model.safetensors").write_bytes(b"altered")
    with pytest.raises(InfraError):
        retain_lora_artifact(work, artifact)
    assert not (work / "keep/lora").exists()

def test_worker_preserves_traceback_outside_lease_cleanup(tmp_path, build, monkeypatch):
    from sn120_v2.liquid import worker
    from sn120_v2.liquid.coordinator import LocalWorkerTransport
    from test_liquid_runner import make_job

    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = make_job(build, batch)
    root = tmp_path / "root"
    inbox = root / "local-pod:0/inbox"
    inbox.mkdir(parents=True)
    localized = dataclasses.replace(job, batch_path=str(inbox / "lease-1-batch.json"))
    (inbox / "lease-1-batch.json").write_bytes(batch.read_bytes())
    monkeypatch.setattr(worker, "reap_after_exit", lambda work, gpu: None)
    monkeypatch.setattr(worker, "reap_gpu", lambda gpu: None)

    def fail(job, work, **kwargs):
        raise AttributeError("synthetic diagnostic")

    with pytest.raises(AttributeError, match="synthetic diagnostic"):
        worker.process_one(localized, root / "local-pod:0/work", LocalWorkerTransport(root),
                           "local-pod:0", "lease-1", processor=fail)
    trace = root / "local-pod:0/work/lease-1-runner-traceback.log"
    assert "AttributeError: synthetic diagnostic" in trace.read_text()
    assert 'File "' in trace.read_text()


def test_nvidia_smi_rows_exclude_mig_children():
    assert parse_gpu_count("GPU 0: A100\n  MIG 1g.5gb Device 0:\nGPU 1: A100\n") == 2


def test_bootstrap_detects_n_and_spawns_only_injected_processes(tmp_path):
    calls, spawns = [], []

    def command(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="GPU 0: fake\nGPU 1: fake\n")

    def spawn(argv, **kwargs):
        spawns.append((argv, kwargs))
        return SimpleNamespace(pid=len(spawns))

    reaped = []
    plan = bootstrap(tmp_path / "work", tmp_path / "logs", command=command, spawn=spawn,
                     lease_loop=tmp_path / "lease-loop", reap=reaped.append)
    assert reaped == [0, 1]
    assert calls == [["nvidia-smi", "-L"]]
    assert len(spawns) == len(plan) == 2
    for index, (argv, kwargs) in enumerate(spawns):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(index)
        assert argv == [str(tmp_path / "lease-loop"), str(tmp_path / "work" / f"gpu-{index}"),
                        str(tmp_path / "logs" / f"gpu-{index}.log")]
        assert kwargs["start_new_session"] is True
        assert kwargs["close_fds"] is True
        assert kwargs["preexec_fn"] is not None
        assert kwargs["stdout"].name == str(tmp_path / "logs" / f"gpu-{index}.log")
