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
