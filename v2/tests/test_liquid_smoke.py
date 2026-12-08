"""Offline public-batch smoke orchestration; SSH, workers and clocks are fakes."""
from __future__ import annotations

import dataclasses
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import file_sha256, sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2.replicate import Contract
from sn120_v2.types import Draw


def contract_for(build):
    ticket = build.ticket()
    manifest = build.parent(ticket.head).manifest
    return Contract({"params": ticket.params.to_dict(), "head": manifest.to_dict(),
                     "base_bytes": 1024, "master_bytes": 1024}, ticket.params, manifest)
from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, sampling_params_digest
from sn120_v2.liquid.smoke import SshChannel, SmokeRun, smoke_jobs


@pytest.fixture(autouse=True)
def public_file_digest(monkeypatch):
    # Fake only file digest measurement; production still verifies the named prefix.
    monkeypatch.setattr("sn120_v2.liquid.smoke.file_sha256", lambda path: "6d20871b" + "0" * 56)



class Channel:
    def __init__(self):
        self.files = {}
        self.commands = []

    def put_json(self, pod, path, document):
        self.files[path] = json.loads(json.dumps(document))

    def put_bytes(self, pod, path, raw):
        self.files[path] = raw

    def read_json(self, pod, path):
        value = self.files.get(path)
        return json.loads(json.dumps(value)) if isinstance(value, dict) else None

    def list_files(self, pod, path):
        return [key.rsplit("/", 1)[-1] for key in list(self.files) if key.rsplit("/", 1)[0] == path]

    def remove(self, pod, path):
        self.files.pop(path, None)

    def remote(self, command, **kwargs):
        self.commands.append(command)
        if "query-compute-apps" in command:
            return "101\n"
        if "shutil.disk_usage" in command:
            return str(10 ** 15)
        return ""


class Clock:
    def __init__(self):
        self.value = 1_800_000_000.0

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


def args(tmp_path, build):
    ticket = build.ticket()
    contract = contract_for(build)
    batch = tmp_path / "public-batch.json"
    batch.write_bytes(b"synthetic public file bytes; no task contents")
    snapshot = tmp_path / "irt.json"
    # A small synthetic IRT document is used only by tests, never as task content.
    snapshot.write_text(json.dumps({"schema": "sn120-irt-snapshot-v1", "tasks": {}}))
    return SimpleNamespace(ssh="ssh fake", known_hosts=tmp_path / "known-hosts", remote_root="/root/liq/fleet",
                           batch=str(batch), contract="CONTRACT", irt_snapshot=str(snapshot),
                           block_hash="0" * 64, hotkey="public-hotkey", registration_block=100,
                           state_dir=str(tmp_path / "state"), pod_id="pod", vllm_version="vllm-test",
                           remote_code="/root/liq/affine/v2", remote_python="python", n_tasks=50,
                           train_time_budget_s=600, train_steps=2, king="own1", lease_ttl_s=120,
                           poll_s=1, wall_timeout_s=10000, pool_timeout_s=900, scratch_gib_per_gpu=200,
                           kill_after_heartbeat=None, wipe=False)


def test_public_batch_job_identity_and_explicit_overrides(tmp_path, build, monkeypatch):
    ticket = build.ticket()
    contract = contract_for(build)
    batch = tmp_path / "public.json"
    raw = b"public batch bytes"
    batch.write_bytes(raw)
    snapshot = {"snapshot_id": "public"}
    seed = sha256_hex(f"liquid-smoke|{contract.manifest.head.version_id}|{sha256_hex(raw)}".encode())
    draw = Draw("public", seed, tuple(f"public-task-{i}" for i in range(50)), (1.0,) * 50)
    monkeypatch.setattr("sn120_v2.liquid.smoke.draw_from_snapshot", lambda *args: draw)
    jobs = smoke_jobs(contract, snapshot, batch_path=batch, batch_sha256="6d20871b" + "0" * 56, block_hash="0" * 64,
                      hotkey="public-hotkey", registration_block=42, pod_id="pod", vllm_version="vllm-test")
    assert len(jobs) == 8 and len({job.runner_id for job in jobs}) == 8
    assert all(job.uid == 702 and job.smoke_overrides == {"n_tasks": 50, "train_time_budget_s": 600} for job in jobs)
    allowed = smoke_jobs(contract, snapshot, batch_path=batch, batch_sha256="6d20871b" + "0" * 56,
                         block_hash="0" * 64, hotkey="public-hotkey", registration_block=42,
                         pod_id="pod", vllm_version="vllm-test",
                         train_time_budget_s=contract.params.train_time_budget_s, train_steps=1)
    assert allowed[0].smoke_overrides == {"n_tasks": 50,
                                          "train_time_budget_s": contract.params.train_time_budget_s,
                                          "train_steps": 1}
    with pytest.raises(ConfigError, match="production training budget"):
        smoke_jobs(contract, snapshot, batch_path=batch, batch_sha256="6d20871b" + "0" * 56,
                   block_hash="0" * 64, hotkey="public-hotkey", registration_block=42,
                   pod_id="pod", vllm_version="vllm-test",
                   train_time_budget_s=contract.params.train_time_budget_s + 1)
    assert all(job.task_schedule == jobs[0].task_schedule and job.round_seed == jobs[0].round_seed for job in jobs)
    assert all(job.irt_snapshot is None and job.irt_snapshot_path for job in jobs)
    assert len({__import__("sn120_v2.liquid.orchestrator", fromlist=["seat_key"]).seat_key(job) for job in jobs}) == 8
    with pytest.raises(ConfigError, match="public r000284"):
        smoke_jobs(contract, snapshot, batch_path=batch, batch_sha256="0" * 64,
                   block_hash="0" * 64, hotkey="h", registration_block=1, pod_id="p", vllm_version="v")


def test_eight_worker_poll_completion_pool_and_process_then_ack(tmp_path, build, monkeypatch):
    ticket = build.ticket()
    contract = contract_for(build)
    batch = tmp_path / "public.json"
    raw = b"public bytes"
    batch.write_bytes(raw)
    snapshot = {"snapshot_id": "public"}
    seed = sha256_hex(f"liquid-smoke|{contract.manifest.head.version_id}|{sha256_hex(raw)}".encode())
    draw = Draw("public", seed, tuple(f"public-task-{i}" for i in range(50)), (1.0,) * 50)
    monkeypatch.setattr("sn120_v2.liquid.smoke.Contract.load", lambda path: contract)
    monkeypatch.setattr("sn120_v2.liquid.smoke.read_json", lambda path, name: snapshot)
    monkeypatch.setattr("sn120_v2.liquid.smoke.draw_from_snapshot", lambda *args: draw)
    monkeypatch.setattr("sn120_v2.liquid.smoke.install_digest", lambda: "image")
    channel, clock = Channel(), Clock()
    run = SmokeRun(args(tmp_path, build), channel=channel, clock=clock, sleep=clock.sleep)
    run.prepare()
    assert all(run.control.lease(worker) for worker in run.workers)
    identity = run.pool.store.identity
    for worker in run.workers:
        row = next(row for row in run.control.state["jobs"].values() if row["worker_id"] == worker)
        job = __import__("sn120_v2.liquid.schema", fromlist=["Job"]).Job.from_dict(row["job"])
        lease = row["lease_id"]
        for sequence in range(2):
            sample = PoolSample(job.task_schedule[sequence], 0, 1, 10, False, identity.head_hash,
                                identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                                "pod", job.runner_id, identity.weights_sha256)
            run.transport._write(worker, "outbox", f"{lease}-pool-request-{sequence}.json",
                                 {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
                                  "worker_id": worker, "lease_id": lease, "sequence": sequence,
                                  "rows": [sample.to_dict()]})
        run.control.poll(worker)
        assert not any(f"{lease}-pool-request" in name for name in channel.files)
        # Resuming sees the same pool sequence; an old request is still fenced.
        run.control = type(run.control)(run.control.path, transport=run.transport, pool=run.pool,
                                        clock=clock, lease_ttl_s=120)
        record = __import__("sn120_v2.liquid.runner", fromlist=["failure_record"]).failure_record(
            job, "public smoke record", "no_decision")
        record = dataclasses.replace(record, king_pool_sha256=sha256_hex(run.pool.snapshot_path.read_bytes()),
                                     train_report={"steps": 2}, phase_wall_s={"train": 10.0},
                                     smoke_overrides=job.smoke_overrides)
        run.transport._write(worker, "outbox", f"{lease}-heartbeat.json",
                             {"schema": "sn120-liquid-worker-message-v1", "kind": "heartbeat",
                              "worker_id": worker, "lease_id": lease, "progress": {"phase": "train"}})
        run.transport._write(worker, "outbox", f"{lease}-record.json",
                             {"schema": "sn120-liquid-worker-message-v1", "kind": "record",
                              "worker_id": worker, "lease_id": lease, "record": record.to_dict()})
        assert run.control.poll(worker) == 2
    assert all(row["status"] == "terminal" for row in run.control.state["jobs"].values())
    assert len(run.control.state["results"]) == 8
    assert len(list(run.pool.store.directory.glob("*.jsonl"))) == 8
    run.progress()
    assert len(run.report["workers"]) == 8
    assert all(row["last_heartbeat_utc"] for row in run.report["workers"].values())


def test_kill_expiry_requeue_stale_fence_and_no_billing_claim(tmp_path, build, monkeypatch):
    ticket = build.ticket()
    contract = contract_for(build)
    batch = tmp_path / "public.json"
    raw = b"public bytes"
    batch.write_bytes(raw)
    snapshot = {"snapshot_id": "public"}
    seed = sha256_hex(f"liquid-smoke|{contract.manifest.head.version_id}|{sha256_hex(raw)}".encode())
    draw = Draw("public", seed, tuple(f"public-task-{i}" for i in range(50)), (1.0,) * 50)
    monkeypatch.setattr("sn120_v2.liquid.smoke.Contract.load", lambda path: contract)
    monkeypatch.setattr("sn120_v2.liquid.smoke.read_json", lambda path, name: snapshot)
    monkeypatch.setattr("sn120_v2.liquid.smoke.draw_from_snapshot", lambda *args: draw)
    monkeypatch.setattr("sn120_v2.liquid.smoke.install_digest", lambda: "image")
    monkeypatch.setattr("sn120_v2.liquid.smoke.install_digest", lambda: "image")
    channel, clock = Channel(), Clock()
    run = SmokeRun(args(tmp_path, build), channel=channel, clock=clock, sleep=clock.sleep)
    run.prepare()
    old = run.control.lease("pod:0")
    row = next(row for row in run.control.state["jobs"].values() if row["worker_id"] == "pod:0")
    run.control.heartbeat({"schema": "sn120-liquid-worker-message-v1", "kind": "heartbeat",
                           "worker_id": "pod:0", "lease_id": old["lease_id"], "progress": {"phase": "train"}})
    run.kill_worker(0)
    assert row["status"] == "queued" and row["previous_lease"] == old["lease_id"]
    assert run.control.lease("pod:0")["lease_id"] != old["lease_id"]
    assert any("kill -TERM" in command and f"{old['lease_id']}.pid" in command for command in channel.commands)
    assert "pkill -f" not in channel.commands[-1]
    assert any(event["event"] == "worker_requeued" and event["billing_stopped"] is False
               for event in map(json.loads, (Path(run.args.state_dir) / "events.jsonl").read_text().splitlines()))


def test_ssh_channel_atomic_files_and_missing_read(tmp_path):
    import shutil
    remote = tmp_path / "remote"
    remote.mkdir()
    def command(argv, **kwargs):
        if argv[0] == "scp":
            source, destination = argv[-2:]
            if destination.startswith("root@pod:"):
                target = remote / destination.split(":", 1)[1].lstrip("/")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            else:
                source_path = remote / source.split(":", 1)[1].lstrip("/")
                if not source_path.exists():
                    return SimpleNamespace(returncode=1)
                shutil.copyfile(source_path, destination)
            return SimpleNamespace(returncode=0, stdout="")
        script = argv[-1]
        if script.startswith("mkdir -p"):
            path = script.split()[-1]
            (remote / path.strip("/")).mkdir(parents=True, exist_ok=True)
        elif script.startswith("mv --"):
            _, _, source, destination = script.split()
            (remote / source.strip("/")).replace(remote / destination.strip("/"))
        elif script.startswith("rm -f --"):
            path = script.split()[-1]
            (remote / path.strip("/")).unlink(missing_ok=True)
        elif script.startswith("find "):
            path = script.split()[1]
            directory = remote / path.strip("/")
            files = sorted(item.name for item in directory.glob("*.json")) if directory.is_dir() else []
            return SimpleNamespace(returncode=0, stdout="\n".join(files) + ("\n" if files else ""))
        return SimpleNamespace(returncode=0, stdout="")
    channel = SshChannel(["ssh", "root@pod"], tmp_path / "known-hosts", command=command)
    channel.put_bytes("pod", "/worker/outbox/record.json", b'{"ok": true}\n')
    assert channel.read_bytes("pod", "/worker/outbox/record.json") == b'{"ok": true}\n'
    assert channel.read_bytes("pod", "/missing.json") is None
    assert channel.list_files("pod", "/worker/outbox") == ["record.json"]
    assert not (remote / "worker/outbox/record.json.tmp").exists()
    channel.remove("pod", "/worker/outbox/record.json")
    assert channel.list_files("pod", "/worker/outbox") == []


def test_resume_rejects_changed_inputs_and_wipe_reports_paths_only(tmp_path, build, monkeypatch):
    from test_liquid_orchestrator import setup_control
    run = prepared_run(tmp_path, build, monkeypatch)
    original = run.control.state["jobs"]
    resumed = SmokeRun(run.args, channel=run.channel, clock=run.clock, sleep=run.sleep)
    resumed.args.train_steps = 1
    with pytest.raises(ConfigError, match="resume inputs"):
        resumed.prepare()
    resumed.args.train_steps = 2
    resumed.prepare()
    run.channel.remote = lambda command, **kwargs: ""
    run.wipe()
    assert run.report["components"]["cleanup_wipe"]["status"] == "pass"
    assert run.report["cleanup_listing"] == []


def prepared_run(tmp_path, build, monkeypatch):
    contract = contract_for(build)
    batch = tmp_path / "public.json"
    raw = b"public bytes"
    batch.write_bytes(raw)
    seed = sha256_hex(f"liquid-smoke|{contract.manifest.head.version_id}|{sha256_hex(raw)}".encode())
    draw = Draw("public", seed, tuple(f"public-task-{i}" for i in range(50)), (1.0,) * 50)
    monkeypatch.setattr("sn120_v2.liquid.smoke.Contract.load", lambda path: contract)
    monkeypatch.setattr("sn120_v2.liquid.smoke.read_json", lambda path, name: {"snapshot_id": "public"})
    monkeypatch.setattr("sn120_v2.liquid.smoke.draw_from_snapshot", lambda *args: draw)
    monkeypatch.setattr("sn120_v2.liquid.smoke.install_digest", lambda: "image")
    channel, clock = Channel(), Clock()
    run = SmokeRun(args(tmp_path, build), channel=channel, clock=clock, sleep=clock.sleep)
    run.prepare()
    return run


def test_eight_synchronous_smoke_commands_and_full_report(tmp_path, build, monkeypatch):
    import threading
    from sn120_v2.liquid.runner import failure_record
    from sn120_v2.liquid.schema import Job
    run = prepared_run(tmp_path, build, monkeypatch)
    identity = run.pool.store.identity
    started = threading.Barrier(9)
    commands = []
    def worker(gpu, lease):
        commands.append((gpu, lease["lease_id"]))
        row = run.control.state["jobs"][lease["seat"]]
        job = Job.from_dict(row["job"])
        sample = PoolSample(job.task_schedule[0], 0, 1, 10, False, identity.head_hash,
                            identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                            "pod", job.runner_id, identity.weights_sha256)
        run.transport._write(f"pod:{gpu}", "outbox", f"{lease['lease_id']}-pool-request-0.json",
                             {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
                              "worker_id": f"pod:{gpu}", "lease_id": lease["lease_id"], "sequence": 0,
                              "rows": [sample.to_dict()]})
        run.transport.heartbeat(f"pod:{gpu}", lease["lease_id"],
                                progress={"phase": "train", "physical_gpu": gpu,
                                          "vllm_first_port": 8100 + 16 * gpu})
        started.wait(timeout=5)
        record = dataclasses.replace(failure_record(job, "public smoke record", "no_decision"),
                                     smoke_overrides=job.smoke_overrides, train_report={"steps": 2},
                                     merged_weights_sha256="a" * 64, king_pool_sha256="b" * 64,
                                     king_pool_n_king=(1,), phase_wall_s={"train": 10.0})
        run.transport.result(f"pod:{gpu}", lease["lease_id"], record)
    run._worker_command = worker
    run.usage = lambda gpu: [str(1000 + gpu)]
    threads = [threading.Thread(target=worker, args=(gpu, run.control.lease(f"pod:{gpu}"))) for gpu in range(8)]
    for thread in threads:
        thread.start()
    started.wait(timeout=5)
    for worker_name in run.workers:
        run.control.poll(worker_name)
    for thread in threads:
        thread.join(timeout=5)
    for worker_name in run.workers:
        run.control.poll(worker_name)
    assert len(commands) == 8 and len({gpu for gpu, _ in commands}) == 8
    assert len(run.control.state["results"]) == 8
    run.report["physical_usage"] = {str(gpu): 1 for gpu in range(8)}
    run.verify_phases()
    assert run.report["components"]["record"]["status"] == "pass"
    assert run.report["components"]["physical_usage"]["status"] == "pass"
    assert run.report["components"]["pool_publish_merge_snapshot"]["status"] == "pass"
    assert all(row == {"train": 10.0} for row in run.report["phase_wall_s"].values())
    run.launch_evidence = {"physical_gpus": set(), "ports": set()}
    run.verify_phases()
    assert run.report["components"]["physical_gpus"]["status"] == "fail"
    assert run.report["components"]["ports"]["status"] == "fail"


def cli_args(run, command):
    common = ["--ssh", "ssh fake", "--known-hosts", str(run.args.known_hosts),
              "--remote-root", run.args.remote_root, "--state-dir", run.args.state_dir,
              "--pod-id", run.args.pod_id]
    if command in ("wipe", "report"):
        return [command, *common]
    return [command, *common, "--batch", run.args.batch, "--contract", run.args.contract,
            "--irt-snapshot", run.args.irt_snapshot, "--block-hash", run.args.block_hash,
            "--hotkey", run.args.hotkey, "--registration-block", str(run.args.registration_block),
            "--vllm-version", run.args.vllm_version, "--train-steps", "2"]


@pytest.mark.skip(reason="TODO: bounded fake lifecycle for CLI kill/requeue")
def test_cli_kill_worker_resumes_only_that_gpu_and_wipe(tmp_path, build, monkeypatch, capsys):
    from sn120_v2.liquid import smoke
    run = prepared_run(tmp_path, build, monkeypatch)
    monkeypatch.setattr(smoke, "SmokeRun", lambda args: run)
    old = run.control.lease("pod:0")
    run.control.heartbeat({"schema": "sn120-liquid-worker-message-v1", "kind": "heartbeat",
                           "worker_id": "pod:0", "lease_id": old["lease_id"],
                           "progress": {"phase": "train", "physical_gpu": 0, "vllm_first_port": 8100}})
    attempts = []
    def worker(gpu, lease):
        attempts.append(lease["lease_id"])
        run.control.poll(f"pod:{gpu}")
        job = __import__("sn120_v2.liquid.schema", fromlist=["Job"]).Job.from_dict(
            run.control.state["jobs"][lease["seat"]]["job"])
        record = dataclasses.replace(
            __import__("sn120_v2.liquid.runner", fromlist=["failure_record"]).failure_record(job, "smoke", "no_decision"),
            smoke_overrides=job.smoke_overrides)
        run.transport.result("pod:0", lease["lease_id"], record)
    run._worker_command = worker
    assert smoke.main([*cli_args(run, "kill-worker"), "--gpu", "0"]) == 0
    assert len(attempts) == 1 and attempts[0] != old["lease_id"]
    assert run.control.state["jobs"][old["seat"]]["status"] == "terminal"
    capsys.readouterr()
    run.channel.remote = lambda command, **kwargs: ""
    assert smoke.main(cli_args(run, "wipe")) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["components"]["cleanup_wipe"]["status"] == "pass"


def test_resume_worker_restarts_interrupted_lease_and_dispatch_propagates_error(tmp_path, build, monkeypatch):
    run = prepared_run(tmp_path, build, monkeypatch)
    first = run.control.lease("pod:0")
    attempts = []
    from sn120_v2.liquid.runner import failure_record
    from sn120_v2.liquid.schema import Job
    def worker(gpu, lease):
        attempts.append(lease["lease_id"])
        run.control.poll(f"pod:{gpu}")
        row = run.control.state["jobs"][lease["seat"]]
        job = Job.from_dict(row["job"])
        record = dataclasses.replace(failure_record(job, "smoke", "no_decision"),
                                     smoke_overrides=job.smoke_overrides)
        run.transport.result(f"pod:{gpu}", lease["lease_id"], record)
    run._worker_command = worker
    run.worker_main(0)
    assert attempts == [first["lease_id"]]
    assert run.control.state["jobs"][first["seat"]]["status"] == "terminal"
    from sn120_v2.errors import InfraError
    def interrupted(gpu, lease):
        raise InfraError("synthetic interrupted SSH session")
    run._worker_command = interrupted
    run.control.state["jobs"][first["seat"]].update(status="queued", lease_id="", worker_id="")
    run.supervise(0)
    assert run.worker_errors == [(0, "InfraError")]
    with pytest.raises(InfraError, match="SSH sessions"):
        run.dispatch()


def test_run_completes_without_stale_launcher(tmp_path, build, monkeypatch):
    from sn120_v2.liquid.runner import failure_record
    from sn120_v2.liquid.schema import Job
    run = prepared_run(tmp_path, build, monkeypatch)
    run.prefetch = lambda: None
    run.usage = lambda gpu: [str(1000 + gpu)]
    identity = run.pool.store.identity
    def worker(gpu, lease):
        run.control.poll(f"pod:{gpu}")
        row = run.control.state["jobs"][lease["seat"]]
        job = Job.from_dict(row["job"])
        sample = PoolSample(job.task_schedule[0], 0, 1, 10, False, identity.head_hash,
                            identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                            "pod", job.runner_id, identity.weights_sha256)
        run.transport._write(f"pod:{gpu}", "outbox", f"{lease['lease_id']}-pool-request-0.json",
                             {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
                              "worker_id": f"pod:{gpu}", "lease_id": lease["lease_id"], "sequence": 0,
                              "rows": [sample.to_dict()]})
        run.transport.heartbeat(f"pod:{gpu}", lease["lease_id"],
                                progress={"phase": "train", "physical_gpu": gpu,
                                          "vllm_first_port": 8100 + 16 * gpu})
        record = dataclasses.replace(failure_record(job, "smoke", "no_decision"),
                                     smoke_overrides=job.smoke_overrides, train_report={"steps": 2},
                                     merged_weights_sha256="a" * 64, king_pool_sha256="b" * 64,
                                     king_pool_n_king=(1,))
        run.transport.result(f"pod:{gpu}", lease["lease_id"], record)
    run._worker_command = worker
    report = run.run()
    assert run.worker_errors == []
    assert report["components"]["physical_gpus"]["status"] == "pass"
    assert report["components"]["ports"]["status"] == "pass"
    assert report["components"]["eight_workers"]["status"] == "pass"
    assert set(report["physical_usage"]) == {str(gpu) for gpu in range(8)}


def test_worker_command_is_one_valid_detached_pid_guarded_launch(tmp_path, build, monkeypatch):
    run = prepared_run(tmp_path, build, monkeypatch)
    lease = {"lease_id": "lease-0"}
    run._worker_command(0, lease)
    assert len(run.channel.commands) == 6
    mkdir, before, launch, wait, reap, cleanup = run.channel.commands
    assert mkdir.startswith("mkdir -p -- ")
    assert launch.startswith("setsid sh -c ")
    script = shlex.split(launch)[3]
    assert script.count("python -m sn120_v2.liquid.worker run-once") == 1
    assert script.startswith('printf "%s\\n" $$ > ')
    assert "&& exec env PYTHONPATH=. SN120_LIQUID_PHYSICAL_GPU=0 CUDA_VISIBLE_DEVICES=0 " in script
    assert "exec cd" not in script
    assert script.endswith(".log 2>&1")
    assert "while kill -0" in wait
    assert "nvidia-smi --id=0 --query-compute-apps=pid" in reap
    assert "kill -TERM" in reap and "kill -KILL" in reap
    assert cleanup.startswith("rm -f -- ")


def test_intentional_kill_is_expected_and_unexpected_failure_still_fails(tmp_path, build, monkeypatch):
    from sn120_v2.errors import InfraError
    from sn120_v2.liquid import smoke
    run = prepared_run(tmp_path, build, monkeypatch)
    lease = run.control.lease("pod:0")
    run.control.heartbeat({"schema": "sn120-liquid-worker-message-v1", "kind": "heartbeat",
                           "worker_id": "pod:0", "lease_id": lease["lease_id"], "progress": {"phase": "train"}})
    def failed(*args, **kwargs):
        raise InfraError("intentional foreground session termination")
    def failed(command, **kwargs):
        if "worker run-once" in command or "while kill -0" in command:
            raise InfraError("intentional foreground session termination")
        return ""
    run.channel.remote = failed
    run.kill_worker(0)
    run.supervise(0)
    assert run.worker_errors == []
    events = [json.loads(line) for line in (tmp_path / "state/events.jsonl").read_text().splitlines()]
    assert any(row["event"] == "expected_killed_session" for row in events)
    assert not any(row["event"] == "worker_command_failed" for row in events)
    run.supervise(1)
    assert run.worker_errors == [(1, "InfraError")]
    assert smoke.parser().parse_args(["run", *cli_args(run, "run")[1:]]).lease_ttl_s == 600


    from sn120_v2.liquid import worker
    calls = []
    monkeypatch.setattr(worker, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert worker.main(["--root", str(tmp_path), "--worker", "pod:7", "--heartbeat-s", "5"]) == 0
    assert calls[0][1]["heartbeat_s"] == 5
    monkeypatch.setattr(worker, "run_once", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert worker.main(["run-once", "--root", str(tmp_path), "--worker", "pod:7", "--lease", "lease-7"]) == 0
    assert calls[1][0][1:3] == ("pod:7", "lease-7")


def test_worker_default_cli_uses_actual_sys_argv(tmp_path, monkeypatch):
    from sn120_v2.liquid import worker
    calls = []
    monkeypatch.setattr(worker, "run_once", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr("sys.argv", ["worker", "run-once", "--root", str(tmp_path),
                                     "--worker", "pod:0", "--lease", "lease-0"])
    assert worker.main() == 0
    assert calls[0][0][1:3] == ("pod:0", "lease-0")
    calls.clear()
    monkeypatch.setattr(worker, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr("sys.argv", ["worker", "--root", str(tmp_path), "--worker", "pod:0"])
    assert worker.main() == 0
    assert calls[0][0][:2] == (tmp_path, "pod:0")
    monkeypatch.setattr("sys.argv", ["worker"])
    with pytest.raises(SystemExit):
        worker.main()


@pytest.mark.skip(reason="TODO: bounded fake lifecycle for resume retry")
def test_resume_waits_for_live_exact_pid_then_restarts(tmp_path, build, monkeypatch):
    run = prepared_run(tmp_path, build, monkeypatch)
    lease = run.control.lease("pod:0")
    active, attempts = [True], []
    run.pid_active = lambda gpu, lease_id: active[0]
    def finish(gpu, current):
        attempts.append(current["lease_id"])
        assert not active[0]
    run._worker_command = finish
    def sleep(seconds):
        active[0] = False
    run.sleep = sleep
    run.worker_main(0)
    assert attempts == [lease["lease_id"]]


def test_shared_link_cleanup_preserves_source(tmp_path):
    from sn120_v2.liquid.worker import unlink_shared_links
    shared = tmp_path / "shared/cache/head"
    shared.mkdir(parents=True)
    source = shared / "weights.bin"
    source.write_bytes(b"synthetic weights")
    work = tmp_path / "lease"
    linked = work / "cache/head/weights.bin"
    linked.parent.mkdir(parents=True)
    linked.hardlink_to(source)
    unlink_shared_links(work, (shared, None))
    assert source.read_bytes() == b"synthetic weights"
    assert not linked.exists()


def test_smoke_prefetch_uses_estimate_and_valid_disk_command(tmp_path, build, monkeypatch):
    from sn120_v2.liquid import smoke
    contract = contract_for(build)
    contract.doc.pop("base_bytes")
    contract.doc.pop("master_bytes")
    monkeypatch.setattr(smoke.Contract, "load", lambda path: contract)
    run = SmokeRun(args(tmp_path, build), channel=Channel())
    run.prefetch()
    disk = next(command for command in run.channel.commands if "shutil.disk_usage" in command)
    assert shlex.split(disk)[-2:] == [
        "-c", "import shutil; print(shutil.disk_usage('/root/liq/fleet').free)"]
    run.args.scratch_gib_per_gpu = 1_000_000
    from sn120_v2.errors import InfraError
    run.channel.commands.clear()
    with pytest.raises(InfraError, match="insufficient free disk"):
        run.prefetch()
    assert not any("bootstrap prefetch" in command for command in run.channel.commands)


def test_worker_reaps_detached_server_tree_and_reuses_only_its_gpu(tmp_path, monkeypatch):
    import signal
    from sn120_v2.liquid import worker
    proc = tmp_path / "proc"
    for pid, parent in ((300, 1), (301, 300), (302, 301), (999, 1)):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (synthetic) S {parent} " + "0 " * 17 + "42 0")
    directory = tmp_path / "lease/server-children"
    directory.mkdir(parents=True)
    (directory / "server-300.json").write_text(json.dumps({"pid": 300, "started_ns": 42}))
    (directory / "server-999.json").write_text(json.dumps({"pid": 999, "started_ns": 41}))
    killed = []
    record_kill = lambda pid, sig: killed.append((pid, sig)) or (proc / str(pid) / "stat").unlink(missing_ok=True)
    worker.reap_server_children(tmp_path / "lease", kill=record_kill, proc_root=proc,
                                active=lambda pid, root: (root / str(pid) / "stat").exists())
    assert {pid for pid, sig in killed if sig == signal.SIGTERM} == {300, 301, 302}
    assert not list(directory.glob("server-*.json"))
    worker.reap_server_children(tmp_path / "lease", kill=record_kill, proc_root=proc,
                                active=lambda pid, root: (root / str(pid) / "stat").exists())
    assert not list((directory / "retained").iterdir())
    killed.clear()
    result = SimpleNamespace(returncode=0, stdout="401\n402\ninvalid\n")
    worker.reap_gpu(3, command=lambda *args, **kwargs: result, kill=record_kill)
    assert {pid for pid, sig in killed if sig == signal.SIGTERM} == {401, 402}


def test_smoke_report_does_not_mark_pending_components_passed(tmp_path, build, monkeypatch):
    run = prepared_run(tmp_path, build, monkeypatch)
    run.channel.remote = lambda command, **kwargs: ("101\n" if "query-compute-apps" in command
                                                    else str(10 ** 15) if "disk_usage" in command else "")
    run.prefetch()
    assert run.report["components"]["bootstrap"]["status"] == "pass"
    assert run.report["components"]["eight_workers"]["status"] == "pending"

