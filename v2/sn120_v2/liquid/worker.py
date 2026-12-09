"""One pod GPU's local inbox/outbox runner lease loop.

The coordinator supplies the job by SSH. No credentials, inbound network
service, prod journal access, or signer is needed on the worker.
"""
from __future__ import annotations

import argparse
import atexit
import os
import dataclasses
import json
import shutil
import signal
import subprocess
import threading
from typing import Sequence
import sys
import time
import traceback
from contextlib import suppress
from functools import partial
from pathlib import Path

from ..canonical import canonical_json, file_sha256, sha256_hex
from ..errors import ConfigError, InfraError
from ..types import LoRAArtifact
from .coordinator import LocalWorkerTransport, WorkerLoop
from .orchestrator import remote_job
from .pooled import PoolSample
from .runner import LiquidRunner, cleanup, failure_record, fetch_head, preserve_traceback, retain_lora_artifact, shared_cache, training_gpus
from .schema import Job, ResultRecord, write_result


def server_descendants(root_pid: int, *, proc_root: Path = Path("/proc")) -> set[int]:
    """Find current descendants without depending on ps or a process session."""
    parents: dict[int, int] = {}
    for entry in proc_root.iterdir() if proc_root.is_dir() else ():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            parents[int(entry.name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    found, frontier = set(), {root_pid}
    while frontier:
        children = {pid for pid, parent in parents.items() if parent in frontier and pid not in found}
        found.update(children)
        frontier = children
    return found


def terminate_pids(pids, *, kill=os.kill, wait=lambda: None) -> None:
    """Best-effort exact-PID cleanup; callers verify GPU memory independently."""
    remaining = set(pids)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in sorted(remaining):
            try:
                kill(pid, sig)
            except ProcessLookupError:
                remaining.discard(pid)
            except PermissionError:
                pass
        wait()
        if not remaining:
            break


def process_start_ns(pid: int, *, proc_root: Path = Path("/proc")) -> int | None:
    try:
        return int((proc_root / str(pid) / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def reap_server_children(work: Path, *, kill=os.kill, wait=lambda: None,
                         descendants=server_descendants, proc_root: Path = Path("/proc"),
                         active=lambda pid, proc_root: (proc_root / str(pid)).exists()) -> None:
    """Reap vLLM servers and EngineCore descendants that outlived their groups."""
    directory = work / "server-children"
    keep = directory / "retained"
    keep.mkdir(parents=True, exist_ok=True)
    targets: set[int] = set()
    for path in list(directory.glob("server-*.json")) + list(keep.glob("server-*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            pid = int(record["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            pid = 0
        if pid > 1 and active(pid, proc_root) and isinstance(record.get("started_ns"), int) and record.get("started_ns") == process_start_ns(pid, proc_root=proc_root):
            targets.add(pid)
            targets.update(descendants(pid, proc_root=proc_root))
            path.replace(keep / path.name)
            continue
        path.unlink(missing_ok=True)
    terminate_pids(targets, kill=kill, wait=wait)


def reap_gpu(gpus: int | Sequence[int], *, command=subprocess.run, kill=os.kill, wait=lambda: None) -> None:
    """Before a new seat, clear only compute PIDs on its explicitly owned cards."""
    devices = (gpus,) if isinstance(gpus, int) else tuple(gpus)
    try:
        result = command(["nvidia-smi", f"--id={','.join(map(str, devices))}", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError("cannot inspect the leased physical GPU before reuse") from exc
    if result.returncode:
        raise ConfigError("cannot inspect the leased physical GPU before reuse")
    pids = {int(line.strip()) for line in result.stdout.splitlines()
            if line.strip().isdecimal() and int(line.strip()) > 1}
    terminate_pids(pids, kill=kill, wait=wait)


def reap_after_exit(work: Path, gpu: int, *, gpus: Sequence[int] | None = None) -> None:
    """Exact server descendants plus GPU cleanup; never masks a runner result."""
    try:
        reap_server_children(work)
    finally:
        reap_gpu((gpu,) if gpus is None else gpus)


def process_job(job: Job, work: Path, *, pool_exchange=None):
    fetch_head(job, work)
    return LiquidRunner(job, work, pool_exchange=pool_exchange).run()


def capacity_process(job: Job, work: Path, transport: LocalWorkerTransport,
                     worker_name: str, lease_id: str):
    """Run a retry in the coordinator-launched worker with multiple visible cards."""
    training_gpus(job)  # reject a one-GPU worker before it starts the retry
    environment = dict(os.environ, SN120_LIQUID_CAPACITY_CHILD="1")
    log = work / f"{lease_id}-capacity.log"
    with log.open("wb") as output:
        result = subprocess.run(
            [sys.executable, "-m", "sn120_v2.liquid.worker", "run-once", "--root",
             str(transport.local_root), "--worker", worker_name, "--lease", lease_id],
            env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=output,
            cwd=Path(__file__).resolve().parents[2], check=False)
    record_path = work / lease_id / "record.json"
    if result.returncode or not record_path.is_file():
        raise InfraError("the multi-GPU capacity worker failed before returning a record")
    # Pool measurements already travelled through the child's ordinary transport.
    return ResultRecord.from_json(record_path.read_bytes()), ()


def read_snapshot_envelope(path: Path, lease_id: str, sequence: int) -> bytes:
    import json
    message = json.loads(path.read_text(encoding="utf-8"))
    if (message.get("kind") != "king_pool_snapshot" or message.get("lease_id") != lease_id
            or message.get("worker_id") not in (None, path.parent.parent.name)
            or message.get("sequence") != sequence):
        raise ConfigError("king pool snapshot names a different lease, worker or sequence")
    raw = canonical_json(message["snapshot"]) + b"\n"
    if message.get("sha256") != sha256_hex(raw):
        raise ConfigError("king pool snapshot envelope digest mismatch")
    return raw


def localized_job(job: Job, root: Path, lease_id: str, worker_name: str | None = None) -> Job:
    inbox = root / (worker_name or os.environ.get("SN120_LIQUID_WORKER", "inputs")) / "inbox"
    paths = {name: str(inbox / f"{lease_id}-{suffix}") for name, suffix in (
        ("batch_path", "batch.json"), ("irt_snapshot_path", "irt-snapshot.json"),
        ("king_bank_path", "king-bank.json"), ("king_pool_path", "king-pool.json"))}
    local = dataclasses.replace(job, **{name: path for name, path in paths.items() if getattr(job, name)})
    if not Path(local.batch_path).is_file() and (root / "inputs" / "batch.json").is_file():
        # Compatibility with the pre-fleet local bridge only.
        local = remote_job(job, remote_work=str(root / "inputs"))
    if file_sha256(local.batch_path) != job.batch_sha256:
        raise ConfigError("leased batch bytes do not match the dispatched digest")
    for name in (local.irt_snapshot_path, local.king_bank_path, local.king_pool_path):
        if name and not Path(name).is_file():
            raise ConfigError("a leased auxiliary input was not delivered")
    if job.king_pool_path and sha256_hex(Path(local.king_pool_path).read_bytes()) != job.king_pool_sha256:
        raise ConfigError("leased king pool input digest differs from its job")
    return local


def box_processor(job: Job, lease_work: Path, *, pool_exchange, persistent_work: Path,
                  scorer_active=None):
    from .kingbox import BoxScorerActivity, sample_box_job
    # Per-lease engine/log paths remain disposable; the row journal does not.
    persistent_work.mkdir(parents=True, exist_ok=True)
    return sample_box_job(job, lease_work, pool_exchange, journal_work=persistent_work,
                          scorer_active=scorer_active or BoxScorerActivity.from_environment())


def run(root: Path, worker_name: str, *, poll_s: float = 30.0, heartbeat_s: float = 30.0,
        sleep=time.sleep, should_drain=lambda: False, processor=None,
        pool_timeout_s: float = 300.0) -> None:
    if pool_timeout_s <= poll_s * 2:
        raise ConfigError("pool timeout must exceed two coordinator polling intervals")
    transport = LocalWorkerTransport(root)
    loop = WorkerLoop(transport, pod_id=worker_name.rsplit(":", 1)[0], gpu_idx=int(worker_name.rsplit(":", 1)[1]))
    work = root / worker_name / "work"
    work.mkdir(parents=True, exist_ok=True)

    def process(job: Job, lease):
        lease_id = lease["lease_id"]
        selected_processor = processor
        if job.execution_role == "king" and job.king_mode == "box":
            previous = os.environ.get("SN120_LIQUID_CHILD_PID_DIR")
            os.environ["SN120_LIQUID_CHILD_PID_DIR"] = str(work / lease_id / "server-children")
            try:
                process_one(job, work, transport, worker_name, lease_id,
                            processor=partial(box_processor, persistent_work=work / "box-journal"),
                            pool_timeout_s=pool_timeout_s, sleep=sleep)
            finally:
                if previous is None:
                    os.environ.pop("SN120_LIQUID_CHILD_PID_DIR", None)
                else:
                    os.environ["SN120_LIQUID_CHILD_PID_DIR"] = previous
            return None
        if job.execution_role == "king":
            previous = os.environ.get("SN120_LIQUID_CHILD_PID_DIR")
            os.environ["SN120_LIQUID_CHILD_PID_DIR"] = str(work / lease_id / "server-children")
            try:
                record, _ = process_one(job, work, transport, worker_name, lease_id,
                                        processor=process_job, pool_timeout_s=pool_timeout_s, sleep=sleep)
            finally:
                if previous is None:
                    os.environ.pop("SN120_LIQUID_CHILD_PID_DIR", None)
                else:
                    os.environ["SN120_LIQUID_CHILD_PID_DIR"] = previous
            return record
        if selected_processor is None:
            selected_processor = process_job
            if job.training_gpus > 1:
                selected_processor = lambda received, directory, **kwargs: capacity_process(received, directory, transport, worker_name, lease_id)
        previous = os.environ.get("SN120_LIQUID_CHILD_PID_DIR")
        os.environ["SN120_LIQUID_CHILD_PID_DIR"] = str(work / lease_id / "server-children")
        try:
            record, rows = process_one(job, work, transport, worker_name, lease_id,
                                       processor=selected_processor, pool_timeout_s=pool_timeout_s, sleep=sleep)
        finally:
            if previous is None:
                os.environ.pop("SN120_LIQUID_CHILD_PID_DIR", None)
            else:
                os.environ["SN120_LIQUID_CHILD_PID_DIR"] = previous
        loop.king_rows[lease_id] = tuple(row.to_dict() if hasattr(row, "to_dict") else row for row in rows)
        return record

    loop.run(process, poll_s=poll_s, heartbeat_s=heartbeat_s, sleep=sleep, should_drain=should_drain)


def worker_evidence(job: Job) -> dict[str, int]:
    """Observable launch metadata only; no batch, seed or environment values."""
    from .vgpu import physical_gpu
    from ..gpu.evaluator import ServeSettings
    physical = physical_gpu()
    if job.execution_role == "king" and job.king_mode == "box":
        port = os.environ.get("SN120_KING_BOX_PORT")
        if port is None or not port.isdecimal() or not 1 <= int(port) <= 65535:
            raise ConfigError("central king-box launch needs a separate king port")
        return {"physical_gpu": physical, "vllm_first_port": int(port)}
    return {"physical_gpu": physical, "vllm_first_port": ServeSettings().first_port + 16 * physical}


def process_one(job: Job, work: Path, transport: LocalWorkerTransport, worker_name: str,
                lease_id: str, *, processor=process_job, pool_timeout_s: float = 900.0,
                sleep=time.sleep):
    capacity = os.environ.pop("SN120_LIQUID_CAPACITY_CHILD", "") == "1"
    launch_devices = os.environ.get("SN120_LIQUID_TRAINING_GPUS") if capacity else None
    try:
        evidence = worker_evidence(job)
        lease_work = work / lease_id
        lease_work.mkdir(parents=True, exist_ok=True)
        physical = int(evidence["physical_gpu"])
        # Explicit launch capability is consumed by this lease only. Ambient
        # visibility alone never upgrades an ordinary one-GPU job.
        devices = training_gpus(job)
        # Do not launch another model beside orphaned servers from an earlier lease.
        reap_gpu(devices)
        if capacity:
            atexit.register(reap_after_exit, lease_work, physical, gpus=devices)
        job = localized_job(job, root=transport.local_root, lease_id=lease_id, worker_name=worker_name)
        transport.heartbeat(worker_name, lease_id, progress={"phase": "fetch", **evidence})
        (lease_work / "job.json").write_bytes(job.to_json() + b"\n")
        record_path = lease_work / "record.json"
        frontier_path = lease_work / "challenger-frontier.json"
        frontier_path.unlink(missing_ok=True)
        if job.decision.preset == "pooled":
            king_dir = lease_work / "king_pool" / sha256_hex(job.round_seed.encode()) / job.runner_id
            king_dir.mkdir(parents=True, exist_ok=True)
            (king_dir / "samples.jsonl").write_text("", encoding="utf-8")
        sequence = 0

        def exchange(rows):
            nonlocal sequence
            current = sequence
            transport._write(
                worker_name, "outbox", f"{lease_id}-pool-request-{current}.json",
                {"schema": "sn120-liquid-worker-message-v1", "kind": "king_pool",
                 "worker_id": worker_name, "lease_id": lease_id, "sequence": current,
                 "rows": [row.to_dict() for row in rows]},
            )
            deadline = time.monotonic() + pool_timeout_s
            while time.monotonic() < deadline:
                snapshot_path = transport.local_root / worker_name / "inbox" / f"{lease_id}-pool-{current}.json"
                if snapshot_path.exists():
                    message = read_snapshot_envelope(snapshot_path, lease_id, current)
                    snapshot_path.unlink()
                    sequence += 1
                    return message["snapshot"]
                sleep(0.1)
            raise ConfigError("timed out waiting for a coordinator king pool snapshot")

        runner_processor = (lambda received, directory: processor(received, directory, pool_exchange=exchange))
        frontier_stop = threading.Event()
        def report_frontier():
            while not frontier_stop.wait(30.0):
                with suppress(OSError, ValueError):
                    frontier = int(frontier_path.read_text(encoding="ascii"))
                    if type(frontier) is int and 0 <= frontier <= len(job.task_schedule):
                        transport.heartbeat(worker_name, lease_id,
                                            progress={"challenger_frontier": frontier})
        frontier = threading.Thread(target=report_frontier, daemon=True)
        if job.execution_role == "challenger" and job.king_task_ids == ():
            # Confirmation measures its own independent prefix; it is not the
            # gate progress used to schedule the shared central pool.
            frontier.start()
        try:
            record = runner_processor(job, lease_work) if job.decision.preset == "pooled" else processor(job, lease_work)
        except InfraError as exc:
            if str(exc) != "training_capacity: one-GPU training exhausted the production budget":
                preserve_traceback(work)
                raise
            record = failure_record(job, str(exc), "infra")
        except Exception:
            # Python frames and source locations only: no task, gold or batch data.
            (work / f"{lease_id}-runner-traceback.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            frontier_stop.set()
            if job.execution_role == "challenger":
                frontier.join()
            if capacity:
                reap_after_exit(lease_work, physical, gpus=devices)
        if job.king_mode == "box" and job.execution_role == "king":
            # This head-keyed local journal supports restart; the coordinator
            # snapshot is authoritative, and no rollout text is retained here.
            unlink_shared_links(lease_work, shared_cache(job))
            return None, ()
        rows = []
        for path in sorted((lease_work / "king_pool").glob("*/*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(PoolSample.from_json(line).to_dict())
        if record is not None and (record.status == "win" or job.keep_lora):
            if not record.lora_artifact:
                raise InfraError("a retained liquid result needs its scored LoRA artifact")
            retain_lora_artifact(lease_work, LoRAArtifact.from_dict(record.lora_artifact))
            record = dataclasses.replace(record, lora_kept="keep/lora")
        if record is not None:
            write_result(record, record_path)
        king_rows = [PoolSample.from_dict(row) for row in rows]
        cleanup(lease_work, keep=record_path, retain_lora=bool(record and record.lora_kept))
        unlink_shared_links(lease_work, shared_cache(job))
        return record, tuple(king_rows)
    finally:
        os.environ.pop("SN120_LIQUID_TRAINING_GPUS", None)
        if launch_devices is not None:
            os.environ["SN120_LIQUID_TRAINING_GPUS"] = launch_devices


def unlink_shared_links(work: Path, sources: tuple[Path | None, Path | None]) -> None:
    """Remove this lease's links, never a file in the verified shared cache."""
    identities = {source.name for source in sources if source is not None}
    cache = work / "cache"
    for identity in identities:
        target = cache / identity
        if target.is_dir():
            shutil.rmtree(target)


def run_once(root: Path, worker_name: str, lease_id: str, *, pool_timeout_s: float = 900.0,
             processor=None, sleep=time.sleep):
    """Execute exactly the coordinator's named lease, then return over SSH."""
    if not pool_timeout_s > 60:
        raise ConfigError("pool timeout must exceed the coordinator polling interval")
    transport = LocalWorkerTransport(root)
    selected = next((message for message in transport.read_inbox(worker_name)
                     if message.get("kind") == "lease" and not message.get("cancelled")
                     and (message.get("lease") or {}).get("lease_id") == lease_id), None)
    if selected is None:
        raise ConfigError("named liquid lease is not available to this worker")
    job = Job.from_dict(selected["job"])
    if processor is None:
        processor = process_job
        if job.training_gpus > 1:
            if not os.environ.get("SN120_LIQUID_CAPACITY_CHILD"):
                processor = lambda received, directory, **kwargs: capacity_process(received, directory, transport, worker_name, lease_id)
            elif not os.environ.get("SN120_LIQUID_TRAINING_GPUS"):
                raise ConfigError("capacity child has no explicit multi-GPU launch")
    loop = WorkerLoop(transport, pod_id=worker_name.rsplit(":", 1)[0],
                      gpu_idx=int(worker_name.rsplit(":", 1)[1]))
    work = root / worker_name / "work"
    work.mkdir(parents=True, exist_ok=True)

    def process(job, lease):
        if job.execution_role == "king":
            previous = os.environ.get("SN120_LIQUID_CHILD_PID_DIR")
            os.environ["SN120_LIQUID_CHILD_PID_DIR"] = str(work / lease_id / "server-children")
            selected = partial(box_processor, persistent_work=work / "box-journal") if job.king_mode == "box" else process_job
            try:
                process_one(job, work, transport, worker_name, lease_id,
                            processor=selected, pool_timeout_s=pool_timeout_s, sleep=sleep)
            finally:
                if previous is None:
                    os.environ.pop("SN120_LIQUID_CHILD_PID_DIR", None)
                else:
                    os.environ["SN120_LIQUID_CHILD_PID_DIR"] = previous
            return None
        previous = os.environ.get("SN120_LIQUID_CHILD_PID_DIR")
        os.environ["SN120_LIQUID_CHILD_PID_DIR"] = str(work / lease_id / "server-children")
        try:
            record, rows = process_one(job, work, transport, worker_name, lease_id,
                                       processor=processor, pool_timeout_s=pool_timeout_s, sleep=sleep)
        finally:
            if previous is None:
                os.environ.pop("SN120_LIQUID_CHILD_PID_DIR", None)
            else:
                os.environ["SN120_LIQUID_CHILD_PID_DIR"] = previous
        loop.king_rows[lease_id] = tuple(row.to_dict() if hasattr(row, "to_dict") else row for row in rows)
        return record

    loop._process(process, Job.from_dict(selected["job"]), selected["lease"], heartbeat_s=30.0,
                  progress=worker_evidence(Job.from_dict(selected["job"])))


def main(argv=None) -> int:
    actual_argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.worker", description=__doc__)
    parser.add_argument("--root", required="run-once" not in actual_argv)
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--heartbeat-s", type=float, default=30.0)
    parser.add_argument("--pool-timeout-s", type=float, default=300.0)
    parser.add_argument("--worker", default=os.environ.get("SN120_LIQUID_WORKER", ""))
    commands = parser.add_subparsers(dest="command")
    once = commands.add_parser("run-once")
    once.add_argument("--root", required=True)
    once.add_argument("--worker", required=True)
    once.add_argument("--lease", required=True)
    once.add_argument("--pool-timeout-s", type=float, default=900.0)
    if "run-once" not in actual_argv and "--worker" not in actual_argv:
        actual_argv = [*actual_argv, "--worker", os.environ.get("SN120_LIQUID_WORKER", "")]
    args = parser.parse_args(actual_argv)
    root = Path(args.root).resolve()
    if args.command == "run-once":
        run_once(root, args.worker, args.lease, pool_timeout_s=args.pool_timeout_s)
        return 0
    worker = args.worker or root.name.replace("gpu-", f"{os.environ.get('SN120_LIQUID_POD_ID', 'local-pod')}:")
    if not args.worker and "SN120_LIQUID_POD_ID" not in os.environ:
        raise ConfigError("SN120_LIQUID_POD_ID or --worker=pod_id:gpu_idx is required")
    run(root, worker, poll_s=args.poll_s, heartbeat_s=args.heartbeat_s,
        pool_timeout_s=args.pool_timeout_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
