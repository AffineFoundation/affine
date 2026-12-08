"""Eight-GPU public-batch smoke test; no production state or private replay.

The only input batch is the operator-supplied public r000284 UID 702 file.
Every shortened parameter is explicit in the job and result. The control host
owns SSH, durable leases, and the trusted pool. Pods have no credentials.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Callable, Mapping, Sequence

from ..canonical import canonical_json, file_sha256, sha256_hex
from ..errors import ConfigError, InfraError
from ..gpu.plan import install_digest
from ..headfold import read_json
from ..irt import draw_from_snapshot
from ..params import Params
from ..replicate import Contract
from ..types import HeadManifest
from .coordinator import Coordinator, CoordinatorPool, FileTransport
from .decide import DecisionSettings
from .orchestrator import utc_now
from .pooled import PoolIdentity, PoolSnapshot, sampling_params_digest, shared_schedule
from .schema import Job

PUBLIC_ROUND = "r000284"
PUBLIC_UID = 702
PUBLIC_BATCH_SHA256_PREFIX = "6d20871b"
# mining.json has no byte counts. This explicit conservative estimate is only
# for free-disk preflight; fetch still verifies every manifest byte and digest.
ESTIMATED_HEAD_BYTES = 200 * 1024 ** 3
COMPONENTS = ("bootstrap", "eight_workers", "physical_gpus", "ports", "physical_usage",
              "prefetch_shared_cache", "train", "merged_serve", "king_challenger_scoring",
              "record", "pool_publish_merge_snapshot", "lease_heartbeat_complete", "kill_requeue", "cleanup_wipe")


def _atomic(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def _append(path: Path, row: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n")


def smoke_jobs(contract: Contract, snapshot: Mapping, *, batch_path: Path, batch_sha256: str,
               block_hash: str, hotkey: str, registration_block: int, pod_id: str,
               vllm_version: str, n_tasks: int = 50, train_time_budget_s: int = 600,
               train_steps: int | None = None, king_mode: str = "own1") -> list[Job]:
    """Build eight public-batch jobs; these overrides are never runner defaults."""
    if not batch_sha256.startswith(PUBLIC_BATCH_SHA256_PREFIX) or file_sha256(batch_path) != batch_sha256:
        raise ConfigError("smoke accepts only the supplied public r000284 UID 702 batch digest")
    if block_hash.startswith("0x"):
        block_hash = block_hash[2:]
    if (not isinstance(snapshot, Mapping) or not isinstance(block_hash, str)
            or len(block_hash) != 64 or any(char not in "0123456789abcdefABCDEF" for char in block_hash)):
        raise ConfigError("smoke needs a public IRT snapshot and 64-character block hash")
    if king_mode not in ("own", "own1") or not 1 <= n_tasks <= 50 or not 1 <= train_time_budget_s <= contract.params.train_time_budget_s:
        raise ConfigError("smoke is capped at 50 tasks, the production training budget, and own/own1 king")
    if train_steps is not None and not 1 <= train_steps <= 10:
        raise ConfigError("smoke training steps must be between one and ten")
    overrides = {"n_tasks": n_tasks, "train_time_budget_s": train_time_budget_s}
    if train_steps is not None:
        overrides["train_steps"] = train_steps
    draw = draw_from_snapshot(snapshot, sha256_hex(f"liquid-smoke|{contract.head.version_id}|{batch_sha256}".encode()), n_tasks)
    schedule = shared_schedule(draw.task_ids, contract.head.version_id)
    jobs = []
    for index in range(8):
        seed = draw.round_seed
        jobs.append(Job(contract.doc, f"smoke-{contract.head.version_id[:12]}-{index}", hotkey,
                        PUBLIC_UID, registration_block, batch_sha256, str(batch_path), seed, block_hash,
                        irt_snapshot=None, irt_snapshot_path="IRT_SNAPSHOT_PATH",
                        decision=DecisionSettings(preset="pooled"), king_mode=king_mode,
                        serve_mode="merged", task_schedule=schedule, pod_id=pod_id,
                        vllm_version=vllm_version, job_index=index, smoke_overrides=overrides,
                        worker_affinity=f"{pod_id}:{index}"))
    return jobs
class SshChannel:
    """Atomic files through explicit SSH commands; no agent forwarding."""
    def __init__(self, ssh: Sequence[str], known_hosts: Path, *, command: Callable = subprocess.run,
                 process_factory=subprocess.Popen):
        if not ssh or any(not isinstance(part, str) or not part for part in ssh):
            raise ConfigError("smoke --ssh must be a nonempty SSH command")
        self.ssh, self.known_hosts, self.command = list(ssh), Path(known_hosts), command
        self.process_factory = process_factory
        self.process = None
        self.target = self.ssh[-1]
        self.base = self.ssh[:-1] + ["-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o",
                                      f"UserKnownHostsFile={known_hosts}", "-o", "StrictHostKeyChecking=yes", self.target]

    def remote(self, script: str, *, timeout: float = 7200) -> str:
        result = self.command([*self.base, script], capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise InfraError("smoke SSH command failed (exit code only retained)")
        return result.stdout

    def _copy(self, source: Path, destination: str, *, directory: bool = False) -> None:
        flags = (["-r"] if directory else []) + ["-q"]
        result = self.command(["scp", *flags, *self.base[1:-1], str(source),
                               f"{self.target}:{destination}"], capture_output=True, timeout=600)
        if result.returncode:
            raise InfraError("smoke SCP command failed (exit code only retained)")

    def put_bytes(self, pod_id: str, path: str, raw: bytes) -> None:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="liquid-smoke-input-") as directory:
            local = Path(directory) / "input"
            local.write_bytes(raw)
            parent = str(PurePosixPath(path).parent)
            self.remote(f"mkdir -p -- {shlex.quote(parent)}")
            self._copy(local, path + ".tmp")
            self.remote(f"mv -- {shlex.quote(path + '.tmp')} {shlex.quote(path)}")

    def put_json(self, pod_id: str, path: str, document: Mapping) -> None:
        self.put_bytes(pod_id, path, canonical_json(document) + b"\n")

    def read_bytes(self, pod_id: str, path: str) -> bytes | None:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="liquid-smoke-read-") as directory:
            local = Path(directory) / "message"
            result = self.command(["scp", "-q", *self.base[1:-1], f"{self.target}:{path}", str(local)],
                                  capture_output=True, timeout=120)
            if result.returncode:
                return None
            return local.read_bytes()

    def read_json(self, pod_id: str, path: str):
        raw = self.read_bytes(pod_id, path)
        return json.loads(raw) if raw is not None else None

    def list_files(self, pod_id: str, path: str) -> list[str]:
        result = self.command([*self.base, f"find {shlex.quote(path)} -maxdepth 1 -type f -name '*.json' -printf '%f\\n'"],
                              capture_output=True, text=True, timeout=120)
        if result.returncode:
            return []
        return result.stdout.splitlines()

    def remove(self, pod_id: str, path: str) -> None:
        self.remote(f"rm -f -- {shlex.quote(path)}")


def report_template() -> dict:
    return {"schema": "sn120-liquid-public-smoke-v1", "public_round": PUBLIC_ROUND, "public_uid": PUBLIC_UID,
            "components": {name: {"status": "pending", "detail": ""} for name in COMPONENTS},
            "workers": {}, "phase_wall_s": {}, "physical_usage": {}, "timings": {}, "pool_snapshots": []}


def save_report(state_dir: Path, report: dict) -> None:
    _atomic(state_dir / "smoke-report.json", json.dumps(report, sort_keys=True, indent=1, allow_nan=False).encode() + b"\n")


def component(report: dict, name: str, passed: bool, detail: str = "") -> None:
    report["components"][name] = {"status": "pass" if passed else "fail", "detail": detail}
    if report["components"].get(name) is None:
        raise ConfigError("unknown smoke report component")


class SmokeRun:
    def __init__(self, args, *, channel=None, clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.args, self.clock, self.sleep = args, clock, sleep
        self.state_dir = Path(args.state_dir).resolve()
        self.channel = channel or SshChannel(shlex.split(args.ssh), Path(args.known_hosts))
        self.transport = FileTransport(self.channel, remote_root=args.remote_root, acknowledge=True)
        self.pod_id = args.pod_id
        self.workers = [f"{self.pod_id}:{gpu}" for gpu in range(8)]
        self.report = report_template()
        if (self.state_dir / "smoke-report.json").exists():
            self.report = json.loads((self.state_dir / "smoke-report.json").read_text())
        self.pool = None
        import threading
        self.lock = threading.RLock()
        # Filled only from worker heartbeats, never from the requested layout.
        self.launch_evidence = {"physical_gpus": set(), "ports": set()}
        self.worker_errors = []
        self.expected_kills: set[int] = set()
        self.waiting_kill_heartbeats: set[int] = set()

    def event(self, event: str, **fields) -> None:
        _append(self.state_dir / "events.jsonl", {"at_utc": utc_now(self.clock), "event": event, **fields})

    def prepare(self) -> list[Job]:
        batch = Path(self.args.batch).resolve()
        contract = Contract.load(self.args.contract)
        snapshot = read_json(self.args.irt_snapshot, "public IRT snapshot")
        local_inputs = self.state_dir / "inputs"
        local_inputs.mkdir(parents=True, exist_ok=True)
        block_hash = self.args.block_hash.removeprefix("0x")
        jobs = smoke_jobs(contract, snapshot, batch_path=batch, batch_sha256=file_sha256(batch),
                          block_hash=block_hash, hotkey=self.args.hotkey,
                          registration_block=self.args.registration_block, pod_id=self.pod_id,
                          vllm_version=self.args.vllm_version, n_tasks=self.args.n_tasks,
                          train_time_budget_s=self.args.train_time_budget_s, train_steps=self.args.train_steps,
                          king_mode=self.args.king)
        for job in jobs:
            _atomic(local_inputs / f"{job.runner_id}.json", job.to_json() + b"\n")
        public_batch = local_inputs / "public-batch.json"
        public_irt = local_inputs / "public-irt-snapshot.json"
        _atomic(public_batch, batch.read_bytes())
        _atomic(public_irt, Path(self.args.irt_snapshot).read_bytes())
        jobs = [dataclasses.replace(job, batch_path=str(public_batch), irt_snapshot_path=str(public_irt))
                for job in jobs]
        params = Params.from_public_dict(contract.doc["params"])
        identity = PoolIdentity(contract.head.version_id, sampling_params_digest(params), self.args.vllm_version,
                                install_digest(), contract.head.base_hash)
        self.pool = CoordinatorPool(self.state_dir / "trusted", identity)
        control = Coordinator(self.state_dir / "coordinator.json", transport=self.transport,
                              lease_ttl_s=self.args.lease_ttl_s, clock=self.clock, pool=self.pool)
        if control.state["jobs"]:
            expected = {job.runner_id: job.to_dict() for job in jobs}
            actual = {row["job"]["runner_id"]: row["job"] for row in control.state["jobs"].values()}
            if actual != expected:
                raise ConfigError("resume inputs do not match the durable public smoke jobs")
        else:
            for job in jobs:
                control.enqueue(job)
        self.control = control
        return jobs

    def prefetch(self) -> None:
        contract = Contract.load(self.args.contract)
        required_bytes = ESTIMATED_HEAD_BYTES
        minimum_free = 2 * required_bytes + self.args.scratch_gib_per_gpu * 8 * 1024 ** 3
        command = (f"{shlex.quote(self.args.remote_python)} -c "
                   f'"import shutil; print(shutil.disk_usage({str(self.args.remote_root)!r}).free)"')
        try:
            free = int(self.channel.remote(f"mkdir -p -- {shlex.quote(self.args.remote_root)}; {command}").strip())
        except (InfraError, ValueError):
            free = 0
        if free < minimum_free:
            raise InfraError("pod has insufficient free disk for linked heads and eight isolated workers")
        params = dataclasses.replace(Params.from_public_dict(contract.doc["params"]), eval_merged=True)
        prefetch = Contract(dataclasses.replace(contract, params=params).doc, params, contract.manifest)
        local = self.state_dir / "public-mining.json"
        _atomic(local, canonical_json(prefetch.doc) + b"\n")
        self.channel.put_bytes(self.pod_id, self.args.remote_root + "/shared/mining.json", local.read_bytes())
        command = (f"cd {shlex.quote(self.args.remote_code)} && PYTHONPATH=. "
                   f"{shlex.quote(self.args.remote_python)} -m sn120_v2.liquid.bootstrap prefetch "
                   f"--contract {shlex.quote(self.args.remote_root + '/shared/mining.json')} "
                   f"--shared {shlex.quote(self.args.remote_root + '/shared')}")
        self.channel.remote(command, timeout=3600)
        component(self.report, "bootstrap", True, "public contract and foreground per-GPU worker plan")
        component(self.report, "prefetch_shared_cache", True, "prod fetch verified the shared base and master")
        save_report(self.state_dir, self.report)

    def wipe(self) -> None:
        root = PurePosixPath(self.args.remote_root)
        for gpu in range(8):
            directory = root / f"gpu-{gpu}"
            self.channel.remote(
                f"for pid_file in {shlex.quote(str(directory))}/*.pid; do "
                "test ! -s \"$pid_file\" || kill -TERM -- -$(cat \"$pid_file\"); done")
        self.channel.remote(f"sleep 2; {shlex.quote(self.args.remote_python)} -m sn120_v2.liquid.bootstrap wipe "
                            f"--work {shlex.quote(self.args.remote_root)} --shared {shlex.quote(self.args.remote_root + '/shared')}")
        listing = self.channel.remote(f"find {shlex.quote(self.args.remote_root)} -mindepth 1 -printf '%P\\n'")
        self.report["components"]["cleanup_wipe"] = {"status": "pass" if not listing.strip() else "fail",
                                                       "detail": "verification listing contains paths only"}
        self.report["cleanup_listing"] = listing.splitlines()
        save_report(self.state_dir, self.report)

    def pid_path(self, gpu: int, lease_id: str = "worker") -> str:
        return self.args.remote_root + f"/gpu-{gpu}/{lease_id}.pid"

    def clear_gpu(self, gpu: int) -> None:
        """Reap exact compute PIDs, including vLLM's detached EngineCore."""
        command = (f"pids=$(nvidia-smi --id={gpu} --query-compute-apps=pid --format=csv,noheader); "
                   "for pid in $pids; do case \"$pid\" in (*[!0-9]*|'') ;; (*) kill -TERM -- \"$pid\" ;; esac; done; "
                   "sleep 2; "
                   "for pid in $pids; do case \"$pid\" in (*[!0-9]*|'') ;; (*) kill -KILL -- \"$pid\" 2>/dev/null || : ;; esac; done")
        self.channel.remote(command)

    def _worker_command(self, gpu: int, lease: Mapping) -> None:
        root = PurePosixPath(self.args.remote_root)
        worker = f"{self.pod_id}:{gpu}"
        lease_id = str(lease["lease_id"])
        command = (
            f"cd {shlex.quote(self.args.remote_code)} && "
            f"exec env PYTHONPATH=. SN120_LIQUID_PHYSICAL_GPU={gpu} CUDA_VISIBLE_DEVICES={gpu} "
            f"SN120_LIQUID_SHARED={shlex.quote(str(root / 'shared'))} "
            f"{shlex.quote(self.args.remote_python)} -m sn120_v2.liquid.worker run-once "
            f"--root {shlex.quote(str(root))} --worker {shlex.quote(worker)} "
            f"--lease {shlex.quote(lease_id)} --pool-timeout-s {self.args.pool_timeout_s} "
            f"> {shlex.quote(str(root / f'gpu-{gpu}' / f'{lease_id}.log'))} 2>&1")
        self.channel.remote(f"mkdir -p -- {shlex.quote(str(root / f'gpu-{gpu}'))}")
        self.clear_gpu(gpu)
        pid_path = self.pid_path(gpu, lease_id)
        # One foreground SSH session owns the exact process group. A
        # replacement lease has a different file and cannot erase this cleanup.
        script = f'printf "%s\\n" $$ > {shlex.quote(pid_path)}; {command}'
        self.channel.remote(f"setsid sh -c {shlex.quote(script)}")
        try:
            self.channel.remote(f"while kill -0 -- $(cat {shlex.quote(pid_path)}) 2>/dev/null; do sleep 1; done")
        finally:
            self.clear_gpu(gpu)
            self.channel.remote(f"rm -f -- {shlex.quote(pid_path)}")

    def worker_main(self, gpu: int) -> None:
        """Supervise one physical seat until its job has a canonical record."""
        worker = f"{self.pod_id}:{gpu}"
        while True:
            with self.lock:
                for name in self.workers:
                    self.control.poll(name)
                active = next((row for row in self.control.state["jobs"].values()
                               if row["status"] == "leased" and row["worker_id"] == worker), None)
                lease = (dict(self.control.state["leases"][active["lease_id"]]) if active is not None
                         else self.control.lease(worker))
            if lease is None:
                return
            with self.lock:
                if gpu in self.waiting_kill_heartbeats:
                    row = self.control.state["jobs"][lease["seat"]]
                    if not row.get("last_heartbeat_utc"):
                        self.control.reconcile()
                        self.sleep(self.args.poll_s)
                        continue
                    self.waiting_kill_heartbeats.discard(gpu)
            # An interrupted controller must not start a second process while
            # the foreground worker from its previous SSH session is alive.
            while self.pid_active(gpu, str(lease["lease_id"])):
                self.sleep(self.args.poll_s)
            self._worker_command(gpu, lease)
            with self.lock:
                killed = gpu in self.expected_kills
                self.expected_kills.discard(gpu)
            if killed:
                # The deliberate kill test ends this SSH with a signal. Its
                # nonzero status is not a failure of the other seven workers.
                self.control.reconcile()
                # Its replacement needs an immediate acceptance heartbeat;
                # main-loop polling handles the short expiry/requeue window.
                self.waiting_kill_heartbeats.add(gpu)
            self.sleep(self.args.poll_s)

    def pid_active(self, gpu: int, lease_id: str) -> bool:
        path = self.pid_path(gpu, lease_id)
        output = self.channel.remote(
            f"if test -s {shlex.quote(path)} && kill -0 -- $(cat {shlex.quote(path)}) 2>/dev/null; "
            "then printf active; fi")
        return output.strip() == "active"

    def supervise(self, gpu: int) -> None:
        try:
            self.worker_main(gpu)
        except Exception as exc:
            with self.lock:
                if gpu in self.expected_kills:
                    self.expected_kills.discard(gpu)
                    self.waiting_kill_heartbeats.add(gpu)
                    self.event("expected_killed_session", gpu=gpu, error=type(exc).__name__)
                else:
                    self.worker_errors.append((gpu, type(exc).__name__))
                    self.event("worker_command_failed", gpu=gpu, error=type(exc).__name__)

    def dispatch(self) -> list[str]:
        """Eight independent foreground SSH sessions, all polled by the host."""
        import threading
        threads = [threading.Thread(target=self.supervise, args=(gpu,), daemon=True) for gpu in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if self.worker_errors:
            raise InfraError("one or more worker SSH sessions failed; durable leases can resume")
        return list(self.workers)

    def progress(self) -> None:
        for row in self.control.state["jobs"].values():
            job = Job.from_dict(row["job"])
            self.report["workers"][job.runner_id] = {
                "worker": row["worker_id"], "lease": row["lease_id"], "phase": (row.get("progress") or {}).get("phase", row["status"]),
                "last_heartbeat_utc": row.get("last_heartbeat_utc", ""), "status": row["status"],
                "job_index": job.job_index}
        save_report(self.state_dir, self.report)

    def usage(self, gpu: int) -> list[str]:
        raw = self.channel.remote(f"nvidia-smi --id={gpu} --query-compute-apps=pid --format=csv,noheader")
        return [line.strip() for line in raw.splitlines() if line.strip().isdecimal()]

    def kill_worker(self, gpu: int) -> str:
        worker = f"{self.pod_id}:{gpu}"
        row = next(row for row in self.control.state["jobs"].values() if row["worker_id"] == worker)
        if not row.get("last_heartbeat_utc"):
            raise InfraError("refusing to kill a smoke worker before its first observed heartbeat")
        old_lease = row["lease_id"]
        # The foreground SSH shell owns this lease's worker process group.
        pid_path = self.pid_path(gpu, old_lease)
        command = (f"test -s {shlex.quote(pid_path)} && "
                   f"kill -TERM -- -$(cat {shlex.quote(pid_path)})")
        with self.lock:
            self.expected_kills.add(gpu)
        try:
            self.channel.remote(command)
        except Exception:
            with self.lock:
                self.expected_kills.discard(gpu)
            raise
        self.event("worker_killed", worker=worker, previous_lease=old_lease)
        while row["status"] == "leased":
            self.sleep(min(1, self.control.lease_ttl_s))
            self.control.reconcile()
        if row["status"] != "queued":
            raise InfraError("killed smoke worker did not requeue")
        stale = {"schema": "sn120-liquid-worker-message-v1", "kind": "record", "worker_id": worker,
                 "lease_id": old_lease, "record": dataclasses.replace(
                     __import__("sn120_v2.liquid.runner", fromlist=["failure_record"]).failure_record(
                         Job.from_dict(row["job"]), "late public smoke result", "no_decision"),
                     smoke_overrides=Job.from_dict(row["job"]).smoke_overrides).to_dict()}
        if self.control.receive(stale):
            raise InfraError("stale lease record was accepted")
        component(self.report, "kill_requeue", True,
                  "observed heartbeat, lease-specific process-group kill, expiry, queued replacement and stale-result fence")
        self.event("worker_requeued", worker=worker, previous_lease=old_lease, billing_stopped=False)
        save_report(self.state_dir, self.report)
        return old_lease

    def verify_phases(self) -> None:
        self.progress()
        results = list(self.control.state["results"].values())
        eight_records = len(results) == 8 and len({row["record"]["runner_id"] for row in results}) == 8
        used = self.report.get("physical_usage", {})
        component(self.report, "eight_workers", eight_records and all(
            row["last_heartbeat_utc"] for row in self.report["workers"].values()), "eight distinct observed workers and records")
        component(self.report, "physical_gpus", self.launch_evidence.get("physical_gpus", set()) == set(range(8)),
                  "bootstrap env pins SN120_LIQUID_PHYSICAL_GPU and CUDA_VISIBLE_DEVICES")
        component(self.report, "ports", self.launch_evidence["ports"] == {8100 + 16 * gpu for gpu in range(8)},
                  "disjoint per-worker vLLM port bases")
        component(self.report, "physical_usage", all(used.get(str(gpu), 0) > 0 for gpu in range(8)),
                  "nvidia-smi observed compute applications on all eight GPUs")
        if not self.pool.snapshot_path.is_file():
            component(self.report, "pool_publish_merge_snapshot", False, "no canonical snapshot")
        else:
            snapshot = PoolSnapshot.from_json(self.pool.snapshot_path.read_bytes())
            component(self.report, "pool_publish_merge_snapshot", bool(snapshot.rows) and all(
                row["record"].get("king_pool_sha256") for row in results), "admitted rows merged and canonical snapshot retained")
            self.report["pool_snapshots"] = [{"path": str(self.pool.snapshot_path), "sha256": sha256_hex(self.pool.snapshot_path.read_bytes()),
                                              "admitted_rows": len(snapshot.rows)}]
        component(self.report, "lease_heartbeat_complete", len(self.control.state["jobs"]) == 8 and all(
            row["status"] == "terminal" and row.get("last_heartbeat_utc") for row in self.control.state["jobs"].values()),
                  "all jobs heartbeated and terminal; expired attempts remain fenced")
        for result in results:
            record = result["record"]
            self.report["phase_wall_s"][record["runner_id"]] = record.get("phase_wall_s", {})
        component(self.report, "record", eight_records, f"{len(results)} canonical records")
        component(self.report, "train", eight_records and all(row["record"].get("train_report") for row in results),
                  "prod train report evidence in every record")
        component(self.report, "merged_serve", eight_records and all(
            row["record"].get("serve_mode") == "merged" and row["record"].get("merged_weights_sha256") for row in results),
                  "merged weights and serving recorded for every worker")
        component(self.report, "king_challenger_scoring", eight_records and all(
            row["record"].get("king_pool_sha256") and row["record"].get("king_pool_n_king") for row in results),
                  "king/challenger evidence; no_decision can require an outlier rerun")
        save_report(self.state_dir, self.report)

    def run(self) -> dict:
        started = time.monotonic()
        self.prefetch()
        import threading
        dispatch = threading.Thread(target=self.dispatch, daemon=True)
        dispatch.start()
        last_log = 0.0
        while dispatch.is_alive() or any(row["status"] in ("queued", "leased") for row in self.control.state["jobs"].values()):
            if time.monotonic() - started > self.args.wall_timeout_s:
                raise InfraError("smoke wall-clock timeout; durable state can resume")
            with self.lock:
                for worker in self.workers:
                    self.control.poll(worker)
                for row in self.control.state["jobs"].values():
                    progress = row.get("progress") or {}
                    gpu = progress.get("physical_gpu")
                    port = progress.get("vllm_first_port")
                    if isinstance(gpu, int) and gpu in range(8) and isinstance(port, int):
                        self.launch_evidence["physical_gpus"].add(gpu)
                        self.launch_evidence["ports"].add(port)
                kill_gpu = getattr(self.args, "kill_after_heartbeat", None)
                if (kill_gpu is not None and self.report["components"]["kill_requeue"]["status"] == "pending"
                        and any(row["worker_id"] == f"{self.pod_id}:{kill_gpu}" and row.get("last_heartbeat_utc")
                                for row in self.control.state["jobs"].values())):
                    self.kill_worker(kill_gpu)
                if self.worker_errors:
                    break
            if time.monotonic() - last_log >= self.args.poll_s:
                with self.lock:
                    self.progress()
                for gpu in range(8):
                    try:
                        pids = self.usage(gpu)
                    except InfraError:
                        self.event("pod_observation_failed", error="InfraError", billing_stopped_verified=False)
                        break
                    gpu_key = str(gpu)
                    self.report["physical_usage"][gpu_key] = max(
                        self.report["physical_usage"].get(gpu_key, 0), len(pids))
                last_log = time.monotonic()
            self.sleep(self.args.poll_s)
        if self.worker_errors:
            dispatch.join(timeout=1)
            raise InfraError("one or more worker SSH sessions failed; durable leases can resume")
        dispatch.join()
        for worker in self.workers:
            self.control.poll(worker)
        for seat, result in self.control.state["results"].items():
            record = self.control.state["jobs"][seat]["job"]
            directory = self.state_dir / "records" / record["runner_id"]
            _atomic(directory / "record.json", canonical_json(result["record"]) + b"\n")
        self.verify_phases()
        self.report["timings"] = {"wall_s": time.monotonic() - started, "finished_at_utc": utc_now(self.clock)}
        if getattr(self.args, "wipe", False):
            self.wipe()
        save_report(self.state_dir, self.report)
        return self.report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.smoke", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", aliases=["kill-worker"])
    run.add_argument("--gpu", type=int, choices=range(8))
    run.add_argument("--ssh", required=True, help="SSH command ending in its target, e.g. 'ssh -i KEY root@HOST'")
    run.add_argument("--known-hosts", required=True, type=Path)
    run.add_argument("--remote-root", required=True)
    run.add_argument("--batch", required=True)
    run.add_argument("--contract", required=True)
    run.add_argument("--irt-snapshot", required=True)
    run.add_argument("--block-hash", required=True)
    run.add_argument("--hotkey", required=True)
    run.add_argument("--registration-block", type=int, required=True)
    run.add_argument("--state-dir", required=True)
    run.add_argument("--pod-id", default="smoke")
    run.add_argument("--vllm-version", required=True)
    run.add_argument("--remote-code", default="/root/liq/affine/v2")
    run.add_argument("--remote-python", default="/root/liq/venv/bin/python")
    run.add_argument("--n-tasks", type=int, default=50)
    run.add_argument("--train-time-budget-s", type=int, default=600)
    run.add_argument("--train-steps", type=int)
    run.add_argument("--king", choices=("own1", "own"), default="own1")
    run.add_argument("--lease-ttl-s", type=float, default=600)
    run.add_argument("--poll-s", type=float, default=5)
    run.add_argument("--wall-timeout-s", type=float, default=7200)
    run.add_argument("--scratch-gib-per-gpu", type=int, default=200)
    run.add_argument("--pool-timeout-s", type=float, default=900)
    run.add_argument("--kill-after-heartbeat", type=int, choices=range(8))
    run.add_argument("--wipe", action="store_true")
    wipe = commands.add_parser("wipe")
    for command in (wipe, commands.add_parser("report")):
        command.add_argument("--ssh", required=True)
        command.add_argument("--known-hosts", required=True, type=Path)
        command.add_argument("--remote-root", required=True)
        command.add_argument("--state-dir", required=True)
        command.add_argument("--pod-id", default="smoke")
        command.add_argument("--remote-code", default="/root/liq/affine/v2")
        command.add_argument("--remote-python", default="/root/liq/venv/bin/python")
        command.add_argument("--lease-ttl-s", type=float, default=600)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "report":
        path = Path(args.state_dir) / "smoke-report.json"
        print(path.read_text(), end="")
        return 0
    # Delayed binding permits fully offline tests to inject an SSH channel.
    driver = SmokeRun(args)
    if args.command == "wipe":
        driver.wipe()
        print(json.dumps(driver.report, sort_keys=True, allow_nan=False))
        return 0
    driver.prepare()
    if args.command == "kill-worker":
        if args.gpu is None:
            raise ConfigError("kill-worker requires --gpu N")
        driver.kill_worker(args.gpu)
        args.gpu = None
    elif args.gpu is not None:
        raise ConfigError("--gpu belongs to the kill-worker subcommand")
    driver.run()
    print(json.dumps(driver.report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
