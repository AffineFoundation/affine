"""Persistent production-journal liquid loop.

AV owns admission, pool evidence, artifact verification and publication. Pods
receive only coordinator-delivered files and run the existing production
runner. The separate hourly production writer remains the sole weight writer.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shlex
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

from .. import layout
from ..canonical import canonical_json, sha256_hex
from ..controller import Controller, HeadPublish
from ..errors import ConfigError, ContractError, InfraError
from ..irt import draw_from_snapshot
from ..params import Params
from ..queue import cleanup_drops, restore_valid, select_round, squat_trim, waiting
from ..replicate import Contract
from ..types import Entry, FrozenBatch, HeadManifest, LoRAArtifact, Registration, TrainReport
from .artifacts import CandidatePublisher
from .coordinator import FileTransport, MESSAGE_SCHEMA
from .decide import DecisionSettings
from .netpool import HeadPoolPaths
from .netpool import NetworkKingPool
from .kingbox import BOX_RUNNER
from .net import TRAIN_CAPACITY_REASON, liquid_schedule_seed
from .orchestrator import CliProvider, _signer_from_env
from .pooled import (PoolIdentity, PoolSample, PoolSnapshot, covered_tasks, eligible_rows,
                     pooled_score_tasks, read_snapshot, sampling_params_digest)
from .schema import Job, ResultRecord, VGpuLayout
from .smoke import SshChannel
from ..anchors import gate_draw, gate_outcomes
from ..judging import pass_rates

LIQUID_PHASE = "LIQUID NETWORK RUNNING"
POD_TEMPLATE = "bb50bd64-e363-4adc-8111-1d44c8e36807"


def irt_document(sampler: Any) -> dict[str, Any]:
    """Use the production sampler's canonical public table, never its internals."""
    document = sampler.public_snapshot()
    return dict(document)


def draw_document(snapshot: Mapping[str, Any], seed: str, params: Params, *, start: int = 0, stop: int = 0) -> dict[str, Any]:
    from .runner import draw_for_job
    draw = draw_from_snapshot(snapshot, seed, stop or params.n_tasks)
    if stop:
        draw = dataclasses.replace(draw, task_ids=draw.task_ids[start:stop],
                                   weights=draw.weights[start:stop])
    return draw.to_dict()


def liquid_contract(state: Any, params: Params, manifest: HeadManifest | None = None) -> dict[str, Any]:
    return {"params": params.to_dict(), "head": (manifest or state.manifests[state.head.version_id]).to_dict()}


def liquid_job(seat: Mapping[str, Any], contract: Mapping[str, Any], snapshot: Mapping[str, Any],
               schedule: Sequence[str], *, vllm_version: str, pod_id: str = "",
               batch_path: str = "batch.json", task_start: int = 0, task_stop: int = 0,
               king_pool_target: int = 8, training_gpus: int = 1,
               vgpu: VGpuLayout | None = None, execution_role: str = "gate",
               king_mode: str = "pooled", king_task_ids: Sequence[str] = (),
               king_bank_path: str = "", king_pool_min_pods: int = 2) -> Job:
    return Job(dict(contract), seat["seat_id"], seat["hotkey"], seat["uid"], seat["registration_block"],
               seat["batch_sha256"], batch_path, seat["round_seed"], seat["block_hash"],
               irt_snapshot=None, irt_snapshot_path="irt-snapshot.json",
               decision=DecisionSettings(preset="pooled"), king_mode=king_mode, serve_mode="merged",
               task_schedule=tuple(schedule), task_start=task_start, task_stop=task_stop,
               schedule_salt_mode="secret", vllm_version=vllm_version, pod_id=pod_id,
               king_pool_target=king_pool_target, training_gpus=training_gpus,
               king_bank_path=king_bank_path, king_pool_min_pods=king_pool_min_pods,
               vgpu=vgpu or VGpuLayout(), execution_role=execution_role,
               king_task_ids=tuple(king_task_ids))


def parse_ssh_target(text: str) -> tuple[str, str]:
    """Parse one explicit ssh(1) command; no implicit hosts or arbitrary scripts."""
    parts = shlex.split(text)
    if len(parts) < 2 or parts[0] != "ssh":
        raise ConfigError("dry-fleet node lines must be ssh commands")
    options_with_values = {"-i", "-p", "-l", "-F", "-o", "-J", "-b", "-c", "-m"}
    index = 1
    target = None
    while index < len(parts):
        part = parts[index]
        if part in options_with_values:
            if index + 1 >= len(parts):
                raise ConfigError("dry-fleet SSH option is missing its value")
            index += 2
            continue
        if part.startswith("-") and "=" not in part:
            index += 1
            continue
        if part.startswith("-"):
            raise ConfigError("dry-fleet SSH options must use separate option/value arguments")
        if target is not None:
            raise ConfigError("dry-fleet SSH targets cannot include a remote command")
        target = part
        index += 1
    if target is not None:
        return text, target
    raise ConfigError("dry-fleet node has no SSH target")


def load_dry_nodes(path: str | Path) -> list[dict[str, str]]:
    """Explicit ``pod_id<TAB>ssh ...`` rows; blank lines and # comments allowed."""
    nodes, seen = [], set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            pod_id, target = line.split("\t", 1)
            ssh, host = parse_ssh_target(target)
        except (ValueError, ConfigError) as exc:
            raise ConfigError(f"invalid dry-fleet node at line {line_number}") from exc
        if not pod_id or not pod_id.replace("-", "").replace("_", "").isalnum() or pod_id in seen:
            raise ConfigError("dry-fleet pod IDs must be unique safe labels")
        if any(part in {"-oBatchMode=no", "-oBatchMode=ask", "-oForwardAgent=yes"} for part in shlex.split(ssh)):
            raise ConfigError("dry-fleet SSH must use batch mode without agent forwarding")
        nodes.append({"pod_id": pod_id, "ssh": ssh, "host": host})
        seen.add(pod_id)
    if not nodes:
        raise ConfigError("dry-fleet requires at least one explicit SSH target")
    return nodes


def rental_ssh(rental: Mapping[str, Any], pod_id: str) -> tuple[str, str]:
    """Construct one explicit SSH command from the exact rental response."""
    from .orchestrator import _pod_host, _pod_id
    if _pod_id(rental) != pod_id:
        raise ConfigError("liquid rental endpoint belongs to another pod")
    nested = rental.get("ssh") if isinstance(rental.get("ssh"), Mapping) else {}
    port = rental.get("port", rental.get("ssh_port", nested.get("port", 22)))
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise InfraError("Lium rent response has an invalid SSH port")
    user = rental.get("user", rental.get("username", nested.get("user", "root")))
    if not isinstance(user, str) or not user.replace("_", "").replace("-", "").isalnum():
        raise InfraError("Lium rent response has an invalid SSH user")
    host = _pod_host({**nested, **rental})
    return f"ssh -p {port} {user}@{host}", host


class NodeBootstrap:
    """Whole-node setup with only operator-supplied code and dependency inputs."""

    def __init__(self, channel: SshChannel, *, pod_id: str, source: Path, freeze: Path,
                 reserve: Path, remote_root: str = "/var/lib/sn120/liquid",
                 code_root: str = "/var/lib/sn120/code", gpus: int = 8,
                 current_bank: Path | None = None):
        if gpus != 8:
            raise ConfigError("liquid production nodes are whole 8x B300 nodes")
        self.channel, self.pod_id, self.source, self.freeze, self.reserve = channel, pod_id, Path(source), Path(freeze), Path(reserve)
        self.root, self.code, self.gpus = remote_root, code_root, gpus
        self.current_bank = Path(current_bank) if current_bank is not None else None

    def copy_current_bank(self) -> bool:
        from .kingstream import copy_current_bank
        if self.current_bank is None:
            return False
        return copy_current_bank(self.channel, self.pod_id, self.current_bank,
                                 remote_root="/root/liq/kingbank")

    def run(self) -> list[str]:
        root, code = PurePosixPath(self.root), PurePosixPath(self.code)
        self.channel.remote(f"mkdir -p -- {shlex.quote(str(code))} {shlex.quote(str(root))}")
        with tempfile.TemporaryDirectory(prefix="sn120-liquid-code-") as temporary:
            archive = Path(temporary) / "code.tar"
            with tarfile.open(archive, "w") as output:
                output.add(self.source, arcname=".")
            self.channel.put_bytes(self.pod_id, str(code / "code.tar"), archive.read_bytes())
        self.channel.remote(f"tar -xf {shlex.quote(str(code / 'code.tar'))} -C {shlex.quote(str(code))}")
        self.channel.put_bytes(self.pod_id, str(code / "prod-freeze-requirements.txt"), self.freeze.read_bytes())
        reserve_archive = Path(tempfile.mkdtemp(prefix="sn120-liquid-reserve-")) / "reserve.tar"
        try:
            with tarfile.open(reserve_archive, "w") as output:
                output.add(self.reserve, arcname=".")
            self.channel.put_bytes(self.pod_id, str(root / "reserve.tar"), reserve_archive.read_bytes())
        finally:
            reserve_archive.unlink(missing_ok=True)
            reserve_archive.parent.rmdir()
        self.channel.remote(
            f"mkdir -p -- {shlex.quote(str(root / 'reserve'))}; "
            f"tar -xf {shlex.quote(str(root / 'reserve.tar'))} -C {shlex.quote(str(root / 'reserve'))}; "
            f"test -x {shlex.quote(str(code / 'venv/bin/python'))} || uv venv {shlex.quote(str(code / 'venv'))} --python 3.12; "
            f"uv pip install --python {shlex.quote(str(code / 'venv/bin/python'))} -r {shlex.quote(str(code / 'prod-freeze-requirements.txt'))}; "
            f"uv pip install --python {shlex.quote(str(code / 'venv/bin/python'))} torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130",
            timeout=7200,
        )
        self.channel.remote(
            f"cd {shlex.quote(str(code))} && PYTHONPATH=. {shlex.quote(str(code / 'venv/bin/python'))} "
            f"-m sn120_v2.liquid.bootstrap prefetch --contract {shlex.quote(str(root / 'shared/mining.json'))} "
            f"--shared {shlex.quote(str(root / 'shared'))} --prewarm", timeout=7200)
        return [self.worker(gpu) for gpu in range(self.gpus)]

    def installed(self) -> bool:
        """Whether the remote code and venv were already prepared."""
        probe = f"test -x {shlex.quote(str(PurePosixPath(self.code) / 'venv/bin/python'))} && test -f {shlex.quote(str(PurePosixPath(self.root) / 'shared/mining.json'))}"
        return bool(self.channel.remote(probe).strip() == "")

    def ensure(self, *, bootstrap: bool = True) -> list[str]:
        self.copy_current_bank()
        if bootstrap or not self.installed():
            return self.run()
        return [self.worker(gpu) for gpu in range(self.gpus)]

    def worker(self, gpu: int, *, king_box_port: int | None = None,
               generator_root: str = "/root/gen") -> str:
        if king_box_port is not None and not 1 <= king_box_port <= 65535:
            raise ConfigError("king-box launch needs a valid separate port")
        root, code = PurePosixPath(self.root), PurePosixPath(self.code)
        worker = f"{self.pod_id}:{gpu}"
        work, pid, log = root / worker, root / worker / "worker.pid", root / worker / "worker.log"
        guard = f"if test -s {shlex.quote(str(pid))} && kill -0 $(cat {shlex.quote(str(pid))}) 2>/dev/null; then exit 0; fi; "
        clear_gpu = (f"pids=$(nvidia-smi --id={gpu} --query-compute-apps=pid --format=csv,noheader); "
                     "for process in $pids; do case \"$process\" in (*[!0-9]*|'') ;; (*) kill -TERM -- \"$process\" ;; esac; done; sleep 2; "
                     "for process in $pids; do case \"$process\" in (*[!0-9]*|'') ;; (*) kill -KILL -- \"$process\" 2>/dev/null || : ;; esac; done; ")
        command = (
            f"mkdir -p -- {shlex.quote(str(work))}; cd {shlex.quote(str(code))}; " + guard + clear_gpu +
            f"SN120_RESERVE_DIR={shlex.quote(str(root / 'reserve'))} SN120_LIQUID_SHARED={shlex.quote(str(root / 'shared'))} "
            f"SN120_LIQUID_WORKER={shlex.quote(worker)} SN120_LIQUID_PHYSICAL_GPU={gpu} CUDA_VISIBLE_DEVICES={gpu} "
            + (f"SN120_GENERATOR_ROOT={shlex.quote(generator_root)} " if king_box_port is not None else "")
            + (f"SN120_KING_BOX_PORT={king_box_port} " if king_box_port is not None else "") +
            f"PYTHONPATH=. setsid sh -c 'printf \"%s\\n\" $$ > {shlex.quote(str(pid))}; "
            f"exec {shlex.quote(str(code / 'venv/bin/python'))} -m sn120_v2.liquid.worker --root {shlex.quote(str(root))} "
            f"--worker {shlex.quote(worker)} --poll-s 30 --heartbeat-s 30' </dev/null >>{shlex.quote(str(log))} 2>&1 &")
        self.channel.remote(command)
        return str(pid)

    def capacity_worker(self, gpu: int = 0, peer: int = 1) -> str:
        """Launch a quiescent whole-node retry; no ordinary seat shares its cards."""
        if gpu == peer or not 0 <= gpu < self.gpus or not 0 <= peer < self.gpus:
            raise ConfigError("multi-GPU retry needs two distinct physical GPUs")
        root, code = PurePosixPath(self.root), PurePosixPath(self.code)
        worker = f"{self.pod_id}:{gpu}"
        work = root / "capacity" / str(gpu)
        pid, log = work / "worker.pid", work / "worker.log"
        # Only these exact ordinary worker PIDs are stopped. The coordinator
        # has already established that no active seat belongs to this node.
        stop = "; ".join(
            f"if test -s {shlex.quote(str(root / f'{self.pod_id}:{index}' / 'worker.pid'))}; then "
            f"kill -TERM -- $(cat {shlex.quote(str(root / f'{self.pod_id}:{index}' / 'worker.pid'))}) 2>/dev/null || :; fi"
            for index in range(self.gpus))
        guard = f"if test -s {shlex.quote(str(pid))} && kill -0 $(cat {shlex.quote(str(pid))}) 2>/dev/null; then exit 0; fi; "
        clear = (f"pids=$(nvidia-smi --id={gpu},{peer} --query-compute-apps=pid --format=csv,noheader); "
                 "for process in $pids; do case \"$process\" in (*[!0-9]*|'') ;; (*) kill -TERM -- \"$process\" ;; esac; done; sleep 2; "
                 "for process in $pids; do case \"$process\" in (*[!0-9]*|'') ;; (*) kill -KILL -- \"$process\" 2>/dev/null || : ;; esac; done; ")
        command = (
            f"mkdir -p -- {shlex.quote(str(work))}; cd {shlex.quote(str(code))}; " + guard + stop + "; " + clear +
            f"SN120_RESERVE_DIR={shlex.quote(str(root / 'reserve'))} SN120_LIQUID_SHARED={shlex.quote(str(root / 'shared'))} "
            f"SN120_LIQUID_WORKER={shlex.quote(worker)} SN120_LIQUID_PHYSICAL_GPU={gpu} "
            f"SN120_LIQUID_TRAINING_GPUS={gpu},{peer} CUDA_VISIBLE_DEVICES={gpu},{peer} "
            f"PYTHONPATH=. setsid sh -c 'printf \"%s\\n\" $$ > {shlex.quote(str(pid))}; "
            f"exec {shlex.quote(str(code / 'venv/bin/python'))} -m sn120_v2.liquid.worker --root {shlex.quote(str(root))} "
            f"--worker {shlex.quote(worker)} --poll-s 30 --heartbeat-s 30' </dev/null >>{shlex.quote(str(log))} 2>&1 &")
        self.channel.remote(command)
        return str(pid)


class JournalWorkers:
    """SSH file transport bound directly to canonical journal seat state."""

    def __init__(self, network: Any, stack: Any, *, workers: Sequence[str],
                 channels: Mapping[str, SshChannel], remote_root: str = "/var/lib/sn120/liquid", lease_ttl_s: int = 3600,
                 vllm_version: str = "", clock: Callable[[], float] = time.time,
                 box_enabled: bool = False, box_workers: Sequence[str] = (),
                 box_qualification: Mapping[str, float] | None = None,
                 scorer_active: Callable[[], bool] = lambda: False,
                 king_bank_dir: Path | None = None):
        if lease_ttl_s < 600:
            raise ConfigError("liquid network worker lease TTL must be at least 600 seconds")
        box_workers = tuple(box_workers)
        if box_enabled:
            if (not box_workers or not set(box_workers) <= set(workers)
                    or len({worker.rsplit(":", 1)[0] for worker in box_workers}) != 1):
                raise ConfigError("king-box workers must name one explicit physical pod")
            if (not isinstance(box_qualification, Mapping)
                    or box_qualification.get("rollouts_per_s", 0) < 3.15
                    or box_qualification.get("scorer_wall_s", 13501) > 13500
                    or box_qualification.get("independent_coverage") != 1):
                raise ConfigError("challenger-only mode needs qualified throughput, scorer wall time and independent coverage")
        elif box_workers or box_qualification is not None:
            raise ConfigError("king-box workers and measurements require explicit opt-in")
        self.network, self.stack, self.clock = network, stack, clock
        self.workers, self.channels = tuple(workers), dict(channels)
        self.transport = FileTransport(None, remote_root=remote_root, acknowledge=True)
        self.lease_ttl_s, self.vllm_version = lease_ttl_s, vllm_version
        self.box_enabled = box_enabled
        self.box_workers, self.scorer_active = box_workers, scorer_active
        self.king_bank_dir = Path(king_bank_dir) if king_bank_dir is not None else None
        self.delivered: dict[str, str] = {}
        self.pool_sequences: dict[str, int] = {}
        self.capacity_workers: set[str] = set()
        self.king_leases: dict[str, dict[str, Any]] = {}
        self._load_king_leases()
        self.audit_keys = self._load_audit_keys()
        self._load_dispatch_cache()
        self._seed_published_pools()

    def _load_king_leases(self) -> None:
        for path in (self.network.directory / "king-leases").glob("*.json"):
            self.king_leases[path.stem] = json.loads(path.read_bytes())

    def _remember_king_lease(self, lease_id: str, document: Mapping[str, Any]) -> None:
        path = self.network.directory / "king-leases" / f"{lease_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(canonical_json(document) + b"\n")
        os.replace(temporary, path)
        self.king_leases[lease_id] = dict(document)

    def _box_period(self) -> int:
        # The scorer-active callback owns DONE/failed markers. This UTC period
        # is solely a crown-switch boundary, not a claim deadline.
        return int(self.clock()) // 14400 * 14400

    def _box_seat(self) -> dict[str, Any]:
        state = self.network.state
        king = state.kings[-1] if state.kings else None
        return {"seat_id": BOX_RUNNER, "uid": king.uid if king is not None else 0,
                "hotkey": king.hotkey if king is not None else "king-box",
                "registration_block": 0, "batch_sha256": sha256_hex(b""),
                "block_hash": "0" * 64, "round_seed": liquid_schedule_seed(
                    state.head.version_id, self.network.salt())}

    def _dispatch_box(self, worker: str) -> bool:
        if worker not in self.box_workers:
            return False
        state = self.network.state
        now = self.clock()
        self.network._refresh_pool()
        for row in self.king_leases.values():
            if not row.get("done") and row["lease"]["head"] != state.head.version_id:
                self._expire_king(row["lease"]["lease_id"])
        current = next((row for row in self.king_leases.values()
                        if row["worker_id"] == worker and not row.get("done")), None)
        if current is not None:
            # Expiry is a liveness probe, not a sampling limit. Live workers
            # renew it; a replacement resumes only missing durable samples.
            return False
        path = self.network.directory / "king-box-period.json"
        try:
            previous = json.loads(path.read_bytes()) if path.exists() else {}
        except (OSError, ValueError):
            previous = {}  # recover an interrupted marker; head fencing remains authoritative
        period = self._box_period()
        if (previous and (previous.get("head") != state.head.version_id
                          and previous.get("period") == period)):
            return False  # a new crown starts at the next scorer boundary
        if previous != {"head": state.head.version_id, "period": period}:
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(canonical_json({"head": state.head.version_id, "period": period}) + b"\n")
            os.replace(temporary, path)
        sequence = sum(row["worker_id"] == worker for row in self.king_leases.values()) + 1
        lease_id = f"box-{worker}-{period}-{sequence}"
        lease = {"lease_id": lease_id, "worker_id": worker, "seat": BOX_RUNNER,
                 "role": "king", "batch_sha256": sha256_hex(b""),
                 "head": state.head.version_id, "status": "leased", "expires_at": self._expiry()}
        seat = self._box_seat()
        schedule = self.network.schedule(draw_from_snapshot(
            self.snapshot, seat["round_seed"], state.params.n_tasks).task_ids)
        index = self.box_workers.index(worker)
        assigned = schedule[index::len(self.box_workers)]
        if not assigned:
            raise ConfigError("king-box worker has no shared task positions")
        job = liquid_job(seat, self.contract, self.snapshot, schedule,
                         vllm_version=self.vllm_version,
                         pod_id=worker.rsplit(":", 1)[0], king_pool_target=self.network.king_pool_target,
                         execution_role="king", king_mode="box", king_task_ids=assigned,
                         vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))
        job = dataclasses.replace(job, runner_id=BOX_RUNNER, king_task_ids=assigned,
                                  king_sample_start=self._allocate_king_samples(
                                      king_samples_per_task=job.king_samples_per_task,
                                      king_max_depth=job.king_max_depth),
                                  king_execution_lease_s=self.lease_ttl_s,
                                  vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))
        batch = self.network.directory / "worker-inputs" / lease_id / "batch.json"
        batch.parent.mkdir(parents=True, exist_ok=True)
        batch.write_bytes(b"")  # schema placeholder; no miner batch is read
        snapshot = batch.with_name("irt-snapshot.json")
        snapshot.write_bytes(canonical_json(self.snapshot) + b"\n")
        job = dataclasses.replace(job, batch_path=str(batch), irt_snapshot_path=str(snapshot))
        self._remember_lease(lease, job)
        self._remember_king_lease(lease_id, {"lease": lease, "worker_id": worker,
                                            "expires_at": now + self.lease_ttl_s, "done": False})
        self.transport_for(worker).send_lease(lease, job)
        return True

    def _box_coverage_ready(self) -> bool:
        """Lead the observed challenger frontier on its exact gate schedule."""
        if not self.box_enabled or self.network.pool is None:
            return False
        rows = eligible_rows(self.network.pool.load()[0].rows, self.network.pool.identity)
        covered = covered_tasks(rows, target=self.network.king_pool_target, min_pods=2)
        active = [row for row in self.network.state.liquid_seats.values()
                  if row.get("status") in ("leased", "candidate", "confirming", "crowned")]
        observed = [row for row in self.network.state.liquid_seats.values()
                    if row.get("challenger_frontier", 0) > 0]
        if not observed:
            # Before the first observed result, qualify the entire initial gate
            # schedule. An idle network is not itself evidence of readiness.
            return bool(active) and all(task in covered for task in self.schedule[:2000])
        frontier = max(int(row["challenger_frontier"]) for row in observed)
        required = min(frontier + 1, 2000)
        for seat in observed:
            if any(task not in covered for task in self._gate_schedule(seat)[:required]):
                return False
        return required > 0  # at 2000 the complete bounded gate prefix is sufficient

    def _gate_schedule(self, seat: Mapping[str, Any]) -> tuple[str, ...]:
        draw = draw_from_snapshot(self.snapshot, seat["round_seed"], int(seat.get("task_stop", 2000)))
        return self.network.schedule(draw.task_ids[int(seat.get("task_start", 0)):int(seat.get("task_stop", 2000))])


    def _dispatch_king(self, worker: str) -> bool:
        if worker in self.box_workers or self.box_enabled:
            return False  # qualified central mode never falls back to a local king
        state = self.network.state
        active_seats = [seat for seat in state.liquid_seats.values()
                        if seat["status"] in ("queued", "leased") and seat["head_version_id"] == state.head.version_id]
        now = self.clock()
        # Expire abandoned streams before seat eligibility gates a retry. The
        # old runner's later publications/completions remain invalid.
        for row in self.king_leases.values():
            if (not row.get("done") and (now >= row["expires_at"]
                                         or row["lease"]["head"] != state.head.version_id)):
                self._expire_king(row["lease"]["lease_id"])
        if (not active_seats or self.network.pool is None or state.liquid_confirmation is not None
                or any(not row.get("done") and row["lease"]["lease_id"].startswith("king-")
                       for row in self.king_leases.values())
                or any(seat["status"] == "candidate" for seat in state.liquid_seats.values())
                or not any(seat["status"] == "leased" for seat in active_seats)
                or any(seat.get("worker_id") == worker and seat["status"] in ("leased", "candidate", "confirming")
                       for seat in state.liquid_seats.values())
                or any(seat.get("trainer_worker_id", seat.get("worker_id")) == worker
                       and seat["status"] in ("candidate", "confirming")
                       for seat in state.liquid_seats.values())):
            return False
        covered = covered_tasks(eligible_rows(self.network.pool.load()[0].rows, self.network.pool.identity),
                                target=self.network.king_pool_target, min_pods=2)
        tasks = list(self.schedule)
        assigned = tuple(task for task in tasks if task not in covered)
        if not assigned:
            return False
        # One whole-GPU king lease covers the whole currently uncovered prefix.
        # Never create synthetic results or bypass the two-pod rule.
        if any(not row.get("done") and worker == row["worker_id"] for row in self.king_leases.values()):
            return False
        active = active_seats[0]
        self.network.prepare_batch(active["seat_id"])
        sequence = sum(worker == row["worker_id"] for row in self.king_leases.values()) + 1
        lease_id = f"king-{worker}-{sequence}"
        lease = {"lease_id": lease_id, "worker_id": worker, "seat": "", "role": "king",
                 "batch_sha256": active_seats[0]["batch_sha256"], "head": state.head.version_id,
                 "status": "leased", "expires_at": self._expiry()}
        job = liquid_job(active_seats[0], self.contract, self.snapshot, self.schedule,
                         vllm_version=self.vllm_version, pod_id=worker.rsplit(":", 1)[0],
                         king_pool_target=self.network.king_pool_target)
        job = dataclasses.replace(job, runner_id=lease_id, execution_role="king", king_task_ids=assigned,
                                  king_mode="own", king_sample_start=self._allocate_king_samples(
                                      king_samples_per_task=job.king_samples_per_task),
                                  king_execution_lease_s=self.lease_ttl_s,
                                  vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))
        batch = self.network.directory / "worker-inputs" / lease_id / "batch.json"
        batch.parent.mkdir(parents=True, exist_ok=True)
        batch.write_bytes(self.stack.store.get(active_seats[0]["batch_uri"]))
        snapshot = batch.with_name("irt-snapshot.json")
        snapshot.write_bytes(canonical_json(self.snapshot) + b"\n")
        job = dataclasses.replace(job, batch_path=str(batch), irt_snapshot_path=str(snapshot),
                                  king_pool_path=str(self.network.pool.paths.snapshot),
                                  king_pool_sha256=sha256_hex(self.network.pool.paths.snapshot.read_bytes()))
        # Durable dispatch identity precedes remote delivery, as for miner
        # leases. A restart cannot hand the same king stream a second runner.
        self._remember_lease(lease, job)
        self._remember_king_lease(lease_id, {"lease": lease, "worker_id": worker,
                                            "expires_at": now + self.lease_ttl_s, "done": False})
        self.transport_for(worker).send_lease(lease, job)
        return True

    def _expire_king(self, lease_id: str) -> bool:
        row = self.king_leases.get(lease_id)
        if row is None or row.get("done"):
            return False
        row["done"] = True
        self._remember_king_lease(lease_id, row)
        return True

    def _heartbeat_king(self, worker: str, lease_id: str) -> bool:
        row = self.king_leases.get(lease_id)
        if (row is None or row["worker_id"] != worker or row.get("done")
                or row["lease"]["head"] != self.network.state.head.version_id
                or self.clock() >= row["expires_at"]):
            return False
        # The normal 30-second worker heartbeat renews an actively producing
        # stream. A dead worker still expires and receives a new runner identity.
        row["expires_at"] = self.clock() + self.lease_ttl_s
        row["lease"]["expires_at"] = self._expiry()
        self._remember_king_lease(lease_id, row)
        return True

    def _ack_king(self, worker: str, lease_id: str) -> bool:
        row = self.king_leases.get(lease_id)
        if row is None or row["worker_id"] != worker:
            return False
        job = self._job(lease_id)
        rows = eligible_rows(self.network.pool.load()[0].rows, self.network.pool.identity)
        if job.king_mode == "box":
            required = job.king_max_depth
            assigned = job.king_task_ids
        else:
            required = job.king_samples_per_task
            assigned = job.king_task_ids
        expected = set(range(job.king_sample_start, job.king_sample_start + required))
        if any({row.sample_idx for row in rows if row.task_id == task and row.runner_id == job.runner_id
                and row.pod_id == job.pod_id} != expected for task in assigned):
            return False  # completion cannot abandon the missing coverage
        if row.get("done"):
            return False
        row["done"] = True
        self._remember_king_lease(lease_id, row)
        return True

    def _load_audit_keys(self) -> dict[str, str]:
        path = self.network.directory / "audit-attempts.json"
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or any(not isinstance(key, str) or not isinstance(value, str)
                                           for key, value in raw.items()):
            raise ConfigError("liquid audit attempt cache is invalid")
        return raw

    def _remember_audit_key(self, lease_id: str, key: str) -> None:
        self.audit_keys[lease_id] = key
        path = self.network.directory / "audit-attempts.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(canonical_json(self.audit_keys) + b"\n")
        os.replace(temporary, path)

    def _seed_published_pools(self) -> None:
        """Bind each active lease to its last delivered immutable snapshot."""
        for lease_id, sequence_count in self.pool_sequences.items():
            directory = self.network.directory / "lease-pools" / lease_id
            sequence = sequence_count - 1
            if sequence < 0:
                continue
            path = directory / f"{sequence}.json"
            if not path.is_file():
                raise ConfigError("liquid delivered pool sequence has a missing snapshot")
            snapshot = PoolSnapshot.from_dict(json.loads(path.read_bytes()))
            if snapshot.head_hash != self.network.state.head.version_id:
                continue
            paths = HeadPoolPaths.under(self.network.pool_root, snapshot.head_hash)
            raw = canonical_json(snapshot.to_dict())
            temporary = paths.snapshot.with_suffix(".tmp")
            temporary.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_bytes(raw)
            os.replace(temporary, paths.snapshot)
            paths.snapshot.with_suffix(paths.snapshot.suffix + ".sha256").write_text(sha256_hex(raw) + "\n", encoding="ascii")

    def _load_dispatch_cache(self) -> None:
        for path in (self.network.directory / "dispatched-leases").glob("*.json"):
            self.delivered[path.stem] = path.read_text(encoding="utf-8").strip()
        for directory in (self.network.directory / "lease-pools").glob("*"):
            if directory.is_dir():
                self.pool_sequences[directory.name] = len(list(directory.glob("*.json")))

    def transport_for(self, worker: str) -> FileTransport:
        pod_id = worker.rsplit(":", 1)[0]
        if pod_id not in self.channels:
            raise ConfigError("worker is absent from the explicit liquid node registry")
        return FileTransport(self.channels[pod_id], remote_root=self.transport.root.as_posix(), acknowledge=True)

    def _job(self, lease_id: str) -> Job:
        """Return the immutable job delivered for this exact active lease."""
        document = self.delivered.get(lease_id)
        if document is None:
            raise ConfigError("liquid result has no durably dispatched job")
        return Job.from_dict(json.loads(document)["job"])

    def _current_bank_path(self) -> Path | None:
        from .kingstream import head_bank_name
        if self.king_bank_dir is None:
            return None
        path = self.king_bank_dir / head_bank_name(self.network.state.head.version_id)
        return path if path.is_file() else None

    def _pod_bank_path(self) -> Path:
        from .kingstream import head_bank_name
        return Path("/root/liq/kingbank") / head_bank_name(self.network.state.head.version_id)

    def distribute_current_bank(self) -> bool:
        """Copy the current bank through the configured node bootstrap factory."""
        if self.king_bank_dir is None or not hasattr(self, "bootstrap"):
            return False
        source = self._current_bank_path()
        if source is None:
            return False
        for pod_id, channel in self.channels.items():
            bootstrapper = self.bootstrap(pod_id, channel)
            bootstrapper.current_bank = source
            bootstrapper.copy_current_bank()
        return True

    def _make_job(self, lease: Mapping[str, Any], seat: Mapping[str, Any], *, pod_id: str) -> Job:
        king_mode = "kingbox" if self._current_bank_path() is not None else "box" if self._box_coverage_ready() else "pooled"
        start = self._allocate_king_samples(king_samples_per_task=8)
        draw = draw_from_snapshot(self.snapshot, str(seat["round_seed"]), int(lease["task_stop"]))
        task_ids = draw.task_ids[int(lease["task_start"]):int(lease["task_stop"])]
        job = liquid_job(seat, self.contract, self.snapshot,
                         self.network.schedule(task_ids), vllm_version=self.vllm_version,
                         pod_id=pod_id, task_start=lease["task_start"], task_stop=lease["task_stop"],
                         king_pool_target=self.network.king_pool_target,
                         training_gpus=int(seat.get("training_gpus", 1)),
                         vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)),
                         execution_role="challenger", king_mode=king_mode,
                         king_bank_path=str(self._pod_bank_path()) if king_mode == "kingbox" else "",
                         king_pool_min_pods=1 if king_mode == "kingbox" else 2)
        return dataclasses.replace(job, king_sample_start=start)

    def _allocate_king_samples(self, *, king_samples_per_task: int, king_max_depth: int = 32) -> int:
        """Reserve a fresh full-depth range from durable dispatched jobs."""
        depth = max(king_samples_per_task, king_max_depth)
        used = set()
        for document in self.delivered.values():
            job = Job.from_dict(json.loads(document)["job"])
            if job.execution_role not in ("king", "challenger"):
                continue
            reserved = job.king_max_depth if job.execution_role == "king" and job.king_mode == "box" else job.king_samples_per_task
            used.update(range(job.king_sample_start, job.king_sample_start + reserved))
        candidate = 0
        while any(index in used for index in range(candidate, candidate + depth)):
            candidate += 1
        return candidate

    @property
    def contract(self) -> dict[str, Any]:
        return liquid_contract(self.network.state, self.network.state.params)

    @property
    def snapshot(self) -> dict[str, Any]:
        return irt_document(self.stack.sampler)

    @property
    def schedule(self) -> tuple[str, ...]:
        draw = draw_from_snapshot(self.snapshot, self.network.state.head.version_id,
                                  self.network.state.params.n_tasks)
        return self.network.schedule(draw.task_ids)

    def _lease_record(self, worker: str, lease: Mapping[str, Any], job: Job) -> dict[str, Any]:
        return {"schema": MESSAGE_SCHEMA, "kind": "lease", "lease": dict(lease), "job": job.to_dict(), "cancelled": False}

    def prepare_capacity(self, worker: str) -> bool:
        """Quiesce an idle node and launch its explicit two-GPU worker."""
        if not hasattr(self, "bootstrap") or worker.rsplit(":", 1)[1] != "0":
            return False
        pod_id = worker.rsplit(":", 1)[0]
        if any(row.get("worker_id", "").rsplit(":", 1)[0] == pod_id
               for row in self.network.state.liquid_seats.values() if row["status"] in ("leased", "candidate", "confirming")):
            return False
        self.bootstrap(pod_id, self.channels[pod_id]).capacity_worker()
        self.capacity_workers.add(pod_id)
        return True

    def dispatch(self, worker: str) -> bool:
        if worker in self.box_workers:
            return self._dispatch_box(worker)
        now = self.clock()
        for row in self.king_leases.values():
            if (not row.get("done") and (now >= row["expires_at"]
                                         or row["lease"]["head"] != self.network.state.head.version_id)):
                self._expire_king(row["lease"]["lease_id"])
        state = self.network.state
        capacity = next((row for row in state.liquid_seats.values()
                         if row["status"] == "queued" and row.get("training_gpus", 1) > 1), None)
        if capacity is not None:
            # Starting a process is not dispatching a lease. Only the worker
            # launched with the second physical card may lease this seat.
            if worker.rsplit(":", 1)[0] not in self.capacity_workers and not self.prepare_capacity(worker):
                return False
        if self._dispatch_king(worker):
            return True
        candidate = state.liquid_confirmation is None and any(row["status"] == "candidate" for row in state.liquid_seats.values())
        if any(row["status"] in ("leased", "confirming") and row.get("worker_id") == worker
               for row in state.liquid_seats.values()):
            return False
        if candidate and worker.rsplit(":", 1)[0] in {
                row.get("trainer_worker_id", row.get("worker_id", "")).rsplit(":", 1)[0] for row in state.liquid_seats.values()
                if row["status"] == "candidate"}:
            return False  # no exception for an ordinary one-node dry-fleet queue
        lease = self.network.lease_next(worker, expected_duration_s=self.lease_ttl_s)
        if lease is None:
            return False
        confirmation = lease["role"] == "confirmation"
        seat = state.liquid_seats[lease["seat_id"]]
        lease_id = str(lease["confirmation_id"] if confirmation else lease["lease_id"])
        pod_id = worker.rsplit(":", 1)[0]
        record = {"lease_id": lease_id, "worker_id": worker, "seat": lease["seat_id"],
                  "batch_sha256": seat["batch_sha256"], "head": seat["head_version_id"],
                  "status": "leased", "expires_at": self._expiry()}
        cached = self.delivered.get(lease_id)
        if cached is not None:
            cached_record = json.loads(cached)
            if cached_record["lease"] != record:
                raise ConfigError("liquid lease delivery record changed across restart")
            self.transport_for(worker).send_lease(record, Job.from_dict(cached_record["job"]))
            return True
        self.network.prepare_batch(seat["seat_id"])
        raw = self.stack.store.get(seat["batch_uri"])
        if sha256_hex(raw) != seat["batch_sha256"]:
            raise InfraError("admitted liquid frozen batch does not match its journal digest")
        job = self._make_job(lease, seat, pod_id=pod_id)
        inputs = self.network.directory / "worker-inputs" / lease_id
        inputs.mkdir(parents=True, exist_ok=True)
        batch = inputs / "batch.json"
        batch.write_bytes(raw)
        snapshot = inputs / "irt-snapshot.json"
        snapshot.write_bytes(canonical_json(self.snapshot) + b"\n")
        job = dataclasses.replace(job, batch_path=str(batch), irt_snapshot_path=str(snapshot))
        if confirmation:
            prepared = self.network.artifacts.load(seat["seat_id"])
            if prepared is None:
                raise ConfigError("liquid confirmation lost its verified candidate")
            manifest = prepared.manifest
            channel = self.channels[worker.rsplit(":", 1)[0]]
            contract = liquid_contract(state, state.params, prepared.manifest)
            for group, prefix, files in (("base", f"{prepared.fold.prefix}/base", prepared.fold.base_files),
                                          ("master", f"{prepared.fold.prefix}/master", prepared.fold.master_files)):
                for name, digest in sorted(files.items()):
                    content = self.stack.store.get(f"{prefix}/{name}")
                    if sha256_hex(content) != digest:
                        raise InfraError(f"private confirmation head does not match its verified manifest: {group}/{name}")
                    channel.put_bytes(worker.rsplit(":", 1)[0], str(self.transport.root / "staged-heads" / prepared.stacked_manifest.head.version_id / group / name), content)
            for name, digest in sorted(prepared.artifact.files.items()):
                content = self.stack.store.get(f"{prepared.artifact.prefix}/{name}")
                if sha256_hex(content) != digest:
                    raise InfraError("private confirmation LoRA does not match its verified manifest")
                channel.put_bytes(worker.rsplit(":", 1)[0], str(self.transport.root / "staged-heads" / prepared.stacked_manifest.head.version_id / "loras" / name), content)
            staged = str(self.transport.root / "staged-heads" / prepared.stacked_manifest.head.version_id)
            job = dataclasses.replace(job, contract=contract, worker_affinity=worker,
                                      evidence_contract=liquid_contract(state, state.params),
                                      confirmation_z_bar=0.5, head_links_path=staged)
        self.transport_for(worker).send_lease(record, job)
        self._remember_lease(record, job)
        self.pool_sequences.pop(lease_id, None)
        return True

    def _remember_lease(self, lease: Mapping[str, Any], job: Job) -> None:
        path = self.network.directory / "dispatched-leases" / f"{lease['lease_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        document = canonical_json(self._lease_record(str(lease["worker_id"]), lease, job))
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(document + b"\n")
        os.replace(temporary, path)
        self.delivered[str(lease["lease_id"])] = document.decode()

    def _expiry(self) -> str:
        import datetime
        return datetime.datetime.fromtimestamp(self.clock() + self.lease_ttl_s, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def poll(self) -> int:
        accepted = 0
        for worker in self.workers:
            transport = self.transport_for(worker)
            for message in transport.read(worker):
                kind = message.get("kind")
                handled = False
                if message.get("schema") != MESSAGE_SCHEMA or message.get("worker_id") != worker:
                    continue
                if kind == "heartbeat":
                    progress = message.get("progress", {})
                    if not isinstance(progress, Mapping):
                        continue
                    handled = self.network.heartbeat(worker, str(message.get("lease_id", "")),
                                                   progress=progress)
                if kind == "heartbeat" and str(message.get("lease_id", "")) in self.king_leases:
                    self._heartbeat_king(worker, str(message.get("lease_id", "")))
                if kind == "heartbeat" and message.get("progress", {}).get("completed") is True and self._ack_king(worker, str(message.get("lease_id", ""))):
                    accepted += 1
                    transport.acknowledge_message(worker, message)
                    continue
                if kind == "heartbeat":
                    handled = self.pool_exchange(worker, message)
                elif kind == "record":
                    if str(message.get("lease_id", "")) in self.king_leases:
                        # Measurement-only leases never emit a miner record.
                        # A forged record cannot acknowledge or settle a seat.
                        handled = False
                    else:
                        handled = self.receive(worker, message)
                if handled:
                    accepted += 1
                    transport.acknowledge_message(worker, message)
        return accepted

    def _active_lease(self, worker: str, lease_id: Any) -> Mapping[str, Any] | None:
        active = self.network.state.liquid_confirmation
        if active is not None and active["worker_id"] == worker and active["confirmation_id"] == lease_id:
            return active
        return next((row for row in self.network.state.liquid_seats.values()
                     if row.get("lease_id") == lease_id and row.get("worker_id") == worker
                     and row["status"] == "leased"), None)

    def pool_exchange(self, worker: str, message: Mapping[str, Any]) -> bool:
        lease_id, sequence = message.get("lease_id"), message.get("sequence")
        seat = self._active_lease(worker, lease_id)
        king = self.king_leases.get(str(lease_id))
        if king is not None:
            if (king["worker_id"] != worker or king.get("done")
                    or king["lease"]["head"] != self.network.state.head.version_id):
                return False
            job = self._job(str(lease_id))
            if job.execution_role != "king" or not job.king_task_ids or job.king_mode not in ("own", "box"):
                return False
            if job.king_mode == "box" and self.clock() >= king["expires_at"]:
                return False
            seat = {"seat_id": job.runner_id}
            runner_id = job.runner_id
        else:
            runner_id = seat["seat_id"] if seat is not None else ""
            job = self._job(str(lease_id)) if seat is not None else None
        if (seat is None or type(sequence) is not int or sequence < 0
                or sequence != self.pool_sequences.get(lease_id, 0) or not isinstance(message.get("rows"), list)):
            return False
        if self.network.pool is None:
            self.network._refresh_pool()
        pool = self.network.pool
        if pool is None:
            return False
        pod_id = worker.rsplit(":", 1)[0]
        rows = tuple(PoolSample.from_dict(row) for row in message["rows"])
        allocated = (job.king_max_depth if job.execution_role == "king" and job.king_mode == "box"
                     else job.king_samples_per_task)
        if any(row.pod_id != pod_id or (row.runner_id != runner_id and row.source == "local") or row.serve_mode != "merged"
               or not job.king_sample_start <= row.sample_idx < job.king_sample_start + allocated
               or (king is None and row.source != "local")
               or (king is not None and (row.source != "local" or row.task_id not in job.king_task_ids))
               for row in rows):
            return False
        if len({(row.task_id, row.sample_idx) for row in rows}) != len(rows):
            return False
        raw = pool.publish(rows, pod_id=pod_id, runner_id=runner_id)
        from .pooled import PoolSnapshot
        snapshot = PoolSnapshot.from_json(raw) if isinstance(raw, bytes) else raw
        raw = canonical_json(snapshot.to_dict())
        paths = HeadPoolPaths.under(self.network.pool_root, snapshot.head_hash)
        temporary = paths.snapshot.with_suffix(".tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_bytes(raw)
        os.replace(temporary, paths.snapshot)
        paths.snapshot.with_suffix(paths.snapshot.suffix + ".sha256").write_text(sha256_hex(raw) + "\n", encoding="ascii")
        raw += b"\n"
        lease_pool = self.network.directory / "lease-pools" / lease_id
        lease_pool.mkdir(parents=True, exist_ok=True)
        temporary = lease_pool / f"{sequence}.tmp"
        temporary.write_bytes(raw)
        os.replace(temporary, lease_pool / f"{sequence}.json")
        self.transport_for(worker).snapshot(worker, lease_id, snapshot, sha256_hex(raw), sequence=sequence)
        self.pool_sequences[lease_id] = sequence + 1
        return True

    def _expected(self, seat: Mapping[str, Any], job: Job, record: ResultRecord, lease_id: str) -> Job:
        if record.status == "infra" and record.reason == TRAIN_CAPACITY_REASON and not record.king_pool_sha256:
            return job
        pool_path = self.network.directory / "lease-pools" / lease_id / f"{self.pool_sequences.get(lease_id, 1) - 1}.json"
        if not pool_path.is_file() or sha256_hex(pool_path.read_bytes()) != record.king_pool_sha256:
            raise InfraError("liquid result does not name its own delivered pool snapshot")
        return dataclasses.replace(job, king_pool_path=str(pool_path), king_pool_sha256=record.king_pool_sha256,
                                   pod_id=seat["worker_id"].rsplit(":", 1)[0])

    def verify(self, job: Job, record: ResultRecord) -> float:
        """Recompute through production's exact record and trusted-pool checks."""
        self.network.audit.collect(record, job)
        return record.z

    def _verified_pool_rows(self, job: Job, record: ResultRecord, *, source: str) -> tuple[PoolSample, ...]:
        """Only the delivered, digest-pinned snapshot can seed a future king."""
        snapshot = read_snapshot(Path(job.king_pool_path), record.king_pool_sha256)
        identity = PoolIdentity(**record.king_pool_identity)
        rows = eligible_rows(snapshot.rows, identity)
        # Carry only this lease's own pod/runner measurements. A skipped king
        # has none: rows received from peers must not be attributed to it.
        # Own-run publication shards on AV persist across coordinator restart.
        return tuple(dataclasses.replace(row, source=source) for row in rows
                     if row.source == "local" and row.pod_id == job.pod_id
                     and row.runner_id == job.runner_id)

    def _audit_job(self, job: Job, lease_id: str) -> Job:
        """Distinguish auxiliary attempts without changing canonical seat identity."""
        runner_id = f"{job.runner_id}:{lease_id}"
        return dataclasses.replace(job, runner_id=runner_id, contract=dict(job.contract, runner_id=runner_id))

    def receive(self, worker: str, message: Mapping[str, Any]) -> bool:
        record = ResultRecord.from_dict(message.get("record"))
        lease_id = str(message["lease_id"])
        active = self.network.state.liquid_confirmation
        if active is not None:
            seat = next((row for row in self.network.state.liquid_seats.values()
                         if row["seat_id"] == active["seat_id"] and active["worker_id"] == worker
                         and active["confirmation_id"] == lease_id), None)
        else:
            seat = next((row for row in self.network.state.liquid_seats.values()
                         if row.get("lease_id") == lease_id and row.get("worker_id") == worker
                         and (row["status"] in ("leased", "loss", "infrastructure") or
                              (row["status"] == "candidate" and self.network.artifacts.pending(row["seat_id"])))), None)
        if seat is None:
            return False
        job = self._job(lease_id)
        expected = self._expected(seat, job, record, lease_id)
        from .orchestrator import seat_key
        expected = self._audit_job(expected, lease_id)
        record = dataclasses.replace(record, runner_id=expected.runner_id)
        audit = self.network.audit
        key = self.audit_keys.get(lease_id)
        if key is None:
            base = seat_key(expected)
            used = set(self.audit_keys.values()) | set(audit.state["jobs"])
            key = base
            attempt = 0
            while key in used:
                attempt += 1
                key = f"{base}:{attempt}"
            self._remember_audit_key(lease_id, key)
        if audit.state["jobs"].get(key, {}).get("record_sha256") == record.digest():
            return True
        audit.state["jobs"].setdefault(
            key, {"status": "running", "runner_id": expected.runner_id,
                  "pod_id": expected.pod_id, "infra_attempts": 0})
        audit.state["jobs"][key].update(status="running", runner_id=expected.runner_id,
                                       pod_id=expected.pod_id)
        audit.state["jobs"][key].setdefault("infra_attempts", 0)
        audit.collect(record, expected, attempt_key=key)
        z = record.z
        if active is not None:
            if record.status in ("infra", "no_decision", "invalid"):
                # Expiry/requeue, not an unverified loss or crown.
                return True
            passed = (record.status == "win" and record.n == 2000 and record.se > 0 and record.z > 0.5)
            king_samples = self._verified_pool_rows(expected, record, source="confirmation")
            self.network.resolve_confirmation(active["confirmation_id"], passed=passed, z=z, n=record.n,
                                              reason=record.reason, gate_z=self.network.state.liquid_seats[seat["seat_id"]]["outcome"]["z"],
                                              king_samples=king_samples)
            return True
        if record.status == "infra":
            return self.network.fail_seat(seat["seat_id"], lease_id=lease_id,
                                          reason=record.reason or "worker_infrastructure")
        if record.status == "invalid" or (record.status == "no_decision" and not record.stop_reason):
            return False
        if record.status not in ("win", "lost", "no_decision"):
            return False
        outcome = "candidate" if record.status == "win" else "loss"
        if outcome == "candidate":
            artifact = self.pull_artifact(seat, record)
            if record.lora_kept == "keep/lora":
                from .artifacts import collect_kept_lora
                collect_kept_lora(seat["seat_id"], record, self.network.directory / "loras", pull=self.pull_candidate)
            queue = self.network.state.queue[(seat["uid"], seat["registration_block"])]
            if self.network.artifacts.load(seat["seat_id"]) is None:
                self.network.artifacts.prepare(self.network.state, Entry(0, queue.reg, FrozenBatch(
                    seat["hotkey"], seat["batch_sha256"], layout.liquid_seat_batch(seat["seat_id"]),
                    seat["batch_format"], seat["n_prompts"], seat["n_rollouts"], {}, ())),
                    artifact, seat_id=seat["seat_id"], merged_weights_sha256=record.merged_weights_sha256,
                    at=self.network.at)
            self.release_candidate(seat)
        self.network.settle_gate(seat["seat_id"], lease_id=lease_id, outcome=outcome,
                                 n=record.n, z=z, se=record.se,
                                 reason="futility" if record.status == "no_decision" else record.reason,
                                 lora_hash=record.lora_hash, merged_weights_sha256=record.merged_weights_sha256,
                                 king_samples=self._verified_pool_rows(expected, record, source="crown"))
        return True

    def release_candidate(self, seat: Mapping[str, Any]) -> None:
        """Release pod weights only after AV has staged and folded their bytes."""
        worker = str(seat["worker_id"])
        directory = self.transport.root / worker / "work" / str(seat["lease_id"])
        # CandidatePublisher and collect_kept_lora have both verified their AV
        # copies before this command removes the original pod-side weights.
        script = (f"find {shlex.quote(str(directory / 'store'))} "
                  f"{shlex.quote(str(directory / 'keep/lora'))} -type f -delete")
        self.channels[worker.rsplit(":", 1)[0]].remote(script)
        marker = self.network.directory / "candidate-fetched" / str(seat["seat_id"])
        marker.parent.mkdir(parents=True, exist_ok=True)
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(str(seat["lease_id"]) + "\n", encoding="ascii")
        os.replace(temporary, marker)

    def pull_artifact(self, seat: Mapping[str, Any], record: ResultRecord) -> LoRAArtifact:
        artifact = LoRAArtifact.from_dict(record.lora_artifact)
        expected = layout.pending_lora_prefix("liquid", seat["seat_id"], 0)
        if (artifact.prefix != expected or artifact.head_version_id != seat["head_version_id"]
                or artifact.batch_sha256 != seat["batch_sha256"] or artifact.lora_hash != record.lora_hash
                or (record.train_report and artifact.report != TrainReport.from_dict(record.train_report))):
            raise InfraError("liquid candidate LoRA metadata does not match its admitted seat")
        # CandidatePublisher re-reads each byte over SSH and verifies the exact
        # name, length and SHA before its independent AV CPU fold.
        self._retained_lora_paths = getattr(self, "_retained_lora_paths", {})
        self._retained_lora_paths[seat["seat_id"]] = record.lora_kept == "keep/lora"
        return artifact

    def pull_candidate(self, seat_id: str, name: str) -> bytes:
        marker = self.network.directory / "candidate-fetched" / seat_id
        if marker.exists():
            raise InfraError("liquid candidate pod bytes were already released")
        seat = self.network.state.liquid_seats[seat_id]
        worker = seat["worker_id"]
        kept = getattr(self, "_retained_lora_paths", {}).get(seat_id, False)
        path = (self.transport.root / worker / "work" / seat["lease_id"] / "keep" / "lora" / name if kept else
                self.transport.root / worker / "work" / seat["lease_id"] / "store" / layout.pending_lora_prefix("liquid", seat_id, 0) / name)
        raw = self.channels[worker.rsplit(":", 1)[0]].read_bytes(worker.rsplit(":", 1)[0], str(path))
        if raw is None:
            raise InfraError("liquid candidate artifact is unavailable over SSH")
        return raw


class NetworkRuntime:
    def __init__(self, stack: Any, network: Any, *, fleet: Any = None, workers: JournalWorkers | None = None,
                 poll_s: float = 30.0, clock: Callable[[], float] = time.time):
        self.stack, self.network, self.fleet, self.workers = stack, network, fleet, workers
        self.poll_s, self.clock = poll_s, clock
        self.bootstrap = None
        self.controller = Controller(network.journal, stack.store, stack.admission, stack.sampler,
                                     network.state.params, folder=stack.folder,
                                     publisher=stack.publisher, head=stack.head, pool=stack.pool,
                                     prompt_pool=stack.prompt_pool)
        self._chain = None

    def registration_and_admission(self) -> int:
        now = self.network.at
        active = any(row["status"] in ("queued", "leased", "candidate", "confirming")
                     for row in self.network.state.liquid_seats.values())
        if self.stack.chain is not None:
            self._chain = self.stack.chain()
            self.controller.state = self.network.state
            self.controller.sync_registrations(self._chain, now)
            self.network.state = self.controller.state
        verdicts = self.controller.check_files(now)
        state, params = self.network.state, self.network.state.params
        active_ids = {row["seat_id"] for row in state.liquid_seats.values()
                      if row["status"] in ("queued", "leased", "candidate", "confirming")}
        active_hotkeys = {row["hotkey"] for row in state.liquid_seats.values()
                          if row["status"] in ("queued", "leased", "candidate", "confirming")}
        moved = [] if params.queue_drop_at_turn else squat_trim(
            state.queue, verdicts, now, state.turns_last_day(now), params.squat_min_wait_s,
            params.squat_age_factor, missing=self.controller._missing, final=self.controller._final,
            judged_valid=self.controller._judged_valid, params_hash=params.params_hash)
        restored = restore_valid(state.queue, verdicts)
        cleanup = cleanup_drops(state.queue, verdicts, missing=self.controller._missing,
                                final=self.controller._final, judged_valid=self.controller._judged_valid,
                                params_hash=params.params_hash) if params.queue_drop_at_turn and not state.queue_cleanup_done else []
        picked = select_round(state.queue, verdicts, lambda reg: self.controller._freeze(reg, "liquid"),
                              max(0, 8 - len(active_ids)), skip_hotkeys=active_hotkeys,
                              drop_at_turn=params.queue_drop_at_turn, missing=self.controller._missing,
                              final=self.controller._final, judged_valid=self.controller._judged_valid,
                              params_hash=params.params_hash, refused=self.controller._refused_at_open.__contains__)
        if not picked.entries:
            return 0
        kept, duplicates, _, _ = self.controller._stage_a(picked.entries, now)
        drops = [row for row in (*cleanup, *picked.dropped) if row[0] not in {entry.reg.key for entry in picked.entries}]
        changes = type("QueueChanges", (), {"demoted": moved, "restored": restored, "cleanup_drops": cleanup, "turn_drops": drops})()
        opened = 0
        for entry in kept:
            block_hash = self.stack.entropy_now() if self.stack.entropy_now is not None else self.stack.entropy()
            self.network.open_seat(entry, block_hash=block_hash.removeprefix("0x"), changes=changes)
            changes = type("QueueChanges", (), {"demoted": (), "restored": (), "cleanup_drops": (), "turn_drops": ()})()
            opened += 1
        for entry, duplicate in zip(picked.entries, duplicates):
            if entry in kept:
                continue
            reason = "; ".join(str(value) for value in duplicate.values()) if isinstance(duplicate, Mapping) else "duplicate/copy admission rejection"
            self.network.open_seat(entry, block_hash="0" * 64, changes=changes, duplicate_reason=reason)
            opened += 1
        return opened

    def publish(self) -> dict[str, Any]:
        state, now = self.network.state, self.network.at
        verdicts = self.controller._verdicts
        from ..controller import public_snapshot
        snapshot = public_snapshot(self.stack.head, state, state.params, now, verdicts, now, self._chain,
                                   waiting_for_seats=sum(v.valid for v in verdicts.values()) < state.params.n_min_start)
        snapshot["phase"] = LIQUID_PHASE
        snapshot["service"] = {"state": "running", "reason": "between rounds", "next_open_at": None}
        snapshot["round"] = None
        from .netpublic import extend_snapshot
        snapshot = extend_snapshot(snapshot, state)
        from ..queue_refresh import publish_refresh, write_cache
        write_cache(self.network.directory / "public-queue-refresh.json", snapshot)
        if self.stack.publisher is not None:
            publish_refresh(self.stack.publisher, snapshot)
        return snapshot

    def pass_once(self, *, fleet_execute: bool = False) -> dict[str, int]:
        self.controller.state = self.network.state
        self.network.requeue_expired(self.network.at)
        opened = self.registration_and_admission()
        snapshot = self.publish()
        leased = 0
        if self.workers is not None:
            for worker in self.workers.workers:
                if self.workers.dispatch(worker):
                    leased += 1
            messages = self.workers.poll()
        else:
            messages = 0
        depth = sum(row["status"] in ("queued", "leased", "confirming") for row in self.network.state.liquid_seats.values())
        self.sync_idle_nodes()
        if self.fleet is not None:
            self.fleet.run(depth, execute=fleet_execute)
        return {"opened": opened, "leased": leased, "messages": messages, "queue_depth": depth}

    def sync_idle_nodes(self) -> None:
        """Release only owned, completely inactive nodes through the scaler.

        A candidate's trainer is retained until its different-node confirmation
        is terminal, because its unconfirmed bytes still belong to that seat.
        """
        if self.fleet is None or self.workers is None:
            return
        busy = {
            row.get("worker_id", "").rsplit(":", 1)[0]
            for row in self.network.state.liquid_seats.values()
            if row["status"] in ("leased", "candidate", "confirming")
        }
        for lease in self.workers.king_leases.values():
            if not lease.get("done") and self.clock() < lease["expires_at"]:
                busy.add(lease["worker_id"].rsplit(":", 1)[0])
        for pod_id, pod in self.fleet.state["pods"].items():
            if (pod_id in self.workers.channels and pod_id not in busy
                    and pod.get("status") == "leased"):
                self.fleet.autoscaler.mark_idle(pod_id)

    def refresh_nodes(self, *, execute_fleet: bool = False) -> None:
        """Register only exact rental responses from this process's fleet."""
        if self.fleet is None or self.workers is None or self.bootstrap is None:
            return
        for pod_id in self.fleet.state["pods"]:
            if self.fleet.state["pods"][pod_id].get("status") == "released":
                self.workers.channels.pop(pod_id, None)
                self.workers.workers = tuple(worker for worker in self.workers.workers
                                             if worker.rsplit(":", 1)[0] != pod_id)
                continue
            if pod_id in self.workers.channels:
                continue
            pod = self.fleet.state["pods"][pod_id]
            rental = pod.get("rental")
            if not isinstance(rental, Mapping):
                raise ConfigError("a registered liquid pod has no immutable rental endpoint")
            ssh, _ = rental_ssh(rental, pod_id)
            channel = SshChannel(shlex.split(ssh), self.bootstrap["known_hosts"])
            self.workers.channels[pod_id] = channel
            self.workers.workers += tuple(f"{pod_id}:{gpu}" for gpu in range(8))
            self.fleet.autoscaler.mark_leased(pod_id)

    def prepare_nodes(self, *, bootstrap: bool = True) -> None:
        if self.bootstrap is None or self.workers is None:
            return
        from .netpublic import mining_json
        raw = mining_json(self.publish())
        for pod_id, channel in self.workers.channels.items():
            channel.put_bytes(pod_id, "/var/lib/sn120/liquid/shared/mining.json", raw)
            self.bootstrap["bootstrap"](pod_id, channel, bootstrap=bootstrap)

    def run(self, *, once: bool = False, fleet_execute: bool = False, sleep: Callable[[float], None] = time.sleep) -> None:
        first = True
        while True:
            self.pass_once(fleet_execute=fleet_execute)
            self.refresh_nodes(execute_fleet=fleet_execute)
            self.prepare_nodes(bootstrap=first)
            if once:
                return
            first = False
            sleep(self.poll_s)
