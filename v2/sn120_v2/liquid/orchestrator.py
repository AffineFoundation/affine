"""Trusted liquid queue, rental, dispatch, verification and proposal control.

Side effects go through injected R2, runner, clock and signer interfaces. Only
``run --execute`` and ``release-all --execute`` may execute rental/removal.
Read-only journal copies use prod state loading without the journal lock.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..canonical import Record, canonical_json, digest, file_sha256, sha256_hex
from ..errors import ConfigError, InfraError
from ..headfold import read_json
from ..irt import draw_from_snapshot
from ..layout import miner_object
from ..queue import waiting
from ..replicate import Contract
from ..state import load as load_journal_state
from ..params import Params
from ..types import HeadManifest
from .schema import DecisionSettings, Job, ResultRecord
from .pooled import shared_schedule


def contract_head(job: Job | Mapping[str, Any]) -> str:
    doc = job.contract if isinstance(job, Job) else job
    return Contract(doc, Params.from_public_dict(doc["params"]), HeadManifest.from_dict(doc["head"])).head.version_id


def utc_now(clock: Callable[[], float] = time.time) -> str:
    return datetime.datetime.fromtimestamp(clock(), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hex(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", value))


class Signer(Protocol):
    def sign(self, payload: bytes) -> bytes: ...
    def public_key(self) -> bytes: ...


class Ed25519Signer:
    """Dedicated liquid key only; never load a wallet key here."""
    def __init__(self, seed: bytes):
        from nacl.signing import SigningKey
        self.key = SigningKey(seed)

    def sign(self, payload: bytes) -> bytes:
        return self.key.sign(payload).signature

    def public_key(self) -> bytes:
        return bytes(self.key.verify_key)


@dataclasses.dataclass(frozen=True)
class Seat(Record):
    hotkey: str
    uid: int
    registration_block: int
    batch_sha256: str
    order: int = 0

    def __post_init__(self):
        if not self.hotkey or self.uid < 0 or self.registration_block < 0 or not _hex(self.batch_sha256):
            raise ConfigError("invalid liquid queue seat")


@dataclasses.dataclass(frozen=True)
class Node(Record):
    node: str
    usd_per_gpu_hour: float
    free_gpus: int
    secure: bool = True
    splittable: bool | None = None
    whole_node_usd_hour: float | None = None
    gpu_type: str = ""
    tier: str = ""

    def __post_init__(self):
        if not self.node or self.usd_per_gpu_hour <= 0 or self.free_gpus < 1 or "B300" not in self.gpu_type.upper():
            raise ConfigError("invalid Lium node; liquid supports B300 offers only")
        if self.whole_node_usd_hour is not None and self.whole_node_usd_hour <= 0:
            raise ConfigError("whole-node price must be positive")
        tier = self.tier or ("secure" if self.secure else "spot")
        if tier not in ("spot", "secure") or self.secure != (tier == "secure"):
            raise ConfigError("Lium node tier and secure flag disagree")
        object.__setattr__(self, "tier", tier)

    @property
    def slots(self) -> int:
        return self.free_gpus if self.splittable is False else 1

    @property
    def hourly_cost(self) -> float:
        return ((self.whole_node_usd_hour or self.usd_per_gpu_hour * self.free_gpus)
                if self.splittable is False else self.usd_per_gpu_hour)


@dataclasses.dataclass(frozen=True)
class Limits(Record):
    usd_per_hour_cap: float = 300.0
    max_parallel: int = 1
    secure_tier: bool = False
    tier_preference: tuple[str, ...] = ("spot", "secure")
    max_infra_attempts: int = 3
    ttl_s: int = 28800

    def __post_init__(self):
        if self.usd_per_hour_cap <= 0 or self.max_parallel < 1 or self.max_infra_attempts < 1 or self.ttl_s < 60:
            raise ConfigError("invalid liquid resource limits")
        if (not self.tier_preference or len(set(self.tier_preference)) != len(self.tier_preference)
                or any(tier not in ("spot", "secure") for tier in self.tier_preference)):
            raise ConfigError("liquid tier preference must contain unique spot/secure tiers")


def queue_from_public(doc: Mapping[str, Any]) -> list[Seat]:
    """Read the published queue line without exposing or fetching batch text."""
    queue = doc.get("queue") or {}
    if not isinstance(queue, Mapping):
        raise ConfigError("public queue is missing")
    rows = queue.get("line", queue.get("next", []))
    seats = []
    for order, row in enumerate(rows):
        if not isinstance(row, Mapping) or not row.get("file_valid") or not row.get("batch_sha256") or row.get("held"):
            continue
        seats.append(Seat(str(row["hotkey"]), int(row["uid"]), int(row["registration_block"]), str(row["batch_sha256"]), order))
    return seats


def queue_from_journal_copy(path: str | Path) -> list[Seat]:
    """Prod's read-only state.load; no lock, no CLI and no write to prod state."""
    state = load_journal_state(path)
    seats = []
    for order, seat in enumerate(waiting(state.queue)):
        if seat.held:
            continue
        reg = seat.reg
        seats.append(Seat(reg.hotkey, reg.uid, reg.registration_block, "0" * 64, order))
    return seats


def pair_journal_queue(seats: Sequence[Seat], public: Mapping[str, Any]) -> list[Seat]:
    known = {(s.hotkey, s.uid, s.registration_block): s for s in queue_from_public(public)}
    return [dataclasses.replace(seat, batch_sha256=known[key].batch_sha256)
            for seat in seats if (key := (seat.hotkey, seat.uid, seat.registration_block)) in known]


def draw_seed(head_version: str, batch_sha256: str, block_hash: str) -> str:
    return sha256_hex(f"liquid|{head_version}|{batch_sha256}|{block_hash}".encode())


def make_job(seat: Seat, contract: Contract, snapshot: Mapping[str, Any], *, block_hash: str, batch_path: str,
             decision: DecisionSettings = DecisionSettings(), king_mode: str = "own", bank_path: str = "",
             task_schedule: tuple[str, ...] = (), schedule_salt_mode: str = "none", king_pool_estimator: str = "cluster",
             vllm_version: str = "", pod_id: str = "") -> Job:
    head = contract.head.version_id
    seed = draw_seed(head, seat.batch_sha256, block_hash)
    runner_id = sha256_hex(canonical_json({"hotkey": seat.hotkey, "registration_block": seat.registration_block,
                                           "batch": seat.batch_sha256, "head": head, "round_seed": seed}))[:24]
    return Job(contract.doc, runner_id, seat.hotkey, seat.uid, seat.registration_block, seat.batch_sha256,
               batch_path, seed, block_hash, irt_snapshot=dict(snapshot), decision=decision,
               king_mode=king_mode, king_bank_path=bank_path, task_schedule=task_schedule,
               schedule_salt_mode=schedule_salt_mode, king_pool_estimator=king_pool_estimator,
               vllm_version=vllm_version, pod_id=pod_id)


def seat_key(seat: Seat | Mapping[str, Any] | ResultRecord | Job) -> str:
    get = (lambda key: getattr(seat, key)) if isinstance(seat, (Seat, ResultRecord, Job)) else seat.__getitem__
    return sha256_hex(canonical_json([get("hotkey"), get("uid"), get("registration_block"), get("batch_sha256"),
                                      getattr(seat, "job_index", 0)]))


def _pick(data: Mapping, names: Sequence[str], default=None):
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return default


def parse_nodes(raw: Any, *, secure_only: bool = False, tier: str | None = None) -> list[Node]:
    rows = raw if isinstance(raw, list) else _pick(raw if isinstance(raw, Mapping) else {}, ("nodes", "data", "instances"), [])
    nodes = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, Mapping):
            continue
        row_tier = str(row.get("tier") or tier or ("secure" if _pick(row, ("secure", "is_secure", "secure_tier"), False) else "spot")).lower()
        if row_tier not in ("spot", "secure") or (secure_only and row_tier != "secure") or (tier and row_tier != tier):
            continue
        secure = row_tier == "secure"
        try:
            node = Node(str(_pick(row, ("node", "name", "id", "machine_id"), "")),
                        float(_pick(row, ("usd_per_gpu_hour", "price_per_gpu_hour", "gpu_price", "price_per_hour"), 0)),
                        int(_pick(row, ("free_gpus", "available_gpus", "gpus_free", "available_gpu_count"), 0)), secure,
                        _pick(row, ("splittable", "can_split", "is_splittable")),
                        float(_pick(row, ("whole_node_usd_hour", "total_price_per_hour"), 0)) or None,
                        str(_pick(row, ("gpu_type", "gpu_name", "gpu_model", "gpu"), "")), row_tier)
        except (ValueError, TypeError):
            continue
        nodes.append(node)
    return nodes


def lium_ls_argv(binary: str = "lium", *, tier: str = "spot") -> list[str]:
    if tier not in ("spot", "secure"):
        raise ConfigError("Lium listing tier must be spot or secure")
    return [binary, "ls", "--tier", tier, "--format", "json"]


def lium_up_argv(node: Node, *, gpus: int, name: str, ttl_s: int, binary: str = "lium",
                 template: str = "bb50bd64-e363-4adc-8111-1d44c8e36807") -> list[str]:
    if gpus < 1 or gpus > node.free_gpus:
        raise ConfigError("Lium rent GPU count is outside the node's free capacity")
    if not template or any(character.isspace() for character in template):
        raise ConfigError("Lium rental needs one exact template ID")
    return [binary, "up", node.node, "-c", str(gpus), "-y", "--json", "--name", name, "--ttl", str(ttl_s),
            "--template", template]


def lium_rm_argv(pod_id: str, binary: str = "lium") -> list[str]:
    if not pod_id or any(c.isspace() for c in pod_id):
        raise ConfigError("Lium removal needs an exact nonempty pod id")
    return [binary, "rm", pod_id]


def lium_ps_argv(binary: str = "lium") -> list[str]:
    return [binary, "ps", "--format", "json"]


class SshDispatcher:
    """One foreground ssh/scp job. No shell, no agent or credential forwarding."""
    def __init__(self, command: Callable = subprocess.run, *, user: str = "root", batch_path: Path | None = None,
                 pool=None, poll_s: float = 1.0, process_factory=subprocess.Popen):
        self.command, self.user, self.batch_path = command, user, Path(batch_path) if batch_path else None
        self.pool, self.poll_s, self.process_factory = pool, poll_s, process_factory

    def _run_pooled(self, command, remote_work: str):
        """Exchange only opaque, numbered pool files over the existing SSH."""
        process = self.process_factory(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base, target = command[:-2], command[-2]
        scp = ["scp", *base[1:]]
        try:
            while process.poll() is None:
                from .pooled import PoolSample, PoolSnapshot
                listing = self.command([*base, target, f"ls {shlex.quote(remote_work)}/pool-request-*.json"],
                                       capture_output=True, text=True, timeout=60)
                if listing.returncode == 0:
                    for name in listing.stdout.splitlines():
                        filename = PurePosixPath(name).name
                        if not re.fullmatch(r"pool-request-\d+\.json", filename):
                            continue
                        sequence = int(filename.removeprefix("pool-request-").removesuffix(".json"))
                        with tempfile.TemporaryDirectory(prefix="liquid-pool-") as directory:
                            local = Path(directory)
                            request = local / "request.json"
                            result = self.command([*scp, f"{self.user}@{target}:{name}", str(request)],
                                                  capture_output=True, timeout=60)
                            if result.returncode:
                                continue
                            rows = tuple(PoolSample.from_dict(row) for row in json.loads(request.read_bytes()))
                            snapshot = PoolSnapshot.from_json(self.pool.exchange(rows))
                            raw = canonical_json(snapshot.to_dict()) + b"\n"
                            response = local / "response.json"
                            response.write_bytes(raw)
                            response.with_suffix(response.suffix + ".sha256").write_text(sha256_hex(raw) + "\n")
                            for suffix in ("", ".sha256"):
                                result = self.command([*scp, str(response) + suffix,
                                                       f"{self.user}@{target}:{remote_work}/king-pool-response-{sequence}.json{suffix}"],
                                                      capture_output=True, timeout=60)
                                if result.returncode:
                                    raise InfraError("king pool response delivery failed")
                            self.command([*base, target, f"rm -- {shlex.quote(name)}"], capture_output=True, timeout=60)
                time.sleep(self.poll_s)
            if process.returncode:
                raise InfraError("pooled pod dispatch command failed")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def __call__(self, *, host: str, job_dir: Path, remote_work: str, known_hosts: Path, key_path: Path) -> bytes:
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote_work) or ".." in remote_work.split("/"):
            raise ConfigError("unsafe pod work directory")
        argv = dispatch_argv(host, job_path=job_dir / "job.json", work=remote_work, known_hosts=known_hosts, key_path=key_path, user=self.user)
        base, target = argv["ssh"][:-2], argv["ssh"][-2]
        mkdir = [*base, target, f"mkdir -p -- {shlex.quote(remote_work)}"]
        commands = [mkdir, ["scp", *argv["scp"][1:-1], str(self.batch_path or job_dir / "batch.json"),
                           f"{self.user}@{host}:{remote_work}/batch.json"], argv["scp"]]
        job = Job.from_json((job_dir / "job.json").read_bytes())
        if job.irt_snapshot_path:
            commands.insert(3, ["scp", *argv["scp"][1:-1], job.irt_snapshot_path, f"{self.user}@{host}:{remote_work}/irt-snapshot.json"])
        if job.king_bank_path:
            commands.append(["scp", *argv["scp"][1:-1], job.king_bank_path, f"{self.user}@{host}:{remote_work}/king-bank.json"])
        if job.king_pool_path:
            from ..canonical import file_sha256
            if file_sha256(job.king_pool_path) != job.king_pool_sha256:
                raise ConfigError("initial king pool snapshot digest changed before dispatch")
            commands.insert(-1, ["scp", *argv["scp"][1:-1], job.king_pool_path,
                                 f"{self.user}@{host}:{remote_work}/king-pool.json"])
        commands.append(argv["ssh"])
        for command in commands[:-1]:
            result = self.command(command, capture_output=True, timeout=None)
            if result.returncode:
                raise InfraError("pod dispatch command failed")
        if self.pool is None:
            result = self.command(commands[-1], capture_output=True, timeout=None)
            if result.returncode:
                raise InfraError("pod dispatch command failed")
        else:
            self._run_pooled(commands[-1], remote_work)
        with tempfile.TemporaryDirectory(prefix="liquid-record-") as temp:
            destination = Path(temp) / "record.json"
            command = [*argv["collect"][:-1], str(destination)]
            result = self.command(command, capture_output=True, timeout=None)
            if result.returncode:
                raise InfraError("pod record collection failed")
            raw = destination.read_bytes()
        if sha256_hex(raw.rstrip(b"\n")) != ResultRecord.from_json(raw).digest():
            raise InfraError("collected record has an invalid canonical digest")
        return raw


def remote_job(job: Job, *, remote_work: str) -> Job:
    return dataclasses.replace(job, batch_path=f"{remote_work}/batch.json",
                               irt_snapshot_path=f"{remote_work}/irt-snapshot.json" if job.irt_snapshot_path else "",
                               king_bank_path=f"{remote_work}/king-bank.json" if job.king_bank_path else "",
                               king_pool_path=f"{remote_work}/king-pool.json" if job.king_pool_path else "")


def _pod_id(row: Mapping[str, Any]) -> str:
    value = _pick(row, ("id", "pod_id", "instance_id"), "")
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise InfraError("Lium rent response has no exact pod id")
    return value


def _pod_host(row: Mapping[str, Any]) -> str:
    value = _pick(row, ("host", "ip", "public_ip", "ssh_host"), "")
    if not isinstance(value, str) or not value or value.startswith("-") or any(c.isspace() for c in value):
        raise InfraError("Lium rent response has no ssh host")
    return value


class CliProvider:
    """Lium command adapter. It executes only through an injected command runner."""
    def __init__(self, command: Callable = subprocess.run, binary: str = "lium"):
        self.command, self.binary = command, binary
        self.last_rentals: dict[str, Mapping[str, Any]] = {}

    def _json(self, argv):
        result = self.command(argv, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise InfraError("Lium command failed (exit code only retained)")
        try:
            return json.loads(result.stdout)
        except ValueError as exc:
            raise InfraError("Lium returned malformed JSON") from exc

    def nodes(self, secure=None, *, tier_preference=("spot", "secure")):
        if secure is not None:
            tier_preference = ("secure",) if secure else ("spot",)
        return [node for tier in tier_preference
                for node in parse_nodes(self._json(lium_ls_argv(self.binary, tier=tier)), tier=tier)]

    def rent(self, node: Node, *, gpus: int, name: str, ttl_s: int) -> Mapping[str, Any]:
        data = self._json(lium_up_argv(node, gpus=gpus, name=name, ttl_s=ttl_s, binary=self.binary))
        rows = data if isinstance(data, list) else [data]
        if len(rows) != 1 or not isinstance(rows[0], Mapping):
            raise InfraError("Lium rent response did not identify exactly one pod")
        self.last_rentals[_pod_id(rows[0])] = dict(rows[0])
        return rows[0]

    def release(self, pod_id: str) -> None:
        result = self.command(lium_rm_argv(pod_id, self.binary), capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise InfraError("Lium removal failed")
        current = self._json(lium_ps_argv(self.binary))
        if pod_id in pod_ids(current):
            raise InfraError(f"released Lium pod {pod_id} is still listed")


def pod_ids(raw: Any) -> set[str]:
    rows = raw if isinstance(raw, list) else _pick(raw if isinstance(raw, Mapping) else {}, ("pods", "instances", "data"), [])
    return {str(value) for row in rows if isinstance(row, Mapping) and (value := _pick(row, ("id", "pod_id", "instance_id")))}


def dispatch_argv(host: str, *, job_path: Path, work: str, known_hosts: Path, key_path: Path, user: str = "root") -> dict[str, list[str]]:
    if not host or host.startswith("-") or any(c in host for c in " \t\r\n/"):
        raise ConfigError("invalid pod host")
    base = ["-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "IdentitiesOnly=yes",
            "-o", f"UserKnownHostsFile={known_hosts}", "-o", "StrictHostKeyChecking=yes", "-i", str(key_path)]
    target = f"{user}@{host}"
    remote_job_path = f"{work}/job.json"
    return {
        "scp": ["scp", *base, str(job_path), f"{target}:{remote_job_path}"],
        "ssh": ["ssh", *base, target, f"python -m sn120_v2.liquid.runner run --job {shlex.quote(remote_job_path)} --work {shlex.quote(work)}"],
        "collect": ["scp", *base, f"{target}:{work}/record.json", "-"],
    }


class R2Reader:
    """Read-only R2 adapter; credentials are read from a named env file only at use."""
    def __init__(self, env_path: str | Path):
        self.env_path = Path(env_path)

    def read(self, key: str) -> bytes:
        from ..r2 import R2Store
        values = {}
        for line in self.env_path.read_text().splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name and not name.startswith("#"):
                values[name] = value
        store = R2Store.from_env(values)
        return store.get(key)


@dataclasses.dataclass(frozen=True)
class Budget:
    live_usd_hour: float
    planned_usd_hour: float
    allowed: bool
    cap: float


def check_budget(live_usd_hour: float, planned_usd_hour: float, cap: float) -> Budget:
    if live_usd_hour < 0 or planned_usd_hour <= 0 or cap <= 0:
        raise ConfigError("invalid hourly budget values")
    return Budget(live_usd_hour, planned_usd_hour, live_usd_hour + planned_usd_hour <= cap + 1e-12, cap)


def plan_costs(nodes: Sequence[Node], seats: Sequence[Seat], limits: Limits, *, live_usd_hour: float = 0) -> dict[str, Any]:
    if not nodes or not seats:
        return {"nodes": [], "batches": len(seats), "usd_per_hour": 0.0, "eta_seconds": 0, "fits_cap": True}
    picked, cost, capacity = [], 0.0, 0
    for tier in limits.tier_preference:
        candidates = [node for node in nodes if node.tier == tier]
        for node in sorted(candidates, key=lambda n: (n.hourly_cost / n.slots, n.node)):
            if capacity >= min(len(seats), limits.max_parallel):
                break
            if not check_budget(live_usd_hour + cost, node.hourly_cost, limits.usd_per_hour_cap).allowed:
                continue
            picked.append({"node": node.node, "gpus": node.slots, "usd_per_hour": node.hourly_cost,
                           "whole_node": node.splittable is False, "tier": node.tier})
            cost += node.hourly_cost
            capacity += node.slots
        if picked:
            break
    waves = -(-len(seats) // capacity) if capacity else None
    return {"nodes": picked, "batches": len(seats), "usd_per_hour": cost, "slots": capacity,
            "waves": waves, "eta_seconds": waves * 25200 if waves is not None else None,
            "fits_cap": bool(picked), "cap": limits.usd_per_hour_cap}


@dataclasses.dataclass(frozen=True)
class Ordering:
    requeue: tuple[str, ...]
    confirm: tuple[dict[str, Any], ...]
    drop: tuple[dict[str, Any], ...]
    retry: tuple[str, ...]


def ordering_state(records: Sequence[ResultRecord | Mapping], current_head: str, *, max_infra_attempts: int = 3,
                   attempts: Mapping[str, int] | None = None) -> Ordering:
    """Latest record per seat wins; old attempts never revive a terminal seat."""
    attempts = attempts or {}
    requeue, confirm, drop, retry = [], [], [], []
    latest = {}
    for record in records:
        row = record.to_dict() if isinstance(record, ResultRecord) else dict(record)
        key = seat_key(row)
        if key not in latest or row["runner_id"] > latest[key]["runner_id"]:
            latest[key] = row
    winners = []
    for row in latest.values():
        key = seat_key(row)
        if row["head_version_id"] != current_head:
            requeue.append(key)
            continue
        if row["status"] == "win":
            winners.append(row)
        elif row["status"] == "infra":
            if attempts.get(key, 0) < max_infra_attempts:
                retry.append(key)
            else:
                drop.append({"seat": key, "reason": "infra_retry_exhausted", "record_sha256": ResultRecord.from_dict(row).digest()})
        elif row["status"] == "invalid":
            drop.append({"seat": key, "reason": "invalid", "record_sha256": ResultRecord.from_dict(row).digest()})
        elif row["status"] == "no_decision":
            retry.append(key)
        else:
            drop.append({"seat": key, "reason": "lost", "record_sha256": ResultRecord.from_dict(row).digest()})
    for index, row in enumerate(sorted(winners, key=lambda r: (-r["z"], r["runner_id"]))):
        confirm.append({"seat": seat_key(row), "runner_id": row["runner_id"], "z": row["z"],
                        "action": "confirm_next" if index == 0 else "wait_other_winner", "record_sha256": ResultRecord.from_dict(row).digest()})
    return Ordering(tuple(requeue), tuple(confirm), tuple(drop), tuple(retry))


class Orchestrator:
    """Idempotent file-state engine. Injected provider/dispatcher own all I/O."""
    def __init__(self, state_path: Path, *, limits: Limits = Limits(), provider=None, dispatcher=None,
                 signer: Signer | None = None, clock: Callable[[], float] = time.time):
        self.path, self.limits, self.provider, self.dispatcher, self.signer, self.clock = state_path, limits, provider, dispatcher, signer, clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"schema": "sn120-liquid-orchestrator-v1", "jobs": {}, "pods": {}, "records": {}, "head": ""}
        if self.state.get("schema") != "sn120-liquid-orchestrator-v1":
            raise ConfigError("unrecognized liquid orchestrator state")
        self.lock = threading.RLock()
        self.threads = ThreadPoolExecutor(max_workers=limits.max_parallel, thread_name_prefix="liquid-runner")

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(self.state, sort_keys=True, indent=1, allow_nan=False) + "\n")
            tmp.replace(self.path)

    def live_cost(self) -> float:
        with self.lock:
            return sum(float(p["usd_per_hour"]) for p in self.state["pods"].values() if p["status"] in ("rented", "dispatched", "release_failed"))

    def active_slots(self) -> int:
        with self.lock:
            return sum(int(p["gpus"]) for p in self.state["pods"].values() if p["status"] in ("rented", "dispatched", "release_failed"))

    def enqueue(self, seat: Seat):
        with self.lock:
            key = seat_key(seat)
            self.state["jobs"].setdefault(key, {"seat": seat.to_dict(), "status": "queued", "infra_attempts": 0, "runner_id": None, "pod_id": None})
            self.save()
            return key

    def requeue(self, key: str, reason: str):
        with self.lock:
            job = self.state["jobs"][key]
            job.update(status="queued", runner_id=None, pod_id=None, requeue_reason=reason)
            job.pop("record_sha256", None)
            job.pop("job", None)
            self.save()

    def reconcile_head(self, head: str):
        with self.lock:
            old = self.state["head"]
            self.state["head"] = head
            if old != head:
                reveal_schedule_salt(self.path.parent, old, head)
                for key, job in self.state["jobs"].items():
                    if job["status"] in ("winner", "rented", "dispatched", "running") and job.get("head") not in (None, head):
                        # Stop billing old-head work. The seat's queued state is
                        # installed before release, so an old record cannot win.
                        pod_id = job.get("pod_id")
                        self.requeue(key, "head_changed")
                        if pod_id and self.provider is not None:
                            self._release(pod_id)
            self.save()

    def _status(self, record: ResultRecord) -> str:
        if record.status == "no_decision":
            return "no_decision"
        return {"win": "winner", "lost": "lost", "invalid": "invalid"}.get(record.status, "infra")

    def collect(self, record: ResultRecord, expected: Job, *, attempt_key: str | None = None) -> dict[str, Any]:
        fields = ("runner_id", "batch_sha256", "hotkey", "uid", "registration_block", "round_seed", "block_hash")
        for name in fields:
            if getattr(record, name) != getattr(expected, name):
                raise InfraError(f"liquid record does not match dispatched {name}")
        if record.head_version_id != contract_head(expected):
            raise InfraError("liquid record head differs from the dispatched job")
        expected_params = Contract(expected.contract, Params.from_public_dict(expected.contract["params"]),
                                   HeadManifest.from_dict(expected.contract["head"])).params
        if record.params_hash != expected_params.params_hash:
            raise InfraError("liquid record params differ from the dispatched job")
        from .runner import draw_for_job
        expected_draw = draw_for_job(expected, expected_params)
        if expected.decision.preset == "pooled":
            from .pooled import reorder_draw
            expected_draw = reorder_draw(expected_draw, expected.task_schedule)
        if record.draw_digest != digest(expected_draw.to_dict()):
            raise InfraError("liquid record draw differs from the dispatched job")
        if expected.decision.preset == "pooled" and not (record.status == "infra" and record.reason == "training_capacity: one-GPU training exhausted the production budget" and not record.king_pool_sha256):
            from .pooled import PoolIdentity, eligible_rows, pooled_score_tasks, read_snapshot, row_key, sampling_params_digest
            identity = PoolIdentity(**record.king_pool_identity)
            evidence_head = HeadManifest.from_dict(expected.evidence_contract["head"]).head if expected.evidence_contract else Contract(
                expected.contract, expected_params, HeadManifest.from_dict(expected.contract["head"])).head
            expected_identity = PoolIdentity(evidence_head.version_id, sampling_params_digest(expected_params),
                                              expected.vllm_version, record.install_digest,
                                              evidence_head.base_hash)
            if identity != expected_identity or not record.king_pool_sha256:
                raise InfraError("pooled record has unverified pool identity")
            if record.king_pool_rerun:
                raise InfraError("pooled outlier result requires a fresh rerun")
            snapshot = read_snapshot(Path(expected.king_pool_path), record.king_pool_sha256)
            rows = {row_key(row): row for row in eligible_rows(snapshot.rows, identity)}
            if snapshot.excluded_pods != record.king_pool_excluded_pods:
                raise InfraError("pooled record exclusions differ from the trusted snapshot")
            if expected.pod_id in snapshot.excluded_pods:
                rows = {key: row for key, row in rows.items() if row.pod_id == expected.pod_id and row.source == "local"}
            from ..anchors import gate_draw, gate_outcomes
            from ..judging import pass_rates
            gated = gate_draw(expected_draw)
            # King-only records carry no private batch text or gold answers.
            # Validate the coordinator's published evidence and recompute the
            # paired statistic instead of trusting the pod's reported z/status.
            gated_outcomes = tuple(text.replace("C", "F") for text in gate_outcomes(expected_draw, record.challenger_outcomes))
            rates = pass_rates(gated_outcomes, len(gated.task_ids))
            if not rates or len(gated_outcomes) != len(record.challenger_outcomes) or any(len(text) != len(gated.task_ids) for text in gated_outcomes):
                raise InfraError("pooled record lacks complete gated challenger outcomes")
            score = pooled_score_tasks(gated.task_ids, rates, tuple(rows.values()),
                                       z_crown=expected.confirmation_z_bar or expected_params.crown_bar,
                                       estimator=expected.king_pool_estimator,
                                       challenger_samples=len(gated_outcomes), task_weights=gated.weights)
            reported_se = score.se if expected.king_pool_estimator == "bernoulli" else score.cluster_se
            if (abs(score.z - record.z) > 1e-9 or abs(score.delta - record.delta) > 1e-9
                    or abs(reported_se - record.se) > 1e-9 or score.n != record.n
                    or record.king_pool_n_king != score.n_king or record.king_pool_estimator != expected.king_pool_estimator):
                raise InfraError("pooled record statistics cannot be reproduced")
            if record.status == "win" and not score.crowned:
                raise InfraError("pooled win is not supported by the trusted snapshot")
            if (abs(record.king_pool_cluster_se - score.cluster_se) > 1e-9
                    or abs(record.king_pool_bernoulli_se - score.se) > 1e-9
                    or abs(record.king_pool_cluster_z - score.cluster_z) > 1e-9
                    or abs(record.king_pool_bernoulli_z - (score.delta / score.se if score.se > 0 else 0.0)) > 1e-9):
                raise InfraError("pooled cluster SE or diagnostics cannot be reproduced")
        with self.lock:
            key = attempt_key or seat_key(expected)
            job = self.state["jobs"][key]
            if job.get("runner_id") != record.runner_id:
                raise InfraError("record is not for this seat's currently dispatched attempt")
            previous = job.get("record_sha256")
            if previous and previous != record.digest():
                raise InfraError("a second liquid record conflicts with this seat's accepted result")
            existing = self.state["records"].get(record.digest())
            signed = existing or self.countersign(record)
            self.state["records"][record.digest()] = signed
            job["status"] = self._status(record)
            job["record_sha256"] = record.digest()
            if record.status == "infra":
                job["infra_attempts"] += 1
            ledger = self.path.parent / "liquid_results.jsonl"
            if not existing:
                with ledger.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(signed, sort_keys=True, allow_nan=False) + "\n")
            self.save()
        self.write_proposals(self.state["head"] or contract_head(expected))
        return signed

    def countersign(self, record: ResultRecord) -> dict[str, Any]:
        if self.signer is None:
            raise ConfigError("no liquid signer injected")
        return {"schema": "sn120-liquid-countersigned-v1", "record_sha256": record.digest(), "record": record.to_dict(),
                "signed_at": utc_now(self.clock), "public_key": self.signer.public_key().hex(), "signature": self.signer.sign(record.to_json()).hex()}

    def write_proposals(self, current_head: str):
        with self.lock:
            records = []
            for key, job in self.state["jobs"].items():
                if job.get("status") in ("queued", "rented", "dispatched", "running"):
                    continue
                row = self.state["records"].get(job.get("record_sha256"))
                if row is not None:
                    records.append(ResultRecord.from_dict(row["record"]))
            attempts = {key: int(job["infra_attempts"]) for key, job in self.state["jobs"].items()}
            result = ordering_state(records, current_head, max_infra_attempts=self.limits.max_infra_attempts, attempts=attempts)
            for key in result.requeue:
                if key in self.state["jobs"]:
                    self.requeue(key, "head_changed")
            for key in result.retry:
                if key in self.state["jobs"] and self.state["jobs"][key]["status"] in ("infra", "no_decision"):
                    self.requeue(key, "incomplete" if self.state["jobs"][key]["status"] == "no_decision" else "infra_retry")
            proposals = {"schema": "sn120-liquid-proposals-v1", "generated_at": utc_now(self.clock),
                         "head_version_id": current_head, "confirm_next": list(result.confirm),
                         "drop": list(result.drop), "requeue": list(result.requeue), "retry": list(result.retry)}
            path = self.path.parent / "proposals.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(proposals, sort_keys=True, indent=1, allow_nan=False) + "\n")
            tmp.replace(path)
            self.save()
            return proposals

    def resume(self, *, execute: bool = False) -> list[str]:
        """Recover release failures and only provably non-billable unfinished seats.

        Active rented/dispatched seats stay pinned to their exact pod. They
        cannot be silently re-rented after a restart: SSH may still be running.
        """
        if not execute:
            raise ConfigError("resume refuses to release without execute")
        if self.provider is None:
            raise ConfigError("no Lium provider injected")
        recovered = []
        with self.lock:
            for pod_id, pod in self.state["pods"].items():
                if pod["status"] == "release_failed":
                    active = any(job.get("pod_id") == pod_id and job["status"] in ("rented", "dispatched", "running")
                                 for job in self.state["jobs"].values())
                    if not active:
                        self._release(pod_id)
            for key, job in self.state["jobs"].items():
                if job["status"] not in ("rented", "dispatched", "running"):
                    continue
                pod_id = job.get("pod_id")
                if pod_id in self.state["pods"] and self.state["pods"][pod_id]["status"] == "released":
                    job["infra_attempts"] += 1
                    self.requeue(key, "restart_without_billable_pod")
                    recovered.append(key)
            self.save()
        return recovered

    def recover_inputs(self, expected: Job, batch: Path):
        """Restore a supplied private input only after verifying its digest."""
        from ..canonical import file_sha256
        if file_sha256(batch) != expected.batch_sha256:
            raise InfraError("resumed batch digest differs from the queued job")
        path = Path(expected.batch_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(batch.read_bytes())
        return path

    def dispatch_next(self, *, node: Node, expected: Job, known_hosts: Path, key_path: Path,
                      remote_work: str | None = None, execute: bool = False) -> dict[str, Any]:
        """Rent once and run this job on a fresh pod, or concurrently fill a whole node."""
        if not execute:
            raise ConfigError("dispatch refuses to rent without execute")
        if self.provider is None or self.dispatcher is None:
            raise ConfigError("Lium provider and ssh dispatcher must be injected")
        with self.lock:
            key = seat_key(expected)
            job = self.state["jobs"][key]
            if job.get("status") != "queued" or job.get("pod_id") is not None:
                raise InfraError("liquid seat already has an active or terminal attempt")
            if job["infra_attempts"] >= self.limits.max_infra_attempts:
                raise InfraError("liquid infrastructure retry limit is exhausted")
            if self.active_slots() + node.slots > self.limits.max_parallel:
                raise ConfigError("liquid max_parallel runner slots are full")
            if not check_budget(self.live_cost(), node.hourly_cost, self.limits.usd_per_hour_cap).allowed:
                raise ConfigError("liquid hourly spend cap would be exceeded")
            try:
                pod = self.provider.rent(node, gpus=node.slots, name=f"sn120-liquid-{expected.runner_id}", ttl_s=self.limits.ttl_s)
            except InfraError:
                # The caller may try a whole node only if no exact pod was
                # created. The queued seat remains available for that fallback.
                self.save()
                raise
            pod_id = _pod_id(pod)
            self.state["pods"][pod_id] = {"status": "rented", "usd_per_hour": node.hourly_cost,
                                          "node": node.node, "gpus": node.slots, "jobs": [], "tier": node.tier}
            job.update(status="rented", pod_id=pod_id, runner_id=expected.runner_id,
                       head=contract_head(expected), job=dataclasses.replace(
                           expected, pod_id=pod_id).to_dict() if expected.decision.preset == "pooled" else expected.to_dict())
            self.state["pods"][pod_id]["jobs"] = [key]
            self.rental_log("rented", pod_id, node.hourly_cost)
            self.save()
        try:
            return self._run_on_pod(pod_id, pod, key, expected, known_hosts, key_path, remote_work)
        finally:
            try:
                self._release(pod_id)
            except InfraError:
                pass  # release_failed stays billable; resume/release-all retries

    def _run_on_pod(self, pod_id: str, pod: Mapping[str, Any], key: str, expected: Job,
                    known_hosts: Path, key_path: Path, remote_work: str | None = None, dispatcher=None) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="liquid-dispatch-") as temp:
            job_dir = Path(temp)
            remote = remote_work or f"/tmp/sn120-liquid-{expected.runner_id}"
            dispatched = dataclasses.replace(expected, pod_id=pod_id) if expected.decision.preset == "pooled" else expected
            (job_dir / "job.json").write_bytes(remote_job(dispatched, remote_work=remote).to_json())
            try:
                raw = (dispatcher or self.dispatcher)(host=_pod_host(pod), job_dir=job_dir, remote_work=remote,
                                                       known_hosts=known_hosts, key_path=key_path)
            except Exception as exc:
                self._infra(key, pod_id)
                raise InfraError("liquid pod dispatch failed") from exc
        with self.lock:
            self.state["pods"][pod_id]["status"] = "dispatched"
            job = self.state["jobs"][key]
            if job.get("runner_id") != expected.runner_id:
                self._release(pod_id)
                raise InfraError("old-head pod result superseded while dispatching")
            job["status"] = "dispatched"
            self.save()
        try:
            return self.collect(ResultRecord.from_json(raw), expected)
        except Exception:
            with self.lock:
                self._infra(key, pod_id)
            raise

    def _infra(self, key: str, pod_id: str):
        with self.lock:
            job = self.state["jobs"][key]
            if job.get("pod_id") == pod_id and job.get("status") in ("rented", "dispatched", "running"):
                job["status"] = "infra"
                job["infra_attempts"] += 1
                self.save()
            if job.get("status") == "infra":
                self.requeue(key, "infra_retry")
            self._release(pod_id)

    def run_many(self, pod_id: str, pod: Mapping[str, Any], assignments: Sequence[tuple[str, Job]],
                 known_hosts: Path, key_path: Path):
        """Whole-node fallback: one independent physical-GPU runner per slot."""
        futures = [self.threads.submit(self._run_on_pod, pod_id, pod, key, expected, known_hosts, key_path)
                   for key, expected in assignments]
        for future in as_completed(futures):
            future.result()

    def _release(self, pod_id: str):
        with self.lock:
            pod = self.state["pods"][pod_id]
            if pod["status"] == "released":
                return
            try:
                if self.provider is None:
                    raise ConfigError("no Lium provider injected")
                self.provider.release(pod_id)
            except Exception:
                pod["status"] = "release_failed"
                self.save()
                raise
            pod["status"] = "released"
            self.rental_log("released", pod_id, pod["usd_per_hour"])
            self.save()

    def release_all(self, *, execute: bool = False):
        if not execute:
            raise ConfigError("release-all refuses to remove pods without --execute")
        if self.provider is None:
            raise ConfigError("no Lium provider injected")
        for pod_id in list(self.state["pods"]):
            self._release(pod_id)

    def rental_log(self, event: str, pod_id: str, usd_hour: float):
        tier = self.state["pods"].get(pod_id, {}).get("tier", "")
        with (self.path.parent / "rentals.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps({"at_utc": utc_now(self.clock), "event": event, "pod_id": pod_id,
                                  "usd_per_hour": usd_hour, "tier": tier}) + "\n")

    def pod_disappeared(self, pod_id: str) -> list[str]:
        """Provider observation: requeue leases, but never infer billing ended."""
        with self.lock:
            pod = self.state["pods"].get(pod_id)
            if pod is None or pod.get("status") == "released":
                raise ConfigError("pod disappearance requires an owned active rental")
            pod["status"] = "disappeared"
            pod["disappeared_at_utc"] = utc_now(self.clock)
            requeued = []
            for key, job in self.state["jobs"].items():
                if job.get("pod_id") == pod_id and job.get("status") in ("rented", "dispatched", "running"):
                    job["infra_attempts"] += 1
                    self.requeue(key, "pod_disappeared_lease_requeued")
                    requeued.append(key)
            self.rental_log("pod_disappeared_preempted" if pod.get("tier") == "spot" else "pod_disappeared", pod_id,
                            pod["usd_per_hour"])
            _append_disappearance(self.path.parent / "preemptions.jsonl", {
                "at_utc": utc_now(self.clock), "event": "pod_disappeared", "pod_id": pod_id,
                "tier": pod.get("tier", ""), "billing_stopped_verified": False, "requeued": requeued})
            self.save()
            return requeued


def _append_disappearance(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n")


def head_from_public(doc: Mapping[str, Any]) -> str:
    for name in ("head_version_id", "version_id"):
        if doc.get(name):
            return str(doc[name])
    head = doc.get("head")
    if isinstance(head, Mapping) and head.get("version_id"):
        return str(head["version_id"])
    raise ConfigError("head_now.json has no head version id")


def _pod_credentials() -> tuple[Path, Path]:
    """Return paths only; their contents are never read or logged by the CLI."""
    return (Path(os.environ.get("SN120_LIQUID_KNOWN_HOSTS", "/root/.ssh/known_hosts")),
            Path(os.environ.get("SN120_LIQUID_SSH_KEY", "/root/.ssh/id_ed25519")))


def _read_seats(args) -> list[Seat]:
    public = read_json(args.public_queue or args.queue, "queue")
    return pair_journal_queue(queue_from_journal_copy(args.queue), public) if args.queue_format == "journal" else queue_from_public(public)


def _queued_seats(control: Orchestrator, seats: Sequence[Seat]) -> list[Seat]:
    known = {seat_key(s): s for s in seats}
    return [known[key] for key, job in control.state["jobs"].items() if key in known and job["status"] == "queued"]


def _env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"{name} is required for liquid pod dispatch")
    return Path(value)


def run_cli(args, seats: Sequence[Seat], *, batch_reader: Callable[[Seat], bytes] | None = None,
            provider=None, dispatcher_factory=SshDispatcher, signer=None,
            known_hosts: Path | None = None, key_path: Path | None = None) -> dict[str, Any]:
    """Run queued waves synchronously. No hidden background daemon is created."""
    contract = Contract.load(args.contract)
    snapshot = read_json(args.irt_snapshot, "IRT snapshot")
    current = head_from_public(read_json(args.head, "head_now.json"))
    if current != contract.head.version_id:
        raise ConfigError("head_now.json and pinned mining.json name different heads")
    limits = Limits(args.cap, args.max_parallel, max_infra_attempts=args.max_infra_attempts)
    if getattr(args, "king_pool", False):
        if args.schedule_salt_mode == "secret":
            _secret_schedule_salt(args.state_dir)
    control = Orchestrator(Path(args.state_dir) / "orchestrator-state.json", limits=limits,
                           provider=provider or CliProvider(), signer=signer or _signer_from_env())
    known_hosts, key_path = (known_hosts, key_path) if known_hosts is not None and key_path is not None else _pod_credentials()
    reader = batch_reader or (lambda seat: contract_batch(args, seat))
    for seat in seats:
        control.enqueue(seat)
    control.reconcile_head(current)
    by_key = {seat_key(seat): seat for seat in seats}
    # A successful whole-node attempt removes its group from later waves.
    # Unknown split support is remembered only for this invocation; a transport
    # failure after a pod exists never masquerades as unsupported splitting.
    split_unsupported = set()
    results = []
    while pending := [key for key, job in control.state["jobs"].items()
                      if key in by_key and job["status"] == "queued" and job["infra_attempts"] < limits.max_infra_attempts]:
        nodes = sorted((dataclasses.replace(node, splittable=False) if node.node in split_unsupported else node
                        for node in control.provider.nodes(tier_preference=limits.tier_preference)),
                       key=lambda n: (limits.tier_preference.index(n.tier), n.hourly_cost / n.slots, n.node))
        waves, cost, slots = [], control.live_cost(), control.active_slots()
        for node in nodes:
            room = min(node.slots, limits.max_parallel - slots, len(pending) - sum(len(group) for _, group in waves))
            if room < 1 or not check_budget(cost, node.hourly_cost, limits.usd_per_hour_cap).allowed:
                continue
            start = sum(len(group) for _, group in waves)
            waves.append((node, pending[start:start + room]))
            cost += node.hourly_cost
            slots += node.slots
            if slots >= limits.max_parallel:
                break
        if not waves:
            # Do not bypass budget or slot limits merely because a node cannot
            # be split. A partial unsplittable node can be used only if its
            # whole rental fits the already-computed room and budget.
            for node in nodes:
                room = min(node.slots, limits.max_parallel - slots, len(pending))
                if room >= 1 and check_budget(cost, node.hourly_cost, limits.usd_per_hour_cap).allowed:
                    waves = [(dataclasses.replace(node, splittable=False), pending[:room])]
                    break
            if not waves:
                break

        def wave(node: Node, keys: Sequence[str]):
            jobs = []
            for key in keys:
                seat = by_key[key]
                raw = reader(seat)
                work = Path(args.state_dir) / "inputs" / key
                work.mkdir(parents=True, exist_ok=True)
                (work / "batch.json").write_bytes(raw)
                jobs.append((key, build_dispatched_job(args, seat, contract, snapshot, raw), work / "batch.json"))
            try:
                if node.splittable is None:
                    # Unknown split support: try one GPU first. Only a failed
                    # rent with no pod id permits the whole-node fallback.
                    first_key, first_job, batch = jobs[0]
                    control.dispatcher = dispatcher_factory(batch_path=batch)
                    try:
                        control.dispatch_next(node=dataclasses.replace(node, splittable=True), expected=first_job,
                                              known_hosts=known_hosts, key_path=key_path, execute=True)
                        return
                    except InfraError:
                        if control.state["jobs"][first_key].get("pod_id") is not None:
                            return
                    if len(keys) < node.free_gpus:
                        # Learn split support before spending on a partial whole
                        # node; the next wave fills every available runner slot.
                        split_unsupported.add(node.node)
                        return
                    remaining = [key for key in keys if control.state["jobs"][key]["status"] == "queued"]
                    jobs = [(key, build_dispatched_job(args, by_key[key], contract, snapshot, reader(by_key[key])),
                             Path(args.state_dir) / "inputs" / key / "batch.json") for key in remaining]
                    keys = remaining
                    if not jobs:
                        return
                    node = dataclasses.replace(node, splittable=False)
                    split_unsupported.add(node.node)
                if node.slots == 1:
                    key, expected, batch = jobs[0]
                    control.dispatcher = dispatcher_factory(batch_path=batch)
                    control.dispatch_next(node=node, expected=expected, known_hosts=known_hosts,
                                          key_path=key_path, execute=True)
                    return
                if any(control.state["jobs"][key]["status"] != "queued" for key in keys):
                    raise InfraError("whole-node assignment contains a non-queued seat")
                pod = control.provider.rent(node, gpus=node.slots, name=f"sn120-liquid-node-{node.node}", ttl_s=limits.ttl_s)
                pod_id = _pod_id(pod)
                # Persist immediately after rent, before any SSH or further
                # scheduling: a crash must never leave an unknown billable pod.
                with control.lock:
                    control.state["pods"][pod_id] = {"status": "rented", "usd_per_hour": node.hourly_cost,
                                                     "node": node.node, "gpus": node.slots, "jobs": list(keys), "tier": node.tier}
                    control.rental_log("rented", pod_id, node.hourly_cost)
                    control.save()
                with control.lock:
                    for key, expected, batch in jobs:
                        assigned = dataclasses.replace(expected, pod_id=pod_id) if expected.decision.preset == "pooled" else expected
                        control.state["jobs"][key].update(status="rented", pod_id=pod_id, runner_id=expected.runner_id,
                                                          head=contract_head(expected), job=assigned.to_dict())
                    control.save()
                futures = []
                for key, expected, batch in jobs:
                    # Each whole-node worker has its own batch input; the
                    # dispatcher is never a mutable shared slot selection.
                    run = lambda k=key, j=expected, b=batch: control._run_on_pod(
                        pod_id, pod, k, j, known_hosts, key_path, dispatcher=dispatcher_factory(batch_path=b))
                    futures.append(control.threads.submit(run))
                for future in as_completed(futures):
                    future.result()
            finally:
                for _, _, batch in jobs:
                    batch.unlink(missing_ok=True)
                if node.slots > 1 and "pod_id" in locals():
                    try:
                        control._release(pod_id)
                    except InfraError:
                        pass  # persisted billable release_failed state

        futures = [control.threads.submit(wave, node, keys) for node, keys in waves]
        for future in as_completed(futures):
            future.result()
        for node, keys in waves:
            results.extend(key for key in keys if control.state["jobs"][key]["status"] != "queued"
                           or node.node not in split_unsupported)
        pending = [key for key in pending if control.state["jobs"][key]["status"] == "queued"
                   and control.state["jobs"][key]["infra_attempts"] < limits.max_infra_attempts]
    control.threads.shutdown(wait=True)
    return {"executed": len(results), "state": str(control.path)}


def _dispatch_with_batch(control: Orchestrator, pod_id: str, pod: Mapping[str, Any], key: str,
                         expected: Job, known_hosts: Path, key_path: Path, batch: Path):
    """Compatibility wrapper for one explicitly supplied batch path."""
    return control._run_on_pod(pod_id, pod, key, expected, known_hosts, key_path,
                               dispatcher=dispatcher_factory(batch_path=batch))


def contract_batch(args, seat: Seat) -> bytes:
    raw = R2Reader(_env_path("SN120_LIQUID_R2_ENV")).read(miner_object(seat.hotkey))
    if sha256_hex(raw) != seat.batch_sha256:
        raise InfraError("R2 batch does not match its public queue digest")
    return raw


def build_dispatched_job(args, seat, contract, snapshot, raw) -> Job:
    work = Path(args.state_dir) / "inputs" / seat_key(seat)
    work.mkdir(parents=True, exist_ok=True)
    (work / "batch.json").write_bytes(raw)
    pooling = getattr(args, "king_pool", False)
    salt_mode = getattr(args, "schedule_salt_mode", "none")
    seed = draw_seed(contract.head.version_id, seat.batch_sha256, args.block_hash)
    schedule = ()
    if pooling:
        draw = draw_from_snapshot(snapshot, seed, contract.params.n_tasks)
        salt = _secret_schedule_salt(args.state_dir) if salt_mode == "secret" else ""
        schedule = shared_schedule(draw.task_ids, contract.head.version_id, mode=salt_mode, salt=salt)
    job = make_job(seat, contract, snapshot, block_hash=args.block_hash, batch_path=str(work / "batch.json"),
                   decision=DecisionSettings(preset="pooled" if pooling else args.decision_preset),
                   king_mode=args.king, bank_path=args.king_bank or "", task_schedule=schedule,
                   schedule_salt_mode=salt_mode, vllm_version=getattr(args, "vllm_version", "unspecified"),
                   pod_id="coordinator-assigned" if pooling else "")
    if pooling:
        from .coordinator import CoordinatorPool
        from .pooled import PoolIdentity, sampling_params_digest
        from ..gpu.plan import install_digest
        pool = CoordinatorPool(Path(args.state_dir), PoolIdentity(
            contract.head.version_id, sampling_params_digest(contract.params),
            getattr(args, "vllm_version", ""), install_digest(), contract.head.base_hash))
        job = dataclasses.replace(job, king_pool_path=str(pool.snapshot_path),
                                  king_pool_sha256=sha256_hex(pool.snapshot_path.read_bytes()))
    return dataclasses.replace(job, serve_mode=args.serve)


def _secret_schedule_salt(state_dir: str) -> str:
    """Read from an operator-owned path/env; never include the value in a job."""
    value = os.environ.get("SN120_LIQUID_SCHEDULE_SALT", "")
    if not value:
        path = Path(state_dir) / "schedule-salt"
        value = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    if not value:
        raise ConfigError("secret schedule mode needs SN120_LIQUID_SCHEDULE_SALT or state/schedule-salt")
    return value


def reveal_schedule_salt(state_dir: Path, old_head: str, new_head: str) -> None:
    """Record the retired head's secret only after that head is no longer live."""
    path = Path(state_dir) / "schedule-salt"
    if not path.exists() or not os.environ.get("SN120_LIQUID_SCHEDULE_SALT"):
        return
    salt = os.environ["SN120_LIQUID_SCHEDULE_SALT"]
    ledger = Path(state_dir) / "schedule-salt-reveals.jsonl"
    row = {"old_head": old_head, "new_head": new_head, "salt": salt, "revealed_at_utc": utc_now()}
    with ledger.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, sort_keys=True) + "\n")


def _signer_from_env():
    path = os.environ.get("SN120_LIQUID_SIGNING_KEY")
    if not path:
        return None
    from ..headfold import read
    raw = read(path)
    try:
        seed = bytes.fromhex(raw.decode("ascii").strip())
    except (ValueError, UnicodeDecodeError) as exc:
        raise ConfigError("SN120_LIQUID_SIGNING_KEY must name a 32-byte hex seed file") from exc
    if len(seed) != 32:
        raise ConfigError("liquid signing seed must be 32 bytes")
    return Ed25519Signer(seed)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.orchestrator", description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "status", "release-all"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--state-dir", required=True)
        if name in ("plan", "run"):
            cmd.add_argument("--queue", required=True, help="published queue JSON or read-only journal.jsonl copy")
            cmd.add_argument("--queue-format", choices=("public", "journal"), default="public")
            cmd.add_argument("--public-queue", help="digest pairing when --queue-format=journal")
            cmd.add_argument("--head", required=True, help="public head_now.json")
            cmd.add_argument("--contract", required=True, help="pinned public mining.json")
            cmd.add_argument("--irt-snapshot", required=True)
            cmd.add_argument("--block-hash", required=True)
            cmd.add_argument("--nodes", required=True, help="saved `lium ls --format json`; no implicit Lium call")
            cmd.add_argument("--cap", type=float, default=300.0)
            cmd.add_argument("--max-parallel", type=int, default=1)
            cmd.add_argument("--max-infra-attempts", type=int, default=3)
            cmd.add_argument("--serve", choices=("merged", "lora"), default="merged")
            cmd.add_argument("--king", choices=("own", "own1", "bank"), default="own")
            cmd.add_argument("--king-bank")
            cmd.add_argument("--decision-preset", choices=("prod", "sequential", "pooled"), default="prod")
            cmd.add_argument("--king-pool", action="store_true", help="opt into the public pooled-king rule change")
            cmd.add_argument("--schedule-salt-mode", choices=("none", "secret"), default="none")
            cmd.add_argument("--vllm-version", default="unspecified")
        if name in ("run", "release-all"):
            cmd.add_argument("--execute", action="store_true")
    return top


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    path = Path(args.state_dir)
    try:
        if args.command in ("plan", "run"):
            seats = _read_seats(args)
            limits = Limits(args.cap, args.max_parallel, max_infra_attempts=args.max_infra_attempts)
            nodes = parse_nodes(json.loads(Path(args.nodes).read_text()), secure_only=limits.secure_tier)
            plan = plan_costs(nodes, seats, limits)
            plan["order"] = [{"hotkey": s.hotkey, "uid": s.uid, "registration_block": s.registration_block, "batch_sha256": s.batch_sha256} for s in seats]
            plan["execute"] = args.command == "run" and args.execute
            if args.command == "run" and not args.execute:
                raise ConfigError("run refuses to rent without --execute")
            print(json.dumps(plan, sort_keys=True, indent=1))
            if args.command == "run":
                print(json.dumps(run_cli(args, seats), sort_keys=True))
            return 0
        control = Orchestrator(path / "orchestrator-state.json", signer=_signer_from_env())
        if args.command == "release-all":
            control = Orchestrator(path / "orchestrator-state.json", provider=CliProvider())
            control.release_all(execute=args.execute)
        print(json.dumps(control.state, sort_keys=True, indent=1))
        return 0
    except (ConfigError, InfraError) as exc:
        print(json.dumps({"error": type(exc).__name__, "reason": str(exc)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
