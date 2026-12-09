"""Durable, coordinator-driven leases for liquid workers.

The coordinator owns all remote I/O through an injected channel.  Workers only
read their per-GPU inbox and append messages to its outbox; no listening port,
credential, rental, journal, or production state is involved here.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import os
import re
import tempfile
import time
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Protocol

from ..errors import ConfigError, ContractError

from ..canonical import Record, canonical_json, sha256_hex
from .orchestrator import Limits, contract_head, seat_key, utc_now
from .schema import Job, ResultRecord
from .pooled import PoolSample, PoolSnapshot, TrustedKingPool, eligible_rows, write_snapshot

SCHEMA = "sn120-liquid-coordinator-v1"
MESSAGE_SCHEMA = "sn120-liquid-worker-message-v1"
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_.:-]+")
_TERMINAL = frozenset(("win", "lost", "invalid", "infra", "no_decision"))


class SshChannel(Protocol):
    """A coordinator-side SSH adapter; tests normally supply an in-memory fake."""

    def put_json(self, pod_id: str, path: str, document: Mapping[str, Any]) -> None: ...

    def put_bytes(self, pod_id: str, path: str, raw: bytes) -> None: ...

    def read_json(self, pod_id: str, path: str) -> Any: ...

    def read_bytes(self, pod_id: str, path: str) -> bytes | None: ...

    def remove(self, pod_id: str, path: str) -> None: ...


@dataclasses.dataclass(frozen=True)
class HttpPullConfig(Record):
    """Representation only: no HTTP client is implemented by this module."""

    enabled: bool = False
    approved: bool = False
    scoped_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.enabled and (not self.approved or not self.scoped_tokens
                             or any(not isinstance(token, str) or not token for token in self.scoped_tokens)):
            raise ConfigError("HTTP pull requires explicit approval and scoped tokens")


@dataclasses.dataclass(frozen=True)
class TransportConfig(Record):
    http_pull: HttpPullConfig = dataclasses.field(default_factory=HttpPullConfig)

    def __post_init__(self) -> None:
        # Validation is intentionally performed even when a caller constructs
        # the nested object through a non-dataclass mapping in the future.
        if not isinstance(self.http_pull, HttpPullConfig):
            raise ConfigError("invalid liquid transport configuration")


def worker_id(pod_id: str, gpu_idx: int) -> str:
    if (not isinstance(pod_id, str) or not pod_id or not _SAFE_COMPONENT.fullmatch(pod_id)
            or isinstance(gpu_idx, bool) or not isinstance(gpu_idx, int) or gpu_idx < 0):
        raise ConfigError("invalid liquid pod or GPU index")
    return f"{pod_id}:{gpu_idx}"


def _split_worker(value: str) -> tuple[str, int]:
    pod_id, separator, index = value.rpartition(":")
    if not separator or not index.isdecimal():
        raise ConfigError("invalid liquid worker id")
    return pod_id, int(index)


def _safe_path(root: PurePosixPath, worker: str, box: str, name: str) -> str:
    if box not in ("inbox", "outbox") or not _SAFE_COMPONENT.fullmatch(name) or name.startswith("."):
        raise ConfigError("unsafe liquid transport file name")
    path = root / worker / box / name
    if path.is_absolute() is False or ".." in path.parts:
        raise ConfigError("unsafe liquid transport root")
    return str(path)


class FileTransport:
    """Versioned JSON files under ``ROOT/WORKER/{inbox,outbox}/``.

    ``put_json`` is called only after lease state is durable. Missing outbox
    files are normal; malformed or unrelated messages are ignored on receive.
    """

    def __init__(self, ssh: SshChannel | None, *, remote_root: str = "/var/lib/sn120/liquid", observe_only: bool = False,
                 acknowledge: bool = False):
        self.ssh = ssh
        self.observe_only = observe_only
        self.acknowledge = acknowledge
        self.pool_sequences: dict[str, int] = {}
        root = PurePosixPath(remote_root)
        if not root.is_absolute() or ".." in root.parts:
            raise ConfigError("liquid remote root must be an absolute safe path")
        self.root = root
        self.sent: list[tuple[str, str, dict[str, Any]]] = []

    def _write(self, worker: str, box: str, name: str, document: Mapping[str, Any]) -> None:
        if self.observe_only and box == "inbox":
            raise ConfigError("a worker transport cannot write the coordinator inbox")
        pod_id, _ = _split_worker(worker)
        path = _safe_path(self.root, worker, box, name)
        payload = dict(document)
        # A fake channel can inspect calls even when no real SSH is supplied.
        self.sent.append((pod_id, path, payload))
        # A channel-free transport is a CPU fake; real workers always supply SSH.
        if self.ssh is not None:
            self.ssh.put_json(pod_id, path, payload)
        return path

    def send_input(self, lease: Mapping[str, Any], name: str, raw: bytes) -> None:
        if self.observe_only:
            raise ConfigError("a worker transport cannot write coordinator input")
        pod_id, _ = _split_worker(str(lease["worker_id"]))
        path = _safe_path(self.root, str(lease["worker_id"]), "inbox", f"{lease['lease_id']}-{name}")
        if self.ssh is None:
            raise ConfigError("coordinator input delivery needs an SSH channel")
        put = getattr(self.ssh, "put_bytes", None)
        if put is None:
            raise ConfigError("coordinator SSH channel cannot deliver private input bytes")
        put(pod_id, path, raw)

    def deliver_inputs(self, lease: Mapping[str, Any], job: Job) -> None:
        if self.observe_only:
            return  # local CPU bridge supplies the coordinator's input files

        for attribute, name in (("batch_path", "batch.json"),
                                ("irt_snapshot_path", "irt-snapshot.json"),
                                ("king_bank_path", "king-bank.json"),
                                ("king_pool_path", "king-pool.json")):
            value = getattr(job, attribute)
            if value:
                path = Path(value)
                if not path.is_file():
                    raise ConfigError(f"coordinator input is missing: {name}")
                self.send_input(lease, name, path.read_bytes())

    def send_lease(self, lease: Mapping[str, Any], job: Job, *, cancelled: bool = False) -> None:
        if not cancelled:
            self.deliver_inputs(lease, job)
        document = {"schema": MESSAGE_SCHEMA, "kind": "lease", "lease": dict(lease), "job": job.to_dict(),
                    "cancelled": cancelled}
        self._write(str(lease["worker_id"]), "inbox", f"{lease['lease_id']}.json", document)

    def read(self, worker: str) -> list[dict[str, Any]]:
        return self._read_box(worker, "outbox")

    def read_inbox(self, worker: str) -> list[dict[str, Any]]:
        return self._read_box(worker, "inbox")

    def _read_box(self, worker: str, box: str) -> list[dict[str, Any]]:
        if self.ssh is None:
            return []
        pod_id, _ = _split_worker(worker)
        # Listing is optional: a fake may implement exact reads only. Actual
        # files are then fetched independently; partial JSON is not a message.
        try:
            names = self.ssh.list_files(pod_id, str(self.root / worker / box))
        except AttributeError:
            names = ["messages.json"]
        documents = []
        for name in sorted(names):
            if not isinstance(name, str) or not _SAFE_COMPONENT.fullmatch(name) or not name.endswith(".json"):
                continue
            try:
                raw = self.ssh.read_json(pod_id, _safe_path(self.root, worker, box, name))
            except (OSError, ValueError, ContractError):
                continue
            if raw is None:
                continue
            if isinstance(raw, Mapping) and isinstance(raw.get("messages"), list):
                raw = raw["messages"]
            rows = raw if isinstance(raw, list) else [raw]
            documents.extend(dict(row, _transport_name=name) for row in rows if isinstance(row, Mapping))
        return documents

    def acknowledge_message(self, worker: str, message: Mapping[str, Any]) -> None:
        """Remove only a message already accepted and durably recorded."""
        name = message.get("_transport_name")
        if not self.acknowledge or not isinstance(name, str):
            return
        remove = getattr(self.ssh, "remove", None)
        if remove is None:
            raise ConfigError("acknowledged file transport requires SSH removal")
        pod_id, _ = _split_worker(worker)
        remove(pod_id, _safe_path(self.root, worker, "outbox", name))

    def heartbeat(self, worker: str, lease_id: str, *, progress: Mapping[str, Any] | None = None) -> None:
        self._write(worker, "outbox", f"{lease_id}-heartbeat.json",
                    {"schema": MESSAGE_SCHEMA, "kind": "heartbeat", "worker_id": worker,
                     "lease_id": lease_id, "progress": dict(progress or {})})

    def snapshot(self, worker: str, lease_id: str, snapshot: PoolSnapshot, sha256: str, *, sequence: int = 0) -> None:
        self._write(worker, "inbox", f"{lease_id}-pool-{sequence}.json",
                    {"schema": MESSAGE_SCHEMA, "kind": "king_pool_snapshot", "lease_id": lease_id,
                     "worker_id": worker, "sequence": sequence, "snapshot": snapshot.to_dict(), "sha256": sha256})

    def result(self, worker: str, lease_id: str, record: ResultRecord, *, king_rows=()) -> None:
        rows = list(king_rows)
        document = {"schema": MESSAGE_SCHEMA, "kind": "record", "worker_id": worker,
                    "lease_id": lease_id, "record": record.to_dict()}
        if rows:
            document["king_rows"] = rows
        self._write(worker, "outbox", f"{lease_id}-record.json", document)


class _LocalSshBridge:
    """Filesystem stand-in for the injected SSH channel in CPU-only tests."""
    def __init__(self, root: Path):
        self.root = root

    def put_json(self, pod_id, path, document):
        target = self.root / PurePosixPath(path).relative_to(self.root.as_posix())
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(canonical_json(document) + b"\n")
        os.replace(temporary, target)

    def read_json(self, pod_id, path):
        target = self.root / PurePosixPath(path).relative_to(self.root.as_posix())
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def put_bytes(self, pod_id, path, raw):
        target = self.root / PurePosixPath(path).relative_to(self.root.as_posix())
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, target)

    def list_files(self, pod_id, path):
        target = self.root / PurePosixPath(path).relative_to(self.root.as_posix())
        return [item.name for item in target.glob("*.json")] if target.is_dir() else []


class Coordinator:
    """Single-writer persistent lease engine with idempotent remote delivery."""

    def __init__(self, state_path: str | Path, *, transport: FileTransport | None = None,
                 limits: Limits = Limits(), lease_ttl_s: float = 900.0,
                 clock: Callable[[], float] = time.time, transport_config: TransportConfig = TransportConfig(),
                 pool: "CoordinatorPool | None" = None):
        if not isinstance(lease_ttl_s, (int, float)) or isinstance(lease_ttl_s, bool) or lease_ttl_s <= 0:
            raise ConfigError("liquid lease TTL must be positive")
        self.path = Path(state_path)
        self.transport = transport or FileTransport(None)
        self.limits = limits
        self.lease_ttl_s = float(lease_ttl_s)
        self.clock = clock
        self.transport_config = transport_config
        self.pool = pool
        self._pool_lock = threading.RLock()
        if pool is not None and getattr(self.transport, "ssh", None) is None:
            # LocalWorkerTransport shares a filesystem with this coordinator
            # only in CPU fakes; real remote transports must use SSH.
            transport.ssh = _LocalSshBridge(transport.local_root)
        if transport_config.http_pull.enabled:
            raise ConfigError("HTTP pull transport is not implemented; use coordinator SSH file transport")
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if state.get("schema") != SCHEMA or not isinstance(state.get("jobs"), dict) or not isinstance(state.get("leases"), dict):
                raise ConfigError("unrecognized liquid coordinator state")
            self.state = state
            for row in self.state["jobs"].values():
                if isinstance(row.get("pool_sequence"), int):
                    self.transport.pool_sequences[row["lease_id"]] = row["pool_sequence"]
        else:
            self.state = {"schema": SCHEMA, "head": "", "jobs": {}, "leases": {}, "results": {}, "sequence": 0}
        # Expiry is a state transition, not merely a filter at lease time.
        self.reconcile()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = canonical_json(self.state) + b"\n"
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=self.path.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
        os.replace(temporary, self.path)

    def _now(self) -> datetime.datetime:
        return datetime.datetime.fromtimestamp(self.clock(), datetime.timezone.utc)

    @staticmethod
    def _expires_at(now: datetime.datetime) -> str:
        return now.strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def _time(value: str) -> datetime.datetime:
        try:
            parsed = datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError) as exc:
            raise ConfigError("invalid liquid lease expiry") from exc
        return parsed.replace(tzinfo=datetime.timezone.utc)

    def _expired(self, row: Mapping[str, Any]) -> bool:
        return self._time(str(row["expires_at"])) <= self._now()

    def enqueue(self, job: Job, *, head: str | None = None) -> str:
        pinned_head = head or contract_head(job)
        if not pinned_head:
            raise ConfigError("liquid job must pin a head")
        if self.state["head"] and self.state["head"] != pinned_head:
            raise ConfigError("reconcile the head before enqueueing a different head")
        key = seat_key(job)
        row = self.state["jobs"].get(key)
        if row is not None and row["status"] in ("queued", "leased"):
            if row["head"] == pinned_head and row["job"] == job.to_dict():
                return key
            if row["status"] == "leased":
                self._retire(row, infra=False)
        self.state["head"] = self.state["head"] or pinned_head
        self.state["jobs"][key] = {
            "seat": key, "status": "queued", "order": self.state["sequence"],
            "job": job.to_dict(), "batch_sha256": job.batch_sha256, "head": pinned_head,
            "infra_attempts": 0, "lease_id": "", "worker_id": "", "progress": {},
        }
        self.state["sequence"] += 1
        self.save()
        return key

    def _cancel(self, row: Mapping[str, Any], status: str = "cancelled") -> None:
        lease_id = row.get("lease_id", "")
        lease = self.state["leases"].get(lease_id)
        if isinstance(lease, dict):
            lease["status"] = status
            try:
                self.transport.send_lease(lease, Job.from_dict(row["job"]), cancelled=True)
            except OSError:
                # State is the fence. Cancellation is best-effort, never a
                # reason to resurrect or duplicate a lease after an outage.
                pass

    def _retire(self, row: dict[str, Any], *, infra: bool) -> None:
        self._cancel(row)
        if infra:
            row["infra_attempts"] += 1
        row["status"] = "queued" if row["infra_attempts"] < self.limits.max_infra_attempts else "infra_exhausted"
        old_lease = row["lease_id"]
        self.transport.pool_sequences.pop(old_lease, None)
        row.pop("pool_sequence", None)
        row["lease_id"] = ""
        row["previous_worker"] = row["worker_id"]
        row["previous_lease"] = old_lease
        row["worker_id"] = ""
        row["progress"] = {}
        row.pop("expires_at", None)

    def reconcile(self) -> list[str]:
        changed = []
        for key, row in self.state["jobs"].items():
            if row["status"] == "leased" and self._expired(row):
                self._retire(row, infra=True)
                changed.append(key)
            elif row["status"] == "leased" and self.state["head"] and row["head"] != self.state["head"]:
                self._cancel(row, status="stale")
                row["status"] = "stale"
                row["lease_id"] = row["worker_id"] = ""
                row.pop("expires_at", None)
                changed.append(key)
        if changed:
            self.save()
        return changed

    def reconcile_head(self, head: str) -> list[str]:
        if not isinstance(head, str) or not head:
            raise ConfigError("liquid head must be nonempty")
        changed = []
        self.state["head"] = head
        for key, row in self.state["jobs"].items():
            if row["status"] == "terminal" and row["head"] != head:
                row["status"] = "stale"
                row["lease_id"] = row["worker_id"] = ""
                changed.append(key)
            elif row["status"] == "leased" and row["head"] != head:
                # A head fence is not an infrastructure failure. Keep it stale
                # until the caller installs the rebuilt immutable head/seed.
                self._cancel(row, status="stale")
                row["status"] = "stale"
                row["lease_id"] = row["worker_id"] = ""
                row.pop("expires_at", None)
                changed.append(key)
            elif row["status"] == "queued" and row["head"] != head:
                # Old jobs must be rebuilt with their new immutable head/seed.
                row["status"] = "stale"
                changed.append(key)
        if changed:
            self.save()
        return changed

    def lease(self, worker: str | None = None, *, pod_id: str | None = None, gpu_idx: int = 0) -> dict[str, Any] | None:
        if worker is None:
            if pod_id is None:
                raise ConfigError("lease needs a worker or pod id")
            worker = worker_id(pod_id, gpu_idx)
        _split_worker(worker)
        self.reconcile()
        if any(row["status"] == "leased" and row["worker_id"] == worker for row in self.state["jobs"].values()):
            return None
        candidates = [row for row in self.state["jobs"].values()
                      if row["status"] == "queued" and row["head"] == self.state["head"]
                      and (not row["job"].get("worker_affinity") or row["job"].get("worker_affinity") == worker)]
        if not candidates:
            return None
        row = min(candidates, key=lambda value: (value["order"], value["seat"]))
        self.state["sequence"] += 1
        lease_id = sha256_hex(canonical_json({
            "coordinator": SCHEMA, "sequence": self.state["sequence"],
            "seat": row["seat"], "worker_id": worker,
            "batch_sha256": row["batch_sha256"], "head": row["head"],
        }))
        expiry = self._expires_at(self._now() + datetime.timedelta(seconds=self.lease_ttl_s))
        lease = {"lease_id": lease_id, "worker_id": worker, "seat": row["seat"],
                 "batch_sha256": row["batch_sha256"], "head": row["head"],
                 "status": "leased", "expires_at": expiry, "heartbeats": 0}
        # Save first: an SSH failure can be retried without a second valid lease.
        self.state["leases"][lease_id] = lease
        row.update(status="leased", lease_id=lease_id, worker_id=worker, expires_at=expiry, progress={})
        self.save()
        try:
            self.transport.send_lease(lease, Job.from_dict(row["job"]))
        except (OSError, ConfigError) as exc:
            self.last_delivery_error = str(exc)
            # Delivery failure is infrastructure, and the lease is immediately
            # fenced so a delayed worker cannot settle it.
            self._retire(row, infra=True)
            self.save()
            return None
        return dict(lease)

    def pod_disappeared(self, pod_id: str) -> list[str]:
        """Fence an observed vanished pod's leases; billing remains unknown."""
        if not pod_id or "/" in pod_id:
            raise ConfigError("invalid liquid pod id")
        requeued = []
        for key, row in self.state["jobs"].items():
            if row["status"] != "leased" or row["worker_id"].split(":", 1)[0] != pod_id:
                continue
            self._retire(row, infra=True)
            requeued.append(key)
        if requeued:
            self.save()
        return requeued

    def _active(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        lease_id = message.get("lease_id")
        lease = self.state["leases"].get(lease_id) if isinstance(lease_id, str) else None
        if not isinstance(lease, dict) or lease.get("status") != "leased":
            return None
        row = self.state["jobs"].get(lease["seat"])
        if row is None or row.get("status") != "leased" or row.get("lease_id") != lease_id:
            return None
        if message.get("worker_id") != lease["worker_id"] or self._expired(row):
            self.reconcile()
            return None
        return row

    def heartbeat(self, message: Mapping[str, Any]) -> bool:
        if message.get("schema") != MESSAGE_SCHEMA or message.get("kind") != "heartbeat":
            return False
        row = self._active(message)
        if row is None:
            return False
        lease = self.state["leases"][row["lease_id"]]
        expiry = self._expires_at(self._now() + datetime.timedelta(seconds=self.lease_ttl_s))
        progress = message.get("progress", {})
        if not isinstance(progress, Mapping):
            return False
        row["expires_at"] = lease["expires_at"] = expiry
        row["progress"] = dict(progress)
        row["last_heartbeat_utc"] = utc_now(self.clock)
        lease["heartbeats"] += 1
        self.save()
        return True

    @staticmethod
    def _record_matches(record: ResultRecord, job: Job, row: Mapping[str, Any]) -> bool:
        return (record.runner_id == job.runner_id and record.batch_sha256 == job.batch_sha256
                and record.hotkey == job.hotkey and record.uid == job.uid
                and record.registration_block == job.registration_block
                and record.head_version_id == row["head"] and record.round_seed == job.round_seed
                and record.block_hash == job.block_hash and record.smoke_overrides == job.smoke_overrides)

    def receive(self, message: Mapping[str, Any]) -> bool:
        if message.get("schema") != MESSAGE_SCHEMA or message.get("kind") != "record":
            return False
        row = self._active(message)
        if row is None:
            return False
        try:
            record = ResultRecord.from_dict(message.get("record"))
            job = Job.from_dict(row["job"])
        except (TypeError, ValueError, KeyError, ContractError):
            return False
        if record.status not in _TERMINAL or not self._record_matches(record, job, row):
            return False
        if not isinstance(message.get("king_rows", ()), (list, tuple)):
            return False
        lease_id = row["lease_id"]
        self._cancel(row, status="settled")
        row["status"] = "terminal"
        # King rows are protocol evidence, not an extension to ResultRecord.
        self.state["results"][row["seat"]] = {"lease_id": lease_id, "record": record.to_dict(),
                                               "king_rows": list(message.get("king_rows", ())),
                                               "received_at": utc_now(self.clock)}
        self.save()
        return True

    def exchange_pool(self, message: Mapping[str, Any]) -> bool:
        if (self.pool is None or message.get("schema") != MESSAGE_SCHEMA
                or message.get("kind") != "king_pool"):
            return False
        row = self._active(message)
        sequence = message.get("sequence")
        if (row is None or not isinstance(message.get("rows"), (list, tuple))
                or isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0):
            return False
        with self._pool_lock:
            last = self.transport.pool_sequences.get(row["lease_id"], -1)
            if sequence != last + 1:
                return False
            pod_id, _ = _split_worker(row["worker_id"])
            try:
                rows = tuple(PoolSample.from_json(canonical_json(item)) for item in message["rows"])
                job = Job.from_dict(row["job"])
                if job.decision.preset != "pooled" or any(
                        row.runner_id != job.runner_id or row.head_hash != self.pool.head
                        or row.pod_id != pod_id or row.source != "local" or row.serve_mode != "merged"
                        for row in rows):
                    return False
                raw = self.pool.exchange(rows)
                snapshot = PoolSnapshot.from_json(raw)
            except (ConfigError, ContractError, TypeError, ValueError):
                return False
            self.transport.pool_sequences[row["lease_id"]] = sequence
            row["pool_sequence"] = sequence
            # Keep admitted measurements outside worker RAM. An expired lease
            # must not erase evidence already included in peer king means.
            row["pool_rows"] = row.get("pool_rows", []) + [sample.to_dict() for sample in rows]
            lease_snapshot = self.pool.store.directory.parent / "lease-snapshots" / f"{row['lease_id']}-{sequence}.json"
            lease_snapshot.parent.mkdir(parents=True, exist_ok=True)
            temporary = lease_snapshot.with_suffix(".tmp")
            temporary.write_bytes(raw)
            os.replace(temporary, lease_snapshot)
            row["pool_snapshot_path"] = str(lease_snapshot)
            row["pool_snapshot_sha256"] = sha256_hex(raw)
            self.save()  # fence the sequence before publishing its response
            self.transport.snapshot(row["worker_id"], row["lease_id"], snapshot, sha256_hex(raw), sequence=sequence)
            return True

    def poll(self, worker: str | None = None) -> int:
        self.reconcile()
        workers = [worker] if worker is not None else sorted({row["worker_id"] for row in self.state["jobs"].values()
                                                               if row["worker_id"]})
        accepted = 0
        for name in workers:
            for message in self.transport.read(name):
                if self.heartbeat(message) or self.exchange_pool(message) or self.receive(message):
                    accepted += 1
                    self.transport.acknowledge_message(name, message)
        return accepted


class WorkerLoop:
    """A pod-local lease/drain loop; it never contacts the coordinator itself."""

    def __init__(self, transport: FileTransport, *, pod_id: str, gpu_idx: int):
        self.transport = transport
        self.worker = worker_id(pod_id, gpu_idx)
        self._heartbeats: dict[str, int] = {}
        self._cancelled: set[str] = set()
        self.king_rows: dict[str, tuple[dict[str, Any], ...]] = {}
        self._completed: set[str] = set()
        self._failed: set[str] = set()
        self._active_lease = ""

    def _heartbeat_loop(self, lease_id: str, stop, interval: float, progress: Mapping[str, Any]) -> None:
        while not stop.wait(interval):
            if self._active_lease != lease_id or lease_id in self._cancelled:
                return
            self.transport.heartbeat(self.worker, lease_id, progress={"running": True, **progress})

    def _process(self, process, job: Job, lease: Mapping[str, Any], *, heartbeat_s: float,
                 progress: Mapping[str, Any] | None = None) -> None:
        lease_id = str(lease["lease_id"])
        self._active_lease = lease_id
        # Acceptance is observable immediately, before fetch, admission or model
        # loading can occupy the runner for longer than the lease TTL.
        self.transport.heartbeat(self.worker, lease_id, progress={"running": True, **dict(progress or {})})
        stop = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat_loop,
                                     args=(lease_id, stop, heartbeat_s, dict(progress or {})), daemon=True)
        heartbeat.start()
        try:
            result = process(job, lease)
            if result is None and job.execution_role == "king":
                # Measurement-only leases complete without synthesizing a miner result.
                self.transport.heartbeat(self.worker, lease_id, progress={"running": False, "completed": True})
                self._completed.add(lease_id)
            else:
                record = result if isinstance(result, ResultRecord) else ResultRecord.from_dict(result)
                self.transport.result(self.worker, lease_id, record, king_rows=self.king_rows.pop(lease_id, ()))
                self._completed.add(lease_id)
        except BaseException:
            self._failed.add(lease_id)
            raise
        finally:
            stop.set()
            heartbeat.join()
            self._active_lease = ""

    def drain(self, *, process: Callable[[Job, Mapping[str, Any]], ResultRecord | Mapping[str, Any] | None] | None = None,
              heartbeat_s: float = 30.0) -> int:
        """Read inbox messages and emit a heartbeat/result for each active lease.

        An injected processor represents the runner. If omitted, the caller's
        existing runner may write the record; this method still heartbeats it.
        """
        leased = 0
        if self._active_lease:
            lease_id = self._active_lease
            self.transport.heartbeat(self.worker, lease_id, progress={"running": True})
            return 1
        for document in self.transport.read_inbox(self.worker):
            if document.get("schema") != MESSAGE_SCHEMA or document.get("kind") != "lease":
                continue
            if document.get("cancelled"):
                lease = document.get("lease") or {}
                if isinstance(lease, Mapping) and isinstance(lease.get("lease_id"), str):
                    self._cancelled.add(lease["lease_id"])
                    if self._active_lease == lease["lease_id"]:
                        self._active_lease = ""
                continue
            lease, raw_job = document.get("lease"), document.get("job")
            if not isinstance(lease, Mapping) or lease.get("worker_id") != self.worker:
                continue
            lease_id = lease.get("lease_id")
            if (not isinstance(lease_id, str) or not lease_id or lease_id in self._cancelled
                    or lease_id in self._completed or lease_id in self._failed):
                continue
            job = Job.from_dict(raw_job)
            heartbeats = self._heartbeats.get(lease_id, 0)
            self.transport.heartbeat(self.worker, lease_id, progress={"heartbeat": heartbeats + 1})
            self._heartbeats[lease_id] = heartbeats + 1
            leased += 1
            if process is not None:
                self._process(process, job, lease, heartbeat_s=heartbeat_s)
        return leased

    def run_once(self, process: Callable[[Job, Mapping[str, Any]], ResultRecord | Mapping[str, Any] | None] | None = None,
                 *, heartbeat_s: float = 30.0) -> int:
        return self.drain(process=process, heartbeat_s=heartbeat_s)

    def run(self, process: Callable[[Job, Mapping[str, Any]], ResultRecord | Mapping[str, Any] | None], *,
            poll_s: float = 30.0, sleep: Callable[[float], None] = time.sleep, heartbeat_s: float = 30.0,
            should_drain: Callable[[], bool] = lambda: False) -> None:
        """Block on local inbox files; coordinator SSH supplies all remote I/O."""
        if poll_s <= 0 or heartbeat_s <= 0:
            raise ConfigError("liquid worker poll and heartbeat intervals must be positive")
        while not should_drain():
            self.run_once(process, heartbeat_s=heartbeat_s)
            sleep(poll_s)


class LocalWorkerTransport(FileTransport):
    """Worker's local view of the same files fetched by coordinator SSH."""
    def __init__(self, root: str | Path):
        self.local_root = Path(root)
        super().__init__(None, observe_only=True)
        self.root = PurePosixPath(self.local_root.as_posix())

    def _write(self, worker: str, box: str, name: str, document: Mapping[str, Any]) -> None:
        path = Path(_safe_path(self.root, worker, box, name))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(canonical_json(document) + b"\n")
        os.replace(temporary, path)

    def _read_box(self, worker: str, box: str) -> list[dict[str, Any]]:
        directory = self.local_root / worker / box
        documents = []
        for path in sorted(directory.glob("*.json")) if directory.is_dir() else ():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # atomic renames normally prevent partial reads
            if isinstance(raw, Mapping):
                documents.append(raw)
        return documents

    def snapshot(self, worker: str, lease_id: str, snapshot: PoolSnapshot, sha256: str, *, sequence: int = 0) -> None:
        self._write(worker, "inbox", f"{lease_id}-pool-{sequence}.json",
                    {"schema": MESSAGE_SCHEMA, "kind": "king_pool_snapshot", "lease_id": lease_id,
                     "worker_id": worker, "sequence": sequence, "snapshot": snapshot.to_dict(), "sha256": sha256})

    def publish(self, worker: str, lease_id: str, rows: tuple[PoolSample, ...],
                exchange: Callable[[tuple[PoolSample, ...]], PoolSnapshot | bytes]) -> bytes:
        raw = exchange(rows)
        snapshot = PoolSnapshot.from_json(raw) if isinstance(raw, bytes) else raw
        # This file crosses coordinator SSH only as opaque canonical bytes;
        # the coordinator never needs a shell or listening port on the worker.
        return raw if isinstance(raw, bytes) else canonical_json(snapshot.to_dict()) + b"\n"


class CoordinatorPool:
    """Head-scoped trusted merge and canonical snapshot publication."""
    def __init__(self, root: str | Path, identity, *, outlier_sigma: float = 3.0):
        self.store = TrustedKingPool(Path(root), identity, outlier_sigma=outlier_sigma)
        self.head = identity.head_hash
        self.snapshot_path = self.store.directory / "snapshot.json"
        if not self.snapshot_path.exists():
            from .pooled import PoolSnapshot
            write_snapshot(PoolSnapshot(identity.head_hash, ()), self.snapshot_path)

    def exchange(self, rows: tuple[PoolSample, ...]) -> bytes:
        if rows:
            pod_id, runner_id = rows[0].pod_id, rows[0].runner_id
            if any(row.pod_id != pod_id or row.runner_id != runner_id for row in rows):
                raise ConfigError("one pool exchange cannot mix pod or runner identities")
            with self.store.lock:
                self.store.publish(rows, pod_id=pod_id, runner_id=runner_id)
        # Return exactly the filtered bytes that the trusted store hashed.
        return self.snapshot_path.read_bytes()

    def seed(self, crown: list[PoolSample], confirmation: list[PoolSample]) -> None:
        # Confirmation adapter is intentionally injected; this class never
        # opens prod state, takes a journal lock or starts another writer.
        self.store.seed(crown, confirmation)
