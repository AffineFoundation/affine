"""Small liquid coordinator composition; no production writer or journal lock.

Jobs are prepared on the control host and leased by the existing SSH
``Coordinator``. Terminal records are verified with the existing pooled crown
recomputation, countersigned into a separate audit ledger, and turned into
proposals. The existing hourly assessment writer remains the only weight path.
"""
from __future__ import annotations

import dataclasses
import os
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..canonical import sha256_hex
from ..errors import InfraError
from .coordinator import Coordinator, CoordinatorPool, FileTransport
from .orchestrator import Orchestrator, contract_head, seat_key
from .schema import Job


class LiquidRuntime:
    """One explicit synchronous pass over the small coordinator.

    All external I/O remains in the injected ``Coordinator.transport`` and
    ``Orchestrator.signer``. There is no loop, rental, R2/chain connection,
    journal write, or weight setter here.
    """

    def __init__(self, state_dir: str | Path, *, transport: FileTransport,
                 pool: CoordinatorPool, signer, clock, lease_ttl_s: float = 900.0):
        self.directory = Path(state_dir)
        self.transport = transport
        self.coordinator = Coordinator(
            self.directory / "coordinator.json", transport=transport,
            pool=pool, clock=clock, lease_ttl_s=lease_ttl_s,
        )
        self.audit = Orchestrator(
            self.directory / "audit-state.json", signer=signer, clock=clock,
        )
        self.lock = threading.RLock()

    def enqueue(self, jobs: Sequence[Job]) -> list[str]:
        with self.lock:
            for job in jobs:
                self.audit.state["jobs"].setdefault(seat_key(job), {
                    "seat": job.to_dict(), "status": "queued", "infra_attempts": 0,
                    "runner_id": None, "pod_id": None,
                })
            self.audit.save()
            return [self.coordinator.enqueue(job) for job in jobs]

    def lease(self, worker: str) -> Mapping[str, Any] | None:
        with self.lock:
            lease = self.coordinator.lease(worker)
            if lease is None:
                return None
            row = self.coordinator.state["jobs"][lease["seat"]]
            audit = self.audit.state["jobs"][lease["seat"]]
            audit.update(status="running", runner_id=row["job"]["runner_id"], pod_id=worker.split(":", 1)[0])
            self.audit.save()
            return lease

    def _expected(self, row: Mapping[str, Any], record) -> Job:
        expected = Job.from_dict(row["job"])
        pool_path = row.get("pool_snapshot_path")
        pool_sha = row.get("pool_snapshot_sha256")
        if expected.decision.preset == "pooled" and pool_sha != record.king_pool_sha256:
            if pool_sha is not None:
                raise InfraError("liquid result used a pooled snapshot newer than its last lease exchange")
            pool_path, pool_sha = expected.king_pool_path, record.king_pool_sha256
        if expected.decision.preset == "pooled":
            if not pool_path or not Path(pool_path).is_file() or sha256_hex(Path(pool_path).read_bytes()) != pool_sha:
                raise InfraError("liquid coordinator has no verified pooled snapshot for this record")
            expected = dataclasses.replace(
                expected, king_pool_path=pool_path, king_pool_sha256=pool_sha)
        return expected

    def settle(self) -> list[dict[str, Any]]:
        with self.lock:
            pending = [(key, row) for key, row in self.coordinator.state["jobs"].items()
                       if row["status"] == "terminal" and self.audit.state["jobs"][key].get("status") == "running"]
            accepted = []
            self.audit.state["head"] = self.coordinator.state["head"]
            self.coordinator._pool_lock.acquire()
            try:
                for key, row in pending:
                    result = self.coordinator.state["results"][key]
                    from .schema import ResultRecord
                    record = ResultRecord.from_dict(result["record"])
                    audit = self.audit.state["jobs"][key]
                    audit.update(status="running", runner_id=record.runner_id,
                                 pod_id=record.king_pool_metadata.get("pod_id", ""))
                    try:
                        accepted.append(self.audit.collect(record, self._expected(row, record)))
                    except Exception:
                        audit["status"] = "verification_failed"
                        self.audit.save()
                        raise
            finally:
                self.coordinator._pool_lock.release()
            return accepted

    def poll(self, worker: str | None = None) -> dict[str, int]:
        with self.lock:
            messages = self.coordinator.poll(worker)
            accepted = len(self.settle())
            return {"messages": messages, "records": accepted}

    def run_once(self, workers: Sequence[str]) -> dict[str, int]:
        leased = sum(self.lease(worker) is not None for worker in workers)
        polled = self.poll()
        return {"leases": leased, **polled}
