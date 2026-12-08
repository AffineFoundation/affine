"""One pod GPU's local inbox/outbox runner lease loop.

The coordinator supplies the job by SSH. No credentials, inbound network
service, prod journal access, or signer is needed on the worker.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from ..canonical import canonical_json, file_sha256, sha256_hex
from ..errors import ConfigError
from .coordinator import LocalWorkerTransport, WorkerLoop
from .orchestrator import remote_job
from .pooled import PoolSample
from .runner import LiquidRunner, cleanup
from .schema import Job


def process_job(job: Job, work: Path, *, pool_exchange=None):
    return LiquidRunner(job, work, pool_exchange=pool_exchange).run()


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


def localized_job(job: Job, root: Path, lease_id: str) -> Job:
    inputs = root / "inputs"
    local = remote_job(job, remote_work=str(inputs))
    if file_sha256(local.batch_path) != job.batch_sha256:
        raise ConfigError("leased batch bytes do not match the dispatched digest")
    for name in (local.irt_snapshot_path, local.king_bank_path, local.king_pool_path):
        if name and not Path(name).is_file():
            raise ConfigError("a leased auxiliary input was not delivered")
    if job.king_pool_path and sha256_hex(Path(local.king_pool_path).read_bytes()) != job.king_pool_sha256:
        raise ConfigError("leased king pool input digest differs from its job")
    return local


def run(root: Path, worker_name: str, *, poll_s: float = 30.0, sleep=time.sleep,
        should_drain=lambda: False, processor=process_job) -> None:
    transport = LocalWorkerTransport(root)
    loop = WorkerLoop(transport, pod_id=worker_name.rsplit(":", 1)[0], gpu_idx=int(worker_name.rsplit(":", 1)[1]))
    work = root / worker_name / "work"
    work.mkdir(parents=True, exist_ok=True)

    def process(job: Job, lease):
        lease_id = lease["lease_id"]
        lease_work = work / lease_id
        lease_work.mkdir(parents=True, exist_ok=True)
        job_path = lease_work / "job.json"
        job = localized_job(job, root, lease_id)
        job_path.write_bytes(job.to_json() + b"\n")
        record_path = lease_work / "record.json"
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
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                snapshot_path = root / worker_name / "inbox" / f"{lease_id}-pool-{current}.json"
                if snapshot_path.exists():
                    message = read_snapshot_envelope(snapshot_path, lease_id, current)
                    sequence += 1
                    return message
                sleep(0.1)
            raise ConfigError("timed out waiting for a coordinator king pool snapshot")

        runner_processor = (lambda received, directory: processor(received, directory, pool_exchange=exchange))
        try:
            record = runner_processor(job, lease_work) if job.decision.preset == "pooled" else processor(job, lease_work)
        except Exception:
            # Leave the lease and job available for diagnosis; the coordinator
            # expiry fence retries it on a fresh worker without duplicating results.
            raise
        rows = []
        for path in sorted((lease_work / "king_pool").glob("*/*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(PoolSample.from_json(line).to_dict())
        loop.king_rows[lease_id] = tuple(rows)
        from .runner import cleanup
        from .schema import write_result
        write_result(record, record_path)
        cleanup(lease_work, keep=record_path)
        return record

    loop.run(process, poll_s=poll_s, sleep=sleep, should_drain=should_drain)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.worker", description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--worker", default=os.environ.get("SN120_LIQUID_WORKER", ""))
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    worker = args.worker or root.name.replace("gpu-", f"{os.environ.get('SN120_LIQUID_POD_ID', 'local-pod')}:")
    if not args.worker and "SN120_LIQUID_POD_ID" not in os.environ:
        raise ConfigError("SN120_LIQUID_POD_ID or --worker=pod_id:gpu_idx is required")
    run(root, worker, poll_s=args.poll_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
