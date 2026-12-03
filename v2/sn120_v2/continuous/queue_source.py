"""Public-queue adapter: the production journal is never opened or pulled."""
from __future__ import annotations

import json

from ..canonical import is_sha256
from ..errors import ConfigError, VerifyError
from ..queue import waiting
from ..types import FrozenBatch, QueueEntry, Registration
from .isolation import ReadOnlyStore


def public_queue(snapshot: dict) -> list[QueueEntry]:
    """Rebuild the site's full ordered line, including held/demoted/front flags.

    ``queue.line`` is the selected source, not the 50-row ``queue.next`` preview.
    Valid-file verdicts are advisory; the miner object is checked and frozen
    again at intake. The snapshot has no registered_at; that optional field is
    zero and squat trimming therefore cannot invent a demotion.
    """
    try:
        rows = snapshot["queue"]["line"]
        verdicts = {row["hotkey"]: row for row in snapshot["queue"]["files"]["verdicts"]}
    except (KeyError, TypeError) as exc:
        raise VerifyError("public snapshot does not contain the full queue") from exc
    line = []
    for position, row in enumerate(rows):
        if row["position"] != position:
            raise VerifyError("public queue is not in published order")
        reg = Registration(int(row["uid"]), row["hotkey"], int(row["registration_block"]))
        verdict = verdicts.get(reg.hotkey, {})
        if verdict.get("file_valid") and verdict.get("batch_sha256"):
            if not is_sha256(verdict["batch_sha256"]):
                raise VerifyError("public queue has an invalid batch hash")
        line.append(QueueEntry(reg, front=bool(row.get("front")), demoted=bool(row.get("demoted")), held=bool(row.get("held"))))
    assert [entry.reg.key for entry in waiting({entry.reg.key: entry for entry in line})] == [entry.reg.key for entry in line]
    return line


class PublicQueueSource:
    """Fetch only the named public JSON snapshot and private miner batch objects."""
    def __init__(self, store, snapshot_key: str = "public/mining.json"):
        self.store = ReadOnlyStore(store)
        self.snapshot_key = snapshot_key

    def read(self) -> list[QueueEntry]:
        return public_queue(json.loads(self.store.get(self.snapshot_key)))

    def batch(self, hotkey: str) -> tuple[bytes, str]:
        key = f"private/ff/v1/miners/{hotkey}/batch.json"
        raw = self.store.get(key)
        from ..canonical import sha256_hex
        return raw, sha256_hex(raw)
