"""Durable, injected liquid alerts. No network transport or production state."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .autoscaler import DEVOPS
from .orchestrator import utc_now


class AlertSink:
    """Append alerts before handing a copy to an optional operator notifier."""

    def __init__(self, directory: str | Path, *, notifier=None,
                 clock: Callable[[], float] = time.time):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.notifier = notifier
        self.clock = clock

    def emit(self, kind: str, *, pod_id: str = "", detail: Mapping[str, Any] | None = None) -> dict[str, Any]:
        record = {"at_utc": utc_now(self.clock), "event": kind, "pod_id": pod_id,
                  "to": DEVOPS, "detail": dict(detail or {})}
        with (self.directory / "notifications.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        if self.notifier is not None:
            callback = getattr(self.notifier, "notify", self.notifier)
            callback(dict(record))
        return record
