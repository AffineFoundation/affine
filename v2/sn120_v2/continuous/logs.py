"""Append-only, fsynced draw logs with explicit rotation and replay parsing."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..canonical import canonical_json

FILES = re.compile(r"^draws-(\d{6})\.jsonl$")


class DrawLog:
    def __init__(self, root: str | Path, rotate_bytes: int = 64 * 1024 * 1024):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rotate_bytes = rotate_bytes
        existing = self.files()
        self.index = int(existing[-1].stem.split("-")[1]) if existing else 0
        self.path = existing[-1] if existing else self.root / "draws-000000.jsonl"
        self.handle = self.path.open("ab", buffering=0)
        self.rows = 0

    def files(self) -> list[Path]:
        return sorted((path for path in self.root.iterdir() if FILES.match(path.name)), key=lambda path: path.name) if self.root.exists() else []

    def append(self, row: dict) -> None:
        raw = canonical_json(row) + b"\n"
        if self.handle.tell() and self.handle.tell() + len(raw) > self.rotate_bytes:
            self.handle.close()
            self.index += 1
            self.path = self.root / f"draws-{self.index:06d}.jsonl"
            self.handle = self.path.open("xb", buffering=0)
        self.handle.write(raw)
        os.fsync(self.handle.fileno())
        self.rows += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self) -> None:
        self.handle.close()


def read_draws(root: str | Path) -> list[dict]:
    root = Path(root)
    files = sorted((path for path in root.iterdir() if FILES.match(path.name)), key=lambda path: path.name)
    if [int(path.stem.split("-")[1]) for path in files] != list(range(len(files))):
        raise ValueError("draw log rotation has a gap")
    rows = []
    for path in files:
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raise ValueError("torn final draw record")
        rows.extend(json.loads(line) for line in raw.splitlines())
    return rows
