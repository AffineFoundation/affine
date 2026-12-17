"""Allow python -m tsarena.epoch from the repository root."""

from pathlib import Path

__path__.append(str(Path(__file__).parent / "tsarena"))
