"""Allow ``python -m tsarena.tsarena.sandbox_fleet`` and ``python -m tsarena.sandbox_fleet``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
