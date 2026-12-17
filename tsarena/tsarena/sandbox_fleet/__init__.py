"""Multi-host Lium SWE sandbox fleet (AFF-221).

Components:
  - ``daemon.py``: standalone per-pod sandbox daemon (ContainerManager + DockerCLI + HTTP).
  - ``lium.py``: LiumCLI adapter, access/tunnel abstractions, and secret redaction.
  - ``provisioner.py``: node ranking, concurrent rental, pipelined bootstrap, state & reconcile.
  - ``transport.py``: pluggable pod HTTP transport (aiohttp / stdlib / in-memory).
  - ``router.py``: HRW image-affinity router, burst-aware placement, priority queue & preemption.
  - ``client.py``: async SandboxFleetClient for eval boxes and generator.
  - ``cli.py``: operator CLI (rank, up, status, scale, down, reconcile).
"""

from __future__ import annotations

__all__ = [
    "daemon",
]
