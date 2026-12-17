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

from .client import SandboxFleetClient
from .daemon import (
    AdmissionDeniedError,
    ContainerManager,
    ContainerSecurityConfig,
    DaemonConfig,
    DockerCLI,
)
from .lium import LiumCLI, PortForwardAccessProvider, PublicPortAccessProvider, redact_text
from .provisioner import (
    CapacityEstimate,
    FleetProvisioner,
    PodRecord,
    PodState,
    ProvisionerConfig,
    RankedNode,
    estimate_node_capacity,
    rank_nodes,
)
from .router import (
    AcquireTimeoutError,
    ExecResult,
    FleetRouter,
    PodHealthStatus,
    PreemptedError,
    RouterConfig,
    SandboxFleetError,
    SandboxHandle,
    SandboxLost,
    assign_image_replicas,
    hrw_rank_pods,
    pod_image_shards,
)
from .transport import (
    AiohttpTransport,
    InMemoryDaemonTransport,
    PodTransport,
    StdlibHTTPTransport,
    TransportError,
)

__all__ = [
    "AcquireTimeoutError",
    "AdmissionDeniedError",
    "AiohttpTransport",
    "CapacityEstimate",
    "ContainerManager",
    "ContainerSecurityConfig",
    "DaemonConfig",
    "DockerCLI",
    "ExecResult",
    "FleetProvisioner",
    "FleetRouter",
    "InMemoryDaemonTransport",
    "LiumCLI",
    "PodHealthStatus",
    "PodRecord",
    "PodState",
    "PodTransport",
    "PortForwardAccessProvider",
    "PreemptedError",
    "ProvisionerConfig",
    "PublicPortAccessProvider",
    "RankedNode",
    "RouterConfig",
    "SandboxFleetClient",
    "SandboxFleetError",
    "SandboxHandle",
    "SandboxLost",
    "StdlibHTTPTransport",
    "TransportError",
    "assign_image_replicas",
    "estimate_node_capacity",
    "hrw_rank_pods",
    "pod_image_shards",
    "rank_nodes",
    "redact_text",
]
