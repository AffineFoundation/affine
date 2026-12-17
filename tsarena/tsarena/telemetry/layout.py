"""Single authoritative R2 key layout for SN120 v2 public telemetry.

Both ``publisher.py`` and ``llms_txt.py`` read ``TELEMETRY_ENDPOINTS`` and
``KEY_LAYOUT`` from this module. Never hardcode telemetry R2 keys elsewhere.

Conventions reused from ``v2/sn120_v2/layout.py`` and ``v2/sn120_v2/r2_names.py``:
- All public telemetry lives under ``public/`` (never ``private/`` or ``pending/``).
- ``public/llms.txt`` matches ``v2/sn120_v2/layout.py:LLMS_TXT``.
- Path components are strictly validated against ``[A-Za-z0-9][A-Za-z0-9._-]*``
  to prevent directory traversal or zone escapes.
- Public base URL is configured via ``SN120_PUBLIC_URL`` (default ``https://affine.io``).
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Mapping

# ---------------------------------------------------------------------------
# Public base URL & R2 environment variable names (reused from sn120_v2)
# ---------------------------------------------------------------------------
PUBLIC_BASE_URL_ENV = "SN120_PUBLIC_URL"
DEFAULT_PUBLIC_BASE_URL = "https://affine.io"

R2_ENV_PRIMARY: dict[str, str] = {
    "endpoint": "SN120_R2_ENDPOINT",
    "bucket": "SN120_R2_BUCKET",
    "access_key_id": "SN120_R2_ACCESS_KEY_ID",
    "secret_access_key": "SN120_R2_SECRET_ACCESS_KEY",
    "prefix": "SN120_R2_PREFIX",
}

R2_ENV_PLAIN_FALLBACKS: dict[str, str] = {
    "endpoint": "R2_ENDPOINT",
    "bucket": "R2_BUCKET",
    "access_key_id": "R2_ACCESS_KEY_ID",
    "secret_access_key": "R2_SECRET_ACCESS_KEY",
}

R2_ACCOUNT_ID_ENV = "R2_ACCOUNT_ID"
R2_ACCOUNT_ENDPOINT_TEMPLATE = "https://{account}.r2.cloudflarestorage.com"

# ---------------------------------------------------------------------------
# Content-Type & Cache-Control conventions
# ---------------------------------------------------------------------------
CONTENT_TYPE_JSON = "application/json; charset=utf-8"
CONTENT_TYPE_JSONL = "application/x-ndjson; charset=utf-8"
CONTENT_TYPE_TEXT = "text/plain; charset=utf-8"
CONTENT_TYPE_BINARY = "application/octet-stream"

CACHE_CONTROL_LIVE = "public, max-age=5"
CACHE_CONTROL_IMMUTABLE = "public, max-age=31536000, immutable"

# ---------------------------------------------------------------------------
# Key validation
# ---------------------------------------------------------------------------
_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
PUBLIC_PREFIX = "public/"
TELEMETRY_PREFIX = "public/telemetry/"


def safe_key_part(value: object, *, label: str = "component") -> str:
    """Validate a single R2 path segment (no slashes, dot-paths, or control chars)."""
    text = str(value)
    if not text or text in (".", "..") or not _PART_RE.fullmatch(text):
        raise ValueError(f"unsafe R2 key {label}: {text!r}")
    return text


def get_public_base_url(environ: Mapping[str, str] | None = None) -> str:
    """Resolve the public base URL from ``SN120_PUBLIC_URL`` (default ``https://affine.io``)."""
    env = os.environ if environ is None else environ
    raw = (env.get(PUBLIC_BASE_URL_ENV) or DEFAULT_PUBLIC_BASE_URL).strip().rstrip("/")
    if not raw.startswith(("https://", "http://")):
        raise ValueError(f"{PUBLIC_BASE_URL_ENV} must start with http:// or https://")
    return raw


# ---------------------------------------------------------------------------
# Authoritative R2 key layout registry
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class EndpointSpec:
    """Metadata and key template for one public SN120 v2 telemetry endpoint."""

    name: str
    key_template: str
    format: str  # "json" | "jsonl" | "text" | "binary"
    content_type: str
    cache_control: str
    cadence: str
    immutable: bool
    description: str

    def public_url(self, base_url: str = DEFAULT_PUBLIC_BASE_URL) -> str:
        return f"{base_url.rstrip('/')}/{self.key_template}"


TELEMETRY_ENDPOINTS: tuple[EndpointSpec, ...] = (
    EndpointSpec(
        name="llms_txt",
        key_template="public/llms.txt",
        format="text",
        content_type=CONTENT_TYPE_TEXT,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on config or schema update",
        immutable=False,
        description="Concise machine-readable SN120 v2 network overview, endpoints, schemas, and privacy policy.",
    ),
    EndpointSpec(
        name="index",
        key_template="public/telemetry/index.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on phase transition",
        immutable=False,
        description="Explorer root index linking every public SN120 v2 telemetry feed.",
    ),
    EndpointSpec(
        name="network_status",
        key_template="public/telemetry/network_status.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced; immediate on phase transition or crown",
        immutable=False,
        description="Live network status: current king, crown history, judge circuit-breaker health, infra-error drop counts.",
    ),
    EndpointSpec(
        name="epoch_status",
        key_template="public/telemetry/epoch_status.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced; immediate on epoch open/close/crown",
        immutable=False,
        description="Live epoch phase, UTC timestamps, active seats, task progress, rollout rate, and infra-error drops.",
    ),
    EndpointSpec(
        name="live_series",
        key_template="public/telemetry/live_series.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced; 60s buckets capped to 72h",
        immutable=False,
        description="Trailing 72h rolling 60s time series of rollout rate (rollouts/min), queued hotkeys, and running seats.",
    ),
    EndpointSpec(
        name="live_history",
        key_template="public/telemetry/live_history.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced; immediate on epoch open/close or crown",
        immutable=False,
        description="Compact trailing 72h cross-epoch king step-line and miner evaluation history for the live chart.",
    ),
    EndpointSpec(
        name="hparams",
        key_template="public/telemetry/hparams.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on update",
        immutable=False,
        description="Network-wide hyperparameters: base model, LoRA config, epoch rules, env weights, judge and eval-box config.",
    ),
    EndpointSpec(
        name="global_env_pool",
        key_template="public/telemetry/global_env_pool.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on pool update",
        immutable=False,
        description="All tasks in the global environment pool with full prompts, tests, family, metadata, and content hashes.",
    ),
    EndpointSpec(
        name="eval_pool",
        key_template="public/telemetry/eval_pool.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on pool update",
        immutable=False,
        description="All tasks in the active environment eval pool with full prompts, tests, family, metadata, and content hashes.",
    ),
    EndpointSpec(
        name="active_eval_tasks",
        key_template="public/telemetry/active_eval_tasks.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced; immediate on epoch open/close",
        immutable=False,
        description="Tasks currently being evaluated in the live epoch with full prompts, tests, and live completion progress.",
    ),
    EndpointSpec(
        name="machines",
        key_template="public/telemetry/machines.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced",
        immutable=False,
        description="Counts and liveness of eval, generator, and env-runner machines with anonymized salted IDs and utilization.",
    ),
    EndpointSpec(
        name="queue_and_training",
        key_template="public/telemetry/queue_and_training.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced",
        immutable=False,
        description="Queued hotkey count, total batches trained, and per-batch training time statistics (no batch contents or URLs).",
    ),
    EndpointSpec(
        name="scores_latest",
        key_template="public/telemetry/scores/latest.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="5-10s coalesced; immediate on epoch close",
        immutable=False,
        description="Live pointer to the latest epoch per-task, per-family normalized, and composite scores.",
    ),
    EndpointSpec(
        name="epoch_scores",
        key_template="public/telemetry/epochs/{epoch_id}/scores.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_IMMUTABLE,
        cadence="5-10s coalesced while live (max-age=5); immutable on epoch close",
        immutable=True,
        description="Per-epoch per-task results, per-family normalized scores, composite scores, margins, and trim/DQ reasons.",
    ),
    EndpointSpec(
        name="epoch_rollouts_manifest",
        key_template="public/telemetry/epochs/{epoch_id}/rollouts/manifest.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_IMMUTABLE,
        cadence="5-10s coalesced while live (max-age=5); immutable on epoch close",
        immutable=True,
        description="Manifest of all miner rollout JSONL streams for an epoch.",
    ),
    EndpointSpec(
        name="epoch_rollouts_seat",
        key_template="public/telemetry/epochs/{epoch_id}/rollouts/seat_{seat_id}.jsonl",
        format="jsonl",
        content_type=CONTENT_TYPE_JSONL,
        cache_control=CACHE_CONTROL_IMMUTABLE,
        cadence="5-10s coalesced while live (max-age=5); immutable on epoch close",
        immutable=True,
        description="Live and finalized JSONL rollouts for a single miner seat in an epoch (free text redacted).",
    ),
    EndpointSpec(
        name="kings_index",
        key_template="public/telemetry/kings/index.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on crown",
        immutable=False,
        description="Index of all crowned kings in chronological order.",
    ),
    EndpointSpec(
        name="kings_latest",
        key_template="public/telemetry/kings/latest.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_LIVE,
        cadence="immediate on crown",
        immutable=False,
        description="Manifest pointer to the most recently crowned king.",
    ),
    EndpointSpec(
        name="king_manifest",
        key_template="public/telemetry/kings/{king_id}/manifest.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_IMMUTABLE,
        cadence="immediate on crown (immutable)",
        immutable=True,
        description="Immutable manifest for a crowned king including hashes and links to its batch and LoRA files.",
    ),
    EndpointSpec(
        name="king_batch",
        key_template="public/telemetry/kings/{king_id}/batch.json",
        format="json",
        content_type=CONTENT_TYPE_JSON,
        cache_control=CACHE_CONTROL_IMMUTABLE,
        cadence="immediate on crown (immutable)",
        immutable=True,
        description="Immutable training batch of a crowned king (only crowned kings are ever published).",
    ),
    EndpointSpec(
        name="king_lora_file",
        key_template="public/telemetry/kings/{king_id}/lora/{filename}",
        format="binary",
        content_type=CONTENT_TYPE_BINARY,
        cache_control=CACHE_CONTROL_IMMUTABLE,
        cadence="immediate on crown (immutable)",
        immutable=True,
        description="Immutable trained LoRA artifact file of a crowned king (only crowned kings are ever published).",
    ),
)

KEY_LAYOUT: dict[str, EndpointSpec] = {spec.name: spec for spec in TELEMETRY_ENDPOINTS}


# ---------------------------------------------------------------------------
# Key builder helpers (all derived from KEY_LAYOUT)
# ---------------------------------------------------------------------------
def static_key(name: str) -> str:
    """Return the exact R2 key for a non-parameterized endpoint."""
    spec = KEY_LAYOUT[name]
    if "{" in spec.key_template:
        raise ValueError(f"endpoint {name!r} requires parameters: {spec.key_template}")
    return spec.key_template


def epoch_scores_key(epoch_id: str) -> str:
    return KEY_LAYOUT["epoch_scores"].key_template.format(
        epoch_id=safe_key_part(epoch_id, label="epoch_id"),
    )


def epoch_rollouts_manifest_key(epoch_id: str) -> str:
    return KEY_LAYOUT["epoch_rollouts_manifest"].key_template.format(
        epoch_id=safe_key_part(epoch_id, label="epoch_id"),
    )


def epoch_rollouts_seat_key(epoch_id: str, seat_id: str) -> str:
    return KEY_LAYOUT["epoch_rollouts_seat"].key_template.format(
        epoch_id=safe_key_part(epoch_id, label="epoch_id"),
        seat_id=safe_key_part(seat_id, label="seat_id"),
    )


def king_manifest_key(king_id: str) -> str:
    return KEY_LAYOUT["king_manifest"].key_template.format(
        king_id=safe_key_part(king_id, label="king_id"),
    )


def king_batch_key(king_id: str) -> str:
    return KEY_LAYOUT["king_batch"].key_template.format(
        king_id=safe_key_part(king_id, label="king_id"),
    )


def king_lora_file_key(king_id: str, filename: str) -> str:
    return KEY_LAYOUT["king_lora_file"].key_template.format(
        king_id=safe_key_part(king_id, label="king_id"),
        filename=safe_key_part(filename, label="filename"),
    )


def cache_control_for(name: str, *, finalized: bool = False) -> str:
    """Return the appropriate Cache-Control header for an endpoint."""
    spec = KEY_LAYOUT[name]
    if spec.immutable and (finalized or name.startswith("king_")):
        return CACHE_CONTROL_IMMUTABLE
    return CACHE_CONTROL_LIVE
