# SN120 v2 Real-Time Public R2 Telemetry (`tsarena.telemetry`)

This document describes the SN120 v2 public R2 telemetry publisher, fail-closed privacy guard, feed schemas, `llms.txt` generator, and integration wiring for `tsarena`.

## Reused Conventions

Inspected directly from the repository at `fea52820` (`v2/sn120_v2/r2.py`, `v2/sn120_v2/r2_names.py`, `v2/sn120_v2/layout.py`, `v2/sn120_v2/public.py`, `v2/sn120_v2/publisher.py`, `v2/site/pull.py`, `subnet/storage.py`, `tsarena/tsarena/multibox.py`, and `ops/site_loading/Caddyfile.affine-io-block`):

1. **R2 Environment Variable Names** (`v2/sn120_v2/r2.py`, `v2/sn120_v2/r2_names.py`):
   - Primary (`SN120_R2_*`): `SN120_R2_ENDPOINT`, `SN120_R2_BUCKET`, `SN120_R2_ACCESS_KEY_ID`, `SN120_R2_SECRET_ACCESS_KEY`, and optional `SN120_R2_PREFIX`.
   - Plain fallbacks: `R2_ENDPOINT` (or `R2_ACCOUNT_ID`, expanded to `https://{account}.r2.cloudflarestorage.com`), `R2_BUCKET`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`.
   - Public base URL: `SN120_PUBLIC_URL` (default `https://affine.io`, reused from `v2/LLMS_CHECK.md` and `tsarena/tsarena/pod/fetch.py`).
   - Error messages name only environment variable names and never echo credential values.

2. **boto3 / S3 Client Construction Pattern** (`v2/sn120_v2/r2.py`, `tsarena/tsarena/multibox.py`):
   - `boto3.client("s3", endpoint_url=..., region_name="auto", aws_access_key_id=..., aws_secret_access_key=..., config=Config(signature_version="s3v4", s3={"addressing_style": "path", "payload_signing_enabled": True}, retries={"max_attempts": ..., "mode": "standard"}, connect_timeout=10, read_timeout=30, request_checksum_calculation="when_required", response_checksum_validation="when_required"))`.
   - Write-once immutable artifacts use `IfNoneMatch="*"` on `put_object` (HTTP 412 `PreconditionFailed` is handled idempotently as `PreconditionFailedError`).
   - `R2ObjectStore` accepts an injected `client=` so unit tests use a stubbed boto3 client with zero network I/O.

3. **Key Prefix & Path Validation Conventions** (`v2/sn120_v2/layout.py`):
   - Three-zone model: `private/` (never public), `pending/` (private staging), `public/` (verified public artifacts).
   - `public/llms.txt` matches `v2/sn120_v2/layout.py:LLMS_TXT`.
   - All path segments are strictly validated against `^[A-Za-z0-9][A-Za-z0-9._-]*$` to prevent traversal or zone escape.
   - All telemetry keys are defined in a single authoritative registry (`tsarena/tsarena/telemetry/layout.py:TELEMETRY_ENDPOINTS`), consumed by both `publisher.py` and `llms_txt.py`.

4. **Content-Type & Cache-Control Conventions** (`subnet/storage.py`, `ops/site_loading/Caddyfile.affine-io-block`, `v2/CUTOVER.md`):
   - JSON: `application/json; charset=utf-8`
   - JSONL: `application/x-ndjson; charset=utf-8`
   - Plain text (`llms.txt`): `text/plain; charset=utf-8`
   - Binary LoRA files: `application/octet-stream`
   - Live pointers/feeds: `Cache-Control: public, max-age=5`
   - Finalized epoch and crowned king artifacts: `Cache-Control: public, max-age=31536000, immutable`

5. **Data Modeling & Sanitization Conventions** (`tsarena/tsarena/models.py`, `v2/sn120_v2/public.py`):
   - Standard-library `@dataclass` models with zero third-party runtime dependencies (`pydantic` is not installed).
   - Canonical JSON serialization (`sort_keys=True`, `separators=(",", ":")`, `allow_nan=False`).
   - Free-text redaction of env secrets, URL credentials/queries, named tokens/keys, IPv4, and IPv6, extended in `privacy.py` with fail-closed artifact authorization, Unicode NFKC + zero-width normalization, `host:port`, SSH URLs/targets, internal hostnames, PEM keys, and mnemonics.

---

## R2 Key Layout

Defined in `tsarena/tsarena/telemetry/layout.py` (`TELEMETRY_ENDPOINTS` / `KEY_LAYOUT`):

| Feed | R2 Key Path | Format | Cache-Control | Cadence |
| --- | --- | --- | --- | --- |
| `llms_txt` | `public/llms.txt` | `text` | `public, max-age=5` | immediate on update |
| `index` | `public/telemetry/index.json` | `json` | `public, max-age=5` | immediate on phase transition |
| `network_status` | `public/telemetry/network_status.json` | `json` | `public, max-age=5` | 5–10s coalesced; immediate on transition/crown |
| `epoch_status` | `public/telemetry/epoch_status.json` | `json` | `public, max-age=5` | 5–10s coalesced; immediate on open/close/crown |
| `hparams` | `public/telemetry/hparams.json` | `json` | `public, max-age=5` | immediate on update |
| `global_env_pool` | `public/telemetry/global_env_pool.json` | `json` | `public, max-age=5` | immediate on pool update |
| `eval_pool` | `public/telemetry/eval_pool.json` | `json` | `public, max-age=5` | immediate on pool update |
| `active_eval_tasks` | `public/telemetry/active_eval_tasks.json` | `json` | `public, max-age=5` | 5–10s coalesced; immediate on open/close |
| `machines` | `public/telemetry/machines.json` | `json` | `public, max-age=5` | 5–10s coalesced |
| `queue_and_training` | `public/telemetry/queue_and_training.json` | `json` | `public, max-age=5` | 5–10s coalesced |
| `scores_latest` | `public/telemetry/scores/latest.json` | `json` | `public, max-age=5` | 5–10s coalesced; immediate on epoch close |
| `epoch_scores` | `public/telemetry/epochs/{epoch_id}/scores.json` | `json` | `max-age=5` live / `immutable` closed | 5–10s coalesced; immutable on close |
| `epoch_rollouts_manifest` | `public/telemetry/epochs/{epoch_id}/rollouts/manifest.json` | `json` | `max-age=5` live / `immutable` closed | 5–10s coalesced; immutable on close |
| `epoch_rollouts_seat` | `public/telemetry/epochs/{epoch_id}/rollouts/seat_{seat_id}.jsonl` | `jsonl` | `max-age=5` live / `immutable` closed | 5–10s coalesced; immutable on close |
| `kings_index` | `public/telemetry/kings/index.json` | `json` | `public, max-age=5` | immediate on crown |
| `kings_latest` | `public/telemetry/kings/latest.json` | `json` | `public, max-age=5` | immediate on crown |
| `king_manifest` | `public/telemetry/kings/{king_id}/manifest.json` | `json` | `public, max-age=31536000, immutable` | immediate on crown (write-once) |
| `king_batch` | `public/telemetry/kings/{king_id}/batch.json` | `json` | `public, max-age=31536000, immutable` | immediate on crown (write-once) |
| `king_lora_file` | `public/telemetry/kings/{king_id}/lora/{filename}` | `binary` | `public, max-age=31536000, immutable` | immediate on crown (write-once) |

---

## Schemas (`tsarena/tsarena/telemetry/schema.py`)

- Every top-level feed dataclass carries `schema_version: str = "sn120-telemetry-v2.0"`.
- Every public timestamp is validated as UTC ISO-8601 ending in `Z` via `require_utc_iso_z()` (`utc_now_iso()` / `format_utc_iso()`).
- Machine IDs are anonymized with `anonymize_machine_id(raw_identifier, role, salt=...)` (salted HMAC-SHA256 -> `<role>-<16-hex>`).
- `default_sn120_v2_hparams()` supplies the confirmed SN120 v2 defaults: `Qwen/Qwen3.6-35B-A3B`, LoRA `attn+experts` with expert max rank 16 and `fixed-order-v1` merge, `2x 8xB300` eval boxes, 200-min per-batch cap, 30-min stall trim, 5-epoch king emission, highest eligible score crowned with only byte-identical duplicates excluded.

---

## Privacy Invariants (`tsarena/tsarena/telemetry/privacy.py`)

All publication paths inside `TelemetryPublisher` pass synchronously through `PrivacyGuard` before any write is enqueued. Violations raise `PrivacyViolationError` (never echoing raw secret values) and increment `publisher.stats.privacy_blocks`.

1. **Fail-Closed Miner Artifact Authorization**:
   - Miner batches (payloads, URLs, storage keys) and trained LoRA weights/artifacts are **hard-blocked** for `queued`, `training`, `evaluating`, `scored`, `failed`, `disqualified`, `duplicate`, `unknown`, or `None` statuses.
   - Allowed **only** when `is_king=True` or `status == "crowned"`.
   - Once a `king_id` is crowned and registered, later demotion (`status="demoted"`) does **not** retract already-public king data, while any new non-king artifact from a demoted miner remains blocked.
2. **Hard-Blocked Secrets & Network Identity in Structured Fields**:
   - Credentials, API keys, tokens (OpenAI/GitHub/AWS/HF/Slack/JWT/Bearer), PEM private keys, BIP39 mnemonics, env secret values, URL logins, signed URL query strings, `private/` & `pending/` zone references, IPv4, IPv6, `host:port`, SSH URLs/targets, and internal hostnames (`*.internal`, `*.local`, `*.cluster.local`, `localhost`, `ip-10-...`).
   - Key names and values are NFKC-normalized with zero-width characters stripped before inspection so Unicode/case tricks cannot evade detection.
3. **Free-Text Sanitization**:
   - Designated free-text fields (`stdout`, `stderr`, `output`, `trim_reason`, `dq_reason`, `reason`, `error_message`, `log`) in rollout/score payloads have all sensitive patterns redacted to `[REDACTED]`. Structured fields in the same records remain hard-blocked.

---

## Wiring Guide

### 1. Offline / Disabled Telemetry (`NullEmitter`)

```python
from tsarena.telemetry import NullEmitter, TelemetryEmitter

emitter: TelemetryEmitter = NullEmitter()
```

### 2. Mock Subnet / Local Dry Run (`InMemoryObjectStore` or `LocalDirObjectStore`)

```python
from pathlib import Path
from tsarena.telemetry import (
    LocalDirObjectStore,
    PrivacyGuard,
    R2TelemetryEmitter,
    TelemetryPublisher,
    generate_llms_txt,
    schema,
)

store = LocalDirObjectStore(Path("/tmp/sn120-telemetry"))
publisher = TelemetryPublisher(store, privacy_guard=PrivacyGuard(), flush_interval_s=5.0)
emitter = R2TelemetryEmitter(publisher)

emitter.publish_index()
emitter.publish_llms_txt(generate_llms_txt())
emitter.on_hparams(schema.default_sn120_v2_hparams())
# ... call on_task_pool, on_epoch_open, on_rollout, on_score, on_heartbeat,
# ... on_queue, on_crown, on_epoch_close from the runner loop ...
emitter.close()
```

### 3. Live Runner (`R2ObjectStore.from_env`)

Set `SN120_R2_ENDPOINT`, `SN120_R2_BUCKET`, `SN120_R2_ACCESS_KEY_ID`, `SN120_R2_SECRET_ACCESS_KEY` (and optionally `SN120_R2_PREFIX`, `SN120_PUBLIC_URL`) in the operator environment, then construct:

```python
from tsarena.telemetry import R2ObjectStore, R2TelemetryEmitter, TelemetryPublisher

store = R2ObjectStore.from_env()
publisher = TelemetryPublisher(store, flush_interval_s=5.0, max_retries=3)
emitter = R2TelemetryEmitter(publisher)
```

Because `TelemetryPublisher` performs all R2 I/O on a background daemon thread with bounded retry/backoff, transient R2 outages or slow uploads never block or crash the evaluation loop.

### 4. Regenerating `tsarena/docs/llms.txt`

```bash
PYTHONPATH=tsarena python3 -m tsarena.telemetry.llms_txt --out tsarena/docs/llms.txt
```
