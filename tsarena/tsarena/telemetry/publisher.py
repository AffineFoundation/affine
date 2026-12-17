"""Real-time coalescing R2 telemetry publisher, object stores, and emitter interface.

Design invariants:
- Every publish path passes through ``PrivacyGuard`` before bytes are queued or
  written (no bypass). Privacy violations raise ``PrivacyViolationError``
  synchronously and increment ``stats.privacy_blocks``.
- Live feeds coalesce in memory and flush on a configurable cadence (default 5s,
  5-10s in production); phase transitions (epoch open/close, crown, king
  batch/LoRA, pool updates, hparams) wake the background flusher immediately.
- Non-blocking and fault-isolated: all store I/O runs on a background daemon
  worker thread with retry + exponential backoff. A flaky or hanging backend
  NEVER blocks or crashes the caller's eval loop.
- ``R2ObjectStore`` reuses the exact ``SN120_R2_*`` / ``R2_*`` env var names
  and boto3 S3 client configuration from ``v2/sn120_v2/r2.py`` and
  ``v2/sn120_v2/r2_names.py``.
"""

from __future__ import annotations

from collections import deque
import dataclasses
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable
from urllib.parse import urlsplit

from . import layout, schema
from .privacy import ArtifactKind, MinerStatus, PrivacyGuard, PrivacyViolationError


class StoreError(RuntimeError):
    """Transient or permanent object store failure (never includes credentials)."""


class PreconditionFailedError(StoreError):
    """Raised on HTTP 412 PreconditionFailed when ``if_none_match=True``."""


@dataclasses.dataclass(frozen=True)
class StoredObjectMeta:
    key: str
    size_bytes: int
    content_type: str
    cache_control: str
    sha256: str


@runtime_checkable
class ObjectStoreBackend(Protocol):
    """Minimal object-store seam for telemetry publication."""

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str,
        cache_control: str,
        if_none_match: bool = False,
    ) -> None: ...

    def get_object(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def list_keys(self, prefix: str = "") -> list[str]: ...


# ---------------------------------------------------------------------------
# In-memory & local-dir backends (for CPU tests and mock subnet)
# ---------------------------------------------------------------------------
class InMemoryObjectStore:
    """Thread-safe in-memory object store recording bytes and HTTP metadata."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, bytes] = {}
        self._meta: dict[str, StoredObjectMeta] = {}
        self.put_count: int = 0
        self.put_history: list[tuple[str, str, str]] = []  # (key, content_type, cache_control)

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str,
        cache_control: str,
        if_none_match: bool = False,
    ) -> None:
        raw = bytes(data)
        with self._lock:
            if if_none_match and key in self._data:
                raise PreconditionFailedError(f"object already exists: {key}")
            self._data[key] = raw
            self._meta[key] = StoredObjectMeta(
                key=key,
                size_bytes=len(raw),
                content_type=content_type,
                cache_control=cache_control,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
            self.put_count += 1
            self.put_history.append((key, content_type, cache_control))

    def get_object(self, key: str) -> bytes:
        with self._lock:
            if key not in self._data:
                raise KeyError(key)
            return self._data[key]

    def get_metadata(self, key: str) -> StoredObjectMeta:
        with self._lock:
            if key not in self._meta:
                raise KeyError(key)
            return self._meta[key]

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def list_keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(k for k in self._data if k.startswith(prefix))


class LocalDirObjectStore:
    """Atomic filesystem object store for local testing and offline inspection."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._meta: dict[str, StoredObjectMeta] = {}

    def _resolve(self, key: str) -> Path:
        if not key or key.startswith("/") or ".." in Path(key).parts:
            raise ValueError(f"unsafe local store key: {key!r}")
        target = (self.root / key).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError(f"key escapes store root: {key!r}")
        return target

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str,
        cache_control: str,
        if_none_match: bool = False,
    ) -> None:
        raw = bytes(data)
        target = self._resolve(key)
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            if if_none_match and target.exists():
                raise PreconditionFailedError(f"object already exists: {key}")
            fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw)
                if if_none_match:
                    try:
                        os.link(tmp_path, target)
                    except FileExistsError as exc:
                        raise PreconditionFailedError(f"object already exists: {key}") from exc
                    finally:
                        tmp_path.unlink(missing_ok=True)
                else:
                    os.replace(tmp_path, target)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            self._meta[key] = StoredObjectMeta(
                key=key,
                size_bytes=len(raw),
                content_type=content_type,
                cache_control=cache_control,
                sha256=hashlib.sha256(raw).hexdigest(),
            )

    def get_object(self, key: str) -> bytes:
        target = self._resolve(key)
        if not target.is_file():
            raise KeyError(key)
        return target.read_bytes()

    def get_metadata(self, key: str) -> StoredObjectMeta:
        with self._lock:
            if key not in self._meta:
                raise KeyError(key)
            return self._meta[key]

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def list_keys(self, prefix: str = "") -> list[str]:
        out: list[str] = []
        for path in self.root.rglob("*"):
            if path.is_file() and not path.name.startswith(".tmp-"):
                rel = path.relative_to(self.root).as_posix()
                if rel.startswith(prefix):
                    out.append(rel)
        return sorted(out)


# ---------------------------------------------------------------------------
# R2ObjectStore (reuses exact sn120_v2 env vars & boto3 S3 config pattern)
# ---------------------------------------------------------------------------
def _normalize_endpoint_url(value: str, env_name: str, bucket: str = "") -> str:
    text = value.strip()
    try:
        parts = urlsplit(text if "://" in text else f"https://{text}")
        port = parts.port
    except ValueError:
        parts = port = None
    path = parts.path.strip("/") if parts else ""
    if (
        not parts
        or parts.scheme not in ("https", "http")
        or not parts.hostname
        or parts.username
        or parts.query
        or parts.fragment
        or (path and path != bucket)
    ):
        raise ValueError(f"{env_name} is not a valid R2 endpoint URL (value omitted)")
    return f"{parts.scheme}://{parts.hostname}{f':{port}' if port else ''}"


def resolve_r2_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Resolve R2 settings using exact ``SN120_R2_*`` names with ``R2_*`` fallbacks.

    Error messages name only env var names, never credential values.
    """
    env = os.environ if environ is None else environ

    def _get(name: str) -> str:
        return (env.get(name) or "").strip()

    resolved: dict[str, str] = {}
    sources: dict[str, str] = {}
    for field, primary in layout.R2_ENV_PRIMARY.items():
        if field == "prefix":
            resolved["prefix"] = _get(primary)
            continue
        fallback = layout.R2_ENV_PLAIN_FALLBACKS[field]
        val = _get(primary) or _get(fallback)
        resolved[field] = val
        sources[field] = primary if _get(primary) else fallback

    if not resolved["endpoint"] and _get(layout.R2_ACCOUNT_ID_ENV):
        acct = _get(layout.R2_ACCOUNT_ID_ENV)
        if not re.fullmatch(r"[A-Za-z0-9]+", acct):
            raise ValueError(f"{layout.R2_ACCOUNT_ID_ENV} is invalid (value omitted)")
        resolved["endpoint"] = layout.R2_ACCOUNT_ENDPOINT_TEMPLATE.format(account=acct)
        sources["endpoint"] = layout.R2_ACCOUNT_ID_ENV

    for field in ("endpoint", "bucket", "access_key_id", "secret_access_key"):
        if not resolved[field]:
            primary = layout.R2_ENV_PRIMARY[field]
            fallback = layout.R2_ENV_PLAIN_FALLBACKS[field]
            hint = f"{fallback} or {layout.R2_ACCOUNT_ID_ENV}" if field == "endpoint" else fallback
            raise ValueError(f"missing required R2 env var {primary} (or {hint})")

    resolved["endpoint"] = _normalize_endpoint_url(
        resolved["endpoint"],
        sources["endpoint"],
        resolved["bucket"],
    )
    return resolved


class R2ObjectStore:
    """Cloudflare R2 backend matching ``v2/sn120_v2/r2.py`` boto3 S3 conventions.

    For tests, pass a stubbed/mocked boto3 ``client=...`` so no network call or
    real credentials are ever used.
    """

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "",
        client: Any | None = None,
        endpoint: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        attempts: int = 3,
        connect_timeout: int = 10,
        read_timeout: int = 30,
    ) -> None:
        if not bucket:
            raise ValueError("bucket must be non-empty")
        self._bucket = bucket
        self._prefix = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
        if client is not None:
            self._s3 = client
        else:
            if not endpoint or not access_key_id or not secret_access_key:
                raise ValueError("endpoint, access_key_id, and secret_access_key are required when client is None")
            import boto3
            from botocore.config import Config

            self._s3 = boto3.client(
                "s3",
                endpoint_url=endpoint,
                region_name="auto",
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                config=Config(
                    signature_version="s3v4",
                    s3={"addressing_style": "path", "payload_signing_enabled": True},
                    retries={"max_attempts": attempts, "mode": "standard"},
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                ),
            )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        client: Any | None = None,
        **options: Any,
    ) -> "R2ObjectStore":
        cfg = resolve_r2_env(environ)
        return cls(
            bucket=cfg["bucket"],
            prefix=cfg["prefix"],
            client=client,
            endpoint=cfg["endpoint"],
            access_key_id=cfg["access_key_id"],
            secret_access_key=cfg["secret_access_key"],
            **options,
        )

    def _full_key(self, key: str) -> str:
        if not isinstance(key, str) or not key or key.startswith("/"):
            raise ValueError(f"bad object key: {key!r}")
        return self._prefix + key

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str,
        cache_control: str,
        if_none_match: bool = False,
    ) -> None:
        kwargs: dict[str, Any] = {
            "Bucket": self._bucket,
            "Key": self._full_key(key),
            "Body": bytes(data),
            "ContentType": content_type,
            "CacheControl": cache_control,
        }
        if if_none_match:
            kwargs["IfNoneMatch"] = "*"
        try:
            self._s3.put_object(**kwargs)
        except Exception as exc:
            resp = getattr(exc, "response", None)
            if isinstance(resp, Mapping):
                code = str(resp.get("Error", {}).get("Code", ""))
                status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code == "PreconditionFailed" or status == 412:
                    raise PreconditionFailedError(f"r2 put precondition failed for {key!r}") from None
                raise StoreError(f"r2 put {key!r} failed: {code or type(exc).__name__}") from None
            raise StoreError(f"r2 put {key!r} failed: {type(exc).__name__}") from None

    def get_object(self, key: str) -> bytes:
        try:
            reply = self._s3.get_object(Bucket=self._bucket, Key=self._full_key(key))
            return reply["Body"].read()
        except Exception as exc:
            resp = getattr(exc, "response", None)
            if isinstance(resp, Mapping):
                code = str(resp.get("Error", {}).get("Code", ""))
                if code in ("404", "NoSuchKey", "NotFound"):
                    raise KeyError(key) from None
            raise StoreError(f"r2 get {key!r} failed: {type(exc).__name__}") from None

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self._bucket, Key=self._full_key(key))
            return True
        except Exception as exc:
            resp = getattr(exc, "response", None)
            if isinstance(resp, Mapping):
                code = str(resp.get("Error", {}).get("Code", ""))
                if code in ("404", "NoSuchKey", "NotFound"):
                    return False
            raise StoreError(f"r2 head {key!r} failed: {type(exc).__name__}") from None

    def list_keys(self, prefix: str = "") -> list[str]:
        full_prefix = self._prefix + prefix
        keys: list[str] = []
        token: str | None = None
        try:
            while True:
                kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": full_prefix, "MaxKeys": 1000}
                if token is not None:
                    kwargs["ContinuationToken"] = token
                page = self._s3.list_objects_v2(**kwargs)
                for item in page.get("Contents", []):
                    k = str(item["Key"])
                    if self._prefix and k.startswith(self._prefix):
                        k = k[len(self._prefix) :]
                    keys.append(k)
                if not page.get("IsTruncated"):
                    break
                token = page.get("NextContinuationToken")
                if not token:
                    break
        except Exception as exc:
            raise StoreError(f"r2 list {prefix!r} failed: {type(exc).__name__}") from None
        return sorted(keys)


# ---------------------------------------------------------------------------
# Coalescing, non-blocking, fault-isolated TelemetryPublisher
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class PublisherStats:
    writes_succeeded: int = 0
    writes_coalesced: int = 0
    retries: int = 0
    publish_errors: int = 0
    dropped_writes: int = 0
    privacy_blocks: int = 0
    last_error: str | None = None
    last_flush_at: str | None = None

    def snapshot(self) -> "PublisherStats":
        return dataclasses.replace(self)


@dataclasses.dataclass
class _PendingWrite:
    key: str
    data: bytes
    content_type: str
    cache_control: str
    if_none_match: bool
    immediate: bool
    seq: int


class TelemetryPublisher:
    """Coalescing, non-blocking, fault-isolated R2 telemetry publisher.

    All writes pass through ``PrivacyGuard`` synchronously before enqueueing.
    Store I/O runs on a single background daemon thread with retry and backoff.
    """

    def __init__(
        self,
        store: ObjectStoreBackend,
        *,
        privacy_guard: PrivacyGuard | None = None,
        flush_interval_s: float = 5.0,
        max_retries: int = 3,
        base_backoff_s: float = 0.25,
        max_backoff_s: float = 4.0,
        public_base_url: str | None = None,
    ) -> None:
        if flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be positive")
        self._store = store
        self._guard = privacy_guard or PrivacyGuard()
        self._flush_interval_s = float(flush_interval_s)
        self._max_retries = max(0, int(max_retries))
        self._base_backoff_s = float(base_backoff_s)
        self._max_backoff_s = float(max_backoff_s)
        self._public_base_url = public_base_url or layout.get_public_base_url()

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._pending: dict[str, _PendingWrite] = {}
        self._next_seq: int = 1
        self._completed_seq: int = 0
        self._immediate_requested: bool = False
        self._closed: bool = False
        self._stats = PublisherStats()

        self._worker = threading.Thread(
            target=self._run_loop,
            name="sn120-telemetry-publisher",
            daemon=True,
        )
        self._worker.start()

    @property
    def store(self) -> ObjectStoreBackend:
        return self._store

    @property
    def guard(self) -> PrivacyGuard:
        return self._guard

    @property
    def stats(self) -> PublisherStats:
        with self._lock:
            return self._stats.snapshot()

    def _enqueue(
        self,
        *,
        key: str,
        data: bytes,
        content_type: str,
        cache_control: str,
        immediate: bool = False,
        if_none_match: bool = False,
    ) -> int:
        with self._cond:
            if self._closed:
                return self._completed_seq
            if key in self._pending:
                self._stats.writes_coalesced += 1
            seq = self._next_seq
            self._next_seq += 1
            self._pending[key] = _PendingWrite(
                key=key,
                data=data,
                content_type=content_type,
                cache_control=cache_control,
                if_none_match=if_none_match,
                immediate=immediate,
                seq=seq,
            )
            if immediate:
                self._immediate_requested = True
                self._cond.notify_all()
            return seq

    def publish_json(
        self,
        key: str,
        payload: Any,
        *,
        endpoint_name: str,
        artifact_kind: ArtifactKind | str = ArtifactKind.GENERIC_FEED,
        miner_status: str | MinerStatus | None = None,
        is_king: bool = False,
        king_id: str | None = None,
        finalized: bool = False,
        immediate: bool = False,
        if_none_match: bool = False,
    ) -> int:
        """Validate/sanitize JSON payload via PrivacyGuard and enqueue for R2 publication."""
        raw_obj = dataclasses.asdict(payload) if (dataclasses.is_dataclass(payload) and not isinstance(payload, type)) else payload
        try:
            clean = self._guard.validate_and_sanitize(
                key,
                raw_obj,
                artifact_kind=artifact_kind,
                miner_status=miner_status,
                is_king=is_king,
                king_id=king_id,
            )
        except PrivacyViolationError:
            with self._lock:
                self._stats.privacy_blocks += 1
            raise
        data = schema.canonical_json_bytes(clean)
        return self._enqueue(
            key=key,
            data=data,
            content_type=layout.CONTENT_TYPE_JSON,
            cache_control=layout.cache_control_for(endpoint_name, finalized=finalized),
            immediate=immediate,
            if_none_match=if_none_match,
        )

    def publish_jsonl(
        self,
        key: str,
        records: Sequence[Any],
        *,
        endpoint_name: str,
        artifact_kind: ArtifactKind | str = ArtifactKind.ROLLOUT,
        finalized: bool = False,
        immediate: bool = False,
    ) -> tuple[int, str]:
        """Validate/sanitize JSONL records via PrivacyGuard, enqueue, and return ``(seq, sha256)``."""
        dicts = [
            dataclasses.asdict(r) if (dataclasses.is_dataclass(r) and not isinstance(r, type)) else dict(r)
            for r in records
        ]
        try:
            clean = self._guard.validate_and_sanitize_jsonl(
                key,
                dicts,
                artifact_kind=artifact_kind,
            )
        except PrivacyViolationError:
            with self._lock:
                self._stats.privacy_blocks += 1
            raise
        data = schema.canonical_jsonl_bytes(clean)
        digest = schema.sha256_bytes(data)
        seq = self._enqueue(
            key=key,
            data=data,
            content_type=layout.CONTENT_TYPE_JSONL,
            cache_control=layout.cache_control_for(endpoint_name, finalized=finalized),
            immediate=immediate,
        )
        return seq, digest

    def publish_text(
        self,
        key: str,
        text: str,
        *,
        endpoint_name: str,
        artifact_kind: ArtifactKind | str = ArtifactKind.LLMS_TXT,
        immediate: bool = True,
    ) -> int:
        """Validate plain text via PrivacyGuard and enqueue."""
        try:
            clean = self._guard.validate_and_sanitize(
                key,
                text,
                artifact_kind=artifact_kind,
            )
        except PrivacyViolationError:
            with self._lock:
                self._stats.privacy_blocks += 1
            raise
        return self._enqueue(
            key=key,
            data=clean.encode("utf-8"),
            content_type=layout.CONTENT_TYPE_TEXT,
            cache_control=layout.cache_control_for(endpoint_name),
            immediate=immediate,
        )

    def publish_king_lora_bytes(
        self,
        king_id: str,
        filename: str,
        data: bytes,
        *,
        miner_status: str | MinerStatus | None = None,
        is_king: bool = False,
        immediate: bool = True,
        if_none_match: bool = True,
    ) -> int:
        """Publish an immutable LoRA artifact file for a crowned king only."""
        key = layout.king_lora_file_key(king_id, filename)
        try:
            clean = self._guard.validate_and_sanitize(
                key,
                data,
                artifact_kind=ArtifactKind.KING_LORA,
                miner_status=miner_status,
                is_king=is_king,
                king_id=king_id,
            )
        except PrivacyViolationError:
            with self._lock:
                self._stats.privacy_blocks += 1
            raise
        return self._enqueue(
            key=key,
            data=clean,
            content_type=layout.CONTENT_TYPE_BINARY,
            cache_control=layout.CACHE_CONTROL_IMMUTABLE,
            immediate=immediate,
            if_none_match=if_none_match,
        )

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Trigger an immediate flush and wait up to ``timeout_s`` for queued items to drain.

        Returns True if all items enqueued before ``flush()`` were processed, False on timeout.
        Never raises on backend failures.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            target_seq = self._next_seq - 1
            if self._pending:
                self._immediate_requested = True
                self._cond.notify_all()
            while self._completed_seq < target_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def close(self, timeout_s: float = 5.0) -> None:
        """Flush pending writes (best-effort) and stop the background worker."""
        self.flush(timeout_s=timeout_s)
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._worker.join(timeout=max(0.1, min(timeout_s, 2.0)))

    # -----------------------------------------------------------------------
    # Background worker loop
    # -----------------------------------------------------------------------
    def _run_loop(self) -> None:
        next_periodic = time.monotonic() + self._flush_interval_s
        while True:
            batch: list[_PendingWrite] = []
            with self._cond:
                while True:
                    now = time.monotonic()
                    due = now >= next_periodic
                    if self._pending and (self._immediate_requested or due or self._closed):
                        batch = sorted(self._pending.values(), key=lambda w: w.seq)
                        self._pending.clear()
                        self._immediate_requested = False
                        next_periodic = now + self._flush_interval_s
                        break
                    if self._closed:
                        return
                    wait_s = max(0.01, next_periodic - now)
                    self._cond.wait(timeout=wait_s)

            for item in batch:
                self._write_with_retry(item)
                with self._cond:
                    if item.seq > self._completed_seq:
                        self._completed_seq = item.seq
                    self._cond.notify_all()

    def _write_with_retry(self, item: _PendingWrite) -> None:
        backoff = self._base_backoff_s
        for attempt in range(self._max_retries + 1):
            try:
                self._store.put_object(
                    item.key,
                    item.data,
                    content_type=item.content_type,
                    cache_control=item.cache_control,
                    if_none_match=item.if_none_match,
                )
                with self._lock:
                    self._stats.writes_succeeded += 1
                    self._stats.last_flush_at = schema.utc_now_iso()
                return
            except PreconditionFailedError:
                # Write-once immutable artifact already exists: idempotent success.
                with self._lock:
                    self._stats.writes_succeeded += 1
                    self._stats.last_flush_at = schema.utc_now_iso()
                return
            except Exception as exc:
                with self._lock:
                    self._stats.publish_errors += 1
                    self._stats.last_error = f"{type(exc).__name__}"
                if attempt < self._max_retries:
                    with self._lock:
                        self._stats.retries += 1
                    time.sleep(min(backoff, self._max_backoff_s))
                    backoff *= 2.0
                else:
                    with self._lock:
                        self._stats.dropped_writes += 1


# ---------------------------------------------------------------------------
# TelemetryEmitter interface + R2TelemetryEmitter + NullEmitter
# ---------------------------------------------------------------------------
@runtime_checkable
class TelemetryEmitter(Protocol):
    """High-level telemetry hook interface for mock subnet and live runner."""

    def on_hparams(self, hparams: schema.HparamsFeed) -> None: ...

    def on_task_pool(self, pool_kind: str, feed: schema.GlobalEnvPoolFeed | schema.EvalPoolFeed) -> None: ...

    def on_epoch_open(
        self,
        epoch_status: schema.EpochStatusFeed,
        active_tasks: schema.ActiveEvalTasksFeed,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None: ...

    def on_active_tasks(self, active_tasks: schema.ActiveEvalTasksFeed) -> None: ...

    def on_rollout(self, rollout: schema.RolloutRecord) -> None: ...

    def on_score(self, scores: schema.ScoresFeed, *, finalized: bool = False) -> None: ...

    def on_heartbeat(self, machines: schema.MachinesFeed) -> None: ...

    def on_queue(self, queue_and_training: schema.QueueAndTrainingFeed) -> None: ...

    def on_network_status(self, network_status: schema.NetworkStatusFeed, *, immediate: bool = False) -> None: ...

    def on_crown(
        self,
        king_manifest: schema.KingManifest,
        *,
        batch_payload: Mapping[str, Any] | None = None,
        lora_files: Mapping[str, bytes] | None = None,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None: ...

    def on_epoch_close(
        self,
        epoch_status: schema.EpochStatusFeed,
        final_scores: schema.ScoresFeed,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None: ...

    def publish_index(self) -> None: ...

    def publish_llms_txt(self, text: str) -> None: ...

    def flush(self, timeout_s: float = 5.0) -> bool: ...

    def close(self, timeout_s: float = 5.0) -> None: ...


class NullEmitter:
    """Zero-overhead no-op TelemetryEmitter for offline runs or disabled telemetry."""

    def on_hparams(self, hparams: schema.HparamsFeed) -> None:
        return None

    def on_task_pool(self, pool_kind: str, feed: schema.GlobalEnvPoolFeed | schema.EvalPoolFeed) -> None:
        return None

    def on_epoch_open(
        self,
        epoch_status: schema.EpochStatusFeed,
        active_tasks: schema.ActiveEvalTasksFeed,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None:
        return None

    def on_active_tasks(self, active_tasks: schema.ActiveEvalTasksFeed) -> None:
        return None

    def on_rollout(self, rollout: schema.RolloutRecord) -> None:
        return None

    def on_score(self, scores: schema.ScoresFeed, *, finalized: bool = False) -> None:
        return None

    def on_heartbeat(self, machines: schema.MachinesFeed) -> None:
        return None

    def on_queue(self, queue_and_training: schema.QueueAndTrainingFeed) -> None:
        return None

    def on_network_status(self, network_status: schema.NetworkStatusFeed, *, immediate: bool = False) -> None:
        return None

    def on_crown(
        self,
        king_manifest: schema.KingManifest,
        *,
        batch_payload: Mapping[str, Any] | None = None,
        lora_files: Mapping[str, bytes] | None = None,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None:
        return None

    def on_epoch_close(
        self,
        epoch_status: schema.EpochStatusFeed,
        final_scores: schema.ScoresFeed,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None:
        return None

    def publish_index(self) -> None:
        return None

    def publish_llms_txt(self, text: str) -> None:
        return None

    def flush(self, timeout_s: float = 5.0) -> bool:
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        return None


def _map_live_eval_status(raw_status: str, *, finalized: bool = False) -> str:
    s = str(raw_status or "").strip().lower()
    if s in ("crowned", "won"):
        return "won"
    if s in ("evaluating", "running"):
        return "finished" if finalized else "running"
    if s in ("scored", "finished"):
        return "finished"
    if s in ("trimmed", "disqualified", "duplicate", "failed"):
        return "failed"
    return "finished" if finalized else "running"


class R2TelemetryEmitter:
    """Production TelemetryEmitter backed by ``TelemetryPublisher``."""

    def __init__(
        self,
        publisher: TelemetryPublisher,
        *,
        public_base_url: str | None = None,
        clock: Callable[[], float] | None = None,
        live_window_seconds: int = schema.LIVE_WINDOW_SECONDS,
        live_bucket_seconds: int = schema.LIVE_SERIES_BUCKET_SECONDS,
    ) -> None:
        if live_window_seconds <= 0:
            raise ValueError("live_window_seconds must be positive")
        if live_bucket_seconds <= 0:
            raise ValueError("live_bucket_seconds must be positive")
        self._pub = publisher
        self._public_base_url = public_base_url or layout.get_public_base_url()
        self._clock: Callable[[], float] = clock or time.time
        self._live_window_seconds: int = int(live_window_seconds)
        self._live_bucket_seconds: int = int(live_bucket_seconds)
        self._live_max_points: int = max(1, self._live_window_seconds // self._live_bucket_seconds)
        self._lock = threading.RLock()
        # (epoch_id, seat_id) -> list[RolloutRecord]
        self._rollouts: dict[tuple[str, str], list[schema.RolloutRecord]] = {}
        # (epoch_id, seat_id) -> RolloutSeatRef
        self._seat_refs: dict[tuple[str, str], schema.RolloutSeatRef] = {}
        # chronological list of king summaries for kings/index.json
        self._kings: list[dict[str, Any]] = []
        # trailing 60s rollout timestamps (unix seconds from self._clock)
        self._rollout_timestamps: deque[float] = deque()
        # (epoch_id, miner_hotkey) -> rollout count
        self._rollout_counts: dict[tuple[str, str], int] = {}
        # epoch_id -> opened_at UTC ISO string
        self._epoch_opened_at: dict[str, str] = {}
        self._last_epoch_status: schema.EpochStatusFeed | None = None
        self._queued_hotkeys: int = 0
        self._running_seats: int = 0
        # bucket_unix -> LiveSeriesPoint
        self._series_buckets: dict[int, schema.LiveSeriesPoint] = {}
        # cross-epoch live history state (trimmed to trailing 72h)
        self._live_king: list[schema.LiveKingChange] = []
        self._live_evals: dict[tuple[str, str], schema.LiveEvaluationEntry] = {}
        self._hydrate_live_state_from_store()

    def _hydrate_live_state_from_store(self) -> None:
        """Rebuild rolling live_series and live_history state from published store objects if present."""
        store = self._pub.store
        try:
            series_key = layout.static_key("live_series")
            if store.exists(series_key):
                raw = json.loads(store.get_object(series_key).decode("utf-8"))
                if isinstance(raw, Mapping) and isinstance(raw.get("points"), list):
                    for pt in raw["points"]:
                        if not isinstance(pt, Mapping):
                            continue
                        ts = pt.get("ts")
                        if not isinstance(ts, str) or not schema.is_utc_iso_z(ts):
                            continue
                        unix_s = int(schema.parse_utc_iso_unix(ts) // self._live_bucket_seconds) * self._live_bucket_seconds
                        self._series_buckets[unix_s] = schema.LiveSeriesPoint(
                            ts=schema.format_utc_iso(unix_s),
                            rollouts_per_min=max(0.0, float(pt.get("rollouts_per_min", 0.0))),
                            queued_hotkeys=max(0, int(pt.get("queued_hotkeys", 0))),
                            running_seats=max(0, int(pt.get("running_seats", 0))),
                        )
        except Exception:
            pass

        try:
            hist_key = layout.static_key("live_history")
            if store.exists(hist_key):
                raw = json.loads(store.get_object(hist_key).decode("utf-8"))
                if isinstance(raw, Mapping):
                    if isinstance(raw.get("king"), list):
                        for item in raw["king"]:
                            if not isinstance(item, Mapping):
                                continue
                            ts = item.get("ts")
                            if not isinstance(ts, str) or not schema.is_utc_iso_z(ts):
                                continue
                            self._live_king.append(
                                schema.LiveKingChange(
                                    ts=ts,
                                    hotkey=str(item.get("hotkey", "")),
                                    score=float(item.get("score", 0.0)),
                                    epoch=str(item.get("epoch", "")),
                                )
                            )
                    if isinstance(raw.get("evaluations"), list):
                        for item in raw["evaluations"]:
                            if not isinstance(item, Mapping):
                                continue
                            started_at = item.get("started_at")
                            if not isinstance(started_at, str) or not schema.is_utc_iso_z(started_at):
                                continue
                            finished_at = item.get("finished_at")
                            if finished_at is not None and (not isinstance(finished_at, str) or not schema.is_utc_iso_z(finished_at)):
                                finished_at = None
                            epoch = str(item.get("epoch", ""))
                            hotkey = str(item.get("hotkey", ""))
                            if not epoch or not hotkey:
                                continue
                            fams_raw = item.get("families")
                            families = (
                                {str(k): float(v) for k, v in fams_raw.items()}
                                if isinstance(fams_raw, Mapping)
                                else None
                            )
                            entry = schema.LiveEvaluationEntry(
                                epoch=epoch,
                                hotkey=hotkey,
                                uid=int(item["uid"]) if item.get("uid") is not None else None,
                                status=_map_live_eval_status(str(item.get("status", "finished"))),
                                started_at=started_at,
                                finished_at=finished_at,
                                score=float(item["score"]) if item.get("score") is not None else None,
                                families=families,
                                rollouts=int(item["rollouts"]) if item.get("rollouts") is not None else None,
                            )
                            self._live_evals[(epoch, hotkey)] = entry
        except Exception:
            pass

    @property
    def publisher(self) -> TelemetryPublisher:
        return self._pub

    def rollouts_per_min_1m(self, now: float | None = None) -> float:
        """Number of rollouts completed in the trailing 60s window ``(now - 60, now]``."""
        t = float(self._clock()) if now is None else float(now)
        cutoff = t - 60.0
        with self._lock:
            if now is None:
                while self._rollout_timestamps and self._rollout_timestamps[0] <= cutoff:
                    self._rollout_timestamps.popleft()
                count = sum(1 for ts in self._rollout_timestamps if cutoff < ts <= t)
            else:
                count = sum(1 for ts in self._rollout_timestamps if cutoff < ts <= t)
        return float(count)

    def _enrich_epoch_status(
        self,
        epoch_status: schema.EpochStatusFeed,
        *,
        now: float | None = None,
    ) -> schema.EpochStatusFeed:
        rate = self.rollouts_per_min_1m(now)
        if epoch_status.rollouts_per_min_1m > 0.0 and rate == 0.0:
            rate = float(epoch_status.rollouts_per_min_1m)
        return dataclasses.replace(epoch_status, rollouts_per_min_1m=rate)

    def _build_live_series_locked(self, now: float) -> schema.LiveSeriesFeed:
        bucket_s = self._live_bucket_seconds
        bucket_unix = int(now // bucket_s) * bucket_s
        rate = self.rollouts_per_min_1m(now)
        self._series_buckets[bucket_unix] = schema.LiveSeriesPoint(
            ts=schema.format_utc_iso(bucket_unix),
            rollouts_per_min=rate,
            queued_hotkeys=max(0, int(self._queued_hotkeys)),
            running_seats=max(0, int(self._running_seats)),
        )
        cutoff = bucket_unix - self._live_window_seconds
        for k in [b for b in self._series_buckets if b < cutoff]:
            del self._series_buckets[k]
        sorted_keys = sorted(self._series_buckets.keys())
        if len(sorted_keys) > self._live_max_points:
            drop_keys = sorted_keys[: len(sorted_keys) - self._live_max_points]
            for k in drop_keys:
                del self._series_buckets[k]
            sorted_keys = sorted_keys[-self._live_max_points :]
        points = [self._series_buckets[k] for k in sorted_keys]
        return schema.LiveSeriesFeed(
            points=points,
            bucket_seconds=bucket_s,
            updated_at=schema.format_utc_iso(now),
        )

    def _build_live_history_locked(self, now: float) -> schema.LiveHistoryFeed:
        cutoff = now - self._live_window_seconds
        trimmed_king = [
            k for k in self._live_king if schema.parse_utc_iso_unix(k.ts) >= cutoff
        ]
        trimmed_king.sort(key=lambda k: (k.ts, k.epoch, k.hotkey))
        self._live_king = trimmed_king

        kept_evals: dict[tuple[str, str], schema.LiveEvaluationEntry] = {}
        for key, entry in self._live_evals.items():
            ref_ts = entry.finished_at or entry.started_at
            if entry.status == "running" or schema.parse_utc_iso_unix(ref_ts) >= cutoff:
                kept_evals[key] = entry
        self._live_evals = kept_evals
        eval_list = sorted(
            kept_evals.values(),
            key=lambda e: (e.started_at, e.epoch, e.hotkey),
        )
        return schema.LiveHistoryFeed(
            king=list(trimmed_king),
            evaluations=eval_list,
            updated_at=schema.format_utc_iso(now),
        )

    def _publish_live_series(self, now: float, *, immediate: bool = False) -> None:
        with self._lock:
            feed = self._build_live_series_locked(now)
        self._pub.publish_json(
            layout.static_key("live_series"),
            feed,
            endpoint_name="live_series",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=immediate,
        )

    def _publish_live_history(self, now: float, *, immediate: bool = False) -> None:
        with self._lock:
            feed = self._build_live_history_locked(now)
        self._pub.publish_json(
            layout.static_key("live_history"),
            feed,
            endpoint_name="live_history",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=immediate,
        )

    def record_live_sample(self, *, now: float | None = None, immediate: bool = False) -> None:
        """Record a live_series bucket sample and refresh epoch_status rollout rate."""
        t = float(self._clock()) if now is None else float(now)
        self._publish_live_series(t, immediate=immediate)
        with self._lock:
            last_ep = self._last_epoch_status
        if last_ep is not None:
            refreshed = dataclasses.replace(
                last_ep,
                rollouts_per_min_1m=self.rollouts_per_min_1m(t),
                updated_at=schema.format_utc_iso(t),
            )
            self._pub.publish_json(
                layout.static_key("epoch_status"),
                refreshed,
                endpoint_name="epoch_status",
                artifact_kind=ArtifactKind.GENERIC_FEED,
                immediate=immediate,
            )

    def on_epoch_status(self, epoch_status: schema.EpochStatusFeed, *, immediate: bool = False) -> None:
        now = float(self._clock())
        enriched = self._enrich_epoch_status(epoch_status, now=now)
        with self._lock:
            self._last_epoch_status = enriched
            self._epoch_opened_at[enriched.epoch_id] = enriched.opened_at
            self._running_seats = (
                max(0, int(enriched.active_seats))
                if enriched.phase not in ("idle", "closed")
                else 0
            )
        self._pub.publish_json(
            layout.static_key("epoch_status"),
            enriched,
            endpoint_name="epoch_status",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=immediate,
        )
        self._publish_live_series(now, immediate=immediate)

    def publish_index(self) -> None:
        idx = schema.build_explorer_index(public_base_url=self._public_base_url)
        self._pub.publish_json(
            layout.static_key("index"),
            idx,
            endpoint_name="index",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=True,
        )

    def publish_llms_txt(self, text: str) -> None:
        self._pub.publish_text(
            layout.static_key("llms_txt"),
            text,
            endpoint_name="llms_txt",
            artifact_kind=ArtifactKind.LLMS_TXT,
            immediate=True,
        )

    def on_hparams(self, hparams: schema.HparamsFeed) -> None:
        self._pub.publish_json(
            layout.static_key("hparams"),
            hparams,
            endpoint_name="hparams",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=True,
        )

    def on_task_pool(self, pool_kind: str, feed: schema.GlobalEnvPoolFeed | schema.EvalPoolFeed) -> None:
        if pool_kind == "global":
            ep = "global_env_pool"
        elif pool_kind == "eval":
            ep = "eval_pool"
        else:
            raise ValueError(f"unknown pool_kind {pool_kind!r}; expected 'global' or 'eval'")
        self._pub.publish_json(
            layout.static_key(ep),
            feed,
            endpoint_name=ep,
            artifact_kind=ArtifactKind.TASK_POOL,
            immediate=True,
        )

    def on_epoch_open(
        self,
        epoch_status: schema.EpochStatusFeed,
        active_tasks: schema.ActiveEvalTasksFeed,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None:
        now = float(self._clock())
        enriched = self._enrich_epoch_status(epoch_status, now=now)
        with self._lock:
            self._epoch_opened_at[enriched.epoch_id] = enriched.opened_at
            self._last_epoch_status = enriched
            self._running_seats = (
                max(0, int(enriched.active_seats))
                if enriched.phase not in ("idle", "closed")
                else 0
            )
        self._pub.publish_json(
            layout.static_key("epoch_status"),
            enriched,
            endpoint_name="epoch_status",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=True,
        )
        self._pub.publish_json(
            layout.static_key("active_eval_tasks"),
            active_tasks,
            endpoint_name="active_eval_tasks",
            artifact_kind=ArtifactKind.TASK_POOL,
            immediate=True,
        )
        if network_status is not None:
            self.on_network_status(network_status, immediate=True)
        self._publish_live_series(now, immediate=True)
        self._publish_live_history(now, immediate=True)
        self.publish_index()

    def on_active_tasks(self, active_tasks: schema.ActiveEvalTasksFeed) -> None:
        self._pub.publish_json(
            layout.static_key("active_eval_tasks"),
            active_tasks,
            endpoint_name="active_eval_tasks",
            artifact_kind=ArtifactKind.TASK_POOL,
            immediate=False,
        )

    def on_rollout(self, rollout: schema.RolloutRecord) -> None:
        now = float(self._clock())
        key = layout.epoch_rollouts_seat_key(rollout.epoch_id, rollout.seat_id)
        with self._lock:
            buf = self._rollouts.setdefault((rollout.epoch_id, rollout.seat_id), [])
            buf.append(rollout)
            records = list(buf)
            self._rollout_timestamps.append(now)
            cutoff = now - 60.0
            while self._rollout_timestamps and self._rollout_timestamps[0] <= cutoff:
                self._rollout_timestamps.popleft()
            rc_key = (rollout.epoch_id, rollout.miner_hotkey)
            rc = self._rollout_counts.get(rc_key, 0) + 1
            self._rollout_counts[rc_key] = rc
            existing = self._live_evals.get(rc_key)
            if existing is not None:
                self._live_evals[rc_key] = dataclasses.replace(existing, rollouts=rc)
            else:
                started_at = self._epoch_opened_at.get(rollout.epoch_id, rollout.created_at)
                self._live_evals[rc_key] = schema.LiveEvaluationEntry(
                    epoch=rollout.epoch_id,
                    hotkey=rollout.miner_hotkey,
                    status="running",
                    started_at=started_at,
                    rollouts=rc,
                )
            last_ep = self._last_epoch_status
        _, digest = self._pub.publish_jsonl(
            key,
            records,
            endpoint_name="epoch_rollouts_seat",
            artifact_kind=ArtifactKind.ROLLOUT,
            finalized=False,
            immediate=False,
        )
        with self._lock:
            self._seat_refs[(rollout.epoch_id, rollout.seat_id)] = schema.RolloutSeatRef(
                seat_id=rollout.seat_id,
                miner_hotkey=rollout.miner_hotkey,
                key=key,
                line_count=len(records),
                sha256=digest,
                updated_at=schema.format_utc_iso(now),
            )
            seats = [ref for (eid, _), ref in sorted(self._seat_refs.items()) if eid == rollout.epoch_id]
        manifest = schema.RolloutsManifestFeed(
            epoch_id=rollout.epoch_id,
            seats=seats,
            finalized=False,
            updated_at=schema.format_utc_iso(now),
        )
        self._pub.publish_json(
            layout.epoch_rollouts_manifest_key(rollout.epoch_id),
            manifest,
            endpoint_name="epoch_rollouts_manifest",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            finalized=False,
            immediate=False,
        )
        if last_ep is not None:
            refreshed = dataclasses.replace(
                last_ep,
                rollouts_per_min_1m=self.rollouts_per_min_1m(now),
                updated_at=schema.format_utc_iso(now),
            )
            self._pub.publish_json(
                layout.static_key("epoch_status"),
                refreshed,
                endpoint_name="epoch_status",
                artifact_kind=ArtifactKind.GENERIC_FEED,
                immediate=False,
            )
        self._publish_live_series(now, immediate=False)
        self._publish_live_history(now, immediate=False)

    def on_score(self, scores: schema.ScoresFeed, *, finalized: bool = False) -> None:
        now = float(self._clock())
        self._pub.publish_json(
            layout.epoch_scores_key(scores.epoch_id),
            scores,
            endpoint_name="epoch_scores",
            artifact_kind=ArtifactKind.SCORES,
            finalized=finalized,
            immediate=finalized,
        )
        self._pub.publish_json(
            layout.static_key("scores_latest"),
            scores,
            endpoint_name="scores_latest",
            artifact_kind=ArtifactKind.SCORES,
            finalized=False,
            immediate=finalized,
        )
        with self._lock:
            eval_running = 0
            for seat in scores.seats:
                ev_key = (scores.epoch_id, seat.miner_hotkey)
                existing = self._live_evals.get(ev_key)
                mapped_status = _map_live_eval_status(seat.status, finalized=finalized)
                if mapped_status == "running":
                    eval_running += 1
                started_at = (
                    existing.started_at
                    if existing is not None
                    else self._epoch_opened_at.get(scores.epoch_id, scores.updated_at)
                )
                finished_at = (
                    scores.updated_at
                    if (finalized or mapped_status != "running")
                    else None
                )
                rc = self._rollout_counts.get(ev_key)
                rollouts = (
                    rc
                    if rc is not None
                    else (
                        existing.rollouts
                        if (existing is not None and existing.rollouts is not None)
                        else (seat.completed_tasks if seat.completed_tasks > 0 else None)
                    )
                )
                families = (
                    {str(k): float(v) for k, v in seat.per_family_normalized.items()}
                    if seat.per_family_normalized
                    else None
                )
                self._live_evals[ev_key] = schema.LiveEvaluationEntry(
                    epoch=scores.epoch_id,
                    hotkey=seat.miner_hotkey,
                    uid=int(seat.miner_uid),
                    status=mapped_status,
                    started_at=started_at,
                    finished_at=finished_at,
                    score=float(seat.composite_score),
                    families=families,
                    rollouts=rollouts,
                )
            if not finalized and eval_running > 0:
                self._running_seats = eval_running
        self._publish_live_history(now, immediate=finalized)
        self._publish_live_series(now, immediate=False)

    def on_heartbeat(self, machines: schema.MachinesFeed) -> None:
        self._pub.publish_json(
            layout.static_key("machines"),
            machines,
            endpoint_name="machines",
            artifact_kind=ArtifactKind.MACHINES,
            immediate=False,
        )

    def on_queue(self, queue_and_training: schema.QueueAndTrainingFeed) -> None:
        now = float(self._clock())
        self._pub.publish_json(
            layout.static_key("queue_and_training"),
            queue_and_training,
            endpoint_name="queue_and_training",
            artifact_kind=ArtifactKind.QUEUE_AND_TRAINING,
            immediate=False,
        )
        with self._lock:
            self._queued_hotkeys = max(0, int(queue_and_training.queued_hotkeys_count))
        self._publish_live_series(now, immediate=False)

    def on_network_status(self, network_status: schema.NetworkStatusFeed, *, immediate: bool = False) -> None:
        self._pub.publish_json(
            layout.static_key("network_status"),
            network_status,
            endpoint_name="network_status",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=immediate,
        )

    def on_crown(
        self,
        king_manifest: schema.KingManifest,
        *,
        batch_payload: Mapping[str, Any] | None = None,
        lora_files: Mapping[str, bytes] | None = None,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None:
        king_id = king_manifest.king_id
        status = king_manifest.status
        is_king = (status == MinerStatus.CROWNED.value)

        # 1. Publish immutable king batch first (if provided)
        if batch_payload is not None:
            self._pub.publish_json(
                layout.king_batch_key(king_id),
                dict(batch_payload),
                endpoint_name="king_batch",
                artifact_kind=ArtifactKind.KING_BATCH,
                miner_status=status,
                is_king=is_king,
                king_id=king_id,
                finalized=True,
                immediate=True,
                if_none_match=True,
            )

        # 2. Publish immutable king LoRA files (if provided)
        if lora_files is not None:
            for filename, raw_bytes in sorted(lora_files.items()):
                self._pub.publish_king_lora_bytes(
                    king_id,
                    filename,
                    raw_bytes,
                    miner_status=status,
                    is_king=is_king,
                    immediate=True,
                    if_none_match=True,
                )

        # 3. Publish immutable per-king manifest
        self._pub.publish_json(
            layout.king_manifest_key(king_id),
            king_manifest,
            endpoint_name="king_manifest",
            artifact_kind=ArtifactKind.KING_MANIFEST,
            miner_status=status,
            is_king=is_king,
            king_id=king_id,
            finalized=True,
            immediate=True,
            if_none_match=True,
        )

        # 4. Update live pointers: kings/latest.json and kings/index.json
        self._pub.publish_json(
            layout.static_key("kings_latest"),
            king_manifest,
            endpoint_name="kings_latest",
            artifact_kind=ArtifactKind.KING_MANIFEST,
            miner_status=status,
            is_king=is_king,
            king_id=king_id,
            finalized=False,
            immediate=True,
        )

        summary = {
            "king_id": king_id,
            "epoch_id": king_manifest.epoch_id,
            "miner_uid": king_manifest.miner_uid,
            "miner_hotkey": king_manifest.miner_hotkey,
            "crowned_at": king_manifest.crowned_at,
            "composite_score": king_manifest.composite_score,
            "manifest_key": layout.king_manifest_key(king_id),
            "batch_key": king_manifest.batch_key,
            "lora_sha256": king_manifest.lora_sha256,
        }
        with self._lock:
            self._kings = [k for k in self._kings if k["king_id"] != king_id]
            self._kings.append(summary)
            kings_copy = list(self._kings)

        self._pub.publish_json(
            layout.static_key("kings_index"),
            schema.KingsIndexFeed(kings=kings_copy, latest_king_id=king_id),
            endpoint_name="kings_index",
            artifact_kind=ArtifactKind.KING_MANIFEST,
            miner_status=status,
            is_king=is_king,
            king_id=king_id,
            immediate=True,
        )

        now = float(self._clock())
        with self._lock:
            self._live_king = [
                k
                for k in self._live_king
                if not (k.epoch == king_manifest.epoch_id and k.hotkey == king_manifest.miner_hotkey)
            ]
            self._live_king.append(
                schema.LiveKingChange(
                    ts=king_manifest.crowned_at,
                    hotkey=king_manifest.miner_hotkey,
                    score=float(king_manifest.composite_score),
                    epoch=king_manifest.epoch_id,
                )
            )
            ev_key = (king_manifest.epoch_id, king_manifest.miner_hotkey)
            existing = self._live_evals.get(ev_key)
            if existing is not None:
                self._live_evals[ev_key] = dataclasses.replace(
                    existing,
                    uid=int(king_manifest.miner_uid),
                    status="won",
                    score=float(king_manifest.composite_score),
                    finished_at=existing.finished_at or king_manifest.crowned_at,
                )
        self._publish_live_history(now, immediate=True)

        if network_status is not None:
            self.on_network_status(network_status, immediate=True)

    def on_epoch_close(
        self,
        epoch_status: schema.EpochStatusFeed,
        final_scores: schema.ScoresFeed,
        network_status: schema.NetworkStatusFeed | None = None,
    ) -> None:
        now = float(self._clock())
        epoch_id = epoch_status.epoch_id

        # Finalize rollout JSONL streams and manifest with immutable Cache-Control
        with self._lock:
            seat_items = [
                (sid, list(recs))
                for (eid, sid), recs in sorted(self._rollouts.items())
                if eid == epoch_id
            ]
        final_refs: list[schema.RolloutSeatRef] = []
        for seat_id, records in seat_items:
            key = layout.epoch_rollouts_seat_key(epoch_id, seat_id)
            _, digest = self._pub.publish_jsonl(
                key,
                records,
                endpoint_name="epoch_rollouts_seat",
                artifact_kind=ArtifactKind.ROLLOUT,
                finalized=True,
                immediate=True,
            )
            hotkey = records[-1].miner_hotkey if records else ""
            final_refs.append(
                schema.RolloutSeatRef(
                    seat_id=seat_id,
                    miner_hotkey=hotkey,
                    key=key,
                    line_count=len(records),
                    sha256=digest,
                    updated_at=schema.format_utc_iso(now),
                )
            )
        if final_refs:
            self._pub.publish_json(
                layout.epoch_rollouts_manifest_key(epoch_id),
                schema.RolloutsManifestFeed(
                    epoch_id=epoch_id,
                    seats=final_refs,
                    finalized=True,
                    updated_at=schema.format_utc_iso(now),
                ),
                endpoint_name="epoch_rollouts_manifest",
                artifact_kind=ArtifactKind.GENERIC_FEED,
                finalized=True,
                immediate=True,
            )

        # Finalize scores (immutable) + update scores/latest.json (live)
        self.on_score(final_scores, finalized=True)

        enriched = self._enrich_epoch_status(epoch_status, now=now)
        with self._lock:
            self._last_epoch_status = enriched
            self._running_seats = 0

        # Update epoch_status, live_series, live_history, and network_status immediately
        self._pub.publish_json(
            layout.static_key("epoch_status"),
            enriched,
            endpoint_name="epoch_status",
            artifact_kind=ArtifactKind.GENERIC_FEED,
            immediate=True,
        )
        self._publish_live_series(now, immediate=True)
        self._publish_live_history(now, immediate=True)
        if network_status is not None:
            self.on_network_status(network_status, immediate=True)

    def flush(self, timeout_s: float = 5.0) -> bool:
        return self._pub.flush(timeout_s=timeout_s)

    def close(self, timeout_s: float = 5.0) -> None:
        self._pub.close(timeout_s=timeout_s)
