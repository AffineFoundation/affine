"""Read-only telemetry sync: mirror public SN120 v2 telemetry keys from R2 into the website directory.

    python v2/site/telemetry_pull.py --site-dir <dir> [--max-file-mb 128] [--loop --interval-s 5]

The store comes from the ``SN120_R2_*`` variables, falling back to plain
``R2_*`` names (``sn120_v2.r2_names.store_env``). A read-only token is enough:
this command never writes to the store.

  --site-dir     the directory that the web server serves. It must exist.
  --max-file-mb  skip objects (such as king LoRA files) above this size in MiB (default 128).
  --loop         run continuously, syncing every ``--interval-s`` seconds.
  --interval-s   seconds between loop iterations (default 5, minimum 2).

Only allowlisted keys under ``public/telemetry/`` (matching
``tsarena/tsarena/telemetry/layout.py``) are mirrored into
``<site>/public/telemetry/``. Every file is written atomically via a temporary
file and ``os.replace``. Ownership is tracked in
``public/telemetry/.sync_index.json`` so vanished objects are removed locally
without ever deleting files this command did not write. Nothing outside
``<site>/public/telemetry/`` is ever touched.

Defence in depth: any JSON/JSONL object whose bytes match secret-like patterns
(private keys, AWS keys, Bearer tokens, signed URLs, named secrets, raw IPv4
addresses) is refused without being written; only the key name is logged and
the run returns non-zero.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build
from sn120_v2.errors import V2Error
from sn120_v2.r2 import R2Store
from sn120_v2.r2_names import store_env

TELEMETRY_PREFIX = "public/telemetry/"
SYNC_INDEX_KEY = "public/telemetry/.sync_index.json"
SYNC_INDEX_SCHEMA = "sn120-v2-telemetry-sync-index-1"
LOCK_FILENAME = ".sync.lock"
STALE_TMP_S = 3600
MIN_INTERVAL_S = 2.0
DEFAULT_INTERVAL_S = 5.0
DEFAULT_MAX_FILE_MB = 128

_PART = r"[A-Za-z0-9][A-Za-z0-9._-]*"

STATIC_KEYS = frozenset({
    "public/telemetry/index.json",
    "public/telemetry/network_status.json",
    "public/telemetry/epoch_status.json",
    "public/telemetry/live_series.json",
    "public/telemetry/live_history.json",
    "public/telemetry/hparams.json",
    "public/telemetry/global_env_pool.json",
    "public/telemetry/eval_pool.json",
    "public/telemetry/active_eval_tasks.json",
    "public/telemetry/machines.json",
    "public/telemetry/queue_and_training.json",
    "public/telemetry/scores/latest.json",
    "public/telemetry/kings/index.json",
    "public/telemetry/kings/latest.json",
})

_EPOCH_SCORES_RE = re.compile(rf"^public/telemetry/epochs/{_PART}/scores\.json\Z")
_EPOCH_ROLLOUTS_MANIFEST_RE = re.compile(rf"^public/telemetry/epochs/{_PART}/rollouts/manifest\.json\Z")
_EPOCH_ROLLOUTS_SEAT_RE = re.compile(rf"^public/telemetry/epochs/{_PART}/rollouts/seat_{_PART}\.jsonl\Z")
_KING_MANIFEST_RE = re.compile(rf"^public/telemetry/kings/{_PART}/manifest\.json\Z")
_KING_BATCH_RE = re.compile(rf"^public/telemetry/kings/{_PART}/batch\.json\Z")
_KING_LORA_RE = re.compile(rf"^public/telemetry/kings/{_PART}/lora/{_PART}\Z")

DYNAMIC_PATTERNS = (
    _EPOCH_SCORES_RE,
    _EPOCH_ROLLOUTS_MANIFEST_RE,
    _EPOCH_ROLLOUTS_SEAT_RE,
    _KING_MANIFEST_RE,
    _KING_BATCH_RE,
    _KING_LORA_RE,
)

# Conservative defence-in-depth secret patterns for JSON/JSONL payloads.
_PEM_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE)
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_KNOWN_TOKEN_RE = re.compile(
    r"(?:"
    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}\b"
    r"|\bhf_[A-Za-z0-9]{20,}\b"
    r")"
)
_SIGNED_URL_RE = re.compile(r"(?i)X-Amz-(?:Signature|Credential)=")
_NAMED_SECRET_RE = re.compile(
    r"(?i)[\"']?(?:[A-Za-z0-9_-]*[_-])?"
    r"(?:api[_-]?key|access[_-]?key(?:_id)?|secret(?:_access)?[_-]?key|private[_-]?key"
    r"|secret|token|password|passwd|passphrase|credential|mnemonic|seed[_-]?phrase)"
    r"[\"']?\s*[:=]\s*[\"']?(?!\[REDACTED\])(?:[0-9a-fA-F]{32,}|[A-Za-z0-9._~+/=-]{20,})[\"']?"
)
_HEX_KEY_SECRET_RE = re.compile(
    r"(?i)[\"']?key[\"']?\s*[:=]\s*[\"']?[0-9a-fA-F]{32,}[\"']?"
)
_IPV4_RE = re.compile(r"(?<![\w.])((?:\d{1,3}\.){3}\d{1,3})(?::\d{1,5})?(?!\w|\.\d)")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", _PEM_PRIVATE_KEY_RE),
    ("aws_access_key", _AWS_KEY_RE),
    ("bearer_token", _BEARER_RE),
    ("api_token", _KNOWN_TOKEN_RE),
    ("signed_url", _SIGNED_URL_RE),
    ("named_secret", _NAMED_SECRET_RE),
    ("hex_key_secret", _HEX_KEY_SECRET_RE),
)

FAILURES = (V2Error, KeyError, OSError, ValueError, TypeError, AttributeError)


class Refused(ValueError):
    """The sync refuses an unsafe path, corrupt index, or unowned file."""


@dataclass(frozen=True)
class RemoteObject:
    key: str
    etag: str | None = None
    size: int | None = None


def is_allowed_key(key: str) -> bool:
    """Return True iff ``key`` matches an allowlisted ``public/telemetry/`` layout shape."""
    if not isinstance(key, str) or not key.startswith(TELEMETRY_PREFIX):
        return False
    if "\\" in key or "\x00" in key or "\n" in key or "\r" in key:
        return False
    if ".." in key.split("/"):
        return False
    return key in STATIC_KEYS or any(pattern.fullmatch(key) for pattern in DYNAMIC_PATTERNS)


def is_king_key(key: str) -> bool:
    return bool(_KING_MANIFEST_RE.fullmatch(key) or _KING_BATCH_RE.fullmatch(key) or _KING_LORA_RE.fullmatch(key))


def is_king_lora_key(key: str) -> bool:
    return bool(_KING_LORA_RE.fullmatch(key))


def is_epoch_scores_key(key: str) -> bool:
    return bool(_EPOCH_SCORES_RE.fullmatch(key))


def is_epoch_rollouts_manifest_key(key: str) -> bool:
    return bool(_EPOCH_ROLLOUTS_MANIFEST_RE.fullmatch(key))


def is_json_or_jsonl(key: str) -> bool:
    return key.endswith((".json", ".jsonl"))


def find_secret_pattern(data: bytes) -> str | None:
    """Scan JSON/JSONL bytes for secret-like patterns. Returns a generic category or None."""
    text = data.decode("utf-8", errors="replace")
    for kind, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return kind
    for match in _IPV4_RE.finditer(text):
        try:
            ipaddress.IPv4Address(match.group(1))
            return "ipv4_address"
        except ValueError:
            continue
    return None


def list_remote_objects(store: Any, prefix: str = TELEMETRY_PREFIX) -> list[RemoteObject]:
    """List objects under ``prefix`` with ETag and size when the store exposes S3 metadata."""
    if all(hasattr(store, attr) for attr in ("_s3", "_bucket", "_prefix", "_guard")):
        objects: list[RemoteObject] = []
        with store._guard("list", prefix):
            pages = store._s3.get_paginator("list_objects_v2").paginate(
                Bucket=store._bucket,
                Prefix=store._prefix + prefix,
            )
            for page in pages:
                for item in page.get("Contents", []):
                    key = item["Key"][len(store._prefix):]
                    etag = str(item.get("ETag") or "").strip('"') or None
                    size = int(item["Size"]) if "Size" in item else None
                    objects.append(RemoteObject(key=key, etag=etag, size=size))
        return sorted(objects, key=lambda obj: obj.key)
    return [RemoteObject(key=key) for key in sorted(store.list(prefix))]


def _is_finalized_json(data: bytes) -> bool:
    try:
        doc = json.loads(data)
    except ValueError:
        return False
    return isinstance(doc, dict) and doc.get("finalized") is True


class TelemetrySync:
    """One read-only sync pass from ``public/telemetry/`` in R2 into ``<site>/public/telemetry/``."""

    def __init__(self, store: Any, site: Path, now: int, max_bytes: int = DEFAULT_MAX_FILE_MB << 20) -> None:
        self.store = store
        self.site = site
        self.now = now
        self.max_bytes = max_bytes
        self.telemetry_root = (self.site.resolve() / "public" / "telemetry")
        self.owned: dict[str, dict[str, Any]] = self._load_index()
        self.saved: dict[str, dict[str, Any]] = {k: dict(v) for k, v in self.owned.items()}
        self.problems: list[str] = []
        self.notes: list[str] = []
        self.copied = 0
        self.same = 0
        self.removed = 0
        self.skipped = 0

    def _load_index(self) -> dict[str, dict[str, Any]]:
        path = self.site / SYNC_INDEX_KEY
        if not path.exists():
            return {}
        try:
            doc = json.loads(path.read_bytes())
            if doc.get("schema") != SYNC_INDEX_SCHEMA or not isinstance(doc.get("files"), dict):
                raise ValueError("unexpected schema or files map")
            owned: dict[str, dict[str, Any]] = {}
            for key, meta in doc["files"].items():
                if isinstance(key, str) and is_allowed_key(key) and isinstance(meta, dict):
                    owned[key] = {
                        "etag": meta.get("etag") if isinstance(meta.get("etag"), str) else None,
                        "sha256": meta.get("sha256") if isinstance(meta.get("sha256"), str) else None,
                        "size": int(meta["size"]) if isinstance(meta.get("size"), int) else None,
                        "immutable": bool(meta.get("immutable", False)),
                    }
            return owned
        except FAILURES as error:
            raise Refused(
                f"{SYNC_INDEX_KEY} is not a valid telemetry sync index ({type(error).__name__})"
            ) from None

    def _save_index(self) -> None:
        if self.owned == self.saved:
            return
        index_path = self.site / SYNC_INDEX_KEY
        index_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema": SYNC_INDEX_SCHEMA,
            "updated_at": self.now,
            "files": {key: self.owned[key] for key in sorted(self.owned)},
        }
        build.write(index_path, json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"))
        self.saved = {k: dict(v) for k, v in self.owned.items()}

    def _target_path(self, key: str) -> Path:
        if not is_allowed_key(key):
            raise Refused(f"{key!r} is outside the telemetry allowlist")
        path = self.site / key
        resolved = path.resolve(strict=False)
        if not resolved.is_relative_to(self.telemetry_root) or resolved == self.telemetry_root:
            raise Refused(f"{key!r} resolves outside public/telemetry/")
        return path

    def _clean_stale_tmp(self) -> None:
        root = self.site / "public" / "telemetry"
        if not root.is_dir() or root.is_symlink():
            return
        for path in root.rglob(".tmp-*"):
            if path.is_file() and not path.is_symlink() and self.now - path.stat().st_mtime > STALE_TMP_S:
                path.unlink(missing_ok=True)

    def _remove_owned(self, key: str) -> None:
        path = self._target_path(key)
        if path.is_symlink():
            self.problems.append(f"refused removing symlink {key}")
            return
        path.unlink(missing_ok=True)
        parent = path.parent
        while parent != self.site / "public" / "telemetry":
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        self.owned.pop(key, None)
        self.removed += 1

    def run(self) -> int:
        self._clean_stale_tmp()
        remote_objects = list_remote_objects(self.store, TELEMETRY_PREFIX)
        allowed_objects: list[RemoteObject] = []
        for obj in remote_objects:
            if is_allowed_key(obj.key):
                allowed_objects.append(obj)
            else:
                self.skipped += 1

        present_keys = {obj.key for obj in allowed_objects}

        for obj in allowed_objects:
            self._sync_object(obj)

        for vanished_key in sorted(set(self.owned) - present_keys):
            self._remove_owned(vanished_key)

        self._save_index()
        return 1 if self.problems else 0

    def _sync_object(self, obj: RemoteObject) -> None:
        key = obj.key
        path = self._target_path(key)
        entry = self.owned.get(key)
        if path.is_symlink():
            self.problems.append(f"refused {key}: target is a symlink")
            return
        local_ok = path.is_file()

        # Immutable keys (kings/{id}/* and finalized epochs/{id}/scores.json) are copied once.
        if entry is not None and entry.get("immutable") and local_ok:
            self.same += 1
            return

        # Fast-path skip when ETag and size match our index and local file is intact.
        if (
            entry is not None
            and local_ok
            and obj.etag is not None
            and entry.get("etag") == obj.etag
            and (obj.size is None or entry.get("size") == obj.size)
        ):
            self.same += 1
            return

        # Enforce size cap before downloading (primarily for kings/{id}/lora/*).
        size = obj.size if obj.size is not None else self.store.size(key)
        if size > self.max_bytes:
            self.notes.append(f"{key} has {size} bytes, above --max-file-mb: not copied")
            self.skipped += 1
            return

        data = self.store.get(key)
        if len(data) > self.max_bytes:
            self.notes.append(f"{key} has {len(data)} bytes, above --max-file-mb: not copied")
            self.skipped += 1
            return

        # Defence-in-depth secret scan on JSON/JSONL objects before writing anything.
        if is_json_or_jsonl(key):
            secret_kind = find_secret_pattern(data)
            if secret_kind is not None:
                self.problems.append(f"refused {key}: secret-like pattern ({secret_kind})")
                return

        # Never overwrite an existing file we did not write if its bytes differ.
        if path.exists() and entry is None:
            if not (local_ok and path.read_bytes() == data):
                self.problems.append(f"refused {key}: exists in site directory and was not written by telemetry_pull")
                return

        sha = hashlib.sha256(data).hexdigest()
        immutable = is_king_key(key)
        if not immutable and (is_epoch_scores_key(key) or is_epoch_rollouts_manifest_key(key)):
            immutable = _is_finalized_json(data)

        unchanged = entry is not None and local_ok and entry.get("sha256") == sha
        self.owned[key] = {
            "etag": obj.etag,
            "sha256": sha,
            "size": len(data),
            "immutable": immutable,
        }
        self._save_index()

        if unchanged:
            self.same += 1
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        build.write(path, data)
        self.copied += 1


def run_once(store: Any, site: Path, max_bytes: int, now: int) -> int:
    sync = TelemetrySync(store, site, now=now, max_bytes=max_bytes)
    rc = sync.run()
    for note in sync.notes:
        print(f"telemetry_pull: note: {note}", file=sys.stderr)
    for problem in sync.problems:
        print(f"telemetry_pull: FAILED {problem}", file=sys.stderr)
    print(
        f"telemetry_pull: wrote {sync.copied}, unchanged {sync.same}, "
        f"removed {sync.removed}, skipped {sync.skipped}, failed {len(sync.problems)}"
    )
    return rc


def run_loop(
    store: Any,
    site: Path,
    max_bytes: int,
    interval_s: float,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    max_iterations: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> int:
    """Run telemetry sync in a loop. Returns the last iteration exit code (0 on clean stop)."""
    iterations = 0
    last_rc = 0
    while True:
        if should_stop is not None and should_stop():
            break
        start = clock()
        try:
            last_rc = run_once(store, site, max_bytes, now=int(start))
        except (V2Error, Refused, OSError) as error:
            last_rc = 1
            print(f"telemetry_pull: FAILED {error}; retrying after interval", file=sys.stderr)
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        if should_stop is not None and should_stop():
            break
        elapsed = max(0.0, clock() - start)
        delay = max(0.0, interval_s - elapsed)
        sleep(delay)
    return last_rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--site-dir", required=True, type=Path, help="the directory that the web server serves; it must exist")
    parser.add_argument("--max-file-mb", type=int, default=DEFAULT_MAX_FILE_MB, help="skip objects above this size in MiB (default 128)")
    parser.add_argument("--loop", action="store_true", help="run continuously on --interval-s")
    parser.add_argument("--interval-s", type=float, default=DEFAULT_INTERVAL_S, help="seconds between loop iterations (default 5, min 2)")
    args = parser.parse_args(argv)

    if args.max_file_mb < 1:
        parser.error("--max-file-mb must be at least 1")
    if args.interval_s < MIN_INTERVAL_S:
        parser.error(f"--interval-s must be at least {int(MIN_INTERVAL_S)}")

    site = args.site_dir
    if not site.is_dir():
        print(f"telemetry_pull: FAILED {site} is not a directory; nothing written", file=sys.stderr)
        return 1

    try:
        env = store_env(os.environ)
    except V2Error as error:
        print(f"telemetry_pull: FAILED {error}; nothing written", file=sys.stderr)
        return 1

    telemetry_dir = site / "public" / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    lock_path = telemetry_dir / LOCK_FILENAME
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = R2Store.from_env(env)
        max_bytes = args.max_file_mb << 20
        if not args.loop:
            return run_once(store, site, max_bytes=max_bytes, now=int(time.time()))

        stopping = False

        def _handle_stop(_signum: int, _frame: Any) -> None:
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)
        rc = run_loop(
            store,
            site,
            max_bytes=max_bytes,
            interval_s=args.interval_s,
            should_stop=lambda: stopping,
        )
        return 0 if stopping else rc
    except BlockingIOError:
        print("telemetry_pull: FAILED another telemetry_pull runs on this directory; nothing written", file=sys.stderr)
    except (V2Error, Refused) as error:
        print(f"telemetry_pull: FAILED {error}; nothing written", file=sys.stderr)
    finally:
        os.close(lock_fd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
