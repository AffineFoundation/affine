"""Persistent shared NVMe compile and autotune caches (Triton, FLA, Inductor).

Sets shared environment variables across trainer processes and epochs, and
installs a multi-process-safe disk cache around ``triton.runtime.autotuner.Autotuner``
so FLA's sequence-length-keyed autotuning decisions persist across fresh processes
even on Triton/FLA versions that only keep ``Autotuner.cache`` in memory.
"""

from __future__ import annotations

import ast
import fcntl
import functools
import hashlib
import json
import os
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SHARED_CACHE_DIR = Path("/root/ts/cache/fast-shared")


def build_shared_cache_env(cache_dir: Path | str = DEFAULT_SHARED_CACHE_DIR) -> dict[str, str]:
    """Create shared NVMe cache directories and return the env vars to export."""
    root = Path(cache_dir)
    triton_dir = root / "triton"
    inductor_dir = root / "inductor"
    fla_dir = root / "fla"
    autotune_dir = root / "autotune"
    for d in (triton_dir, inductor_dir, fla_dir, autotune_dir):
        d.mkdir(parents=True, exist_ok=True)
    return {
        "TRITON_CACHE_DIR": str(triton_dir),
        "TRITON_CACHE_AUTOTUNING": "1",
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
        "FLA_CACHE_DIR": str(fla_dir),
        "TSARENA_FAST_AUTOTUNE_CACHE_DIR": str(autotune_dir),
    }


def apply_cache_env(
    cache_dir: Path | str = DEFAULT_SHARED_CACHE_DIR,
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Populate ``env`` (default ``os.environ``) with shared NVMe cache settings."""
    updates = build_shared_cache_env(cache_dir)
    target = os.environ if env is None else env
    target.update(updates)
    return updates


def _device_fingerprint() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            return f"cuda:{props.name}:{props.major}.{props.minor}"
    except Exception:
        pass
    return "cpu"


def _triton_version() -> str:
    try:
        import triton

        return str(getattr(triton, "__version__", "unknown"))
    except Exception:
        return "none"


def _tuner_identity(tuner: Any) -> str:
    fn = getattr(tuner, "fn", None)
    inner = getattr(fn, "fn", fn)
    mod = getattr(inner, "__module__", "")
    qual = getattr(inner, "__qualname__", getattr(inner, "__name__", repr(fn)))
    keys = tuple(getattr(tuner, "keys", ()))
    raw = json.dumps(
        {
            "fn": f"{mod}.{qual}",
            "keys": [str(k) for k in keys],
            "device": _device_fingerprint(),
            "triton": _triton_version(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _config_signature(cfg: Any) -> list[Any]:
    kwargs = getattr(cfg, "kwargs", {}) or {}
    return [
        sorted((str(k), _json_scalar(v)) for k, v in kwargs.items()),
        getattr(cfg, "num_warps", None),
        getattr(cfg, "num_stages", None),
        getattr(cfg, "num_ctas", 1),
        getattr(cfg, "maxnreg", None),
    ]


def _json_scalar(val: Any) -> Any:
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    return repr(val)


def _encode_key(key: Any) -> str:
    return repr(key)


def _decode_key(raw: str) -> Any:
    return ast.literal_eval(raw)


@dataclass
class AutotuneDiskCache:
    """Thread-safe, multi-process-safe persistent cache for Triton/FLA Autotuner."""

    cache_dir: Path
    active: bool = False
    hydrated_keys: int = 0
    saved_keys: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _hydrated_ids: set[int] = field(default_factory=set, repr=False)
    _persisted_keys: dict[int, set[str]] = field(default_factory=dict, repr=False)

    def _path_for(self, tuner: Any) -> Path:
        return self.cache_dir / f"{_tuner_identity(tuner)}.json"

    def hydrate(self, tuner: Any) -> int:
        tid = id(tuner)
        with self._lock:
            if tid in self._hydrated_ids:
                return 0
            self._hydrated_ids.add(tid)
            path = self._path_for(tuner)
            if not path.exists():
                self._persisted_keys[tid] = set()
                return 0
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._persisted_keys[tid] = set()
                return 0
            if not isinstance(data, dict):
                self._persisted_keys[tid] = set()
                return 0
            configs = getattr(tuner, "configs", ()) or ()
            by_sig = {json.dumps(_config_signature(c), sort_keys=True): c for c in configs}
            cache = getattr(tuner, "cache", None)
            if not isinstance(cache, dict):
                self._persisted_keys[tid] = set()
                return 0
            loaded = 0
            persisted: set[str] = set()
            for raw_key, sig_val in data.items():
                sig_key = json.dumps(sig_val, sort_keys=True)
                cfg = by_sig.get(sig_key)
                if cfg is None:
                    continue
                try:
                    key = _decode_key(raw_key)
                except (SyntaxError, ValueError):
                    continue
                if key not in cache:
                    cache[key] = cfg
                    loaded += 1
                persisted.add(raw_key)
            self._persisted_keys[tid] = persisted
            self.hydrated_keys += loaded
            return loaded

    def flush_new(self, tuner: Any) -> int:
        tid = id(tuner)
        with self._lock:
            cache = getattr(tuner, "cache", None)
            if not isinstance(cache, dict) or not cache:
                return 0
            persisted = self._persisted_keys.setdefault(tid, set())
            new_entries: dict[str, list[Any]] = {}
            for key, cfg in list(cache.items()):
                raw_key = _encode_key(key)
                if raw_key in persisted:
                    continue
                # Verify key is round-trippable with literal_eval before saving.
                try:
                    if _decode_key(raw_key) != key:
                        continue
                except (SyntaxError, ValueError):
                    continue
                new_entries[raw_key] = _config_signature(cfg)
            if not new_entries:
                return 0

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self._path_for(tuner)
            lock_path = path.with_suffix(".lock")
            with lock_path.open("a+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    merged: dict[str, Any] = {}
                    if path.exists():
                        with suppress(OSError, json.JSONDecodeError):
                            existing = json.loads(path.read_text(encoding="utf-8"))
                            if isinstance(existing, dict):
                                merged.update(existing)
                    merged.update(new_entries)
                    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
                    tmp.write_text(json.dumps(merged, sort_keys=True), encoding="utf-8")
                    os.replace(tmp, path)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            persisted.update(new_entries.keys())
            self.saved_keys += len(new_entries)
            return len(new_entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_dir": str(self.cache_dir),
            "active": self.active,
            "hydrated_keys": self.hydrated_keys,
            "saved_keys": self.saved_keys,
        }


def install_autotune_disk_cache(
    cache_dir: Path | str,
    tuner_cls: type | None = None,
) -> AutotuneDiskCache:
    """Wrap ``triton.runtime.autotuner.Autotuner.run`` to persist best configs on disk."""
    root = Path(cache_dir)
    autotune_dir = root / "autotune" if root.name != "autotune" else root
    autotune_dir.mkdir(parents=True, exist_ok=True)
    disk_cache = AutotuneDiskCache(cache_dir=autotune_dir, active=False)

    if tuner_cls is None:
        try:
            from triton.runtime.autotuner import Autotuner

            tuner_cls = Autotuner
        except ImportError:
            return disk_cache

    orig_run = tuner_cls.run
    # Avoid double-wrapping the same class with the same cache dir.
    if getattr(orig_run, "_tsarena_autotune_cache_dir", None) == str(autotune_dir):
        disk_cache.active = True
        return disk_cache

    @functools.wraps(orig_run)
    def cached_run(self, *args, **kwargs):
        disk_cache.hydrate(self)
        result = orig_run(self, *args, **kwargs)
        disk_cache.flush_new(self)
        return result

    cached_run._tsarena_autotune_cache_dir = str(autotune_dir)  # type: ignore[attr-defined]
    tuner_cls.run = cached_run
    disk_cache.active = True
    return disk_cache
