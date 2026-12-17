"""Training wrapper: optional CUDA memory fraction + telemetry to progress.jsonl.

Launched by ``run_pod.py`` per LoRA instead of ``python -m sn120_v2.gpu.train_job``
directly. Monkeypatches ``sn120_v2.gpu`` entry points in memory (without modifying
``v2/``) to record phase boundaries and periodic (~20 s) progress ticks into
``<job_dir>/progress.jsonl``, then calls ``train_job.main(job_dir)`` unchanged.
Results are bit-identical to calling ``train_job`` directly.
"""

from __future__ import annotations

import functools
import gc
import json
import os
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_INTERVAL_S = 20.0
PHASES = ("tokenize", "load", "warm_up", "score_old", "train")


def _utc_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _max_mem_bytes() -> int:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        count = torch.cuda.device_count()
        if count <= 0:
            return 0
        return max(int(torch.cuda.max_memory_allocated(i)) for i in range(count))
    except Exception:
        return 0


def _row_tokens(row: dict) -> int:
    return len(row["prompt_ids"]) + len(row["tokens"])


def _updates_per_pass(n_rows: int, minibatches: int) -> int:
    return max(1, min(minibatches, n_rows))


def phase_bucket(phase: str) -> str:
    """Map a phase label such as 'train update 1/8' to its top-level bucket."""
    if not phase:
        return "other"
    head = phase.split()[0]
    return head if head in PHASES else phase


def format_progress_line(rec: dict) -> str:
    """Format one progress.jsonl record for compact run_pod.py log output."""
    parts = [f"phase={rec.get('phase', '?')!r}"]
    if rec.get("stage") is not None:
        parts.append(f"stage={rec['stage']}")
    r_done = rec.get("rows_done")
    r_total = rec.get("rows_total")
    if r_done is not None:
        parts.append(f"rows={r_done}/{r_total}" if r_total is not None else f"rows={r_done}")
    t_done = rec.get("tokens_done")
    t_total = rec.get("tokens_total")
    if t_done is not None:
        parts.append(f"tokens={t_done}/{t_total}" if t_total is not None else f"tokens={t_done}")
    tok_s = rec.get("tokens_s")
    if tok_s:
        parts.append(f"tok/s={tok_s:.1f}")
    mem_b = rec.get("max_mem_bytes") or 0
    if mem_b > 0:
        parts.append(f"mem={mem_b / (1024**3):.2f}GiB")
    return " ".join(parts)


def latest_progress_line(path: Path, max_bytes: int = 8192, max_chars: int = 240) -> str:
    """Return a formatted summary of the latest JSON line in progress.jsonl."""
    with suppress(OSError):
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            chunk = f.read().decode("utf-8", errors="replace")
        for line in reversed(chunk.splitlines()):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                return s[:max_chars]
            if isinstance(rec, dict):
                return format_progress_line(rec)[:max_chars]
            return s[:max_chars]
    return ""


def parse_progress_summary(path: Path) -> dict[str, Any]:
    """Aggregate per-phase seconds, tokens/s, rows and peak memory from progress.jsonl."""
    phase_seconds = {k: 0.0 for k in PHASES}
    phase_tokens = {k: 0 for k in PHASES}
    peak_mem_bytes = 0
    rows = 0
    active_rows = 0
    if path.exists():
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            mem_b = int(rec.get("max_mem_bytes") or 0)
            if mem_b > peak_mem_bytes:
                peak_mem_bytes = mem_b
            if rec.get("event") != "end":
                continue
            bucket = phase_bucket(str(rec.get("phase", "")))
            if bucket in phase_seconds:
                phase_seconds[bucket] += float(rec.get("phase_elapsed_s") or 0.0)
                phase_tokens[bucket] += int(rec.get("tokens_done") or 0)
            if bucket == "tokenize":
                rows += int(rec.get("rows_done") or 0)
                if rec.get("active_rows") is not None:
                    active_rows += int(rec["active_rows"])
    phase_seconds = {k: round(v, 3) for k, v in phase_seconds.items()}
    phase_tokens_s = {
        k: round(phase_tokens[k] / phase_seconds[k], 1) if phase_seconds[k] > 0 and phase_tokens[k] > 0 else 0.0
        for k in PHASES
    }
    return {
        "rows": rows,
        "active_rows": active_rows,
        "phase_seconds": phase_seconds,
        "phase_tokens": phase_tokens,
        "phase_tokens_s": phase_tokens_s,
        "peak_memory_bytes": peak_mem_bytes,
        "peak_memory_gib": round(peak_mem_bytes / (1024**3), 3),
    }


class ProgressTracker:
    """Thread-safe phase and periodic progress writer for one training job."""

    def __init__(
        self,
        progress_path: Path,
        interval_s: float = DEFAULT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        mem_fn: Callable[[], int] = _max_mem_bytes,
    ):
        self.path = Path(progress_path)
        self.interval_s = interval_s
        self.clock = clock
        self.mem_fn = mem_fn
        self.t0 = self.clock()
        self._lock = threading.Lock()
        self._tls = threading.local()

        self.staged = False
        self._stage: int | None = None
        self._phase = "init"
        self._phase_t0 = self.t0
        self._last_emit = self.t0
        self._rows_done = 0
        self._rows_total: int | None = None
        self._tokens_done = 0
        self._tokens_total: int | None = None

        self._update = 1
        self._updates_total: int | None = None
        self._grpo_rows = 0
        self._grpo_tokens = 0
        self._load_count = 0
        self._score_old_threads = 0
        self._train_threads = 0
        self._in_warm_up = False

    def _emit_locked(
        self,
        event: str,
        *,
        phase: str | None = None,
        rows_done: int | None = None,
        rows_total: int | None = None,
        tokens_done: int | None = None,
        tokens_total: int | None = None,
        phase_elapsed_s: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        now = self.clock()
        ph = self._phase if phase is None else phase
        p_elapsed = (now - self._phase_t0) if phase_elapsed_s is None else phase_elapsed_s
        r_done = self._rows_done if rows_done is None else rows_done
        r_total = self._rows_total if rows_total is None else rows_total
        t_done = self._tokens_done if tokens_done is None else tokens_done
        t_total = self._tokens_total if tokens_total is None else tokens_total
        tok_s = round(t_done / p_elapsed, 1) if p_elapsed > 0 and t_done else 0.0
        mem_b = int(self.mem_fn())
        rec: dict[str, Any] = {
            "ts": _utc_ts(),
            "elapsed_s": round(now - self.t0, 3),
            "phase": ph,
            "event": event,
            "rows_done": r_done,
            "rows_total": r_total,
            "tokens_done": t_done,
            "tokens_total": t_total,
            "phase_elapsed_s": round(p_elapsed, 3),
            "tokens_s": tok_s,
            "max_mem_bytes": mem_b,
            "max_mem_gib": round(mem_b / (1024**3), 3),
        }
        if self._stage is not None:
            rec["stage"] = self._stage
        if extra:
            rec.update(extra)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        self._last_emit = now

    def start_tokenize(self, raw_rows: int) -> None:
        with self._lock:
            if self.staged:
                self._stage = 0 if self._stage is None else self._stage + 1
            self._update = 1
            self._updates_total = None
            self._phase = "tokenize"
            self._phase_t0 = self.clock()
            self._rows_done = 0
            self._rows_total = raw_rows
            self._tokens_done = 0
            self._tokens_total = None
            self._emit_locked("start", phase_elapsed_s=0.0)

    def end_tokenize(
        self,
        encoded_rows: int,
        raw_rows: int,
        total_tokens: int,
        active_rows: int,
        grpo_rows: int,
        grpo_tokens: int,
        updates_total: int,
    ) -> None:
        with self._lock:
            self._grpo_rows = grpo_rows
            self._grpo_tokens = grpo_tokens
            self._updates_total = updates_total
            self._rows_done = encoded_rows
            self._rows_total = raw_rows
            self._tokens_done = total_tokens
            self._tokens_total = total_tokens
            self._emit_locked("end", extra={"active_rows": active_rows, "updates_total": updates_total})

    def start_load(self) -> None:
        with self._lock:
            self._phase = "load"
            self._phase_t0 = self.clock()
            self._rows_done = self._load_count
            self._rows_total = None
            self._tokens_done = 0
            self._tokens_total = 0
            self._emit_locked("start", phase_elapsed_s=0.0)

    def end_load(self) -> None:
        with self._lock:
            self._load_count += 1
            self._rows_done = self._load_count
            self._emit_locked("end")

    def start_warm_up(self, n_tokens: int) -> None:
        with self._lock:
            self._in_warm_up = True
            self._phase = "warm_up"
            self._phase_t0 = self.clock()
            self._rows_done = 0
            self._rows_total = 1
            self._tokens_done = 0
            self._tokens_total = n_tokens
            self._emit_locked("start", phase_elapsed_s=0.0)

    def end_warm_up(self, n_tokens: int) -> None:
        with self._lock:
            self._rows_done = 1
            self._tokens_done = n_tokens
            self._emit_locked("end")
            self._in_warm_up = False

    def enter_score_old(self, rows: Sequence[dict]) -> None:
        with self._lock:
            self._score_old_threads += 1
            if self._score_old_threads == 1:
                self._phase = "score_old"
                self._phase_t0 = self.clock()
                self._rows_done = 0
                self._rows_total = self._grpo_rows or len(rows)
                self._tokens_done = 0
                self._tokens_total = self._grpo_tokens or sum(_row_tokens(r) for r in rows)
                self._emit_locked("start", phase_elapsed_s=0.0)

    def exit_score_old(self) -> None:
        with self._lock:
            self._score_old_threads = max(0, self._score_old_threads - 1)
            if self._score_old_threads == 0:
                self._emit_locked("end")

    def enter_train_rows(self, rows: Sequence[dict], n_rows: int) -> None:
        with self._lock:
            self._train_threads += 1
            share_tokens = sum(_row_tokens(r) for r in rows)
            if self._train_threads == 1:
                if self._updates_total is not None:
                    self._phase = f"train update {self._update}/{self._updates_total}"
                else:
                    self._phase = f"train update {self._update}"
                self._phase_t0 = self.clock()
                self._rows_done = 0
                self._rows_total = n_rows
                self._tokens_done = 0
                self._tokens_total = share_tokens
                self._emit_locked(
                    "start",
                    phase_elapsed_s=0.0,
                    extra={"update": self._update, "updates_total": self._updates_total},
                )
            else:
                self._tokens_total = (self._tokens_total or 0) + share_tokens

    def exit_train_rows(self) -> None:
        with self._lock:
            self._train_threads = max(0, self._train_threads - 1)
            if self._train_threads == 0:
                self._emit_locked(
                    "end",
                    extra={"update": self._update, "updates_total": self._updates_total},
                )

    def on_update_done(self, update: int, total: int) -> None:
        with self._lock:
            self._update = update + 2
            self._updates_total = total

    def on_step_tokens(self, n_rows: int, n_tokens: int) -> None:
        with self._lock:
            if self._in_warm_up:
                return
            self._rows_done += n_rows
            self._tokens_done += n_tokens
            if self.clock() - self._last_emit >= self.interval_s:
                self._emit_locked("tick")


def install_patches(
    tracker: ProgressTracker | Callable[[], ProgressTracker],
    train_job_mod: Any,
    packing_mod: Any | None = None,
    staged_mod: Any | None = None,
) -> None:
    """Monkeypatch v2 training modules in memory to report progress to ``tracker``."""
    get_tracker: Callable[[], ProgressTracker] = tracker if callable(tracker) else (lambda _t=tracker: _t)

    def _wrap_encode(orig):
        @functools.wraps(orig)
        def wrapped(tokenizer, rows, recipe, *args, **kwargs):
            tr = get_tracker()
            tr.start_tokenize(len(rows))
            out, dropped = orig(tokenizer, rows, recipe, *args, **kwargs)
            total_tokens = sum(_row_tokens(r) for r in out)
            if out and "kind" in out[0]:
                active = [
                    r
                    for r in out
                    if (r.get("kind") == "sft" and getattr(recipe, "sft_weight", 0) > 0)
                    or (r.get("kind") == "grpo" and r["advantage"] != 0)
                ]
            else:
                active = [r for r in out if r["advantage"] != 0]
            grpo_active = [r for r in active if r.get("kind", "grpo") == "grpo"]
            grpo_tokens = sum(_row_tokens(r) for r in grpo_active)
            updates_total = getattr(recipe, "steps", 1) * _updates_per_pass(
                len(active), getattr(recipe, "minibatches", 1)
            )
            tr.end_tokenize(
                len(out),
                len(rows),
                total_tokens,
                len(active),
                len(grpo_active),
                grpo_tokens,
                updates_total,
            )
            return out, dropped

        return wrapped

    def _wrap_score_old(orig):
        @functools.wraps(orig)
        def wrapped(replica, rows, *args, **kwargs):
            tr = get_tracker()
            depth = getattr(tr._tls, "score_old_depth", 0)
            tr._tls.score_old_depth = depth + 1
            if depth == 0:
                tr.enter_score_old(rows)
            try:
                return orig(replica, rows, *args, **kwargs)
            finally:
                tr._tls.score_old_depth = depth
                if depth == 0:
                    tr.exit_score_old()

        return wrapped

    def _wrap_train_rows(orig, is_method: bool = False):
        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            tr = get_tracker()
            rows = args[1] if len(args) > 1 else kwargs.get("rows", ())
            n_rows = args[2] if len(args) > 2 else kwargs.get("n_rows", len(rows))
            depth = getattr(tr._tls, "train_depth", 0)
            tr._tls.train_depth = depth + 1
            if depth == 0:
                tr.enter_train_rows(rows, int(n_rows))
            try:
                return orig(*args, **kwargs)
            finally:
                tr._tls.train_depth = depth
                if depth == 0:
                    tr.exit_train_rows()

        return wrapped

    def _wrap_set_lr(orig):
        @functools.wraps(orig)
        def wrapped(optimizer, recipe, update, total, *args, **kwargs):
            res = orig(optimizer, recipe, update, total, *args, **kwargs)
            get_tracker().on_update_done(int(update), int(total))
            return res

        return wrapped

    if hasattr(train_job_mod, "encode"):
        wrapped_encode = _wrap_encode(train_job_mod.encode)
        train_job_mod.encode = wrapped_encode
        if staged_mod is not None and hasattr(staged_mod, "encode"):
            staged_mod.encode = wrapped_encode

    replica_cls = getattr(train_job_mod, "Replica", None)
    if replica_cls is not None:
        orig_init = replica_cls.__init__

        @functools.wraps(orig_init)
        def wrapped_init(self, *args, **kwargs):
            tr = get_tracker()
            tr.start_load()
            try:
                return orig_init(self, *args, **kwargs)
            finally:
                tr.end_load()

        replica_cls.__init__ = wrapped_init

        if hasattr(replica_cls, "warm_up"):
            orig_warm_up = replica_cls.warm_up

            @functools.wraps(orig_warm_up)
            def wrapped_warm_up(self, ids, *args, **kwargs):
                tr = get_tracker()
                tr.start_warm_up(len(ids))
                try:
                    return orig_warm_up(self, ids, *args, **kwargs)
                finally:
                    tr.end_warm_up(len(ids))

            replica_cls.warm_up = wrapped_warm_up

        if hasattr(replica_cls, "hidden"):
            orig_hidden = replica_cls.hidden

            @functools.wraps(orig_hidden)
            def wrapped_hidden(self, ids, *args, **kwargs):
                out = orig_hidden(self, ids, *args, **kwargs)
                get_tracker().on_step_tokens(1, len(ids))
                return out

            replica_cls.hidden = wrapped_hidden

        if hasattr(replica_cls, "train_rows"):
            replica_cls.train_rows = _wrap_train_rows(replica_cls.train_rows, is_method=True)

    if hasattr(train_job_mod, "score_old"):
        train_job_mod.score_old = _wrap_score_old(train_job_mod.score_old)

    if hasattr(train_job_mod, "set_lr"):
        wrapped_set_lr = _wrap_set_lr(train_job_mod.set_lr)
        train_job_mod.set_lr = wrapped_set_lr
        if staged_mod is not None and hasattr(staged_mod, "set_lr"):
            staged_mod.set_lr = wrapped_set_lr

    if packing_mod is not None:
        if hasattr(packing_mod, "hidden_batch"):
            orig_hidden_batch = packing_mod.hidden_batch

            @functools.wraps(orig_hidden_batch)
            def wrapped_hidden_batch(replica, rows, *args, **kwargs):
                out = orig_hidden_batch(replica, rows, *args, **kwargs)
                get_tracker().on_step_tokens(len(rows), sum(len(ids) for ids in rows))
                return out

            packing_mod.hidden_batch = wrapped_hidden_batch

        if hasattr(packing_mod, "score_old"):
            packing_mod.score_old = _wrap_score_old(packing_mod.score_old)

        if hasattr(packing_mod, "train_rows"):
            packing_mod.train_rows = _wrap_train_rows(packing_mod.train_rows)

        if hasattr(packing_mod, "packed_rows"):
            packing_mod.packed_rows = _wrap_train_rows(packing_mod.packed_rows)

    if staged_mod is not None:
        if hasattr(staged_mod, "score_old"):
            staged_mod.score_old = _wrap_score_old(staged_mod.score_old)
        if hasattr(staged_mod, "packed_rows"):
            staged_mod.packed_rows = _wrap_train_rows(staged_mod.packed_rows)
        stage_replica_cls = getattr(staged_mod, "StageReplica", None)
        if stage_replica_cls is not None and hasattr(stage_replica_cls, "mixed_rows"):
            stage_replica_cls.mixed_rows = _wrap_train_rows(stage_replica_cls.mixed_rows, is_method=True)
        if hasattr(staged_mod, "run_stages"):
            orig_run_stages = staged_mod.run_stages

            @functools.wraps(orig_run_stages)
            def wrapped_run_stages(*args, **kwargs):
                get_tracker().staged = True
                return orig_run_stages(*args, **kwargs)

            staged_mod.run_stages = wrapped_run_stages


def capture_block_forwards(model: Any) -> list[tuple[Any, Any]]:
    """Record original ``forward`` callables before ``keep_one_graph`` wraps decoder layers."""
    saved = []
    seen: set[int] = set()
    for mod in model.modules():
        if id(mod) not in seen and hasattr(mod, "forward"):
            seen.add(id(mod))
            saved.append((mod, mod.forward))
    return saved


def strip_lora_and_replay(
    model: Any,
    orig_forwards: Sequence[tuple[Any, Any]],
    lora_cls: type | None = None,
) -> tuple[int, int]:
    """Restore original nn.Linear / MoE expert modules and original block forwards on a cached frozen head."""
    stripped = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            is_lora = (
                (isinstance(child, lora_cls) if lora_cls is not None else False)
                or (hasattr(child, "base") and hasattr(child, "lora_A") and hasattr(child, "lora_B"))
                or (hasattr(child, "base") and hasattr(child, "gate_up_lora_A") and hasattr(child, "down_lora_A"))
            )
            if is_lora:
                setattr(module, name, child.base)
                stripped += 1
    restored = 0
    for mod, orig_fwd in orig_forwards:
        if getattr(mod, "forward", None) is not orig_fwd:
            mod.forward = orig_fwd
            restored += 1
    return stripped, restored


class PersistentModelCache:
    """Caches frozen base head(s) across jobs in one long-lived trainer worker process."""

    def __init__(self):
        self.models: dict[tuple[str, str, int], Any] = {}
        self.orig_forwards: dict[tuple[str, str, int], list[tuple[Any, Any]]] = {}
        self.warmed_devices: set[str] = set()
        self.replica_cursor = 0

    def begin_job(self) -> None:
        self.replica_cursor = 0

    def install(self, train_job_mod: Any) -> None:
        orig_load_head = train_job_mod.load_head
        lora_cls = getattr(train_job_mod, "LoraLinear", None)

        @functools.wraps(orig_load_head)
        def cached_load_head(base_dir: str, dtype: str):
            idx = self.replica_cursor
            self.replica_cursor += 1
            key = (str(base_dir), str(dtype), idx)
            if key in self.models:
                model = self.models[key]
                strip_lora_and_replay(model, self.orig_forwards[key], lora_cls=lora_cls)
                return model
            model = orig_load_head(base_dir, dtype)
            self.orig_forwards[key] = capture_block_forwards(model)
            self.models[key] = model
            return model

        train_job_mod.load_head = cached_load_head

        replica_cls = getattr(train_job_mod, "Replica", None)
        if replica_cls is not None and hasattr(replica_cls, "warm_up"):
            orig_warm_up = replica_cls.warm_up

            @functools.wraps(orig_warm_up)
            def cached_warm_up(self_rep, ids):
                dev = str(getattr(self_rep, "device", "cpu"))
                if dev in self.warmed_devices:
                    return None
                res = orig_warm_up(self_rep, ids)
                self.warmed_devices.add(dev)
                return res

            replica_cls.warm_up = cached_warm_up


def _cleanup_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            for idx in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(idx)
    except Exception:
        pass


def _prepare_fast_env():
    """Read FastConfig from env and apply shared cache env BEFORE importing torch/triton."""
    from tsarena.pod.fast import FastConfig, apply_cache_env

    cfg = FastConfig.from_env()
    if cfg.shared_cache:
        apply_cache_env(cfg.cache_dir)
    return cfg


def _install_moe_patches_from_env(train_job_mod: Any, *, staged_mod: Any = None) -> None:
    """Install MoE 3D expert LoRA training patches (no-op when base model is dense 9B)."""
    from tsarena.moe_lora import (
        DEFAULT_EXPERTS_IMPL,
        DEFAULT_MOE_LORA_TARGETS,
        install_moe_train_patches,
    )

    targets = os.environ.get("TSARENA_MOE_LORA_TARGETS", DEFAULT_MOE_LORA_TARGETS)
    impl = os.environ.get("TSARENA_EXPERTS_IMPL", DEFAULT_EXPERTS_IMPL)
    dtype = os.environ.get("TSARENA_MOE_LORA_DTYPE", "bfloat16")
    install_moe_train_patches(
        train_job_mod,
        staged_mod=staged_mod,
        moe_lora_targets=targets,
        experts_implementation=impl,
        lora_save_dtype=dtype,
    )


def worker_main() -> None:
    """Long-lived persistent trainer worker: reads JSON job requests on stdin, replies on stdout."""
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    fast_cfg = _prepare_fast_env()

    from sn120_v2.gpu import train_job

    try:
        from sn120_v2.gpu import packing
    except ImportError:
        packing = None
    try:
        from sn120_v2.gpu import staged
    except ImportError:
        staged = None

    apply_memory_fraction(train_job)
    _install_moe_patches_from_env(train_job, staged_mod=staged)
    fast_rt = None
    if fast_cfg.is_enabled():
        from tsarena.pod.fast import apply_fast_patches

        fast_rt = apply_fast_patches(fast_cfg, train_job, packing_mod=packing, staged_mod=staged)

    cache = PersistentModelCache()
    cache.install(train_job)

    interval_s = float(os.environ.get("TSARENA_PROGRESS_INTERVAL_S", str(DEFAULT_INTERVAL_S)))
    active_tracker: list[ProgressTracker | None] = [None]
    install_patches(lambda: active_tracker[0], train_job, packing_mod=packing, staged_mod=staged)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        job_dir = Path(req["job_dir"])
        active_tracker[0] = ProgressTracker(job_dir / "progress.jsonl", interval_s=interval_s)
        cache.begin_job()
        try:
            train_job.main(job_dir)
            if fast_rt is not None:
                fast_rt.write_meta(job_dir / "fast_meta.json")
            resp = {"ok": True, "job_dir": str(job_dir)}
        except Exception as exc:  # noqa: BLE001 - report error over protocol and keep worker alive
            resp = {"ok": False, "job_dir": str(job_dir), "error": f"{type(exc).__name__}: {exc}"}
        finally:
            _cleanup_cuda()
        proto_out.write(json.dumps(resp) + "\n")
        proto_out.flush()


def apply_memory_fraction(train_job_mod: Any) -> float | None:
    """Apply TSARENA_TRAIN_FRAC (or legacy TS_TRAIN_SHARE) to CUDA and train_job.torch_share."""
    raw = os.environ.get("TSARENA_TRAIN_FRAC") or os.environ.get("TS_TRAIN_SHARE")
    if not raw:
        return None
    frac = float(raw)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"invalid TSARENA_TRAIN_FRAC: {raw!r}")
    train_job_mod.torch_share = lambda _total_bytes, _f=frac: _f
    try:
        import torch

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                torch.cuda.set_per_process_memory_fraction(frac, idx)
    except Exception:
        pass
    return frac


def install_diag_dump_hooks(train_job_mod: Any, diag_dir: Path) -> None:
    """When TSARENA_DUMP_DIAG_DIR is set (--dp-check), dump W0 and step-0 summed grads."""
    import torch
    from safetensors.torch import save_file

    diag_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"first_replica": None, "dumped_w0": False, "dumped_grad": False}

    replica_cls = getattr(train_job_mod, "Replica", None)
    if replica_cls is not None:
        orig_init = replica_cls.__init__

        @functools.wraps(orig_init)
        def wrapped_init(self, *args, **kwargs):
            res = orig_init(self, *args, **kwargs)
            if not state["dumped_w0"]:
                state["first_replica"] = self
                state["dumped_w0"] = True
                tensors = {}
                for path, layer in self.layers.items():
                    if hasattr(layer, "export_vllm_tensors"):
                        tensors.update(layer.export_vllm_tensors(path, dtype=torch.float32))
                    else:
                        for name, weight in (("lora_A", layer.lora_A), ("lora_B", layer.lora_B)):
                            tensors[f"base_model.model.{path}.{name}.weight"] = (
                                weight.detach().to("cpu", torch.float32).contiguous()
                            )
                save_file(tensors, str(diag_dir / "w0.safetensors"))
            return res

        replica_cls.__init__ = wrapped_init

    orig_clip = torch.nn.utils.clip_grad_norm_

    @functools.wraps(orig_clip)
    def wrapped_clip(parameters, *args, **kwargs):
        if not state["dumped_grad"] and state["first_replica"] is not None:
            state["dumped_grad"] = True
            rep = state["first_replica"]
            grads = {}
            for path, layer in rep.layers.items():
                if hasattr(layer, "lora_parameters"):
                    for idx, weight in enumerate(layer.lora_parameters()):
                        g = weight.grad
                        grads[f"base_model.model.{path}.expert_p{idx}.weight"] = (
                            torch.zeros_like(weight, device="cpu", dtype=torch.float32)
                            if g is None
                            else g.detach().to("cpu", torch.float32).contiguous()
                        )
                else:
                    for name, weight in (("lora_A", layer.lora_A), ("lora_B", layer.lora_B)):
                        g = weight.grad
                        grads[f"base_model.model.{path}.{name}.weight"] = (
                            torch.zeros_like(weight, device="cpu", dtype=torch.float32)
                            if g is None
                            else g.detach().to("cpu", torch.float32).contiguous()
                        )
            save_file(grads, str(diag_dir / "grad_step0.safetensors"))
        return orig_clip(parameters, *args, **kwargs)

    torch.nn.utils.clip_grad_norm_ = wrapped_clip


def main(job_dir: Path) -> None:
    fast_cfg = _prepare_fast_env()

    from sn120_v2.gpu import train_job

    try:
        from sn120_v2.gpu import packing
    except ImportError:
        packing = None
    try:
        from sn120_v2.gpu import staged
    except ImportError:
        staged = None

    apply_memory_fraction(train_job)
    _install_moe_patches_from_env(train_job, staged_mod=staged)
    diag_dir_raw = os.environ.get("TSARENA_DUMP_DIAG_DIR")
    if diag_dir_raw:
        install_diag_dump_hooks(train_job, Path(diag_dir_raw))
    fast_rt = None
    if fast_cfg.is_enabled():
        from tsarena.pod.fast import apply_fast_patches

        fast_rt = apply_fast_patches(fast_cfg, train_job, packing_mod=packing, staged_mod=staged)

    interval_s = float(os.environ.get("TSARENA_PROGRESS_INTERVAL_S", str(DEFAULT_INTERVAL_S)))
    tracker = ProgressTracker(job_dir / "progress.jsonl", interval_s=interval_s)
    install_patches(tracker, train_job, packing_mod=packing, staged_mod=staged)
    try:
        train_job.main(job_dir)
    finally:
        if fast_rt is not None:
            with suppress(OSError):
                fast_rt.write_meta(job_dir / "fast_meta.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker_main()
    else:
        main(Path(sys.argv[1]))
