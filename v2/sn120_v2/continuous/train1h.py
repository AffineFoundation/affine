"""The one-hour training rule (continuous validator only).

Every seat gets one GPU and ``train_wall_s`` (60:00) of training wall time,
for the recipe trainer and for miner training code alike. Both run in the
same sandbox under ``TimedTrainer``:

    stage  - the seat directories, the inputs, the runtime pins;
    load   - the sandbox runs; the clock has not started;
    train  - from ``/out/READY`` until READY + ``train_wall_s``. If READY is
             later than ``load_cap_s`` (or never appears), the hour starts at
             ``load_cap_s`` and the time already spent loading counts toward
             ``train_wall_s`` (deadline = sandbox-start + ``train_wall_s``).

At the deadline: SIGTERM, ``kill_grace_s``, SIGKILL, the cgroup/container
killed; then the newest COMPLETE checkpoint that passes every adapter check
is scored. Outcomes:

    ok                 exit 0 before the deadline and the newest COMPLETE checkpoint is valid
    timeout_scored     the deadline was hit and a valid checkpoint exists
    timeout_no_adapter the deadline was hit and no COMPLETE checkpoint exists
    crash              nonzero exit / signal / OOM / disk limit before the deadline (even with a checkpoint)
    invalid_adapter    the checkpoint that would be scored fails the adapter checks (or none after exit 0)
    infra              the runtime failed to start, a pin differs, or the GPU fails the health probe

``infra`` raises ``InfraError`` (the controller re-queues the batch, up to
``max_infra_requeues`` times; the next infra-classed end fails the batch).
Every other non-scored outcome raises ``TrainFailed`` (a ``BatchRejected``:
a miner verdict). After any end other than ``ok`` the GPU is probed by a
trusted process; a failed probe turns the verdict into ``infra``.
Docker exit codes 125–127 are infra only when that probe, or a trusted
docker-daemon check, also reports a fault; otherwise they are a miner crash.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from ..canonical import canonical_json, digest, manifest_digest
from ..errors import BatchRejected, InfraError
from ..gpu.resident import Resident, resident_head, upload_tree
from ..gpu.trainer import LORA_FILES, LoraTrainer
from ..params import Recipe
from ..types import LoRAArtifact, TrainReport
from . import sandbox as sb
from .adapter import (ADAPTER_CONFIG, ADAPTER_MODEL, Checked, InvalidAdapter, base_linear_shapes,
                      check_and_convert, complete_checkpoints, read_regular)
from .bundle import BUNDLE_FORMAT, extract_bundle

OUTCOMES = ("ok", "timeout_scored", "timeout_no_adapter", "crash", "invalid_adapter", "infra")
SCORED = ("ok", "timeout_scored")
OOM_MARKERS = (b"CUDA out of memory", b"OutOfMemoryError", b"CUBLAS_STATUS_ALLOC_FAILED")
REPORT = "train_report.json"


class TrainFailed(BatchRejected):
    """A seat that may not be scored under the one-hour rule. A miner verdict, never infrastructure."""

    def __init__(self, outcome: str, detail: str, report: dict | None = None) -> None:
        super().__init__(f"{outcome}: {detail}")
        self.outcome, self.detail, self.report = outcome, detail, dict(report or {})


@dataclasses.dataclass
class Run:
    outcome: str
    detail: str
    exit_code: int | None
    ckpt: int | None
    checked: Checked | None
    report: dict
    result: dict | None = None  # recipe path: result.json written by the trusted entrypoint
    ckpt_report: bytes | None = None  # train_report.json of the scored checkpoint, if any


def _du(path: Path, stop_at: int) -> int:
    """Bytes under ``path`` (lstat, no symlink followed); stops counting past ``stop_at``."""
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in files + dirs:
            try:
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
            except OSError:
                continue
            if total > stop_at:
                return total
    return total


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def default_lib(root: Path) -> Path:
    """A copy of the sn120_v2 sources (``*.py`` only) for the sandbox's PYTHONPATH: nothing else of the checkout is visible."""
    source = Path(__file__).resolve().parents[1]
    files = sorted(p for p in source.rglob("*.py") if "__pycache__" not in p.parts)
    ident = digest({str(p.relative_to(source)): p.stat().st_size for p in files} | {"mtime": max(p.stat().st_mtime_ns for p in files)})[:16]
    lib = Path(root) / "lib" / ident
    if not (lib / "sn120_v2" / "__init__.py").exists():
        part = lib.with_name(lib.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        for path in files:
            target = part / "sn120_v2" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        shutil.rmtree(lib, ignore_errors=True)
        os.rename(part, lib)
    return lib




def infra_requeue_decision(prior: int, limit: int) -> tuple[str, int]:
    """Decide whether an infra-classed end re-queues the batch or fails it.

    ``prior`` is how many infra re-queues this batch has already received.
    At most ``limit`` re-queues are allowed, so the next end after that
    (the ``limit + 1``-th infra-classed end) is a miner fail (``infra_limit``).
    The returned count is what to journal as ``infra_requeues``.
    """
    prior = max(0, int(prior))
    limit = max(0, int(limit))
    if prior >= limit:
        return "infra_limit", prior
    return "infra", prior + 1


def infra_requeues_from_journal(records, batch_id: str | None = None) -> dict[str, int]:
    """The last journaled infra re-queue count per batch (only ``reason=infra`` rows)."""
    counts: dict[str, int] = {}
    for record in records:
        kind = getattr(record, "kind", None) or (record.get("kind") if isinstance(record, dict) else None)
        data = getattr(record, "data", None) or (record.get("data") if isinstance(record, dict) else None) or {}
        if kind != "seat_removed" or data.get("reason") != "infra":
            continue
        bid = data.get("batch_id")
        if not bid or (batch_id is not None and bid != batch_id):
            continue
        n = data.get("infra_requeues")
        if n is None:
            counts[bid] = counts.get(bid, 0) + 1
        else:
            counts[bid] = max(counts.get(bid, 0), int(n))
    return counts

class TimedTrainer:
    """Runs one seat's training in the sandbox under the one-hour clock and picks the adapter to score."""

    def __init__(self, config, root: Path, *, emit: Callable[[str, dict], None] | None = None,
                 probe: Callable[[int], tuple[bool, dict]] | None = None,
                 pins: Callable[[int], dict] | None = None, launcher: Callable = sb.launch,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 poll_s: float = 1.0, python: str = sys.executable, python_roots: tuple[str, ...] | None = None,
                 lib_dir: Path | None = None, forbidden: tuple[str, ...] = (), disk_check_s: float | None = None,
                 cgroup_parent: str = "/sys/fs/cgroup/affine-seats", docker_python: str = "python3",
                 runtime_check: Callable[[], tuple[bool, dict]] | None = None):
        if config.sandbox_backend == "none" and not config.allow_unsandboxed_for_tests:
            raise InfraError("sandbox_backend none is for tests only")
        self.config, self.root = config, Path(root)
        self.emit = emit or (lambda kind, data: None)
        self.probe = probe or (lambda gpu: sb.gpu_probe(gpu, config.probe_timeout_s, python=python))
        self.pins = pins or (lambda gpu: {"backend": config.sandbox_backend})
        self.launcher, self.clock, self.sleep, self.poll_s = launcher, clock, sleep, poll_s
        self.python = python if config.sandbox_backend != "docker" else docker_python
        roots = python_roots if python_roots is not None else (sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(python)))
        self.python_roots = tuple(p for p in roots if p and p != "/")
        self.lib_dir = lib_dir
        self.forbidden = tuple(forbidden)
        self.disk_check_s = config.disk_check_s if disk_check_s is None else disk_check_s
        self.cgroup_parent = cgroup_parent
        self.runtime_check = runtime_check or (lambda: sb.docker_daemon_ok())
        self._lock = threading.Lock()
        self._running: dict[str, sb.Handle] = {}
        self._closed = False

    # ---------------------------------------------------------------- lifecycle

    def close(self) -> None:
        with self._lock:
            self._closed = True
            handles = list(self._running.values())
        for handle in handles:
            try:
                handle.kill(self.config.kill_grace_s)
            except Exception:
                pass

    def _phase(self, label: str, phase: str, report: dict, **facts) -> None:
        at = self.clock()
        report["phases"].append({"phase": phase, "at": at, **facts})
        self.emit("train_phase", {"seat": label, "phase": phase, "at_unix": at, **facts})

    # ---------------------------------------------------------------- one run

    def run(self, *, label: str, batch_id: str, gpu: int, seed: int, model_dir: Path, argv: list[str], cwd: str,
            prepare_in: Callable[[Path], None], recipe: Recipe, base_hash: str, dest: Path,
            read_result: bool = False, path_kind: str = "recipe") -> Run:
        """Train one seat. ``argv`` follows the python; ``{IN}`` in an argument is the input mount. Raises ``InfraError``."""
        with self._lock:
            if self._closed:
                raise InfraError("the trainer is closing")
        seat = self.root / "seats" / label
        log_path = self.root / "train-logs" / f"{label}.log"
        report = {"seat": label, "batch_id": batch_id, "path": path_kind, "gpu": gpu, "seed": int(seed),
                  "backend": self.config.sandbox_backend, "train_wall_s": self.config.train_wall_s,
                  "load_cap_s": self.config.load_cap_s, "phases": [], "log": str(log_path)}
        shutil.rmtree(seat, ignore_errors=True)
        dirs = {name: seat / name for name in ("in", "out", "run", "tmp", "root")}
        try:
            self._phase(label, "stage", report, seed=int(seed))
            for name, path in dirs.items():
                path.mkdir(parents=True, exist_ok=True)
            for name in ("out", "tmp"):
                os.chmod(dirs[name], 0o777)  # written by uid 65534 inside the sandbox
            prepare_in(dirs["in"])
            _write_atomic(dirs["in"] / "seed.json", canonical_json({"seed": int(seed)}))
            report["pins"] = self.pins(gpu)
            run = self._run(label, gpu, seed, Path(model_dir), argv, cwd, recipe, base_hash, Path(dest), dirs, log_path,
                            report, read_result)
        except InfraError as exc:
            report.update(outcome="infra", detail=str(exc)[:300])
            self._finish(label, report)
            raise
        finally:
            shutil.rmtree(seat, ignore_errors=True)  # the durable record is the journal, the report and the LoRA in the store
        self._finish(label, report)
        return run

    def _finish(self, label: str, report: dict) -> None:
        report["ended_at"] = self.clock()
        path = self.root / "train-reports" / f"{label}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, json.dumps(report, sort_keys=True, indent=1).encode())
        self.emit("train_phase", {"seat": label, "phase": "end", "at_unix": report["ended_at"],
                                  "outcome": report.get("outcome"), "detail": report.get("detail", ""),
                                  "ckpt": report.get("ckpt"), "exit_code": report.get("exit_code"),
                                  "train_s": report.get("train_s"), "seed": report.get("seed"),
                                  "pins": report.get("pins"), "log_bytes": report.get("log_bytes"),
                                  "log_truncated": report.get("log_truncated")})

    def _spec(self, label, gpu, seed, model_dir, argv, cwd, dirs) -> sb.Spec:
        inside = self.config.sandbox_backend != "none"
        in_path = sb.IN if inside else str(dirs["in"])
        argv = tuple(arg.replace("{IN}", in_path) for arg in argv)
        cwd_path = (sb.IN if inside else str(dirs["in"])) + (f"/{cwd}" if cwd else "")
        lib = self.lib_dir or default_lib(self.root)
        return sb.Spec(backend=self.config.sandbox_backend, name=f"affine-seat-{label}"[:63], gpu=gpu, seed=int(seed), argv=argv,
                       cwd=cwd_path, model_dir=str(model_dir), in_dir=str(dirs["in"]), out_dir=str(dirs["out"]),
                       run_dir=str(dirs["run"]), tmp_dir=str(dirs["tmp"]), root_dir=str(dirs["root"]), lib_dir=str(lib),
                       python=self.python, python_roots=self.python_roots, cpus=self.config.sandbox_cpus,
                       mem_bytes=self.config.sandbox_mem_bytes, disk_bytes=self.config.sandbox_disk_bytes,
                       pids=self.config.sandbox_pids, uid=self.config.sandbox_uid, image=self.config.pinned_image,
                       cgroup_parent=self.cgroup_parent, forbidden=self.forbidden)

    def _run(self, label, gpu, seed, model_dir, argv, cwd, recipe, base_hash, dest, dirs, log_path, report, read_result) -> Run:
        config = self.config
        plan = sb.plan(self._spec(label, gpu, seed, model_dir, argv, cwd, dirs))
        report["plan"] = {"backend": plan.backend, "network": plan.network, "uid": plan.uid, "limits": plan.limits,
                          "mounts": [m.target for m in plan.mounts], "devices": list(plan.devices)}
        sink = sb.LogSink(log_path, config.train_log_max_bytes)
        self._phase(label, "load", report)
        handle = self.launcher(plan, sink)
        with self._lock:
            self._running[label] = handle
        started = self.clock()
        train_start = deadline = None
        timed_out = disk_hit = False
        code = None
        last_disk = started
        ready = dirs["out"] / "READY"
        try:
            while True:
                now = self.clock()
                if train_start is None:
                    if os.path.lexists(ready):
                        train_start, how = now, "ready"
                        deadline = train_start + config.train_wall_s
                    elif now >= started + config.load_cap_s:
                        # Stalling past the load cap never extends the GPU budget:
                        # the hour already includes the time spent loading.
                        train_start, how = started + config.load_cap_s, "load_cap"
                        deadline = started + config.train_wall_s
                    if train_start is not None:
                        _write_atomic(dirs["run"] / "deadline", f"{deadline:.3f}\n".encode())
                        report.update(train_start=train_start, deadline=deadline, clock_start=how)
                        self._phase(label, "train", report, clock_start=how, deadline_unix=deadline)
                code = handle.poll()
                if code is not None:
                    break
                if deadline is not None and now >= deadline:
                    timed_out = True
                    code = handle.kill(config.kill_grace_s)
                    break
                if now - last_disk >= self.disk_check_s:
                    last_disk = now
                    if _du(dirs["out"], config.sandbox_disk_bytes) > config.sandbox_disk_bytes:
                        disk_hit = True
                        code = handle.kill(config.kill_grace_s)
                        break
                if self._closed:
                    handle.kill(config.kill_grace_s)
                    raise InfraError("the trainer was closed during training")
                self.sleep(self.poll_s)
        finally:
            if handle.poll() is None or plan.cgroup:
                handle.kill(config.kill_grace_s)  # nothing of the seat outlives this call
            facts = handle.finish()
            with self._lock:
                self._running.pop(label, None)
        ended = self.clock()
        report.update(facts, exit_code=code, timed_out=timed_out, ended_run_at=ended,
                      train_s=(min(ended, deadline) - train_start) if train_start is not None else 0.0,
                      oom_kills=handle.oom_kills())
        # Jail setup failures are trusted (status pipe). Docker 125–127 are not:
        # only a failed GPU probe or a failed docker-daemon check makes them infra.
        if not timed_out and handle.setup_failed(code) and handle.plan.backend != "docker":
            raise InfraError(f"the {plan.backend} sandbox runtime failed (exit {code})")
        result = None
        if read_result:
            try:
                result = json.loads(read_regular(dirs["out"] / "result.json", 1 << 20))
            except (InvalidAdapter, ValueError):
                result = None
        outcome, detail, ckpt, checked, ckpt_report = self._verdict(code, timed_out, disk_hit, handle, log_path,
                                                                   dirs["out"], recipe, model_dir, base_hash, dest)
        if outcome != "ok":
            healthy, probe = self.probe(gpu)
            report["probe"] = probe
            runtime_ok, runtime = True, {}
            if handle.plan.backend == "docker" and code in sb.DOCKER_RUNTIME_CODES:
                runtime_ok, runtime = self.runtime_check()
                report["runtime_check"] = runtime
            if not healthy or not runtime_ok:
                raise InfraError("the GPU or the sandbox runtime failed the trusted check after training")
        report.update(outcome=outcome, detail=detail, ckpt=ckpt,
                      step_norm=checked.step_norm if checked else None,
                      adapter={"rank": checked.rank, "alpha": checked.alpha, "target_modules": list(checked.target_modules),
                               "dtype": checked.source_dtype} if checked else None)
        return Run(outcome, detail, code, ckpt, checked, report, result, ckpt_report)

    @staticmethod
    def _runtime_fault(plan: sb.Plan, code, out: Path) -> bool:
        """Jail setup failures are ours. Docker 125–127 are not decided here; see the trusted checks."""
        return plan.backend == "jail"

    def _verdict(self, code, timed_out, disk_hit, handle, log_path, out, recipe, model_dir, base_hash, dest):
        if disk_hit:
            return "crash", "disk_limit", None, None, None
        if not timed_out and code != 0:
            oom = handle.oom_kills() > 0 or _log_has(log_path, OOM_MARKERS)
            return "crash", "oom" if oom else f"exit {code}", None, None, None
        found = complete_checkpoints(out)
        if not found:
            return ("timeout_no_adapter" if timed_out else "invalid_adapter"), "no COMPLETE checkpoint", None, None, None
        shapes = base_linear_shapes(model_dir)
        candidates = found if timed_out else found[:1]  # after a clean exit only the newest counts
        first_error = ""
        for n, path in candidates:
            work = dest.with_name(dest.name + ".check")
            shutil.rmtree(work, ignore_errors=True)
            try:
                checked = check_and_convert(path, recipe, shapes, work, base_hash=base_hash)
            except InvalidAdapter as exc:
                first_error = first_error or str(exc)[:200]
                shutil.rmtree(work, ignore_errors=True)
                continue
            dest.mkdir(parents=True, exist_ok=True)
            for name in (ADAPTER_CONFIG, ADAPTER_MODEL):
                os.replace(work / name, dest / name)
            shutil.rmtree(work, ignore_errors=True)
            try:
                ckpt_report = read_regular(path / REPORT, 1 << 20)
            except InvalidAdapter:
                ckpt_report = None
            return ("timeout_scored" if timed_out else "ok"), f"checkpoint {n}", n, checked, ckpt_report
        return "invalid_adapter", first_error, None, None, None


def _log_has(path: Path, markers) -> bool:
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    return any(marker in data for marker in markers)


def seat_label(batch_sha256: str, seed: int) -> str:
    return f"{batch_sha256[:16]}-{int(seed)}"


def _fail(run: Run) -> TrainFailed:
    return TrainFailed(run.outcome, run.detail, run.report)


# ---------------------------------------------------------------- the two paths

class SandboxedRecipeTrainer(LoraTrainer):
    """Production ``LoraTrainer`` with ``_run`` replaced: the job runs under the sandbox and the one-hour clock.

    Everything else (pins, recipe, rows, report check, upload, artifact) is production code, unchanged.
    """

    def __init__(self, store, config, read_groups, timed: TimedTrainer, *, entry_args: tuple[str, ...] = (), **kwargs):
        super().__init__(store, config, read_groups, **kwargs)
        self.timed, self.entry_args = timed, tuple(entry_args)
        self.last_run: Run | None = None

    def close(self) -> None:
        self.timed.close()
        super().close()

    def _run(self, job_dir: Path, request) -> dict:
        from .recipe_entry import INFRA, REJECTED
        job_file = job_dir / "job.json"
        job = json.loads(job_file.read_text(encoding="utf-8"))
        job_file.unlink()  # the rows now live only in the seat input
        model_dir = Path(job["base_dir"])
        recipe = request.params.recipe.for_miner(request.entry.batch.train)

        def prepare(in_dir: Path) -> None:
            (in_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
            (in_dir / "entry.json").write_text(json.dumps({"ckpt_min_interval_s": self.timed.config.recipe_ckpt_min_interval_s}))

        batch = request.entry.batch
        run = self.timed.run(label=seat_label(batch.batch_sha256, request.seed), batch_id=batch.batch_sha256,
                             gpu=request.gpu_ids[0], seed=request.seed, model_dir=model_dir,
                             argv=["-m", "sn120_v2.continuous.recipe_entry", *self.entry_args], cwd="",
                             prepare_in=prepare, recipe=recipe, base_hash=job["base_hash"], dest=job_dir / "lora",
                             read_result=True, path_kind="recipe")
        self.last_run = run
        result = run.result if isinstance(run.result, dict) else {}
        if run.outcome == "crash" and run.exit_code == REJECTED and result.get("status") == "rejected":
            raise BatchRejected(str(result.get("reason", "the batch cannot be trained")))
        if run.outcome == "crash" and run.exit_code == INFRA and result.get("status") == "infra":
            raise InfraError(f"the training job raised InfraError: {str(result.get('reason', ''))[:200]}")
        if run.outcome not in SCORED:
            raise _fail(run)
        report_bytes = run.ckpt_report if run.outcome == "ok" else None
        try:
            prod_report = json.loads(report_bytes) if report_bytes else None
        except ValueError:
            prod_report = None
        if isinstance(prod_report, dict):
            (job_dir / "lora" / REPORT).write_bytes(report_bytes)
        else:  # a timeout checkpoint: the facts that do not depend on a clock
            (job_dir / "lora" / REPORT).write_bytes(canonical_json(
                {"seed": request.seed, "outcome": run.outcome, "checkpoint": run.ckpt, "step_norm": run.checked.step_norm,
                 "rank": run.checked.rank, "alpha": run.checked.alpha, "target_modules": list(run.checked.target_modules),
                 "loss_unknown": True}))
        ok = run.outcome == "ok" and result.get("status") == "ok"
        loss = result.get("loss") if ok and type(result.get("loss")) in (int, float) else 0.0
        return {"status": "ok", "loss": loss, "step_norm": run.checked.step_norm,
                "step_norm_before_cap": result.get("step_norm_before_cap", run.checked.step_norm) if ok else run.checked.step_norm,
                "tokens": int(result.get("tokens") or 0) if ok else 0,
                "gpu_class": str(result.get("gpu_class") or run.report.get("probe", {}).get("gpu_class") or "unknown"),
                "train_steps": int(result.get("updates_seen") or 0) if ok else int(run.ckpt or 0),
                "truncated_rows": result.get("truncated_rows", 0) if ok else 0,
                "dropped_rows": result.get("dropped_rows", 0) if ok else 0,
                "outcome": run.outcome}


class MinerCodeTrainer:
    """``affine-train-v1``: the miner's own training code, same sandbox, same clock, same adapter checks."""

    def __init__(self, store, config, cont_config, timed: TimedTrainer, *, fold_input=None):
        self.store, self.config, self.cont, self.timed = store, config, cont_config, timed
        self.resident = Resident(store, config.work_dir)
        self.fold_input = fold_input
        self.jobs = Path(config.work_dir) / "train-code"
        self.last_run: Run | None = None

    def close(self) -> None:
        self.timed.close()

    def train(self, request, raw: bytes) -> LoRAArtifact:
        from ..gpu.plan import check_pins
        params, head, entry = request.params, request.head, request.entry
        check_pins(self.config.image_digest, params)
        if not request.gpu_ids:
            raise InfraError("a training request needs at least one GPU")
        base_dir = resident_head(self.resident, head)
        if self.fold_input is not None:
            base_dir = self.fold_input(base_dir, head)
        batch = entry.batch
        holder: dict = {}

        def prepare(in_dir: Path) -> None:
            holder["bundle"] = extract_bundle(raw, batch.hotkey, in_dir / "bundle", self.cont.bundle_max_bytes)

        from .bundle import check_bundle
        bundle = check_bundle(raw, batch.hotkey, self.cont.bundle_max_bytes)
        if bundle.entrypoint[0] == "-m":
            argv = list(bundle.entrypoint)
        else:
            argv = ["{IN}/bundle/" + bundle.entrypoint[0], *bundle.entrypoint[1:]]
        job_dir = self.jobs / f"{request.round_id}-{entry.queue_pos:03d}"
        shutil.rmtree(job_dir, ignore_errors=True)
        job_dir.mkdir(parents=True)
        started = time.monotonic()
        try:
            run = self.timed.run(label=seat_label(batch.batch_sha256, request.seed), batch_id=batch.batch_sha256,
                                 gpu=request.gpu_ids[0], seed=request.seed, model_dir=base_dir, argv=argv, cwd="bundle",
                                 prepare_in=prepare, recipe=params.recipe, base_hash=head.base_hash, dest=job_dir / "lora",
                                 path_kind="code")
            self.last_run = run
            if run.outcome not in SCORED:
                raise _fail(run)
            checked = run.checked
            (job_dir / "lora" / REPORT).write_bytes(canonical_json(
                {"format": BUNDLE_FORMAT, "bundle_sha256": batch.batch_sha256, "seed": request.seed, "outcome": run.outcome,
                 "checkpoint": run.ckpt, "step_norm": checked.step_norm, "rank": checked.rank, "alpha": checked.alpha,
                 "target_modules": list(checked.target_modules), "source_dtype": checked.source_dtype}))
            files, sizes = upload_tree(self.store, job_dir / "lora", request.out_prefix)
            if sorted(files) != sorted(LORA_FILES):
                raise InfraError(f"the converted adapter has files {sorted(files)}")
            return LoRAArtifact(
                lora_hash=manifest_digest(files),
                files=files, sizes=sizes, prefix=request.out_prefix, head_version_id=head.version_id,
                batch_sha256=batch.batch_sha256, recipe_id=digest({"miner_code": batch.batch_sha256}),
                rank=checked.rank, alpha=checked.alpha, target_modules=tuple(checked.target_modules),
                report=TrainReport(seed=request.seed, steps=int(run.ckpt or 0), loss=0.0, step_norm=checked.step_norm,
                                   norm_before_cap=checked.step_norm, tokens=0, wall_s=time.monotonic() - started,
                                   gpu_class=str(run.report.get("probe", {}).get("gpu_class") or run.report.get("pins", {}).get("gpu_class") or "unknown"),
                                   image_digest=self.config.image_digest))
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)
