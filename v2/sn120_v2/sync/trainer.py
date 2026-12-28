"""Parallel per-GPU LoRA training for a synchronous round.

Trains up to N rank-8 LoRAs on the exact same king head ``theta_t`` in parallel,
one candidate per GPU (``CUDA_VISIBLE_DEVICES=gpu_id``).

On the live pod, ``LiquidTrainBackend`` spawns one isolated subprocess per GPU
mirroring ``gpu_worker.train`` and ``gpu_worker.configure``:
- Copies ``job.json``, ``batch.json``, and ``irt.json`` into the per-job work dir.
- Calls ``fetch_head(job, work)`` to populate ``work/cache/<base_hash>`` and
  ``work/cache/<master_digest>`` from ``SN120_LIQUID_SHARED``.
- Runs ``LiquidRunner(job, work)`` -> ``runner.prepare(use_submitted_rewards=True)``
  -> ``TrainRequest(...)`` -> ``runner.built.trainer.train(request).to_dict()``
  -> ``runner.built.trainer.close()``.
- Verifies the produced adapter directory ``work / "store" / artifact["prefix"]``
  against ``artifact["files"]`` and ``manifest_digest(...) == artifact["lora_hash"]``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..canonical import file_sha256, manifest_digest
from .config import DEFAULT_CODE_V2_PATH, SyncConfig
from .intake import Candidate

REQUIRED_ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "train_report.json",
)


@dataclass(frozen=True)
class TrainJobResult:
    """Outcome of training one candidate LoRA on one GPU."""

    model_id: str
    hotkey: str
    gpu_id: int
    ok: bool
    adapter_path: Path | None
    adapter_hash: str
    wall_s: float
    error: str = ""
    reused_prebuilt: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "hotkey": self.hotkey,
            "gpu_id": self.gpu_id,
            "ok": self.ok,
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "adapter_hash": self.adapter_hash,
            "wall_s": self.wall_s,
            "error": self.error,
            "reused_prebuilt": self.reused_prebuilt,
        }


class TrainBackend(Protocol):
    def train_one(
        self,
        *,
        candidate: Candidate,
        gpu_id: int,
        round_id: str,
        round_seed: str,
        out_dir: Path,
        config: SyncConfig,
    ) -> TrainJobResult: ...



def _descendants(root: int) -> list[int]:
    """All descendant pids of root, found through /proc (children may start their own session)."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry.name))
    out: list[int] = []
    stack = [root]
    while stack:
        pid = stack.pop()
        for ch in children.get(pid, []):
            out.append(ch)
            stack.append(ch)
    return out


def _kill_tree(proc: "subprocess.Popen") -> None:
    """Kill a timed-out training process and every descendant, then wait for GPU memory release.

    The liquid train child launches sn120_v2.gpu.train_job in its own session, so killing the
    process group alone leaves the GPU occupied. Descendants are snapshotted first.
    """
    pids = _descendants(proc.pid) + [proc.pid]
    marker = str(getattr(proc, "_sn120_work_dir", "") or "")
    if marker:
        # train_job may already be reparented to init; match it by its work dir argument.
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) in pids:
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if "train_job" in cmd and marker in cmd:
                pid = int(entry.name)
                pids.extend(_descendants(pid))
                pids.append(pid)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
            if not alive and proc.poll() is not None:
                break
            time.sleep(1)
        else:
            continue
        break
    try:
        proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    time.sleep(5)


def verify_adapter_dir(
    adapter_dir: Path,
    *,
    expected_files: Mapping[str, str],
    expected_lora_hash: str,
) -> tuple[bool, str]:
    """Verify trained adapter directory matching ``gpu_worker.verified_adapter``.

    Checks that:
    1. Every required file (``adapter_config.json``, ``adapter_model.safetensors``,
       ``train_report.json``) is listed in ``expected_files`` and present on disk.
    2. Every file in ``expected_files`` exists and matches its SHA-256 hex digest.
    3. ``manifest_digest(actual_files) == expected_lora_hash``.
    """
    if not adapter_dir.is_dir():
        return False, f"adapter directory missing: {adapter_dir}"
    if not expected_files:
        return False, "artifact missing files manifest"
    for req_name in REQUIRED_ADAPTER_FILES:
        if req_name not in expected_files:
            return False, f"artifact files manifest missing required file {req_name!r}"

    actual_files: dict[str, str] = {}
    for rel_name, expected_sha in sorted(expected_files.items()):
        fpath = adapter_dir / rel_name
        if not fpath.is_file():
            return False, f"adapter file missing: {rel_name}"
        actual_sha = file_sha256(fpath)
        if actual_sha != expected_sha:
            return False, f"adapter file sha256 mismatch for {rel_name}: expected={expected_sha[:12]} actual={actual_sha[:12]}"
        actual_files[rel_name] = actual_sha

    computed_hash = manifest_digest(actual_files)
    if computed_hash != expected_lora_hash:
        return False, f"adapter manifest_digest mismatch: expected={expected_lora_hash[:12]} actual={computed_hash[:12]}"
    return True, ""


def _hash_adapter_dir(adapter_dir: Path) -> str:
    if not adapter_dir.is_dir():
        return ""
    files = {
        path.relative_to(adapter_dir).as_posix(): file_sha256(path)
        for path in sorted(p for p in adapter_dir.rglob("*") if p.is_file())
    }
    return manifest_digest(files) if files else ""


def build_liquid_train_env(config: SyncConfig, gpu_id: int, code_v2_path: Path) -> dict[str, str]:
    """Mirror ``gpu_worker.configure`` environment for a single-GPU training subprocess."""
    env = os.environ.copy()
    env.update(
        {
            "SN120_LIQUID_SHARED": str(config.liquid_shared_dir),
            "SN120_RESERVE_DIR": str(config.reserve_dir),
            "SN120_LIQUID_ADMITTED_ON_AV": "1",
            "SN120_EPOCH_DEFER_KING": "1",
            "SN120_PERSIST_TRAIN_CACHE": "1",
            "SN120_SEQ_NO_EARLY_STOP": "1",
            "SN120_SEQ_CLAIM_WINDOW": "0",
            "SN120_LIQUID_TRAIN_GPUS": str(gpu_id),
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "PYTHONPATH": str(code_v2_path),
        }
    )
    return env


def stage_train_workdir(candidate: Candidate, work_dir: Path) -> Path:
    """Copy ``job.json``, ``batch.json``, and optional ``irt.json`` into ``work_dir``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("job.json", "batch.json", "irt.json"):
        src = candidate.job_dir / fname
        if src.is_file():
            shutil.copy2(src, work_dir / fname)
    return work_dir


def _checked_task_stop(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"invalid task_stop in job.json: {raw!r}")
    return raw


def rewrite_job_for_workdir(work_dir: Path) -> bytes:
    """Rewrite stored AV paths in ``job.json`` to local ``work_dir`` paths and verify ``batch.json`` SHA-256.

    Mirrors ``gpu_worker.run``:
    - Verifies ``file_sha256(work_dir / "batch.json")`` matches ``batch_sha256`` in ``job.json``.
    - Rewrites ``batch_path``, ``irt_snapshot_path``, ``head_links_path=""``,
      ``irt_snapshot=None``, ``task_start=0``, ``task_stop=checked(data["task_stop"])``.
    Returns UTF-8 JSON bytes ready for ``Job.from_json(...)``.
    """
    job_file = work_dir / "job.json"
    batch_file = work_dir / "batch.json"
    if not job_file.is_file():
        raise FileNotFoundError(f"missing job.json in {work_dir}")
    if not batch_file.is_file():
        raise FileNotFoundError(f"missing batch.json in {work_dir}")

    data = json.loads(job_file.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("job.json must contain a JSON object")

    actual_sha = file_sha256(batch_file)
    expected_sha = str(data.get("batch_sha256") or "").strip().lower()
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"batch.json sha256 mismatch in train workdir: expected={expected_sha[:12]} actual={actual_sha[:12]}"
        )

    task_stop = _checked_task_stop(data["task_stop"]) if "task_stop" in data else 0
    data.update(
        batch_path=str(batch_file),
        irt_snapshot_path=str(work_dir / "irt.json"),
        head_links_path="",
        irt_snapshot=None,
        task_start=0,
        task_stop=task_stop,
    )
    return json.dumps(data).encode("utf-8")


# Exact live pod training script mirroring gpu_worker.run + gpu_worker.train.
_LIQUID_TRAIN_CHILD_SCRIPT = r"""
import os
import hashlib
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
batch_file = work / "batch.json"
data = json.loads((work / "job.json").read_bytes())

# Verify batch.json sha256 before handing to LiquidRunner (mirrors gpu_worker.run).
h = hashlib.sha256()
with batch_file.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
actual_sha = h.hexdigest()
expected_sha = str(data.get("batch_sha256") or "").strip().lower()
if expected_sha and actual_sha != expected_sha:
    raise ValueError(f"batch.json sha256 mismatch: expected={expected_sha} actual={actual_sha}")

raw_stop = data.get("task_stop", 0)
if isinstance(raw_stop, bool) or not isinstance(raw_stop, int) or raw_stop < 0:
    raise ValueError(f"invalid task_stop: {raw_stop!r}")

data.update(
    batch_path=str(batch_file),
    irt_snapshot_path=str(work / "irt.json"),
    head_links_path="",
    irt_snapshot=None,
    task_start=0,
    task_stop=raw_stop,
)

_sync_head_manifest = os.environ.get("SN120_SYNC_HEAD_MANIFEST", "")
if _sync_head_manifest:
    # Live synchronous rounds train every candidate on the current king head.
    data.setdefault("contract", {})["head"] = json.loads(Path(_sync_head_manifest).read_bytes())

from sn120_v2.liquid.runner import LiquidRunner, fetch_head
try:
    from sn120_v2.liquid.runner import Job
except ImportError:
    from sn120_v2.liquid.job import Job
from sn120_v2.worker import TrainRequest, layout, train_seed

job = Job.from_json(json.dumps(data).encode("utf-8"))
fetch_head(job, work)
runner = LiquidRunner(job, work)
runner.prepare(use_submitted_rewards=True)
ticket = runner.ticket
(entry,) = ticket.entries
request = TrainRequest(
    round_id=ticket.round_id,
    head=ticket.head,
    entry=entry,
    params=ticket.params,
    seed=train_seed(
        ticket.draw.round_seed,
        entry.batch.batch_sha256,
        ticket.params.train_seed_scope,
    ),
    gpu_ids=(0,),
    out_prefix=layout.pending_lora_prefix(ticket.round_id, ticket.lease_id, entry.queue_pos),
)
try:
    artifact = runner.built.trainer.train(request).to_dict()
finally:
    runner.built.trainer.close()

print(json.dumps({"artifact": artifact}))
"""


class LiquidTrainBackend:
    """Live pod trainer mirroring ``gpu_worker.train`` and ``gpu_worker.configure``."""

    def __init__(self, *, python_bin: str | None = None, code_v2_path: str | Path | None = None) -> None:
        self._python = python_bin or sys.executable
        self._code_v2_path = Path(code_v2_path) if code_v2_path else None

    def train_one(
        self,
        *,
        candidate: Candidate,
        gpu_id: int,
        round_id: str,
        round_seed: str,
        out_dir: Path,
        config: SyncConfig,
    ) -> TrainJobResult:
        _ = (round_id, round_seed)
        started = time.monotonic()
        if config.skip_train and candidate.prebuilt_adapter_path is not None:
            return TrainJobResult(
                model_id=candidate.model_id,
                hotkey=candidate.hotkey,
                gpu_id=gpu_id,
                ok=True,
                adapter_path=candidate.prebuilt_adapter_path,
                adapter_hash=_hash_adapter_dir(candidate.prebuilt_adapter_path),
                wall_s=time.monotonic() - started,
                reused_prebuilt=True,
            )

        work_dir = stage_train_workdir(candidate, out_dir / "train_work")
        code_v2 = self._code_v2_path or config.code_v2_path or Path(DEFAULT_CODE_V2_PATH)
        env = build_liquid_train_env(config, gpu_id, code_v2)
        cwd = str(code_v2) if code_v2.is_dir() else None

        log_path = out_dir / "train.log"
        try:
            # Own session so a timeout kills the whole training tree (grandchildren kept the GPU
            # and made the pipelined vLLM start OOM on the shadow smoke).
            proc = subprocess.Popen(
                [self._python, "-c", _LIQUID_TRAIN_CHILD_SCRIPT, str(work_dir)],
                env=env,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            proc._sn120_work_dir = str(work_dir)
            try:
                out, err = proc.communicate(timeout=config.train_timeout_s)
            except subprocess.TimeoutExpired:
                _kill_tree(proc)
                raise
            proc = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
            log_path.write_text(
                f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
                encoding="utf-8",
            )
            wall = time.monotonic() - started
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()[-1]
                return TrainJobResult(
                    model_id=candidate.model_id,
                    hotkey=candidate.hotkey,
                    gpu_id=gpu_id,
                    ok=False,
                    adapter_path=None,
                    adapter_hash="",
                    wall_s=wall,
                    error=f"train subprocess failed (rc={proc.returncode}): {err_tail}",
                )

            artifact: dict[str, Any] | None = None
            for line in reversed(proc.stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed.get("artifact"), dict):
                            artifact = parsed["artifact"]
                            break
                    except json.JSONDecodeError:
                        pass
            if artifact is None:
                return TrainJobResult(
                    model_id=candidate.model_id,
                    hotkey=candidate.hotkey,
                    gpu_id=gpu_id,
                    ok=False,
                    adapter_path=None,
                    adapter_hash="",
                    wall_s=wall,
                    error="train subprocess did not emit artifact JSON",
                )

            prefix = str(artifact.get("prefix") or "")
            lora_hash = str(artifact.get("lora_hash") or "")
            files_map = artifact.get("files") if isinstance(artifact.get("files"), dict) else {}
            adapter_dir = work_dir / "store" / prefix
            ok, verify_err = verify_adapter_dir(
                adapter_dir,
                expected_files=files_map,
                expected_lora_hash=lora_hash,
            )
            if not ok:
                return TrainJobResult(
                    model_id=candidate.model_id,
                    hotkey=candidate.hotkey,
                    gpu_id=gpu_id,
                    ok=False,
                    adapter_path=None,
                    adapter_hash="",
                    wall_s=wall,
                    error=f"adapter verification failed: {verify_err}",
                )

            return TrainJobResult(
                model_id=candidate.model_id,
                hotkey=candidate.hotkey,
                gpu_id=gpu_id,
                ok=True,
                adapter_path=adapter_dir,
                adapter_hash=lora_hash,
                wall_s=wall,
            )
        except subprocess.TimeoutExpired:
            return TrainJobResult(
                model_id=candidate.model_id,
                hotkey=candidate.hotkey,
                gpu_id=gpu_id,
                ok=False,
                adapter_path=None,
                adapter_hash="",
                wall_s=time.monotonic() - started,
                error=f"train timed out after {config.train_timeout_s}s",
            )
        except Exception as exc:  # noqa: BLE001
            return TrainJobResult(
                model_id=candidate.model_id,
                hotkey=candidate.hotkey,
                gpu_id=gpu_id,
                ok=False,
                adapter_path=None,
                adapter_hash="",
                wall_s=time.monotonic() - started,
                error=f"{type(exc).__name__}: {exc}",
            )


class FakeTrainBackend:
    """CPU-only fake trainer for unit tests and dry-run benchmarks."""

    def __init__(self, *, sleep_s: float = 0.0, fail_hotkeys: frozenset[str] = frozenset()) -> None:
        self._sleep_s = sleep_s
        self._fail_hotkeys = fail_hotkeys

    def train_one(
        self,
        *,
        candidate: Candidate,
        gpu_id: int,
        round_id: str,
        round_seed: str,
        out_dir: Path,
        config: SyncConfig,
    ) -> TrainJobResult:
        _ = round_seed
        started = time.monotonic()
        if self._sleep_s > 0:
            time.sleep(self._sleep_s)
        if candidate.hotkey in self._fail_hotkeys:
            return TrainJobResult(
                model_id=candidate.model_id,
                hotkey=candidate.hotkey,
                gpu_id=gpu_id,
                ok=False,
                adapter_path=None,
                adapter_hash="",
                wall_s=time.monotonic() - started,
                error="simulated train failure",
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "r": config.lora_rank,
                    "batch_sha256": candidate.batch_sha256,
                    "head_version_id": config.king_head_version,
                    "round_id": round_id,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (out_dir / "adapter_model.safetensors").write_bytes(candidate.batch_sha256.encode("utf-8"))
        (out_dir / "train_report.json").write_text(
            json.dumps({"ok": True, "round_id": round_id}, sort_keys=True),
            encoding="utf-8",
        )
        files_map = {name: file_sha256(out_dir / name) for name in REQUIRED_ADAPTER_FILES}
        lora_hash = manifest_digest(files_map)
        return TrainJobResult(
            model_id=candidate.model_id,
            hotkey=candidate.hotkey,
            gpu_id=gpu_id,
            ok=True,
            adapter_path=out_dir,
            adapter_hash=lora_hash,
            wall_s=time.monotonic() - started,
        )


def estimate_train_cost(candidate: Candidate) -> float:
    """Heuristic pre-training cost score so longest training jobs start first.

    Uses only public batch size and miner train overrides (``steps``, ``minibatches``,
    ``target_len``) without altering miner semantics.
    """
    ov = candidate.train_overrides
    steps = float(ov.get("steps", 1) or 1)
    minibatches = float(ov.get("minibatches", 1) or 1)
    target_len_factor = 1.0 + (float(ov.get("target_len", 0) or 0) / 16384.0)
    size_mb = max(0.01, candidate.batch_bytes / (1024.0 * 1024.0))
    return size_mb * max(1.0, steps) * max(1.0, minibatches ** 0.5) * target_len_factor


def train_candidates_parallel(
    *,
    candidates: Sequence[Candidate],
    round_id: str,
    round_seed: str,
    adapters_root: Path,
    config: SyncConfig,
    backend: TrainBackend,
    on_gpu_done: Callable[[int, TrainJobResult], None] | None = None,
) -> list[TrainJobResult]:
    """Train all candidates in parallel, longest estimated job first, one GPU per candidate.

    If ``on_gpu_done`` is provided, invokes it as soon as a GPU completes its
    last assigned training job so callers can pipeline vLLM server startup on
    that GPU while slower training jobs are still finishing.
    """
    if not candidates:
        return []
    adapters_root.mkdir(parents=True, exist_ok=True)
    # Longest-job-first ordering so straggler recipes (e.g. steps=25) start at t=0.
    ordered = sorted(candidates, key=lambda c: (-estimate_train_cost(c), c.commit_time, c.hotkey))
    max_workers = min(len(ordered), config.n_gpus)

    # Track how many jobs are assigned to each GPU so on_gpu_done fires once a GPU is completely free.
    gpu_assignments: dict[int, list[Candidate]] = {}
    for idx, cand in enumerate(ordered):
        gpu_assignments.setdefault(idx % config.n_gpus, []).append(cand)

    def _run_gpu(gpu_id: int) -> list[TrainJobResult]:
        gpu_results: list[TrainJobResult] = []
        for cand in gpu_assignments[gpu_id]:
            out_dir = adapters_root / cand.model_id
            res = backend.train_one(
                candidate=cand,
                gpu_id=gpu_id,
                round_id=round_id,
                round_seed=round_seed,
                out_dir=out_dir,
                config=config,
            )
            gpu_results.append(res)
        if on_gpu_done is not None and gpu_results:
            on_gpu_done(gpu_id, gpu_results[-1])
        return gpu_results

    results_by_model: dict[str, TrainJobResult] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for gpu_res_list in pool.map(_run_gpu, sorted(gpu_assignments.keys())):
            for r in gpu_res_list:
                results_by_model[r.model_id] = r

    return [results_by_model[c.model_id] for c in candidates]
