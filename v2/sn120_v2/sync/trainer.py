"""Parallel per-GPU LoRA training for a synchronous round.

Trains up to N rank-8 LoRAs on the exact same king head ``theta_t`` in parallel,
one candidate per GPU (``CUDA_VISIBLE_DEVICES=gpu_id``).

On the live pod, ``LiquidTrainBackend`` spawns one isolated subprocess per GPU
that invokes ``sn120_v2.liquid.runner.LiquidRunner`` and
``runner.built.trainer.train(TrainRequest(...))``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from ..sampling import train_seed
from .config import SyncConfig
from .intake import Candidate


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


def _hash_adapter_dir(adapter_dir: Path) -> str:
    h = hashlib.sha256()
    if not adapter_dir.is_dir():
        return ""
    for path in sorted(p for p in adapter_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(adapter_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


# Inline child-process entrypoint so each GPU trains in a clean CUDA context.
_LIQUID_TRAIN_CHILD_SCRIPT = r"""
import json, os, sys
from pathlib import Path

spec = json.loads(sys.argv[1])
from sn120_v2.liquid.runner import LiquidRunner
from sn120_v2.liquid.types import TrainRequest

runner = LiquidRunner.from_env() if hasattr(LiquidRunner, "from_env") else LiquidRunner()
req_kwargs = {
    "batch_path": spec["batch_path"],
    "output_dir": spec["output_dir"],
    "base_dir": spec["base_dir"],
    "head_version_id": spec["head_version_id"],
    "seed": int(spec["seed"]),
    "rank": int(spec["rank"]),
}
if spec.get("train_overrides"):
    req_kwargs["train_overrides"] = spec["train_overrides"]

# Filter kwargs to the TrainRequest signature so minor pod/repo field differences stay compatible.
import dataclasses, inspect
try:
    sig = inspect.signature(TrainRequest)
    valid_keys = set(sig.parameters.keys())
    filtered = {k: v for k, v in req_kwargs.items() if k in valid_keys}
except Exception:
    filtered = req_kwargs

req = TrainRequest(**filtered)
res = runner.built.trainer.train(req)
out = {
    "adapter_dir": str(getattr(res, "adapter_dir", spec["output_dir"])),
    "ok": True,
}
print(json.dumps(out))
"""


class LiquidTrainBackend:
    """Live pod trainer invoking ``sn120_v2.liquid.runner.LiquidRunner`` per GPU."""

    def __init__(self, *, python_bin: str | None = None, code_v2_path: str | None = None) -> None:
        self._python = python_bin or sys.executable
        self._code_v2_path = code_v2_path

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

        out_dir.mkdir(parents=True, exist_ok=True)
        seed = train_seed(round_seed, candidate.batch_sha256, scope="round")
        spec = {
            "round_id": round_id,
            "batch_path": str(candidate.batch_path),
            "output_dir": str(out_dir),
            "base_dir": str(config.base_model_dir),
            "head_version_id": config.king_head_version,
            "seed": seed,
            "rank": config.lora_rank,
            "train_overrides": candidate.train_overrides,
        }

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        if self._code_v2_path:
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{self._code_v2_path}:{existing}" if existing else self._code_v2_path

        log_path = out_dir / "train.log"
        try:
            proc = subprocess.run(
                [self._python, "-c", _LIQUID_TRAIN_CHILD_SCRIPT, json.dumps(spec)],
                env=env,
                capture_output=True,
                text=True,
                timeout=config.train_timeout_s,
                check=False,
            )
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
            adapter_dir = out_dir
            for line in reversed(proc.stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        if parsed.get("adapter_dir"):
                            adapter_dir = Path(parsed["adapter_dir"])
                        break
                    except json.JSONDecodeError:
                        pass
            return TrainJobResult(
                model_id=candidate.model_id,
                hotkey=candidate.hotkey,
                gpu_id=gpu_id,
                ok=True,
                adapter_path=adapter_dir,
                adapter_hash=_hash_adapter_dir(adapter_dir),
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
        (out_dir / "adapter_model.bin").write_bytes(candidate.batch_sha256.encode("utf-8"))
        return TrainJobResult(
            model_id=candidate.model_id,
            hotkey=candidate.hotkey,
            gpu_id=gpu_id,
            ok=True,
            adapter_path=out_dir,
            adapter_hash=_hash_adapter_dir(out_dir),
            wall_s=time.monotonic() - started,
        )


def train_candidates_parallel(
    *,
    candidates: Sequence[Candidate],
    round_id: str,
    round_seed: str,
    adapters_root: Path,
    config: SyncConfig,
    backend: TrainBackend,
) -> list[TrainJobResult]:
    """Train all candidates in parallel, assigning one GPU per candidate (round-robin if N > n_gpus)."""
    if not candidates:
        return []
    adapters_root.mkdir(parents=True, exist_ok=True)
    max_workers = min(len(candidates), config.n_gpus)

    def _run(idx_cand: tuple[int, Candidate]) -> TrainJobResult:
        idx, cand = idx_cand
        gpu_id = idx % config.n_gpus
        out_dir = adapters_root / cand.model_id
        return backend.train_one(
            candidate=cand,
            gpu_id=gpu_id,
            round_id=round_id,
            round_seed=round_seed,
            out_dir=out_dir,
            config=config,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_run, enumerate(candidates)))
