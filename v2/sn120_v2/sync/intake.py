"""Round intake: latest valid submission per hotkey, byte-identical deduplication, cap N.

Reads a directory of job subdirectories (each containing ``job.json``,
``batch.json``, and optionally ``irt.json``) copied from history so the shadow
server can replay real submissions without touching live validator state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Candidate:
    """One accepted miner submission entering a synchronous round."""

    hotkey: str
    uid: int
    commit_time: float
    job_id: str
    job_dir: Path
    batch_path: Path
    batch_sha256: str
    batch_bytes: int
    irt_path: Path | None = None
    train_overrides: dict[str, Any] = field(default_factory=dict)
    prebuilt_adapter_path: Path | None = None

    @property
    def model_id(self) -> str:
        """Stable vLLM LoRA adapter identifier for this candidate."""
        return f"cand_{self.hotkey[:10]}_{self.batch_sha256[:10]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hotkey": self.hotkey,
            "uid": self.uid,
            "commit_time": self.commit_time,
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "batch_path": str(self.batch_path),
            "batch_sha256": self.batch_sha256,
            "batch_bytes": self.batch_bytes,
            "irt_path": str(self.irt_path) if self.irt_path else None,
            "model_id": self.model_id,
            "train_overrides": dict(self.train_overrides),
            "prebuilt_adapter_path": str(self.prebuilt_adapter_path) if self.prebuilt_adapter_path else None,
        }


@dataclass(frozen=True)
class IntakeRejection:
    """Audit record for a job directory excluded during intake."""

    job_dir: str
    reason: str
    hotkey: str = ""
    batch_sha256: str = ""
    duplicate_of: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_dir": self.job_dir,
            "reason": self.reason,
            "hotkey": self.hotkey,
            "batch_sha256": self.batch_sha256,
            "duplicate_of": self.duplicate_of,
        }


@dataclass(frozen=True)
class IntakeResult:
    """Deterministic output of round intake."""

    accepted: tuple[Candidate, ...]
    rejected: tuple[IntakeRejection, ...]
    total_scanned: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_scanned": self.total_scanned,
            "accepted_count": len(self.accepted),
            "rejected_count": len(self.rejected),
            "accepted": [c.to_dict() for c in self.accepted],
            "rejected": [r.to_dict() for r in self.rejected],
        }


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _parse_commit_time(job: dict[str, Any], job_path: Path) -> float:
    for key in ("commit_time", "committed_at", "submitted_at", "created_at", "registered_at", "timestamp", "block"):
        val = job.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, str) and val.strip():
            try:
                return float(val.strip())
            except ValueError:
                pass
    commitment = job_path.parent / "commitment.json"
    if commitment.is_file():
        try:
            block = json.loads(commitment.read_text(encoding="utf-8")).get("block")
            if isinstance(block, int) and not isinstance(block, bool):
                return float(block)
        except (OSError, ValueError, AttributeError):
            pass
    return float(job_path.stat().st_mtime)


def _validate_batch_json(batch_path: Path) -> tuple[bool, str, dict[str, Any]]:
    """Basic structural check that batch.json is valid non-empty JSON."""
    try:
        raw = batch_path.read_bytes()
    except OSError as exc:
        return False, f"unreadable batch.json: {exc}", {}
    if not raw.strip():
        return False, "empty batch.json", {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"invalid batch.json: {exc}", {}
    if isinstance(parsed, dict):
        # Accept v2/v4 dict batches (must have rows/prompts/examples/stages or non-empty keys).
        if not parsed:
            return False, "empty batch object", {}
        train = parsed.get("train") if isinstance(parsed.get("train"), dict) else {}
        return True, "", train
    if isinstance(parsed, list):
        if not parsed:
            return False, "empty batch list", {}
        return True, "", {}
    return False, "batch.json must be a JSON object or list", {}


def _find_prebuilt_adapter(job_dir: Path, job: dict[str, Any]) -> Path | None:
    explicit = job.get("adapter_path") or job.get("lora_path")
    if isinstance(explicit, str) and explicit.strip():
        p = Path(explicit.strip())
        if p.exists():
            return p
    for name in ("adapter", "lora", "challenger"):
        cand = job_dir / name
        if cand.is_dir() and (cand / "adapter_config.json").exists():
            return cand
    return None


def scan_intake_dir(
    intake_dir: Path,
    *,
    max_candidates: int = 7,
    exclude_batch_hashes: frozenset[str] = frozenset(),
) -> IntakeResult:
    """Scan ``intake_dir`` for job subdirectories and apply round intake rules:

    1. Validate ``job.json`` and ``batch.json``; reject malformed or incomplete dirs.
    2. Keep only the **latest valid submission per hotkey** (highest ``commit_time``,
       tie-break lexicographically on ``job_id`` / dir name).
    3. Exclude **byte-identical duplicate batches** across hotkeys: if two hotkeys
       submitted identical ``batch.json`` bytes, keep the earliest commit (tie-break
       on hotkey ascending) and reject later copies. Also reject any batch whose
       SHA-256 is in ``exclude_batch_hashes``.
    4. Order remaining candidates deterministically by ``(commit_time, hotkey)`` and
       cap at ``max_candidates``.
    """
    if not intake_dir.is_dir():
        raise FileNotFoundError(f"intake directory does not exist: {intake_dir}")

    job_dirs = sorted(p for p in intake_dir.iterdir() if p.is_dir())
    valid_by_hotkey: dict[str, Candidate] = {}
    rejected: list[IntakeRejection] = []

    for job_dir in job_dirs:
        job_file = job_dir / "job.json"
        batch_file = job_dir / "batch.json"
        if not job_file.is_file():
            rejected.append(IntakeRejection(str(job_dir), "missing job.json"))
            continue
        if not batch_file.is_file():
            rejected.append(IntakeRejection(str(job_dir), "missing batch.json"))
            continue
        try:
            job = json.loads(job_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append(IntakeRejection(str(job_dir), f"invalid job.json: {exc}"))
            continue
        if not isinstance(job, dict):
            rejected.append(IntakeRejection(str(job_dir), "job.json must be an object"))
            continue

        hotkey = str(job.get("hotkey") or job.get("miner_hotkey") or "").strip()
        if not hotkey:
            rejected.append(IntakeRejection(str(job_dir), "missing hotkey in job.json"))
            continue

        ok, err, batch_train = _validate_batch_json(batch_file)
        if not ok:
            rejected.append(IntakeRejection(str(job_dir), err, hotkey=hotkey))
            continue

        batch_sha, batch_bytes = _sha256_file(batch_file)
        declared_sha = str(job.get("batch_sha256") or "").strip().lower()
        if declared_sha and declared_sha != batch_sha:
            rejected.append(
                IntakeRejection(
                    str(job_dir),
                    f"batch_sha256 mismatch: job.json={declared_sha[:12]} actual={batch_sha[:12]}",
                    hotkey=hotkey,
                    batch_sha256=batch_sha,
                )
            )
            continue

        uid_raw = job.get("uid", job.get("miner_uid", -1))
        try:
            uid = int(uid_raw)
        except (TypeError, ValueError):
            uid = -1

        commit_time = _parse_commit_time(job, job_file)
        job_id = str(job.get("job_id") or job_dir.name)
        irt_file = job_dir / "irt.json"
        irt_path = irt_file if irt_file.is_file() else None
        train_overrides = dict(batch_train)
        if isinstance(job.get("train"), dict):
            train_overrides.update(job["train"])
        prebuilt = _find_prebuilt_adapter(job_dir, job)

        cand = Candidate(
            hotkey=hotkey,
            uid=uid,
            commit_time=commit_time,
            job_id=job_id,
            job_dir=job_dir,
            batch_path=batch_file,
            batch_sha256=batch_sha,
            batch_bytes=batch_bytes,
            irt_path=irt_path,
            train_overrides=train_overrides,
            prebuilt_adapter_path=prebuilt,
        )

        prev = valid_by_hotkey.get(hotkey)
        if prev is None:
            valid_by_hotkey[hotkey] = cand
        elif (cand.commit_time, cand.job_id) > (prev.commit_time, prev.job_id):
            rejected.append(
                IntakeRejection(
                    str(prev.job_dir),
                    "superseded_by_newer_hotkey_submission",
                    hotkey=prev.hotkey,
                    batch_sha256=prev.batch_sha256,
                )
            )
            valid_by_hotkey[hotkey] = cand
        else:
            rejected.append(
                IntakeRejection(
                    str(cand.job_dir),
                    "superseded_by_newer_hotkey_submission",
                    hotkey=cand.hotkey,
                    batch_sha256=cand.batch_sha256,
                )
            )

    # Sort per-hotkey winners by earliest commit_time then hotkey for deterministic dedup.
    ordered = sorted(valid_by_hotkey.values(), key=lambda c: (c.commit_time, c.hotkey))
    seen_hashes: dict[str, Candidate] = {}
    deduped: list[Candidate] = []
    for cand in ordered:
        if cand.batch_sha256 in exclude_batch_hashes:
            rejected.append(
                IntakeRejection(
                    str(cand.job_dir),
                    "excluded_prior_batch_hash",
                    hotkey=cand.hotkey,
                    batch_sha256=cand.batch_sha256,
                )
            )
            continue
        owner = seen_hashes.get(cand.batch_sha256)
        if owner is not None:
            rejected.append(
                IntakeRejection(
                    str(cand.job_dir),
                    "duplicate_batch_bytes",
                    hotkey=cand.hotkey,
                    batch_sha256=cand.batch_sha256,
                    duplicate_of=owner.hotkey,
                )
            )
            continue
        seen_hashes[cand.batch_sha256] = cand
        deduped.append(cand)

    accepted = tuple(deduped[:max_candidates])
    for overflow in deduped[max_candidates:]:
        rejected.append(
            IntakeRejection(
                str(overflow.job_dir),
                f"exceeded_max_candidates_{max_candidates}",
                hotkey=overflow.hotkey,
                batch_sha256=overflow.batch_sha256,
            )
        )

    return IntakeResult(
        accepted=accepted,
        rejected=tuple(rejected),
        total_scanned=len(job_dirs),
    )
