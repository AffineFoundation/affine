"""Synthetic LoRA generator, mock chain/submission queue, and 5-epoch king ledger."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

DEFAULT_BASE_MODEL = "Qwen3.6-35B-A3B"
DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
VALID_RANKS: tuple[int, ...] = (8, 16, 32, 64)


@dataclass(frozen=True)
class QualityProfile:
    """Hidden ground-truth quality profile used by the mock cluster to simulate LoRA behavior."""

    kind: str  # strong_overall | category_specialist | weak_baseline | noisy | corrupted | stalling | duplicate
    base_quality: float
    family_qualities: Mapping[str, float] = field(default_factory=dict)
    noise_std: float = 0.04
    latency_multiplier: float = 1.0
    stalls_after_tasks: int | None = None
    specialist_family: str | None = None

    def quality_for(self, family: str) -> float:
        return float(self.family_qualities.get(family, self.base_quality))

    def expected_weighted_quality(self, family_weights: Mapping[str, float]) -> float:
        total_w = sum(w for w in family_weights.values() if w > 0)
        if total_w <= 0:
            return self.base_quality
        return sum(self.quality_for(f) * w for f, w in family_weights.items() if w > 0) / total_w


def make_profile(
    kind: str,
    *,
    specialist_family: str | None = None,
    base_quality: float | None = None,
) -> QualityProfile:
    """Construct one of the canonical synthetic LoRA hidden quality profiles."""
    if kind == "strong_overall":
        q = 0.88 if base_quality is None else base_quality
        return QualityProfile(kind="strong_overall", base_quality=q, noise_std=0.03)
    if kind == "category_specialist":
        fam = specialist_family or "math"
        q_base = 0.45 if base_quality is None else base_quality
        return QualityProfile(
            kind="category_specialist",
            base_quality=q_base,
            family_qualities={fam: 0.94},
            noise_std=0.03,
            specialist_family=fam,
        )
    if kind == "weak_baseline":
        q = 0.35 if base_quality is None else base_quality
        return QualityProfile(kind="weak_baseline", base_quality=q, noise_std=0.04)
    if kind == "noisy":
        q = 0.55 if base_quality is None else base_quality
        return QualityProfile(kind="noisy", base_quality=q, noise_std=0.25)
    if kind == "corrupted":
        return QualityProfile(kind="corrupted", base_quality=0.0, noise_std=0.0)
    if kind == "stalling":
        return QualityProfile(
            kind="stalling",
            base_quality=0.60 if base_quality is None else base_quality,
            noise_std=0.04,
            latency_multiplier=120.0,
            stalls_after_tasks=1,
        )
    if kind == "duplicate":
        q = 0.88 if base_quality is None else base_quality
        return QualityProfile(kind="duplicate", base_quality=q, noise_std=0.03)
    raise ValueError(f"Unknown quality profile kind: {kind!r}")


@dataclass
class SyntheticLoRABundle:
    """Synthetic LoRA submission artifact with deterministic bytes and checksum."""

    bundle_id: str
    hotkey: str
    registration_id: str
    base_model: str
    rank: int
    target_modules: tuple[str, ...]
    created_at: float
    weight_blob: bytes
    sha256: str
    profile: QualityProfile
    metadata: dict[str, Any] = field(default_factory=dict)

    def computed_sha256(self) -> str:
        return hashlib.sha256(self.weight_blob).hexdigest()

    def validate(self) -> tuple[bool, str | None]:
        """Validate metadata and weight blob integrity without raising."""
        if self.base_model != DEFAULT_BASE_MODEL:
            return False, f"invalid_base_model:{self.base_model}"
        if self.rank not in VALID_RANKS:
            return False, f"invalid_rank:{self.rank}"
        if not self.target_modules or not set(self.target_modules).issubset(set(DEFAULT_TARGET_MODULES)):
            return False, "invalid_target_modules"
        if not self.hotkey or not self.registration_id:
            return False, "missing_hotkey_or_registration"
        min_bytes = 64
        if len(self.weight_blob) < min_bytes:
            return False, "truncated_weight_blob"
        if self.computed_sha256() != self.sha256:
            return False, "checksum_mismatch"
        return True, None


def generate_synthetic_lora(
    *,
    bundle_id: str,
    hotkey: str,
    registration_id: str,
    seed: int,
    profile: QualityProfile,
    created_at: float = 0.0,
    rank: int = 16,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    blob_size: int = 512,
    corrupt_mode: str | None = None,
    clone_blob_from: SyntheticLoRABundle | None = None,
) -> SyntheticLoRABundle:
    """Create a deterministic synthetic LoRA bundle (valid or intentionally corrupted/cloned)."""
    if clone_blob_from is not None:
        blob = bytes(clone_blob_from.weight_blob)
        sha = hashlib.sha256(blob).hexdigest()
        return SyntheticLoRABundle(
            bundle_id=bundle_id,
            hotkey=hotkey,
            registration_id=registration_id,
            base_model=clone_blob_from.base_model,
            rank=clone_blob_from.rank,
            target_modules=clone_blob_from.target_modules,
            created_at=created_at,
            weight_blob=blob,
            sha256=sha,
            profile=profile,
            metadata={"cloned_from": clone_blob_from.bundle_id},
        )

    rng = random.Random(seed)
    blob = bytes(rng.getrandbits(8) for _ in range(blob_size))
    sha = hashlib.sha256(blob).hexdigest()
    base_model = DEFAULT_BASE_MODEL
    actual_rank = rank
    actual_modules = tuple(target_modules)

    if corrupt_mode is None and profile.kind == "corrupted":
        corrupt_mode = rng.choice(["bad_checksum", "truncated", "invalid_metadata"])

    if corrupt_mode == "bad_checksum":
        sha = "0" * 64
    elif corrupt_mode == "truncated":
        blob = blob[:16]
        sha = hashlib.sha256(blob).hexdigest()
    elif corrupt_mode == "invalid_metadata":
        actual_rank = 999

    return SyntheticLoRABundle(
        bundle_id=bundle_id,
        hotkey=hotkey,
        registration_id=registration_id,
        base_model=base_model,
        rank=actual_rank,
        target_modules=actual_modules,
        created_at=created_at,
        weight_blob=blob,
        sha256=sha,
        profile=profile,
        metadata={"corrupt_mode": corrupt_mode} if corrupt_mode else {},
    )


@dataclass
class SubmissionRecord:
    bundle: SyntheticLoRABundle
    queue_position: int
    accepted: bool
    reason: str = "accepted"
    duplicate_of: str | None = None


class MockChainQueue:
    """Mock chain registration + submission queue enforcing SN120 intake rules.

    Rules:
      - Configurable arrival cadence (default 2–6/hr).
      - At most 1 batch per ``(hotkey, registration_id)``.
      - Corrupted artifacts (bad checksum, truncated blob, invalid metadata) are
        rejected cleanly at intake.
      - Byte-identical duplicates (matching ``sha256(weight_blob)``, ignoring
        hotkey) are excluded: earliest-queued wins, later copies are marked
        ineligible with ``duplicate_of`` pointing to the earliest bundle.
    """

    def __init__(
        self,
        *,
        min_arrivals_per_hour: float = 2.0,
        max_arrivals_per_hour: float = 6.0,
        max_records_history: int = 500,
        max_dedupe_entries: int = 0,
    ) -> None:
        self.min_arrivals_per_hour = min_arrivals_per_hour
        self.max_arrivals_per_hour = max_arrivals_per_hour
        self.max_records_history = max(0, int(max_records_history))
        self.max_dedupe_entries = max(0, int(max_dedupe_entries))
        self._queue_seq: int = 0
        self._seen_reg_keys: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._seen_blob_sha: OrderedDict[str, str] = OrderedDict()  # blob sha256 -> earliest bundle_id
        self._pinned_blob_sha: dict[str, str] = {}  # protected king / hold / active blobs (never evicted!)
        self._pending: list[SyntheticLoRABundle] = []
        self.records: list[SubmissionRecord] = []
        self.rejected_corrupted: int = 0
        self.rejected_duplicates: int = 0
        self.rejected_rate_limit: int = 0

    def pin_blob(self, blob_sha: str, bundle_id: str) -> None:
        """Pin a blob hash (e.g. current king or active 5-epoch hold) so FIFO eviction never drops it."""
        self._pinned_blob_sha[blob_sha] = bundle_id

    def unpin_blob(self, blob_sha: str) -> None:
        self._pinned_blob_sha.pop(blob_sha, None)

    def sync_pinned_blobs(self, active_pins: Mapping[str, str]) -> None:
        """Replace pinned set with current active king / hold / epoch blob hashes."""
        self._pinned_blob_sha = dict(active_pins)

    def _evict_unpinned_sha_if_needed(self) -> None:
        if self.max_dedupe_entries <= 0:
            return
        while len(self._seen_blob_sha) > self.max_dedupe_entries:
            # Find oldest unpinned key (pending bundles are also implicitly protected)
            pending_shas = {b.computed_sha256() for b in self._pending}
            evicted = False
            for sha in list(self._seen_blob_sha.keys()):
                if sha not in self._pinned_blob_sha and sha not in pending_shas:
                    del self._seen_blob_sha[sha]
                    evicted = True
                    break
            if not evicted:
                break
    def _append_record(self, rec: SubmissionRecord) -> SubmissionRecord:
        self.records.append(rec)
        if self.max_records_history > 0 and len(self.records) > self.max_records_history:
            del self.records[: len(self.records) - self.max_records_history]
        return rec

    def next_arrival_interval_s(self, rng: random.Random) -> float:
        rate_per_hr = rng.uniform(self.min_arrivals_per_hour, self.max_arrivals_per_hour)
        return 3600.0 / max(0.1, rate_per_hr)

    def submit(self, bundle: SyntheticLoRABundle) -> SubmissionRecord:
        self._queue_seq += 1
        pos = self._queue_seq

        # 1. Validate artifact integrity & metadata
        ok, err = bundle.validate()
        if not ok:
            self.rejected_corrupted += 1
            return self._append_record(
                SubmissionRecord(bundle=bundle, queue_position=pos, accepted=False, reason=err or "corrupted")
            )

        # 2. Enforce 1 batch per registration per hotkey
        reg_key = (bundle.hotkey, bundle.registration_id)
        if reg_key in self._seen_reg_keys:
            self.rejected_rate_limit += 1
            return self._append_record(
                SubmissionRecord(
                    bundle=bundle,
                    queue_position=pos,
                    accepted=False,
                    reason="duplicate_registration_for_hotkey",
                )
            )
        self._seen_reg_keys[reg_key] = None
        if self.max_dedupe_entries > 0 and len(self._seen_reg_keys) > self.max_dedupe_entries:
            self._seen_reg_keys.popitem(last=False)

        # 3. Byte-identical duplicate exclusion (earliest queued wins, ignoring hotkey)
        blob_sha = bundle.computed_sha256()
        existing_orig = self._pinned_blob_sha.get(blob_sha) or self._seen_blob_sha.get(blob_sha)
        if existing_orig is not None:
            self.rejected_duplicates += 1
            return self._append_record(
                SubmissionRecord(
                    bundle=bundle,
                    queue_position=pos,
                    accepted=False,
                    reason="byte_identical_duplicate",
                    duplicate_of=existing_orig,
                )
            )

        self._seen_blob_sha[blob_sha] = bundle.bundle_id
        self._evict_unpinned_sha_if_needed()
        self._pending.append(bundle)
        return self._append_record(
            SubmissionRecord(bundle=bundle, queue_position=pos, accepted=True, reason="accepted")
        )

    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def pending(self) -> tuple[SyntheticLoRABundle, ...]:
        """Read-only snapshot of pending bundles in FIFO queue order."""
        return tuple(self._pending)

    def snapshot_for_epoch(self, max_seats: int = 16) -> list[SyntheticLoRABundle]:
        """Pop up to ``max_seats`` eligible bundles in FIFO queue order."""
        taken = self._pending[:max_seats]
        self._pending = self._pending[max_seats:]
        return taken

    def requeue(self, bundles: Sequence[SyntheticLoRABundle]) -> None:
        """Re-insert bundles at the front of the queue (e.g. from a dead box)."""
        self._pending = list(bundles) + self._pending


@dataclass(frozen=True)
class CrownRecord:
    epoch_id: int
    bundle_id: str
    hotkey: str
    score: float
    hold_until_epoch: int  # inclusive last epoch receiving emission from this crown


class KingLedger:
    """Tracks crowned kings with a 5-epoch emission hold and NO crown bar.

    Every epoch with >= 1 eligible scored seat crowns the highest-scoring eligible
    seat unconditionally (even if its score is lower than the current king's
    previous score). Each crowned king holds emission for ``hold_epochs`` (default 5)
    epochs.
    """

    def __init__(self, *, hold_epochs: int = 5) -> None:
        self.hold_epochs = max(1, int(hold_epochs))
        self.history: list[CrownRecord] = []

    @property
    def current_king(self) -> CrownRecord | None:
        return self.history[-1] if self.history else None

    def crown(
        self,
        *,
        epoch_id: int,
        bundle_id: str,
        hotkey: str,
        score: float,
    ) -> CrownRecord:
        """Crown the top eligible seat with NO crown bar (idempotent per epoch_id)."""
        for existing in self.history:
            if existing.epoch_id == epoch_id:
                return existing
        rec = CrownRecord(
            epoch_id=epoch_id,
            bundle_id=bundle_id,
            hotkey=hotkey,
            score=float(score),
            hold_until_epoch=epoch_id + self.hold_epochs - 1,
        )
        self.history.append(rec)
        return rec

    def active_holds(self, epoch_id: int) -> list[CrownRecord]:
        """Return all crown records whose 5-epoch emission hold covers ``epoch_id``."""
        return [r for r in self.history if r.epoch_id <= epoch_id <= r.hold_until_epoch]

    def emission_weights(self, epoch_id: int) -> dict[str, float]:
        """Normalized emission weights across hotkeys currently inside the 5-epoch hold window."""
        active = self.active_holds(epoch_id)
        if not active:
            return {}
        share = 1.0 / len(active)
        weights: dict[str, float] = {}
        for rec in active:
            weights[rec.hotkey] = weights.get(rec.hotkey, 0.0) + share
        return weights

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_epochs": self.hold_epochs,
            "current_king": (
                {
                    "epoch_id": self.current_king.epoch_id,
                    "bundle_id": self.current_king.bundle_id,
                    "hotkey": self.current_king.hotkey,
                    "score": round(self.current_king.score, 6),
                    "hold_until_epoch": self.current_king.hold_until_epoch,
                }
                if self.current_king is not None
                else None
            ),
            "history": [
                {
                    "epoch_id": r.epoch_id,
                    "bundle_id": r.bundle_id,
                    "hotkey": r.hotkey,
                    "score": round(r.score, 6),
                    "hold_until_epoch": r.hold_until_epoch,
                }
                for r in self.history
            ],
        }
