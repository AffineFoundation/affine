"""Verified, confirmation-gated artifact handling for liquid crowns.

The coordinator supplies an already admitted production ``Entry`` and the
candidate metadata returned by its training pod. Pod bytes arrive only through
an injected pull callback; this module has no pod, network or credential
access. Nothing reaches ``public/`` before confirmation passes.
"""
from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path
from typing import Callable

from .. import layout
from ..canonical import Record, file_sha256, is_sha256, sha256_hex
from ..controller import HeadPublish
from ..errors import ConfigError, ContractError, InfraError, VerifyError
from ..headlog import apply_lora, fold_head, lora_ref
from ..seams import ObjectStore
from ..state import State
from ..store import delete_pending, promote_lora, publish_head, verify_files
from ..types import Entry, FoldArtifact, HeadManifest, HeadVersion, LoRAArtifact

# (seat id, relative file name) -> bytes. The production callback implements
# this over its pod transport; no transport or credentials belong here.
PullCandidate = Callable[[str, str], bytes]


def collect_kept_lora(seat_id: str, record, destination: str | Path, *, pull: PullCandidate | None = None,
                      work: str | Path | None = None) -> Path:
    """Copy a win's verified keep/lora files to AV loras/<seat_id>/.

    ``pull`` is the existing authenticated SSH byte callback. A local ``work``
    is a convenience for refill-style collectors; neither mode needs a pod key.
    The exact artifact file set is checked again after writing on AV.
    """
    if record.status != "win" or record.lora_kept != "keep/lora":
        raise InfraError("liquid LoRA collection needs a win with a kept artifact")
    artifact = LoRAArtifact.from_dict(record.lora_artifact)
    required = {"adapter_config.json", "adapter_model.safetensors", "train_report.json"}
    if set(artifact.files) != required or set(artifact.sizes) != required:
        raise InfraError("liquid collected LoRA has an unexpected file set")
    if artifact.lora_hash != record.lora_hash:
        raise InfraError("liquid kept LoRA does not match the result lora_hash")
    if (pull is None) == (work is None):
        raise ConfigError("liquid LoRA collection needs exactly one SSH pull or local work path")
    layout.liquid_seat_batch(seat_id)
    root = Path(destination)
    destination = root / seat_id
    if destination.exists():
        raise InfraError("liquid AV LoRA destination already exists")
    temporary = root / f".{seat_id}.partial"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    try:
        for name, expected in sorted(artifact.files.items()):
            data = pull(seat_id, name) if pull is not None else (Path(work) / "keep/lora" / name).read_bytes()
            if not isinstance(data, bytes) or len(data) != artifact.sizes[name] or sha256_hex(data) != expected:
                raise InfraError("liquid collected LoRA does not match its result artifact")
            path = temporary / name
            path.write_bytes(data)
            if file_sha256(path) != expected:
                raise InfraError("liquid AV LoRA copy does not match its result artifact")
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


@dataclasses.dataclass(frozen=True)
class PreparedCandidate(Record):
    """Private durable candidate metadata, not eligible for publication."""

    seat_id: str
    artifact: LoRAArtifact
    stacked_manifest: HeadManifest
    fold: FoldArtifact
    batch_key: str
    batch_sha256: str
    merged_weights_sha256: str

    @property
    def folded_head(self) -> HeadVersion:
        return fold_head(self.stacked_manifest.head, self.fold, self.stacked_manifest.head.applied_at)

    @property
    def manifest(self) -> HeadManifest:
        return HeadManifest(self.folded_head, self.fold.base_files, self.fold.master_files, {})

    def check(self) -> None:
        if not is_sha256(self.merged_weights_sha256) or self.fold.base_hash != self.merged_weights_sha256:
            raise VerifyError("prepared liquid candidate does not match its gate merged_weights_sha256")
        if self.fold.parent_version_id != self.stacked_manifest.head.version_id:
            raise VerifyError("prepared liquid fold belongs to another stacked head")
        if self.artifact.batch_sha256 != self.batch_sha256:
            raise VerifyError("prepared liquid candidate belongs to another batch")
        if not self.stacked_manifest.head.loras or self.stacked_manifest.head.loras[-1].lora_hash != self.artifact.lora_hash:
            raise VerifyError("prepared liquid head does not name the candidate LoRA")
        if self.fold.prefix != layout.pending_fold_prefix(self.fold.parent_version_id):
            raise VerifyError("prepared liquid fold is outside its content-addressed pending prefix")
        self.manifest

    @property
    def record_key(self) -> str:
        return f"{self.artifact.prefix}/liquid-prepared.json"


class CandidatePublisher:
    """Pull, verify and CPU-fold one candidate, then gate all publication.

    ``folder`` is normally ``ChainFolder`` configured with CPU reference fold
    settings (the fp32 master plus LoRA, with bf16 output rounding). It is
    injected so offline tests use the same fail-closed gate. ``HeadPublish``
    selects full or chain-mode fold publication exactly as production does.

    The opaque private preparation record permits restart recovery without a
    second journal writer. Recovery checks its content hash; publication still
    requires the coordinator's explicit pass decision.
    """

    def __init__(
        self,
        store: ObjectStore,
        folder,
        pull: PullCandidate,
        *,
        head: HeadPublish | None = None,
    ) -> None:
        if not callable(pull):
            raise ConfigError("liquid candidate publication needs an injected pull callback")
        self.store, self.folder, self.pull = store, folder, pull
        self.head = head or HeadPublish()
        self._prepared: dict[str, PreparedCandidate] = {}

    @staticmethod
    def _seat_id(entry: Entry, seat_id: str) -> str:
        if not isinstance(entry, Entry) or not isinstance(seat_id, str) or not seat_id:
            raise ConfigError("a liquid candidate needs its admitted Entry and a nonempty seat id")
        # Validates the production object-key component before any store use.
        layout.liquid_seat_batch(seat_id)
        return seat_id

    def prepare(
        self,
        state: State,
        entry: Entry,
        artifact: LoRAArtifact,
        *,
        seat_id: str,
        merged_weights_sha256: str,
        at: int,
    ) -> PreparedCandidate:
        """Stage verified LoRA files and make the private production fold."""
        seat_id = self._seat_id(entry, seat_id)
        if seat_id in self._prepared or self.pending(seat_id):
            raise ContractError(f"liquid candidate {seat_id!r} is already prepared")
        if not isinstance(artifact, LoRAArtifact) or not is_sha256(merged_weights_sha256):
            raise VerifyError("a liquid candidate needs a LoRA and a merged-weights sha256")
        if artifact.batch_sha256 != entry.batch.batch_sha256:
            raise VerifyError("the candidate LoRA belongs to another batch")
        if artifact.head_version_id != state.head.version_id:
            raise VerifyError("the candidate LoRA belongs to another head")
        lora_prefix = layout.pending_lora_prefix(seat_id, "confirmation", 0)
        stacked = apply_lora(state.head, artifact, lora_ref(seat_id, entry, artifact), at)
        fold_prefix = layout.pending_fold_prefix(stacked.version_id)
        staged = dataclasses.replace(artifact, prefix=lora_prefix)
        # One attempt owns both prefixes. A retry cannot trust old partial
        # files, and a candidate fold cannot read a LoRA from public/.
        delete_pending(self.store, lora_prefix)
        delete_pending(self.store, fold_prefix)
        try:
            for name, expected in sorted(staged.files.items()):
                data = self.pull(seat_id, name)
                if not isinstance(data, bytes):
                    raise VerifyError(f"pulled candidate file {name!r} is not bytes")
                if len(data) != staged.sizes[name] or sha256_hex(data) != expected:
                    raise VerifyError(f"pulled candidate file {name!r} does not match its sha256 and size")
                self.store.put(f"{staged.prefix}/{name}", data)
            verify_files(self.store, staged.prefix, staged.files, staged.sizes)
            stacked = apply_lora(state.head, staged, lora_ref(seat_id, entry, staged), at)
            # ChainFolder.fold reads the now-public old head and pending LoRA;
            # its deterministic CPU reference fold remakes fp32 master + LoRA
            # and rounds the served base to bf16 before hashing its manifest.
            fold = self.folder.fold(stacked, state.params, fold_prefix)
            prepared = PreparedCandidate(
                seat_id, staged,
                HeadManifest(stacked, state.manifest.base_files, state.manifest.master_files,
                             {staged.lora_hash: staged.files}),
                fold, entry.batch.uri, entry.batch.batch_sha256, merged_weights_sha256,
            )
            prepared.check()
            self.store.put(prepared.record_key, prepared.to_json())
            if self.store.sha256(prepared.record_key) != prepared.digest():
                raise VerifyError("the private prepared-candidate record does not match its sha256")
            self._prepared[seat_id] = prepared
            return prepared
        except BaseException:
            delete_pending(self.store, lora_prefix)
            delete_pending(self.store, fold_prefix)
            self.folder.drop(state.head)
            raise

    def pending(self, seat_id: str) -> bool:
        """Whether this seat has one durable preparation record."""
        layout.liquid_seat_batch(seat_id)
        key = f"{layout.pending_lora_prefix(seat_id, 'confirmation', 0)}/liquid-prepared.json"
        return self.store.exists(key)

    def load(self, seat_id: str) -> PreparedCandidate | None:
        """Load and verify the one pending preparation after restart."""
        layout.liquid_seat_batch(seat_id)
        prefix = layout.pending_lora_prefix(seat_id, "confirmation", 0)
        key = f"{prefix}/liquid-prepared.json"
        try:
            if not self.store.exists(key):
                return None
            candidate = PreparedCandidate.from_json(self.store.get(key))
        except KeyError:
            return None
        if candidate.seat_id != seat_id:
            raise VerifyError("the private prepared-candidate record belongs to another seat")
        recovered = self.recover(candidate)
        if recovered.artifact.prefix != prefix:
            raise VerifyError("the prepared LoRA is outside its seat's pending prefix")
        return recovered

    def recover(self, prepared: PreparedCandidate) -> PreparedCandidate:
        """Recover a prepared candidate from its private durable record.

        The coordinator reconstructs the candidate reference from its seat and
        current head. The opaque store record, not caller-supplied metadata,
        supplies all publication facts. Actual staged bytes are verified again
        by production promotion before anything can go public.
        """
        prepared.check()
        try:
            if self.store.sha256(prepared.record_key) != prepared.digest():
                raise VerifyError("the private prepared-candidate record does not match its sha256")
            recovered = PreparedCandidate.from_json(self.store.get(prepared.record_key))
        except KeyError:
            raise VerifyError("the private prepared-candidate record is missing") from None
        if recovered != prepared:
            raise VerifyError("the private prepared-candidate record names another candidate")
        recovered.check()
        self._prepared[recovered.seat_id] = recovered
        return recovered

    def finalize(self, prepared: PreparedCandidate) -> None:
        """Consume staging after the coordinator commits its journal.

        Cleanup is deliberately separate from publication: a crash after a
        successful pass but before that journal commit leaves every recovery
        fact intact. Repeating cleanup is safe, including after a partial
        cleanup removed the private preparation record. Finalization never
        writes public objects and therefore cannot itself crown a candidate.
        """
        prepared.check()
        seat_id = prepared.seat_id
        layout.liquid_seat_batch(seat_id)
        lora_prefix = layout.pending_lora_prefix(seat_id, "confirmation", 0)
        fold_prefix = layout.pending_fold_prefix(prepared.stacked_manifest.head.version_id)
        if prepared.artifact.prefix != lora_prefix or prepared.fold.prefix != fold_prefix:
            raise VerifyError("prepared liquid cleanup names an unexpected pending prefix")
        delete_pending(self.store, lora_prefix)
        delete_pending(self.store, fold_prefix)
        self._prepared.pop(seat_id, None)

    def discard(self, seat_id: str) -> None:
        """Remove an invalidated old-head candidate; never writes public objects."""
        prepared = self.load(seat_id)
        if prepared is not None:
            self.finalize(prepared)

    def resolve(self, prepared: PreparedCandidate, *, passed: bool) -> HeadManifest | None:
        """Publish exactly this prepared candidate on pass.

        The coordinator must supply the object from ``prepare`` or ``recover``.
        Arbitrary metadata cannot be substituted at confirmation time. A loss
        consumes the preparation immediately. A pass retains it until
        ``finalize`` so a crash before the coordinator's journal commit can be
        retried; the production publication operations are idempotent.
        """
        current = self._prepared.get(prepared.seat_id)
        if current is None:
            current = self.recover(prepared)
        if current != prepared:
            raise ContractError("confirmation does not name the prepared liquid candidate")
        if not passed:
            self.finalize(prepared)
            return None
        prepared.check()
        try:
            actual_batch_sha = self.store.sha256(prepared.batch_key)
        except KeyError:
            raise VerifyError("the winner's private batch is missing") from None
        if actual_batch_sha != prepared.batch_sha256:
            raise VerifyError("the winner's private batch does not match its sha256")
        # Fail closed before the first public write. Promotion repeats all
        # checks, including the copied bytes, but a known-bad staged file must
        # never leave a partial unconfirmed public artifact set. Preparation is
        # retained after any failure so the exact candidate can be retried.
        verify_files(self.store, prepared.artifact.prefix, prepared.artifact.files, prepared.artifact.sizes)
        verify_files(self.store, f"{prepared.fold.prefix}/base", prepared.fold.base_files)
        verify_files(self.store, f"{prepared.fold.prefix}/master", prepared.fold.master_files)
        # Production promotion verifies pending bytes and copied bytes.
        promote_lora(self.store, prepared.artifact)
        public_batch = layout.winner_batch(prepared.seat_id)
        self.store.copy(prepared.batch_key, public_batch)
        if self.store.sha256(public_batch) != prepared.batch_sha256:
            self.store.delete(public_batch)
            raise VerifyError("the winner's public batch does not match its sha256")
        self.head.promote(self.store, prepared.fold)
        # Both parent and fold are durable before the public pointer moves;
        # the journal records the same two-step lineage.
        publish_head(self.store, prepared.stacked_manifest)
        manifest = prepared.manifest
        # publish_head checks the LoRA again and moves current last, only after
        # the content-addressed head manifest reads back correctly. A repeated
        # call writes the same objects, allowing crash recovery before commit.
        publish_head(self.store, manifest)
        return manifest


LiquidArtifacts = CandidatePublisher
