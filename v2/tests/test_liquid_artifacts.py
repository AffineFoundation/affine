"""Offline candidate verification and confirmation-gated publication."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

import sn120_v2.liquid.artifacts as artifact_publication
from sn120_v2 import layout
from sn120_v2.canonical import manifest_digest, sha256_hex
from sn120_v2.errors import VerifyError
from sn120_v2.headlog import fold_head
from sn120_v2.liquid.artifacts import CandidatePublisher
from sn120_v2.store import LocalStore
from sn120_v2.types import FoldArtifact, HeadManifest, HeadVersion


class FakeFolder:
    """The ChainFolder seam, with local bytes and deterministic metadata."""

    def __init__(self, store, base_files, master_files, base_bytes, master_bytes):
        self.store = store
        self.base_files = base_files
        self.master_files = master_files
        self.base_bytes = base_bytes
        self.master_bytes = master_bytes
        self.calls = []
        self.dropped = []

    def fold(self, head, params, out_prefix):
        self.calls.append((head, params, out_prefix))
        for name, data in self.base_bytes.items():
            self.store.put(f"{out_prefix}/base/{name}", data)
        for name, data in self.master_bytes.items():
            self.store.put(f"{out_prefix}/master/{name}", data)
        return FoldArtifact(head.version_id, manifest_digest(self.base_files), self.base_files,
                            manifest_digest(self.master_files), self.master_files, out_prefix, "local-test-image")

    def drop(self, head):
        self.dropped.append(head)


def make_case(tmp_path, build, *, merged_matches=True):
    store = LocalStore(tmp_path / "objects")
    parent_files = {"model.safetensors": sha256_hex(b"parent-base")}
    parent_master = {"master.safetensors": sha256_hex(b"parent-master")}
    parent = HeadVersion.make(parent_version_id=None, base_hash=manifest_digest(parent_files),
                              base_fp32_master_digest=manifest_digest(parent_master), loras=(),
                              round_id="genesis", applied_at=100)
    for name, sha in parent_files.items():
        store.put(layout.public_base_file(parent.base_hash, name), sha.encode())
    state = SimpleNamespace(head=parent, manifest=HeadManifest(parent, parent_files, parent_master, {}),
                            params=build.params())
    entry = build.entry(0, uid=7)
    entry = dataclasses.replace(entry, batch=dataclasses.replace(
        entry.batch, uri=layout.liquid_seat_batch("seat-winner")))
    batch_bytes = b"opaque frozen winner bytes"
    entry = dataclasses.replace(entry, batch=dataclasses.replace(entry.batch, batch_sha256=sha256_hex(batch_bytes)))
    store.put(entry.batch.uri, batch_bytes)
    artifact = build.artifact(parent, entry, state.params)
    pod = {name: f"local candidate bytes: {name}".encode() for name in artifact.files}
    files = {name: sha256_hex(data) for name, data in pod.items()}
    artifact = dataclasses.replace(artifact, lora_hash=manifest_digest(files), files=files,
                                   sizes={name: len(data) for name, data in pod.items()})
    folded_bytes = {"model.safetensors": b"fp32-master-plus-lora-rounded-bf16", "config.json": b"config"}
    folded_files = {name: sha256_hex(data) for name, data in folded_bytes.items()}
    folded_bytes_master = {"master.safetensors": b"new-fp32-master"}
    folded_master = {name: sha256_hex(data) for name, data in folded_bytes_master.items()}
    folder = FakeFolder(store, folded_files, folded_master, folded_bytes, folded_bytes_master)
    pulls = []

    def pull(seat_id, name):
        pulls.append((seat_id, name))
        return pod[name]

    publisher = CandidatePublisher(store, folder, pull)
    gate_hash = manifest_digest(folded_files)
    if not merged_matches:
        gate_hash = "0" * 64
    if merged_matches is None:
        pod[next(iter(pod))] = b"changed pod bytes"
    prepared = publisher.prepare(state, entry, artifact, seat_id="seat-winner",
                                 merged_weights_sha256=gate_hash, at=200)
    return SimpleNamespace(store=store, state=state, entry=entry, artifact=artifact, pod=pod, pulls=pulls,
                           folder=folder, publisher=publisher, prepared=prepared, gate_hash=gate_hash)


def public_keys(store):
    return store.list("public")


def test_pass_publishes_only_winner_with_production_head_metadata(tmp_path, build):
    case = make_case(tmp_path, build)
    store, prepared = case.store, case.prepared
    # Queued/loser material exists only in the input and private zones.
    store.put(layout.liquid_seat_batch("seat-queued"), b"queued opaque bytes")
    store.put("pending/rounds/other-seat/lora.bin", b"loser opaque bytes")
    assert public_keys(store) == [layout.public_base_file(case.state.head.base_hash, "model.safetensors")]

    manifest = case.publisher.resolve(prepared, passed=True)
    assert case.publisher.pending("seat-winner")
    case.publisher.finalize(prepared)  # The coordinator calls this after journal commit.

    assert manifest is not None and manifest.head.folded and not manifest.head.loras
    assert manifest.head == fold_head(prepared.stacked_manifest.head, prepared.fold, 200)
    assert manifest.head.base_hash == case.gate_hash
    assert manifest.base_files == case.folder.base_files
    assert manifest.master_files == case.folder.master_files
    assert manifest.lora_files == {}
    ref = prepared.stacked_manifest.head.loras[0]
    assert (ref.round_id, ref.miner_uid, ref.miner_hotkey) == ("seat-winner", 7, "hk7")
    assert ref.lora_hash == case.artifact.lora_hash and ref.batch_sha256 == case.entry.batch.batch_sha256
    assert case.pulls == [("seat-winner", name) for name in sorted(case.pod)]
    assert case.folder.calls[0][0] == prepared.stacked_manifest.head
    assert case.folder.calls[0][1] is case.state.params
    assert store.get(layout.winner_batch("seat-winner")) == b"opaque frozen winner bytes"
    assert store.get(layout.CURRENT) == manifest.to_json()
    assert store.get(layout.head_manifest(manifest.head.version_id)) == manifest.to_json()
    for name in case.pod:
        assert store.get(layout.public_lora_file(case.artifact.lora_hash, name)) == case.pod[name]
    assert not store.exists(layout.winner_batch("seat-queued"))
    assert store.get(layout.liquid_seat_batch("seat-queued")) == b"queued opaque bytes"
    assert store.list("pending/folds") == []
    assert store.get("pending/rounds/other-seat/lora.bin") == b"loser opaque bytes"


def test_fold_gate_hash_mismatch_refuses_before_any_publication(tmp_path, build, monkeypatch):
    captured = {}
    original = CandidatePublisher.prepare

    def prepare_and_capture(self, *args, **kwargs):
        captured["store"] = self.store
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CandidatePublisher, "prepare", prepare_and_capture)
    with pytest.raises(VerifyError, match="merged_weights_sha256"):
        make_case(tmp_path, build, merged_matches=False)
    store = captured["store"]
    assert store.list("public/loras") == []
    assert not store.exists(layout.winner_batch("seat-winner"))
    assert not store.exists(layout.CURRENT)
    assert store.list("public/bases") == [layout.public_base_file(
        manifest_digest({"model.safetensors": sha256_hex(b"parent-base")}), "model.safetensors")]
    assert store.list("pending") == []


def test_pulled_lora_hash_mismatch_refuses_before_fold_or_publication(tmp_path, build):
    with pytest.raises(VerifyError, match="pulled candidate file"):
        make_case(tmp_path, build, merged_matches=None)


def test_prepared_candidate_recovers_from_private_record_after_restart(tmp_path, build):
    case = make_case(tmp_path, build)

    def no_pull(seat_id, name):
        raise AssertionError("recovery must not pull from a pod")

    restarted = CandidatePublisher(case.store, case.folder, no_pull)
    recovered = restarted.load("seat-winner")
    assert recovered == case.prepared and recovered is not case.prepared
    manifest = restarted.resolve(recovered, passed=True)
    assert manifest == case.prepared.manifest
    assert case.store.get(layout.CURRENT) == manifest.to_json()
    assert restarted.pending("seat-winner")
    restarted.finalize(recovered)
    assert case.store.list("pending/folds") == []


def test_loss_consumes_candidate_without_lora_batch_or_head_publication(tmp_path, build):
    case = make_case(tmp_path, build)
    parent_keys = set(public_keys(case.store))
    assert case.publisher.resolve(case.prepared, passed=False) is None
    assert set(public_keys(case.store)) == parent_keys
    assert not case.store.exists(layout.CURRENT)
    assert case.store.list("pending/folds") == []
    with pytest.raises(VerifyError, match="prepared-candidate record is missing"):
        case.publisher.resolve(case.prepared, passed=True)


def test_tampered_staged_lora_cannot_publish_current_or_winner_batch(tmp_path, build):
    case = make_case(tmp_path, build)
    name = next(iter(case.pod))
    case.store.put(f"{case.prepared.artifact.prefix}/{name}", b"changed after verification")
    with pytest.raises(VerifyError):
        case.publisher.resolve(case.prepared, passed=True)
    assert not case.store.exists(layout.CURRENT)
    assert not case.store.exists(layout.winner_batch("seat-winner"))
    assert case.publisher.pending("seat-winner")
    assert case.publisher.load("seat-winner") == case.prepared
    case.publisher.finalize(case.prepared)
    assert case.store.list("pending/folds") == []


def test_wrong_batch_hash_is_refused_before_winner_publication(tmp_path, build):
    case = make_case(tmp_path, build)
    case.store.put(case.entry.batch.uri, b"private bytes changed after admission")
    with pytest.raises(VerifyError, match="private batch"):
        case.publisher.resolve(case.prepared, passed=True)
    assert not case.store.exists(layout.winner_batch("seat-winner"))
    assert not case.store.exists(layout.CURRENT)
    assert case.publisher.pending("seat-winner")
    case.publisher.finalize(case.prepared)
    assert case.store.list("pending/folds") == []


@pytest.mark.parametrize("kind", ["base", "master"])
def test_partial_fold_preflight_failure_preserves_recovery_without_public_writes(tmp_path, build, kind):
    case = make_case(tmp_path, build)
    before = {key: case.store.get(key) for key in public_keys(case.store)}
    name = next(iter(case.prepared.fold.base_files if kind == "base" else case.prepared.fold.master_files))
    case.store.put(f"{case.prepared.fold.prefix}/{kind}/{name}", b"opaque tampered fold bytes")

    with pytest.raises(VerifyError, match="sha256"):
        case.publisher.resolve(case.prepared, passed=True)

    assert {key: case.store.get(key) for key in public_keys(case.store)} == before
    assert not case.store.exists(layout.CURRENT)
    assert not case.store.exists(layout.winner_batch("seat-winner"))
    assert case.publisher.load("seat-winner") == case.prepared
    case.publisher.finalize(case.prepared)


def test_pass_before_journal_commit_recovers_and_retries_idempotently(tmp_path, build, monkeypatch):
    case = make_case(tmp_path, build)
    original_publish_head = artifact_publication.publish_head

    def crash_after_final_publication(store, manifest):
        original_publish_head(store, manifest)
        if not manifest.head.loras:
            raise RuntimeError("simulated crash before coordinator journal commit")

    monkeypatch.setattr(artifact_publication, "publish_head", crash_after_final_publication)
    with pytest.raises(RuntimeError, match="simulated crash"):
        case.publisher.resolve(case.prepared, passed=True)
    assert case.publisher.pending("seat-winner")
    before = {key: case.store.get(key) for key in public_keys(case.store)}
    assert case.store.get(layout.CURRENT) == case.prepared.manifest.to_json()

    def no_pull(seat_id, name):
        raise AssertionError("pass retry must use durable preparation, not the pod")

    restarted = CandidatePublisher(case.store, case.folder, no_pull)
    monkeypatch.setattr(artifact_publication, "publish_head", original_publish_head)
    recovered = restarted.load("seat-winner")
    assert recovered == case.prepared
    manifest = restarted.resolve(recovered, passed=True)
    assert manifest == case.prepared.manifest
    assert {key: case.store.get(key) for key in public_keys(case.store)} == before
    assert restarted.pending("seat-winner")

    # The coordinator finalizes only after both journal records are durable.
    restarted.finalize(recovered)
    restarted.finalize(recovered)
    assert not restarted.pending("seat-winner")
    assert case.store.list(case.prepared.fold.prefix) == []
    assert {key: case.store.get(key) for key in public_keys(case.store)} == before
    with pytest.raises(VerifyError, match="prepared-candidate record is missing"):
        restarted.resolve(recovered, passed=True)
