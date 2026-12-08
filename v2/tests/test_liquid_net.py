"""Offline production-journal liquid network simulations."""
from __future__ import annotations

import dataclasses
import json
import multiprocessing
from pathlib import Path

import pytest

from sn120_v2 import layout
from sn120_v2.errors import ConfigError, FencedError, JournalCorrupt
from sn120_v2.headlog import apply_lora, lora_ref
from sn120_v2.journal import JOURNAL_FILE, Journal, read_journal
from sn120_v2.liquid.net import CoordinatorLock, NetworkCoordinator, cutover_check, train_seed, weights_dry_run
from sn120_v2.canonical import manifest_digest
from sn120_v2.chain import FakeChain, Reader
from sn120_v2.params import Params
from sn120_v2.state import (GENESIS, PARAMS_SET, REGISTRATIONS_SYNCED, SEATS_REQUEUED,
                            load, replay)
from sn120_v2.types import HeadManifest, King, QueueEntry


def offline_artifacts(state, build, entries):
    """Local byte store and deterministic fold; no pod, network, or model data."""
    from sn120_v2.liquid.artifacts import CandidatePublisher
    from sn120_v2.store import LocalStore
    from sn120_v2.types import FoldArtifact
    import tempfile
    from pathlib import Path
    from sn120_v2.canonical import sha256_hex

    store = LocalStore(Path(tempfile.mkdtemp(prefix="liquid-net-offline-")))
    pods = {}

    class Folder:
        def fold(self, head, params, prefix):
            base = {"model": sha256_hex(f"folded:{head.version_id}".encode())}
            master = {"master": sha256_hex(b"master")}
            store.put(f"{prefix}/base/model", f"folded:{head.version_id}".encode())
            store.put(f"{prefix}/master/master", b"master")
            return FoldArtifact(head.version_id, manifest_digest(base), base,
                                manifest_digest(master), master, prefix, "sim-image")

        def drop(self, head):
            pass

    def pull(seat_id, name):
        return pods[seat_id][name]

    publisher = CandidatePublisher(store, Folder(), pull)
    original_prepare = publisher.prepare

    def prepare_with_seat_bytes(current_state, entry, artifact, **kwargs):
        store.copy(entry.batch.uri, layout.liquid_seat_batch(kwargs["seat_id"]))
        entry = dataclasses.replace(entry, batch=dataclasses.replace(
            entry.batch, uri=layout.liquid_seat_batch(kwargs["seat_id"])))
        return original_prepare(current_state, entry, artifact, **kwargs)

    publisher.prepare = prepare_with_seat_bytes

    def prepare(seat_id, artifact):
        seat = next(row for row in state.liquid_seats.values() if row["seat_id"] == seat_id)
        entry = next(entry for entry in entries if entry.reg.uid == int(seat_id.split("-")[1]))
        entry = dataclasses.replace(entry, batch=dataclasses.replace(
            entry.batch, batch_sha256=seat["batch_sha256"]))
        store.put(entry.batch.uri, f"batch-{entry.reg.hotkey}".encode())
        artifact = dataclasses.replace(artifact, batch_sha256=entry.batch.batch_sha256)
        pod = {name: f"opaque adapter bytes: {name}".encode() for name in artifact.files}
        files = {name: sha256_hex(value) for name, value in pod.items()}
        artifact = dataclasses.replace(artifact, files=files, lora_hash=manifest_digest(files),
                                       sizes={name: len(value) for name, value in pod.items()})
        pods[seat_id] = pod
        # The test folder's fold is a pure function of the stacked head ID.
        from sn120_v2.headlog import apply_lora, lora_ref
        stacked = apply_lora(state.head, artifact, lora_ref(seat_id, entry, artifact), 200)
        merged = manifest_digest({"model": sha256_hex(f"folded:{stacked.version_id}".encode())})
        return artifact, entry, merged, publisher.prepare(state, entry, artifact, seat_id=seat_id,
                                                         merged_weights_sha256=merged, at=200)

    return publisher, prepare


def bootstrap(tmp_path, build, registrations=3):
    path = tmp_path / JOURNAL_FILE
    journal = Journal(path, "test", 100)
    head = build.head()
    base_files = {"model": "a" * 64}
    master_files = {"master": "b" * 64}
    head = type(head).make(parent_version_id=None, base_hash=manifest_digest(base_files),
                           base_fp32_master_digest=manifest_digest(master_files), loras=(),
                           round_id="genesis", applied_at=1000)
    manifest = HeadManifest(head, base_files, master_files, {})
    journal.append(GENESIS, {"genesis": dataclasses.replace(build.genesis_spec(), base_hash=head.base_hash,
                           base_fp32_master_digest=head.base_fp32_master_digest).to_dict(), "manifest": manifest.to_dict()}, 100)
    params = build.params(batch_cap=6, max_infra_attempts=3, null_prune_from_round="r000001")
    journal.append(PARAMS_SET, {"params": params.to_dict()}, 100)
    regs = [build.reg(uid, uid) for uid in range(1, registrations + 1)]
    journal.append(REGISTRATIONS_SYNCED, {"removed": [], "rehotkeyed": [], "added": [reg.to_dict() for reg in regs]}, 101)
    state = load(path)
    for reg in regs:
        entry = build.entry(0, uid=reg.uid)
        state.queue[reg.key] = dataclasses.replace(entry, reg=reg)
    # Admission supplies production Entry objects to open_seat.
    return path, journal, state


def open_control(tmp_path, build, registrations=3):
    path, journal, state = bootstrap(tmp_path, build, registrations)
    counter = iter(range(1000))
    control = NetworkCoordinator(journal, random_bytes=lambda n: bytes([next(counter) % 256]) * n)
    # Open records freeze each production QueueEntry's already-admitted batch.
    for entry in sorted(state.queue.values(), key=lambda e: e.reg.uid):
        control.open_seat(entry, block_hash="a" * 64)
    return path, control


def test_gate_crown_confirmation_head_requeue_pool_salt_and_restart(tmp_path, build):
    path, control = open_control(tmp_path, build)
    seat_id = next(iter(control.state.liquid_seats))
    entries = [dataclasses.replace(build.entry(0, uid=seat["uid"]), batch=dataclasses.replace(
        build.entry(0, uid=seat["uid"]).batch, batch_sha256=seat["batch_sha256"]))
        for seat in control.state.liquid_seats.values()]
    publisher, prepare = offline_artifacts(control.state, build, entries)
    control.artifacts = publisher
    artifact = build.artifact(control.state.head, entries[0], control.state.params)
    artifact, entry, merged, prepared = prepare(seat_id, artifact)
    lease = control.lease_next("pod-a:0")
    assert lease["task_start"] == 0 and lease["task_stop"] == 2000
    assert control.settle_gate(seat_id, lease_id=lease["lease_id"], outcome="candidate", n=2000,
                               z=1.6, se=0.1, lora_hash=artifact.lora_hash, merged_weights_sha256=merged)
    # Candidate leases take priority and confirmation must use another node.
    with pytest.raises(ConfigError, match="different node"):
        control.lease_next("pod-a:1", prepared=prepared)
    assert control.state.liquid_confirmation is None
    record = control.journal.records[-1]
    from sn120_v2.journal import JournalRecord
    from sn120_v2.state import CONFIRMATION_OPENED
    same_node = {"confirmation_id": "c-" + seat_id, "seat_id": seat_id,
                 "worker_id": "pod-a:1", "different_node_required": False,
                 "expected_duration_s": 3600.0, "prepared_digest": prepared.digest()}
    with pytest.raises(JournalCorrupt, match="different node"):
        replay([*control.journal.records, JournalRecord(record.seq + 1, record.fence, 300, CONFIRMATION_OPENED, same_node, record.checksum)])
    confirmation = control.lease_next("pod-b:0")
    assert confirmation["role"] == "confirmation" and confirmation["task_start"] == 2000
    assert control.state.liquid_confirmation is not None
    # A second confirmation is never opened.
    assert control.lease_next("pod-c:0")["role"] == "gate"
    old_head = control.state.head
    seat = control.state.liquid_seats[seat_id]
    new_head = prepared.manifest.head
    assert control.resolve_confirmation(confirmation["confirmation_id"], passed=True, z=0.6, n=2000)
    assert control.state.kings[-1].round_id == "r000001"
    assert control.state.liquid_salts[-1]["salt"] == (bytes([0]) * 32).hex()
    assert control.state.liquid_salts[-1]["head_version_id"] == old_head.version_id
    assert all(row["head_version_id"] == new_head.version_id for row in control.state.liquid_seats.values()
               if row["status"] in ("queued", "leased"))
    assert control.state.pending_king is None
    resumed = NetworkCoordinator(Journal(path, "restart", 300), random_bytes=lambda n: b"z" * n)
    assert resumed.state.kings == control.state.kings
    assert resumed.salt() == (bytes([1]) * 32).hex()
    assert weights_dry_run(tmp_path)["kings"][-1]["round_id"] == "r000001"
    rebinding = [record for record in read_journal(path) if record.kind == "seat_requeued"]
    assert len(rebinding) == 2
    assert all(record.data["reason"] == "confirmed_new_head" for record in rebinding)
    assert all(record.data["round_seed"] != control.state.liquid_seats[seat_id]["round_seed"] for record in rebinding)
    assert control.state.liquid_pool_epochs[-1]["old_head_version_id"] == old_head.version_id


def test_confirmation_failure_keeps_head_and_kings(tmp_path, build):
    path, control = open_control(tmp_path, build)
    seat_id = next(iter(control.state.liquid_seats))
    entry = dataclasses.replace(build.entry(0, uid=1), batch=dataclasses.replace(
        build.entry(0, uid=1).batch, batch_sha256=control.state.liquid_seats[seat_id]["batch_sha256"]))
    publisher, prepare = offline_artifacts(control.state, build, [entry])
    control.artifacts = publisher
    artifact, _, merged, prepared = prepare(seat_id, build.artifact(control.state.head, entry, control.state.params))
    lease = control.lease_next("pod-a:0")
    control.settle_gate(seat_id, lease_id=lease["lease_id"], outcome="candidate", n=2000,
                        z=1.7, se=0.1, lora_hash=artifact.lora_hash, merged_weights_sha256=merged)
    confirmation = control.lease_next("pod-b:0")
    old, kings = control.state.head, list(control.state.kings)
    assert control.resolve_confirmation(confirmation["confirmation_id"], passed=False, z=0.2, n=2000)
    assert control.state.head == old and control.state.kings == kings
    assert control.state.liquid_seats[seat_id]["status"] == "loss"
    assert not control.state.liquid_salts


def test_lease_expiry_and_stale_results_are_fenced(tmp_path, build, monkeypatch):
    path, control = open_control(tmp_path, build)
    lease = control.lease_next("pod-a:0", expected_duration_s=10)
    monkeypatch.setattr("sn120_v2.liquid.net.time.time", lambda: lease["leased_at"] + 11)
    assert control.requeue_expired(lease["leased_at"] + 11) == [lease["seat_id"]]
    assert not control.settle_gate(lease["seat_id"], lease_id=lease["lease_id"], outcome="loss", n=2000)
    resumed = NetworkCoordinator(Journal(path, "restart", 300), random_bytes=lambda n: b"z" * n)
    assert resumed.state.liquid_seats[lease["seat_id"]]["status"] == "queued"


def test_many_non_crown_seats_preserve_payees_and_null_history(tmp_path, build):
    # Model inherited, already-closed production journal history. The writer
    # reads these exact canonical records before and after liquid losses.
    path, journal, state = bootstrap(tmp_path, build, registrations=0)
    from sn120_v2.state import ROUND_CLOSED, ROUND_OPENED, RoundRecord
    inherited_nulls = tuple(f"r{number:06d}" for number in range(1, 281))
    for number in range(1, 281):
        round_id = f"r{number:06d}"
        record = RoundRecord(round_id, state.head.version_id, state.params.params_hash,
                             state.params.recipe.recipe_id, "a" * 64, "snapshot", 0, number, ())
        journal.append(ROUND_OPENED, {"round": record.to_dict()}, number)
        journal.append(ROUND_CLOSED, {"round_id": round_id, "outcome": "null",
            "served": [], "front": [], "attempted": [], "held": [], "released": []}, number)
    state = load(path)
    assert state.null_rounds == list(inherited_nulls)
    # A real liquid crown gives the inherited payee a canonical r000281 row.
    control = NetworkCoordinator(journal, random_bytes=lambda n: b"\x5a" * n)
    from sn120_v2.types import Entry
    entries = [Entry(0, reg, build.batch(reg)) for reg in (
        build.reg(685, 685), *(build.reg(uid, uid) for uid in range(1, 7)))]
    journal.append(REGISTRATIONS_SYNCED, {"removed": [], "rehotkeyed": [],
        "added": [entry.reg.to_dict() for entry in entries]}, 280)
    # Crown UID 685 before opening the ordinary non-crown seats.
    entry = entries[0]
    seat_id = control.open_seat(entry, block_hash="a" * 64)
    publisher, prepare = offline_artifacts(control.state, build, [entry])
    control.artifacts = publisher
    artifact = build.artifact(control.state.head, entry, control.state.params)
    artifact, entry, merged, prepared = prepare(seat_id, artifact)
    lease = control.lease_next("trainer:0")
    assert lease["seat_id"] == seat_id and lease["role"] == "gate"
    control.settle_gate(seat_id, lease_id=lease["lease_id"], outcome="candidate", n=2000,
                        z=1.7, se=0.1, lora_hash=artifact.lora_hash, merged_weights_sha256=merged)
    control.lease_next("confirmer:0")
    control.resolve_confirmation("c-" + seat_id, passed=True, z=0.6, n=2000)
    assert control.state.kings[-1].uid == 685 and control.state.kings[-1].round_id == "r000281"
    chain = FakeChain({0: state.genesis.validator_hotkey, 685: "hk685"}, state.genesis.validator_hotkey, block=2000)
    from sn120_v2.types import ChainSnapshot
    snapshot = ChainSnapshot(120, chain.block, chain.now,
        tuple(build.reg(uid, uid) for uid in (0, 685)))
    reader = type("OfflineReader", (), {"snapshot": lambda self: snapshot})()
    from sn120_v2.weights_writer import dry_run as production_writer_dry_run, read_view
    first = production_writer_dry_run(lambda: read_view(tmp_path), chain, reader, control.state.params)
    assert first["paid_kings"] == [685] and first["weights"] == {685: 1.0}
    assert read_view(tmp_path).null_rounds == inherited_nulls
    inherited_round_seq = control.state.round_seq
    for number, entry in enumerate(entries[1:], 1):
        control.open_seat(entry, block_hash="b" * 64)
        lease = control.lease_next(f"pod-{number}:0")
        seat_id = lease["seat_id"]
        control.settle_gate(seat_id, lease_id=lease["lease_id"], outcome="loss", n=2000, z=-1)
    assert control.state.null_rounds == list(inherited_nulls)
    assert control.state.round_seq == inherited_round_seq
    assert not any(record.kind == "accounting_round_closed" for record in control.journal.records)
    after = production_writer_dry_run(lambda: read_view(tmp_path), chain, reader, control.state.params)
    assert after["paid_kings"] == first["paid_kings"] == [685]
    assert after["weights"] == first["weights"] == {685: 1.0}
    assert read_view(tmp_path).null_rounds == inherited_nulls
    assert after["pruned_by_null"] == first["pruned_by_null"]
    assert chain.submissions == 0
    replayed = load(path)
    assert replayed.null_rounds == list(inherited_nulls)
    assert replayed.kings == control.state.kings
    assert weights_dry_run(tmp_path)["null_rounds"] == list(inherited_nulls)


def test_cutover_check_requires_closed_round_and_pending_crown(tmp_path, build):
    path, control = open_control(tmp_path, build)
    with pytest.raises(ConfigError, match="at least one production king"):
        cutover_check(load(path))
    state = load(path)
    state.kings.append(King(1, "hk1", "r000000", state.head.version_id, 1, 2.0))
    report = cutover_check(state)


def test_coordinator_lock_refuses_second_process(tmp_path):
    with CoordinatorLock(tmp_path):
        with pytest.raises(FencedError):
            with CoordinatorLock(tmp_path):
                pass
    with CoordinatorLock(tmp_path):
        pass


def _hold_lock(path, ready):
    with CoordinatorLock(Path(path)):
        ready.set()
        import time
        time.sleep(10)


def test_coordinator_lock_refuses_separate_process(tmp_path):
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    child = context.Process(target=_hold_lock, args=(str(tmp_path), ready))
    child.start()
    try:
        assert ready.wait(5)
        with pytest.raises(FencedError):
            with CoordinatorLock(tmp_path):
                pass
    finally:
        child.terminate()
        child.join(5)


def _candidate(tmp_path, build):
    path, control = open_control(tmp_path, build)
    seat_id = next(iter(control.state.liquid_seats))
    entry = build.entry(0, uid=1)
    publisher, prepare = offline_artifacts(control.state, build, [entry])
    control.artifacts = publisher
    artifact, _, merged, prepared = prepare(seat_id, build.artifact(control.state.head, entry, control.state.params))
    lease = control.lease_next("pod-a:0")
    control.settle_gate(seat_id, lease_id=lease["lease_id"], outcome="candidate", n=2000,
                        z=1.7, se=0.1, lora_hash=artifact.lora_hash, merged_weights_sha256=merged)
    return path, control, prepared


def test_confirmation_expiry_requeues_without_loss_or_payment(tmp_path, build):
    path, control, prepared = _candidate(tmp_path, build)
    lease = control.lease_next("pod-b:0", expected_duration_s=10)
    before = list(control.state.null_rounds)
    assert control.requeue_expired(lease["opened_at"] + 11) == [prepared.seat_id]
    assert control.state.liquid_confirmation is None
    assert control.state.liquid_seats[prepared.seat_id]["status"] == "candidate"
    assert control.state.null_rounds == before
    assert control.lease_next("pod-c:0")["role"] == "confirmation"
    assert control.resolve_confirmation("c-" + prepared.seat_id, passed=True, z=0.6, n=2000)


def test_publication_crash_recovers_intent_and_commits_exact_head(tmp_path, build, monkeypatch):
    path, control, prepared = _candidate(tmp_path, build)
    control.lease_next("pod-b:0")
    original = control._append

    def stop_at_commit(kind, data):
        if kind == "confirmation_resolved":
            raise RuntimeError("simulated crash after publication")
        return original(kind, data)

    monkeypatch.setattr(control, "_append", stop_at_commit)
    with pytest.raises(RuntimeError, match="simulated crash"):
        control.resolve_confirmation("c-" + prepared.seat_id, passed=True, z=0.6, n=2000)
    monkeypatch.undo()
    old = control.state.head
    resumed = NetworkCoordinator(Journal(path, "restart", 300), random_bytes=lambda n: b"n" * n,
                                 artifacts=control.artifacts)
    assert resumed.state.head == prepared.manifest.head
    assert resumed.state.kings[-1].round_id == "r000001"
    assert resumed.state.liquid_confirmations[-1]["reason"] == "publication_recovery"
    assert not (tmp_path / "liquid-publication.json").exists()
    assert control.artifacts.load(prepared.seat_id) is None


def test_publication_without_durable_result_never_commits(tmp_path, build):
    path, control, prepared = _candidate(tmp_path, build)
    control.lease_next("pod-b:0")
    control.artifacts.resolve(prepared, passed=True)
    with pytest.raises(ConfigError, match="result intent"):
        NetworkCoordinator(Journal(path, "restart", 300), random_bytes=lambda n: b"n" * n,
                           artifacts=control.artifacts)


@pytest.mark.parametrize("stop_kind", ["head_applied", "salt_revealed", "seat_requeued"])
def test_recovery_resumes_each_partially_committed_crown_step(tmp_path, build, monkeypatch, stop_kind):
    path, control, prepared = _candidate(tmp_path, build)
    control.lease_next("pod-b:0")
    original = control._append

    def stop_after(kind, data):
        record = original(kind, data)
        if kind == stop_kind:
            raise RuntimeError(f"simulated crash after {kind}")
        return record

    monkeypatch.setattr(control, "_append", stop_after)
    with pytest.raises(RuntimeError, match="simulated crash"):
        control.resolve_confirmation("c-" + prepared.seat_id, passed=True, z=0.6, n=2000)
    # The durable coordinator-only records suffice with no local salt cache.
    control._salt_path.unlink()
    control._next_salt_path.unlink(missing_ok=True)
    control._intent_path.unlink()
    resumed = NetworkCoordinator(Journal(path, "restart", 300), random_bytes=lambda n: b"r" * n,
                                 artifacts=control.artifacts)
    assert resumed.state.head == prepared.manifest.head
    assert resumed.state.kings[-1].round_id == "r000001"
    assert len([row for row in resumed.state.liquid_confirmations
                if row["confirmation_id"] == "c-" + prepared.seat_id]) == 1
    assert len(resumed.state.liquid_salts) == 1
    assert not control._intent_path.exists()
    assert not control._next_salt_path.exists()
    # Replaying all records and the old public head cannot double-crown.
    again = NetworkCoordinator(Journal(path, "second-restart", 301), random_bytes=lambda n: b"r" * n,
                               artifacts=control.artifacts)
    assert again.state.kings == resumed.state.kings


def test_publication_intent_is_finished_not_expired(tmp_path, build, monkeypatch):
    path, control, prepared = _candidate(tmp_path, build)
    lease = control.lease_next("pod-b:0", expected_duration_s=10)
    original = control._append

    def stop(kind, data):
        if kind == "confirmation_resolved":
            raise RuntimeError("fixed pass, journal offline")
        return original(kind, data)

    monkeypatch.setattr(control, "_append", stop)
    with pytest.raises(RuntimeError):
        control.resolve_confirmation("c-" + prepared.seat_id, passed=True, z=0.6, n=2000)
    monkeypatch.undo()
    assert control.requeue_expired(lease["opened_at"] + 11) == []
    assert control.state.head == prepared.manifest.head
    assert control.state.liquid_confirmation is None


def test_full_writer_dry_run_uses_injected_chain_without_submission(tmp_path, build):
    from sn120_v2.chain import FakeChain, Reader
    path, control, prepared = _candidate(tmp_path, build)
    control.lease_next("pod-b:0")
    control.resolve_confirmation("c-" + prepared.seat_id, passed=True, z=0.6, n=2000)
    view = weights_dry_run(tmp_path)
    uid = prepared.stacked_manifest.head.loras[-1].miner_uid
    hotkey = prepared.stacked_manifest.head.loras[-1].miner_hotkey
    chain = FakeChain({0: view["validator_hotkey"], uid: hotkey}, view["validator_hotkey"])
    report = weights_dry_run(tmp_path, client=chain, reader=Reader(chain, 120))
    assert report["status"] == "would set" and report["weights"] == {uid: 1.0}
    assert report["paid_kings"] == [uid] and report["pruned_by_null"] == 0
    assert chain.submissions == 0
    with pytest.raises(ConfigError, match="both"):
        weights_dry_run(tmp_path, client=chain)


def test_liquid_train_seed_binds_head_salt_and_batch(build):
    seed = train_seed(build.head().version_id, "00" * 32, "a" * 64)
    assert seed != train_seed(build.head().version_id, "01" * 32, "a" * 64)
    assert seed != train_seed(build.head().version_id, "00" * 32, "b" * 64)
