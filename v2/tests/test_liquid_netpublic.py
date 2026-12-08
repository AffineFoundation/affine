"""Offline whitelist and crowned-only publication tests for liquid seats."""
from __future__ import annotations

import dataclasses
import json

import pytest

from sn120_v2 import layout
from sn120_v2.canonical import canonical_json, manifest_digest, sha256_hex
from sn120_v2.errors import ConfigError, VerifyError
from sn120_v2.headlog import apply_lora, fold_head, lora_ref
from sn120_v2.journal import Journal
from sn120_v2.liquid.netpublic import (
    SEAT_FIELDS, extend_snapshot, mining_json, public_snapshot, round_report,
    round_view, seat_records, seat_view, winner_batch,
)
from sn120_v2.liquid.netpublic import _revealed
from sn120_v2.publisher import check_pair, mining_document, render
from sn120_v2.state import GENESIS, PARAMS_SET, load
from sn120_v2.store import LocalStore
from sn120_v2.types import HeadManifest, King


def bootstrap(tmp_path, build):
    journal = Journal(tmp_path / "journal.jsonl", "test", 100)
    base_files = {"model": "a" * 64}
    master_files = {"master": "b" * 64}
    head = type(build.head()).make(
        parent_version_id=None, base_hash=manifest_digest(base_files),
        base_fp32_master_digest=manifest_digest(master_files), loras=(),
        round_id="genesis", applied_at=1000,
    )
    manifest = HeadManifest(head, base_files, master_files, {})
    journal.append(GENESIS, {"genesis": dataclasses.replace(
        build.genesis_spec(), base_hash=head.base_hash,
        base_fp32_master_digest=head.base_fp32_master_digest,
    ).to_dict(), "manifest": manifest.to_dict()}, 100)
    params = build.params()
    journal.append(PARAMS_SET, {"params": params.to_dict()}, 100)
    return load(tmp_path / "journal.jsonl"), params


def seat(state, seat_id="s00000001-7-107", *, outcome="loss", head=None):
    parent = head or state.head.version_id
    row = {
        "seat_id": seat_id, "head_version_id": parent, "uid": 7, "hotkey": "miner-key",
        "registration_block": 107, "batch_sha256": sha256_hex(b"crowned bytes only"),
        "block_hash": "b" * 64, "opened_at": 1000, "round_seed": sha256_hex(b"round-seed"),
        "batch_uri": layout.liquid_seat_batch(seat_id), "train_seed": "c" * 64,
        "status": outcome, "settled_at": 1100,
        "outcome": {"outcome": outcome, "n": 2000, "z": 1.75,
                    "reason": "private answer and judge rationale"},
        "worker_id": "private-pod", "lease_id": "private-lease",
    }
    state.liquid_seats[seat_id] = row
    return row


def crown(state, row, *, at=1200, new_head=None, salt="e" * 64):
    entry = type("Entry", (), {"reg": type("Registration", (), {
        "hotkey": row["hotkey"], "uid": row["uid"],
    })()})()
    artifact = type("Artifact", (), {
        "head_version_id": row["head_version_id"], "lora_hash": "a" * 64,
        "batch_sha256": row["batch_sha256"], "recipe_id": "test-recipe", "rank": 1,
    })()
    stacked = apply_lora(state.manifest.head, artifact, lora_ref(row["seat_id"], entry, artifact), at)
    fold = type("Fold", (), {
        "parent_version_id": stacked.version_id,
        "base_hash": manifest_digest({"model": "b" * 64}),
        "base_fp32_master_digest": manifest_digest({"master": "c" * 64}),
    })()
    folded = fold_head(stacked, fold, at)
    state.manifests[stacked.version_id] = type("Manifest", (), {"head": stacked})()
    state.manifests[folded.version_id] = HeadManifest(folded, {"model": "b" * 64}, {"master": "c" * 64}, {})
    state.manifest = state.manifests[folded.version_id]
    if new_head is not None:
        folded = dataclasses.replace(folded, version_id=new_head)
    row["status"] = "crowned"
    row["head_version_id"] = folded.version_id
    state.kings.append(King(row["uid"], row["hotkey"], row["seat_id"], folded.version_id, at, row["outcome"]["z"]))
    next_head = type(folded).make(
        parent_version_id=folded.version_id, base_hash="e" * 64,
        base_fp32_master_digest="f" * 64, loras=(), round_id="next-fold", applied_at=at + 1,
    )
    state.heads.append(next_head)
    return {"head_version_id": stacked.parent_version_id, "salt": salt, "revealed_at": at,
            "new_head_version_id": next_head.version_id}


def test_exact_whitelist_has_no_reason_or_private_seat_fields(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    row = seat(state)
    public = seat_view(state, row)
    assert public is not None and public["outcome"] == "loss"
    assert set(public) == {"schema", *SEAT_FIELDS}
    assert set(public["seat_id"] for public in seat_records(state)) == {row["seat_id"]}
    assert public["salt"] is None and public["round_seed"] is None
    assert public["batch_sha256"] is None and public["head_version_id"] is None
    forbidden = {"reason", "outcome_reason", "batch_uri", "train_seed", "worker_id",
                 "lease_id", "groups", "rollouts", "answers", "gold", "judge"}
    assert forbidden.isdisjoint(public)
    encoded = canonical_json(public)
    assert b"private answer" not in encoded
    assert b"private/seats" not in encoded


def test_only_crown_gets_round_seed_salt_and_batch_and_it_is_read_only_public(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    row = seat(state)
    revelation = crown(state, row)
    with pytest.raises(VerifyError, match="before its parent salt"):
        seat_view(state, row)
    state.liquid_salts.append(revelation)
    public = seat_view(state, row)
    assert public["salt"] == revelation["salt"]
    assert public["round_seed"] == row["round_seed"]
    assert public["batch_sha256"] == row["batch_sha256"]
    assert public["crowned_at"] == 1200
    assert public["head_version_id"] == row["head_version_id"]

    store = LocalStore(tmp_path / "objects")
    # The private path is never read, even if bytes exist there.
    store.put(row["batch_uri"], b"crowned bytes only")
    with pytest.raises(VerifyError, match="not public"):
        winner_batch(state, store, row["seat_id"])
    store.put(layout.winner_batch(row["seat_id"]), b"crowned bytes only")
    key, raw = winner_batch(state, store, row["seat_id"])
    assert key == layout.winner_batch(row["seat_id"]) and raw == b"crowned bytes only"


def test_no_queued_candidate_or_loser_batch_export(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    store = LocalStore(tmp_path / "objects")
    for index, status in enumerate(("queued", "leased", "candidate", "confirming")):
        row = seat(state, f"s{index:08d}-7-107", outcome=status)
        assert seat_view(state, row) is None
        assert round_view(state, row["seat_id"]) is None
        assert round_report(state, row["seat_id"]) is None
        assert winner_batch(state, store, row["seat_id"]) is None
    loss = seat(state, "s00000009-7-107", outcome="loss")
    with pytest.raises(VerifyError, match="only a crowned"):
        winner_batch(state, store, loss["seat_id"])
    assert seat_records(state) == [seat_view(state, loss)]


def test_tampered_public_batch_and_forged_king_are_refused(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    row = seat(state)
    state.liquid_salts.append(crown(state, row))
    store = LocalStore(tmp_path / "objects")
    store.put(layout.winner_batch(row["seat_id"]), b"wrong bytes")
    with pytest.raises(VerifyError, match="does not match its sha256"):
        winner_batch(state, store, row["seat_id"])
    state.kings[0] = dataclasses.replace(state.kings[0], uid=99)
    with pytest.raises(VerifyError, match="canonical king"):
        seat_view(state, row)
    with pytest.raises(VerifyError, match="canonical king"):
        winner_batch(state, store, row["seat_id"])


def test_unrevealed_or_active_salt_cannot_be_exported(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    active = seat(state, "s00000010-7-107", outcome="loss")
    current = state.head
    state.liquid_salts.append({"head_version_id": current.version_id, "salt": "f" * 64,
                               "revealed_at": 1100, "new_head_version_id": "d" * 64})
    with pytest.raises(VerifyError, match="active liquid salt"):
        _revealed(state, current.version_id)


def test_round_report_is_metadata_only_and_uses_seat_as_round_lineage(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    row = seat(state)
    parent = row["head_version_id"]
    state.liquid_salts.append(crown(state, row))
    report = round_view(state, row["seat_id"])
    assert report["round_id"] == row["seat_id"]
    assert report["head_version_id"] == parent
    assert report["new_head_version_id"] == row["head_version_id"]
    assert report["outcome"] == "applied" and report["seats"] == 1
    assert report["entries"][0]["uid"] == 7 and report["entries"][0]["z"] == 1.75
    assert set(report).isdisjoint({"draw", "null_outcomes", "winner_outcomes", "entry_outcomes",
                                   "parent_outcomes", "train", "note", "reason"})
    assert json.loads(round_report(state, row["seat_id"])) == report


def test_production_snapshot_and_mining_helpers_are_reused(tmp_path, build, monkeypatch):
    state, params = bootstrap(tmp_path, build)
    row = seat(state)
    state.liquid_salts.append(crown(state, row))
    base = public_snapshot(state, params, 1300)
    assert base["liquid_seats"] == seat_records(state)
    assert base["history"] == [] and base["round"] is None
    with pytest.raises(ConfigError, match="already has"):
        extend_snapshot(base, state)
    document = mining_document({key: value for key, value in base.items()})
    assert document["liquid_seats"] == seat_records(state)
    assert json.loads(mining_json(base)) == document
    mining, llms = render(base, "https://public.invalid")
    assert json.loads(mining)["liquid_seats"] == seat_records(state)
    assert check_pair(mining, llms) == []


def test_real_journal_crown_reconstructs_parent_and_gate_timestamps(tmp_path, build):
    from test_liquid_net import offline_artifacts, open_control

    path, control = open_control(tmp_path, build, registrations=1)
    seat_id = next(iter(control.state.liquid_seats))
    entry = dataclasses.replace(build.entry(0, uid=1), batch=dataclasses.replace(
        build.entry(0, uid=1).batch,
        batch_sha256=control.state.liquid_seats[seat_id]["batch_sha256"]))
    publisher, prepare = offline_artifacts(control.state, build, [entry])
    control.artifacts = publisher
    artifact, _, merged, prepared = prepare(
        seat_id, build.artifact(control.state.head, entry, control.state.params))
    lease = control.lease_next("pod-a:0")
    assert control.settle_gate(
        seat_id, lease_id=lease["lease_id"], outcome="candidate", n=2000,
        z=1.7, se=0.1, lora_hash=artifact.lora_hash, merged_weights_sha256=merged)
    confirmation = control.lease_next("pod-b:0")
    parent = control.state.head.version_id
    assert control.resolve_confirmation(
        confirmation["confirmation_id"], passed=True, z=0.6, n=2000, gate_z=1.7)
    row = seat_view(control.state, control.state.liquid_seats[seat_id])
    assert row["parent_head_version_id"] == parent
    assert row["head_version_id"] == prepared.manifest.head.version_id
    assert row["n"] == 2000 and row["z"] == 1.7
    assert row["settled_at"] == lease["leased_at"]
    assert row["crowned_at"] == control.state.kings[0].applied_at
    assert row["salt"] == control.state.liquid_salts[0]["salt"]


def test_history_limit_and_input_validation(tmp_path, build):
    state, _ = bootstrap(tmp_path, build)
    seat(state, "s00000020-7-107")
    later = seat(state, "s00000021-8-108")
    later["uid"] = 8
    later["registration_block"] = 108
    later["settled_at"] = 1101
    assert len(seat_records(state)) == 2
    assert [row["seat_id"] for row in seat_records(state, limit=1)] == [later["seat_id"]]
    assert seat_records(state, limit=0) == []
    with pytest.raises(ConfigError):
        seat_records(state, limit=-1)
    assert round_view(state, "not-a-seat") is None
