"""Tests for synthetic LoRA generation, MockChainQueue rules, and 5-epoch KingLedger."""

from __future__ import annotations

import random

import pytest

from tsarena.mock_subnet import (
    DEFAULT_BASE_MODEL,
    KingLedger,
    MockChainQueue,
    generate_synthetic_lora,
    make_profile,
)


def test_synthetic_lora_determinism_and_corrupted_rejection() -> None:
    b1 = generate_synthetic_lora(
        bundle_id="b1",
        hotkey="hk1",
        registration_id="r1",
        seed=42,
        profile=make_profile("strong_overall"),
    )
    b2 = generate_synthetic_lora(
        bundle_id="b2",
        hotkey="hk2",
        registration_id="r2",
        seed=42,
        profile=make_profile("strong_overall"),
    )
    assert b1.base_model == DEFAULT_BASE_MODEL
    assert b1.weight_blob == b2.weight_blob
    assert b1.sha256 == b2.sha256
    assert b1.validate() == (True, None)

    queue = MockChainQueue()
    for mode in ("bad_checksum", "truncated", "invalid_metadata"):
        bad = generate_synthetic_lora(
            bundle_id=f"bad-{mode}",
            hotkey=f"hk-{mode}",
            registration_id=f"reg-{mode}",
            seed=99,
            profile=make_profile("corrupted"),
            corrupt_mode=mode,
        )
        rec = queue.submit(bad)
        assert not rec.accepted
        assert rec.reason != "accepted"

    assert queue.rejected_corrupted == 3
    assert queue.pending_count() == 0


def test_mock_chain_queue_dedupe_and_one_per_registration() -> None:
    queue = MockChainQueue(min_arrivals_per_hour=2.0, max_arrivals_per_hour=6.0)
    rng = random.Random(7)
    for _ in range(10):
        iv = queue.next_arrival_interval_s(rng)
        assert 600.0 <= iv <= 1800.0

    orig = generate_synthetic_lora(
        bundle_id="orig",
        hotkey="hk-A",
        registration_id="reg-1",
        seed=10,
        profile=make_profile("strong_overall"),
    )
    r_orig = queue.submit(orig)
    assert r_orig.accepted

    # Second batch for same (hotkey, registration_id) rejected
    same_reg = generate_synthetic_lora(
        bundle_id="same-reg",
        hotkey="hk-A",
        registration_id="reg-1",
        seed=11,
        profile=make_profile("weak_baseline"),
    )
    r_same = queue.submit(same_reg)
    assert not r_same.accepted
    assert r_same.reason == "duplicate_registration_for_hotkey"
    assert queue.rejected_rate_limit == 1

    # Byte-identical duplicate under a DIFFERENT hotkey -> excluded, earliest wins!
    dup = generate_synthetic_lora(
        bundle_id="dup",
        hotkey="hk-B",
        registration_id="reg-2",
        seed=0,
        profile=make_profile("duplicate"),
        clone_blob_from=orig,
    )
    r_dup = queue.submit(dup)
    assert not r_dup.accepted
    assert r_dup.reason == "byte_identical_duplicate"
    assert r_dup.duplicate_of == "orig"
    assert queue.rejected_duplicates == 1

    snap = queue.snapshot_for_epoch(16)
    assert [b.bundle_id for b in snap] == ["orig"]


def test_king_ledger_no_crown_bar_and_five_epoch_hold() -> None:
    ledger = KingLedger(hold_epochs=5)

    # Epoch 1: crown with score 0.95
    c1 = ledger.crown(epoch_id=1, bundle_id="b1", hotkey="hk1", score=0.95)
    assert c1.hold_until_epoch == 5
    assert ledger.current_king == c1

    # Epoch 2: lower score 0.40 STILL crowns (NO crown bar!)
    c2 = ledger.crown(epoch_id=2, bundle_id="b2", hotkey="hk2", score=0.40)
    assert c2.hold_until_epoch == 6
    assert ledger.current_king == c2
    assert len(ledger.active_holds(2)) == 2
    w2 = ledger.emission_weights(2)
    assert pytest.approx(w2["hk1"], abs=1e-6) == 0.5
    assert pytest.approx(w2["hk2"], abs=1e-6) == 0.5

    # Epoch 5: c1 still holds emission (inclusive); Epoch 6: c1 expired, c2 still active
    assert len(ledger.active_holds(5)) == 2
    assert [r.bundle_id for r in ledger.active_holds(6)] == ["b2"]
    assert ledger.active_holds(7) == []
