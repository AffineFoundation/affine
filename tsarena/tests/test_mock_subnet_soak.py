"""End-to-end multi-epoch soak tests (clean, heavy chaos across 5 seeds, and byte-identical determinism)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsarena.mock_subnet import run_soak


def test_soak_clean_six_epochs_and_five_epoch_hold_ledger(tmp_path: Path) -> None:
    report = run_soak(epochs=6, seed=1, chaos="off", out_dir=tmp_path / "clean")
    assert report["epochs_completed"] == 6
    assert report["unhandled_exceptions"] == 0
    assert report["false_disqualifications"] == 0
    assert report["leaked_containers"] == 0
    assert report["crown_accuracy"] == 1.0

    # Every family exercised across all 6 epochs
    for fam in ("swe", "terminal", "primerl", "math", "code", "ifeval", "llm_judge", "structured_output", "tool_use"):
        assert report["per_family"][fam]["rolled_out"] > 0
        assert report["per_family"][fam]["graded"] > 0
    assert report["per_family"]["llm_judge"]["judged"] > 0

    # Verify 5-epoch emission hold sliding window:
    # Epoch 1..5 grow 1,2,3,4,5 active holds; Epoch 6 stays at 5 (epoch 1 expires!)
    holds = [ep["active_hold_count"] for ep in report["epoch_summaries"]]
    assert holds == [1, 2, 3, 4, 5, 5]


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_soak_heavy_chaos_five_seeds(tmp_path: Path, seed: int) -> None:
    report = run_soak(epochs=5, seed=seed, chaos="heavy", out_dir=tmp_path / f"heavy-{seed}")
    assert report["epochs_completed"] == 5
    assert report["unhandled_exceptions"] == 0
    assert report["false_disqualifications"] == 0
    assert report["leaked_containers"] == 0
    assert report["total_faults_injected"] > 0
    assert report["total_faults_recovered"] > 0
    assert report["crown_accuracy"] == 1.0


def test_soak_same_seed_byte_identical_report(tmp_path: Path) -> None:
    out_a = tmp_path / "det-a"
    out_b = tmp_path / "det-b"
    run_soak(epochs=5, seed=42, chaos="heavy", out_dir=out_a)
    run_soak(epochs=5, seed=42, chaos="heavy", out_dir=out_b)

    bytes_a = (out_a / "report.json").read_bytes()
    bytes_b = (out_b / "report.json").read_bytes()
    assert bytes_a == bytes_b
