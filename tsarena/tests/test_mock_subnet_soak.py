"""End-to-end multi-epoch soak tests: clean, heavy, extreme, king continuity, 1:1 fault accounting, determinism."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tsarena.mock_subnet import run_soak


def _assert_fault_accounting_exact(report: dict[str, Any]) -> None:
    fa = report["fault_accounting"]
    totals = fa["totals"]
    assert totals["unaccounted"] == 0
    assert report["total_faults_unaccounted"] == 0
    assert totals["injected"] == (
        totals["recovered"]
        + totals["absorbed_infra_error"]
        + totals["rejected_at_validation"]
        + totals["trimmed"]
    )
    for ftype, bucket in fa["by_type"].items():
        assert bucket["unaccounted"] == 0, f"unaccounted faults for {ftype}: {bucket}"
        assert bucket["injected"] == (
            bucket["recovered"]
            + bucket["absorbed_infra_error"]
            + bucket["rejected_at_validation"]
            + bucket["trimmed"]
        ), f"1:1 mismatch for {ftype}: {bucket}"
    # Every trimmed fault outcome must belong exclusively to a deliberately stalling seat
    for sid, count in fa.get("trimmed_by_seat", {}).items():
        assert "stalling" in sid, f"non-stalling seat {sid!r} had {count} trimmed faults!"
    for ep in report["epoch_summaries"]:
        for sid in ep["trimmed_seats"]:
            assert "stalling" in sid, f"non-stalling seat {sid!r} was trimmed in epoch {ep['epoch_id']}!"


def test_soak_clean_six_epochs_king_continuity_and_five_epoch_hold(tmp_path: Path) -> None:
    report = run_soak(epochs=6, seed=1, chaos="off", out_dir=tmp_path / "clean")
    assert report["epochs_completed"] == 6
    assert report["families_count"] == 14
    assert report["unhandled_exceptions"] == 0
    assert report["false_disqualifications"] == 0
    assert report["leaked_containers"] == 0
    assert report["crown_accuracy"] == 1.0
    _assert_fault_accounting_exact(report)

    # Every one of the 14 built-in families exercised
    for fam in (
        "swe", "terminal", "primerl", "web_browse",
        "math", "code", "ifeval", "long_context_qa", "sql_data",
        "llm_judge", "translation", "safety",
        "structured_output", "tool_use",
    ):
        assert report["per_family"][fam]["rolled_out"] > 0
        assert report["per_family"][fam]["graded"] > 0
    assert report["per_family"]["llm_judge"]["judged"] > 0
    assert report["per_family"]["translation"]["judged"] > 0
    assert report["per_family"]["safety"]["judged"] > 0

    # Verify 5-epoch emission hold sliding window & exact expiry at epoch+5:
    # Epoch 1..5 grow 1,2,3,4,5 active holds; Epoch 6 stays at 5 (epoch 1 expires at epoch 6!)
    holds = [ep["active_hold_count"] for ep in report["epoch_summaries"]]
    assert holds == [1, 2, 3, 4, 5, 5]

    # Persistent hotkeys re-enter across epochs (hk-miner-01 crowned on epoch 1 and epoch 4)
    crowned_hks = [ep["crowned_hotkey"] for ep in report["epoch_summaries"]]
    assert crowned_hks[0] == crowned_hks[3]
    # Overlapping hold weight for hk-miner-01 at epoch 4 (holds from epoch 1 and epoch 4 -> 2/4 = 0.5)
    assert pytest.approx(report["epoch_summaries"][3]["emission_weights"][crowned_hks[0]], abs=1e-6) == 0.5
    # At epoch 6, epoch 1 expired -> hk-miner-01 only holds epoch 4 -> 1/5 = 0.2
    assert pytest.approx(report["epoch_summaries"][5]["emission_weights"][crowned_hks[0]], abs=1e-6) == 0.2

    # Ledger history records hold_until_epoch == epoch_id + 4 (expires at epoch_id + 5)
    for rec in report["ledger_state"]["history"]:
        assert rec["hold_until_epoch"] == rec["epoch_id"] + 4


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_soak_heavy_chaos_five_seeds_exact_fault_accounting(tmp_path: Path, seed: int) -> None:
    report = run_soak(epochs=5, seed=seed, chaos="heavy", out_dir=tmp_path / f"heavy-{seed}")
    assert report["epochs_completed"] == 5
    assert report["unhandled_exceptions"] == 0
    assert report["false_disqualifications"] == 0
    assert report["leaked_containers"] == 0
    assert report["crown_accuracy"] == 1.0
    _assert_fault_accounting_exact(report)

    fa_by_type = report["fault_accounting"]["by_type"]
    # Guaranteed >= 1 per epoch for corrupted_lora and duplicate_hotkey in heavy chaos
    assert fa_by_type["corrupted_lora"]["injected"] >= 5
    assert fa_by_type["corrupted_lora"]["rejected_at_validation"] == fa_by_type["corrupted_lora"]["injected"]
    assert fa_by_type["duplicate_hotkey"]["injected"] >= 5
    assert fa_by_type["duplicate_hotkey"]["rejected_at_validation"] == fa_by_type["duplicate_hotkey"]["injected"]
    assert report["queue_stats"]["rejected_corrupted"] >= 5
    assert report["queue_stats"]["rejected_duplicates"] >= 5


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_soak_extreme_chaos_infra_error_absorption(tmp_path: Path, seed: int) -> None:
    report = run_soak(epochs=5, seed=seed, chaos="extreme", out_dir=tmp_path / f"extreme-{seed}")
    assert report["epochs_completed"] == 5
    assert report["unhandled_exceptions"] == 0
    assert report["false_disqualifications"] == 0
    assert report["leaked_containers"] == 0
    assert report["crown_accuracy"] == 1.0
    _assert_fault_accounting_exact(report)

    # Extreme chaos MUST actually exhaust some retries and absorb them as infra_error
    total_infra_errors = sum(v["infra_errors"] for v in report["per_family"].values())
    assert total_infra_errors > 0
    assert report["fault_accounting"]["totals"]["absorbed_infra_error"] > 0
    # Dropped tasks excluded from common set for all seats
    assert sum(ep["dropped_tasks_total"] for ep in report["epoch_summaries"]) > 0


@pytest.mark.parametrize("chaos", ["off", "heavy", "extreme"])
def test_soak_same_seed_byte_identical_report(tmp_path: Path, chaos: str) -> None:
    out_a = tmp_path / f"det-{chaos}-a"
    out_b = tmp_path / f"det-{chaos}-b"
    run_soak(epochs=4, seed=42, chaos=chaos, out_dir=out_a)
    run_soak(epochs=4, seed=42, chaos=chaos, out_dir=out_b)

    assert (out_a / "report.json").read_bytes() == (out_b / "report.json").read_bytes()
