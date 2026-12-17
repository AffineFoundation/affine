"""Attack Suite 4: 50-epoch endurance soak under heavy chaos with churn, memory plateau, and determinism."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import pytest

from tsarena.mock_subnet import run_soak


@pytest.mark.soak
def test_attack_endurance_50_epochs_heavy_chaos_memory_plateau_and_determinism(tmp_path: Path) -> None:
    out_a = tmp_path / "endurance-a"
    out_b = tmp_path / "endurance-b"

    tracemalloc.start()
    try:
        rep_a = run_soak(
            epochs=50,
            seed=13,
            chaos="heavy",
            profile="endurance",
            out_dir=out_a,
        )
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert rep_a["epochs_completed"] == 50
    assert rep_a["unhandled_exceptions"] == 0
    assert rep_a["false_disqualifications"] == 0
    assert rep_a["leaked_containers"] == 0
    assert rep_a["total_faults_unaccounted"] == 0
    assert rep_a["checkpoint_resumes"] > 0
    assert rep_a["crown_accuracy"] >= 0.96

    # 1:1 fault accounting exact
    fa = rep_a["fault_accounting"]
    t = fa["totals"]
    assert t["injected"] == t["recovered"] + t["absorbed_infra_error"] + t["rejected_at_validation"] + t["trimmed"]
    for sid in fa["trimmed_by_seat"]:
        assert "stalling" in sid

    # 5-epoch king hold window stays bounded at 5 from epoch 5 through epoch 50
    for ep in rep_a["epoch_summaries"][4:]:
        assert ep["active_hold_count"] == 5

    # Bounded state growth plateau between epoch 10 and epoch 50
    s10 = rep_a["state_snapshots"]["epoch_10"]
    s50 = rep_a["state_snapshots"]["epoch_50"]
    assert s50["faults_in_flight"] == 0
    assert s50["fleet_active_handles"] == 0
    assert s50["queue_records"] <= 500
    assert s50["generator_retired"] <= 500
    assert s50["judge_audit_in_memory"] <= 2000
    # Sticky routes reset each epoch, so epoch 50 <= epoch 10 + small margin
    assert s50["cluster_sticky_routes"] <= s10["cluster_sticky_routes"] + 40
    # Tracemalloc peak stays well below 64 MiB for 50 epochs
    assert peak_bytes < 64 * 1024 * 1024, f"excessive peak memory: {peak_bytes / (1024*1024):.1f} MiB"

    # Byte-identical determinism across 2 independent runs of the same seed
    run_soak(
        epochs=50,
        seed=13,
        chaos="heavy",
        profile="endurance",
        out_dir=out_b,
    )
    assert (out_a / "report.json").read_bytes() == (out_b / "report.json").read_bytes()
