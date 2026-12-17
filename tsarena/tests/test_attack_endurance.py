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


@pytest.mark.soak
def test_attack_endurance_long_150_epochs_true_steady_state_plateau(tmp_path: Path) -> None:
    """150-epoch endurance-long soak: proves steady-state plateau at epochs 50 / 100 / 150 after all caps are hit."""
    mem_at_epoch: dict[int, tuple[float, float]] = {}

    def _on_snap(epoch_id: int, _snap: dict) -> None:
        if epoch_id in (50, 100, 150):
            cur, peak = tracemalloc.get_traced_memory()
            mem_at_epoch[epoch_id] = (round(cur / 1024.0, 1), round(peak / 1024.0, 1))

    tracemalloc.start()
    try:
        rep = run_soak(
            epochs=150,
            seed=29,
            chaos="heavy",
            profile="endurance-long",
            out_dir=tmp_path / "endurance-150",
            on_epoch_snapshot=_on_snap,
        )
    finally:
        tracemalloc.stop()

    assert rep["epochs_completed"] == 150
    assert rep["unhandled_exceptions"] == 0
    assert rep["false_disqualifications"] == 0
    assert rep["leaked_containers"] == 0
    assert rep["total_faults_unaccounted"] == 0
    assert rep["crown_accuracy"] >= 0.96

    s50 = rep["state_snapshots"]["epoch_50"]
    s100 = rep["state_snapshots"]["epoch_100"]
    s150 = rep["state_snapshots"]["epoch_150"]

    # Every capped container MUST be strictly flat at epochs 50 == 100 == 150!
    for key in (
        "queue_records",
        "queue_seen_reg",
        "queue_seen_sha",
        "generator_retired",
        "judge_audit_in_memory",
        "faults_in_flight",
        "fleet_active_handles",
    ):
        assert s50[key] == s100[key] == s150[key], (
            f"{key} did not plateau: ep50={s50[key]} ep100={s100[key]} ep150={s150[key]}"
        )

    assert s150["faults_in_flight"] == 0
    assert s150["fleet_active_handles"] == 0
    assert s150["checkpoint_files"] <= 12  # pruned to last 5 epochs (<= 10 files)
    assert s150["fleet_catalog_images"] <= 20
    assert s150["generator_pool_total"] <= 200
    # Ledger history is O(epochs) by design (1 CrownRecord/epoch)
    assert s50["ledger_history"] == 50
    assert s100["ledger_history"] == 100
    assert s150["ledger_history"] == 150

    # Tracemalloc current memory plateau: delta from epoch 100 -> 150 must be tiny (< 1024 KiB)
    cur50, peak50 = mem_at_epoch[50]
    cur100, peak100 = mem_at_epoch[100]
    cur150, peak150 = mem_at_epoch[150]
    assert (cur150 - cur100) < 1024.0, f"memory did not plateau: ep50={cur50} ep100={cur100} ep150={cur150} KiB"
    assert peak150 < 32 * 1024.0, f"excessive peak memory: {peak150} KiB"
