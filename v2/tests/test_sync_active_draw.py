"""Unit tests for mostly-active eval draw with retired-easy regression sample."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from sn120_v2.sampling import draw_rank
from sn120_v2.sync.config import SyncConfig
from sn120_v2.sync.draw import LiveCatalogAdapter, SyntheticCatalog, build_round_draw


@dataclass
class _RawTask:
    problem: str
    answer: str
    env_id: str = "math_v1"
    slice: str = "math"


def _make_stub_catalog_cls(ids: list[str]):
    class StubLiveCatalog:
        def __init__(self, root=None, *, allow_retired: bool = True) -> None:
            self._ids = tuple(ids)

        @property
        def task_ids(self):
            return self._ids

        @property
        def sha256(self) -> str:
            return "stub-sha256"

        def task(self, task_id: str) -> _RawTask:
            return _RawTask(problem=f"Solve {task_id}", answer="42")

    return StubLiveCatalog


def test_live_catalog_adapter_partitions_pools_and_latest_reason_wins(tmp_path: Path):
    ids = [f"t_{i:04d}" for i in range(100)]
    # Withdraw t_0099
    (tmp_path / "withdrawn.jsonl").write_text(json.dumps({"id": "t_0099"}) + "\n", encoding="utf-8")
    # Retire:
    # - t_0000..t_0049 as 'high' (50 tasks)
    # - t_0050..t_0059 as 'displaced' (10 tasks)
    # - t_0060..t_0064 as 'low' (5 tasks)
    # - t_0000 later overwritten as 'displaced' -> latest reason wins, so 49 'high' and 11 'displaced'
    retired_rows = (
        [{"id": f"t_{i:04d}", "reason": "high"} for i in range(50)]
        + [{"id": f"t_{i:04d}", "reason": "displaced"} for i in range(50, 60)]
        + [{"id": f"t_{i:04d}", "reason": "low"} for i in range(60, 65)]
        + [{"id": "t_0000", "reason": "displaced"}]
    )
    (tmp_path / "retired.json").write_text(json.dumps(retired_rows), encoding="utf-8")

    adapter = LiveCatalogAdapter(
        reserve_dir=tmp_path,
        allow_retired=True,
        catalog_cls=_make_stub_catalog_cls(ids),
    )
    assert "t_0099" not in adapter.task_ids()
    assert len(adapter.task_ids()) == 99

    primary, easy = adapter.draw_pools()
    assert len(easy) == 49
    assert len(primary) == 50  # 34 active + 11 displaced + 5 low
    assert "t_0000" in primary
    assert "t_0001" in easy
    assert set(primary).isdisjoint(set(easy))
    assert len(primary) + len(easy) == len(adapter.task_ids())


def test_build_round_draw_mostly_active_with_regression_sample(tmp_path: Path):
    # 500 active, 100 displaced, 50 low, 500 high (total 1150)
    ids = [f"task_{i:04d}" for i in range(1150)]
    retired_rows = (
        [{"id": f"task_{i:04d}", "reason": "displaced"} for i in range(500, 600)]
        + [{"id": f"task_{i:04d}", "reason": "low"} for i in range(600, 650)]
        + [{"id": f"task_{i:04d}", "reason": "high"} for i in range(650, 1150)]
    )
    (tmp_path / "retired.json").write_text(json.dumps(retired_rows), encoding="utf-8")

    adapter = LiveCatalogAdapter(
        reserve_dir=tmp_path,
        allow_retired=True,
        catalog_cls=_make_stub_catalog_cls(ids),
    )

    draw = build_round_draw(
        round_id="sync_0020",
        head_version_id="head_v20",
        catalog=adapter,
        n_tasks=200,
        entropy="blockhash_abc",
        regression_easy_frac=0.05,
    )
    assert len(draw.task_ids) == 200
    assert len(set(draw.task_ids)) == 200
    assert draw.composition is not None
    assert draw.composition["rule"] == "mostly_active_with_easy_regression"
    assert draw.composition["n_regression_easy"] == 10
    assert draw.composition["n_primary"] == 190
    assert draw.composition["by_reason"]["high"] == 10
    assert (
        draw.composition["by_reason"]["active"]
        + draw.composition["by_reason"]["displaced"]
        + draw.composition["by_reason"]["low"]
    ) == 190

    # Deterministic and sorted by draw_rank so any prefix preserves the mix.
    ranks = [draw_rank(draw.round_seed, tid) for tid in draw.task_ids]
    assert ranks == sorted(ranks)

    draw2 = build_round_draw(
        round_id="sync_0020",
        head_version_id="head_v20",
        catalog=adapter,
        n_tasks=200,
        entropy="blockhash_abc",
        regression_easy_frac=0.05,
    )
    assert draw2.task_ids == draw.task_ids
    assert draw2.to_dict()["composition"] == draw.composition


def test_build_round_draw_zero_regression_frac_and_synthetic_fallback(tmp_path: Path):
    ids = [f"task_{i:04d}" for i in range(100)]
    retired_rows = [{"id": f"task_{i:04d}", "reason": "high"} for i in range(50, 100)]
    (tmp_path / "retired.json").write_text(json.dumps(retired_rows), encoding="utf-8")
    adapter = LiveCatalogAdapter(
        reserve_dir=tmp_path,
        allow_retired=True,
        catalog_cls=_make_stub_catalog_cls(ids),
    )
    draw = build_round_draw(
        round_id="sync_0021",
        head_version_id="head_v21",
        catalog=adapter,
        n_tasks=40,
        regression_easy_frac=0.0,
    )
    assert draw.composition is not None
    assert draw.composition["n_regression_easy"] == 0
    assert draw.composition["n_primary"] == 40

    # SyntheticCatalog has no draw_pools -> falls back cleanly to uniform_draw
    syn = SyntheticCatalog(n_tasks=100)
    draw_syn = build_round_draw(
        round_id="sync_0021",
        head_version_id="head_v21",
        catalog=syn,
        n_tasks=20,
        regression_easy_frac=0.05,
    )
    assert len(draw_syn.task_ids) == 20
    assert draw_syn.composition is None


def test_config_regression_easy_frac_default_and_bounds(tmp_path: Path):
    cfg = SyncConfig(work_dir=tmp_path)
    assert cfg.regression_easy_frac == pytest.approx(0.05)
    assert cfg.vllm.max_lora_rank == 64
    with pytest.raises(ValueError):
        SyncConfig(work_dir=tmp_path, regression_easy_frac=-0.01)
    with pytest.raises(ValueError):
        SyncConfig(work_dir=tmp_path, regression_easy_frac=1.01)
