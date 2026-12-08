"""The public queue refresh judges files against the run loop's catalog, read-only."""
from __future__ import annotations

import pytest

from sn120_v2.catalog_view import LiveCatalog
from sn120_v2.envs.math_pool import load_pool
from sn120_v2.errors import InfraError
from test_generator_feed import reserve

PROBLEM = "Unique reserve problem seed 0"


def view(root, clock):
    return LiveCatalog(root, allow_retired=True, recheck_s=0.0, clock=clock)


def test_reserve_task_is_found_by_prompt_where_the_base_pool_has_none(tmp_path):
    reserve(tmp_path, 2)
    assert load_pool().task_for_prompt(PROBLEM) is None
    task = view(tmp_path, lambda: 0.0).task_for_prompt(PROBLEM)
    assert task is not None and task.task_id == "seed:0"
    base = load_pool()
    assert view(tmp_path, lambda: 0.0).task_for_prompt(base.task(base.task_ids[0]).problem) is not None


def test_a_reserve_extension_is_picked_up_and_a_bad_reload_keeps_the_last_good(tmp_path, capsys):
    reserve(tmp_path, 1)
    ticks = iter(range(1, 100))
    live = view(tmp_path, lambda: float(next(ticks)))
    assert live.task_for_prompt("Unique reserve problem seed 1") is None
    reserve(tmp_path, 1, "seed", 1)
    assert live.task_for_prompt("Unique reserve problem seed 1") is not None
    shard = next((tmp_path / "shards").glob("0002-*"))
    shard.write_bytes(b"{}\n")  # a partial write the loop or the generator has not finished
    manifest = tmp_path / "MANIFEST.jsonl"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert live.task_for_prompt(PROBLEM) is not None
    assert "keeping the loaded one" in capsys.readouterr().err


def test_no_good_catalog_yet_raises_so_nothing_is_judged_against_a_partial_one(tmp_path):
    with pytest.raises(InfraError):
        view(tmp_path / "missing", lambda: 0.0).task_for_prompt(PROBLEM)


def test_lookups_are_throttled_between_rechecks(tmp_path):
    reserve(tmp_path, 1)
    now = [0.0]
    live = LiveCatalog(tmp_path, allow_retired=True, recheck_s=60.0, clock=lambda: now[0])
    first = live.catalog()
    now[0] = 30.0
    assert live.catalog() is first
