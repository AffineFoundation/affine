"""Confirmation training exclusions span the base and complete reserve catalog."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sn120_v2 import assembly, layout
from sn120_v2.canonical import canonical_json, sha256_hex
from sn120_v2.envs import reserve as reserve_module
from sn120_v2.controller import Controller, StackContext
from sn120_v2.envs.math_pool import MathPool, Task
from sn120_v2.irt import IRTSampler
from sn120_v2.journal import Journal
from sn120_v2.params import Params
from sn120_v2.pool_runtime import PoolRuntime
from sn120_v2.state import State
from sn120_v2.store import LocalStore


def make_tasks(prefix: str, count: int) -> tuple[Task, ...]:
    return tuple(Task(f"{prefix}:{i}", "affine_math", f"r000220 synthetic {prefix} problem {i}", str(i)) for i in range(count))


def make_reserve(root: Path, tasks: tuple[Task, ...], retired: Task) -> None:
    (root / "shards").mkdir(parents=True)
    (root / "withdrawn.jsonl").write_bytes(b"")
    rows = [{"id": task.task_id, "env": task.slice, "problem": task.problem, "answer": task.answer,
             "source": "synthetic@rev:0", "license": "CC0-1.0", "added_at": "2026-12-02",
             "audit": {"verdict": "keep", "method": "synthetic", "ref": "r000220"}} for task in (*tasks, retired)]
    raw = b"".join(canonical_json(row) + b"\n" for row in rows)
    name = "0001-r000220.jsonl"
    (root / "shards" / name).write_bytes(raw)
    manifest = [{"shard": name, "sha256": sha256_hex(raw), "count": len(rows), "added_at": "2026-12-02"},
                {"withdrawn": {"sha256": sha256_hex(b""), "count": 0}}]
    (root / "MANIFEST.jsonl").write_bytes(b"".join(canonical_json(row) + b"\n" for row in manifest))
    (root / "retired.json").write_bytes(canonical_json([{"id": retired.task_id, "round_id": "r000219", "reason": "high"}]))
    (root / "retired_tasks.json").write_bytes(canonical_json([{"id": retired.task_id, "env": retired.slice,
                                                               "problem": retired.problem, "answer": retired.answer}]))


def test_r000220_batch_excludes_all_43_tasks_through_real_pool_runtime(tmp_path, monkeypatch):
    base = make_tasks("dapo", 7)
    reserve = (*make_tasks("gen", 26), *make_tasks("nmv2", 8), *make_tasks("polaris", 1), *make_tasks("dmath", 1))
    retired = make_tasks("gen", 27)[-1]
    make_reserve(tmp_path / "reserve", reserve, retired)
    base_pool = MathPool(base, "synthetic-base")
    # load_reserve always starts from the pinned base, independently of the
    # optional PoolRuntime.base used for active ids; substitute both here.
    monkeypatch.setattr(reserve_module, "load_pool", lambda *args, **kwargs: base_pool)
    params = Params(rotation_enabled=True, rotation_rule="info", confirm_next_round=True)
    runtime = PoolRuntime(LocalStore(tmp_path / "runtime-store"), params, State(), root=tmp_path / "reserve", base=base_pool)
    assert runtime.catalog.task_for_prompt(retired.batch_prompt()) == retired, "info rotation retains retired reserve tasks for mapping"

    body = {"version": "affine-batch-v3", "hotkey": "synthetic-uid-837",
            "groups": [{"prompt": task.batch_prompt()} for task in (*base, *reserve)] +
                      [{"prompt": task.batch_prompt()} for task in (Task("none:0", "affine_math", "not in any pool 0", "0"),
                                                                    Task("none:1", "affine_math", "not in any pool 1", "1"))]}
    assert len(body["groups"]) == 45
    raw = canonical_json(body)
    store = LocalStore(tmp_path / "store")
    store.put(layout.winner_batch("r000220"), raw)
    pending = SimpleNamespace(crown_round_id="r000220", batch_sha256=sha256_hex(raw))
    # The production builder supplies the same catalog, not the base-only pool.
    import sn120_v2.pool_runtime
    monkeypatch.setattr(sn120_v2.pool_runtime, "PoolRuntime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(assembly, "load_pool", lambda: base_pool)
    monkeypatch.setattr(assembly.R2Store, "from_env", classmethod(lambda cls: store))
    monkeypatch.setenv("SN120_PUBLIC_URL", "none")
    monkeypatch.setenv("SN120_V2_CHAIN_NETWORK", "none")
    built = assembly.stack(StackContext(tmp_path / "stack", params, "status"))
    assert built.prompt_pool is built.pool is runtime

    controller = Controller(Journal(tmp_path / "journal.jsonl", "test", 0), store, None,
                            IRTSampler(base_pool.task_ids, params), params, pool=built.pool, prompt_pool=built.prompt_pool)
    excluded = controller._training_task_exclusions(SimpleNamespace(pending=pending))
    assert excluded == frozenset(task.task_id for task in (*base, *reserve))
    assert len(excluded) == 43


def test_assembly_prompt_pool_is_runtime_when_rotating_and_base_otherwise(tmp_path, monkeypatch):
    base = MathPool(make_tasks("dapo", 7), "synthetic-base")
    runtime = SimpleNamespace(active_ids=base.task_ids)
    store = LocalStore(tmp_path / "store")
    monkeypatch.setattr(assembly.R2Store, "from_env", classmethod(lambda cls: store))
    monkeypatch.setattr(assembly, "load_pool", lambda: base)
    import sn120_v2.pool_runtime
    monkeypatch.setattr(sn120_v2.pool_runtime, "PoolRuntime", lambda *args, **kwargs: runtime)
    monkeypatch.setenv("SN120_PUBLIC_URL", "none")
    monkeypatch.setenv("SN120_V2_CHAIN_NETWORK", "none")

    rotating = assembly.stack(StackContext(tmp_path / "rotating", Params(rotation_enabled=True), "status"))
    assert rotating.prompt_pool is rotating.pool is runtime
    assert rotating.prompt_pool is not base

    ordinary = assembly.stack(StackContext(tmp_path / "ordinary", Params(rotation_enabled=False), "status"))
    assert ordinary.prompt_pool is base and ordinary.pool is None
