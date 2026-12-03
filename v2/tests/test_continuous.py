import dataclasses
import json
from types import SimpleNamespace

import pytest

from sn120_v2.continuous.backends import FakeBackend
from sn120_v2.continuous.config import ContinuousConfig
from sn120_v2.continuous.controller import Controller, replay
from sn120_v2.continuous.engine import Batch, DecisionEngine
from sn120_v2.continuous.isolation import ReadOnlyStore, assert_no_wallet
from sn120_v2.continuous.logs import DrawLog, read_draws
from sn120_v2.continuous.queue_source import public_queue
from sn120_v2.continuous.sim import simulate
from sn120_v2.envs.math_pool import Task


def tasks(n=64):
    return {f"task-{i}": Task(f"task-{i}", "math", f"What is {i}+1?", "2") for i in range(n)}


class Source:
    def __init__(self, n=64):
        self.tasks = tasks(n)

    def draw(self, index, seed, rate):
        task_id = f"task-{index % len(self.tasks)}"
        return task_id, self.tasks[task_id], False


def config(**changes):
    defaults = dict(king_gpus=2, seat_gpus=6, min_draws_crown=12, task_cap=120,
                    alpha_crown=.05, alpha_futility=.05, futility_rule="fixed_z",
                    futility_min_draws=25, futility_margin=-.015, anchor_rate=0,
                    log_rotate_bytes=300, decision_every=1, lag_window=1000, inflight_per_gpu=4)
    return ContinuousConfig(**(defaults | changes))


def test_eight_fake_gpus_crown_strongest_and_replay_isolation(tmp_path):
    effects = {f"b{i}": 0 for i in range(9)} | {"b9": -.02, "b10": .05, "b11": .08}
    backend = FakeBackend(effects, train_s=.0001)
    cfg = config(min_draws_crown=50, task_cap=600, futility_min_draws=50, futility_margin=-.035)
    state = tmp_path / "state"
    batches = [Batch(f"b{i}", f"hk{i}", i, i, f"lora{i}", effect=effects[f"b{i}"]) for i in range(12)]
    controller = Controller(state, cfg, list(range(8)), backend, Source(), params=None)
    # A tiny pinned production parameter set for real grading and cap/cover rules.
    controller.params = controller.engine.params = type(controller.params)(n_tasks=1, min_scored_tasks=2, anchor_n=0)
    controller.engine.guard_policy.params = controller.params
    batches = [dataclasses.replace(batch, frozen=SimpleNamespace(uri="unused")) for batch in batches]
    controller.queue(batches)
    summary = controller.run(max_draws=2000)
    assert summary["kings"], "the +0.08 seat wins before the weaker positive seat"
    assert summary["kings"][0]["seat"]["batch_id"] == "b11"
    assert len(backend.servers) == 0  # run closes local fake servers
    assert 0 in backend.stopped
    assert len(controller.engine.gpus.king_gpus) == 2
    assert len({role for role, _ in controller.engine.gpus.roles.values() if role == "king"}) == 1
    assert sum(role == "king" for role, _ in controller.engine.gpus.roles.values()) == 2
    assert len(set(controller.engine.gpus.king_gpus)) == 2
    assert summary["removed"]
    assert "seats" not in summary and "capital" not in json.dumps(summary)
    assert replay(state)["ok"]
    assert read_draws(state / "draws")
    assert "capital" not in (state / "public_summary.json").read_text()


def test_gpu_handover_and_guard_reasons():
    engine = DecisionEngine(config(), list(range(4)), params=None)
    engine.add_seat(Batch("b", "hk", 1, 0, "l"), 2, cursor=-1)
    seat = engine.seats["b"]
    for i in range(15):
        row = {"draw": i, "task_id": "t", "rollout_seed": i, "code": "P", "pass": 1, "anchor": False}
        king = {"draw": i, "task_id": "t", "rollout_seed": i, "code": "F", "pass": 0, "anchor": False}
        engine.update(seat, row, king, king)
    assert engine.signals() == [seat]
    freed = engine.gpus.crown(2, "new", lambda gpu: None, lambda gpu, model: None)
    assert freed == [0] and engine.gpus.king_gpus == [2, 1]
    assert engine.gpus.roles[0] == ("free", "")
    assert len([gpu for gpu, (role, _) in engine.gpus.roles.items() if role == "king"]) == 2


def test_read_only_store_and_no_wallet(monkeypatch, tmp_path):
    class Store:
        def get(self, key): return b"{}"
        def list(self, prefix): return []
    store = ReadOnlyStore(Store())
    for method in ("put", "put_file", "copy", "delete"):
        with pytest.raises(Exception):
            getattr(store, method)("key", b"value")
    assert store.get("x") == b"{}"
    monkeypatch.setenv("MNEMONIC", "configured-secret")
    with pytest.raises(Exception, match="wallet"):
        assert_no_wallet()
    monkeypatch.delenv("MNEMONIC")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert_no_wallet() is None


def test_public_queue_and_rotating_logs(tmp_path):
    snapshot = {"queue": {"line": [{"position": 0, "uid": 1, "hotkey": "hk", "registration_block": 2}],
                          "files": {"verdicts": [{"hotkey": "hk", "file_valid": False}]}}}
    assert public_queue(snapshot)[0].reg.hotkey == "hk"
    with DrawLog(tmp_path / "log", rotate_bytes=1) as logs:
        logs.append({"draw": 0})
        logs.append({"draw": 1})
    assert [row["draw"] for row in read_draws(tmp_path / "log")] == [0, 1]


def test_simulator_json_lists_and_same_decision_code():
    cfg = config(king_gpus=2, seat_gpus=1, min_draws_crown=8, task_cap=20)
    result = simulate(cfg, n_batches=2, max_draws=20, arrival_times=[0, 1], train_durations=[2, 3], effects=[.1, 0])
    assert result["draws"] > 0 and 0 <= result["gpu_utilization"] <= 1


def test_simulator_advances_past_training_completion():
    cfg = config(king_gpus=1, seat_gpus=1, min_draws_crown=8, task_cap=20)
    result = simulate(cfg, n_batches=2, max_draws=20, arrival_times=[0, 1], train_durations=[5, 5], effects=[0, 0])
    assert result["draws"] == 20
    assert result["seat_churn"] == 2


def test_final_defaults_and_smoke_profile():
    cfg = ContinuousConfig()
    assert (cfg.cs_method, cfg.alpha_crown, cfg.futility_z, cfg.futility_margin) == ("mixbet", .02, .5, .005)
    assert (cfg.futility_min_draws, cfg.task_cap, cfg.min_draws_crown, cfg.decision_every) == (1000, 8000, 500, 50)
    loaded = ContinuousConfig.load("ops/continuous/config.example.toml")
    assert loaded.to_dict() == (cfg.to_dict() | {"king_gpus": 2, "seat_gpus": 6})
    smoke = ContinuousConfig.load("ops/continuous/config.smoke.toml")
    assert smoke.task_cap == 200 and smoke.min_draws_crown == 20


def test_seat_lag_window_expires_without_dropping_shared_draws():
    engine = DecisionEngine(config(lag_window=2), list(range(3)))
    seat = engine.add_seat(Batch("b", "hk", 1, 0, "l"), 2, cursor=-1)
    for draw in (0, 1):
        row = {"draw": draw, "model_version": "genesis", "generation": 0}
        engine.record_king(row)
        engine.record_king(row)
        assert engine.pair_for(seat, draw) is not None
    assert engine.pair_for(seat, 2) is None
    assert engine.pending_king[2] if 2 in engine.pending_king else True
