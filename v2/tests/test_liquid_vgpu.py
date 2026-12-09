"""CPU fakes for liquid slot startup and cleanup; no real GPU is queried."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2.gpu.evaluator import VllmEvaluator
from sn120_v2.liquid.runner import LiquidSoloRunner, cleanup
from sn120_v2.liquid.schema import VGpuLayout
from sn120_v2.liquid.vgpu import (VGpuEvaluator, challenger_server_argv, check_slot_memory, driver_memory, gpu_name,
                                  physical_env, physical_gpu, serve_settings, with_memory_share, liquid_engine_env)
from sn120_v2.liquid.runner import liquid_parts
from sn120_v2.gpu.evaluator import ServeSettings


def public_model(path: Path, architecture: str = "Qwen3_5ForCausalLM") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"architectures": [architecture]}), encoding="utf-8")
    return path


def fake_vllm_version(monkeypatch, version: str = "0.32.0"):
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version if name == "vllm" else (_ for _ in ()).throw(AssertionError(name)))
    return tmp_cache_key(version)


def tmp_cache_key(version: str) -> Path:
    return Path("compile-cache") / version / "Qwen3_5ForCausalLM"


def test_vgpu_argv_injection_replaces_only_memory_share():
    original = ["python", "-m", "vllm", "--gpu-memory-utilization", "0.9", "--port", "8100"]
    changed = with_memory_share(original, 0.45)
    assert changed[changed.index("--gpu-memory-utilization") + 1] == "0.45"
    assert with_memory_share(original[:3], 0.45)[-2:] == ["--gpu-memory-utilization", "0.45"]


def test_challenger_only_engine_has_the_measured_execution_flags():
    argv = challenger_server_argv([
        "python", "-m", "vllm", "--gpu-memory-utilization", "0.55",
        "--max-num-seqs", "256", "--enable-prefix-caching",
    ])
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.92"
    assert argv[argv.index("--max-num-seqs") + 1] == "1024"
    assert argv[argv.index("--compilation-config") + 1] == '{"max_cudagraph_capture_size":1024}'
    assert argv[-2:] == ["--no-enable-prefix-caching", "--scheduling-policy=priority"]
    for flag in ("--gpu-memory-utilization", "--max-num-seqs", "--compilation-config",
                 "--no-enable-prefix-caching", "--scheduling-policy=priority"):
        assert argv.count(flag) == 1


def test_gpu_name_is_read_only_audit_metadata(monkeypatch):
    monkeypatch.delenv("SN120_LIQUID_PHYSICAL_GPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout="NVIDIA B300\n")
    assert gpu_name(run=command) == "NVIDIA B300"
    assert calls == [["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"]]


def test_slot_memory_budget_uses_injected_driver():
    layout = VGpuLayout()
    check_slot_memory(layout, 1, None, read=lambda device: (100000, 200000))
    try:
        check_slot_memory(layout, 1, None, read=lambda device: (150000, 200000))
    except Exception as exc:
        assert "memory budget" in str(exc)
    else:
        raise AssertionError("over-budget slot was accepted")


def test_liquid_rollout_adds_schedule_priority_without_changing_sampling(build, monkeypatch):
    evaluator = object.__new__(VGpuEvaluator)
    evaluator._liquid_priorities = [17, 3, 11]
    evaluator._liquid_priority_lock = __import__("threading").Lock()
    bodies = []
    evaluator.http = lambda url, body, timeout: bodies.append(body) or {"choices": [{"message": {"content": "synthetic"}, "finish_reason": "stop"}]}
    evaluator.settings = SimpleNamespace(retries=0)
    evaluator.capture = None
    evaluator.pool = SimpleNamespace(task=lambda task: SimpleNamespace(messages=lambda: []))
    request = SimpleNamespace(task_ids=("a", "b", "c"), round_seed="0" * 64,
                              deadline=0, params=build.params(n_tasks=3))
    evaluator._rollout(request, "http://engine", ("null", 0, 1), [])
    body = bodies[0]
    assert body["priority"] == 3
    from sn120_v2.gpu.evaluator import chat_body
    expected = chat_body("null", [], body["seed"], request.params)
    assert {key: value for key, value in body.items() if key != "priority"} == expected


def test_prod_start_wrapper_maps_two_slots_to_device_zero(build, tmp_path, monkeypatch):
    monkeypatch.setenv("SN120_LIQUID_SHARED", str(tmp_path / "shared"))
    cache_key = fake_vllm_version(monkeypatch)
    public_model(tmp_path)
    spawns = []
    layout = VGpuLayout()

    class Spawn:
        def __init__(self, argv, env, log):
            spawns.append((argv, env, log))
        def alive(self):
            return True
        def stop(self):
            pass

    class Store:
        root = tmp_path
        def get(self, key):
            return b"{}"

    box = SimpleNamespace(work_dir=tmp_path, image_digest=build.image)
    evaluator = VGpuEvaluator(Store(), box, None, None, spawn=Spawn, http=lambda url, body, timeout: {},
                              settings=SimpleNamespace(first_port=8100, start_timeout_s=0, free_timeout_s=0, clients_per_server=1),
                              memory_reader=lambda device: (0, 200000), vgpu=layout)
    for slot in (0, 1):
        assert evaluator._start_one(build.head(), build.params(), 1, slot, base_dir=tmp_path).endswith(str(8100 + slot))
    assert [int(env["CUDA_VISIBLE_DEVICES"]) for argv, env, log in spawns] == [0, 0]
    assert [float(argv[argv.index("--gpu-memory-utilization") + 1]) for argv, env, log in spawns] == [0.55, 0.35]
    assert all("--enable-prefix-caching" in argv for argv, _, _ in spawns)
    assert all(argv[-2:] == ["--no-enable-prefix-caching", "--scheduling-policy=priority"] for argv, _, _ in spawns)
    assert len({env["VLLM_CACHE_ROOT"] for _, env, _ in spawns}) == 1
    assert len({env["TORCHINDUCTOR_CACHE_DIR"] for _, env, _ in spawns}) == 1
    assert {log.name for argv, env, log in spawns} == {"vllm-slot0.log", "vllm-slot1.log"}


def test_physical_gpu_precedence_and_spawn_ports_cache_paths(build, tmp_path, monkeypatch):
    assert physical_gpu({"CUDA_VISIBLE_DEVICES": "3"}) == 3
    assert physical_gpu({"SN120_LIQUID_PHYSICAL_GPU": "5", "CUDA_VISIBLE_DEVICES": "3"}) == 5
    assert physical_env({"CUDA_VISIBLE_DEVICES": "0"}, environ={"SN120_LIQUID_PHYSICAL_GPU": "7"})["CUDA_VISIBLE_DEVICES"] == "7"
    for bad in ("", "0,1", "-1"):
        try:
            physical_gpu({"CUDA_VISIBLE_DEVICES": bad})
        except ConfigError:
            pass
        else:
            raise AssertionError("ambiguous physical GPU was accepted")
    assert serve_settings(SimpleNamespace(first_port=8100), 2).first_port == 8132
    monkeypatch.setenv("SN120_LIQUID_PHYSICAL_GPU", "1")
    monkeypatch.setenv("SN120_LIQUID_SHARED", str(tmp_path / "shared"))
    cache_key = fake_vllm_version(monkeypatch)
    public_model(tmp_path)
    spawns, memory = [], []
    class Spawn:
        def __init__(self, argv, env, log):
            spawns.append((argv, env, log))
        def alive(self): return True
        def stop(self): pass
    class Store:
        root = tmp_path
        def get(self, key): return b"{}"
    evaluator = VGpuEvaluator(Store(), SimpleNamespace(work_dir=tmp_path, image_digest=build.image), None, None,
                              spawn=Spawn, http=lambda url, body, timeout: {},
                              settings=SimpleNamespace(first_port=8100, start_timeout_s=0, free_timeout_s=0, clients_per_server=1),
                              memory_reader=lambda device: memory.append(device) or (0, 200000), vgpu=VGpuLayout())
    for slot in (0, 1):
        assert evaluator._start_one(build.head(), build.params(), 1, slot, base_dir=tmp_path).endswith(str(8116 + slot))
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env, _ in spawns] == ["1", "1"]
    assert {env["TRITON_CACHE_DIR"] for _, env, _ in spawns} == {str(tmp_path / "shared" / cache_key / "triton")}
    assert {env["VLLM_CACHE_ROOT"] for _, env, _ in spawns} == {str(tmp_path / "shared" / cache_key / "vllm")}
    assert {env["TORCHINDUCTOR_CACHE_DIR"] for _, env, _ in spawns} == {str(tmp_path / "shared" / cache_key / "inductor")}
    assert memory == [1, 1]
    assert gpu_name(run=lambda argv, **kwargs: SimpleNamespace(stdout="NVIDIA B300\n")) == "NVIDIA B300"
    assert evaluator.settings.first_port == 8116


def test_liquid_cache_root_is_required_and_shared(tmp_path, monkeypatch):
    monkeypatch.delenv("SN120_LIQUID_SHARED", raising=False)
    model = public_model(tmp_path / "model")
    try:
        liquid_engine_env({}, model_dir=model, vllm_version="0.32.0")
    except ConfigError:
        pass
    else:
        raise AssertionError("a lease-local compile cache was silently accepted")
    env = liquid_engine_env({"VLLM_CACHE_ROOT": "/disposable/lease"}, tmp_path / "node-shared",
                            model_dir=model, vllm_version="0.32.0")
    cache = tmp_path / "node-shared/compile-cache/0.32.0/Qwen3_5ForCausalLM"
    assert env["VLLM_CACHE_ROOT"] == str(cache / "vllm")
    assert env["TRITON_CACHE_DIR"] == str(cache / "triton")
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(cache / "inductor")
    assert all(Path(env[key]).is_dir() for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"))
    # The disposable cache path never identifies or contaminates the model key.
    again = liquid_engine_env({"VLLM_CACHE_ROOT": "/another/lease"}, tmp_path / "node-shared",
                              model_dir=model, vllm_version="0.32.0")
    assert again == {"VLLM_CACHE_ROOT": env["VLLM_CACHE_ROOT"], "TRITON_CACHE_DIR": env["TRITON_CACHE_DIR"], "TORCHINDUCTOR_CACHE_DIR": env["TORCHINDUCTOR_CACHE_DIR"]}


def test_compile_cache_is_shared_by_architecture_and_split_by_vllm_version(tmp_path):
    first = public_model(tmp_path / "first")
    second = public_model(tmp_path / "second")
    other_arch = public_model(tmp_path / "other", "LlamaForCausalLM")
    a = liquid_engine_env({}, tmp_path, model_dir=first, vllm_version="0.32.0")
    b = liquid_engine_env({}, tmp_path, model_dir=second, vllm_version="0.32.0")
    c = liquid_engine_env({}, tmp_path, model_dir=first, vllm_version="0.33.0")
    d = liquid_engine_env({}, tmp_path, model_dir=other_arch, vllm_version="0.32.0")
    assert a == b
    assert len({a["VLLM_CACHE_ROOT"], c["VLLM_CACHE_ROOT"], d["VLLM_CACHE_ROOT"]}) == 3
    assert c["VLLM_CACHE_ROOT"].endswith("0.33.0/Qwen3_5ForCausalLM/vllm")
    assert d["VLLM_CACHE_ROOT"].endswith("0.32.0/LlamaForCausalLM/vllm")


def test_compile_cache_rejects_missing_or_ambiguous_public_architecture(tmp_path):
    for config in ({"architectures": []}, {"architectures": ["A", "B"]},
                   {"architectures": ["../../escape"]}, {}):
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ConfigError):
            liquid_engine_env({}, tmp_path / "cache", model_dir=tmp_path, vllm_version="0.32.0")
    with pytest.raises((ConfigError, OSError)):
        liquid_engine_env({}, tmp_path / "cache", model_dir=tmp_path / "missing", vllm_version="0.32.0")


def test_vllm_freeze_contains_flashinfer_cache_wheels():
    root = Path(__file__).parents[2]
    names = ("v2/bench/deploy/requirements-vllm.txt", "bench/deploy/requirements-vllm.txt", "miner/requirements-gate-vllm.txt")
    freezes = [(root / name).read_text(encoding="utf-8").splitlines() for name in names]
    for lines in freezes:
        assert lines[0] == "--extra-index-url https://flashinfer.ai/whl/cu130"
        assert "flashinfer-cubin==0.6.13" in lines
        assert "flashinfer-jit-cache==0.7.0.post1+cu130" in lines
        assert "flashinfer_python==0.7.0.post1" in lines
    assert freezes[0] == freezes[1] == freezes[2]


def test_merge_child_sees_physical_gpu(build, tmp_path, monkeypatch):
    monkeypatch.setenv("SN120_LIQUID_PHYSICAL_GPU", "4")
    evaluator = object.__new__(VGpuEvaluator)
    evaluator.physical = 4
    def parent(self, round_id, head, lora, params, gpu):
        assert gpu == 0
        assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == "4"
        return "merged"
    monkeypatch.setattr(VllmEvaluator, "build_merged", parent)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert evaluator.build_merged("round", None, None, None, 0) == "merged"
    assert "CUDA_VISIBLE_DEVICES" not in __import__("os").environ


def test_train_spawn_and_bootstrap_preserve_physical_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("SN120_LIQUID_PHYSICAL_GPU", "6")
    captured = []
    from sn120_v2.liquid import runner
    original = runner.parts
    def fake_parts(*args, **kwargs):
        kwargs["train_spawn"]([], {"CUDA_VISIBLE_DEVICES": "0"}, None)
        return dataclasses.make_dataclass("Parts", [("evaluator", object), ("resident", object)])(
            evaluator=SimpleNamespace(store=None, config=None, pool=None, grader=None, spawn=None, http=None,
                                      settings=SimpleNamespace(first_port=8100), sleep=None, room=None, fold_input=None),
            resident=None)
    try:
        monkeypatch.setattr(runner, "parts", fake_parts)
        monkeypatch.setattr(runner, "PooledVGpuEvaluator", lambda **kwargs: SimpleNamespace())
        liquid_parts(tmp_path, vgpu=VGpuLayout(), pool=None,
                     train_spawn=lambda argv, env, log: captured.append(env) or object())
    finally:
        runner.parts = original
    assert captured[-1]["CUDA_VISIBLE_DEVICES"] == "6"


def test_slot_one_king_starts_before_slot_zero_training_ends(build):
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(n_tasks=8, n_gpus=2, looks=(1.0,), eval_chunk_tasks=4))
    artifact = build.artifact(ticket.head, ticket.entries[0], ticket.params)
    events = []

    class Evaluator:
        http = None
        def _serve_one(self, head, params, table, gpu, model="null", base_dir=None):
            events.append(("serve", gpu))
            return f"http://slot{gpu}"
        def solo_worker(self, ticket, trained, deadline, gpu):
            runner = self

            class Worker:
                def run(self, **callbacks):
                    events.append(("worker", gpu))
                    while (claim := callbacks["steal"](gpu, "null")) is not None:
                        model, start, stop = claim
                        for index in range(start, stop):
                            callbacks["result"](model, 0, index, "P")
            return Worker()
        def close(self):
            pass

    class Trainer:
        def train(self, request):
            import time
            events.append(("train", request.gpu_ids[0]))
            deadline = time.monotonic() + 2
            while ("serve", 1) not in events and time.monotonic() < deadline:
                time.sleep(0.005)
            assert ("serve", 1) in events
            return artifact
        def close(self):
            pass

    runner = LiquidSoloRunner(Trainer(), Evaluator(), lambda: 1000, build.image)
    runner._liquid_job = SimpleNamespace(king_mode="own", decision=SimpleNamespace(preset="prod"))
    runner._liquid_bank = None
    result = runner.run(ticket)
    assert result.entries[0].outcomes == ("P" * 8,)
    assert {event for event in events if event[0] == "worker"} == {("worker", 0), ("worker", 1)}


def test_cleanup_keeps_only_result_and_digest(tmp_path):
    keep = tmp_path / "record.json"
    keep.write_text("{}")
    (tmp_path / "record.sha256").write_text("0" * 64)
    for relative in ("job.json", "batch.json", "store/frozen/batch.json", "merged-candidates/model.bin", "rollouts/result.json"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic")
    outside = tmp_path.parent / "outside-sentinel"
    outside.write_text("keep")
    (tmp_path / "head-link").symlink_to(outside)
    cleanup(tmp_path, keep=keep)
    assert {p.name for p in tmp_path.iterdir()} == {"record.json", "record.sha256"}
    assert outside.read_text() == "keep"
