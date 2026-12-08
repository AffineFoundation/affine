"""CPU fakes for liquid slot startup and cleanup; no real GPU is queried."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from sn120_v2.canonical import sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2.gpu.evaluator import VllmEvaluator
from sn120_v2.liquid.runner import LiquidSoloRunner, cleanup
from sn120_v2.liquid.schema import VGpuLayout
from sn120_v2.liquid.vgpu import VGpuEvaluator, check_slot_memory, gpu_name, with_memory_share


def test_vgpu_argv_injection_replaces_only_memory_share():
    original = ["python", "-m", "vllm", "--gpu-memory-utilization", "0.9", "--port", "8100"]
    changed = with_memory_share(original, 0.45)
    assert changed[changed.index("--gpu-memory-utilization") + 1] == "0.45"
    assert with_memory_share(original[:3], 0.45)[-2:] == ["--gpu-memory-utilization", "0.45"]


def test_gpu_name_is_read_only_audit_metadata():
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


def test_prod_start_wrapper_maps_two_slots_to_device_zero(build, tmp_path):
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
    assert [float(argv[argv.index("--gpu-memory-utilization") + 1]) for argv, env, log in spawns] == [0.45, 0.45]
    assert {log.name for argv, env, log in spawns} == {"vllm-slot0.log", "vllm-slot1.log"}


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
