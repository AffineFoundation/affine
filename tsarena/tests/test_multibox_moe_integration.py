"""Unit and simulated 2-box integration tests on CPU for 35B MoE + multibox eval server.

Covers:
  - 1/M LoRA shard assignment determinism & LPT balance
  - Stream digest mismatch detection
  - Common-completed-set crown, speed-drift alarm (<80%), dead-box handling
  - Always-crown-top (no crown bar, no king comparison, never crowns base)
  - Byte-identical duplicate batch exclusion (earliest-queued competes)
  - Coordinator crash/restart idempotency & S3 If-None-Match: * (HTTP 412) write-once path
  - apply_crown parent/adapter/merged hash mismatch refusal & reconcile() quarantine
  - Budget calculation (9B unchanged, MoE P_active ~3B)
  - r16 expert LoRA rank cap rejection in hparams.validate (attn-only allowed higher)
  - Hot-load fairness gate with fake HTTP vLLM servers (/v1/load_lora_adapter)
  - Per-GPU L_max sharding with >=2x replication & LoRA-routed EvalDispatcher
  - Pluggable TaskPolicy / StopPolicy registry (custom policy dropped in by name)
  - vLLM 0.32.0 idempotent patcher & FORCE_TRITON_MOE_LORA auto-env (no-op for 9B)
  - End-to-end simulated 2-box epoch with InMemoryS3Store + fake vLLM + tiny MoE merge
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import http.server
import json
import random
import threading
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from sn120_v2.params import Params
from tsarena import hparams, multibox as MB
from tsarena.budget import load_model_spec
from tsarena.models import QWEN3_5_9B, QWEN3_6_35B_A3B
from tsarena.moe_lora import pack_3d_lora_weights
from tsarena.pipeline.merge import FIXED_ORDER, compute_dir_base_hash, merge_lora_to_dir
from tsarena.pod.eval_dispatch import (
    EvalDispatcher,
    EvalRequest,
    FullKRequestSource,
    assign_loras_to_gpus,
)
from tsarena.pod.run_pod import build_server_argv, build_server_env
from tsarena.pod.vllm_patches import (
    TRTLLM_DUMMY_ANCHOR,
    TRTLLM_LORA_MOE_REL,
    UNQUANTIZED_ANCHOR,
    UNQUANTIZED_REL,
    apply_experimental_trtllm_dummy_lora_patch,
    apply_vllm_moe_lora_patch,
    moe_vllm_env,
)
from tsarena.policy import (
    EvalPolicy,
    FixedTimeStopPolicy,
    PolicyState,
    get_policy,
    register_policy,
)

LORAS = [f"seat{i:03d}" for i in range(16)]
POOL = [f"gen:{i}" for i in range(4000)]


# ----------------------------------------------------------------------------- 1. Sharding & stream digest
def test_shard_assignment_determinism_and_lpt_balance():
    boxes = ["box0", "box1"]
    cost = {l: (3200.0 if i < 2 else 600.0) for i, l in enumerate(LORAS)}
    a1 = MB.assign_shards(LORAS, boxes, "ep12", cost)
    a2 = MB.assign_shards(list(reversed(LORAS)), boxes, "ep12", cost)
    assert a1 == a2
    assert sorted(sum(a1.values(), ())) == sorted(LORAS)
    assert {len(v) for v in a1.values()} == {8}
    # Longest two jobs land on opposite boxes
    assert (LORAS[0] in a1["box0"]) != (LORAS[1] in a1["box0"])
    # Odd count differs by at most 1
    odd = MB.assign_shards(LORAS[:7], ["box0", "box1", "box2"], "ep12")
    assert sorted(len(v) for v in odd.values()) == [2, 2, 3]


def test_stream_digest_mismatch_detection():
    plan = MB.plan_epoch(3, "ep3", "h0", ["box0", "box1"], LORAS[:8], POOL, 500)
    # Matching stream succeeds
    assert MB.verify_stream_digest(plan, plan.stream) == plan.stream_digest
    # Reordered stream fails loudly
    with pytest.raises(ValueError, match="digest mismatch"):
        MB.verify_stream_digest(plan, list(reversed(plan.stream)))
    # Corrupted JSON digest fails on EpochPlan.from_json
    d = json.loads(plan.to_json())
    d["stream_digest"] = "0" * 64
    with pytest.raises(ValueError, match="stream_digest mismatch"):
        MB.EpochPlan.from_json(json.dumps(d))


# ----------------------------------------------------------------------------- 2. Crown rules, duplicates, dead box
def _sim_outcomes(plan: MB.EpochPlan, n_by_box: dict[str, int], truth: dict[str, float], rng: random.Random):
    outs = []
    for b, ls in plan.assignment.items():
        ps = list(ls) + ([plan.canary] if plan.canary else [])
        for t in plan.stream[: n_by_box[b]]:
            for p in ps:
                outs.append(MB.Outcome(b, p, t, int(rng.random() < truth[p])))
    return outs


def test_common_completed_set_always_crown_top_never_base():
    rng = random.Random(7)
    plan = MB.plan_epoch(1, "ep1", "h0", ["box0", "box1"], LORAS[:8], POOL, 1000, canary="base")
    # Even when every LoRA scores below base (e.g. 0.25 vs base 0.95), ALWAYS crown top eligible LoRA, never base!
    truth = {l: 0.20 for l in LORAS[:8]}
    best = plan.assignment["box1"][0]
    truth[best] = 0.35
    truth["base"] = 0.95
    outs = _sim_outcomes(plan, {"box0": 460, "box1": 440}, truth, rng)
    d = MB.score_epoch(plan, outs, min_common=150)
    assert d.n_common == 440
    assert d.winner == best
    assert "base" not in d.scores
    assert not d.alarms


def test_drift_alarm_and_dead_box_crown_over_live_only():
    rng = random.Random(11)
    plan = MB.plan_epoch(2, "ep2", "h0", ["box0", "box1"], LORAS[:8], POOL, 1000)
    truth = {l: 0.5 for l in LORAS[:8]}
    # Box1 < 80% of box0 -> drift alarm
    outs = _sim_outcomes(plan, {"box0": 500, "box1": 350}, truth, rng)
    d = MB.score_epoch(plan, outs, min_common=150, drift_alarm=0.8)
    assert d.n_common == 350 and d.winner is not None
    assert any("slower than 80%" in a for a in d.alarms)

    # Box1 dead early (< min_common) -> crown over live box0 only, box1 players pushed
    outs_dead = _sim_outcomes(plan, {"box0": 500, "box1": 40}, truth, rng)
    d_dead = MB.score_epoch(plan, outs_dead, live_boxes=["box0"], min_common=150)
    assert d_dead.n_common == 500
    assert d_dead.winner in plan.assignment["box0"]
    assert sorted(d_dead.pushed) == sorted(plan.assignment["box1"])


def test_dedupe_batches_byte_identical_only():
    b_a = b'{"version":"affine-batch-v2","groups":[{"prompt":"p1"}]}'
    b_b = b'{"version":"affine-batch-v2","groups":[{"prompt":"p2"}]}'
    b_a_dup = bytes(b_a)
    # Slightly different bytes (extra space) are NOT byte-identical
    b_a_space = b_a + b" "
    eligible, dups = MB.dedupe_batches([
        ("seat000", b_a),
        ("seat001", b_b),
        ("seat002", b_a_dup),
        ("seat003", b_a_space),
    ])
    assert eligible == ["seat000", "seat001", "seat003"]
    assert dups == {"seat002": "seat000"}


# ----------------------------------------------------------------------------- 3. Write-once 412, crash/restart, apply_crown
def _mk_lora_dir(p: Path, payload: bytes) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    (p / "adapter_model.safetensors").write_bytes(payload)
    (p / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}))
    return p


def _fake_merge_fn(base_dir: Path, lora_dir: Path, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((MB.dir_digest(base_dir) + MB.dir_digest(lora_dir)).encode()).hexdigest()
    (out_dir / "model.safetensors").write_text(h)
    return MB.dir_digest(out_dir)


def test_in_memory_s3_412_idempotency_restart_and_apply_crown_refusals(tmp_path: Path):
    store = MB.InMemoryS3Store()
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_text("king0")
    bh0 = MB.dir_digest(base)

    win_lora = _mk_lora_dir(tmp_path / "win", b"\x11" * 512)
    ref_hash = _fake_merge_fn(base, win_lora, tmp_path / "ref")

    # Simulate coordinator killed mid-publish after uploading LoRA but before crown.json:
    digest = MB.dir_digest(win_lora)
    assert store.put_if_absent(f"loras/{digest}", win_lora) is True
    # Restarted coordinator publishes crown -> succeeds, LoRA upload sees 412 and proceeds cleanly
    rec = MB.publish_crown(store, 9, "seat003", win_lora, bh0, ref_hash)
    assert store.put_412_count == 1  # loras/<digest> already existed

    # Second restart after crown.json written -> If-None-Match: * hits 412 -> reads existing crown, no double crown!
    rec2 = MB.publish_crown(store, 9, "seat003", win_lora, bh0, ref_hash)
    assert rec2 == rec
    assert store.put_412_count >= 2

    # Split-brain attempt (different winner/adapter for same epoch) -> raises RuntimeError
    other_lora = _mk_lora_dir(tmp_path / "other", b"\x22" * 512)
    with pytest.raises(RuntimeError, match="already crowned"):
        MB.publish_crown(store, 9, "seat007", other_lora, bh0, ref_hash)

    # Parallel apply on 2 healthy boxes
    swapped: list[tuple[str, Path]] = []
    reloaded: list[tuple[str, Path]] = []
    ctxs = [
        {
            "box": b,
            "current_base_dir": base,
            "current_base_hash": bh0,
            "work": tmp_path / f"work_{b}",
            "merge_fn": _fake_merge_fn,
            "swap_fn": lambda p, _b=b: swapped.append((_b, p)),
            "reload_trainers_fn": lambda p, _b=b: reloaded.append((_b, p)),
        }
        for b in ("box0", "box1")
    ]
    reports = MB.apply_crown_parallel(store, rec, ctxs)
    assert all(r.ok and r.stage == "swapped" and r.base_hash == ref_hash for r in reports)
    assert len(swapped) == 2 and len(reloaded) == 2

    # Parent base_hash mismatch -> refused, never swapped
    bad_parent = MB.apply_crown("box_bad_parent", store, rec, base, "deadbeef", tmp_path / "bp", _fake_merge_fn, lambda p: swapped.append(("bp", p)))
    assert not bad_parent.ok and len(swapped) == 2

    # Post-merge hash mismatch -> refused, never swapped, quarantined by reconcile()
    def _corrupt_merge(bdir, ldir, odir):
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "model.safetensors").write_text("bitflip")
        return MB.dir_digest(odir)

    bad_merge = MB.apply_crown("box2", store, rec, base, bh0, tmp_path / "bm", _corrupt_merge, lambda p: swapped.append(("bm", p)))
    assert not bad_merge.ok and bad_merge.stage == "hash_mismatch" and len(swapped) == 2
    recon = MB.reconcile(rec, reports + [bad_merge])
    assert recon.canonical_base_hash == ref_hash
    assert recon.healthy == ["box0", "box1"]
    assert recon.quarantined == ["box2"]


# ----------------------------------------------------------------------------- 4. r16 expert rank cap in hparams.validate
def test_hparams_r16_expert_rank_cap():
    params = Params(min_signal_rollouts=2)

    def _batch(rank: int):
        return {
            "version": "affine-batch-v2",
            "hotkey": "hk1",
            "train": {"rank": rank, "alpha": min(128, 2 * rank)},
            "groups": [{"prompt": "1+1", "rollouts": [{"output": "2", "reward": 1}, {"output": "3", "reward": 0}]}],
        }

    # 35B MoE attn+experts: r16 allowed, r32 and r64 rejected with clear error
    ok16, reasons16 = hparams.validate(_batch(16), params, king_model="qwen3.6-35b-a3b", moe_lora_targets="attn+experts")
    assert ok16, reasons16

    ok32, reasons32 = hparams.validate(_batch(32), params, king_model="qwen3.6-35b-a3b", moe_lora_targets="attn+experts")
    assert not ok32 and any("rank cap (16)" in r for r in reasons32)

    ok64, reasons64 = hparams.validate(_batch(64), params, king_model="qwen3.6-35b-a3b", moe_lora_targets="attn+experts")
    assert not ok64 and any("rank cap (16)" in r for r in reasons64)

    # 35B MoE attn-only: r32 and r64 allowed within existing limits
    ok32_attn, _ = hparams.validate(_batch(32), params, king_model="qwen3.6-35b-a3b", moe_lora_targets="attn")
    assert ok32_attn
    ok64_attn, _ = hparams.validate(_batch(64), params, king_model="qwen3.6-35b-a3b", moe_lora_targets="attn")
    assert ok64_attn

    # 9B dense default: r32 and r64 unchanged (allowed)
    ok32_9b, _ = hparams.validate(_batch(32), params)
    assert ok32_9b


# ----------------------------------------------------------------------------- 5. Per-GPU L_max sharding & LoRA-routed dispatch
def test_per_gpu_lmax_sharding_and_routed_dispatch():
    gpus = [0, 1, 2, 3, 4, 5, 6, 7]

    # K/2 = 8 <= L_max=8 -> 1 group, every GPU serves all 8 LoRAs
    p8 = assign_loras_to_gpus(LORAS[:8], gpus, l_max=8, min_replicas=2, lora_rank=16)
    assert p8.num_groups == 1
    assert all(len(v) == 8 for v in p8.gpu_loras.values())
    assert p8.max_loras_per_gpu == 9 and p8.max_cpu_loras_per_gpu == 9 and p8.max_lora_rank == 16

    # K/2 = 16 > L_max=8 -> 2 groups of 4 GPUs each, <= 8 LoRAs/GPU, 4 replicas/LoRA (>=2)
    p16 = assign_loras_to_gpus(LORAS[:16], gpus, l_max=8, min_replicas=2, lora_rank=16)
    assert p16.num_groups == 2
    assert all(len(grp) == 4 for grp in p16.gpu_groups)
    assert all(len(ls) == 8 for ls in p16.gpu_loras.values())
    assert all(len(gs) == 4 for gs in p16.player_gpus.values())
    assert p16.max_loras_per_gpu == 9 and p16.max_cpu_loras_per_gpu == 9

    # Verify build_server_argv passes --max-loras, --max-lora-rank, --max-cpu-loras
    argv = build_server_argv(
        Path("/tmp/model"),
        8100,
        Params(),
        max_loras=p16.max_loras_per_gpu,
        max_lora_rank=p16.max_lora_rank,
        max_cpu_loras=p16.max_cpu_loras_per_gpu,
    )
    assert "--max-loras" in argv and argv[argv.index("--max-loras") + 1] == "9"
    assert "--max-lora-rank" in argv and argv[argv.index("--max-lora-rank") + 1] == "16"
    assert "--max-cpu-loras" in argv and argv[argv.index("--max-cpu-loras") + 1] == "9"

    # Run EvalDispatcher with LoRA routing and verify every request lands on an allowed GPU
    async def _run():
        tasks = [(types.SimpleNamespace(task_id=f"t{i}"), i) for i in range(4)]
        src = FullKRequestSource(tasks)
        routed: list[tuple[str, int]] = []

        async def ans(req: EvalRequest, gpu: int):
            routed.append((req.player, gpu))
            await asyncio.sleep(0.001)
            return {"player": req.player, "task_id": req.task.task_id, "correct": 1}

        disp = EvalDispatcher(
            gpus,
            src,
            ans,
            target_inflight=4,
            player_gpus=p16.player_gpus,
        )
        for l in LORAS[:16]:
            await disp.add_player(l)
        await disp.finish_players()
        stats = await disp.run()
        assert stats["completed"] == 16 * 4
        for player, gpu in routed:
            assert gpu in p16.player_gpus[player]

    asyncio.run(_run())


# ----------------------------------------------------------------------------- 6. Hot-load gating with fake HTTP vLLM servers
def test_hot_load_fairness_gate_with_fake_vllm_servers():
    loaded_by_port: dict[int, list[str]] = {}
    servers = []

    def _start_fake_vllm():
        loaded_list: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/v1/load_lora_adapter":
                    loaded_list.append(body["lora_name"])
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        loaded_by_port[port] = loaded_list
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        servers.append(srv)
        return port

    p0, p1 = _start_fake_vllm(), _start_fake_vllm()
    try:
        async def _run():
            tasks = [(types.SimpleNamespace(task_id=f"t{i}"), i) for i in range(6)]
            src = FullKRequestSource(tasks)
            issue_log: list[tuple[str, int, float]] = []
            gate_opened_at = [0.0]

            async def ans(req: EvalRequest, gpu: int):
                issue_log.append((req.player, req.task_index, time.monotonic()))
                await asyncio.sleep(0.002)
                return {"player": req.player, "task_id": req.task.task_id, "correct": 1}

            disp = EvalDispatcher(
                [0, 1],
                src,
                ans,
                target_inflight=4,
                gate_until_players_ready=True,
            )

            async def _hot_load_and_open_gate():
                # Hot-load player A early, sleep, hot-load player B, then open gate
                for name, delay in (("seatA", 0.01), ("seatB", 0.04)):
                    await asyncio.sleep(delay)
                    for port in (p0, p1):
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/v1/load_lora_adapter",
                            data=json.dumps({"lora_name": name, "lora_path": f"/tmp/{name}"}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            assert resp.status == 200
                    await disp.add_player(name)
                    # Before finish_players(), ZERO requests should have been dispatched!
                    assert len(issue_log) == 0
                gate_opened_at[0] = time.monotonic()
                await disp.finish_players()

            run_task = asyncio.create_task(disp.run())
            await _hot_load_and_open_gate()
            stats = await run_task
            assert stats["completed"] == 12
            # Every request was issued AFTER the gate opened, starting task 0 for both players together
            assert all(ts >= gate_opened_at[0] - 1e-4 for _, _, ts in issue_log)
            assert {p for p, ti, _ in issue_log[:2]} == {"seatA", "seatB"}
            assert all(ti == 0 for _, ti, _ in issue_log[:2])

        asyncio.run(_run())
        assert loaded_by_port[p0] == ["seatA", "seatB"]
        assert loaded_by_port[p1] == ["seatA", "seatB"]
    finally:
        for s in servers:
            s.shutdown()


# ----------------------------------------------------------------------------- 7. Pluggable TaskPolicy / StopPolicy
def test_pluggable_policy_plugin_by_name():
    class _PlateauStopPolicy:
        def __init__(self, target_paired: int):
            self.target_paired = target_paired

        def should_stop(self, state: PolicyState) -> tuple[bool, str]:
            if state.paired_complete_tasks >= self.target_paired:
                return True, f"plateau_reached:{self.target_paired}"
            return False, ""

    def _build_test_plateau(*, tasks, samples_per_task=1, time_limit_s=None, target_paired=3, **_kw):
        return EvalPolicy(
            name="test_plateau",
            task_policy=FullKRequestSource(tasks, samples_per_task=samples_per_task),
            stop_policy=_PlateauStopPolicy(target_paired=target_paired),
        )

    register_policy("test_plateau", _build_test_plateau)
    tasks = [(types.SimpleNamespace(task_id=f"t{i}"), i) for i in range(20)]
    pol = get_policy("test_plateau", tasks=tasks, target_paired=3)
    assert pol.name == "test_plateau"

    async def _run():
        async def ans(req: EvalRequest, gpu: int):
            await asyncio.sleep(0.002)
            return {"player": req.player, "task_id": req.task.task_id, "correct": 1}

        disp = EvalDispatcher(
            [0],
            pol.task_policy,
            ans,
            target_inflight=2,
            expected_players=2,
            stop_policy=pol.stop_policy,
        )
        await disp.add_player("p0")
        await disp.add_player("p1")
        await disp.finish_players()
        stats = await disp.run()
        assert disp.stop_reason == "plateau_reached:3"
        assert stats["paired_complete_tasks"] >= 3
        assert stats["completed"] < 40  # stopped well before all 20*2 tasks

    asyncio.run(_run())


# ----------------------------------------------------------------------------- 8. vLLM 0.32 patcher & auto-env
def test_vllm_patcher_idempotent_anchor_and_auto_env(tmp_path: Path):
    # Stock anchor file
    target = tmp_path / UNQUANTIZED_REL
    target.parent.mkdir(parents=True)
    target.write_text("def _trtllm_bf16_lora_supported(moe_config):\n" + UNQUANTIZED_ANCHOR, encoding="utf-8")

    # Wrong version fails loudly
    with pytest.raises(RuntimeError, match="version mismatch"):
        apply_vllm_moe_lora_patch(site_packages=tmp_path, vllm_version="0.31.0")

    # Exact version patches cleanly & idempotently
    r1 = apply_vllm_moe_lora_patch(site_packages=tmp_path, vllm_version="0.32.0")
    r2 = apply_vllm_moe_lora_patch(site_packages=tmp_path, vllm_version="0.32.0")
    assert r1["status"] == "patched"
    assert r2["status"] == "already_patched"

    # Missing anchor fails loudly
    bad_root = tmp_path / "bad_vllm"
    bad_target = bad_root / UNQUANTIZED_REL
    bad_target.parent.mkdir(parents=True)
    bad_target.write_text("def _trtllm_bf16_lora_supported(moe_config):\n    return False\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact anchor match failed"):
        apply_vllm_moe_lora_patch(site_packages=bad_root, vllm_version="0.32.0")

    # Auto FORCE_TRITON_MOE_LORA=1 for MoE + enable_lora, no-op for 9B or lora disabled
    assert moe_vllm_env(QWEN3_6_35B_A3B, enable_lora=True) == {"FORCE_TRITON_MOE_LORA": "1"}
    assert moe_vllm_env(QWEN3_6_35B_A3B, enable_lora=False) == {}
    assert moe_vllm_env(QWEN3_5_9B, enable_lora=True) == {}

    env_moe = build_server_env(0, tmp_path / "w1", tmp_path / "c1", king_spec=QWEN3_6_35B_A3B, enable_lora=True)
    assert env_moe.get("FORCE_TRITON_MOE_LORA") == "1"
    assert env_moe.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING") == "1"

    env_9b = build_server_env(0, tmp_path / "w2", tmp_path / "c2", king_spec=QWEN3_5_9B, enable_lora=True)
    assert "FORCE_TRITON_MOE_LORA" not in env_9b
    assert env_9b.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING") == "1"


def test_experimental_trtllm_dummy_lora_patch(tmp_path: Path):
    target = tmp_path / TRTLLM_LORA_MOE_REL
    target.parent.mkdir(parents=True)
    target.write_text(
        "class TrtLlmBf16LoRAExperts:\n"
        "    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, global_num_experts, a1q_scale):\n"
        + TRTLLM_DUMMY_ANCHOR
        + "        pass\n",
        encoding="utf-8",
    )

    # Wrong version fails loudly
    with pytest.raises(RuntimeError, match="expected vllm==0.32.0"):
        apply_experimental_trtllm_dummy_lora_patch(site_packages=tmp_path, vllm_version="0.31.0")

    # First call patches cleanly with invoke_routed_moe and NO 'return None'
    r1 = apply_experimental_trtllm_dummy_lora_patch(site_packages=tmp_path, vllm_version="0.32.0")
    assert r1["status"] == "patched"
    patched_src = target.read_text(encoding="utf-8")
    assert "self.invoke_routed_moe(" in patched_src
    assert "gemm1_lora_delta=None" in patched_src
    assert "output=output" in patched_src
    assert "return None" not in patched_src

    # Idempotent second call
    r2 = apply_experimental_trtllm_dummy_lora_patch(site_packages=tmp_path, vllm_version="0.32.0")
    assert r2["status"] == "already_patched"

    # Missing anchor raises loudly
    bad_root = tmp_path / "bad_trtllm"
    bad_target = bad_root / TRTLLM_LORA_MOE_REL
    bad_target.parent.mkdir(parents=True)
    bad_target.write_text("class TrtLlmBf16LoRAExperts:\n    pass\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact anchor match failed"):
        apply_experimental_trtllm_dummy_lora_patch(site_packages=bad_root, vllm_version="0.32.0")


# ----------------------------------------------------------------------------- 9. Simulated 2-box E2E with tiny MoE merge
def test_simulated_two_box_end_to_end_epoch(tmp_path: Path):
    torch.manual_seed(123)
    store = MB.InMemoryS3Store()
    e, h, mi, r = 4, 16, 8, 4

    # Build tiny MoE parent king on both boxes
    def _make_base(p: Path):
        p.mkdir(parents=True)
        (p / "config.json").write_text(json.dumps({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {"hidden_size": h, "num_hidden_layers": 1, "num_experts": e, "moe_intermediate_size": mi},
        }))
        save_file({
            "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(e, 2 * mi, h, dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(e, h, mi, dtype=torch.bfloat16),
        }, str(p / "model.safetensors"))

    base0 = tmp_path / "box0_base"
    base1 = tmp_path / "box1_base"
    _make_base(base0)
    # Copy exact bytes to box1 so parent_base_hash matches identically
    base1.mkdir(parents=True)
    for f in base0.iterdir():
        (base1 / f.name).write_bytes(f.read_bytes())
    parent_hash = compute_dir_base_hash(base0)
    assert parent_hash == compute_dir_base_hash(base1)

    # Plan epoch across 2 boxes for 8 LoRAs
    plan = MB.plan_epoch(10, "ep10", parent_hash, ["box0", "box1"], LORAS[:8], POOL, 300)
    store.put_bytes("epochs/000010/plan.json", plan.to_json().encode(), if_none_match=True)

    # Both boxes load plan, check stream digest, stream outcomes to R2 every ~30s
    rng = random.Random(99)
    winner_expected = plan.assignment["box1"][0]
    truth = {l: 0.4 for l in LORAS[:8]}
    truth[winner_expected] = 0.85

    for box_idx, box in enumerate(("box0", "box1")):
        fake_clock = [0.0]
        loaded_plan = MB.EpochPlan.from_json(store.get_bytes("epochs/000010/plan.json"))
        MB.verify_stream_digest(loaded_plan, loaded_plan.stream)
        b_name, my_loras = loaded_plan.shard_for_index(box_idx, 2)
        assert b_name == box
        streamer = MB.OutcomeStreamer(store, 10, box, interval_s=30.0, clock=lambda: fake_clock[0])
        for t_idx, tid in enumerate(loaded_plan.stream[:200]):
            fake_clock[0] = float(t_idx)  # 1s per task -> flushes every 30s
            for l in my_loras:
                streamer.append(MB.Outcome(box, l, tid, int(rng.random() < truth[l])))
        streamer.flush(force=True)
        assert streamer.flush_count >= 6

    # Coordinator loads streamed outcomes from R2 and crowns
    all_outs = MB.load_box_outcomes(store, 10, ["box0", "box1"])
    dec = MB.score_epoch(plan, all_outs, min_common=150)
    assert dec.winner == winner_expected and dec.n_common == 200

    # Winner trained a 3D MoE LoRA -> reference merge -> publish_crown -> parallel apply on both boxes
    win_lora = tmp_path / "winner_lora"
    win_lora.mkdir()
    gu_a2, gu_b2 = pack_3d_lora_weights(torch.randn(e, r, h, dtype=torch.bfloat16) * 0.05, torch.randn(e, 2 * mi, r, dtype=torch.bfloat16) * 0.05)
    dn_a2, dn_b2 = pack_3d_lora_weights(torch.randn(e, r, mi, dtype=torch.bfloat16) * 0.05, torch.randn(e, h, r, dtype=torch.bfloat16) * 0.05)
    save_file({
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight": gu_a2,
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight": gu_b2,
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight": dn_a2,
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight": dn_b2,
    }, str(win_lora / "adapter_model.safetensors"))
    (win_lora / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": r, "lora_alpha": 2 * r,
        "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    }))

    ref_res = merge_lora_to_dir(base0, win_lora, tmp_path / "ref_king", kernel=FIXED_ORDER, device="cpu", expected_parent_base_hash=parent_hash)
    rec = MB.publish_crown(store, 10, dec.winner, win_lora, parent_hash, ref_res.base_hash)

    swapped_dirs: dict[str, Path] = {}
    def _real_merge(bdir: Path, ldir: Path, odir: Path) -> str:
        return merge_lora_to_dir(bdir, ldir, odir, kernel=FIXED_ORDER, device="cpu", overwrite=True).base_hash

    reports = MB.apply_crown_parallel(store, rec, [
        {"box": "box0", "current_base_dir": base0, "current_base_hash": parent_hash, "work": tmp_path / "w0", "merge_fn": _real_merge, "swap_fn": lambda p: swapped_dirs.__setitem__("box0", p)},
        {"box": "box1", "current_base_dir": base1, "current_base_hash": parent_hash, "work": tmp_path / "w1", "merge_fn": _real_merge, "swap_fn": lambda p: swapped_dirs.__setitem__("box1", p)},
    ])
    recon = MB.reconcile(rec, reports)
    assert recon.canonical_base_hash == ref_res.base_hash
    assert recon.healthy == ["box0", "box1"]
    assert recon.quarantined == []
    assert set(swapped_dirs) == {"box0", "box1"}
