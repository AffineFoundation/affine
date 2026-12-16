"""CPU unit tests for trainer speed optimizations: recompute, fusion/lm_head, varlen packing, workers-per-gpu."""

from __future__ import annotations

import argparse
import copy
import sys
import types
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
TSARENA_ROOT = ROOT / "tsarena"
V2_ROOT = ROOT / "v2"
for p in (str(TSARENA_ROOT), str(V2_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _build_sandbox(base_model, dtype=None):
    """Build isolated train_job & packing modules calling tj.keep_one_graph (mirroring v2/train_job.py)."""
    from sn120_v2.gpu import packing as real_packing
    from sn120_v2.gpu import train_job as real_tj

    if dtype is None:
        dtype = torch.float32

    class LocalReplay(real_tj.Replay):
        calls = 0

        @staticmethod
        def forward(ctx, layer, hidden, *weights):
            LocalReplay.calls += 1
            return real_tj.Replay.forward(ctx, layer, hidden, *weights)

    class LocalReplica(real_tj.Replica):
        pass

    def local_load_head(_base_dir: str, _dtype: str):
        return copy.deepcopy(base_model).to(dtype=dtype)

    def local_keep_one_graph(model, layers):
        lora_ids = {id(layer) for layer in layers.values()}
        count = 0
        for stack in model.modules():
            if isinstance(stack, nn.ModuleList) and any(id(m) in lora_ids for m in stack.modules()):
                for block in stack:
                    orig_fwd = block.forward
                    weights = [
                        w
                        for mod in block.modules()
                        if isinstance(mod, real_tj.LoraLinear)
                        for w in (mod.lora_A, mod.lora_B)
                    ]

                    def _make(fwd, ws):
                        def replayed(hidden_states, *args, **kwargs):
                            if not torch.is_grad_enabled() or not (ws or hidden_states.requires_grad):
                                return fwd(hidden_states, *args, **kwargs)
                            return tj.Replay.apply(lambda h: fwd(h, *args, **kwargs), hidden_states, *ws)

                        return replayed

                    block.forward = _make(orig_fwd, weights)
                    count += 1
        return count

    tj = types.SimpleNamespace(
        LOGIT_CHUNK=real_tj.LOGIT_CHUNK,
        Replica=LocalReplica,
        Replay=LocalReplay,
        LoraLinear=real_tj.LoraLinear,
        add_lora=real_tj.add_lora,
        keep_one_graph=local_keep_one_graph,
        load_head=local_load_head,
        token_scores=real_tj.token_scores,
        ppo_loss=real_tj.ppo_loss,
        score_old=real_tj.score_old,
        bring=real_tj.bring,
        one_thread_in_the_tuner=lambda: None,
    )

    def replica_init(self, base_dir: str, device: str, dtype_str: str, recipe, seed: int):
        self.model = tj.load_head(base_dir, dtype_str).to(device).eval().requires_grad_(False)
        self.device = device
        self.recipe = recipe
        self.layers = tj.add_lora(self.model, recipe, seed)
        self.weights = [w for layer in self.layers.values() for w in (layer.lora_A, layer.lora_B)]
        tj.keep_one_graph(self.model, self.layers)

    LocalReplica.__init__ = replica_init

    pack = types.SimpleNamespace(
        hidden_batch=real_packing.hidden_batch,
        micro_batches=real_packing.micro_batches,
        first_pass=real_packing.first_pass,
        score_old=real_packing.score_old,
        score_old_packed=real_packing.score_old_packed,
        train_rows=real_packing.train_rows,
        packed_rows=real_packing.packed_rows,
        token_scores=real_tj.token_scores,
    )
    return tj, pack


@unittest.skipIf(torch is None, "torch not installed")
class TestAdaptiveRecompute(unittest.TestCase):
    def setUp(self) -> None:
        from test_fast import TinyCausalLM, _make_recipe, _make_two_rows

        self.base_model = TinyCausalLM(vocab=64, dim=32, hidden_dim=64, n_layers=2)
        self.base_model.config.num_hidden_layers = 2
        self.base_model.config.hidden_size = 32
        self.base_model.config.intermediate_size = 64
        self.recipe = _make_recipe(pack=0)
        self.rows = _make_two_rows()

    def _run_one_step(self, mode: str, *, budget_bytes: int | None = None):
        from tsarena.pod.fast import FastConfig, apply_fast_patches

        tj, pk = _build_sandbox(self.base_model)
        cfg = FastConfig(recompute=mode)
        rt = apply_fast_patches(cfg, tj, packing_mod=pk, recompute_budget_bytes=budget_bytes)
        rep = tj.Replica("fake", "cpu", "float32", self.recipe, seed=7)
        rows = copy.deepcopy(self.rows)
        tj.score_old(rep, rows)
        loss, trained = rep.train_rows(rows, len(rows))
        grads = {k: (v.lora_A.grad.clone(), v.lora_B.grad.clone()) for k, v in rep.layers.items()}
        return loss, trained, grads, tj.Replay.calls, rt

    def test_recompute_off_and_auto_parity_vs_on(self) -> None:
        ref_loss, ref_trained, ref_grads, ref_replay_calls, _ = self._run_one_step("on")
        self.assertGreater(ref_replay_calls, 0)

        for mode in ("off", "auto"):
            loss, trained, grads, replay_calls, rt = self._run_one_step(mode, budget_bytes=100 * 1024**2)
            self.assertEqual(trained, ref_trained)
            self.assertAlmostEqual(loss, ref_loss, places=6)
            self.assertEqual(replay_calls, 0, f"expected Replay to be skipped in mode={mode}")
            self.assertIsNotNone(rt.recompute_status)
            self.assertGreater(rt.recompute_status.calls_recompute_off, 0)
            self.assertEqual(rt.recompute_status.calls_recompute_on, 0)
            for name, (ga, gb) in grads.items():
                rga, rgb = ref_grads[name]
                self.assertLess((ga - rga).abs().max().item(), 1e-6, f"A grad mismatch on {name}")
                self.assertLess((gb - rgb).abs().max().item(), 1e-6, f"B grad mismatch on {name}")

    def test_recompute_auto_switches_per_sequence_length_and_falls_back_on_oom(self) -> None:
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.fast.recompute import estimate_activation_bytes

        # Compute exact row lengths from self.rows and set budget between them.
        lens = sorted(len(r["prompt_ids"]) + len(r["tokens"]) for r in self.rows)
        len_short, len_long = lens[0], lens[-1]
        est_short = estimate_activation_bytes(self.base_model, 1, len_short)
        est_long = estimate_activation_bytes(self.base_model, 1, len_long)
        self.assertLess(est_short, est_long)
        mid_budget = (est_short + est_long) // 2

        loss, trained, grads, replay_calls, rt = self._run_one_step("auto", budget_bytes=mid_budget)
        ref_loss, _, ref_grads, _, _ = self._run_one_step("on")
        self.assertAlmostEqual(loss, ref_loss, places=6)
        self.assertGreater(replay_calls, 0)
        self.assertEqual(rt.recompute_status.calls_recompute_off, 1)
        self.assertEqual(rt.recompute_status.calls_recompute_on, 1)
        self.assertEqual(rt.recompute_status.decisions.get(f"1x{len_short}"), "off")
        self.assertEqual(rt.recompute_status.decisions.get(f"1x{len_long}"), "on")
        for name, (ga, gb) in grads.items():
            self.assertLess((ga - ref_grads[name][0]).abs().max().item(), 1e-6)
            self.assertLess((gb - ref_grads[name][1]).abs().max().item(), 1e-6)

        # Test OOM fallback: raise simulated OOM on first forward when skip_recompute=True
        tj, pk = _build_sandbox(self.base_model)
        orig_hidden = tj.Replica.hidden
        raised = {"count": 0}

        def oom_once_hidden(self_rep, ids):
            from tsarena.pod.fast import recompute as rc_mod

            if getattr(rc_mod._TLS, "skip_recompute", False) and raised["count"] == 0:
                raised["count"] += 1
                raise RuntimeError("CUDA out of memory (simulated)")
            return orig_hidden(self_rep, ids)

        tj.Replica.hidden = oom_once_hidden
        rt_oom = apply_fast_patches(FastConfig(recompute="auto"), tj, packing_mod=pk, recompute_budget_bytes=100 * 1024**2)
        rep = tj.Replica("fake", "cpu", "float32", self.recipe, seed=7)
        rows = copy.deepcopy(self.rows)
        tj.score_old(rep, rows)
        oom_loss, _ = rep.train_rows(rows, len(rows))
        self.assertAlmostEqual(oom_loss, ref_loss, places=6)
        self.assertEqual(rt_oom.recompute_status.oom_fallbacks, 1)
        self.assertEqual(len(rt_oom.recompute_status.oom_shapes), 1)

    def test_recompute_cli_and_env_default_on(self) -> None:
        from tsarena.pod.fast import FastConfig, add_fast_args

        p = argparse.ArgumentParser()
        add_fast_args(p)
        a_def = p.parse_args([])
        cfg_def = FastConfig.from_args(a_def)
        self.assertEqual(cfg_def.recompute, "on")
        self.assertFalse(cfg_def.is_enabled())

        a_auto = p.parse_args(["--recompute", "auto"])
        cfg_auto = FastConfig.from_args(a_auto)
        self.assertEqual(cfg_auto.recompute, "auto")
        self.assertTrue(cfg_auto.is_enabled())
        cfg_rt = FastConfig.from_env(cfg_auto.to_env())
        self.assertEqual(cfg_rt.recompute, "auto")


@unittest.skipIf(torch is None, "torch not installed")
class TestFusionAndChunkedLmHead(unittest.TestCase):
    def setUp(self) -> None:
        from test_fast import TinyCausalLM, _make_recipe, _make_two_rows

        self.base_model = TinyCausalLM(vocab=64, dim=32, hidden_dim=64, n_layers=2)
        self.recipe = _make_recipe(pack=0)
        self.rows = _make_two_rows()

    def test_fusion_auto_activates_without_liger_and_reports_kernels_ran(self) -> None:
        from tsarena.pod.fast import FastConfig, apply_fast_patches

        # Baseline
        tj_ref, pk_ref = _build_sandbox(self.base_model)
        rep_ref = tj_ref.Replica("fake", "cpu", "float32", self.recipe, seed=11)
        rows_ref = copy.deepcopy(self.rows)
        tj_ref.score_old(rep_ref, rows_ref)
        ref_loss, ref_trained = rep_ref.train_rows(rows_ref, len(rows_ref))
        ref_grads = {k: (v.lora_A.grad.clone(), v.lora_B.grad.clone()) for k, v in rep_ref.layers.items()}

        # Fused auto with small lm_head_chunk=4 (rows have up to 14 output tokens)
        tj_f, pk_f = _build_sandbox(self.base_model)
        rt = apply_fast_patches(
            FastConfig(fusion="auto"),
            tj_f,
            packing_mod=pk_f,
            compile_fn=lambda fn: fn,  # fast identity compiler on CPU unit test
            lm_head_chunk=4,
        )
        rep_f = tj_f.Replica("fake", "cpu", "float32", self.recipe, seed=11)

        # Hook lm_head.forward to assert full [T, V] is NEVER materialised
        max_seen = {"t": 0}
        orig_head_fwd = rep_f.model.lm_head.forward

        def checked_head_fwd(x):
            max_seen["t"] = max(max_seen["t"], int(x.shape[0]))
            self.assertLessEqual(int(x.shape[0]), 4, "lm_head received chunk larger than lm_head_chunk=4")
            return orig_head_fwd(x)

        rep_f.model.lm_head.forward = checked_head_fwd

        rows_f = copy.deepcopy(self.rows)
        tj_f.score_old(rep_f, rows_f)
        f_loss, f_trained = rep_f.train_rows(rows_f, len(rows_f))

        # Exact numerical parity
        self.assertEqual(f_trained, ref_trained)
        self.assertAlmostEqual(f_loss, ref_loss, places=6)
        for rf, rr in zip(rows_f, rows_ref):
            self.assertLess((rf["old"] - rr["old"]).abs().max().item(), 1e-6)
            self.assertTrue(torch.equal(rf["mask"], rr["mask"]))
        for name, layer in rep_f.layers.items():
            rga, rgb = ref_grads[name]
            self.assertLess((layer.lora_A.grad - rga).abs().max().item(), 1e-6)
            self.assertLess((layer.lora_B.grad - rgb).abs().max().item(), 1e-6)

        # fast_meta reporting
        meta = rt.to_dict()["fusion"]
        self.assertIsNotNone(meta)
        self.assertTrue(meta["active"])
        self.assertEqual(meta["lm_head_chunk_size"], 4)
        self.assertEqual(meta["lm_head_max_chunk_seen"], 4)
        self.assertEqual(max_seen["t"], 4)
        ran = meta["kernels_ran"]
        self.assertGreater(ran.get("fused_lm_head_score_old", 0), 0)
        self.assertGreater(ran.get("fused_lm_head_train", 0), 0)
        self.assertGreater(ran.get("compiled_mlp", 0), 0)
        self.assertGreater(ran.get("compiled_norm", 0), 0)
        self.assertGreater(ran.get("compiled_token_scores", 0), 0)
        self.assertEqual(meta["liger_info"]["recommended_install"], "pip install --no-deps liger-kernel")

    def test_fusion_persistent_model_reuse_idempotent(self) -> None:
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.train_wrap import capture_block_forwards, strip_lora_and_replay

        tj, pk = _build_sandbox(self.base_model)
        rt = apply_fast_patches(FastConfig(fusion="auto"), tj, packing_mod=pk, compile_fn=lambda fn: fn)
        model = copy.deepcopy(self.base_model)
        orig_fwds = capture_block_forwards(model)
        tj.add_lora(model, self.recipe, seed=1)
        mlps_1, norms_1 = rt.fusion_status.compiled_mlps, rt.fusion_status.compiled_norms
        strip_lora_and_replay(model, orig_fwds, lora_cls=tj.LoraLinear)
        tj.add_lora(model, self.recipe, seed=2)
        self.assertEqual(rt.fusion_status.compiled_mlps, mlps_1)
        self.assertEqual(rt.fusion_status.compiled_norms, norms_1)
        self.assertTrue(rt.fusion_status.active)


if __name__ == "__main__":
    unittest.main()
