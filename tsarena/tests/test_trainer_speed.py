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

        # Test budget-proportional selective recompute + all-or-nothing ("none")
        lens = sorted(len(r["prompt_ids"]) + len(r["tokens"]) for r in self.rows)
        len_short, len_long = lens[0], lens[-1]
        est_short = estimate_activation_bytes(self.base_model, 1, len_short)
        est_long = estimate_activation_bytes(self.base_model, 1, len_long)
        self.assertLess(est_short, est_long)
        mid_budget = (est_short + est_long) // 2

        # All-or-nothing ("none"): short -> off, long -> on
        tj_n, pk_n = _build_sandbox(self.base_model)
        rt_n = apply_fast_patches(
            FastConfig(recompute="auto", recompute_selective="none"),
            tj_n,
            packing_mod=pk_n,
            recompute_budget_bytes=mid_budget,
        )
        rep_n = tj_n.Replica("fake", "cpu", "float32", self.recipe, seed=7)
        rows_n = copy.deepcopy(self.rows)
        tj_n.score_old(rep_n, rows_n)
        loss_n, _ = rep_n.train_rows(rows_n, len(rows_n))
        ref_loss, _, ref_grads, _, _ = self._run_one_step("on")
        self.assertAlmostEqual(loss_n, ref_loss, places=6)
        self.assertEqual(rt_n.recompute_status.calls_recompute_off, 1)
        self.assertEqual(rt_n.recompute_status.calls_recompute_on, 1)
        self.assertEqual(rt_n.recompute_status.decisions.get(f"1x{len_short}"), "off")
        self.assertEqual(rt_n.recompute_status.decisions.get(f"1x{len_long}"), "on")

        # Budget-proportional selective ("auto"): long row fits 1/2 layers -> selective(1/2 off)
        loss, trained, grads, replay_calls, rt = self._run_one_step("auto", budget_bytes=mid_budget)
        self.assertAlmostEqual(loss, ref_loss, places=6)
        self.assertGreater(replay_calls, 0)
        self.assertEqual(rt.recompute_status.decisions.get(f"1x{len_short}"), "off")
        self.assertEqual(rt.recompute_status.decisions.get(f"1x{len_long}"), "selective(1/2 off)")
        for name, (ga, gb) in grads.items():
            self.assertLess((ga - ref_grads[name][0]).abs().max().item(), 1e-6)
            self.assertLess((gb - ref_grads[name][1]).abs().max().item(), 1e-6)

        # Test empirical per-bucket probe + immediate recalibration
        from tsarena.pod.fast.recompute import install_recompute

        tj_emp, pk_emp = _build_sandbox(self.base_model)
        mem_tick = {"v": 0}

        def fake_mem_probe() -> int:
            mem_tick["v"] += 50_000  # 50 KB per layer empirically
            return mem_tick["v"]

        st_emp = install_recompute(
            tj_emp,
            packing_mod=pk_emp,
            mode="auto",
            selective="auto",
            budget_bytes=75_000,  # fits 1 layer (50 KB), not 2 layers (100 KB)
            mem_probe_fn=fake_mem_probe,
        )
        rep_emp = tj_emp.Replica("fake", "cpu", "float32", self.recipe, seed=7)
        rows_emp = copy.deepcopy(self.rows)
        tj_emp.score_old(rep_emp, rows_emp)
        emp_loss, _ = rep_emp.train_rows(rows_emp, len(rows_emp))
        self.assertAlmostEqual(emp_loss, ref_loss, places=6)
        emp_meta = st_emp.to_dict()
        self.assertIsNotNone(emp_meta["empirical_bytes_per_layer_per_token"])
        self.assertIn(f"1x{len_short}", emp_meta["measured_bucket_bytes_per_layer"])
        self.assertEqual(emp_meta["decisions"].get(f"1x{len_short}"), "selective(1/2 off)")

        # Test OOM fallback: raise simulated OOM on first forward when plan has layers_off > 0
        tj, pk = _build_sandbox(self.base_model)
        orig_hidden = tj.Replica.hidden
        raised = {"count": 0}

        def oom_once_hidden(self_rep, ids):
            from tsarena.pod.fast import recompute as rc_mod

            plan = getattr(rc_mod._TLS, "plan", None)
            if plan is not None and plan.get("max_off", 0) > 0 and raised["count"] == 0:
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


class _VarlenTestAttnBlock(nn.Module if nn is not None else object):
    """Tiny causal block supporting 4D doc causal mask + optional cu_seqlens linear-attn state reset."""

    def __init__(self, dim: int = 32, hidden_dim: int = 64, *, with_linear_attn: bool = False):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.mlp.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.mlp.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.linear_attn = nn.Linear(dim, dim, bias=False) if with_linear_attn else None

    def forward(self, x: torch.Tensor, attention_mask=None, cu_seqlens=None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = (q @ k.transpose(-2, -1)) / (d**0.5)
        if attention_mask is not None:
            scores = scores + attention_mask.squeeze(1)
        else:
            causal = torch.triu(torch.full((t, t), float("-inf"), dtype=x.dtype, device=x.device), diagonal=1)
            scores = scores + causal
        attn = torch.softmax(scores, dim=-1) @ v
        h = x + self.o_proj(attn)
        if self.linear_attn is not None:
            # Running cumulative mean per document (resets cleanly at cu_seqlens boundaries!)
            proj = self.linear_attn(h)
            if cu_seqlens is not None:
                chunks = []
                for s, e in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
                    seg = proj[:, s:e, :]
                    chunks.append(seg.cumsum(dim=1) / torch.arange(1, e - s + 1, device=x.device, dtype=x.dtype)[None, :, None])
                lin_out = torch.cat(chunks, dim=1)
            else:
                lin_out = proj.cumsum(dim=1) / torch.arange(1, t + 1, device=x.device, dtype=x.dtype)[None, :, None]
            h = h + 0.1 * lin_out
        m = self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
        return h + m


class _VarlenTestLM(nn.Module if nn is not None else object):
    def __init__(self, vocab: int = 64, dim: int = 32, *, with_linear_attn: bool = False, supports_cu: bool = False):
        super().__init__()
        torch.manual_seed(99)
        self._supports_varlen_cu_seqlens = supports_cu
        self.config = types.SimpleNamespace(model_type="qwen3_5", num_hidden_layers=2, hidden_size=dim, intermediate_size=64)
        self.embed = nn.Embedding(vocab, dim)
        self.pos_embed = nn.Embedding(128, dim)
        self.layers = nn.ModuleList([_VarlenTestAttnBlock(dim, 64, with_linear_attn=with_linear_attn) for _ in range(2)])
        self.lm_head = nn.Linear(dim, vocab, bias=False)

        parent = self

        class _Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = parent.embed
                self.pos_embed = parent.pos_embed
                self.layers = parent.layers

            def forward(self, input_ids, attention_mask=None, position_ids=None, cu_seqlens=None, use_cache=False):
                if position_ids is None:
                    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
                h = self.embed(input_ids) + self.pos_embed(position_ids)
                for blk in self.layers:
                    h = blk(h, attention_mask=attention_mask, cu_seqlens=cu_seqlens)
                return types.SimpleNamespace(last_hidden_state=h)

        self.base_model = _Base()

    def get_output_embeddings(self):
        return self.lm_head


@unittest.skipIf(torch is None, "torch not installed")
class TestVarlenPacking(unittest.TestCase):
    def setUp(self) -> None:
        from test_fast import _make_recipe

        self.recipe = _make_recipe(pack=0)
        self.rows = [
            {"prompt_ids": [1, 2, 3], "tokens": [4, 5, 6, 7], "capped": False, "truncated": False, "advantage": 1.0},
            {"prompt_ids": [1, 8, 9, 10], "tokens": [11, 12, 13, 14, 15], "capped": False, "truncated": False, "advantage": -0.5},
            {"prompt_ids": [1, 2], "tokens": [20, 21, 22], "capped": False, "truncated": False, "advantage": 0.25},
        ]

    def _run_compare(self, model, expect_packed: bool):
        from tsarena.pod.fast import FastConfig, apply_fast_patches

        # Unpacked reference
        tj_ref, pk_ref = _build_sandbox(model)
        rep_ref = tj_ref.Replica("fake", "cpu", "float32", self.recipe, seed=5)
        rows_ref = copy.deepcopy(self.rows)
        tj_ref.score_old(rep_ref, rows_ref)
        ref_loss, ref_trained = rep_ref.train_rows(rows_ref, len(rows_ref))
        ref_grads = {k: (v.lora_A.grad.clone(), v.lora_B.grad.clone()) for k, v in rep_ref.layers.items()}

        # Varlen-packed
        tj_v, pk_v = _build_sandbox(model)
        rt = apply_fast_patches(FastConfig(varlen_pack=True, varlen_max_tokens=128), tj_v, packing_mod=pk_v)
        rep_v = tj_v.Replica("fake", "cpu", "float32", self.recipe, seed=5)
        rows_v = copy.deepcopy(self.rows)
        tj_v.score_old(rep_v, rows_v)
        v_loss, v_trained = rep_v.train_rows(rows_v, len(rows_v))

        self.assertEqual(v_trained, ref_trained)
        self.assertAlmostEqual(v_loss, ref_loss, places=5)
        for rv, rr in zip(rows_v, rows_ref):
            self.assertLess((rv["old"] - rr["old"]).abs().max().item(), 1e-5)
            self.assertTrue(torch.equal(rv["mask"], rr["mask"]))
        for name, layer in rep_v.layers.items():
            rga, rgb = ref_grads[name]
            self.assertLess((layer.lora_A.grad - rga).abs().max().item(), 1e-5, f"A grad mismatch on {name}")
            self.assertLess((layer.lora_B.grad - rgb).abs().max().item(), 1e-5, f"B grad mismatch on {name}")

        st = rt.varlen_pack_status.to_dict()
        if expect_packed:
            self.assertTrue(st["supported"])
            self.assertGreaterEqual(st["packed_micro_batches"], 2)  # score_old + train_rows
            self.assertEqual(st["avg_rows_per_batch"], 3.0)
        else:
            self.assertFalse(st["supported"])
            self.assertGreater(st["fallback_calls"], 0)

    def test_varlen_pack_full_attn_parity(self) -> None:
        self._run_compare(_VarlenTestLM(with_linear_attn=False), expect_packed=True)

    def test_varlen_pack_hybrid_cu_seqlens_and_safe_fallback(self) -> None:
        # With cu_seqlens support -> packs and matches unpacked
        self._run_compare(_VarlenTestLM(with_linear_attn=True, supports_cu=True), expect_packed=True)
        # Without cu_seqlens support -> safely falls back without leaking state
        self._run_compare(_VarlenTestLM(with_linear_attn=True, supports_cu=False), expect_packed=False)

    def test_varlen_pack_transformers_cu_seq_lens_q_no_double_pass(self) -> None:
        """Regression test for transformers Qwen3.5: gdr(..., cu_seqlens=kwargs.pop('cu_seq_lens_q', None), **kwargs)."""
        model = _VarlenTestLM(with_linear_attn=True, supports_cu=True)
        orig_base = model.base_model

        class _TransformersStyleBase(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = orig_base.embed
                self.pos_embed = orig_base.pos_embed
                self.layers = orig_base.layers

            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
                # Mirror transformers Qwen3_5GatedDeltaNet: pop cu_seq_lens_q and pass cu_seqlens + **kwargs
                def _strict_gdr(*, cu_seqlens=None, **_extra):
                    return cu_seqlens

                cu = _strict_gdr(cu_seqlens=kwargs.pop("cu_seq_lens_q", None), **kwargs)
                if position_ids is None:
                    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
                h = self.embed(input_ids) + self.pos_embed(position_ids)
                for blk in self.layers:
                    h = blk(h, attention_mask=attention_mask, cu_seqlens=cu)
                return types.SimpleNamespace(last_hidden_state=h)

        model.base_model = _TransformersStyleBase()
        self._run_compare(model, expect_packed=True)


class TestTrainManyWorkersPerGpu(unittest.TestCase):
    def test_workers_per_gpu_default_and_concurrent_telemetry(self) -> None:
        import asyncio
        import json
        import tempfile
        from unittest import mock

        from tsarena.pod import run_pod

        p = run_pod._build_train_many_parser()
        a_def = p.parse_args(["--base", "/b", "--contract", "/c", "--out", "/o"])
        self.assertEqual(a_def.workers_per_gpu, 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batches = root / "batches"
            for i in range(4):
                sd = batches / f"seat{i}"
                sd.mkdir(parents=True)
                (sd / "batch.json").write_text("{}", encoding="utf-8")
            base_dir = root / "base"
            base_dir.mkdir()
            contract_path = root / "contract.json"
            contract_path.write_text("{}", encoding="utf-8")
            out_dir = root / "out"

            a = p.parse_args(
                [
                    "--base",
                    str(base_dir),
                    "--contract",
                    str(contract_path),
                    "--batches",
                    str(batches),
                    "--out",
                    str(out_dir),
                    "--gpus",
                    "0",
                    "--workers-per-gpu",
                    "2",
                    "--no-warm-train",
                    "--fast-cache-dir",
                    str(root / "cache"),
                ]
            )

            in_flight = {"cur": 0, "max": 0}
            seen_fracs: list[str] = []

            class FakeWorker:
                def __init__(self, gpus, env, log_path):
                    self.gpus = gpus
                    self.env = env
                    seen_fracs.append(env.get("TSARENA_TRAIN_FRAC", ""))

                async def run_job(self, job_dir, seat_name, t0):
                    in_flight["cur"] += 1
                    in_flight["max"] = max(in_flight["max"], in_flight["cur"])
                    await asyncio.sleep(0.05)
                    (job_dir / "report.json").write_text(
                        json.dumps({"status": "ok", "tokens": 100, "forward_tokens": 120, "step_norm": 0.5}),
                        encoding="utf-8",
                    )
                    in_flight["cur"] -= 1
                    return {"ok": True}

                async def close(self):
                    return None

            class FakeLockPool:
                def __init__(self, **kw):
                    pass

                async def acquire(self, gpus):
                    return None

                def release_all(self):
                    return None

            with (
                mock.patch.object(run_pod, "PersistentTrainer", FakeWorker),
                mock.patch("tsarena.pod.gpu_lock.GpuLockPool", FakeLockPool),
                mock.patch("tsarena.hparams.contract", return_value=types.SimpleNamespace()),
                mock.patch.object(run_pod, "make_job", return_value=({"recipe": {}}, types.SimpleNamespace())),
                mock.patch.object(run_pod, "build_train_env", return_value={}),
                mock.patch("sn120_v2.gpu.trainer.LoraTrainer._check", side_effect=lambda rep, _r: rep),
                mock.patch("tsarena.pod.train_schedule.seat_compute_size", return_value={"flops": 1e9, "weighted_tokens": 100.0}),
            ):
                doc = asyncio.run(run_pod.run_train_many(a))

            self.assertEqual(in_flight["max"], 2)
            self.assertEqual(doc["workers_per_gpu"], 2)
            self.assertEqual(doc["concurrency_telemetry"]["max_concurrent_jobs"], 2)
            self.assertEqual(doc["concurrency_telemetry"]["max_concurrent_per_gpu"]["0"], 2)
            self.assertEqual(len(doc["seats"]), 4)
            self.assertTrue(all(f and float(f) <= 0.46 for f in seen_fracs))


@unittest.skipIf(torch is None, "torch not installed")
class TestLinearAttnFla(unittest.TestCase):
    def test_fla_flag_binds_and_matches_torch_parity_and_reports_fast_meta(self) -> None:
        from test_fast import _make_recipe, _make_two_rows
        from tsarena.pod.fast import FastConfig, add_fast_args
        from tsarena.pod.fast.linear_attn import install_linear_attn

        # Default OFF
        p = argparse.ArgumentParser()
        add_fast_args(p)
        a_def = p.parse_args([])
        self.assertEqual(FastConfig.from_args(a_def).linear_attn, "off")
        self.assertFalse(FastConfig.from_args(a_def).is_enabled())

        # Create a mock transformers-style linear-attn module with torch_chunk_gated_delta_rule
        def _ref_gdr(q, k, v, g=None, beta=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=None):
            # Simple differentiable gated delta-like op
            out = (q * k).sum(dim=-1, keepdim=True) * v
            return out, None

        fla_called = {"n": 0}

        def _mock_fla_gdr(q, k, v, g=None, beta=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=None):
            fla_called["n"] += 1
            return _ref_gdr(q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens)

        class _GdnBlock(nn.Module):
            def __init__(self, dim: int = 32):
                super().__init__()
                self.q_proj = nn.Linear(dim, dim, bias=False)
                self.k_proj = nn.Linear(dim, dim, bias=False)
                self.v_proj = nn.Linear(dim, dim, bias=False)
                self.o_proj = nn.Linear(dim, dim, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(dim, 64, bias=False)
                self.mlp.up_proj = nn.Linear(dim, 64, bias=False)
                self.mlp.down_proj = nn.Linear(64, dim, bias=False)
                self.torch_chunk_gated_delta_rule = _ref_gdr

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                q = self.q_proj(x).unsqueeze(2)
                k = self.k_proj(x).unsqueeze(2)
                v = self.v_proj(x).unsqueeze(2)
                out, _ = self.torch_chunk_gated_delta_rule(q, k, v, cu_seqlens=None, extra_unused=123)
                h = x + self.o_proj(out.squeeze(2))
                return h + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))

        class _GdnLM(nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(42)
                self.config = types.SimpleNamespace(model_type="qwen3_5")
                self.embed = nn.Embedding(64, 32)
                self.layers = nn.ModuleList([_GdnBlock(32), _GdnBlock(32)])
                self.lm_head = nn.Linear(32, 64, bias=False)
                parent = self

                class _Base(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.embed = parent.embed
                        self.layers = parent.layers

                    def forward(self, input_ids, use_cache=False):
                        h = self.embed(input_ids)
                        for blk in self.layers:
                            h = blk(h)
                        return types.SimpleNamespace(last_hidden_state=h)

                self.base_model = _Base()

            def get_output_embeddings(self):
                return self.lm_head

        base_m = _GdnLM()
        recipe = _make_recipe(pack=0)
        rows = _make_two_rows()

        # Run pure torch
        tj_ref, _ = _build_sandbox(base_m)
        st_ref = install_linear_attn(tj_ref, mode="torch", fla_chunk_fn=_mock_fla_gdr, require_cuda_for_fast=False)
        rep_ref = tj_ref.Replica("fake", "cpu", "float32", recipe, seed=3)
        rows_ref = copy.deepcopy(rows)
        tj_ref.score_old(rep_ref, rows_ref)
        ref_loss, _ = rep_ref.train_rows(rows_ref, len(rows_ref))
        ref_grads = {k: (v.lora_A.grad.clone(), v.lora_B.grad.clone()) for k, v in rep_ref.layers.items()}
        self.assertEqual(fla_called["n"], 0)
        self.assertGreater(st_ref.to_dict()["kernels_ran"].get("torch_chunk_gated_delta_rule", 0), 0)

        # Run fla
        tj_fla, _ = _build_sandbox(base_m)
        st_fla = install_linear_attn(tj_fla, mode="fla", fla_chunk_fn=_mock_fla_gdr, require_cuda_for_fast=False)
        rep_fla = tj_fla.Replica("fake", "cpu", "float32", recipe, seed=3)
        rows_fla = copy.deepcopy(rows)
        tj_fla.score_old(rep_fla, rows_fla)
        fla_loss, _ = rep_fla.train_rows(rows_fla, len(rows_fla))

        self.assertGreater(fla_called["n"], 0)
        self.assertAlmostEqual(fla_loss, ref_loss, places=6)
        for rf, rr in zip(rows_fla, rows_ref):
            self.assertLess((rf["old"] - rr["old"]).abs().max().item(), 1e-6)
        for name, layer in rep_fla.layers.items():
            rga, rgb = ref_grads[name]
            self.assertLess((layer.lora_A.grad - rga).abs().max().item(), 1e-6)
            self.assertLess((layer.lora_B.grad - rgb).abs().max().item(), 1e-6)

        meta = st_fla.to_dict()
        self.assertTrue(meta["active"])
        self.assertTrue(meta["applied"].startswith("fla"))
        self.assertGreater(meta["kernels_ran"].get("fla_chunk_gated_delta_rule", 0), 0)
        self.assertEqual(meta["kernels_ran"].get("torch_chunk_gated_delta_rule", 0), 0)


if __name__ == "__main__":
    unittest.main()
