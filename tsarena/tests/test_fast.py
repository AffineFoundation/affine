"""CPU-only unit and parity tests for tsarena/tsarena/pod/fast/."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise unittest.SkipTest("torch not installed") from exc

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "v2", ROOT / "tsarena"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class TinyCausalAttn(nn.Module):
    def __init__(self, dim: int, n_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        if attention_mask is not None:
            # Build causal + key-padding additive mask.
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            key_pad = (attention_mask == 0)[:, None, None, :]
            mask = torch.zeros((b, 1, t, t), dtype=q.dtype, device=x.device)
            mask = mask.masked_fill(causal[None, None, :, :] | key_pad, float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(out)


class TinySwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyDecoderBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.input_layernorm = TinyRMSNorm(dim)
        self.self_attn = TinyCausalAttn(dim)
        self.post_attention_layernorm = TinyRMSNorm(dim)
        self.mlp = TinySwiGLUMLP(dim, hidden_dim)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class TinyCausalBase(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16, hidden_dim: int = 32, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([TinyDecoderBlock(dim, hidden_dim) for _ in range(n_layers)])
        self.norm = TinyRMSNorm(dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16, hidden_dim: int = 32, n_layers: int = 2, seed: int = 123):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(model_type="qwen3_5", _attn_implementation="sdpa")
        self.base_model = TinyCausalBase(vocab=vocab, dim=dim, hidden_dim=hidden_dim, n_layers=n_layers)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head


def _make_recipe(pack: int = 0):
    from sn120_v2.params import Recipe

    return Recipe(
        rank=4,
        alpha=8,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        lora_lr=1e-4,
        adam_eps=1e-8,
        steps=1,
        minibatches=1,
        group_size=2,
        sample_temperature=1.0,
        max_grad_norm=1.0,
        global_norm_cap=1.0,
        support_top_k=32,
        support_top_p=0.95,
        ppo_clip=0.2,
        dual_clip=3.0,
        derail_window=4,
        derail_threshold=-10.0,
        derail_tail=2,
        pack=pack,
        pack_max_tokens=128,
    )


def _make_two_rows() -> list[dict]:
    # Two rows of distinct lengths (total 13 and 21 tokens) so bucketing pads both.
    return [
        {
            "prompt_ids": [1, 2, 3, 4, 5],
            "tokens": [6, 7, 8, 9, 10, 11, 12, 13],
            "capped": False,
            "truncated": False,
            "advantage": 1.0,
        },
        {
            "prompt_ids": [1, 2, 3, 4, 5, 6, 7],
            "tokens": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            "capped": False,
            "truncated": False,
            "advantage": -1.0,
        },
    ]


def _make_sandbox_modules(base_model: TinyCausalLM, dtype: torch.dtype = torch.float32):
    """Build isolated copies of v2 train_job & packing modules bound to ``base_model``."""
    from sn120_v2.gpu import packing as real_packing
    from sn120_v2.gpu import train_job as real_tj

    # Create fresh subclasses / namespaces so monkeypatching in one test never leaks to another.
    class LocalReplay(real_tj.Replay):
        pass

    class LocalReplica(real_tj.Replica):
        pass

    def local_load_head(_base_dir: str, _dtype: str):
        return copy.deepcopy(base_model).to(dtype=dtype)

    tj = types.SimpleNamespace(
        Replica=LocalReplica,
        Replay=LocalReplay,
        LoraLinear=real_tj.LoraLinear,
        add_lora=real_tj.add_lora,
        keep_one_graph=real_tj.keep_one_graph,
        load_head=local_load_head,
        token_scores=real_tj.token_scores,
        ppo_loss=real_tj.ppo_loss,
        score_old=real_tj.score_old,
        bring=real_tj.bring,
        one_thread_in_the_tuner=lambda: None,
    )

    # Bind Replica.__init__ to call tj.load_head and tj.add_lora (mirroring v2/train_job.py).
    def replica_init(self, base_dir: str, device: str, dtype_str: str, recipe, seed: int):
        self.model = tj.load_head(base_dir, dtype_str).to(device).eval().requires_grad_(False)
        self.device = device
        self.recipe = recipe
        self.layers = tj.add_lora(self.model, recipe, seed)
        self.weights = [w for layer in self.layers.values() for w in (layer.lora_A, layer.lora_B)]
        # Use LocalReplay via local keep_one_graph.
        lora_ids = {id(layer) for layer in self.layers.values()}
        for stack in self.model.modules():
            if isinstance(stack, nn.ModuleList) and any(id(m) in lora_ids for m in stack.modules()):
                for block in stack:
                    orig_fwd = block.forward
                    weights = [
                        w
                        for mod in block.modules()
                        if isinstance(mod, real_tj.LoraLinear)
                        for w in (mod.lora_A, mod.lora_B)
                    ]

                    def _make_replayed(fwd, ws):
                        def replayed(hidden_states, *args, **kwargs):
                            if not torch.is_grad_enabled() or not (ws or hidden_states.requires_grad):
                                return fwd(hidden_states, *args, **kwargs)
                            return tj.Replay.apply(lambda h: fwd(h, *args, **kwargs), hidden_states, *ws)

                        return replayed

                    block.forward = _make_replayed(orig_fwd, weights)

    LocalReplica.__init__ = replica_init

    # Isolated packing namespace delegating to tj.
    pack = types.SimpleNamespace(
        hidden_batch=real_packing.hidden_batch,
        score_old=real_packing.score_old,
        train_rows=real_packing.train_rows,
        packed_rows=real_packing.packed_rows,
        token_scores=real_tj.token_scores,
    )
    return tj, pack


def _run_two_row_step(tj, pack, recipe, rows, dtype_str: str = "float32", seed: int = 7):
    """Run score_old + 1 GRPO update step on 2 rows and return (rows_with_old, lora_state, loss)."""
    rows = copy.deepcopy(rows)
    torch.manual_seed(seed)
    rep = tj.Replica("fake_base", "cpu", dtype_str, recipe, seed)
    opt = torch.optim.Adam(rep.weights, lr=recipe.lora_lr, eps=recipe.adam_eps)

    if recipe.pack:
        # Use local hidden_batch via pack.hidden_batch.
        for batch in [rows]:
            hidden = pack.hidden_batch(rep, [r["prompt_ids"] + r["tokens"] for r in batch])
            for b, row in enumerate(batch):
                start, n = len(row["prompt_ids"]) - 1, len(row["tokens"])
                targets = torch.tensor(row["tokens"], device=rep.device)
                with torch.no_grad():
                    log_p, old_q, mask = tj.token_scores(
                        rep.model.get_output_embeddings()(hidden[b, start : start + n]), targets, recipe
                    )
                row["log_p"], row["old"], row["mask"], row["count"] = log_p, old_q, mask, int(mask.sum())
        # Forward + backward packed
        hidden = pack.hidden_batch(rep, [r["prompt_ids"] + r["tokens"] for r in rows])
        grad = torch.zeros_like(hidden)
        loss = 0.0
        head = rep.model.get_output_embeddings()
        for b, row in enumerate(rows):
            start, n = len(row["prompt_ids"]) - 1, len(row["tokens"])
            targets = torch.tensor(row["tokens"], device=rep.device)
            leaf = hidden[b, start : start + n].detach().requires_grad_(True)
            _, log_q, inside = tj.token_scores(head(leaf), targets, recipe)
            token_loss = tj.ppo_loss(log_q, row["old"], row["advantage"], recipe)
            part = (token_loss * (row["mask"] & inside)).sum() / (row["count"] * len(rows))
            part.backward()
            loss += float(part.detach())
            grad[b, start : start + n] = leaf.grad
        hidden.backward(grad)
    else:
        tj.score_old(rep, rows)
        loss, _ = rep.train_rows(rows, len(rows))

    torch.nn.utils.clip_grad_norm_(rep.weights, recipe.max_grad_norm)
    opt.step()
    opt.zero_grad(set_to_none=True)

    lora_state = {
        f"{path}.{name}": w.detach().clone().float()
        for path, layer in rep.layers.items()
        for name, w in (("lora_A", layer.lora_A), ("lora_B", layer.lora_B))
    }
    return rows, lora_state, loss


class TestFastBucketing(unittest.TestCase):
    def test_bucket_length_and_enumerate(self):
        from tsarena.pod.fast.bucketing import bucket_length, enumerate_buckets, parse_bucket_spec

        self.assertIsNone(parse_bucket_spec("off"))
        self.assertIsNone(parse_bucket_spec("none"))
        self.assertIsNone(parse_bucket_spec(""))
        self.assertEqual(parse_bucket_spec("2048"), "2048")

        self.assertEqual(bucket_length(1, "2048"), 2048)
        self.assertEqual(bucket_length(2048, "2048"), 2048)
        self.assertEqual(bucket_length(2049, "2048"), 4096)
        self.assertEqual(bucket_length(35000, "step:4096"), 36864)

        g1 = bucket_length(2000, "geom")
        g2 = bucket_length(2049, "geom")
        self.assertEqual(g1, 2048)
        self.assertGreater(g2, g1)
        self.assertEqual(g2 % 256, 0)

        self.assertEqual(bucket_length(15, "list:16,32,64"), 16)
        self.assertEqual(bucket_length(33, "list:16,32,64"), 64)
        self.assertEqual(bucket_length(65, "list:16,32,64"), 2048)

        buckets = enumerate_buckets("2048", min_len=2048, max_len=8192)
        self.assertEqual(buckets, [2048, 4096, 6144, 8192])

        geom_buckets = enumerate_buckets("geom:2048:1.5:256", min_len=2048, max_len=10000)
        self.assertEqual(geom_buckets[0], 2048)
        self.assertTrue(all(a < b for a, b in zip(geom_buckets, geom_buckets[1:])))
        self.assertGreaterEqual(geom_buckets[-1], 10000)

        with self.assertRaises(ValueError):
            bucket_length(10, "invalid_spec")

    def test_bucketing_logprob_and_lora_parity_fp32_and_bf16(self):
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.fast.bench import compare_lora_tensors

        base_model = TinyCausalLM(seed=42)
        rows = _make_two_rows()
        recipe = _make_recipe(pack=0)

        for dtype, dtype_str, logp_tol, lora_tol in (
            (torch.float32, "float32", 1e-5, 1e-6),
            (torch.bfloat16, "bfloat16", 2e-2, 2e-3),
        ):
            for mask_mode in ("causal", "explicit"):
                tj_base, pk_base = _make_sandbox_modules(base_model, dtype=dtype)
                base_rows, base_lora, base_loss = _run_two_row_step(
                    tj_base, pk_base, recipe, rows, dtype_str=dtype_str
                )

                tj_fast, pk_fast = _make_sandbox_modules(base_model, dtype=dtype)
                cfg = FastConfig(bucket="16", bucket_mask=mask_mode)
                rt = apply_fast_patches(cfg, tj_fast, packing_mod=pk_fast)
                fast_rows, fast_lora, fast_loss = _run_two_row_step(
                    tj_fast, pk_fast, recipe, rows, dtype_str=dtype_str
                )

                # Verify identical logprobs (old q) and support masks on both rows.
                for r_b, r_f in zip(base_rows, fast_rows):
                    max_q_diff = float((r_f["old"].float() - r_b["old"].float()).abs().max().item())
                    self.assertLessEqual(max_q_diff, logp_tol, f"dtype={dtype_str} mask={mask_mode}")
                    self.assertTrue(torch.equal(r_b["mask"], r_f["mask"]))

                # Verify LoRA update equivalence.
                diff = compare_lora_tensors(base_lora, fast_lora)
                self.assertLessEqual(
                    diff["max_abs_delta_lora"],
                    lora_tol,
                    f"dtype={dtype_str} mask={mask_mode} diff={diff}",
                )
                self.assertAlmostEqual(base_loss, fast_loss, delta=logp_tol)

                # Verify bucket stats recorded padded lengths (13->16, 21->32) twice (score_old + train).
                st = rt.bucket_stats.to_dict()
                self.assertEqual(st["calls"], 4)
                self.assertEqual(st["histogram"], {"16": 2, "32": 2})

    def test_bucketing_packed_parity(self):
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.fast.bench import compare_lora_tensors

        base_model = TinyCausalLM(seed=42)
        rows = _make_two_rows()
        recipe = _make_recipe(pack=1)

        tj_base, pk_base = _make_sandbox_modules(base_model, dtype=torch.float32)
        _, base_lora, _ = _run_two_row_step(tj_base, pk_base, recipe, rows)

        tj_fast, pk_fast = _make_sandbox_modules(base_model, dtype=torch.float32)
        cfg = FastConfig(bucket="16", bucket_mask="causal")
        rt = apply_fast_patches(cfg, tj_fast, packing_mod=pk_fast)
        _, fast_lora, _ = _run_two_row_step(tj_fast, pk_fast, recipe, rows)

        diff = compare_lora_tensors(base_lora, fast_lora)
        self.assertLessEqual(diff["max_abs_delta_lora"], 1e-6)
        self.assertEqual(rt.bucket_stats.to_dict()["histogram"], {"32": 2})


class TestFastCaches(unittest.TestCase):
    def test_shared_cache_env_and_autotuner_disk_persistence(self):
        from tsarena.pod.fast.caches import build_shared_cache_env, install_autotune_disk_cache

        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "fast-shared"
            env = build_shared_cache_env(cache_root)
            self.assertEqual(env["TRITON_CACHE_DIR"], str(cache_root / "triton"))
            self.assertEqual(env["TRITON_CACHE_AUTOTUNING"], "1")
            self.assertEqual(env["TORCHINDUCTOR_CACHE_DIR"], str(cache_root / "inductor"))
            self.assertEqual(env["TORCHINDUCTOR_FX_GRAPH_CACHE"], "1")
            self.assertEqual(env["TORCHINDUCTOR_AUTOGRAD_CACHE"], "1")
            self.assertEqual(env["FLA_CACHE_DIR"], str(cache_root / "fla"))
            for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLA_CACHE_DIR", "TSARENA_FAST_AUTOTUNE_CACHE_DIR"):
                self.assertTrue(Path(env[k]).is_dir())

            # Fake Triton Config + Autotuner to verify disk persistence across instances/processes.
            class FakeConfig:
                def __init__(self, block_t: int, num_warps: int = 4, num_stages: int = 2):
                    self.kwargs = {"BLOCK_T": block_t}
                    self.num_warps = num_warps
                    self.num_stages = num_stages

            def fake_kernel():
                pass

            tune_calls = [0]

            class FakeAutotuner:
                def __init__(self):
                    self.fn = fake_kernel
                    self.keys = ("T",)
                    self.configs = [FakeConfig(64, 4, 2), FakeConfig(128, 8, 3)]
                    self.cache = {}

                def run(self, T: int):
                    key = (T,)
                    if key not in self.cache:
                        tune_calls[0] += 1
                        self.cache[key] = self.configs[1]
                    return self.cache[key]

            disk_cache = install_autotune_disk_cache(cache_root, tuner_cls=FakeAutotuner)
            self.assertTrue(disk_cache.active)

            # First "process": cache miss -> autotunes and saves to disk.
            t1 = FakeAutotuner()
            cfg1 = t1.run(4096)
            self.assertEqual(cfg1.kwargs["BLOCK_T"], 128)
            self.assertEqual(tune_calls[0], 1)
            self.assertEqual(disk_cache.saved_keys, 1)

            # Second "process": fresh Autotuner instance hydrates from disk -> 0 autotune calls!
            t2 = FakeAutotuner()
            cfg2 = t2.run(4096)
            self.assertEqual(cfg2.kwargs["BLOCK_T"], 128)
            self.assertEqual(tune_calls[0], 1)
            self.assertEqual(disk_cache.hydrated_keys, 1)


class TestFastFusion(unittest.TestCase):
    def test_compile_blocks_and_compile_all_parity(self):
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.fast.bench import compare_lora_tensors

        base_model = TinyCausalLM(seed=42)
        rows = _make_two_rows()
        recipe = _make_recipe(pack=0)

        tj_base, pk_base = _make_sandbox_modules(base_model, dtype=torch.float32)
        _, base_lora, _ = _run_two_row_step(tj_base, pk_base, recipe, rows)

        for mode in ("compile-blocks", "compile-all", "auto"):
            compiled_calls = [0]

            def fake_compile(fn):
                def wrapped(*args, **kwargs):
                    compiled_calls[0] += 1
                    return fn(*args, **kwargs)

                return wrapped

            tj_fast, pk_fast = _make_sandbox_modules(base_model, dtype=torch.float32)
            cfg = FastConfig(fusion=mode)
            rt = apply_fast_patches(cfg, tj_fast, packing_mod=pk_fast, compile_fn=fake_compile)
            _, fast_lora, _ = _run_two_row_step(tj_fast, pk_fast, recipe, rows)

            diff = compare_lora_tensors(base_lora, fast_lora)
            self.assertLessEqual(diff["max_abs_delta_lora"], 1e-6, f"mode={mode} diff={diff}")
            self.assertGreater(compiled_calls[0], 0)
            self.assertEqual(rt.fusion_status.compiled_mlps, 2)
            self.assertEqual(rt.fusion_status.compiled_norms, 5)  # 2*2 block norms + 1 final norm
            if mode == "compile-all":
                self.assertTrue(rt.fusion_status.compiled_token_scores)

    def test_liger_mode_raises_when_unavailable(self):
        from tsarena.pod.fast import FastConfig, apply_fast_patches, probe_liger_support

        if probe_liger_support()["installed"]:
            self.skipTest("liger_kernel is installed in this environment")
        base_model = TinyCausalLM(seed=42)
        tj_fast, pk_fast = _make_sandbox_modules(base_model, dtype=torch.float32)
        apply_fast_patches(FastConfig(fusion="liger"), tj_fast, packing_mod=pk_fast)
        with self.assertRaises(RuntimeError):
            tj_fast.Replica("fake_base", "cpu", "float32", _make_recipe(), 0)


class TestFastAttention(unittest.TestCase):
    def test_probe_and_resolve_auto_backend(self):
        from tsarena.pod.fast.attention import parse_attn_backend, probe_attention_backends, resolve_auto_backend

        probe = probe_attention_backends()
        self.assertIn("cuda_available", probe)
        self.assertIn("sdpa_flags", probe)
        self.assertIn("sdpa_default_choice", probe)

        self.assertEqual(parse_attn_backend("cudnn"), "sdpa_cudnn")
        self.assertEqual(parse_attn_backend("fa2"), "flash_attention_2")
        self.assertEqual(parse_attn_backend("fa3"), "flash_attention_3")

        # Hardware auto-selection logic.
        self.assertEqual(resolve_auto_backend({"cuda_available": False}), "sdpa_math")
        self.assertEqual(
            resolve_auto_backend({"cuda_available": True, "flash_attn_3_available": True}),
            "flash_attention_3",
        )
        self.assertEqual(
            resolve_auto_backend(
                {
                    "cuda_available": True,
                    "flash_attn_3_available": False,
                    "cuda_capability": [10, 0],
                    "sdpa_flags": {"cudnn": True, "flash": True},
                }
            ),
            "sdpa_cudnn",
        )
        self.assertEqual(
            resolve_auto_backend(
                {
                    "cuda_available": True,
                    "flash_attn_3_available": False,
                    "cuda_capability": [8, 0],
                    "flash_attn_version": "2.7.0",
                    "sdpa_flags": {"cudnn": True, "flash": True},
                }
            ),
            "flash_attention_2",
        )

    def test_sdpa_math_parity(self):
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.fast.bench import compare_lora_tensors

        base_model = TinyCausalLM(seed=42)
        rows = _make_two_rows()
        recipe = _make_recipe(pack=0)

        tj_base, pk_base = _make_sandbox_modules(base_model, dtype=torch.float32)
        _, base_lora, _ = _run_two_row_step(tj_base, pk_base, recipe, rows)

        tj_fast, pk_fast = _make_sandbox_modules(base_model, dtype=torch.float32)
        rt = apply_fast_patches(FastConfig(attn="sdpa_math"), tj_fast, packing_mod=pk_fast)
        _, fast_lora, _ = _run_two_row_step(tj_fast, pk_fast, recipe, rows)

        self.assertEqual(rt.attention_status.applied, "sdpa_math")
        diff = compare_lora_tensors(base_lora, fast_lora)
        self.assertLessEqual(diff["max_abs_delta_lora"], 1e-6)


class TestFastIntegrationAndWarm(unittest.TestCase):
    def test_warm_buckets_on_cpu(self):
        from tsarena.pod.fast import FastConfig
        from tsarena.pod.fast.warm import resolve_warm_buckets, warm_buckets

        self.assertEqual(resolve_warm_buckets(bucket_spec="2048", min_len=2048, max_len=6144), [2048, 4096, 6144])
        self.assertEqual(resolve_warm_buckets(bucket_spec="off", buckets_csv="32,16,32"), [16, 32])

        base_model = TinyCausalLM(seed=42)
        tj, pk = _make_sandbox_modules(base_model, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FastConfig(bucket="16", shared_cache=True, cache_dir=Path(tmp) / "cache", attn="sdpa_math")
            res = warm_buckets(
                base_dir="fake_base",
                buckets=[16, 32],
                fast_config=cfg,
                device="cpu",
                dtype="float32",
                rank=4,
                alpha=8,
                train_job_mod=tj,
                packing_mod=pk,
            )
            self.assertEqual([b["length"] for b in res["buckets"]], [16, 32])
            self.assertEqual(res["fast"]["bucketing"]["histogram"], {"16": 2, "32": 2})

    def test_all_flags_with_persistent_cache_and_train_wrap_telemetry(self):
        from tsarena.pod import train_wrap
        from tsarena.pod.fast import FastConfig, apply_fast_patches
        from tsarena.pod.fast.bench import compare_lora_tensors, format_bench_summary, summarize_pass

        base_model = TinyCausalLM(seed=42)
        rows = _make_two_rows()
        recipe = _make_recipe(pack=0)

        # Baseline fresh run.
        tj_base, pk_base = _make_sandbox_modules(base_model, dtype=torch.float32)
        _, base_lora, _ = _run_two_row_step(tj_base, pk_base, recipe, rows)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = FastConfig(
                bucket="16",
                bucket_mask="causal",
                shared_cache=True,
                cache_dir=tmp_path / "shared",
                fusion="compile-blocks",
                attn="sdpa_math",
            )
            tj_fast, pk_fast = _make_sandbox_modules(base_model, dtype=torch.float32)
            # Apply fast patches BEFORE PersistentModelCache and train_wrap (same order as train_wrap.py).
            fast_rt = apply_fast_patches(
                cfg, tj_fast, packing_mod=pk_fast, compile_fn=lambda fn: fn
            )
            pcache = train_wrap.PersistentModelCache()
            pcache.install(tj_fast)

            prog_path_1 = tmp_path / "job1" / "progress.jsonl"
            prog_path_2 = tmp_path / "job2" / "progress.jsonl"
            active_tracker = [train_wrap.ProgressTracker(prog_path_1, interval_s=0.0, mem_fn=lambda: 0)]
            train_wrap.install_patches(lambda: active_tracker[0], tj_fast, packing_mod=pk_fast)

            # Job 1 (cold load).
            pcache.begin_job()
            _, lora_1, _ = _run_two_row_step(tj_fast, pk_fast, recipe, rows)
            fast_rt.write_meta(tmp_path / "job1" / "fast_meta.json")

            # Job 2 (reused frozen head in persistent cache, stripped LoRA & re-applied fusion).
            active_tracker[0] = train_wrap.ProgressTracker(prog_path_2, interval_s=0.0, mem_fn=lambda: 0)
            pcache.begin_job()
            _, lora_2, _ = _run_two_row_step(tj_fast, pk_fast, recipe, rows)

            d1 = compare_lora_tensors(base_lora, lora_1)
            d2 = compare_lora_tensors(base_lora, lora_2)
            self.assertLessEqual(d1["max_abs_delta_lora"], 1e-6)
            self.assertLessEqual(d2["max_abs_delta_lora"], 1e-6)

            # Verify train_wrap counted REAL tokens (13 + 21 = 34), NOT padded bucket tokens (16 + 32 = 48)!
            recs = [json.loads(line) for line in prog_path_1.read_text().splitlines()]
            score_ends = [r for r in recs if r["event"] == "end" and r["phase"] == "score_old"]
            self.assertEqual(score_ends[0]["tokens_done"], 34)

            # Verify bench summary helpers.
            (tmp_path / "job1" / "report.json").write_text(json.dumps({"status": "ok", "rows": 2, "step_norm": 0.1}))
            summary = summarize_pass(tmp_path / "job1", elapsed_s=1.23)
            self.assertEqual(summary["score_old_tokens"], 34)
            self.assertIsNotNone(summary["fast_meta"])
            txt = format_bench_summary(
                {
                    "seat": "seat-197",
                    "gpus": [0],
                    "rows_limit": 2,
                    "fast_config": cfg.to_dict(),
                    "first_pass": summary,
                    "parity": {**d1, "step_norm_abs_diff": 0.0, "ok": True},
                }
            )
            self.assertIn("first_pass (fresh):", txt)
            self.assertIn("max_|delta_LoRA|", txt)

    def test_fast_config_cli_and_env_roundtrip(self):
        from tsarena.pod import run_pod
        from tsarena.pod.fast import FastConfig

        parser = run_pod._build_arena_parser()
        # Defaults: all fast flags off.
        a_default = parser.parse_args(
            ["--base", "b", "--master", "m", "--out", "o", "--batches", "ba", "--tasks", "t", "--contract", "c"]
        )
        cfg_default = FastConfig.from_args(a_default)
        self.assertFalse(cfg_default.is_enabled())
        self.assertEqual(cfg_default.to_env(), {})

        with tempfile.TemporaryDirectory() as tmp:
            a_on = parser.parse_args(
                [
                    "--base", "b", "--master", "m", "--out", "o",
                    "--batches", "ba", "--tasks", "t", "--contract", "c",
                    "--fast-bucket", "geom:2048:1.25",
                    "--fast-bucket-mask", "explicit",
                    "--fast-shared-cache",
                    "--fast-cache-dir", tmp,
                    "--fast-fusion", "auto",
                    "--fast-attn", "cudnn",
                ]
            )
            cfg_on = FastConfig.from_args(a_on)
            self.assertTrue(cfg_on.is_enabled())
            env = cfg_on.to_env()
            cfg_rt = FastConfig.from_env(env)
            self.assertEqual(cfg_on, cfg_rt)


if __name__ == "__main__":
    unittest.main()
