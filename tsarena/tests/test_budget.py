import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "v2"), str(ROOT / "tsarena")]

from sn120_v2.params import Params, Recipe
from tsarena.budget import (
    OVER_BUDGET_REASON,
    batch_flops,
    budget_for_time,
    distribution_summary,
    estimate_lora_params,
    load_model_spec,
    pass_flops,
    reject_over_budget,
)
from tsarena.pod import profile_train
from tsarena.select import select


class WordTokenizer:
    """Deterministic whitespace tokenizer for synthetic unit tests."""

    unk_token_id = -1

    def convert_tokens_to_ids(self, token: str) -> int:
        return 99

    def apply_chat_template(self, messages, **_kwargs):
        return " ".join(m.get("content", "") for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1] * len(text.split())


def _write_safetensors_header_only(path: Path, tensors: dict[str, list[int]]) -> None:
    offset = 0
    header = {}
    for name, shape in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset]}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _qwen35_hybrid_config() -> dict:
    # 8-layer Qwen3.5-like hybrid: 6 linear_attention + 2 full_attention (interval 4)
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 1000,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_num_key_heads": 4,
            "linear_key_head_dim": 32,
            "linear_num_value_heads": 8,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "tie_word_embeddings": False,
        },
    }


def _make_seat(
    seats_dir: Path,
    name: str,
    pos: int,
    *,
    version: int = 3,
    groups=None,
    train=None,
    stages=None,
) -> Path:
    d = seats_dir / name
    d.mkdir(parents=True, exist_ok=True)
    hotkey = f"{name}_hotkey_12345"
    batch: dict = {"version": f"affine-batch-v{version}", "hotkey": hotkey}
    if train is not None:
        batch["train"] = train
    if version == 4:
        batch["stages"] = stages
    else:
        batch["groups"] = groups
    raw = json.dumps(batch).encode("utf-8")
    (d / "batch.json").write_bytes(raw)
    meta = {
        "uid": pos,
        "seat": name,
        "position": pos,
        "hotkey": hotkey,
        "batch_sha256": hashlib.sha256(raw).hexdigest(),
    }
    (d / "seat.json").write_text(json.dumps(meta))
    return d


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "config.json").write_text(json.dumps(_qwen35_hybrid_config()))
        self.seats = self.root / "seats"
        self.seats.mkdir()
        self.params = Params(min_signal_rollouts=2)
        self.tok = WordTokenizer()

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_model_spec_hybrid_and_safetensors(self):
        spec = load_model_spec(self.base)
        self.assertEqual(spec.param_source, "config")
        self.assertEqual(spec.n_full_attn, 2)
        self.assertEqual(spec.n_linear_attn, 6)
        self.assertEqual(spec.p_lm_head, 256 * 1000)
        self.assertGreater(spec.p_linear_attn_eq, 0)
        self.assertEqual(spec.full_attn_quad_coeff, 2 * 8 * 32)
        self.assertEqual(spec.active_params, spec.p_decoder + spec.p_lm_head)

        # Safetensors header counting excludes embeddings and vision weights, includes lm_head
        st_dir = self.root / "base_st"
        st_dir.mkdir()
        (st_dir / "config.json").write_text(json.dumps(_qwen35_hybrid_config()))
        _write_safetensors_header_only(
            st_dir / "model.safetensors",
            {
                "model.language_model.embed_tokens.weight": [1000, 256],
                "model.visual.patch_embed.weight": [512, 512],
                "model.language_model.layers.0.mlp.gate_proj.weight": [512, 256],
                "model.language_model.layers.0.input_layernorm.weight": [256],
                "lm_head.weight": [1000, 256],
            },
        )
        st_spec = load_model_spec(st_dir)
        self.assertEqual(st_spec.param_source, "safetensors")
        self.assertEqual(st_spec.p_decoder_weights, 512 * 256)
        self.assertEqual(st_spec.p_lm_head, 1000 * 256)

    def test_flat_minibatches_and_steps_multipliers(self):
        groups = [
            {
                "prompt": "solve x",
                "rollouts": [
                    {"output": " ".join(["tok"] * 20), "reward": 1.0},
                    {"output": " ".join(["tok"] * 20), "reward": 0.0},
                ],
            },
            {
                # Equal rewards -> advantage 0 -> filtered out by trainer
                "prompt": "zero signal",
                "rollouts": [
                    {"output": " ".join(["tok"] * 30), "reward": 1.0},
                    {"output": " ".join(["tok"] * 30), "reward": 1.0},
                ],
            },
        ]
        s_mb1 = _make_seat(self.seats, "mb1", 1, groups=groups, train={"steps": 1, "minibatches": 1})
        s_mb2 = _make_seat(self.seats, "mb2", 2, groups=groups, train={"steps": 1, "minibatches": 2})
        s_st2 = _make_seat(self.seats, "st2", 3, groups=groups, train={"steps": 2, "minibatches": 2})

        r1 = batch_flops(s_mb1, self.params, self.base, tokenizer=self.tok)
        r2 = batch_flops(s_mb2, self.params, self.base, tokenizer=self.tok)
        r3 = batch_flops(s_st2, self.params, self.base, tokenizer=self.tok)

        # Only the 2 active rows count (zero-signal prompt dropped)
        self.assertEqual(r1["active_rows"], 2)
        self.assertEqual(r1["flops_by_stage"][0]["score_old_passes"], 0)
        self.assertEqual(r2["flops_by_stage"][0]["score_old_passes"], 1)
        # minibatches > 1 adds score_old forward (~2P), increasing FLOPs over mb=1
        self.assertGreater(r2["flops"], r1["flops"])
        # steps=2 adds another full training pass (~4P)
        self.assertGreater(r3["flops"], r2["flops"])
        # weighted_tokens == flops / (6 * P)
        self.assertAlmostEqual(r2["weighted_tokens"], r2["flops"] / (6.0 * r2["active_params"]), places=6)

    def test_staged_v4_grpo_and_sft(self):
        groups = [
            {
                "prompt": "p1",
                "rollouts": [
                    {"output": " ".join(["a"] * 15), "reward": 1.0},
                    {"output": " ".join(["b"] * 15), "reward": 0.0},
                ],
            }
        ]
        sft = [{"prompt": "p2", "output": " ".join(["c"] * 10)}]
        seat = _make_seat(
            self.seats,
            "v4_mixed",
            1,
            version=4,
            train={"rank": 16, "alpha": 32},
            stages=[
                {"groups": groups, "train": {"steps": 1, "minibatches": 1}},
                {"sft": sft, "train": {"steps": 2}},
            ],
        )
        res = batch_flops(seat, self.params, self.base, tokenizer=self.tok)
        self.assertEqual(len(res["flops_by_stage"]), 2)
        st0, st1 = res["flops_by_stage"]
        # Staged GRPO always runs 1 score_old pass even with minibatches=1
        self.assertEqual(st0["score_old_passes"], 1)
        self.assertEqual(st0["grpo_rows"], 2)
        self.assertEqual(st0["forward_tokens"], st0["tokens"] * 2)  # steps(1) + score_old(1)
        # SFT stage has no score_old pass
        self.assertEqual(st1["sft_rows"], 1)
        self.assertEqual(st1["forward_tokens"], st1["tokens"] * 2)  # steps(2) only
        self.assertAlmostEqual(res["flops"], st0["flops"] + st1["flops"], places=6)

    def test_quadratic_full_attention_scaling(self):
        spec = load_model_spec(self.base)
        # Same total tokens (2048): 4 rows of 512 vs 1 row of 2048
        short_rows = [(512, 400)] * 4
        long_rows = [(2048, 1600)]
        f_short = pass_flops(spec, short_rows, mode="score_old")
        f_long = pass_flops(spec, long_rows, mode="score_old")
        self.assertEqual(f_short["tokens"], f_long["tokens"])
        self.assertEqual(f_long["seq_len_sq_sum"], 4 * f_short["seq_len_sq_sum"])
        self.assertEqual(f_long["full_attn_flops"], 4 * f_short["full_attn_flops"])
        self.assertEqual(f_long["decoder_flops"], f_short["decoder_flops"])
        self.assertGreater(f_long["total_flops"], f_short["total_flops"])

    def test_reject_over_budget_and_select_hook(self):
        small = _make_seat(
            self.seats,
            "small_seat",
            1,
            groups=[
                {
                    "prompt": "short",
                    "rollouts": [
                        {"output": " ".join(["x"] * 5), "reward": 1.0},
                        {"output": " ".join(["y"] * 5), "reward": 0.0},
                    ],
                }
            ],
        )
        big = _make_seat(
            self.seats,
            "big_seat",
            2,
            groups=[
                {
                    "prompt": "long",
                    "rollouts": [
                        {"output": " ".join(["x"] * 200), "reward": 1.0},
                        {"output": " ".join(["y"] * 200), "reward": 0.0},
                    ],
                }
            ],
        )
        r_small = batch_flops(small, self.params, self.base, tokenizer=self.tok)
        r_big = batch_flops(big, self.params, self.base, tokenizer=self.tok)
        midpoint = (r_small["weighted_tokens"] + r_big["weighted_tokens"]) / 2.0

        self.assertEqual(reject_over_budget(r_small, midpoint), (False, None))
        self.assertEqual(reject_over_budget(r_big, midpoint), (True, OVER_BUDGET_REASON))
        self.assertEqual(
            reject_over_budget(big, midpoint, params=self.params, base_dir=self.base, tokenizer=self.tok),
            (True, "over_compute_budget"),
        )

        out_dir = self.root / "selected"
        chosen = select(
            self.seats,
            2,
            self.params,
            out_dir,
            base_dir=self.base,
            max_weighted_tokens=midpoint,
            tokenizer=self.tok,
        )
        self.assertEqual([s["seat"] for s in chosen], ["small_seat"])
        sel_doc = json.loads((out_dir / "selection.json").read_text())
        self.assertTrue(
            any(s["seat"] == "big_seat" and s["reason"] == "over_compute_budget" for s in sel_doc["skipped"])
        )

    def test_cli_table_distribution_and_budget_fit(self):
        for idx, n_tok in enumerate((10, 40, 120), start=1):
            _make_seat(
                self.seats,
                f"seat_{idx}",
                idx,
                groups=[
                    {
                        "prompt": f"task {idx}",
                        "rollouts": [
                            {"output": " ".join(["w"] * n_tok), "reward": 1.0},
                            {"output": " ".join(["v"] * n_tok), "reward": 0.0},
                        ],
                    }
                ],
            )
        contract_path = self.root / "mining.json"
        contract_path.write_text(json.dumps({"min_signal_rollouts": 2}))
        env = dict(os.environ, PYTHONPATH=f"{ROOT / 'v2'}{os.pathsep}{ROOT / 'tsarena'}")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tsarena.budget",
                "--batches",
                str(self.seats),
                "--base",
                str(self.base),
                "--contract",
                str(contract_path),
                "--flops-per-s",
                "1e11",
                "--target-min",
                "0.01",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        out = proc.stdout
        self.assertIn("seat_1", out)
        self.assertIn("seat_3", out)
        self.assertIn("Weighted tokens distribution", out)
        self.assertIn("p50=", out)
        self.assertIn("p90=", out)
        self.assertIn("B =", out)

        # Also test --json mode and budget_for_time math
        proc_j = subprocess.run(
            [
                sys.executable,
                "-m",
                "tsarena.budget",
                "--batches",
                str(self.seats),
                "--base",
                str(self.base),
                "--contract",
                str(contract_path),
                "--flops-per-s",
                "1e11",
                "--target-min",
                "0.01",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        doc = json.loads(proc_j.stdout)
        self.assertEqual(doc["distribution_weighted_tokens"]["count"], 3)
        expected_b = budget_for_time(doc["active_params"], 1e11, 0.01)
        self.assertAlmostEqual(doc["budget_weighted_tokens"], expected_b, places=6)

    def test_profile_train_flop_count_flag_and_comparison(self):
        args = profile_train.parse_args(
            [
                "--batch",
                "/tmp/seat",
                "--base",
                "/tmp/base",
                "--contract",
                "/tmp/mining.json",
                "--out",
                "/tmp/out",
                "--flop-count",
                "--skip-timing",
            ]
        )
        self.assertTrue(args.flop_count)
        self.assertTrue(args.skip_timing)

        spec = load_model_spec(self.base)
        recipe = Recipe(rank=16, alpha=32)
        pairs = [(128, 100), (64, 50)]
        pred_s = pass_flops(spec, pairs, p_lora=estimate_lora_params(spec, recipe), mode="score_old")
        pred_t = pass_flops(
            spec, pairs, p_lora=estimate_lora_params(spec, recipe), mode="train", include_remat=True
        )
        # Simulate FlopCounterMode reporting 2x non-causal SDPA and missing custom Triton FLOPs
        score_comps = {
            "dense_matmul": pred_s["dense_matmul_flops"],
            "lm_head": pred_s["lm_head_flops"],
            "attention_quadratic": 2.0 * pred_s["full_attn_flops"],
            "lora": pred_s["lora_flops"],
        }
        train_comps = {
            "dense_matmul": pred_t["dense_matmul_flops"],
            "lm_head": pred_t["lm_head_flops"],
            "attention_quadratic": 2.0 * pred_t["full_attn_flops"],
            "lora": pred_t["lora_flops"],
        }
        measured_s = sum(score_comps.values())
        measured_t = sum(train_comps.values())
        cmp_doc = profile_train.build_flop_count_comparison(
            spec,
            pairs,
            recipe,
            measured_s,
            measured_t,
            custom_triton_used=True,
            score_components=score_comps,
            train_components=train_comps,
        )
        self.assertGreater(cmp_doc["score_old"]["analytical_triton_flops"], 0)
        self.assertEqual(cmp_doc["attention_convention"], "causal")
        self.assertGreater(cmp_doc["score_old"]["ratio_to_budget_raw"], 1.0)
        self.assertAlmostEqual(cmp_doc["score_old"]["ratio_to_budget_causal"], 1.0, places=3)
        self.assertAlmostEqual(cmp_doc["train_rows"]["ratio_to_budget_causal"], 1.0, places=3)
        table_names = [r["component"] for r in cmp_doc["train_rows"]["component_table"]]
        for expected_comp in ("dense_matmul", "lm_head", "attention_raw", "attention_causal", "lora", "fla_conv_analytic"):
            self.assertIn(expected_comp, table_names)

        # Verify _format_profile_txt handles --skip-timing (empty unprofiled/profiled) cleanly
        txt = profile_train._format_profile_txt(
            {
                "seat": "s0",
                "gpu": 0,
                "pack": 0,
                "total_tokens": 192,
                "output_tokens": 150,
                "rows": {"selected_rows": 2, "active_rows": 2, "row_lengths": [{"total_tokens": 128}, {"total_tokens": 64}]},
                "runtime": {
                    "torch_version": "2.13",
                    "transformers_version": "5.19",
                    "gpu": {"device_name": "B300", "total_memory_gib": 268.0, "cuda_version": "13.0"},
                    "matmul_precision": {"cuda_matmul_allow_tf32": False},
                    "attention_implementation": {"effective": "sdpa"},
                },
                "kernels": {"imports": {}, "resolved_bindings": {}},
                "unprofiled": {},
                "profiled": {},
                "flop_count": cmp_doc,
            },
            "",
            "",
        )
        self.assertIn("FLOP COUNT VALIDATION", txt)
        self.assertNotIn("TOP 40 OPS", txt)

    def test_flop_counter_train_fallback_to_profiler(self):
        import types
        from unittest.mock import patch

        class FakeTensor:
            def __init__(self, shape):
                self.shape = shape

        class FakeDispatchMode:
            def __init__(self):
                self._lazy_init_old_dispatch_mode_flags = True
            def __enter__(self):
                assert self._lazy_init_old_dispatch_mode_flags
                return self
            def __exit__(self, *args):
                return False

        class FakeFlopCounterMode(FakeDispatchMode):
            def __init__(self, mods=None, display=False, depth=2):
                super().__init__()
                self.mods = mods
                self.flop_counts = {"Global": {"aten.mm": 900_000.0, "aten._scaled_dot_product_flash_attention": 100_000.0}}
                self.parents = ["Global"]
            def get_total_flops(self):
                return 1_000_000.0

        class FakeEvt:
            def __init__(self, flops, is_cuda=False):
                self.key = "aten::mm"
                self.flops = flops
                self.device_type = "CUDA" if is_cuda else "CPU"

        class FakeProf:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def key_averages(self):
                return [FakeEvt(3_500_000.0, False), FakeEvt(999.0, True)]

        def fake_tree_map(fn, obj):
            if isinstance(obj, tuple):
                return tuple(fake_tree_map(fn, x) for x in obj)
            if isinstance(obj, list):
                return [fake_tree_map(fn, x) for x in obj]
            if isinstance(obj, dict):
                return {k: fake_tree_map(fn, v) for k, v in obj.items()}
            return fn(obj)

        class _FakePacket:
            def __str__(self):
                return "aten.mm"

        class _FakeFunc:
            def __init__(self, packet, out_shape):
                self._overloadpacket = packet
                self._out_shape = out_shape
            def __call__(self, *args, **kwargs):
                return FakeTensor(self._out_shape)

        fake_mm = _FakePacket()
        fake_flop_registry = {fake_mm: lambda a, b, out_val=None: 2 * a[0] * a[1] * b[1]}

        fake_torch = types.SimpleNamespace(
            Tensor=FakeTensor,
            cuda=types.SimpleNamespace(synchronize=lambda: None),
            utils=types.SimpleNamespace(
                _python_dispatch=types.SimpleNamespace(TorchDispatchMode=FakeDispatchMode),
                _pytree=types.SimpleNamespace(tree_map=fake_tree_map),
                flop_counter=types.SimpleNamespace(
                    FlopCounterMode=FakeFlopCounterMode,
                    flop_registry=fake_flop_registry,
                ),
            ),
            profiler=types.SimpleNamespace(
                ProfilerActivity=types.SimpleNamespace(CPU="CPU", CUDA="CUDA"),
                profile=lambda **kwargs: FakeProf(),
            ),
        )
        fake_replica = types.SimpleNamespace(weights=[])
        selected = [{"prompt_ids": [1, 2], "tokens": [3, 4, 5], "advantage": 1.0, "capped": False}]
        recipe = Recipe(rank=16, alpha=32)

        calls = {"train": 0}
        def score_fn(rep, rows):
            return None
        def train_fn(rep, rows, n):
            calls["train"] += 1
            if calls["train"] == 1:
                raise RuntimeError("A leaf node was passed to _will_engine_execute_node")
            return 0.5, 3

        patched_mods = {
            "torch.utils._python_dispatch": fake_torch.utils._python_dispatch,
            "torch.utils._pytree": fake_torch.utils._pytree,
            "torch.utils.flop_counter": fake_torch.utils.flop_counter,
        }
        with patch.dict(sys.modules, patched_mods):
            # Test op-only counter directly classifies lm_head / lora / dense_matmul
            op_fc = profile_train._make_op_only_flop_counter(fake_torch, vocab_size=1000, lora_rank=16)
            with op_fc:
                op_fc.__torch_dispatch__(
                    _FakeFunc(fake_mm, (4, 1000)),
                    (),
                    (FakeTensor((4, 256)), FakeTensor((256, 1000))),
                    {},
                )
                op_fc.__torch_dispatch__(
                    _FakeFunc(fake_mm, (4, 16)),
                    (),
                    (FakeTensor((4, 256)), FakeTensor((256, 16))),
                    {},
                )
            self.assertEqual(op_fc.component_flops["lm_head"], 2 * 4 * 256 * 1000)
            self.assertEqual(op_fc.component_flops["lora"], 2 * 4 * 256 * 16)

            rep, _, _ = profile_train._run_flop_counter_validation(
                fake_replica, selected, recipe, self.base, score_fn, train_fn, fake_torch, custom_triton_used=True
            )
        self.assertEqual(rep["score_old"]["method"], "flop_counter_mode")
        self.assertEqual(rep["score_old"]["measured_flop_counter_flops"], 1_000_000.0)
        self.assertEqual(rep["train_rows"]["method"], "torch_profiler_with_flops")
        self.assertEqual(rep["train_rows"]["measured_flop_counter_flops"], 3_500_000.0)
        self.assertIn("_will_engine_execute_node", rep["train_rows"]["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
