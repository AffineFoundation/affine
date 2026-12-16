"""CPU-only unit tests for tsarena/tsarena/pod/add_mtp.py and spec_bench.py."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("torch not installed") from exc

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "v2", ROOT / "tsarena"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _tensor_to_raw(t: torch.Tensor) -> tuple[str, list[int], bytes]:
    dtype_map = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
    }
    raw = t.contiguous().view(torch.uint8).numpy().tobytes()
    return dtype_map[t.dtype], list(t.shape), raw


class TestAddMtp(unittest.TestCase):
    def test_range_math_and_overlay_end_to_end(self):
        from safetensors.torch import load_file
        from tsarena.pod.add_mtp import (
            add_mtp_to_base,
            encode_safetensors,
            parse_safetensors_header,
            parse_safetensors_header_len,
            plan_shard_ranges,
        )

        hidden, inter, n_heads, n_kv, head_dim = 16, 32, 4, 2, 4
        base_config = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": head_dim,
                "mtp_num_hidden_layers": 1,
            },
        }

        torch.manual_seed(0)
        # 15 MTP tensors matching Qwen3.5-9B layout across two upstream shards, plus large non-MTP filler tensors.
        mtp_tensors = {
            "mtp.fc.weight": torch.randn(hidden, 2 * hidden, dtype=torch.bfloat16),
            "mtp.pre_fc_norm_embedding.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "mtp.pre_fc_norm_hidden.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "mtp.norm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "mtp.layers.0.input_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "mtp.layers.0.post_attention_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.q_proj.weight": torch.randn(2 * n_heads * head_dim, hidden, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.k_proj.weight": torch.randn(n_kv * head_dim, hidden, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.v_proj.weight": torch.randn(n_kv * head_dim, hidden, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.o_proj.weight": torch.randn(hidden, n_heads * head_dim, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.q_norm.weight": torch.randn(head_dim, dtype=torch.bfloat16),
            "mtp.layers.0.self_attn.k_norm.weight": torch.randn(head_dim, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
            "mtp.layers.0.mlp.down_proj.weight": torch.randn(hidden, inter, dtype=torch.bfloat16),
        }
        names = sorted(mtp_tensors.keys())
        shard1_names = names[:7]
        shard2_names = names[7:]

        # Add big non-MTP filler tensors so we can assert we NEVER download the full shards.
        shard1_dict = {
            "model.filler_a.weight": _tensor_to_raw(torch.zeros(256, 256, dtype=torch.bfloat16)),
            **{k: _tensor_to_raw(mtp_tensors[k]) for k in shard1_names},
        }
        shard2_dict = {
            "model.filler_b.weight": _tensor_to_raw(torch.zeros(256, 256, dtype=torch.bfloat16)),
            **{k: _tensor_to_raw(mtp_tensors[k]) for k in shard2_names},
        }
        shard1_bytes = encode_safetensors(shard1_dict)
        shard2_bytes = encode_safetensors(shard2_dict)

        # Direct unit check of header parsing & range math on shard1.
        hlen1 = parse_safetensors_header_len(shard1_bytes[:8])
        hdr1 = parse_safetensors_header(shard1_bytes[8 : 8 + hlen1])
        ranges1 = plan_shard_ranges(hdr1, hlen1, shard1_names)
        self.assertEqual(len(ranges1), len(shard1_names))
        for item in ranges1:
            sliced = shard1_bytes[item["abs_start"] : item["abs_end"] + 1]
            self.assertEqual(sliced, shard1_dict[item["name"]][2])

        upstream_index = {
            "metadata": {"total_size": len(shard1_bytes) + len(shard2_bytes)},
            "weight_map": {
                "model.filler_a.weight": "model-00001-of-00002.safetensors",
                "model.filler_b.weight": "model-00002-of-00002.safetensors",
                **{k: "model-00001-of-00002.safetensors" for k in shard1_names},
                **{k: "model-00002-of-00002.safetensors" for k in shard2_names},
            },
        }
        remote_files = {
            "model.safetensors.index.json": json.dumps(upstream_index).encode("utf-8"),
            "model-00001-of-00002.safetensors": shard1_bytes,
            "model-00002-of-00002.safetensors": shard2_bytes,
        }

        range_calls: list[tuple[str, tuple[int, int] | None]] = []

        def fake_fetch(url: str, *, byte_range=None, timeout=120.0) -> bytes:
            fname = url.rsplit("/", 1)[-1]
            range_calls.append((fname, byte_range))
            blob = remote_files[fname]
            if byte_range is None:
                if fname.endswith(".safetensors"):
                    raise AssertionError("full shard download is forbidden!")
                return blob
            s, e = byte_range
            return blob[s : e + 1]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            out = Path(tmp) / "out"
            base.mkdir()
            (base / "config.json").write_text(json.dumps(base_config), encoding="utf-8")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "model-00001-of-00001.safetensors").write_bytes(b"base-shard")
            (base / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 1000},
                        "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
                    }
                ),
                encoding="utf-8",
            )

            res = add_mtp_to_base(base, out, fetch_fn=fake_fetch)
            self.assertEqual(res["num_tensors"], 15)
            # Total bytes fetched via Range requests must be tiny compared to the 2x128KiB filler shards.
            self.assertLess(res["total_range_bytes"], len(shard1_bytes) + len(shard2_bytes) - 200_000)

            # Verify OUT symlinks and real files.
            self.assertTrue((out / "config.json").is_symlink())
            self.assertTrue((out / "tokenizer.json").is_symlink())
            self.assertTrue((out / "model-00001-of-00001.safetensors").is_symlink())
            self.assertFalse((out / "mtp.safetensors").is_symlink())
            self.assertFalse((out / "model.safetensors.index.json").is_symlink())

            # Verify SHA-256 and loadable safetensors parity.
            actual_sha = hashlib.sha256((out / "mtp.safetensors").read_bytes()).hexdigest()
            self.assertEqual(res["sha256"], actual_sha)
            loaded = load_file(str(out / "mtp.safetensors"), device="cpu")
            self.assertEqual(set(loaded.keys()), set(mtp_tensors.keys()))
            for k, expected in mtp_tensors.items():
                self.assertEqual(loaded[k].dtype, expected.dtype)
                self.assertEqual(list(loaded[k].shape), list(expected.shape))
                self.assertTrue(torch.equal(loaded[k], expected))

            # Verify updated index.json.
            out_idx = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(out_idx["weight_map"]["model.embed_tokens.weight"], "model-00001-of-00001.safetensors")
            for k in mtp_tensors:
                self.assertEqual(out_idx["weight_map"][k], "mtp.safetensors")
            self.assertEqual(out_idx["metadata"]["total_size"], 1000 + res["mtp_data_bytes"])

    def test_verify_mtp_shapes_rejects_mismatch(self):
        from tsarena.pod.add_mtp import verify_mtp_shapes

        cfg = {"text_config": {"hidden_size": 4096, "intermediate_size": 12288, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256}}
        # Valid minimal check.
        verify_mtp_shapes({"mtp.fc.weight": ("BF16", [4096, 8192])}, cfg)

        # Wrong mtp.fc shape.
        with self.assertRaises(ValueError):
            verify_mtp_shapes({"mtp.fc.weight": ("BF16", [4096, 4096])}, cfg)

        # Missing mtp.fc.weight.
        with self.assertRaises(ValueError):
            verify_mtp_shapes({"mtp.norm.weight": ("BF16", [4096])}, cfg)

        # Wrong down_proj shape.
        with self.assertRaises(ValueError):
            verify_mtp_shapes(
                {
                    "mtp.fc.weight": ("BF16", [4096, 8192]),
                    "mtp.layers.0.mlp.down_proj.weight": ("BF16", [4096, 9999]),
                },
                cfg,
            )


class TestSpecBench(unittest.TestCase):
    def test_parse_spec_flag_and_server_argv(self):
        from sn120_v2.params import Params
        from tsarena.pod import run_pod
        from tsarena.pod.spec_bench import parse_batch_schedule, parse_spec_flag

        self.assertIsNone(parse_spec_flag("off"))
        self.assertIsNone(parse_spec_flag("none"))
        self.assertIsNone(parse_spec_flag(None))

        self.assertEqual(parse_spec_flag("mtp:3"), {"method": "qwen3_5_mtp", "num_speculative_tokens": 3})
        self.assertEqual(
            parse_spec_flag("ngram:5:2:5"),
            {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_min": 2, "prompt_lookup_max": 5},
        )
        self.assertEqual(parse_spec_flag("suffix"), {"method": "suffix", "num_speculative_tokens": 5})
        self.assertEqual(
            parse_spec_flag("suffix:4:32"),
            {"method": "suffix", "num_speculative_tokens": 4, "suffix_decoding_max_tree_depth": 32},
        )

        # Batch-size-dependent schedule + rejection_sample_method.
        cfg = parse_spec_flag(
            "mtp:3",
            batch_schedule="1:16:3,17:64:1,65:4096:0",
            rejection_sample_method="strict",
        )
        self.assertEqual(
            cfg,
            {
                "method": "qwen3_5_mtp",
                "num_speculative_tokens": 3,
                "num_speculative_tokens_per_batch_size": [[1, 16, 3], [17, 64, 1], [65, 4096, 0]],
                "rejection_sample_method": "strict",
            },
        )
        self.assertEqual(parse_batch_schedule("[[1,8,3],[9,32,1]]"), [[1, 8, 3], [9, 32, 1]])

        # Raw JSON passthrough.
        raw_cfg = parse_spec_flag(spec_json='{"method":"ngram","num_speculative_tokens":4}')
        self.assertEqual(raw_cfg, {"method": "ngram", "num_speculative_tokens": 4})

        # Errors.
        with self.assertRaises(ValueError):
            parse_spec_flag("off", batch_schedule="1:16:3")
        with self.assertRaises(ValueError):
            parse_batch_schedule("16:8:3")
        with self.assertRaises(ValueError):
            parse_spec_flag("unknown_method:2")

        # Verify build_server_argv emits --speculative-config cleanly.
        params = Params()
        argv_off = run_pod.build_server_argv("/m", 8100, params, spec_config=None)
        self.assertNotIn("--speculative-config", argv_off)

        argv_on = run_pod.build_server_argv("/m", 8100, params, spec_config=cfg)
        self.assertIn("--speculative-config", argv_on)
        idx = argv_on.index("--speculative-config")
        self.assertEqual(json.loads(argv_on[idx + 1]), cfg)

        # Verify arena parser accepts --spec-config / --spec-batch-schedule / --spec-rejection-method.
        parser = run_pod._build_arena_parser()
        a = parser.parse_args(
            [
                "--base", "b", "--master", "m", "--out", "o",
                "--batches", "ba", "--tasks", "t", "--contract", "c",
                "--spec-config", "mtp:2",
                "--spec-batch-schedule", "1:16:2,17:1024:0",
                "--spec-rejection-method", "typical",
            ]
        )
        self.assertEqual(a.spec_config, "mtp:2")
        self.assertEqual(a.spec_batch_schedule, "1:16:2,17:1024:0")
        self.assertEqual(a.spec_rejection_method, "typical")

    def test_spec_metrics_parsing_and_delta(self):
        from tsarena.pod.spec_bench import compute_spec_metrics_delta, parse_spec_metrics

        before_txt = """
# HELP vllm:spec_decode_num_drafts_total Number of spec decode drafts
vllm:spec_decode_num_drafts_total{engine="0",model_name="base"} 100.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="base"} 300.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="base"} 150.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="base",position="0"} 80.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="base",position="1"} 50.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="base",position="2"} 20.0
vllm:generation_tokens_total{engine="0",model_name="base"} 250.0
"""
        after_txt = """
vllm:spec_decode_num_drafts_total{engine="0",model_name="base"} 200.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="base"} 600.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="base"} 390.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="base",position="0"} 170.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="base",position="1"} 140.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="base",position="2"} 80.0
vllm:generation_tokens_total{engine="0",model_name="base"} 590.0
"""
        b = parse_spec_metrics(before_txt)
        a = parse_spec_metrics(after_txt)
        d = compute_spec_metrics_delta(b, a)
        self.assertEqual(d["num_drafts"], 100.0)
        self.assertEqual(d["num_draft_tokens"], 300.0)
        self.assertEqual(d["num_accepted_tokens"], 240.0)
        self.assertAlmostEqual(d["acceptance_rate"], 0.8)
        self.assertAlmostEqual(d["mean_acceptance_length"], 3.4)
        self.assertEqual(d["accepted_per_pos"], {"0": 90.0, "1": 90.0, "2": 60.0})

    def test_tail_mode_loras_and_table(self):
        from tsarena.pod.spec_bench import discover_loras, format_spec_table, percentile, select_bench_tasks

        tasks_doc = {
            "tasks": [
                {"task_id": f"t{i}", "kind": "math", "problem": "1+1", "answer": "2", "seed": i}
                for i in range(10)
            ]
        }
        picked_a = select_bench_tasks(tasks_doc, 4, seed=7)
        picked_b = select_bench_tasks(tasks_doc, 4, seed=7)
        self.assertEqual([t["task_id"] for t in picked_a], [t["task_id"] for t in picked_b])
        self.assertEqual(len(picked_a), 4)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outcomes = tmp_path / "outcomes.jsonl"
            outcomes.write_text(
                "\n".join(
                    json.dumps({"task_id": f"t{i}", "output_tokens": 40000 if i in (2, 5, 8) else 1024})
                    for i in range(10)
                )
                + "\n",
                encoding="utf-8",
            )
            tail = select_bench_tasks(
                tasks_doc, 10, seed=0, tail_mode=True, tail_outcomes=outcomes, tail_min_tokens=32768
            )
            self.assertEqual({t["task_id"] for t in tail}, {"t2", "t5", "t8"})

            # Test discover_loras with train/<seat>/lora layout.
            loras_root = tmp_path / "train"
            for seat in ("seat_a", "seat_b"):
                d = loras_root / seat / "lora"
                d.mkdir(parents=True)
                (d / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            found = discover_loras(loras_root)
            self.assertEqual([n for n, _ in found], ["seat_a", "seat_b"])

        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50), 3.0)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0, 5.0], 90), 4.6)

        table = format_spec_table(
            [
                {
                    "spec_label": "mtp:3",
                    "player": "base",
                    "concurrency": 16,
                    "tasks": 32,
                    "output_tokens_s": 2150.5,
                    "latency_p50_s": 12.3,
                    "latency_p90_s": 24.7,
                    "spec_metrics": {"num_draft_tokens": 300, "acceptance_rate": 0.78, "mean_acceptance_length": 3.34},
                    "accuracy": 0.625,
                    "errors": 0,
                }
            ]
        )
        self.assertIn("mtp:3", table)
        self.assertIn("2150.5", table)
        self.assertIn("0.780", table)
        self.assertIn("3.34", table)
        self.assertIn("0.625", table)

    def test_grade_replies_uses_grade_many(self) -> None:
        from types import SimpleNamespace
        from tsarena.pod.spec_bench import grade_replies

        calls: list[list[tuple[object, str, bool]]] = []

        class FakeGradePool:
            # Deliberately has grade_many and NOT grade().
            def grade_many(self, jobs):
                calls.append(list(jobs))
                return [
                    SimpleNamespace(code="C", reward=1),
                    SimpleNamespace(code="W", reward=0),
                    SimpleNamespace(code="E", reward=0),
                ]

        to_grade = [
            {"task": {"task_id": "t1"}, "text": "ans1"},
            {"task": {"task_id": "t2"}, "text": "ans2"},
            {"task": {"task_id": "t3"}, "text": "ans3"},
        ]
        verdicts = grade_replies(FakeGradePool(), to_grade)
        self.assertEqual(verdicts, [True, False, None])
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0],
            [
                ({"task_id": "t1"}, "ans1", False),
                ({"task_id": "t2"}, "ans2", False),
                ({"task_id": "t3"}, "ans3", False),
            ],
        )
        self.assertEqual(grade_replies(FakeGradePool(), []), [])


if __name__ == "__main__":
    unittest.main()
