"""CPU unit tests for tsarena.pipeline.merge (shard-parallel merge, v2 fold_kernel & PEFT parity, resident merge/unmerge)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
TSARENA_ROOT = ROOT / "tsarena"
V2_ROOT = ROOT / "v2"
for p in (str(TSARENA_ROOT), str(V2_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


class TinyHybridBlock(torch.nn.Module if torch is not None else object):
    """Tiny Qwen3.5-like hybrid block: full-attn or linear-attn + SwiGLU MLP."""

    def __init__(self, hidden: int, inter: int, linear: bool):
        super().__init__()
        self.linear = linear
        if linear:
            self.linear_attn = torch.nn.Module()
            self.linear_attn.in_proj_qkv = torch.nn.Linear(hidden, hidden * 2, bias=False)
            self.linear_attn.in_proj_z = torch.nn.Linear(hidden, hidden, bias=False)
            self.linear_attn.out_proj = torch.nn.Linear(hidden, hidden, bias=False)
        else:
            self.self_attn = torch.nn.Module()
            self.self_attn.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k_proj = torch.nn.Linear(hidden, hidden // 2, bias=False)
            self.self_attn.v_proj = torch.nn.Linear(hidden, hidden // 2, bias=False)
            self.self_attn.o_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.gate_proj = torch.nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = torch.nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = torch.nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.linear:
            h = self.linear_attn.out_proj(self.linear_attn.in_proj_z(x) * 0.5)
        else:
            h = self.self_attn.o_proj(self.self_attn.q_proj(x))
        x = x + h
        m = self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))
        return x + m


class TinyHybridModel(torch.nn.Module if torch is not None else object):
    def __init__(self, hidden: int = 32, inter: int = 48):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(64, hidden)
        self.model.layers = torch.nn.ModuleList(
            [
                TinyHybridBlock(hidden, inter, linear=True),
                TinyHybridBlock(hidden, inter, linear=False),
            ]
        )
        self.lm_head = torch.nn.Linear(hidden, 64, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.model.embed_tokens(ids)
        for blk in self.model.layers:
            h = blk(h)
        return self.lm_head(h)


def _make_base_and_lora(
    root: Path,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    use_rslora: bool = False,
    target_modules: list[str] | None = None,
    seed: int = 123,
) -> tuple[Path, Path, TinyHybridModel]:
    torch.manual_seed(seed)
    model = TinyHybridModel().to(torch.bfloat16)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    names = sorted(sd)
    mid = len(names) // 2
    shard0 = {k: sd[k] for k in names[:mid]}
    shard1 = {k: sd[k] for k in names[mid:]}

    base_dir = root / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    save_file(shard0, str(base_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(shard1, str(base_dir / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "hidden_size": 32}), encoding="utf-8")
    (base_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    all_targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
    ]
    lora_tensors: dict[str, torch.Tensor] = {}
    g = torch.Generator().manual_seed(seed + 1)
    for k, w in sd.items():
        if not k.endswith(".weight"):
            continue
        leaf = k[:-7].rsplit(".", 1)[-1]
        if leaf in all_targets:
            out_f, in_f = w.shape
            a = (torch.randn(rank, in_f, generator=g, dtype=torch.float32) * 0.05).contiguous()
            b = (torch.randn(out_f, rank, generator=g, dtype=torch.float32) * 0.05).contiguous()
            stem = f"base_model.model.{k[:-7]}"
            lora_tensors[f"{stem}.lora_A.weight"] = a
            lora_tensors[f"{stem}.lora_B.weight"] = b

    lora_dir = root / "lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    save_file(lora_tensors, str(lora_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "target_modules": target_modules if target_modules is not None else all_targets,
    }
    (lora_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return base_dir, lora_dir, model


@unittest.skipIf(torch is None, "torch not installed")
class TestPipelineMerge(unittest.TestCase):
    def test_bit_identical_to_v2_fold_kernel_and_base_hash(self) -> None:
        from sn120_v2 import fold_kernel
        from tsarena.pipeline.merge import FIXED_ORDER, merge_lora_to_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, lora_dir, _ = _make_base_and_lora(root, rank=4, alpha=8.0, use_rslora=False)

            # Upcast bf16 base to fp32 master using v2's fold_kernel.upcast_master
            master_dir = root / "master"
            fold_kernel.upcast_master(base_dir, master_dir)

            # Reference: v2 fold_kernel.replay_fold
            ref_out = root / "ref_merged"
            v2_lora = fold_kernel.read_pairs(lora_dir, 4)
            folded = fold_kernel.replay_fold(master_dir, base_dir, [v2_lora], None, ref_out, kernel=FIXED_ORDER)

            # Ours (direct bf16 base -> fp32 -> bf16, no master_dir needed since master was upcast from base)
            fast_out = root / "fast_merged"
            res = merge_lora_to_dir(base_dir, lora_dir, fast_out, kernel=FIXED_ORDER, device="cpu", io_workers=2)

            self.assertEqual(res.base_hash, folded.base_hash)
            self.assertEqual(res.base_files, folded.base_files)
            self.assertEqual(res.merged_tensors, 13)  # 3 linear_attn + 4 self_attn + 6 mlp
            self.assertEqual(res.shards, 2)

            # Verify exact byte-for-byte equality of every file
            for fname in folded.base_files:
                self.assertEqual((fast_out / fname).read_bytes(), (ref_out / fname).read_bytes(), f"mismatch on {fname}")

            # Also verify with explicit master_dir
            fast_master_out = root / "fast_master_merged"
            res_m = merge_lora_to_dir(
                base_dir, lora_dir, fast_master_out, master_dir=master_dir, kernel=FIXED_ORDER, device="cpu"
            )
            self.assertEqual(res_m.base_hash, folded.base_hash)

    def test_peft_merge_and_unload_parity_and_rslora_and_target_filter(self) -> None:
        from tsarena.pipeline.merge import MATMUL, load_lora_adapter, merge_lora_to_dir

        for use_rslora in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                targets = ["q_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj"]
                base_dir, lora_dir, model = _make_base_and_lora(
                    root, rank=4, alpha=12.0, use_rslora=use_rslora, target_modules=targets
                )
                adapter = load_lora_adapter(lora_dir)
                expected_scale = 12.0 / math.sqrt(4) if use_rslora else 12.0 / 4
                self.assertAlmostEqual(adapter.scale, expected_scale, places=7)
                # Only target_modules should be selected
                for wname in adapter.pairs:
                    leaf = wname[:-7].rsplit(".", 1)[-1]
                    self.assertIn(leaf, targets)

                out_dir = root / "merged"
                res = merge_lora_to_dir(base_dir, lora_dir, out_dir, kernel=MATMUL, device="cpu")
                self.assertEqual(res.merged_tensors, len(adapter.pairs))

                # Compare every tensor bit-for-bit against PEFT merge_and_unload formula:
                # W_new = (W.float() + scale * (B.float() @ A.float())).to(W.dtype)
                orig_sd = model.state_dict()
                merged_sd: dict[str, torch.Tensor] = {}
                for shard in sorted(out_dir.glob("*.safetensors")):
                    merged_sd.update(load_file(str(shard)))

                for name, orig_w in orig_sd.items():
                    if name in adapter.pairs:
                        a, b = adapter.pairs[name]
                        expected = (orig_w.float() + expected_scale * (b.float() @ a.float())).to(orig_w.dtype)
                    else:
                        expected = orig_w
                    self.assertTrue(
                        torch.equal(merged_sd[name], expected),
                        f"PEFT parity mismatch on {name} (use_rslora={use_rslora})",
                    )

    def test_merge_resident_and_unmerge_bit_identical(self) -> None:
        from tsarena.pipeline.merge import FIXED_ORDER, merge_lora_to_dir, merge_resident, unmerge_resident

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, lora_dir, model = _make_base_and_lora(root, rank=4, alpha=8.0)

            orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
            ids = torch.tensor([[1, 5, 9, 13, 2]])
            with torch.no_grad():
                orig_out = model(ids).clone()

            # Disk merge reference
            out_dir = root / "disk_merged"
            merge_lora_to_dir(base_dir, lora_dir, out_dir, kernel=FIXED_ORDER, device="cpu")
            disk_sd: dict[str, torch.Tensor] = {}
            for shard in sorted(out_dir.glob("*.safetensors")):
                disk_sd.update(load_file(str(shard)))

            # Resident merge
            handle = merge_resident(model, lora_dir, kernel=FIXED_ORDER, save_originals=True)
            self.assertEqual(len(handle.merged_names), 13)
            for name, param in model.state_dict().items():
                self.assertTrue(torch.equal(param, disk_sd[name]), f"resident vs disk mismatch on {name}")
            with torch.no_grad():
                merged_out = model(ids).clone()
            self.assertFalse(torch.equal(merged_out, orig_out))

            # Resident unmerge -> bit-identical to original
            unmerge_resident(model, handle)
            for name, param in model.state_dict().items():
                self.assertTrue(torch.equal(param, orig_sd[name]), f"unmerge mismatch on {name}")
            with torch.no_grad():
                restored_out = model(ids).clone()
            self.assertTrue(torch.equal(restored_out, orig_out))

            # Permanent merge (save_originals=False) refuses unmerge
            perm_handle = merge_resident(model, lora_dir, kernel=FIXED_ORDER, save_originals=False)
            with self.assertRaises(ValueError):
                unmerge_resident(model, perm_handle)

    def test_bench_merge_cli_json(self) -> None:
        from tsarena.pipeline.merge import main as merge_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, lora_dir, _ = _make_base_and_lora(root, rank=4, alpha=8.0)
            out_dir = root / "cli_out"
            json_out = root / "bench.json"

            rc = merge_main(
                [
                    "--base",
                    str(base_dir),
                    "--lora",
                    str(lora_dir),
                    "--out",
                    str(out_dir),
                    "--device",
                    "cpu",
                    "--json-out",
                    str(json_out),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(len(data["base_hash"]), 64)
            for phase in ("read_lora_s", "read_shards_s", "compute_s", "write_hash_s", "copy_non_weights_s", "total_s"):
                self.assertIn(phase, data["phases"])
                self.assertGreaterEqual(data["phases"][phase], 0.0)


if __name__ == "__main__":
    unittest.main()
