"""CPU tests for 35B MoE budget calculation, 3D expert LoRA merge, and hash guards."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tsarena.budget import estimate_lora_params, load_model_spec, pass_flops
from tsarena.models import QWEN3_5_9B, QWEN3_6_35B_A3B, detect_king_model, get_king_model
from tsarena.moe_lora import (
    LoraExpert3D,
    convert_peft_to_vllm_moe_adapter,
    pack_3d_lora_weights,
    unpack_3d_lora_weights,
    validate_vllm_moe_adapter,
)
from tsarena.pipeline.merge import (
    FIXED_ORDER,
    MATMUL,
    compute_dir_base_hash,
    merge_lora_to_dir,
)


def _write_35b_moe_config(base_dir: Path) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
    ]
    cfg = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attn_output_gate": True,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "vocab_size": 248320,
            "tie_word_embeddings": False,
            "layer_types": layer_types,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
        },
    }
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_35b_moe_p_active_and_budget_terms(tmp_path: Path):
    base = tmp_path / "qwen36_35b"
    _write_35b_moe_config(base)
    spec = load_model_spec(base)

    assert spec.is_moe is True
    assert spec.n_full_attn == 10
    assert spec.n_linear_attn == 30
    assert spec.num_experts == 256
    assert spec.num_experts_per_tok == 8
    assert spec.p_router == 40 * 2048 * 256
    # Exact active non-embedding weight params matches registry (~2.95B; with GDN P-eq ~3.02B)
    assert spec.active_weight_params == QWEN3_6_35B_A3B.active_params
    assert 2.9e9 < spec.active_weight_params < 3.1e9
    assert 2.9e9 < spec.active_params < 3.1e9

    # Attention-only vs attn+experts LoRA FLOPs
    rec_all = types.SimpleNamespace(
        rank=16,
        target_modules=QWEN3_6_35B_A3B.lora_targets_attn + QWEN3_6_35B_A3B.lora_targets_mlp,
        moe_lora_targets="attn+experts",
    )
    rec_attn = types.SimpleNamespace(
        rank=16,
        target_modules=QWEN3_6_35B_A3B.lora_targets_attn,
        moe_lora_targets="attn",
    )
    p_lora_all = estimate_lora_params(spec, rec_all)
    p_lora_attn = estimate_lora_params(spec, rec_attn)
    # Active top-8 expert LoRA params = 40 * 8 * 16 * ((2048 + 1024) + (512 + 2048))
    expected_active_exp_lora = 40 * 8 * 16 * ((2048 + 1024) + (512 + 2048))
    assert p_lora_all > p_lora_attn + expected_active_exp_lora

    rows = [(4096, 1024), (2048, 512)]
    score = pass_flops(spec, rows, p_lora=p_lora_all, mode="score_old")
    train = pass_flops(spec, rows, p_lora=p_lora_all, mode="train")

    total_L = 4096 + 2048
    sq_sum = 4096**2 + 2048**2
    assert score["router_flops"] == pytest.approx(2.0 * spec.p_router * total_L)
    assert train["router_flops"] == pytest.approx(4.0 * spec.p_router * total_L)
    assert score["decoder_flops"] == pytest.approx(2.0 * spec.p_decoder * total_L)
    assert train["decoder_flops"] == pytest.approx(4.0 * spec.p_decoder * total_L)
    # Full attention quadratic term only over the 10 full-attention layers
    assert spec.full_attn_quad_coeff == 10 * 16 * 256
    assert score["full_attn_flops"] == pytest.approx(2.0 * 10 * 16 * 256 * sq_sum)
    assert train["full_attn_flops"] == pytest.approx(7.0 * 10 * 16 * 256 * sq_sum)
    assert score["lora_flops"] == pytest.approx(2.0 * p_lora_all * total_L)
    assert train["lora_flops"] == pytest.approx(6.0 * p_lora_all * total_L)

    # Registry detection & adapter size estimate (~1.8 GB at r16)
    assert detect_king_model(base) == QWEN3_6_35B_A3B
    assert get_king_model(None) == QWEN3_5_9B
    est_bytes = QWEN3_6_35B_A3B.estimate_adapter_bytes(16, "attn+experts")
    assert 1.7e9 <= est_bytes <= 2.0e9


def _build_tiny_moe_base_and_lora(tmp_path: Path, *, num_experts: int = 4, hidden: int = 32, inter: int = 16, rank: int = 4):
    """Build a random 2-layer sharded qwen3_5_moe base + fused 3D expert LoRA on CPU."""
    torch.manual_seed(42)
    base_dir = tmp_path / "base"
    base_dir.mkdir(parents=True)

    cfg = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": hidden // 2,
            "moe_intermediate_size": inter,
            "shared_expert_intermediate_size": inter,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "vocab_size": 128,
            "layer_types": ["linear_attention", "full_attention"],
        },
    }
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    shard0 = {
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16),
    }
    shard1 = {
        "model.language_model.layers.1.self_attn.q_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.randn(num_experts, 2 * inter, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.1.mlp.experts.down_proj": torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16),
    }
    shard2 = {
        "model.language_model.embed_tokens.weight": torch.randn(128, hidden, dtype=torch.bfloat16),
    }
    save_file(shard0, str(base_dir / "model-00001-of-00003.safetensors"))
    save_file(shard1, str(base_dir / "model-00002-of-00003.safetensors"))
    save_file(shard2, str(base_dir / "model-00003-of-00003.safetensors"))

    alpha = 2 * rank
    scale = alpha / rank

    lora_dir = tmp_path / "lora"
    lora_dir.mkdir(parents=True)
    lora_tensors: dict[str, torch.Tensor] = {}
    expected_deltas: dict[str, torch.Tensor] = {}

    # 2D linear LoRA on layer 1 q_proj
    q_a = torch.randn(rank, hidden, dtype=torch.float32) * 0.1
    q_b = torch.randn(hidden, rank, dtype=torch.float32) * 0.1
    lora_tensors["base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight"] = q_a.to(torch.bfloat16)
    lora_tensors["base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight"] = q_b.to(torch.bfloat16)
    expected_deltas["model.language_model.layers.1.self_attn.q_proj.weight"] = scale * (q_b.to(torch.bfloat16).float() @ q_a.to(torch.bfloat16).float())

    # 3D fused expert LoRA on both layers
    for layer_idx in (0, 1):
        gu_a3 = (torch.randn(num_experts, rank, hidden, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        gu_b3 = (torch.randn(num_experts, 2 * inter, rank, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        gu_a2, gu_b2 = pack_3d_lora_weights(gu_a3, gu_b3)
        lora_tensors[f"base_model.model.model.language_model.layers.{layer_idx}.mlp.experts.base_layer.lora_A.weight"] = gu_a2
        lora_tensors[f"base_model.model.model.language_model.layers.{layer_idx}.mlp.experts.base_layer.lora_B.weight"] = gu_b2
        expected_deltas[f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"] = torch.stack(
            [scale * (gu_b3[e].float() @ gu_a3[e].float()) for e in range(num_experts)], dim=0
        )

        dn_a3 = (torch.randn(num_experts, rank, inter, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        dn_b3 = (torch.randn(num_experts, hidden, rank, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        dn_a2, dn_b2 = pack_3d_lora_weights(dn_a3, dn_b3)
        lora_tensors[f"base_model.model.model.language_model.layers.{layer_idx}.mlp.experts.lora_A.weight"] = dn_a2
        lora_tensors[f"base_model.model.model.language_model.layers.{layer_idx}.mlp.experts.lora_B.weight"] = dn_b2
        expected_deltas[f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"] = torch.stack(
            [scale * (dn_b3[e].float() @ dn_a3[e].float()) for e in range(num_experts)], dim=0
        )

    save_file(lora_tensors, str(lora_dir / "adapter_model.safetensors"))
    (lora_dir / "adapter_config.json").write_text(
        json.dumps({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": ["q_proj"],
            "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        }),
        encoding="utf-8",
    )
    return base_dir, lora_dir, shard0, shard1, shard2, expected_deltas


@pytest.mark.parametrize("kernel", [FIXED_ORDER, MATMUL])
def test_tiny_moe_merge_per_expert_exact_and_hash_guards(tmp_path: Path, kernel: str):
    base_dir, lora_dir, shard0, shard1, shard2, expected_deltas = _build_tiny_moe_base_and_lora(tmp_path)
    parent_hash = compute_dir_base_hash(base_dir)

    # Validate vLLM 0.32 adapter layout
    v = validate_vllm_moe_adapter(lora_dir, num_experts=4, hidden_size=32, moe_intermediate_size=16)
    assert v["ok"] and v["expert_layers"] == 2

    out_dir = tmp_path / f"merged_{kernel}"
    res = merge_lora_to_dir(
        base_dir,
        lora_dir,
        out_dir,
        kernel=kernel,
        device="cpu",
        expected_parent_base_hash=parent_hash,
    )
    assert res.merged_tensors == 5  # 1 linear + 4 expert 3D tensors
    assert res.shards == 3

    # Verify per-expert merged == base + scale * B_e @ A_e
    m0 = load_file(str(out_dir / "model-00001-of-00003.safetensors"))
    m1 = load_file(str(out_dir / "model-00002-of-00003.safetensors"))
    m2 = load_file(str(out_dir / "model-00003-of-00003.safetensors"))
    assert torch.equal(m2["model.language_model.embed_tokens.weight"], shard2["model.language_model.embed_tokens.weight"])

    for shard_orig, shard_merged in ((shard0, m0), (shard1, m1)):
        for name, orig_w in shard_orig.items():
            if name in expected_deltas:
                want = (orig_w.float() + expected_deltas[name]).to(orig_w.dtype)
                torch.testing.assert_close(shard_merged[name].float(), want.float(), atol=2e-2, rtol=2e-2)
            else:
                assert torch.equal(shard_merged[name], orig_w)

    # Parent base_hash mismatch refuses before merge
    bad_parent_out = tmp_path / f"bad_parent_{kernel}"
    with pytest.raises(ValueError, match="parent_base_hash mismatch"):
        merge_lora_to_dir(
            base_dir,
            lora_dir,
            bad_parent_out,
            kernel=kernel,
            device="cpu",
            expected_parent_base_hash="0" * 64,
        )
    assert not bad_parent_out.exists()

    # Expected post-merge base_hash mismatch refuses to swap/publish
    bad_post_out = tmp_path / f"bad_post_{kernel}"
    with pytest.raises(ValueError, match="merged base_hash mismatch"):
        merge_lora_to_dir(
            base_dir,
            lora_dir,
            bad_post_out,
            kernel=kernel,
            device="cpu",
            expected_parent_base_hash=parent_hash,
            expected_base_hash="f" * 64,
        )
    assert not bad_post_out.exists()

    # Exact expected_base_hash succeeds
    good_out = tmp_path / f"verified_{kernel}"
    res2 = merge_lora_to_dir(
        base_dir,
        lora_dir,
        good_out,
        kernel=kernel,
        device="cpu",
        expected_parent_base_hash=parent_hash,
        expected_base_hash=res.base_hash,
    )
    assert res2.base_hash == res.base_hash


def test_peft_to_vllm_moe_adapter_converter(tmp_path: Path):
    src = tmp_path / "raw_peft"
    src.mkdir()
    e, r, h, mi = 4, 4, 16, 8
    gu_a3 = torch.randn(e, r, h)
    gu_b3 = torch.randn(e, 2 * mi, r)
    dn_a3 = torch.randn(e, r, mi)
    dn_b3 = torch.randn(e, h, r)
    # Non-vLLM names (missing language_model., explicit gate_up_proj/down_proj, 3D tensors)
    save_file(
        {
            "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_A.weight": gu_a3,
            "base_model.model.model.layers.0.mlp.experts.gate_up_proj.lora_B.weight": gu_b3,
            "base_model.model.model.layers.0.mlp.experts.down_proj.lora_A.weight": dn_a3,
            "base_model.model.model.layers.0.mlp.experts.down_proj.lora_B.weight": dn_b3,
        },
        str(src / "adapter_model.safetensors"),
    )
    (src / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 2 * r}))

    dst = tmp_path / "vllm_ready"
    convert_peft_to_vllm_moe_adapter(src, dst, target_dtype=torch.bfloat16)
    v = validate_vllm_moe_adapter(dst, num_experts=e, hidden_size=h, moe_intermediate_size=mi)
    assert v["ok"] and v["expert_layers"] == 1

    # Roundtrip unpack matches original 3D tensors (in bf16)
    t = load_file(str(dst / "adapter_model.safetensors"))
    a_unp, b_unp = unpack_3d_lora_weights(
        t["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"],
        t["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight"],
        e,
        r,
    )
    torch.testing.assert_close(a_unp, gu_a3.to(torch.bfloat16))
    torch.testing.assert_close(b_unp, gu_b3.to(torch.bfloat16))


class _TinyTokenizer:
    unk_token_id = -1

    def convert_tokens_to_ids(self, token: str) -> int:
        return 2

    def apply_chat_template(self, messages, **_kwargs):
        return " ".join(m.get("content", "") for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [5 + (ord(c) % 20) for c in text][:12] or [5, 6]


def _save_tiny_hf_qwen3_5_moe(base_dir: Path, *, num_experts: int = 4, hidden: int = 32, inter: int = 16) -> None:
    """Instantiate and save a real tiny Qwen3_5MoeForConditionalGeneration to disk (CPU)."""
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeTextConfig,
        Qwen3_5MoeVisionConfig,
    )
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForConditionalGeneration,
    )

    torch.manual_seed(7)
    tcfg = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        attn_output_gate=True,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        num_experts=num_experts,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_num_value_heads=2,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    vcfg = Qwen3_5MoeVisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=hidden,
    )
    cfg = Qwen3_5MoeConfig(text_config=tcfg, vision_config=vcfg)
    model = Qwen3_5MoeForConditionalGeneration(cfg).to(torch.float32)
    base_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(base_dir), safe_serialization=True)


@pytest.mark.parametrize("moe_targets", ["attn+experts", "attn"])
def test_real_v2_train_job_e2e_on_tiny_qwen3_5_moe_cpu(tmp_path: Path, monkeypatch, moe_targets: str):
    """End-to-end CPU test of the REAL v2 train_job.run + train_wrap MoE patches.

    Catches Replica.__init__ LoraExpert3D attribute bugs, Replay checkpointing with
    3D expert LoRAs, check_names on 3D expert tensors, vLLM 0.32 fused-3D export,
    train_report.json fields, and rank > 16 rejection.
    """
    import transformers
    from sn120_v2.gpu import train_job
    from sn120_v2.params import Recipe
    from tsarena.moe_lora import install_moe_train_patches

    base_dir = tmp_path / f"tiny_moe_{moe_targets.replace('+', '_')}"
    _save_tiny_hf_qwen3_5_moe(base_dir, num_experts=4, hidden=32, inter=16)

    # Patch only tokenizer lookup and device selection (CPU instead of CUDA)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _TinyTokenizer()))
    install_moe_train_patches(
        train_job,
        moe_lora_targets=moe_targets,
        experts_implementation="eager",
        lora_save_dtype="bfloat16",
    )

    recipe = Recipe(
        rank=4,
        alpha=8,
        steps=1,
        minibatches=1,
        lora_lr=1e-2,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    )
    job = {
        "base_dir": str(base_dir),
        "base_hash": compute_dir_base_hash(base_dir),
        "dtype": "float32",
        "seed": 42,
        "recipe": recipe.to_dict(),
        "rows": [
            {"prompt": "solve 1+1", "output": "answer is 2", "advantage": 1.0},
            {"prompt": "solve 1+1", "output": "answer is 9", "advantage": -1.0},
        ],
    }

    out_dir = tmp_path / f"lora_{moe_targets.replace('+', '_')}"
    result = train_job.run(job, out_dir, devices=["cpu"])

    assert result["status"] == "ok"
    assert result["tokens"] > 0
    assert result["step_norm"] > 0 and result["step_norm"] == result["step_norm"]
    assert (out_dir / "adapter_model.safetensors").is_file()
    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "train_report.json").is_file()

    train_rep = json.loads((out_dir / "train_report.json").read_text(encoding="utf-8"))
    assert train_rep["step_norm"] > 0
    assert train_rep["trained_tokens"] > 0
    assert len(train_rep["losses"]) == 1

    v = validate_vllm_moe_adapter(out_dir, num_experts=4, hidden_size=32, moe_intermediate_size=16)
    assert v["ok"], v["errors"]
    if moe_targets == "attn+experts":
        assert v["expert_layers"] == 2
        # Verify expert LoRA rank cap (> 16) is rejected in add_lora
        bad_recipe = Recipe(
            rank=32,
            alpha=64,
            steps=1,
            minibatches=1,
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        )
        bad_job = {**job, "recipe": bad_recipe.to_dict()}
        with pytest.raises(ValueError, match="exceeds maximum allowed rank 16"):
            train_job.run(bad_job, tmp_path / "lora_bad_rank", devices=["cpu"])
    else:
        assert v["expert_layers"] == 0
        # Ensure shared_expert MLP was excluded in attn-only mode
        saved = load_file(str(out_dir / "adapter_model.safetensors"))
        assert not any("shared_expert" in k or "mlp.experts" in k for k in saved)


def test_persistent_trainer_cache_and_train_many_moe_flag(tmp_path: Path, monkeypatch):
    """Verify PersistentModelCache strips/re-adds LoraExpert3D across 2 jobs and train-many accepts --moe-lora-targets."""
    import transformers
    from sn120_v2.gpu import train_job
    from sn120_v2.params import Recipe
    from tsarena.moe_lora import install_moe_train_patches
    from tsarena.pod.run_pod import _build_train_many_parser
    from tsarena.pod.train_wrap import PersistentModelCache

    # 1. train-many CLI accepts --moe-lora-targets attn|attn+experts
    p = _build_train_many_parser()
    a = p.parse_args([
        "--base", str(tmp_path),
        "--contract", str(tmp_path / "m.json"),
        "--out", str(tmp_path / "o"),
        "--moe-lora-targets", "attn",
    ])
    assert a.moe_lora_targets == "attn"

    # 2. PersistentModelCache runs 2 consecutive MoE jobs without reloading or crashing
    base_dir = tmp_path / "tiny_moe_persist"
    _save_tiny_hf_qwen3_5_moe(base_dir, num_experts=4, hidden=32, inter=16)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _TinyTokenizer()))
    install_moe_train_patches(train_job, moe_lora_targets="attn+experts", experts_implementation="eager")

    orig_load = train_job.load_head
    cache = PersistentModelCache()
    cache.install(train_job)
    try:
        recipe = Recipe(
            rank=4,
            alpha=8,
            steps=1,
            minibatches=1,
            lora_lr=1e-2,
            target_modules=("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        )
        job = {
            "base_dir": str(base_dir),
            "base_hash": compute_dir_base_hash(base_dir),
            "dtype": "float32",
            "seed": 7,
            "recipe": recipe.to_dict(),
            "rows": [
                {"prompt": "p1", "output": "good", "advantage": 1.0},
                {"prompt": "p1", "output": "bad", "advantage": -1.0},
            ],
        }
        cache.begin_job()
        r1 = train_job.run(job, tmp_path / "p_lora1", devices=["cpu"])
        cache.begin_job()
        r2 = train_job.run(job, tmp_path / "p_lora2", devices=["cpu"])
        assert r1["status"] == "ok" and r2["status"] == "ok"
        assert len(cache.models) == 1  # cached model reused across both jobs
    finally:
        train_job.load_head = orig_load

