"""Trainer options: length shaping, the learning-rate schedule and packing.

Every default keeps the trainer byte-identical to the base commit (golden
hashes); each option is validated by admission at the top level and in a v4
stage; packed rows give the same math as one row at a time.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import random
from pathlib import Path

import pytest
import torch
import transformers

from sn120_v2.admission import FORMAT_V4, STAGE_TRAIN_KEYS, Invalid, check_batch
from sn120_v2.canonical import canonical_json
from sn120_v2.dedup import normalized_rollouts, rollout_overlap
from sn120_v2.errors import BatchRejected, ConfigError, InfraError
from sn120_v2.gpu import packing, plan, schedule, staged, train_job
from sn120_v2.gpu.batch import advantages, shape, shaped_advantages, shaped_reward, training_rows
from sn120_v2.gpu.resident import hash_tree
from sn120_v2.params import (
    DEFAULT_MINER_BOUNDS, LR_DECAYS, TRAINER_OPTION_KEYS, TRAINER_OPTION_MINER_BOUNDS, MinerBound, Params, Recipe, load_params,
)
from sn120_v2.public import visible_params

from tests import trainer_golden as golden

OPS = Path(__file__).parents[1] / "ops"
TORCH, TRANSFORMERS = "2.15.0+cu132", "5.24.0"  # the versions the golden hashes were computed with, on the base commit
CONFIG = "983f0c62da91920b80d00f2ffe5141e1ed45b5efd8a6a535d00db3ec0530ceda"
GOLDEN = {
    "legacy": {"adapter_config.json": CONFIG, "adapter_model.safetensors": "ac88b48011b3221a8defe061e7764c418441d0f6aca559869053f6161de3e25e",
               "train_report.json": "869a9930d6621f5897f2d86f6cab3e25191f041160ae99e783fa744a85be5210"},
    "minibatches": {"adapter_config.json": CONFIG, "adapter_model.safetensors": "4524f806e443909fc827af5016551767a9012bd17c47e8d5dc35e954474f74af",
                    "train_report.json": "c1158678fa8188c1ecca32c4c13c8dbd22823bf80855659ddcdb3244da9a9204"},
    "staged": {"adapter_config.json": CONFIG, "adapter_model.safetensors": "6d41acc7cd2ec7093ccc0c04118bf4ed66f2d8878d84dae67522cc1aa920f226",
               "train_report.json": "6f5cc0653db28039d2e23d772de2529a00d980d159235644607d311deca578a9"},
}
# params_hash of every stored params file, computed on the base commit: the new optional fields change none of them.
STORED = {
    "live_params_before_train1h.json": "7838317829e36ebbf769b0b150fbbd45e18984da4d7fe9b97d7ebca1bf7ff6f7",
    "null_prune_params.json": "1449210f89f30a65dc3f6e8d4ac956f5f2c1c8d37364a46b20e5cfb01c24eace",
    "train-render-matches-scoring-params.json": "a716511f51ee349f3ee96290b2a94b66fc75662f1ae0fe9aca6f06261a88f336",
    "train100m_params.json": "ecc55e2989c1ab4e25c5511c0ec23d453f8d754752194265dc631341b68a96f3",
    "train1h_params.json": "6c746bf036c28416c0fbe3ed13bbf2c3c4a16e68bc65d5c0320ca81bb92cfe91",
    "train64k_params.json": "a8d0f5fe50a1d47de9cb5bac618453321ce58d460f75618290a0db3001d695ac",
    "train64k_params_t3600.json": "05b688fcc0ceddb4bc78b56cef471110a9b9b107cc82bf2b6318c7d1ad355f40",
    "train64k_params_t3600_prune.json": "c5d4405bcfb01b68766f97409f7ce1bfc98f875cf77af661421a8a3a28df2057",
    "train64k_params_t3600_prune_open.json": "073ef680cf338de5e085100704e60f80ba96657d6d4e19d12995e4cb971ef6f8",
    "train64k_params_t3600_prune_open_kl.json": "98d2e1eeaa4106a1e59a21a2f733242fde30a2dd90caaf7d5fa892c002259814",
    "train64k_params_t3600_prune_open_kl8k.json": "dcab97d47d2f4b02ef7a14d5d8786a0f5a14885ddbf2634845435612fb9b4b1e",
    "train64k_params_t3600_prune_open_kl8k_confirm.json": "46791df11c9b8b55a83bfed44f9c579900aa2253b3ae6716c667e2f01582f876",
    "train64k_params_v4_sft.json": "ccfd78857c3d322653dad4ea38140030676a6425b9e50ecea847e3e3beff2d84",
}
TRAIN100M_RECIPE_ID = "4e7a7c0ba0975f96acc690cff5e9087d3dc19d7acf5cde3876d47453770b03b1"
ALL_OPTIONS = {"length_penalty": 0.5, "target_len": 3, "warmup_steps": 1, "lr_decay": "cosine", "min_lr_ratio": 0.1, "pack": 1}


@pytest.fixture(scope="module")
def head(tmp_path_factory) -> Path:
    torch.set_num_threads(1)
    return golden.make_head(tmp_path_factory.mktemp("head") / "head")


@pytest.fixture(scope="module")
def tokenizer(head):
    return transformers.AutoTokenizer.from_pretrained(head, local_files_only=True)


def train(job: dict, out: Path) -> tuple[dict, dict]:
    result = train_job.train(copy.deepcopy(job), out, ["cpu"])
    return result, hash_tree(out)


def report(out: Path) -> dict:
    return json.loads((out / "train_report.json").read_text())


def exact_rows(changes=()):
    """GRPO job rows whose advantages are exactly the trainer's own (``training_rows``): the rows of the golden jobs, regrouped."""
    groups: dict[str, list] = {}
    for row in golden.GRPO_ROWS:
        groups.setdefault(row["prompt"], []).append((row["output"], row["reward"]))
    return training_rows(list(groups.items()))


# ---- defaults are byte-identical ----


@pytest.mark.skipif((torch.__version__, transformers.__version__) != (TORCH, TRANSFORMERS), reason="golden hashes are for one torch/transformers pair")
def test_default_jobs_give_the_lora_bytes_of_the_base_commit(head, tmp_path):
    assert golden.run_hashes(head, tmp_path, golden.default_jobs(head)) == GOLDEN


def test_default_recipe_is_unchanged_and_leaves_every_option_out():
    recipe = Recipe()
    assert all(key not in recipe.to_dict() for key in (*TRAINER_OPTION_KEYS, "pack_max_tokens"))
    assert (recipe.length_penalty, recipe.target_len, recipe.warmup_steps, recipe.lr_decay, recipe.min_lr_ratio, recipe.pack) == (0.0, 65536, 0, "constant", 0.0, 0)
    assert recipe.pack_budget == recipe.train_max_context_tokens
    assert schedule.option_values(recipe) == {}


# ---- the learning-rate schedule ----


def test_the_default_schedule_is_lora_lr_itself_on_every_update():
    for total in (1, 2, 7):
        assert [schedule.lr_at(u, total, 3e-4) for u in range(total)] == [3e-4] * total
    recipe = Recipe(lora_lr=1.25e-3)
    assert all(schedule.recipe_lr(recipe, u, 5) == 1.25e-3 for u in range(5))


def test_warmup_then_decay_over_the_remaining_updates():
    assert [schedule.lr_at(u, 6, 1.0, warmup_steps=4) for u in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    linear = [schedule.lr_at(u, 6, 1.0, 2, "linear", 0.2) for u in range(6)]
    assert linear[:2] == [0.5, 1.0] and linear[2] == 1.0 and math.isclose(linear[-1], 0.2) and linear == sorted(linear[:2]) + sorted(linear[2:], reverse=True)
    assert [round(x, 12) for x in linear[2:]] == [1.0, round(1 - 0.8 / 3, 12), round(1 - 1.6 / 3, 12), 0.2]
    cosine = [schedule.lr_at(u, 5, 2.0, 0, "cosine", 0.0) for u in range(5)]
    assert cosine[0] == 2.0 and math.isclose(cosine[2], 1.0) and abs(cosine[-1]) < 1e-15
    assert schedule.lr_at(0, 1, 2.0, 0, "cosine", 0.5) == 2.0  # one update: nothing to decay over
    assert schedule.lr_at(3, 4, 2.0, 3, "linear", 0.5) == 2.0  # warmup leaves one update
    assert schedule.lr_at(5, 6, 1.0, 10) == 0.6  # a warmup longer than the stage stays in warmup
    for update in (-1, 6):
        with pytest.raises(ValueError):
            schedule.lr_at(update, 6, 1.0)
    with pytest.raises(ValueError):
        schedule.lr_at(1, 3, 1.0, 0, "step")


def test_set_lr_writes_every_group_before_the_step():
    groups = [{"lr": 9.0}, {"lr": 9.0}]
    optimizer = type("Opt", (), {"param_groups": groups})()
    schedule.set_lr(optimizer, Recipe(lora_lr=1.0, warmup_steps=2), 0, 4)
    assert [g["lr"] for g in groups] == [0.5, 0.5]
    assert schedule.updates_per_pass(5, 3) == 3 and schedule.updates_per_pass(2, 8) == 2 and schedule.updates_per_pass(0, 1) == 1


def record_lrs(monkeypatch, module):
    seen = []

    def recording(optimizer, recipe, update, total):
        schedule.set_lr(optimizer, recipe, update, total)
        seen.append((update, total, optimizer.param_groups[0]["lr"]))
    monkeypatch.setattr(module, "set_lr", recording)
    return seen


def test_the_schedule_runs_in_the_legacy_path_the_minibatch_path_and_each_stage(head, tmp_path, monkeypatch):
    seen = record_lrs(monkeypatch, train_job)
    train(golden.legacy_job(head, steps=3, warmup_steps=2), tmp_path / "legacy")
    assert seen == [(0, 3, 5e-4), (1, 3, 1e-3), (2, 3, 1e-3)]
    seen.clear()
    train(golden.legacy_job(head, steps=2, minibatches=3, lr_decay="linear", min_lr_ratio=0.5), tmp_path / "mini")
    assert [(u, t) for u, t, _ in seen] == [(u, 6) for u in range(6)]
    assert seen[0][2] == 1e-3 and math.isclose(seen[-1][2], 5e-4)
    seen = record_lrs(monkeypatch, staged)
    train(golden.staged_job(head, stage_changes=({"minibatches": 2, "warmup_steps": 3}, {"lr_decay": "cosine"})), tmp_path / "staged")
    first, second = seen[:4], seen[4:]
    assert [lr for _, _, lr in first] == [1e-3 / 3, 2e-3 / 3, 1e-3, 1e-3] and {t for _, t, _ in first} == {4}
    assert [u for u, _, _ in second] == [0, 1] and second[0][2] == 1e-3 and abs(second[1][2]) < 1e-18  # a fresh Adam per stage


def test_default_jobs_set_lora_lr_on_every_update(head, tmp_path, monkeypatch):
    seen = record_lrs(monkeypatch, train_job)
    train(golden.legacy_job(head, minibatches=3), tmp_path / "a")
    assert seen and all(lr == 1e-3 for _, _, lr in seen)


# ---- length shaping ----


def test_shaped_reward_and_advantages_follow_the_formula():
    assert shaped_reward(1.0, 10, 0.5, 10) == 1.0
    assert shaped_reward(1.0, 15, 0.5, 10) == 0.75
    assert shaped_reward(0.0, 30, 10.0, 10) == -20.0
    prompts, rewards, lengths = ["a", "a", "b", "b", "b"], [1.0, 0.0, 1.0, 1.0, 0.0], [4, 2, 8, 2, 2]
    out = shaped_advantages(prompts, rewards, lengths, 0, 1.0, 2)
    assert out == advantages([1.0 - 1.0, 0.0], 0) + advantages([1.0 - 3.0, 1.0, 0.0], 0)
    assert shaped_advantages(prompts, rewards, lengths, 0, 0.0, 2) == advantages(rewards[:2]) + advantages(rewards[2:])
    assert shaped_advantages(prompts, rewards, lengths, 2, 1.0, 2) == advantages([0.0, 0.0]) + advantages([-2.0, 1.0, 0.0], 2)


def test_shape_leaves_sft_rows_and_rejects_rows_out_of_their_groups():
    rows = exact_rows() + [dict(row) for row in golden.SFT_ROWS]
    recipe = Recipe(length_penalty=2.0, target_len=2)
    outputs = [[0] * len(row["output"]) for row in rows]
    out = shape(rows, outputs, recipe)
    assert out[-2:] == [0.0, 0.0]
    grpo = rows[:-2]
    assert out[:-2] == shaped_advantages([r["prompt"] for r in grpo], [r["reward"] for r in grpo], [len(r["output"]) for r in grpo], 0, 2.0, 2)
    bad = copy.deepcopy(rows)
    bad[0]["advantage"] += 0.25
    with pytest.raises(InfraError):
        shape(bad, outputs, recipe)


def test_encode_shapes_from_the_tokens_before_the_cut(tokenizer):
    rows = exact_rows() + [dict(row) for row in golden.SFT_ROWS]
    recipe = Recipe(length_penalty=1.0, target_len=2, train_max_output_tokens=4)
    encoded, dropped = train_job.encode(tokenizer, copy.deepcopy(rows), recipe)
    assert dropped == 0
    lengths = [len(tokenizer.encode(row["output"], add_special_tokens=False)) for row in rows]
    assert max(lengths) > 4 and any(row["truncated"] for row in encoded)  # some rows are cut: L counts the uncut tokens
    grpo = rows[:-2]
    wanted = shaped_advantages([r["prompt"] for r in grpo], [r["reward"] for r in grpo], lengths[:-2], 0, 1.0, 2)
    assert [row["advantage"] for row in encoded[:-2]] == wanted
    assert [row["advantage"] for row in encoded[-2:]] == [0.0, 0.0]
    unshaped, _ = train_job.encode(tokenizer, copy.deepcopy(rows), dataclasses.replace(recipe, length_penalty=0.0))
    assert [row["advantage"] for row in unshaped] == [row["advantage"] for row in rows]
    assert [row["tokens"] for row in unshaped] == [row["tokens"] for row in encoded]


def test_a_shaped_job_trains_on_the_shaped_advantages(head, tmp_path):
    plain = golden.legacy_job(head, rows=exact_rows())
    shaped = golden.legacy_job(head, rows=exact_rows(), length_penalty=1.0, target_len=2)
    _, a = train(plain, tmp_path / "a")
    _, b = train(shaped, tmp_path / "b")
    assert a["adapter_model.safetensors"] != b["adapter_model.safetensors"]
    assert report(tmp_path / "b")["recipe_values"] | {} == report(tmp_path / "a")["recipe_values"] | {"length_penalty": 1.0, "target_len": 2}


# ---- the packer ----


def test_pack_rows_keeps_the_budget_and_is_deterministic():
    rng = random.Random(5)
    for _ in range(300):
        lengths = [rng.randint(1, 40) for _ in range(rng.randint(1, 30))]
        budget = rng.randint(1, 120)
        bins = schedule.pack_rows(lengths, budget)
        assert sorted(i for members in bins for i in members) == list(range(len(lengths)))
        for members in bins:
            assert members == sorted(members)
            assert len(members) * max(lengths[i] for i in members) <= budget or len(members) == 1
        assert bins == schedule.pack_rows(list(lengths), budget)
        assert schedule.padding_tokens(lengths, bins) == sum(len(m) * max(lengths[i] for i in m) - sum(lengths[i] for i in m) for m in bins)
    assert schedule.pack_rows([3, 5, 3, 5, 9], 10) == [[4], [1, 3], [0, 2]]  # longest first; ties by index: 1 before 3, 0 before 2
    assert schedule.pack_rows([4, 4, 4], 12) == [[0, 1, 2]]
    assert schedule.pack_rows([20, 1], 10) == [[0], [1]]  # an oversize row runs alone, as one row always did
    with pytest.raises(ValueError):
        schedule.pack_rows([1], 0)


# ---- packed rows are exact ----


def encoded_rows(tokenizer, recipe):
    rows, _ = train_job.encode(tokenizer, [dict(row, kind="grpo") for row in golden.GRPO_ROWS] + [dict(row) for row in golden.SFT_ROWS], recipe)
    return rows


def perturbed(head, recipe, cls=train_job.Replica):
    replica = cls(str(head), "cpu", "float32", recipe, 7)
    generator = torch.Generator().manual_seed(11)
    for weight in replica.weights:  # lora_B starts at zero: move every weight so that every gradient is nonzero
        weight.data.copy_(torch.randn(weight.shape, generator=generator) * 0.05)
    return replica


def test_padded_micro_batch_hidden_states_equal_one_row_forwards_and_broken_variants_differ(head, tokenizer):
    recipe = Recipe(rank=4, alpha=8.0)
    replica = perturbed(head, recipe)
    rows = [row["prompt_ids"] + row["tokens"] for row in encoded_rows(tokenizer, recipe)]
    assert len({len(ids) for ids in rows}) > 3
    head_layer = replica.model.get_output_embeddings()
    with torch.no_grad():
        batch = packing.hidden_batch(replica, rows)
        assert batch.shape[:2] == (len(rows), max(map(len, rows)))
        for b, ids in enumerate(rows):
            alone = replica.hidden(ids)[0]
            torch.testing.assert_close(batch[b, : len(ids)], alone, atol=1e-5, rtol=0)
            torch.testing.assert_close(head_layer(batch[b, : len(ids)]), head_layer(alone), atol=1e-5, rtol=0)
        # Broken 1: left padding puts padding before the row's own tokens. Broken 2: two rows in one sequence with no reset.
        short, long = min(rows, key=len), max(rows, key=len)
        left = replica.model.base_model(input_ids=torch.tensor([[packing.PAD_ID] * (len(long) - len(short)) + short]), use_cache=False).last_hidden_state[0, -len(short):]
        joined = replica.hidden(long + short)[0, len(long):]
        alone = replica.hidden(short)[0]
        assert (left - alone).abs().max() > 1e-3
        assert (joined - alone).abs().max() > 1e-3


def grads(replica):
    return [weight.grad.clone() for weight in replica.weights]


def test_packed_loss_and_lora_gradients_equal_unpacked_for_mixed_grpo_and_sft_rows(head, tokenizer):
    plain = Recipe(rank=4, alpha=8.0, sft_weight=0.5)
    rows = encoded_rows(tokenizer, plain)
    packed = dataclasses.replace(plain, pack=1, pack_max_tokens=3 * max(len(row["prompt_ids"]) + len(row["tokens"]) for row in rows))
    one, many = perturbed(head, plain, staged.StageReplica), perturbed(head, packed, staged.StageReplica)
    train_job.score_old(one, [row for row in rows if row["kind"] == "grpo"])
    twin = copy.deepcopy(rows)
    loss_a, trained_a = one.mixed_rows(rows, len(rows))
    loss_b, trained_b = many.mixed_rows(twin, len(twin))
    stats = many.__dict__["pack_stats"]
    assert 1 < stats["micro_batches"] < len(rows) and stats["padding_tokens"] > 0  # real micro-batches of several rows
    assert trained_a == trained_b and math.isclose(loss_a, loss_b, rel_tol=1e-5, abs_tol=1e-7)
    for a, b in zip(grads(one), grads(many)):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-4)
    assert any(float(g.abs().max()) > 1e-4 for g in grads(one))


def test_packed_first_pass_and_old_policy_equal_the_one_row_path(head, tokenizer):
    plain = Recipe(rank=4, alpha=8.0)
    rows = [row for row in encoded_rows(tokenizer, plain) if row["kind"] == "grpo"]
    packed = dataclasses.replace(plain, pack=1, pack_max_tokens=2 * max(len(row["prompt_ids"]) + len(row["tokens"]) for row in rows))
    one, many = perturbed(head, plain), perturbed(head, packed)
    twin, scored, scored_twin = copy.deepcopy(rows), copy.deepcopy(rows), copy.deepcopy(rows)
    loss_a, trained_a = one.train_rows(rows, len(rows))  # the first pass inside train_rows
    loss_b, trained_b = packing.train_rows(many, twin, len(twin))
    assert trained_a == trained_b and math.isclose(loss_a, loss_b, rel_tol=1e-5, abs_tol=1e-7)
    for a, b in zip(grads(one), grads(many)):
        torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-4)
    train_job.score_old(one, scored)
    packing.score_old(many, scored_twin)
    for a, b in zip(scored, scored_twin):
        torch.testing.assert_close(b["old"], a["old"], atol=1e-5, rtol=0)
        assert torch.equal(a["mask"], b["mask"]) and a["count"] == b["count"]


def max_abs_diff(left: Path, right: Path) -> float:
    from safetensors.torch import load_file
    a, b = load_file(left / "adapter_model.safetensors"), load_file(right / "adapter_model.safetensors")
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


@pytest.mark.parametrize("kind", ["legacy", "minibatches", "staged"])
def test_a_packed_job_trains_the_same_lora_within_tolerance_and_reports_its_packing(head, tmp_path, kind):
    jobs = {"legacy": lambda **c: golden.legacy_job(head, **c), "minibatches": lambda **c: golden.legacy_job(head, minibatches=3, **c),
            "staged": lambda **c: golden.staged_job(head, top=c, stage_changes=({"minibatches": 2, "sft_weight": 0.5, **c}, c))}
    plain, packed = jobs[kind](), jobs[kind](pack=1)
    result_a, _ = train(plain, tmp_path / "a")
    result_b, _ = train(packed, tmp_path / "b")
    assert max_abs_diff(tmp_path / "a", tmp_path / "b") < 1e-5
    assert not {"pack", "micro_batches", "padding_tokens"} & set(result_a)
    assert result_b["pack"] == 1 and result_b["micro_batches"] > 0 and result_b["padding_tokens"] >= 0
    assert result_b["forward_tokens"] == result_a["forward_tokens"] and result_b["step_s"] > 0
    rb = report(tmp_path / "b")
    facts = rb["stages"][0]["packing"] if kind == "staged" else rb["packing"]
    assert facts["pack"] == 1 and facts["pack_max_tokens"] == Recipe().train_max_context_tokens
    assert "packing" not in report(tmp_path / "a") and all("packing" not in stage for stage in report(tmp_path / "a").get("stages", []))


# ---- determinism and reports ----


@pytest.mark.parametrize("options", [{}, {"length_penalty": 0.5, "target_len": 3}, {"warmup_steps": 1}, {"lr_decay": "linear", "min_lr_ratio": 0.2},
                                     {"lr_decay": "cosine"}, {"pack": 1}, ALL_OPTIONS], ids=lambda o: "+".join(o) or "defaults")
def test_the_same_job_and_seed_give_the_same_lora_bytes(head, tmp_path, options):
    for name, job in (("mini", golden.legacy_job(head, rows=exact_rows(), minibatches=2, **options)),
                      ("staged", golden.staged_job(head, stage_changes=({"sft_weight": 0.5, **options}, {})))):
        if name == "staged" and options.get("length_penalty"):
            continue  # the staged rows of trainer_golden carry hand-written advantages; the minibatch job covers shaping
        _, first = train(job, tmp_path / f"{name}1")
        _, second = train(job, tmp_path / f"{name}2")
        assert first == second


def test_the_report_names_a_trainer_option_only_away_from_its_default(head, tmp_path):
    train(golden.legacy_job(head, warmup_steps=1, lr_decay="linear"), tmp_path / "legacy")
    assert {k: v for k, v in report(tmp_path / "legacy")["recipe_values"].items() if k in TRAINER_OPTION_KEYS} == {"warmup_steps": 1, "lr_decay": "linear"}
    train(golden.legacy_job(head, minibatches=2, min_lr_ratio=0.0, pack=1), tmp_path / "mini")
    assert {k for k in report(tmp_path / "mini")["recipe_values"] if k in TRAINER_OPTION_KEYS} == {"pack"}
    train(golden.staged_job(head, stage_changes=({"lr_decay": "cosine", "min_lr_ratio": 0.25}, {})), tmp_path / "staged")
    stages = report(tmp_path / "staged")["stages"]
    assert {k: v for k, v in stages[0]["recipe"].items() if k in TRAINER_OPTION_KEYS} == {"lr_decay": "cosine", "min_lr_ratio": 0.25}
    assert not set(stages[1]["recipe"]) & set(TRAINER_OPTION_KEYS)


# ---- params ----


def test_scalar_choice_bound_and_existing_bounds_keep_their_json():
    lr_decay = next(bound for bound in TRAINER_OPTION_MINER_BOUNDS if bound.key == "lr_decay")
    assert all(lr_decay.check(name) == name for name in LR_DECAYS)
    for bad in ("Cosine", "step", ["cosine"], ("linear",), 1, None, True):
        with pytest.raises(BatchRejected):
            lr_decay.check(bad)
    assert lr_decay.to_dict()["scalar"] is True
    target = next(bound for bound in DEFAULT_MINER_BOUNDS if bound.choices)
    with pytest.raises(BatchRejected):
        target.check(target.choices[0])  # a bare string is still not a subset
    assert all("scalar" not in bound.to_dict() for bound in DEFAULT_MINER_BOUNDS)
    assert MinerBound.from_dict(lr_decay.to_dict()) == lr_decay
    with pytest.raises(ConfigError):
        Recipe(miner_bounds=(MinerBound("lr_decay", decided=True, scalar=True),))


def test_bounds_of_every_trainer_option():
    bounds = {bound.key: bound for bound in TRAINER_OPTION_MINER_BOUNDS}
    assert set(bounds) == set(TRAINER_OPTION_KEYS) == {"length_penalty", "target_len", "warmup_steps", "lr_decay", "min_lr_ratio", "pack"}
    assert all(bound.decided for bound in bounds.values())
    assert (bounds["length_penalty"].low, bounds["length_penalty"].high, bounds["length_penalty"].integer) == (0.0, 10.0, False)
    assert (bounds["target_len"].low, bounds["target_len"].high, bounds["target_len"].integer) == (1, 65536, True)
    assert (bounds["warmup_steps"].low, bounds["warmup_steps"].high, bounds["warmup_steps"].integer) == (0, 1_000_000, True)
    assert bounds["lr_decay"].choices == ("constant", "cosine", "linear") and bounds["lr_decay"].scalar
    assert (bounds["min_lr_ratio"].low, bounds["min_lr_ratio"].high, bounds["min_lr_ratio"].integer) == (0.0, 1.0, False)
    assert (bounds["pack"].low, bounds["pack"].high, bounds["pack"].integer) == (0, 1, True)
    assert "pack_max_tokens" not in Recipe().settable_fields
    for bad in ({"target_len": 0}, {"lr_decay": "step"}, {"pack": 2}, {"pack_max_tokens": -1}, {"min_lr_ratio": 1.5}, {"length_penalty": -1.0}):
        with pytest.raises(ConfigError):
            Recipe(**bad)


def test_stored_params_files_keep_their_hash_and_recipe_id():
    for name, wanted in STORED.items():
        assert load_params(OPS / name).params_hash == wanted, name
    assert load_params(OPS / "train100m_params.json").recipe_id == TRAIN100M_RECIPE_ID


def test_the_trainer_options_params_file_adds_only_the_six_bounds_and_the_code_digest():
    base, new = load_params(OPS / "train100m_params.json"), load_params(OPS / "trainer_options_params.json")
    raw = json.loads((OPS / "trainer_options_params.json").read_text())
    old = json.loads((OPS / "train100m_params.json").read_text())
    assert {k for k in raw if raw[k] != old.get(k)} | {k for k in old if k not in raw} == {"recipe"}
    assert {k for k in raw["recipe"] if raw["recipe"][k] != old["recipe"].get(k)} | {k for k in old["recipe"] if k not in raw["recipe"]} == {"miner_bounds", "code_digest"}
    assert raw["recipe"]["miner_bounds"][: len(old["recipe"]["miner_bounds"])] == old["recipe"]["miner_bounds"]
    assert new.recipe.miner_bounds == base.recipe.miner_bounds + TRAINER_OPTION_MINER_BOUNDS
    assert new.recipe.code_digest == plan.code_digest()
    assert dataclasses.replace(new.recipe, miner_bounds=base.recipe.miner_bounds, code_digest=base.recipe.code_digest) == base.recipe
    assert Params.from_dict(new.to_dict()) == new
    assert Params.from_public_dict(visible_params(new)).params_hash == new.params_hash
    assert Params.from_public_dict(json.loads(canonical_json(visible_params(new)))) == new
    shown = visible_params(new)["recipe"]
    assert {key: shown[key] for key in TRAINER_OPTION_KEYS} == {"length_penalty": 0.0, "target_len": 65536, "warmup_steps": 0, "lr_decay": "constant", "min_lr_ratio": 0.0, "pack": 0}
    assert not set(TRAINER_OPTION_KEYS) & set(visible_params(base)["recipe"])
    recipe = new.recipe.for_miner(ALL_OPTIONS)
    assert {key: getattr(recipe, key) for key in ALL_OPTIONS} == ALL_OPTIONS


# ---- admission ----

HOTKEY = "options-test"
THINK = "step " * 40
GROUP = {"prompt": "one two", "rollouts": [{"output": THINK + "\\boxed{1}", "reward": 1}, {"output": THINK + "\\boxed{0}", "reward": 0}]}
SFT = {"prompt": "one two", "output": THINK + "\\boxed{1}"}


class Tokens:
    def prompt_tokens(self, text): return len(text.split())
    def output_tokens(self, text): return len(text.split())


def grade(prompt, output, capped):
    return 1.0 if "\\boxed{1}" in output else 0.0


def options_params(with_bounds=True):
    bounds = DEFAULT_MINER_BOUNDS + (TRAINER_OPTION_MINER_BOUNDS if with_bounds else ())
    return Params(min_signal_rollouts=1, min_step_norm=0.0, recipe=Recipe(miner_bounds=bounds))


def admit(body: dict, params=None):
    try:
        return check_batch(json.dumps(body).encode(), HOTKEY, params or options_params(), tokens=Tokens(), grader=grade)
    except Invalid as exc:
        return exc.rule


def top(version, train):
    if version == FORMAT_V4:
        return {"version": version, "hotkey": HOTKEY, "stages": [{"groups": [GROUP]}], "train": train}
    return {"version": version, "hotkey": HOTKEY, "groups": [GROUP], "train": train}


def stage(train):
    return {"version": FORMAT_V4, "hotkey": HOTKEY, "stages": [{"train": train, "groups": [GROUP], "sft": [SFT]}]}


GOOD = [("length_penalty", 0), ("length_penalty", 10), ("length_penalty", 0.25), ("target_len", 1), ("target_len", 65536),
        ("warmup_steps", 0), ("warmup_steps", 1_000_000), ("lr_decay", "constant"), ("lr_decay", "cosine"), ("lr_decay", "linear"),
        ("min_lr_ratio", 0), ("min_lr_ratio", 1), ("min_lr_ratio", 0.5), ("pack", 0), ("pack", 1)]
BAD = [("length_penalty", -1e-9), ("length_penalty", 10.000001), ("length_penalty", "1"), ("length_penalty", None), ("length_penalty", True),
       ("length_penalty", [1]), ("target_len", 0), ("target_len", 65537), ("target_len", 2.0), ("target_len", "8"), ("warmup_steps", -1),
       ("warmup_steps", 1_000_001), ("warmup_steps", 1.5), ("warmup_steps", 10**400), ("lr_decay", "exponential"), ("lr_decay", "Cosine"), ("lr_decay", ["cosine"]),
       ("lr_decay", 0), ("min_lr_ratio", -0.1), ("min_lr_ratio", 1.0000001), ("min_lr_ratio", "0.5"), ("pack", 2), ("pack", -1), ("pack", 1.0),
       ("pack", True), ("pack", "1"), ("pack_max_tokens", 4096)]


@pytest.mark.parametrize("key,value", GOOD)
@pytest.mark.parametrize("where", ["affine-batch-v2", "affine-batch-v3", FORMAT_V4, "stage"])
def test_admission_accepts_both_ends_of_each_bound(where, key, value):
    body = stage({key: value}) if where == "stage" else top(where, {key: value})
    batch = admit(body)
    assert not isinstance(batch, str), batch
    assert (batch.stages[0][2] if where == "stage" else batch.train) == {key: value}


@pytest.mark.parametrize("key,value", BAD)
@pytest.mark.parametrize("where", ["affine-batch-v2", "affine-batch-v3", FORMAT_V4, "stage"])
def test_admission_rejects_the_next_value_outside_and_wrong_types(where, key, value):
    body = stage({key: value}) if where == "stage" else top(where, {key: value})
    assert admit(body) == ("stage_train" if where == "stage" and key == "pack_max_tokens" else "train")  # a stage names its key allowlist


@pytest.mark.parametrize("where", ["affine-batch-v3", "stage"])
def test_an_option_without_a_published_bound_is_rejected_and_old_batches_stay_valid(where):
    plain = options_params(with_bounds=False)
    for key in TRAINER_OPTION_KEYS:
        assert admit(stage({key: 0}) if where == "stage" else top(where, {key: 0}), plain) == "train"
    assert not isinstance(admit(stage({"steps": 2}), plain), str)
    assert not isinstance(admit(top("affine-batch-v3", {"steps": 2}), plain), str)
    assert not isinstance(admit({"version": "affine-batch-v1", "hotkey": HOTKEY, "groups": [GROUP]}, plain), str)


def test_every_option_is_a_stage_train_key_and_the_signal_checks_use_official_rewards():
    assert set(TRAINER_OPTION_KEYS) <= STAGE_TRAIN_KEYS and "pack_max_tokens" not in STAGE_TRAIN_KEYS
    # A heavy length penalty does not change admission: the signal and cost checks read the official rewards.
    plain, shaped = admit(top("affine-batch-v3", {})), admit(top("affine-batch-v3", {"length_penalty": 10, "target_len": 1}))
    assert (plain.n_rollouts, plain.train_token_steps, plain.groups) == (shaped.n_rollouts, shaped.train_token_steps, shaped.groups)
    both = admit(stage(dict(ALL_OPTIONS)))
    assert both.stages[0][2] == ALL_OPTIONS


# ---- the SFT guards (those without an existing test) ----


def test_sft_needs_an_official_reward_of_exactly_one():
    for value, wanted in ((1.0, ""), (1, ""), (0.999999, "sft_unverified"), (0.5, "sft_unverified"), (0.0, "sft_unverified")):
        got = check_or_rule(stage({}) | {"stages": [{"sft": [SFT]}]}, lambda p, o, c, v=value: v)
        assert got == wanted, (value, got)


def check_or_rule(body, grader):
    try:
        check_batch(json.dumps(body).encode(), HOTKEY, options_params(), tokens=Tokens(), grader=grader)
    except Invalid as exc:
        return exc.rule
    return ""


def test_an_sft_trace_counts_in_dedup_against_a_grpo_rollout_of_another_file():
    grpo = {"version": "affine-batch-v3", "hotkey": "a", "groups": [{"prompt": "p  one", "rollouts": [{"output": "the  answer\n", "reward": 1}, {"output": "x", "reward": 0}]}]}
    sft = {"version": FORMAT_V4, "hotkey": "b", "stages": [{"sft": [{"prompt": "p one", "output": " the answer"}]}]}
    other = {"version": FORMAT_V4, "hotkey": "c", "stages": [{"sft": [{"prompt": "p one", "output": "another answer"}]}]}
    left, right = normalized_rollouts(json.dumps(grpo).encode()), normalized_rollouts(json.dumps(sft).encode())
    assert rollout_overlap(left, right) == 1.0
    assert rollout_overlap(left, normalized_rollouts(json.dumps(other).encode())) == 0.0
