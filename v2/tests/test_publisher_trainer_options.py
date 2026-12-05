"""Public docs of the trainer options: per-key bound text only while a bound is published."""
from __future__ import annotations

import dataclasses
import json

from sn120_v2 import publisher
from sn120_v2.admission import STAGE_TRAIN_KEYS
from sn120_v2.params import TRAINER_OPTION_KEYS, TRAINER_OPTION_MINER_BOUNDS, MinerBound, load_params
from sn120_v2.public import snapshot
from sn120_v2.sim import SimWorld
from tests.test_train100m_params import RULE, TRAIN100M

FORMULAS = (
    "shaped = reward - `length_penalty` * max(0, L - `target_len`) / `target_len`",
    "L is the count of output tokens as tokenized for training, before any training cut",
    "applied to GRPO rewards before the group advantages, in training only",
    "The scorer is unchanged, and admission's signal and trainable-row checks use the official rewards. SFT rows are not shaped.",
    "may go in top-level `train` or in a v4 stage `train`. Each stage has a fresh Adam, so the schedule and the length shaping are per stage.",
    "total updates = `steps` * min(`minibatches`, active rows)",
    "`lora_lr` * (u + 1) / `warmup_steps`",
    "reaches the floor `lora_lr` * `min_lr_ratio` at the last update, with p = k / (D - 1)",
    "Linear: `lora_lr` - (`lora_lr` - floor) * p. Cosine: floor + (`lora_lr` - floor) * (1 + cos(pi p)) / 2.",
    "Constant keeps `lora_lr`. One remaining update uses `lora_lr`.",
    "`pack` changes speed only: the same math within float tolerance, and the default 0 reproduces the unpacked path exactly.",
    "length-sorted right-padded micro-batches, exact by causality",
    "validator-owned `pack_max_tokens`",
    "The SFT mix is unchanged.",
)


def flat(text: str) -> str:
    return " ".join(text.split())


def options_params():
    plain = load_params(TRAIN100M)
    bounds = plain.recipe.miner_bounds + TRAINER_OPTION_MINER_BOUNDS
    return plain, dataclasses.replace(plain, recipe=dataclasses.replace(plain.recipe, miner_bounds=bounds))


def rendered(tmp_path, params, name):
    world = SimWorld(tmp_path / name, params)
    mining, llms = publisher.render(snapshot(world.controller.state, params, 1_800_000_000), "https://example.org", "https://example.org/links")
    assert publisher.check_pair(mining, llms) == []
    return json.loads(mining), llms.decode()


def test_published_trainer_options_state_each_bound_default_and_formula(tmp_path):
    _, params = options_params()
    doc, text = rendered(tmp_path, params, "options")
    one_line = flat(text)
    rows = {row["key"]: row for row in doc["contract"]["miner_settable"]}
    for bound in TRAINER_OPTION_MINER_BOUNDS:
        default = getattr(params.recipe, bound.key)
        allowed = publisher.bound_text(bound)
        assert f"`{bound.key}`: Allowed: {allowed}. Default: {publisher.show(default)}." in one_line
        assert f"| `train.{bound.key}` |" in text
        assert rows[bound.key]["allowed"] == allowed and rows[bound.key]["default"] == default
        assert doc["params"]["recipe"][bound.key] == default  # the visible effective default
    assert publisher.bound_text(params.recipe.bound("lr_decay")) == "one of: constant, cosine, linear"
    assert "a non-empty subset of constant" not in one_line
    for phrase in FORMULAS:
        assert phrase in one_line, phrase
    assert "The learning rate of each update follows the schedule" in one_line
    assert "The learning rate has no schedule." not in one_line
    training = doc["contract"]["training"]
    assert set(TRAINER_OPTION_KEYS) <= set(training["stage_train_keys"]) == STAGE_TRAIN_KEYS
    options = training["trainer_options"]
    assert options["published"] == list(TRAINER_OPTION_KEYS) == options["keys"]
    assert options["pack_max_tokens"] == params.recipe.train_max_context_tokens
    assert options["defaults"] == {"length_penalty": 0.0, "target_len": 65536, "warmup_steps": 0, "lr_decay": "constant", "min_lr_ratio": 0.0, "pack": 0}
    assert training["train_time_rule"] == RULE and RULE in one_line
    assert "pack_max_tokens" not in rows


def test_plain_train100m_lists_the_keys_but_states_no_option_bound(tmp_path):
    plain, _ = options_params()
    doc, text = rendered(tmp_path, plain, "plain")
    one_line = flat(text)
    for key in TRAINER_OPTION_KEYS:
        assert f"`{key}`: Allowed:" not in one_line and f"| `train.{key}` |" not in text
        assert key not in doc["params"]["recipe"]  # canonical omission and no visible default for an unpublished key
    assert "one of: constant, cosine, linear" not in one_line
    for phrase in FORMULAS[:5]:
        assert phrase not in one_line
    assert "this recipe publishes no MinerBound for them, so a file may not set them at either level" in one_line
    assert "The learning rate has no schedule." in one_line
    training = doc["contract"]["training"]
    assert training["stage_train_keys"] == sorted(STAGE_TRAIN_KEYS) and set(TRAINER_OPTION_KEYS) <= set(training["stage_train_keys"])
    assert doc["contract"]["batch_file"]["v4"]["stage_train_keys"] == sorted(STAGE_TRAIN_KEYS)
    assert training["trainer_options"]["published"] == []
    assert training["train_time_rule"] == RULE and RULE in one_line


def test_a_scalar_choice_bound_reads_as_one_value():
    assert publisher.bound_text(MinerBound("lr_decay", choices=("constant", "cosine", "linear"), scalar=True)) == "one of: constant, cosine, linear"
    assert publisher.bound_text(MinerBound("target_modules", choices=("q_proj", "k_proj"))).startswith("a list: a non-empty subset of q_proj, k_proj")
