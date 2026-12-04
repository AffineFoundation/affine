"""The one-hour training params: no cost cap, wide miner bounds, and a round long enough for the hour."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sn120_v2.admission import TRAIN_COST, Invalid, check_batch
from sn120_v2.canonical import canonical_json
from sn120_v2.params import load_params
from sn120_v2.public import snapshot
from sn120_v2.publisher import render, train_time_rule
from sn120_v2.sim import SimWorld
from tests.test_train64k_params import WordTokens, changed_scalars

ROOT = Path(__file__).parents[1]
BEFORE = ROOT / "ops" / "live_params_before_train1h.json"
TRAIN1H = ROOT / "ops" / "train1h_params.json"
RULE = (
    "Your batch must finish training on a single B300 within 60 minutes (counted from the start of the lease) or it "
    "fails: the entry is charged, cannot win and is not paid (status `timed_out`). Everything inside the hour is up to "
    "you (data, steps, learning rate, batching, optimizer settings), within the stated format limits."
)
WIDE = {  # key: (low, high), every bound decided
    "lora_lr": (1e-12, 10.0), "adam_eps": (1e-12, 10.0), "steps": (1, 1_000_000), "minibatches": (1, 1_000_000),
    "group_size": (2, 1_000_000), "sample_temperature": (1e-6, 1e6), "rank": (1, 64), "alpha": (1e-6, 1e6),
    "global_norm_cap": (1e-12, 1e6), "sft_weight": (0.0, 1e6),
}
HOTKEY = "5TrainOneHour"


def batch(train=None, output="word " * 40, rollouts=2) -> bytes:
    body = {"version": "affine-batch-v3", "hotkey": HOTKEY,
            "groups": [{"prompt": "p", "rollouts": [{"output": output, "reward": float(i % 2)} for i in range(rollouts)]}]}
    return canonical_json(body | ({"train": train} if train is not None else {}))


def test_the_file_changes_only_the_approved_keys():
    before, after = json.loads(BEFORE.read_text()), json.loads(TRAIN1H.read_text())
    assert {key for key in before if before[key] != after[key]} == {"max_train_token_steps", "round_time_limit_s", "lease_timeout_s", "recipe"}
    assert {key for key in before["recipe"] if before["recipe"][key] != after["recipe"][key]} == {"miner_bounds"}
    changes = changed_scalars(before, after)
    assert {key: changes[key] for key in ("max_train_token_steps", "round_time_limit_s", "lease_timeout_s")} == {
        "max_train_token_steps": (22_130_000, 0), "round_time_limit_s": (10_800, 12_600), "lease_timeout_s": (12_000, 13_800)}
    assert all(key.startswith("recipe.miner_bounds.") for key in set(changes) - {"max_train_token_steps", "round_time_limit_s", "lease_timeout_s"})
    old, new = load_params(BEFORE), load_params(TRAIN1H)
    assert old.params_hash == "7838317829e36ebbf769b0b150fbbd45e18984da4d7fe9b97d7ebca1bf7ff6f7"
    assert new.params_hash == "6c746bf036c28416c0fbe3ed13bbf2c3c4a16e68bc65d5c0320ca81bb92cfe91"
    assert new.to_dict() == after and old.to_dict() == before
    assert new.recipe.code_digest == old.recipe.code_digest == "cac896e4b4c825522e57cdaa15406052f35de4074f068c6eb240f16a8db12e0b"
    unchanged = lambda recipe: {key: value for key, value in recipe.for_miner({}).to_dict().items() if key != "miner_bounds"}
    assert unchanged(new.recipe) == unchanged(old.recipe), "a file that sets nothing trains exactly as before"


def test_the_round_holds_the_hour_and_the_scoring_after_it():
    new = load_params(TRAIN1H)
    assert new.train_time_budget_s == 3600 and new.max_train_token_steps == 0
    assert new.lease_timeout_s >= new.round_time_limit_s
    # The scoring keeps the window it had before the change: 12600 - 600 - 3600 = 10800 - 600 - 1800.
    assert new.round_time_limit_s - new.promote_reserve_s - new.train_time_budget_s == 8400
    assert new.lease_timeout_s - new.round_time_limit_s == load_params(BEFORE).lease_timeout_s - load_params(BEFORE).round_time_limit_s


def test_every_bound_is_wide_and_decided_and_the_module_choices_stay():
    old, new = load_params(BEFORE), load_params(TRAIN1H)
    bounds = {bound.key: bound for bound in new.recipe.miner_bounds}
    assert {key: (bound.low, bound.high) for key, bound in bounds.items() if not bound.choices} == WIDE
    assert all(bound.decided for bound in bounds.values())
    assert bounds["target_modules"] == old.recipe.bound("target_modules")


@pytest.mark.parametrize("key", sorted(WIDE))
def test_both_ends_of_a_bound_are_valid_and_the_next_value_outside_is_not(key):
    params, (low, high) = load_params(TRAIN1H), WIDE[key]
    integer = params.recipe.bound(key).integer
    for value in (low, high):
        value = int(value) if integer else float(value)
        assert check_batch(batch({key: value}), HOTKEY, params).train == {key: value}
    outside = (low - 1, high + 1) if integer else (low / 2 if low > 0 else -1e-12, high * 2)
    for value in outside:
        with pytest.raises(Invalid, match="train"):
            check_batch(batch({key: value}), HOTKEY, params)


def test_sft_weight_above_one_is_valid_and_a_negative_one_is_not():
    params = load_params(TRAIN1H)
    assert params.recipe.for_miner({"sft_weight": 2.5}).sft_weight == 2.5
    assert check_batch(batch({"sft_weight": 2.5}), HOTKEY, params).train == {"sft_weight": 2.5}
    with pytest.raises(Invalid, match="train"):
        check_batch(batch({"sft_weight": -0.5}), HOTKEY, params)


def test_with_cap_zero_a_huge_file_is_admitted_and_the_old_cap_rejects_it():
    huge = batch({"steps": 64}, output="word " * 60_000, rollouts=6)  # 64 is inside both sets of bounds
    admitted = check_batch(huge, HOTKEY, load_params(TRAIN1H), tokens=WordTokens())
    assert admitted.checked == ("format", "tokens") and admitted.train_token_steps > 22_130_000
    with pytest.raises(Invalid) as error:
        check_batch(huge, HOTKEY, load_params(BEFORE), tokens=WordTokens())
    assert error.value.rule == TRAIN_COST


def rendered(tmp_path, path) -> tuple[dict, str]:
    params = load_params(path)
    world = SimWorld(tmp_path / path.stem, params)
    snap = snapshot(world.controller.state, params, 1_800_000_000)
    first, second = render(snap, "https://example.org", "https://example.org/links"), render(snap, "https://example.org", "https://example.org/links")
    assert first == second, "the same snapshot renders the same bytes"
    return json.loads(first[0]), first[1].decode()


def test_the_new_text_states_the_hour_rule_and_no_cost_cap(tmp_path):
    doc, text = rendered(tmp_path, TRAIN1H)
    assert train_time_rule(load_params(TRAIN1H)) == RULE and RULE in " ".join(text.split())
    training = doc["contract"]["training"]
    assert (training["train_time_budget_s"], training["train_timeout_status"]) == (3600, "timed_out")
    assert training["train_time_rule"] == RULE and doc["contract"]["training_time_floor"] is None
    flat = " ".join(text.split())
    assert "22,130,000" not in flat and "22130000" not in flat and "Worked example" not in flat
    assert "There is no cap on the cost now (`max_train_token_steps` is 0)." in flat
    assert "| `max_train_token_steps` | 0 |" in text and "| `round_time_limit_s` | 12600 |" in text


def test_the_old_params_still_render_with_their_cap(tmp_path):
    doc, text = rendered(tmp_path, BEFORE)
    flat = " ".join(text.split())
    assert "Worked example of the cap 22,130,000: with steps=16 the token budget is 1,383,125 (integer floor)." in flat
    assert "within 60 minutes (counted from the start of the lease)" in flat and "The cost cap above (22130000 token-steps) also applies to one file." in flat
    assert doc["contract"]["training"]["train_timeout_status"] == "timed_out"
