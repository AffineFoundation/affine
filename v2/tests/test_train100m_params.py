"""The 100-minute training params: same rules as the one-hour file, with a longer training window from the lease."""
from __future__ import annotations

import json
from pathlib import Path

from sn120_v2.params import load_params
from sn120_v2.publisher import train_time_rule
from tests.test_train1h_params import TRAIN1H, rendered

ROOT = Path(__file__).parents[1]
TRAIN100M = ROOT / "ops" / "train100m_params.json"
RULE = (
    "Your batch must finish training on a single B300 within 100 minutes (counted from the start of the lease) or it "
    "fails: the entry is charged, cannot win and is not paid (status `timed_out`). Everything inside those 100 minutes "
    "is up to you (data, steps, learning rate, batching, optimizer settings), within the stated format limits."
)


def test_the_file_changes_only_the_three_timing_keys():
    before, after = json.loads(TRAIN1H.read_text()), json.loads(TRAIN100M.read_text())
    assert {key for key in before if before[key] != after[key]} == {
        "train_time_budget_s", "round_time_limit_s", "lease_timeout_s"
    }
    old, new = load_params(TRAIN1H), load_params(TRAIN100M)
    assert old.params_hash == "6c746bf036c28416c0fbe3ed13bbf2c3c4a16e68bc65d5c0320ca81bb92cfe91"
    assert new.params_hash == "ecc55e2989c1ab4e25c5511c0ec23d453f8d754752194265dc631341b68a96f3"
    assert new.to_dict() == after and old.to_dict() == before
    assert new.recipe == old.recipe
    assert new.recipe.code_digest == "cac896e4b4c825522e57cdaa15406052f35de4074f068c6eb240f16a8db12e0b"
    assert (new.train_time_budget_s, new.round_time_limit_s, new.lease_timeout_s) == (6000, 15000, 16200)
    # Same scoring window (8400 s) and the same 1200 s lease margin as the one-hour file.
    assert new.round_time_limit_s - new.promote_reserve_s - new.train_time_budget_s == 8400
    assert new.lease_timeout_s - new.round_time_limit_s == old.lease_timeout_s - old.round_time_limit_s == 1200
    assert new.max_train_token_steps == 0
    assert 0 < new.train_time_budget_s < new.round_time_limit_s - new.promote_reserve_s
    assert new.lease_timeout_s >= new.round_time_limit_s


def test_the_public_text_states_one_hundred_minutes(tmp_path):
    doc, text = rendered(tmp_path, TRAIN100M)
    assert train_time_rule(load_params(TRAIN100M)) == RULE and RULE in " ".join(text.split())
    training = doc["contract"]["training"]
    assert (training["train_time_budget_s"], training["train_timeout_status"]) == (6000, "timed_out")
    assert training["train_time_counted_from"] == "the start of the lease"
    assert training["train_time_rule"] == RULE
    flat = " ".join(text.split())
    assert "within 100 minutes (counted from the start of the lease)" in flat
    assert "within 60 minutes (counted from the start of the lease)" not in flat
    assert "Everything inside those 100 minutes is up to you" in flat
    assert "| `train_time_budget_s` | 6000 |" in text
    assert "| `round_time_limit_s` | 15000 |" in text
    assert "| `lease_timeout_s` | 16200 |" in text
    assert "22,130,000" not in flat and "There is no cap on the cost now (`max_train_token_steps` is 0)." in flat
