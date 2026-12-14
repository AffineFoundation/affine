import json
from pathlib import Path

import pytest

from sn120_epoch import config

SHIPPED = Path(__file__).resolve().parents[1] / "epoch_config.json"


def test_shipped_config_records_owner_decisions():
    cfg = config.load(SHIPPED)
    assert cfg["crown_bar"] == "none" and cfg["participant_cap"] is None
    assert cfg["epoch1_seed_source"] == "head_refjob"
    assert config.undecided(cfg) == []
    assert cfg["decided_by"]["crown_bar"] == "Jacob Steeves 2026-12-14 16:03 UTC"


def test_code_defaults_are_undecided():
    cfg = config.load()
    assert config.undecided(cfg) == ["crown_bar", "participant_cap"]
    assert cfg["n_tasks"] == 4000 and cfg["auto_crown"] is False and cfg["auto_next"] is False


@pytest.mark.parametrize("bad", [
    {"crown_bar": "max"}, {"fwer": 0}, {"participant_cap": 0}, {"participant_cap": True},
    {"n_tasks": 2000}, {"epoch1_seed_source": "head_refjob"}, {"tie_break": "latest"},
    {"auto_crown": True}, {"crown_cmd": "crown"}, {"capacity": {"target_gpus": 0}}, {"surprise": 1},
])
def test_invalid_configs_raise(bad):
    with pytest.raises(config.ConfigError):
        config.load(overrides=bad)


def test_bonferroni_switch_and_fill(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"crown_bar": "bonferroni", "participant_cap": 5,
                                "decided_by": {"crown_bar": "x", "participant_cap": "y"}}))
    cfg = config.load(path)
    assert cfg["crown_bar"] == "bonferroni" and cfg["participant_cap"] == 5 and cfg["fwer"] == 0.10
    assert config.fill(["c", "{seat}", "--e", "{epoch}"], seat="s1", epoch=3) == ["c", "s1", "--e", "3"]
