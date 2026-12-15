import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "av"))
from publish_epoch_status import epoch_status, publish


def epoch(tmp_path, number, status, cohort=(), **extra):
    directory = tmp_path / "state" / "epochs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"epoch-{number:04d}.json"
    path.write_text(json.dumps({
        "status": status,
        "cohort": [{"status": state, "hotkey": "private", "batch_sha256": "secret"}
                   for state in cohort],
        **extra,
    }))
    return path


def test_no_epochs_waits_for_the_first(tmp_path):
    (tmp_path / "state" / "epochs").mkdir(parents=True)
    result = epoch_status(tmp_path)
    assert (result["epoch"], result["state"], result["last_closed"]) == (1, "waiting", None)
    assert result["text"] == "Epoch 1 open for submissions — starts at the first paid batch"


@pytest.mark.parametrize("status", ["open", "running", "scoring"])
def test_running_counts_only_terminal_cohort_entries(tmp_path, status):
    epoch(tmp_path, 3, status, ["done", "running", "infra", "failed", "scoring"])
    result = epoch_status(tmp_path)
    assert (result["state"], result["epoch"], result["finished"], result["total"]) == ("running", 3, 3, 5)
    assert result["text"] == "Epoch 3 running: 3 of 5 evaluations finished"


def test_completed_cohort_is_closing(tmp_path):
    epoch(tmp_path, 4, "scoring", ["done", "invalid", "interrupted"])
    result = epoch_status(tmp_path)
    assert (result["state"], result["finished"], result["total"]) == ("closing", 3, 3)
    assert result["text"] == "Epoch 4 closing: crowning the best batch"


@pytest.mark.parametrize("winner", [
    {"uid": 84, "hotkey": "private-hotkey"},
    {"uid": 84, "seat": "private-seat", "hotkey": "private-hotkey"},
])
def test_closed_result_winner_dict_provides_only_its_uid(tmp_path, winner):
    path = epoch(tmp_path, 6, "closed", ["done"], closed_at="2026-12-15T00:30:00Z",
                 result={"winner": winner})
    Path(f"{path.with_suffix('')}.crown-plan.json").write_text('{"crown":true,"uid":99}')
    result = epoch_status(tmp_path)
    assert result["last_closed"]["winner_uid"] == 84
    assert set(result["last_closed"]) == {"epoch", "closed_at", "crown", "winner_uid"}
    assert "private" not in json.dumps(result)


def test_closed_crown_plan_uid_is_the_last_fallback(tmp_path):
    path = epoch(tmp_path, 6, "closed", ["done"], closed_at="2026-12-15T00:30:00Z",
                 result={"winner": {"hotkey": "private-hotkey", "seat": "private-seat"}})
    Path(f"{path.with_suffix('')}.crown-plan.json").write_text(
        '{"crown":true,"uid":99,"hotkey":"private-hotkey","seat":"private-seat"}')
    result = epoch_status(tmp_path)
    assert result["last_closed"]["winner_uid"] == 99
    assert "private" not in json.dumps(result)


def test_direct_winner_uid_takes_precedence_and_bool_is_not_a_uid(tmp_path):
    path = epoch(tmp_path, 6, "closed", ["done"],
                 result={"winner_uid": 42, "winner": {"uid": 84}})
    Path(f"{path.with_suffix('')}.crown-plan.json").write_text('{"crown":true,"uid":99}')
    assert epoch_status(tmp_path)["last_closed"]["winner_uid"] == 42
    path.write_text(json.dumps({"status": "closed", "cohort": [], "result": {"winner_uid": True}}))
    assert epoch_status(tmp_path)["last_closed"]["winner_uid"] == 99


def test_crown_plan_uid_requires_crown_true(tmp_path):
    path = epoch(tmp_path, 6, "closed", ["failed"], result={"winner": {"uid": "84"}})
    Path(f"{path.with_suffix('')}.crown-plan.json").write_text('{"crown":false,"uid":99}')
    assert epoch_status(tmp_path)["last_closed"]["winner_uid"] is None


def test_closed_crown_plan_waits_for_apply(tmp_path):
    path = epoch(tmp_path, 5, "closed", ["done"], closed_at="2026-12-15T00:00:00Z",
                 result={"winner_uid": 42, "seed": "private"})
    Path(f"{path.with_suffix('')}.crown-plan.json").write_text('{"crown":true}')
    result = epoch_status(tmp_path)
    assert result["state"] == "closing"
    assert result["last_closed"] == {
        "epoch": 5, "closed_at": "2026-12-15T00:00:00Z", "crown": True, "winner_uid": 42,
    }
    assert "private" not in json.dumps(result)

    Path(f"{path.with_suffix('')}.crowned.json").write_text("{}")
    assert epoch_status(tmp_path)["state"] == "waiting"
    assert epoch_status(tmp_path)["epoch"] == 6


def test_closed_without_crown_waits_for_next(tmp_path):
    epoch(tmp_path, 7, "closed", ["failed"], closed_at="2026-12-15T01:00:00Z")
    result = epoch_status(tmp_path)
    assert result["epoch"] == 8 and result["state"] == "waiting"
    assert result["last_closed"]["crown"] is False


def test_publish_atomically_creates_a_world_readable_public_file(tmp_path):
    root, site = tmp_path / "root", tmp_path / "site"
    root.mkdir()
    epoch(root, 1, "running", ["done", "running"])
    publish(root, site)
    output = site / "public" / "epoch-status.json"
    result = json.loads(output.read_text())
    assert output.stat().st_mode & 0o777 == 0o644
    assert result["generated_at"].endswith("Z")
    assert set(result) == {"schema", "generated_at", "epoch", "state", "finished", "total", "text", "last_closed"}
    assert not list(output.parent.glob("*.tmp"))
