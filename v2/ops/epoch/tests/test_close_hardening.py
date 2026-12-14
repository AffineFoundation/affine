"""Close hardening 2026-12-14: eligibility exit codes, audit of every complete batch, seed privacy/reveal, fresh seeds, banks, pause/next-ready markers."""
import json

import pytest

from conftest import digest_for, outcome
from sn120_epoch import close_epoch, config as cfgmod, open_epoch, state as st
from test_e2e import RECORDS, build, run_dispatch


def opened(tmp_path, hooks_factory, crown_bar="none", codes=None, seeds=("seedfresh2",)):
    cfg = build(tmp_path, crown_bar)
    hooks, runs = hooks_factory(tmp_path, seeds=seeds, codes=codes)
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, lambda *_: None) == 0
    run_dispatch(tmp_path, RECORDS)
    return cfg, hooks, runs


def test_eligibility_error_aborts_close_and_writes_nothing(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory, codes={"elig": 2})
    out = []
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 1
    assert "eligibility" in "\n".join(out)
    assert st.latest(tmp_path)["status"] == "running" and (tmp_path / "EPOCH_OPEN").exists()
    assert not list(st.epochs_dir(tmp_path).glob("*crown-plan*"))


def test_ineligible_batches_cannot_win(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory, codes={"elig": 1})
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, lambda *_: None) == 0
    result = st.latest(tmp_path)["result"]
    assert result["winner"] is None and not result["crown"]
    assert result["reason"] == "every candidate failed the eligibility hook"
    assert result["eligibility"]["checked"] == 3 and len(result["eligibility"]["failed"]) == 3


def test_every_complete_batch_is_audited_once(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory)
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, lambda *_: None) == 0
    elig = [c for c in runs.calls if c[0] == "elig"]
    assert len(elig) == 3 and len({c[1] for c in elig}) == 3
    assert st.latest(tmp_path)["result"]["eligibility"] == {"checked": 3, "failed": []}


def test_missing_eligibility_cmd_refuses_to_crown(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory)
    data = json.loads(cfg.read_text()); data["eligibility_cmd"] = []; cfg.write_text(json.dumps(data))
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, lambda *_: None) == 1
    assert st.latest(tmp_path)["status"] == "running"


def test_epoch1_seed_stays_private_epoch2_reveals(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory, crown_bar="bonferroni")
    out = []
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 0
    state = st.latest(tmp_path)
    assert state["draw"]["seed_private"] and state["draw"]["seed"] is None
    assert not (st.epochs_dir(tmp_path) / "epoch-0001.seed-reveal.json").exists()
    assert "refseed1" not in "\n".join(out) + json.dumps(state)
    from sn120_epoch import publish
    block = publish.public_block(state)
    assert block["rules"]["seed"] is None and block["rules"]["seed_policy"].startswith("private")
    assert "refseed1" not in json.dumps(block) and "refseed1" not in publish.llms_section(state, cfgmod.load(cfg))
    assert (tmp_path / "EPOCH_PAUSED").exists() and not (tmp_path / "EPOCH_OPEN").exists()
    assert not (tmp_path / "EPOCH_NEXT_READY").exists()  # fresh draw has no bank yet


def test_epoch2_fresh_seed_is_not_round_seed_and_is_revealed_at_close(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory, crown_bar="bonferroni", seeds=("refseed1", "seedfresh2"))
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, lambda *_: None) == 0
    data = json.loads(cfg.read_text()) | {"bank_building": True, "king_bank_name": "e2bank"}
    cfg.write_text(json.dumps(data))
    hooks2, _ = hooks_factory(tmp_path, seeds=("refseed1", "seedfresh2"))
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks2, lambda *_: None) == 0
    state = st.active(tmp_path)
    assert st.seed_path(tmp_path, 2).read_text().strip() == "seedfresh2"  # refseed1 (= head round_seed) was skipped
    assert state["draw"]["source"] == "fresh" and not state["draw"]["seed_private"] and state["draw"]["seed"] is None
    run_dispatch(tmp_path, RECORDS)
    bank = tmp_path / "kingbank" / "e2bank" / "bank.json"
    bank.parent.mkdir()
    bank.write_text(json.dumps({"head_version_id": state["head_version_id"], "draw_digest": digest_for("seedfresh2"),
                                "null_outcomes": [outcome(0.5)] * 2}))
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks2, lambda *_: None) == 0
    closed = st.latest(tmp_path)
    assert closed["draw"]["seed"] == "seedfresh2"
    reveal = json.loads((st.epochs_dir(tmp_path) / "epoch-0002.seed-reveal.json").read_text())
    assert reveal["seed"] == "seedfresh2"


def test_bank_for_another_draw_blocks_epoch2(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory, crown_bar="bonferroni")
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, lambda *_: None) == 0
    data = json.loads(cfg.read_text()) | {"bank_building": True}  # king_bank_name still epoch 1's bank
    cfg.write_text(json.dumps(data))
    out = []
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, out.append) == 1
    assert "different draw" in "\n".join(out) and st.latest(tmp_path)["epoch_id"] == 1


def test_next_ready_marker_with_predrawn_seed_and_bank(tmp_path, hooks_factory):
    cfg = build(tmp_path, "bonferroni")
    hooks, runs = hooks_factory(tmp_path)
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, lambda *_: None) == 0
    run_dispatch(tmp_path, RECORDS)
    st.seed_path(tmp_path, 2).write_text("predrawn2\n")
    bank = tmp_path / "kingbank" / "e2bank" / "bank.json"
    bank.parent.mkdir()
    bank.write_text(json.dumps({"head_version_id": "51f86a13" + "0" * 56, "draw_digest": digest_for("predrawn2"),
                                "null_outcomes": [outcome(0.5)] * 2}))
    data = json.loads(cfg.read_text()) | {"king_bank_name": "e2bank"}
    cfg.write_text(json.dumps(data))
    # open_epoch reads the epoch-1 frozen bank from state; only the readiness probe uses the new name
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, lambda *_: None) == 0
    assert (tmp_path / "EPOCH_NEXT_READY").exists() and (tmp_path / "EPOCH_PAUSED").exists()
    assert st.seed_path(tmp_path, 2).read_text().strip() == "predrawn2"


def test_record_for_another_batch_aborts_close(tmp_path, hooks_factory):
    cfg, hooks, runs = opened(tmp_path, hooks_factory)
    state = st.active(tmp_path)
    seat = state["cohort"][0]["seat"]
    from conftest import write_tgz
    write_tgz(tmp_path / "results" / seat / "seat.tgz", {"status": "decided", "challenger_outcomes": [outcome(0.9)],
                                                         "batch_sha256": "f" * 64})
    out = []
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 1
    assert "epoch pin" in "\n".join(out) and st.latest(tmp_path)["status"] == "running"
