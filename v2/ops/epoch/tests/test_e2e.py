"""Simulated epochs: open -> dispatch_gate loop -> mark_done -> close, both crown bars."""
import json
from collections import Counter

import pytest

from conftest import HEAD, N, digest_for, outcome, write_tgz
from sn120_epoch import close_epoch, dispatch_gate as dg, open_epoch, state as st
from sn120_epoch.util import read_jsonl

HK = {name: f"5H{name}{name.lower() * 6}{'q' * 38}" for name in "ABCDEF"}
BATCH = {"A": "a" * 64, "B": "b" * 64, "C1": "c1" * 32, "C2": "c2" * 32, "D": "d" * 64, "E": "e" * 64, "F": "f" * 64}
UID = {"A": 10, "B": 11, "C": 12, "D": 13, "E": 14, "F": 15}
SEAT_B = f"11-{HK['B'][:8]}-bbbbbbbb"
SEAT_C = f"12-{HK['C'][:8]}-c1c1c1c1"


def line(name, batch, checked):
    return {"batch_sha256": batch, "checked_at": checked, "coldkey": "5Ccold" + name, "demoted": False,
            "fee": "charged", "file_valid": True, "file_verdict": "valid", "front": False, "held": False,
            "hotkey": HK[name], "position": UID[name], "registration_block": 1, "uid": UID[name], "valid_ahead": 0}


def debit(name, batch, seat, exempt=True, nano=0, cold=None):
    return {"batch_sha256": batch, "coldkey": cold or "5Ccold" + name, "exempt": exempt, "hotkey": HK[name],
            "nano": nano, "seat": seat, "seated_utc": "2026-12-13T00:00:00Z", "uid": UID[name]}


def build(root, crown_bar):
    w = lambda p, d: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(d)))
    w(root / "site" / "head.json", {"head": {"version_id": HEAD, "king": {"uid": 7, "hotkey": "5Hking"}}})
    w(root / "refjob.json", {"round_seed": "refseed1", "king_bank_path": "x", "decision": {}, "contract": {}})
    w(root / "kingbank" / "51f86a13-s4000-k8" / "bank.json",
      {"schema": "sn120-liquid-king-bank-v1", "head_version_id": HEAD, "draw_digest": digest_for("refseed1"),
       "null_outcomes": [outcome(0.5, offset=k) for k in range(8)]})
    w(root / "state" / "public-queue-refresh.json", {"queue": {"line": [
        line("A", BATCH["A"], 1797180000), line("B", BATCH["B"], 1797170000), line("C", BATCH["C2"], 1797185000),
        line("D", BATCH["D"], 1797181000), line("E", BATCH["E"], 1797182000), line("F", BATCH["F"], 1797160000)],
        "files": {"verdicts": [line("C", BATCH["C1"], 1797165000)]}}})
    (root / "evalfee" / "state").mkdir(parents=True)
    w(root / "evalfee" / "config.json", {"eval_fee_gamma": 30})
    (root / "evalfee" / "state" / "credits.jsonl").write_text(
        json.dumps({"block": 9715000, "coldkey": "5CcoldAD", "nano": 20, "key": "k"}) + "\n")
    debits = [debit("A", BATCH["A"], "sA", False, 10, "5CcoldAD"), debit("D", BATCH["D"], "sD", False, 10, "5CcoldAD"),
              debit("B", BATCH["B"], SEAT_B), debit("C", BATCH["C1"], SEAT_C),
              debit("E", BATCH["E"], "sE"), debit("F", BATCH["F"], "sF")]
    (root / "evalfee" / "state" / "debits.jsonl").write_text("".join(json.dumps(d) + "\n" for d in debits))
    w(root / "state" / f"aborted-at-freeze-{HEAD[:8]}.json", [SEAT_B, SEAT_C])
    for seat, name, batch in ((SEAT_B, "B", BATCH["B"]), (SEAT_C, "C", BATCH["C1"])):
        w(root / "seats" / seat / "seat.json", {"seat": seat, "uid": UID[name], "hotkey": HK[name], "position": 1,
                                               "registration_block": 1, "batch_sha256": batch, "head": HEAD,
                                               "irt_snapshot_id": "s", "prepared_utc": "x", "decision": {},
                                               "task_range": [0, 2000]})
    w(root / "disqualified_seats.json", {"schema": "sn120-disqualified-seats-1",
                                         "seats": {f"15-{HK['F'][:8]}-ffffffff": {"reason": "copy"}}})
    (root / "EPOCH_PAUSED").write_text("")
    (root / "DISPATCH_FROZEN").write_text("")
    cfg = {"crown_bar": crown_bar, "participant_cap": None,
           "decided_by": {"crown_bar": "Jacob Steeves 2026-12-14 16:03 UTC", "participant_cap": "Jacob Steeves 2026-12-14 16:03 UTC"},
           "epoch1_seed_source": "head_refjob", "head_refjob": str(root / "refjob.json"),
           "prepare_cmd": ["prep", "{uid}", "{hotkey}", "{batch}", "{seat}"], "eligibility_cmd": ["elig", "{seat}"],
           "king_bank_name": "51f86a13-s4000-k8", "paths": {"liquid_root": str(root), "site": None, "weights_state": "/nonexistent"}}
    (root / "cfg.json").write_text(json.dumps(cfg))
    return root / "cfg.json"


RECORDS = {10: {"status": "decided", "challenger_outcomes": [outcome(0.30)]},
           11: {"status": "decided", "challenger_outcomes": [outcome(0.40)]},
           12: {"status": "decided", "challenger_outcomes": [outcome(0.45), outcome(0.45, offset=3)]},
           13: {"status": "infra", "challenger_outcomes": [outcome(0.9)[:700]]},
           14: {"status": "invalid_batch", "challenger_outcomes": []}}


def run_dispatch(root, records):
    assigned = []
    while (seat := dg.next_seat(st.active(root), assigned)) is not None:
        assigned.append(seat)
        dg.mark_running(root, seat)
        uid = int(seat.split("-")[0])
        write_tgz(root / "results" / seat / "seat.tgz", records[uid])
        dg.mark_done(root, seat, dg.read_record(root / "results" / seat / "seat.tgz"))
    return assigned


def assert_no_double_charge(root):
    consumed = Counter(r["credit"] for r in read_jsonl(st.ledger_path(root)) if r["kind"] == "credit_consumed")
    assert consumed and max(consumed.values()) == 1


@pytest.mark.parametrize("crown_bar", ["none", "bonferroni"])
def test_full_epoch(tmp_path, hooks_factory, crown_bar):
    cfg = build(tmp_path, crown_bar)
    out = []
    # First apply fails at seat preparation; the re-run resumes the draft.
    bad, _ = hooks_factory(tmp_path, codes={"prep": 1})
    with pytest.raises(RuntimeError):
        open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], bad, out.append)
    assert st.latest(tmp_path)["status"] == "draft"
    for p in (tmp_path / "seats").glob("*-e0001"):
        (p / "job.template.json").unlink()
    hooks, runs = hooks_factory(tmp_path)
    assert open_epoch.main(["--config", str(cfg)], hooks, out.append) == 0  # dry-run over a draft
    assert open_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 2
    assert open_epoch.main(["--config", str(cfg), "--apply", "--skip-check", "--i-have-owner-decision"], hooks, out.append) == 2
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, out.append) == 0
    assert "refseed1" not in "\n".join(out)
    assert f"removed {tmp_path / 'EPOCH_PAUSED'}" in out and not (tmp_path / "DISPATCH_FROZEN").exists()
    assert (tmp_path / "EPOCH_OPEN").read_text().strip() == "1"

    state = st.active(tmp_path)
    assert state["status"] == "open" and state["draw"]["seed"] is None and state["king_bank"]["ready"]
    by_uid = {e["uid"]: e for e in state["cohort"]}
    assert sorted(by_uid) == [10, 11, 12, 13, 14]  # F disqualified
    assert {"uid": 15, "hotkey": HK["F"], "reason": "disqualified"} in state["exclusions"]
    assert by_uid[11]["source"] == by_uid[12]["source"] == "carry_interrupted"
    assert by_uid[12]["swapped_from"] == BATCH["C1"] and by_uid[12]["batch_sha256"] == BATCH["C2"]
    assert [e["uid"] for e in sorted(state["cohort"], key=lambda e: e["queue_pos"])] == [12, 11, 14, 10, 13]
    reserved = [r for r in read_jsonl(st.ledger_path(tmp_path)) if r["kind"] == "credit_reserved"]
    assert len(reserved) == 5
    seat_c = by_uid[12]["seat"]
    template = json.loads((tmp_path / "seats" / seat_c / "job.template.json").read_text())
    assert template["round_seed"] == "refseed1"
    assert template["king_bank_path"] == "/root/liq/kingbank/51f86a13-s4000-k8.json"
    seat_json = json.loads((tmp_path / "seats" / seat_c / "seat.json").read_text())
    assert seat_json["no_early_stop"] and seat_json["epoch"] == 1 and seat_json["task_range"] == [0, N]
    # Re-running open refuses (epoch already open) and writes nothing.
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, out.append) == 1

    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 1  # not terminal
    assigned = run_dispatch(tmp_path, RECORDS)
    assert [int(s.split("-")[0]) for s in assigned] == [12, 11, 14, 10, 13]
    state = st.active(tmp_path)
    assert {e["uid"]: e["status"] for e in state["cohort"]} == {10: "done", 11: "done", 12: "done", 13: "infra", 14: "invalid"}

    assert close_epoch.main(["--config", str(cfg)], hooks, out.append) == 0  # dry-run
    assert st.latest(tmp_path)["status"] == "running"
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 0
    state = st.latest(tmp_path)
    assert state["status"] == "closed" and state["draw"]["seed"] == "refseed1"
    reveal = json.loads((st.epochs_dir(tmp_path) / "epoch-0001.seed-reveal.json").read_text())
    assert reveal["seed"] == "refseed1" and reveal["seed_commit"] == state["draw"]["seed_commit"]
    plan = json.loads((st.epochs_dir(tmp_path) / "epoch-0001.crown-plan.json").read_text())
    result = state["result"]
    assert result["winner"]["uid"] == 12 and result["bar"]["M"] == 3
    assert result["winner"]["delta"] < 0
    assert ["elig", seat_c] in runs.calls
    if crown_bar == "none":
        assert result["crown"] and plan["crown"] and plan["uid"] == 12
    else:
        assert not result["crown"] and not plan["crown"] and result["bar"]["z_needed"] > 1.8
    assert [c["uid"] for c in state["carry"]] == [13] and state["carry"][0]["carry_count"] == 1
    assert_no_double_charge(tmp_path)
    assert not (tmp_path / "EPOCH_OPEN").exists()

    # Epoch 2: fresh draw; only the infra carry joins; its second infra failure is final.
    cfg2 = json.loads(cfg.read_text()) | {"bank_building": True, "king_bank_name": "e2bank"}
    cfg.write_text(json.dumps(cfg2))
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, out.append) == 0
    state = st.active(tmp_path)
    assert state["epoch_id"] == 2 and state["draw"]["source"] == "fresh" and not state["king_bank"]["ready"]
    assert [(e["uid"], e["source"], e["carry_count"]) for e in state["cohort"]] == [(13, "carry_infra", 1)]
    assert {x["reason"] for x in state["exclusions"]} == {"credit_used", "disqualified", "no_fee_debit"}  # C2 used the swapped credit
    run_dispatch(tmp_path, RECORDS)
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 1  # bank still building
    bank = tmp_path / "kingbank" / "e2bank" / "bank.json"
    bank.parent.mkdir()
    bank.write_text(json.dumps({"head_version_id": HEAD, "draw_digest": digest_for("seedfresh2"),
                                "null_outcomes": [outcome(0.5)] * 2}))
    assert close_epoch.main(["--config", str(cfg), "--apply"], hooks, out.append) == 0
    state = st.latest(tmp_path)
    assert state["cohort"][0]["status"] == "infra_final" and state["carry"] == []
    assert state["result"]["winner"] is None and not state["result"]["crown"]
    assert_no_double_charge(tmp_path)
    ledger = read_jsonl(st.ledger_path(tmp_path))
    d_events = [r["kind"] for r in ledger if r["credit"] == "sD"]
    assert d_events == ["credit_reserved", "credit_carried", "credit_reserved", "credit_released"]
    assert sum(r["kind"] == "credit_swapped" for r in ledger) == 1


def test_open_refuses_without_owner_decision(tmp_path, hooks_factory):
    cfg = build(tmp_path, "bonferroni")
    data = json.loads(cfg.read_text())
    data["decided_by"] = {"crown_bar": "", "participant_cap": "x"}
    cfg.write_text(json.dumps(data))
    hooks, _ = hooks_factory(tmp_path)
    out = []
    assert open_epoch.main(["--config", str(cfg), "--apply", "--i-have-owner-decision"], hooks, out.append) == 1
    assert "owner decision not recorded: decided_by.crown_bar" in "\n".join(out)
    assert st.latest(tmp_path) is None
