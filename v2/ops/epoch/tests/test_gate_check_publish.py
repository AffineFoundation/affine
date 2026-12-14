import json

from conftest import HEAD, outcome, write_tgz
from sn120_epoch import dispatch_gate as dg, publish, restart_check as rc, state as st


def state_with(entries, status="open"):
    s = st.new_state(1, head_version_id=HEAD, king={"uid": 7, "hotkey": "5Hking"},
                     draw={"seed_commit": "c" * 64, "seed": None, "digest": "d" * 64, "n_tasks": 4000, "source": "fresh"},
                     king_bank={"name": "b", "K": 8, "ready": True},
                     config={"crown_bar": "none", "fwer": 0.1, "participant_cap": None, "n_tasks": 4000,
                             "tie_break": "earliest_queue_pos", "capacity": {"target_gpus": 2, "max_nodes": 1},
                             "seat_minutes": 60})
    s["cohort"] = entries
    s["status"], s["opened_at"] = status, "2026-12-14T17:00:00Z"
    return s


def e(pos, status="waiting", **kw):
    return {"queue_pos": pos, "seat": f"{pos}-5Habcdef-abcdef01-e0001", "uid": pos, "hotkey": f"5H{pos}",
            "coldkey": "5Ccold-secret", "batch_sha256": "b" * 64, "credit": "credit-secret", "status": status,
            "seats_run": [], **kw}


def test_next_seat_order_and_closed():
    s = state_with([e(2), e(1, "done"), e(3)])
    assert dg.next_seat(s, set()) == e(2)["seat"]
    assert dg.next_seat(s, {e(2)["seat"]}) == e(3)["seat"]
    assert dg.next_seat(state_with([e(1)], "scoring"), set()) is None and dg.next_seat(None, []) is None


def test_classify_records():
    assert dg.classify({"status": "infra", "challenger_outcomes": [outcome(0.5)]}, 4000) == "infra"
    assert dg.classify({"status": "invalid_batch"}, 4000) == "invalid"
    assert dg.classify({"status": "decided", "challenger_outcomes": [outcome(0.5)]}, 4000) == "done"
    assert dg.classify({"status": "decided", "challenger_outcomes": [outcome(0.5)[:3999] + "-"]}, 4000) == "infra"
    assert dg.classify({"status": "no_decision", "challenger_outcomes": outcome(0.5)[:100]}, 4000) == "infra"


def test_gate_cli_marks_and_env(tmp_path, capsys):
    st.save(tmp_path, state_with([e(1), e(2)]))
    seat = e(1)["seat"]
    (tmp_path / "seats" / seat).mkdir(parents=True)
    (tmp_path / "seats" / seat / "seat.json").write_text(json.dumps({"no_early_stop": True}))
    out = []
    dg.main(["--root", str(tmp_path)], out=out.append)
    assert out == [seat]
    (tmp_path / "a.jsonl").write_text(json.dumps({"seat": seat}) + "\n")
    out.clear(); dg.main(["--root", str(tmp_path), "--assigned-file", str(tmp_path / "a.jsonl")], out=out.append)
    assert out == [e(2)["seat"]]
    out.clear(); dg.main(["--root", str(tmp_path), "env", "--seat", seat], out=out.append)
    assert out == ["SN120_SEQ_NO_EARLY_STOP=1"]
    dg.main(["--root", str(tmp_path), "mark-running", "--seat", seat])
    assert st.active(tmp_path)["status"] == "running"
    write_tgz(tmp_path / "results" / seat / "seat.tgz", {"status": "decided", "challenger_outcomes": [outcome(0.4)]})
    out.clear(); dg.main(["--root", str(tmp_path), "mark-done", "--seat", seat], out=out.append)
    assert out == ["done"] and st.entry(st.active(tmp_path), seat)["tasks_done"] == 4000


def head_tree(tmp_path, *, journal_version=HEAD, serving=HEAD[:8], roster=None, receipt_block=200):
    site = tmp_path / "site"
    site.mkdir()
    (site / "head.json").write_text(json.dumps({"head": {"version_id": HEAD, "king": {"uid": 7}}}))
    (site / "evals.json").write_text(json.dumps({"head": {"king_bank": {"bank": HEAD[:8] + "-s4000-k8"}}}))
    (tmp_path / "kingbank").mkdir()
    (tmp_path / "kingbank" / "CURRENT").write_text(HEAD[:8] + "-s4000-k8\n")
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "journal.jsonl").write_text("\n".join([
        json.dumps({"kind": "crown", "data": {"new_version_id": "deadbeef" * 8}}),
        json.dumps({"kind": "note", "head_version_id": "ffffffff"}),
        "{torn",
        json.dumps({"type": "promotion", "payload": {"head_version_id": journal_version}}),
    ]) + "\n")
    roster = roster if roster is not None else {str(u): 0.1 for u in range(1, 11)}
    roster.pop("7", None); roster["7"] = 0.1
    roster = dict(list(roster.items())[-10:])
    ws = tmp_path / "weights_state.json"
    ws.write_text(json.dumps({"last_valid": {"weights": roster}, "last_receipt": {"status": "set", "block": receipt_block}}))
    runner = lambda argv, **kw: type("R", (), {"stdout": json.dumps({"serving_version": serving, "status": "serving"})})()
    return {"liquid_root": str(tmp_path), "site": str(site), "weights_state": str(ws)}, runner


def test_journal_extractor_is_tolerant(tmp_path):
    paths, _ = head_tree(tmp_path)
    kinds = {"crown", "promotion"}
    assert rc.journal_head(tmp_path / "state" / "journal.jsonl", kinds) == HEAD
    assert rc.journal_head(tmp_path / "missing.jsonl", kinds) is None


def test_restart_check_pass_and_fail(tmp_path):
    paths, runner = head_tree(tmp_path)
    kinds = ("crown", "promotion")
    ok = rc.run(paths, ["status"], crown_block=100, pre_open=True, journal_kinds=kinds, runner=runner)
    assert ok["ok"], ok
    bad = rc.run(paths, ["status"], crown_block=300, pre_open=True, journal_kinds=kinds, runner=runner)
    assert [c["name"] for c in bad["checks"] if not c["ok"]] == ["payout"]
    post = rc.run(paths, ["status"], crown_block=100, pre_open=False, journal_kinds=kinds, runner=runner)
    assert [c["name"] for c in post["checks"] if not c["ok"]] == ["dispatch"]
    s = state_with([e(1)])
    st.save(tmp_path, s)
    (tmp_path / "assignments.jsonl").write_text(json.dumps({"seat": e(1)["seat"], "started_at": "2026-12-14T17:05:00Z"}) + "\n")
    assert rc.run(paths, ["status"], crown_block=100, journal_kinds=kinds, runner=runner)["ok"]


def test_restart_check_head_mismatch(tmp_path):
    paths, runner = head_tree(tmp_path, journal_version="abcdef12" * 8, serving="00000000")
    r = rc.run(paths, ["status"], pre_open=True, journal_kinds=("promotion",), runner=runner)
    assert {c["name"] for c in r["checks"] if not c["ok"]} == {"head", "inference"}


def test_public_block_privacy_and_reveal(tmp_path):
    s = state_with([e(1, "done", score=0.5, tasks_done=4000), e(2, "running", tasks_done=1200)], "running")
    s["draw"]["seed"] = "SECRETSEED"
    block = publish.public_block(s, now=0)
    text = json.dumps(block)
    for secret in ("SECRETSEED", "5Ccold-secret", "credit-secret", "b" * 64, "d" * 64):
        assert secret not in text
    assert block["rules"]["seed"] is None and block["eta"]["pending_batches"] == 1
    assert block["cohort"][0]["score"] == 0.5 and "score" not in block["cohort"][1]
    s["status"], s["closed_at"] = "closed", "2026-12-14T20:00:00Z"
    s["result"] = {"winner": {"uid": 1, "hotkey": "5H1", "score": 0.5, "delta": -0.01, "z": -1.0}, "crown": True,
                   "reason": "r", "king_score": 0.51, "bar": {"rule": "none"}, "scores": []}
    closed = publish.public_block(s)
    assert closed["rules"]["seed"] == "SECRETSEED" and closed["result"]["winner_uid"] == 1
    evals = tmp_path / "evals.json"
    evals.write_text(json.dumps({"head": {"version_id": HEAD}}))
    publish.merge_into_evals(evals, closed)
    merged = json.loads(evals.read_text())
    assert merged["head"]["version_id"] == HEAD and merged["epoch"]["epoch_id"] == 1
    md = publish.llms_section(s, {"crown_bar": "none", "fwer": 0.1, "participant_cap": None, "n_tasks": 4000})
    assert "no early stop" in md and "crowned uid 1" in md
    assert "Phi^-1" in publish.rules_markdown({"crown_bar": "bonferroni", "fwer": 0.1, "participant_cap": 3, "n_tasks": 4000})
