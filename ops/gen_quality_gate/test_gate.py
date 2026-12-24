"""Unit and CLI tests for the fail-closed generator quality gate."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import subprocess
import sys

import pytest

from gate import (
    ROW_KEYS,
    load_state,
    main,
    policy,
    read_requests,
    utc_datetime,
    utc_iso,
    write_json,
)

GATE = Path(__file__).with_name("gate.py")
GUARD = "guard-v1:test"
REJECT_CATEGORIES = [
    "ambiguous",
    "ill_posed",
    "multi_answer",
    "truncated",
    "needs_figure",
    "proof",
    "bad_key",
    "format_mismatch",
    "trivial",
    "low_confidence",
    "duplicate",
    "partial_key",
]


def row(task: str = "gen:1", verdict: str = "pass", category: str = "ok", confidence: str = "high", sha: str | None = None) -> dict:
    return {
        "category": category,
        "confidence": confidence,
        "content_sha": sha or task.encode().hex().ljust(64, "0")[:64],
        "guard_version": GUARD,
        "id": task,
        "verdict": verdict,
    }


def reject(task: str = "gen:1", category: str = "undecided") -> dict:
    return row(task, "reject", category, "" if category == "undecided" else "high")


def request(task: str = "gen:1") -> dict:
    verdict = row(task)
    return {"id": task, "content_sha": verdict["content_sha"], "problem": "1+1?", "answer": "2"}


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def cli(tmp_path: Path, command: str, *arguments: object) -> dict:
    completed = subprocess.run(
        [sys.executable, "-I", str(GATE), command, *(str(arg) for arg in arguments)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    lines = completed.stdout.splitlines()
    assert len(lines) == 1, completed.stdout
    return json.loads(lines[0])


def paths(tmp_path: Path) -> tuple[Path, Path]:
    req = tmp_path / "requests.jsonl"
    write_rows(req, [request()])
    return req, tmp_path / "state.json"


def absorb(tmp_path: Path, judge: str, verdicts: list[dict], guard: str = GUARD) -> dict:
    req, state = paths(tmp_path)
    verdict_path = tmp_path / f"{judge}.jsonl"
    write_rows(verdict_path, verdicts)
    return cli(tmp_path, f"absorb-{judge}", "--req", req, "--verdicts", verdict_path, "--state", state, "--guard-version", guard)


@pytest.mark.parametrize("category", REJECT_CATEGORIES)
def test_every_a_category_rejects(category: str) -> None:
    bad = reject(category=category)
    action, final = policy(bad, None, 0, 0, 3)
    assert action == "final"
    assert final == bad
    assert final["verdict"] == "reject"


def test_a_ok_low_is_reject() -> None:
    action, final = policy(reject(category="low_confidence"), None, 0, 0, 3)
    assert action == "final"
    assert final["category"] == "low_confidence"


@pytest.mark.parametrize("a_confidence,b_confidence,expected", [
    ("high", "high", "high"),
    ("high", "medium", "medium"),
    ("medium", "high", "medium"),
    ("medium", "medium", "medium"),
])
def test_both_pass_uses_lower_confidence(a_confidence: str, b_confidence: str, expected: str) -> None:
    action, final = policy(row(confidence=a_confidence), row(confidence=b_confidence), 0, 0, 3)
    assert action == "final"
    assert final["verdict"] == "pass"
    assert final["confidence"] == expected


@pytest.mark.parametrize("category", REJECT_CATEGORIES + ["undecided"])
def test_b_reject_category_wins(category: str) -> None:
    bad = reject(category=category)
    action, final = policy(row(), bad, 0, 1 if category == "undecided" else 0, 1)
    assert action == "final"
    assert final == bad


def test_undecided_retries_then_gives_up_for_both_judges() -> None:
    for judge in ("a", "b"):
        for attempts in (0, 1):
            a = reject() if judge == "a" else row()
            b = reject() if judge == "b" else None
            action, final = policy(a, b, attempts if judge == "a" else 0, attempts if judge == "b" else 0, 3)
            assert (action, final) == ("pending", None)
        a = reject() if judge == "a" else row()
        b = reject() if judge == "b" else None
        action, final = policy(a, b, 3 if judge == "a" else 0, 3 if judge == "b" else 0, 3)
        assert action == "final"
        assert final["category"] == "undecided"


def test_policy_has_no_pass_unless_both_judges_pass() -> None:
    rng = random.Random(120)
    evidence = [None, row(confidence="high"), row(confidence="medium")]
    evidence += [reject(category=category) for category in REJECT_CATEGORIES + ["undecided"]]
    for _ in range(1000):
        a, b = rng.choice(evidence), rng.choice(evidence)
        ua, ub = rng.randrange(4), rng.randrange(4)
        action, final = policy(a, b, ua, ub, 3)
        if action == "pending":
            assert final is None
            continue
        assert set(final) == ROW_KEYS
        if final["verdict"] == "pass":
            assert a["verdict"] == b["verdict"] == "pass"
        else:
            assert a["verdict"] == "reject" or b["verdict"] == "reject"


def test_cli_plan_absorb_finalize_and_idempotency(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    a_req = tmp_path / "a.jsonl"
    result = cli(tmp_path, "plan-a", "--req", req, "--state", state, "--out", a_req)
    assert result == {"gave_up": 0, "n": 1, "tag": result["tag"]}
    assert result["tag"].endswith("-0")
    assert len(result["tag"].split("-")[0]) == 12
    absorb(tmp_path, "a", [row(confidence="high")])
    assert cli(tmp_path, "plan-a", "--req", req, "--state", state, "--out", a_req)["n"] == 0
    b_req = tmp_path / "b.jsonl"
    assert cli(tmp_path, "plan-b", "--req", req, "--state", state, "--out", b_req)["n"] == 1
    absorb(tmp_path, "b", [row(confidence="medium")])
    final_path = tmp_path / "final.jsonl"
    first = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", final_path)
    assert first["n_pass"] == 1
    assert read_rows(final_path)[0]["confidence"] == "medium"
    assert cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", final_path)["n_pass"] == 0
    assert read_rows(final_path) == []
    assert cli(tmp_path, "finalize", "--all", "--req", req, "--state", state, "--out", final_path)["n_pass"] == 1
    assert len(read_rows(final_path)) == 1
    assert cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", final_path)["n_pass"] == 0
    assert read_rows(final_path) == []


def test_finalize_never_emits_state_entries_outside_current_req(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    absorb(tmp_path, "a", [row()])
    absorb(tmp_path, "b", [row()])
    other = request("gen:other")
    write_rows(req, [other])
    out = tmp_path / "final.jsonl"
    for extra in ([], ["--all"]):
        summary = cli(tmp_path, "finalize", *extra, "--req", req, "--state", state, "--out", out)
        assert summary["n_pass"] == summary["n_reject"] == 0
        assert read_rows(out) == []


def test_undecided_plan_give_up_and_retry_gap(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    out = tmp_path / "plan.jsonl"
    tags = []
    for expected_attempt in range(2):
        result = cli(tmp_path, "plan-a", "--req", req, "--state", state, "--out", out, "--retry-gap-s", 0)
        tags.append(result["tag"])
        assert result["n"] == 1
        assert result["tag"].endswith(f"-{expected_attempt}")
        absorb(tmp_path, "a", [reject()])
        throttled = cli(tmp_path, "plan-a", "--req", req, "--state", state, "--out", out)
        assert throttled["n"] == 0
        assert read_rows(out) == []
    assert tags[0] != tags[1]
    gave_up = cli(tmp_path, "plan-a", "--req", req, "--state", state, "--out", out, "--max-undecided", 2, "--retry-gap-s", 0)
    assert gave_up == {"n": 0, "tag": gave_up["tag"], "gave_up": 1}
    final = tmp_path / "final.jsonl"
    cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", final)
    assert read_rows(final)[0]["category"] == "undecided"


def test_b_undecided_pending_then_gives_up(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    absorb(tmp_path, "a", [row()])
    absorb(tmp_path, "b", [reject()])
    out = tmp_path / "final.jsonl"
    result = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", out)
    assert result["n_pass"] == result["n_reject"] == 0
    assert result["pending_b"] == 1
    assert read_rows(out) == []
    absorb(tmp_path, "b", [reject()])
    absorb(tmp_path, "b", [reject()])
    result = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", out)
    assert result["n_reject"] == 1
    assert read_rows(out)[0]["category"] == "undecided"


@pytest.mark.parametrize("contents", [None, "", '{"category":"ok"'])
def test_missing_empty_torn_verdicts_stay_pending(tmp_path: Path, contents: str | None) -> None:
    req, state = paths(tmp_path)
    verdicts = tmp_path / "verdicts.jsonl"
    if contents is not None:
        verdicts.write_text(contents, encoding="utf-8")
    cli(tmp_path, "absorb-a", "--req", req, "--verdicts", verdicts, "--state", state)
    out = tmp_path / "final.jsonl"
    summary = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", out)
    assert read_rows(out) == []
    assert summary["pending_a"] == 1
    assert summary["n_pass"] == summary["n_reject"] == 0


def test_stale_content_and_guard_version_are_ignored(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    wrong_sha = row(sha="f" * 64)
    verdicts = tmp_path / "bad.jsonl"
    write_rows(verdicts, [wrong_sha])
    summary = cli(tmp_path, "absorb-a", "--req", req, "--verdicts", verdicts, "--state", state)
    assert summary["stale"] == 1
    write_rows(verdicts, [row()])
    summary = cli(tmp_path, "absorb-a", "--req", req, "--verdicts", verdicts, "--state", state, "--guard-version", "other")
    assert summary["version_mismatch"] == 1
    stored = load_state(state)
    assert stored[f"gen:1|{row()['content_sha']}"]["a"] is None


def test_corrupt_state_is_preserved_and_rebuilt(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    state.write_text("not-json", encoding="utf-8")
    absorb(tmp_path, "a", [reject(category="bad_key")])
    assert list(tmp_path.glob("state.json.corrupt-*"))
    out = tmp_path / "final.jsonl"
    cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", out)
    assert read_rows(out)[0]["category"] == "bad_key"


def test_atomic_state_leaves_no_tmp_files(tmp_path: Path) -> None:
    absorb(tmp_path, "a", [row()])
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_stats_arithmetic_and_stats_jsonl(tmp_path: Path) -> None:
    tasks = ["gen:1", "gen:2", "gen:3"]
    req = tmp_path / "requests.jsonl"
    write_rows(req, [request(task) for task in tasks])
    verdicts = tmp_path / "verdicts.jsonl"
    state = tmp_path / "state.json"
    write_rows(verdicts, [row(task) for task in tasks])
    cli(tmp_path, "absorb-a", "--req", req, "--verdicts", verdicts, "--state", state)
    write_rows(verdicts, [row("gen:1"), reject("gen:2", "ill_posed"), reject("gen:3", "trivial")])
    cli(tmp_path, "absorb-b", "--req", req, "--verdicts", verdicts, "--state", state)
    stats = tmp_path / "stats.jsonl"
    out = tmp_path / "final.jsonl"
    summary = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", out, "--stats", stats)
    assert summary["reject_rate"] == pytest.approx(2 / 3)
    assert summary["b_disagree"] == 2
    assert summary["b_disagree_rate"] == pytest.approx(2 / 3)
    assert summary["counts"] == {"ill_posed": 1, "ok": 1, "trivial": 1}
    logged = read_rows(stats)[0]
    assert logged["reject_rate"] == summary["reject_rate"]
    assert logged["at"].endswith("Z")


def test_status_breach_on_stall(tmp_path: Path) -> None:
    req, state = paths(tmp_path)
    cli(tmp_path, "plan-a", "--req", req, "--state", state, "--out", tmp_path / "a.jsonl")
    stored = load_state(state)
    key = next(key for key in stored if key != "_gate")
    stored[key]["first_seen"] = utc_iso(datetime.now(timezone.utc) - timedelta(hours=7))
    write_json(state, stored)
    status = tmp_path / "status.json"
    cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", tmp_path / "out.jsonl", "--status", status, "--stall-s", 21600)
    result = json.loads(status.read_text(encoding="utf-8"))
    assert result["status"] == "BREACH"
    assert "oldest_pending_age_s>21600" in result["reasons"]


def test_status_breach_on_degraded_rate(tmp_path: Path) -> None:
    tasks = [f"gen:{i}" for i in range(20)]
    req = tmp_path / "requests.jsonl"
    write_rows(req, [request(task) for task in tasks])
    verdicts = tmp_path / "verdicts.jsonl"
    # Six undecided responses (30%) in an otherwise conclusive batch are not
    # classified as a judge outage, but do breach the 25% degradation limit.
    write_rows(verdicts, [reject(task) for task in tasks[:6]] + [row(task) for task in tasks[6:]])
    state = tmp_path / "state.json"
    absorbed = cli(tmp_path, "absorb-a", "--req", req, "--verdicts", verdicts, "--state", state)
    assert absorbed["outage"] is False
    assert absorbed["outage_batches"] == 0
    status = tmp_path / "status.json"
    summary = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", tmp_path / "out.jsonl", "--status", status)
    assert summary["outage_batches"] == 0
    result = json.loads(status.read_text(encoding="utf-8"))
    assert result["status"] == "BREACH"
    assert any("latest_batch_undecided_rate" in reason for reason in result["reasons"])


@pytest.mark.parametrize("judge", ["a", "b"])
def test_outage_batch_does_not_consume_attempts_and_breaches_status(tmp_path: Path, judge: str) -> None:
    tasks = [f"gen:{i}" for i in range(10)]
    req = tmp_path / "requests.jsonl"
    write_rows(req, [request(task) for task in tasks])
    state = tmp_path / "state.json"
    verdicts = tmp_path / "verdicts.jsonl"
    if judge == "b":
        write_rows(verdicts, [row(task) for task in tasks])
        cli(tmp_path, "absorb-a", "--req", req, "--verdicts", verdicts, "--state", state)
    write_rows(verdicts, [reject(task) for task in tasks])
    result = cli(tmp_path, f"absorb-{judge}", "--req", req, "--verdicts", verdicts, "--state", state)
    assert result["outage"] is True
    assert result["outage_batches"] == 1
    stored = load_state(state)
    assert all(stored[f"{task}|{row(task)['content_sha']}"][f"undecided_{judge}"] == 0 for task in tasks)
    assert all(stored[f"{task}|{row(task)['content_sha']}"]["last_undecided_at"] is None for task in tasks)
    status = tmp_path / "status.json"
    summary = cli(tmp_path, "finalize", "--req", req, "--state", state, "--out", tmp_path / "final.jsonl", "--status", status)
    assert summary["outage_batches"] == 1
    assert json.loads(status.read_text(encoding="utf-8"))["reasons"] == ["judge outage"]
    # Outages remain immediately retryable, unlike isolated poison candidates.
    planned = cli(tmp_path, f"plan-{judge}", "--req", req, "--state", state, "--out", tmp_path / "planned.jsonl")
    assert planned["n"] == 10


def test_gc_only_drops_old_finalized_entries(tmp_path: Path) -> None:
    absorb(tmp_path, "a", [reject(category="bad_key")])
    state = tmp_path / "state.json"
    stored = load_state(state)
    key = next(key for key in stored if key != "_gate")
    stored[key]["finalized_at"] = "2020-01-01T00:00:00Z"
    write_json(state, stored)
    result = cli(tmp_path, "gc", "--state", state, "--keep-days", 14)
    assert result == {"dropped": 1, "kept": 0}
    assert len(load_state(state)) == 1
