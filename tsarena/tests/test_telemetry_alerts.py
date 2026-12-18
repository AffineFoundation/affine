"""Unit tests for tsarena.telemetry.alerts (rollouts_per_min_1m == 0 & Lium balance)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tsarena.telemetry.alerts import (
    EXIT_CRITICAL,
    EXIT_OK,
    EXIT_WARN,
    check_lium_balance,
    check_rollouts_per_min,
    evaluate_alerts,
    main,
    parse_lium_balance_output,
    query_lium_balance,
)


def test_rollouts_per_min_ok_when_idle_or_positive_rate() -> None:
    # Idle with 0 running_seats -> OK even when rollouts_per_min_1m == 0
    res_idle = check_rollouts_per_min(
        {"phase": "idle", "running_seats": 0, "rollouts_per_min_1m": 0.0}
    )
    assert res_idle.severity == "ok"
    assert res_idle.exit_code == EXIT_OK

    # Closed epoch with 0 active_seats -> OK
    res_closed = check_rollouts_per_min(
        {"phase": "closed", "active_seats": 0, "rollouts_per_min_1m": 0.0}
    )
    assert res_closed.severity == "ok"

    # Active evaluation with positive throughput -> OK
    res_active = check_rollouts_per_min(
        {"phase": "evaluating", "running_seats": 4, "rollouts_per_min_1m": 18.5}
    )
    assert res_active.severity == "ok"


def test_rollouts_per_min_warns_within_grace_and_critical_when_stalled() -> None:
    # Within grace window on first zero sample -> WARN
    res_warn = check_rollouts_per_min(
        {
            "phase": "evaluating",
            "running_seats": 4,
            "rollouts_per_min_1m": 0.0,
            "opened_at": "2026-12-18T10:00:00Z",
            "updated_at": "2026-12-18T10:02:00Z",
        },
        zero_grace_seconds=300.0,
        consecutive_zero_samples=1,
    )
    assert res_warn.severity == "warn"
    assert res_warn.exit_code == EXIT_WARN

    # Beyond grace window -> CRITICAL
    res_crit_grace = check_rollouts_per_min(
        {
            "phase": "evaluating",
            "active_seats": 3,
            "rollouts_per_min_1m": 0.0,
            "opened_at": "2026-12-18T10:00:00Z",
            "updated_at": "2026-12-18T10:06:00Z",
        },
        zero_grace_seconds=300.0,
        consecutive_zero_samples=1,
    )
    assert res_crit_grace.severity == "critical"
    assert res_crit_grace.exit_code == EXIT_CRITICAL

    # Multiple consecutive zero samples even within grace -> CRITICAL
    res_crit_consec = check_rollouts_per_min(
        {
            "phase": "running",
            "running_seats": 2,
            "rollouts_per_min_1m": 0.0,
            "elapsed_s": 60.0,
        },
        zero_grace_seconds=300.0,
        consecutive_zero_samples=2,
    )
    assert res_crit_consec.severity == "critical"

    # Active phase with no timestamps -> CRITICAL
    res_crit_no_ts = check_rollouts_per_min(
        {"phase": "evaluating", "running_seats": 0, "rollouts_per_min_1m": 0.0}
    )
    assert res_crit_no_ts.severity == "critical"


def test_lium_balance_thresholds_and_non_finite() -> None:
    assert check_lium_balance(500.0).severity == "ok"
    assert check_lium_balance(200.0).severity == "warn"
    assert check_lium_balance(150.0).severity == "warn"
    assert check_lium_balance(50.0).severity == "critical"
    assert check_lium_balance(12.34).severity == "critical"
    assert check_lium_balance(float("nan")).severity == "critical"
    assert check_lium_balance(float("inf")).severity == "critical"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"balance_usd": 312.5}', 312.5),
        ('{"balance": "$1,250.75"}', 1250.75),
        ("Account status: active\nAvailable balance: $184.20 USD\n", 184.20),
        ("Balance: 42.50", 42.50),
        (
            "Current balance: 38382.28192513125 USD\n"
            "Account: key sk_test_redacted from config:/home/box/.lium/config.ini  api_key\n",
            38382.28192513125,
        ),
        ("Current funds $99.00 remaining", 99.0),
        ("no numbers here", None),
        ("", None),
    ],
)
def test_parse_lium_balance_output(raw: str, expected: float | None) -> None:
    got = parse_lium_balance_output(raw)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


def test_query_lium_balance_tries_balance_first_and_falls_back_safely() -> None:
    # 1. Real CLI path: `lium balance` succeeds first without touching `fund` or `status`
    balance_cmds: list[list[str]] = []

    def _balance_runner(cmd, timeout_s):
        balance_cmds.append(list(cmd))
        return (
            0,
            "Current balance: 38382.28192513125 USD\n"
            "Account: key sk_redacted from config:/home/box/.lium/config.ini  api_key\n",
        )

    bal_direct = query_lium_balance(lium_bin="/usr/local/bin/lium", runner=_balance_runner)
    assert bal_direct == pytest.approx(38382.28192513125)
    assert balance_cmds == [["/usr/local/bin/lium", "balance"]]

    # 2. Fallback order: balance -> fund -> status without leaking secrets
    seen_cmds: list[list[str]] = []

    def _fallback_runner(cmd, timeout_s):
        seen_cmds.append(list(cmd))
        if cmd[-1] in ("balance", "fund"):
            return 1, "error: unavailable"
        return 0, "API_KEY=secret-should-never-surface\nBalance: $145.60\n"

    bal = query_lium_balance(lium_bin="/usr/local/bin/lium", runner=_fallback_runner)
    assert bal == pytest.approx(145.60)
    assert seen_cmds == [
        ["/usr/local/bin/lium", "balance"],
        ["/usr/local/bin/lium", "fund"],
        ["/usr/local/bin/lium", "status"],
    ]

    # 3. All commands failing returns None
    assert query_lium_balance(runner=lambda cmd, t: (1, "")) is None


def test_evaluate_alerts_and_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status_file = tmp_path / "epoch_status.json"

    # 1. All OK -> exit 0
    status_file.write_text(
        json.dumps({"phase": "evaluating", "running_seats": 4, "rollouts_per_min_1m": 12.0}),
        encoding="utf-8",
    )
    rc_ok = main(["--epoch-status-file", str(status_file), "--lium-balance", "350.0"])
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == EXIT_OK
    assert out_ok["status"] == "ok"
    assert len(out_ok["alerts"]) == 2

    # 2. Warn Lium balance -> exit 1
    rc_warn = main(["--epoch-status-file", str(status_file), "--lium-balance", "120.0"])
    out_warn = json.loads(capsys.readouterr().out)
    assert rc_warn == EXIT_WARN
    assert out_warn["status"] == "warn"

    # 3. Critical rollout stall -> exit 2
    status_file.write_text(
        json.dumps({"phase": "evaluating", "running_seats": 4, "rollouts_per_min_1m": 0.0}),
        encoding="utf-8",
    )
    rc_crit = main(["--epoch-status-file", str(status_file), "--lium-balance", "500.0"])
    out_crit = json.loads(capsys.readouterr().out)
    assert rc_crit == EXIT_CRITICAL
    assert out_crit["status"] == "critical"

    # 4. Direct evaluate_alerts report structure
    rep = evaluate_alerts(
        epoch_status={"phase": "idle", "running_seats": 0, "rollouts_per_min_1m": 0.0},
        lium_balance_usd=25.0,
    )
    assert rep["status"] == "critical"
    assert rep["exit_code"] == EXIT_CRITICAL
    assert rep["checked_at"].endswith("Z")
    assert {a["name"]: a["severity"] for a in rep["alerts"]} == {
        "rollouts_per_min_1m": "ok",
        "lium_balance": "critical",
    }
