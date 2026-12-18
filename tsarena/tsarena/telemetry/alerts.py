"""Pure-Python telemetry alert checks and CLI for SN120 v2 operations.

Checks:
  1. ``check_rollouts_per_min``: detects stalled evaluation when
     ``rollouts_per_min_1m == 0`` while an epoch is actively evaluating.
  2. ``check_lium_balance`` (+ ``query_lium_balance``): detects low Lium
     compute balance without exposing credentials.

CLI exit codes:
  - 0: ok
  - 1: warn
  - 2: critical
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .schema import parse_utc_iso_unix, utc_now_iso

EXIT_OK = 0
EXIT_WARN = 1
EXIT_CRITICAL = 2

SEVERITY_RANK: dict[str, int] = {
    "ok": EXIT_OK,
    "warn": EXIT_WARN,
    "critical": EXIT_CRITICAL,
}

ACTIVE_EVAL_PHASES: frozenset[str] = frozenset(
    {"evaluating", "eval", "eval_progress", "running"}
)

_BALANCE_LABELED_RE = re.compile(
    r"(?:balance|available|credit|funds?)\s*[:=]?\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_DOLLAR_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")


@dataclasses.dataclass(frozen=True)
class AlertResult:
    name: str
    severity: str  # "ok" | "warn" | "critical"
    message: str
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return SEVERITY_RANK.get(self.severity, EXIT_CRITICAL)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity,
            "exit_code": self.exit_code,
            "message": self.message,
            "details": dict(self.details),
        }


def _extract_elapsed_s(epoch_status: Mapping[str, Any]) -> float | None:
    raw_elapsed = epoch_status.get("elapsed_s")
    if isinstance(raw_elapsed, (int, float)) and not isinstance(raw_elapsed, bool):
        val = float(raw_elapsed)
        if math.isfinite(val) and val >= 0.0:
            return val
    opened_at = epoch_status.get("opened_at")
    updated_at = epoch_status.get("updated_at")
    if isinstance(opened_at, str) and isinstance(updated_at, str):
        try:
            delta = parse_utc_iso_unix(updated_at) - parse_utc_iso_unix(opened_at)
            if math.isfinite(delta) and delta >= 0.0:
                return delta
        except ValueError:
            return None
    return None


def check_rollouts_per_min(
    epoch_status: Mapping[str, Any],
    *,
    zero_grace_seconds: float = 300.0,
    consecutive_zero_samples: int = 1,
) -> AlertResult:
    """Alert when ``rollouts_per_min_1m == 0`` during active evaluation.

    Returns OK when the epoch is idle (``running_seats == 0`` and phase not in
    active eval states) or when ``rollouts_per_min_1m > 0``.
    Returns WARN when zero throughput is observed within ``zero_grace_seconds``
    on a single sample, and CRITICAL when sustained beyond the grace window or
    across multiple consecutive zero samples.
    """
    phase = str(epoch_status.get("phase") or "").strip().lower()
    raw_seats = epoch_status.get("running_seats")
    if raw_seats is None:
        raw_seats = epoch_status.get("active_seats", 0)
    try:
        running_seats = int(raw_seats)
    except (TypeError, ValueError):
        running_seats = 0

    raw_rate = epoch_status.get("rollouts_per_min_1m", 0.0)
    try:
        rate = float(raw_rate)
    except (TypeError, ValueError):
        rate = 0.0

    elapsed_s = _extract_elapsed_s(epoch_status)
    is_active = (running_seats > 0) or (phase in ACTIVE_EVAL_PHASES)
    details: dict[str, Any] = {
        "phase": phase or "unknown",
        "running_seats": running_seats,
        "rollouts_per_min_1m": rate,
        "zero_grace_seconds": float(zero_grace_seconds),
        "consecutive_zero_samples": int(consecutive_zero_samples),
        "elapsed_s": elapsed_s,
    }

    if not is_active:
        return AlertResult(
            name="rollouts_per_min_1m",
            severity="ok",
            message="epoch idle; zero rollout rate is expected",
            details=details,
        )

    if not math.isfinite(rate):
        return AlertResult(
            name="rollouts_per_min_1m",
            severity="critical",
            message="non-finite rollouts_per_min_1m while epoch is actively evaluating",
            details=details,
        )

    if rate > 0.0 or consecutive_zero_samples <= 0:
        return AlertResult(
            name="rollouts_per_min_1m",
            severity="ok",
            message=f"rollouts_per_min_1m={rate:.2f} during active evaluation",
            details=details,
        )

    # Active evaluation with rollouts_per_min_1m == 0
    if elapsed_s is not None and elapsed_s < float(zero_grace_seconds) and consecutive_zero_samples < 2:
        return AlertResult(
            name="rollouts_per_min_1m",
            severity="warn",
            message=(
                f"rollouts_per_min_1m is 0 during active evaluation "
                f"(elapsed {elapsed_s:.0f}s < grace {zero_grace_seconds:.0f}s)"
            ),
            details=details,
        )

    return AlertResult(
        name="rollouts_per_min_1m",
        severity="critical",
        message=(
            f"rollouts_per_min_1m is 0 during active evaluation "
            f"(running_seats={running_seats}, phase={phase or 'unknown'}, "
            f"consecutive_zero_samples={consecutive_zero_samples})"
        ),
        details=details,
    )


def check_lium_balance(
    balance_usd: float,
    *,
    warn_usd: float = 200.0,
    critical_usd: float = 50.0,
) -> AlertResult:
    """Check Lium compute balance against warn/critical USD thresholds."""
    try:
        bal = float(balance_usd)
    except (TypeError, ValueError):
        bal = float("nan")

    details = {
        "balance_usd": bal if math.isfinite(bal) else None,
        "warn_usd": float(warn_usd),
        "critical_usd": float(critical_usd),
    }

    if not math.isfinite(bal):
        return AlertResult(
            name="lium_balance",
            severity="critical",
            message="Lium balance is unavailable or non-finite",
            details=details,
        )

    if bal <= float(critical_usd):
        return AlertResult(
            name="lium_balance",
            severity="critical",
            message=f"Lium balance ${bal:.2f} <= critical threshold ${critical_usd:.2f}",
            details=details,
        )

    if bal <= float(warn_usd):
        return AlertResult(
            name="lium_balance",
            severity="warn",
            message=f"Lium balance ${bal:.2f} <= warn threshold ${warn_usd:.2f}",
            details=details,
        )

    return AlertResult(
        name="lium_balance",
        severity="ok",
        message=f"Lium balance ${bal:.2f} is healthy",
        details=details,
    )


def parse_lium_balance_output(output: str) -> float | None:
    """Extract a USD float balance from ``lium balance`` / ``lium fund`` / ``lium status`` output.

    Supports both JSON payloads and human-readable CLI output. Never returns
    raw CLI output or credentials.
    """
    text = (output or "").strip()
    if not text:
        return None

    # 1. Try JSON payload first
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, Mapping):
        for key in ("balance_usd", "balance", "available_usd", "available_balance", "funds_usd"):
            val = parsed.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return float(val)
            if isinstance(val, str):
                cleaned = val.strip().lstrip("$").replace(",", "")
                try:
                    num = float(cleaned)
                    if math.isfinite(num):
                        return num
                except ValueError:
                    pass

    # 2. Try labeled regex ("Balance: $123.45", "Available balance: 85.00 USD")
    m = _BALANCE_LABELED_RE.search(text)
    if m:
        try:
            num = float(m.group(1).replace(",", ""))
            if math.isfinite(num):
                return num
        except ValueError:
            pass

    # 3. Fallback to first explicit dollar figure ("$123.45")
    m2 = _DOLLAR_RE.search(text)
    if m2:
        try:
            num = float(m2.group(1).replace(",", ""))
            if math.isfinite(num):
                return num
        except ValueError:
            pass

    return None


CommandRunner = Callable[[Sequence[str], float], tuple[int, str]]


def _default_command_runner(cmd: Sequence[str], timeout_s: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def query_lium_balance(
    *,
    lium_bin: str = "lium",
    timeout_s: float = 15.0,
    runner: CommandRunner | None = None,
) -> float | None:
    """Query Lium balance safely via ``lium balance`` with fallback to ``fund`` / ``status``.

    Returns the parsed USD balance as a float, or ``None`` if unavailable.
    Never logs or returns raw environment variables or credentials.
    """
    run = runner or _default_command_runner
    for subcmd in ("balance", "fund", "status"):
        rc, stdout = run([lium_bin, subcmd], timeout_s)
        if rc == 0:
            bal = parse_lium_balance_output(stdout)
            if bal is not None:
                return bal
    return None


def evaluate_alerts(
    *,
    epoch_status: Mapping[str, Any] | None = None,
    lium_balance_usd: float | None = None,
    zero_grace_seconds: float = 300.0,
    consecutive_zero_samples: int = 1,
    warn_usd: float = 200.0,
    critical_usd: float = 50.0,
) -> dict[str, Any]:
    """Evaluate configured SN120 alerts and return a structured JSON report."""
    results: list[AlertResult] = []
    if epoch_status is not None:
        results.append(
            check_rollouts_per_min(
                epoch_status,
                zero_grace_seconds=zero_grace_seconds,
                consecutive_zero_samples=consecutive_zero_samples,
            )
        )
    if lium_balance_usd is not None:
        results.append(
            check_lium_balance(
                lium_balance_usd,
                warn_usd=warn_usd,
                critical_usd=critical_usd,
            )
        )

    worst_code = max((r.exit_code for r in results), default=EXIT_OK)
    if worst_code >= EXIT_CRITICAL:
        overall = "critical"
    elif worst_code >= EXIT_WARN:
        overall = "warn"
    else:
        overall = "ok"

    return {
        "status": overall,
        "exit_code": worst_code,
        "checked_at": utc_now_iso(),
        "alerts": [r.to_dict() for r in results],
    }


def _load_epoch_status(path: str | None, url: str | None, timeout_s: float = 10.0) -> Mapping[str, Any] | None:
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    if url:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tsarena.telemetry.alerts",
        description="Evaluate SN120 v2 rollout throughput and Lium balance alerts.",
    )
    parser.add_argument("--epoch-status-file", help="Path to epoch_status.json")
    parser.add_argument("--epoch-status-url", help="URL to public epoch_status.json")
    parser.add_argument("--zero-grace-seconds", type=float, default=300.0)
    parser.add_argument("--consecutive-zero-samples", type=int, default=1)
    parser.add_argument("--lium-balance", type=float, default=None, help="Explicit Lium balance in USD")
    parser.add_argument("--query-lium", action="store_true", help="Query balance via lium balance / fund / status")
    parser.add_argument("--lium-bin", default="lium", help="Path to lium CLI binary")
    parser.add_argument("--warn-usd", type=float, default=200.0)
    parser.add_argument("--critical-usd", type=float, default=50.0)
    args = parser.parse_args(argv)

    epoch_status = _load_epoch_status(args.epoch_status_file, args.epoch_status_url)
    lium_balance: float | None = args.lium_balance
    if args.query_lium and lium_balance is None:
        queried = query_lium_balance(lium_bin=args.lium_bin)
        lium_balance = float("nan") if queried is None else queried

    report = evaluate_alerts(
        epoch_status=epoch_status,
        lium_balance_usd=lium_balance,
        zero_grace_seconds=args.zero_grace_seconds,
        consecutive_zero_samples=args.consecutive_zero_samples,
        warn_usd=args.warn_usd,
        critical_usd=args.critical_usd,
    )
    print(json.dumps(report, sort_keys=True))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
