"""Unified pre-flight: `affine_miner.py check` runs admission/format and the FLOP cap check together."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MINER = ROOT / "v2" / "miner" / "affine_miner.py"
SAMPLE = ROOT / "v2" / "examples" / "affine-batch-v4.json"
TOKENIZER = os.environ.get("SN120_TOKENIZER_DIR")
MINING = os.environ.get("SN120_MINING_JSON")

needs_env = pytest.mark.skipif(not (TOKENIZER and MINING), reason="set SN120_TOKENIZER_DIR and SN120_MINING_JSON")


def _hotkey(batch: Path) -> str:
    return json.loads(batch.read_text())["hotkey"]


def _check(*args: str) -> tuple[int, dict, str]:
    proc = subprocess.run([sys.executable, str(MINER), "check", *args], cwd=ROOT,
                          capture_output=True, text=True, env=os.environ | {"PYTHONPATH": str(ROOT / "v2")})
    return proc.returncode, json.loads(proc.stdout), proc.stderr


def test_flop_check_module_still_runs():
    proc = subprocess.run([sys.executable, "-m", "sn120_flop_check", "check", "--help"], cwd=ROOT,
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "--tokenizer" in proc.stdout


def test_check_help_describes_unified_preflight():
    proc = subprocess.run([sys.executable, str(MINER), "check", "--help"], cwd=ROOT,
                          capture_output=True, text=True, env=os.environ | {"PYTHONPATH": str(ROOT / "v2")})
    assert proc.returncode == 0 and "FLOP" in proc.stdout


@needs_env
def test_check_without_tokenizer_reports_flop_not_run():
    code, report, err = _check("--mining-json", MINING, "--hotkey", _hotkey(SAMPLE), str(SAMPLE))
    assert report["flop_check"]["status"] == "NOT_RUN"
    assert report["preflight"]["complete"] is False
    assert "PREFLIGHT" in err


@needs_env
def test_check_with_tokenizer_matches_standalone_flop_checker():
    code, report, err = _check("--mining-json", MINING, "--hotkey", _hotkey(SAMPLE), "--tokenizer", TOKENIZER, str(SAMPLE))
    standalone = subprocess.run([sys.executable, "-m", "sn120_flop_check", "check", str(SAMPLE), "--tokenizer", TOKENIZER, "--json"],
                                cwd=ROOT, capture_output=True, text=True)
    expected = json.loads(standalone.stdout)
    assert report["flop_check"]["flops"] == expected["flops"]
    assert report["flop_check"]["status"] == ("PASS" if expected["ok"] else "FAIL")
    assert report["preflight"]["complete"] is True
    assert code in (0, 1)
    assert (code == 0) == report["valid"]


@needs_env
def test_admission_failure_still_reports_flop_result():
    code, report, err = _check("--mining-json", MINING, "--hotkey", "5ReplaceWithYourHotkey", "--tokenizer", TOKENIZER, str(SAMPLE))
    assert code == 1 and report["valid"] is False
    assert report["preflight"]["admission_and_format"] == "FAIL"
    assert report["flop_check"]["status"] in ("PASS", "FAIL")
    assert "rule" in report
