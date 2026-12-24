"""The public checker must return exactly the validator's FLOP count."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SAMPLES = sorted((ROOT / "v2" / "examples").glob("affine-batch-v4*.json"))
TOKENIZER = os.environ.get("SN120_TOKENIZER_DIR")

# sha256 of the validator's flop_budget.py (formula qwen4-35b-a3b-v1) when vendored.
VALIDATOR_FLOP_BUDGET_SHA256 = "b04a3ecfbcf74eb9a230dcc89658d0ac1e20f2c7293a599c50a963705d0f8c13"

needs_tokenizer = pytest.mark.skipif(not TOKENIZER, reason="set SN120_TOKENIZER_DIR to the Qwen4 tokenizer directory")


def test_vendored_flop_budget_is_the_validator_file():
    digest = hashlib.sha256((HERE / "_validator" / "sn120_epoch" / "flop_budget.py").read_bytes()).hexdigest()
    assert digest == VALIDATOR_FLOP_BUDGET_SHA256
    live = os.environ.get("SN120_VALIDATOR_FLOP_BUDGET")
    if live:
        assert hashlib.sha256(Path(live).read_bytes()).hexdigest() == digest


def _public(batch: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "sn120_flop_check", "check", str(batch), "--tokenizer", TOKENIZER, "--json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def _validator(batch: Path) -> dict:
    code = "; ".join([
        "import sys, json",
        "sys.path[:0] = [sys.argv[1], sys.argv[2]]",
        "from sn120_epoch import flop_budget",
        "r = flop_budget.check_batch(open(sys.argv[3], 'rb').read(), budget=270_000_000_000_000_000,"
        " tokenizer_path=sys.argv[4], refjob_path=sys.argv[5])",
        "print(json.dumps(r))",
    ])
    live_fb = Path(os.environ["SN120_VALIDATOR_FLOP_BUDGET"]).resolve()
    epoch_pkg = live_fb.parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", code, str(epoch_pkg), os.environ["SN120_VALIDATOR_V2"], str(batch), TOKENIZER,
         str(HERE / "base_recipe_refjob.json")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@needs_tokenizer
@pytest.mark.parametrize("batch", SAMPLES, ids=[p.name for p in SAMPLES])
def test_public_checker_matches_vendored_validator_module(batch):
    sys.path.insert(0, str(HERE / "_validator"))
    for name in [n for n in sys.modules if n.split(".")[0] in ("sn120_v2", "sn120_epoch")]:
        del sys.modules[name]
    from sn120_epoch import flop_budget
    expected = flop_budget.check_batch(batch.read_bytes(), budget=270_000_000_000_000_000,
                                       tokenizer_path=TOKENIZER, refjob_path=HERE / "base_recipe_refjob.json")
    got = _public(batch)
    assert got["flops"] == expected["flops"]
    assert got["ok"] == expected["ok"]
    assert got["features"] == expected["features"]


@needs_tokenizer
@pytest.mark.skipif(not (os.environ.get("SN120_VALIDATOR_FLOP_BUDGET") and os.environ.get("SN120_VALIDATOR_V2")),
                    reason="validator source tree not available")
@pytest.mark.parametrize("batch", SAMPLES, ids=[p.name for p in SAMPLES])
def test_public_checker_matches_live_validator_module(batch):
    assert _public(batch)["flops"] == _validator(batch)["flops"]
