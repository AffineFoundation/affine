"""The miner copy of ``sn120_v2.sprt`` (byte-identical to the validator's) and its CLI on the live fixture.

The fixture ``fixtures/sprt_live_params.json`` is the live https://affine.io/mining.json ``params``, ``params_hash`` and
``sprt`` block (without the carried entries) of the SPRT rule live since 2026-12-05T22:21:51Z.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from sn120_v2 import sprt
from sn120_v2.params import Params
from sn120_v2.sprt import SCORED, Config, Obs, Seat, Track

V2 = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
LIVE_FIXTURE = json.loads((FIXTURES / "sprt_live_params.json").read_text())
STEPS = json.loads((FIXTURES / "sprt_steps.json").read_text())
SPRT_LIVE_HASH = "c5f1dacabb2e5ddbb12030d3e57b2915d9d5cfde9928773c7e5ee3450ca63bd6"
LIVE_A, LIVE_B = 2.4203681286504293, -2.2192034840549946
CFG = Config(alpha=0.08, beta=0.1, delta1=0.010, shared_sd=0.006, min_rounds=2, carry_cap=4, clip_z=4.0)


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "sn120_v2.sprt", *args, "--mining-json", str(FIXTURES / "sprt_live_params.json")],
                          cwd=V2, capture_output=True, text=True, timeout=120)


def test_live_params_reproduce_the_hash_and_the_sprt_block():
    params = Params.from_public_dict(LIVE_FIXTURE["params"])
    assert params.params_hash == LIVE_FIXTURE["params_hash"] == SPRT_LIVE_HASH
    cfg = sprt.config_from_params(params)
    assert cfg == CFG and (cfg.upper, cfg.lower) == (LIVE_A, LIVE_B)
    block = LIVE_FIXTURE["sprt"]
    assert (block["A"], block["B"]) == (LIVE_A, LIVE_B)
    assert {k: block[k] for k in sprt.CONFIG_KEYS} == {k: getattr(cfg, k) for k in sprt.CONFIG_KEYS}
    assert sprt.config_from_mining(LIVE_FIXTURE) == sprt.config_from_mining({"params": LIVE_FIXTURE["params"]}) == cfg
    off = dict(LIVE_FIXTURE["params"])
    off.pop("sprt_alpha")
    assert sprt.config_from_params(Params.from_public_dict(off)) is None


def test_steps_fixture_matches_llr_step_and_settle():
    cfg = Config(**{k: STEPS["config"][k] for k in sprt.CONFIG_KEYS})
    assert cfg == CFG and cfg.upper == pytest.approx(STEPS["config"]["A"]) and cfg.lower == pytest.approx(STEPS["config"]["B"])
    for case in STEPS["steps"]:
        assert sprt.llr_step(case["d"], case["se"], cfg) == pytest.approx(case["step"], abs=1e-12), case["name"]
        assert (abs(case["d"] / case["se"]) > cfg.clip_z) == case["clipped"]
    for name in ("sequence", "early"):
        track = Track()
        for row, score, status in zip(STEPS[name]["rounds"], STEPS[name]["score_after"], STEPS[name]["status_after"]):
            (out,) = sprt.settle([Seat(0, "r000001", track, track.rounds > 0, Obs(SCORED, row["d"], row["se"]))], cfg)
            assert out.track.score == pytest.approx(score, abs=1e-12) and out.status == status
            track = out.track


def test_cli_show():
    out = run_cli("show")
    assert out.returncode == 0, out.stderr
    for words in ("alpha      0.08", "A          2.4204", "B          -2.2192", "min_rounds 2", "carry_cap  4",
                  "there is no confirm round", SPRT_LIVE_HASH):
        assert words in out.stdout


def test_cli_step():
    out = run_cli("step", "--delta", "0.01", "--se", "0.012")
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[0] == sprt.step_line(0.01, 0.012, CFG)
    assert "a crown needs the running score to reach A = 2.42 after at least 2 rounds; one round's step is not a crown" in out.stdout
    settled = run_cli("step", "--delta", "0.05", "--se", "0.005", "--score", "1.0", "--rounds", "1")
    assert settled.returncode == 0 and "clipped to +4" in settled.stdout and "crowned" in settled.stdout


def test_cli_simulate_is_deterministic_and_matches_the_rule():
    first = run_cli("simulate", "--delta", "0.01", "--se", "0.012", "--paths", "20000", "--json")
    again = run_cli("simulate", "--delta", "0.01", "--se", "0.012", "--paths", "20000", "--json", "--jobs", "1")
    assert first.returncode == 0, first.stderr
    assert first.stdout == again.stdout
    result = json.loads(first.stdout)
    assert result["p_crown"] + result["p_drop"] + result["p_carried"] == pytest.approx(1.0)
    assert result["p_crown"] + result["p_drop"] == pytest.approx(1.0, abs=2e-3)
    assert 0.92 <= result["p_crown"] <= 0.95
    null = sprt.simulate(CFG, 0.0, 0.012, paths=20_000, jobs=1)
    assert 0.04 <= null["p_crown"] <= 0.07


def test_screen_target_states_the_live_numbers():
    target = sprt.screen_target(CFG)
    assert "`sprt_delta1` = +1.00 pp" in target and "not from a z bar" in target and "about 93%" in target
