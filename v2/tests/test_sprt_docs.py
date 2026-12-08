"""The miner-facing SPRT texts, the ``python -m sn120_v2.sprt`` tool and the validator agree.

(i) SPRT-mode llms.txt carries no live-rule z_crown / z_bar / confirm-round text and its pair check is clean, while an
SPRT-off render is byte-identical to the one before this change. (ii) The CLI on the live fixture: ``show``, ``step``,
``simulate``; the live public params reproduce the hash; ``sprt`` of mining.json equals ``config_from_params``. (iii) The
controller's settlement and the journal replay equal ``sprt.llr_step`` / ``sprt.settle``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2 import layout, sprt
from sn120_v2.controller import HeadPublish
from sn120_v2.headchain import ChainWriter
from sn120_v2.params import Params
from sn120_v2.public import sprt_view
from sn120_v2.publisher import StorePublisher, check_pair, llms_text
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.sprt import CROWNED, DROPPED, FAILED, MISSED, RESTARTED, SCORED, Config, Obs, Seat, Track

from test_sprt import CFG, SPRT_LIVE_HASH, assert_pair, mining, mc, settled, sprt_live, sprt_world

V2 = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
LIVE_FIXTURE = json.loads((FIXTURES / "sprt_live_params.json").read_text())
STEPS = json.loads((FIXTURES / "sprt_steps.json").read_text())
LIVE_A, LIVE_B = 2.4203681286504293, -2.2192034840549946

STALE = re.compile(r"z_crown|z_bar|confirm|merge_after_confirm|confirmed king", re.I)
# Text of the old rule that must not be presented as the live rule in SPRT mode.
FORBIDDEN = (
    "Confirm before payment", "Only confirmed, still-registered kings", "confirmation adds no backpay",
    "z strictly above 0.5 can win", "Wait for fresh paired confirmation", "Only confirmed kings",
    "A crown is paid only if that test passes", "the cover/cap/full-draw checks, confirmation,",
)
# A hit outside the history sections must say plainly that the old rule does not apply.
ALLOWED_LINE = re.compile(
    r"no (separate )?confirm round|are not used|There is no z bar|before 2026-12-05|before the SPRT rule|"
    r"confirmation-stats|confirmation_stats|confirmation/paid|confirmations\.rows|excluded_training_prompts|"
    r"Confirmations resolved|^\| `z_bar`|^\| `z_crown`|^\| `confirm_next_round`|^\| `merge_after_confirm`|"
    r"applied only to crowns made before|pending crown|\(`z_bar`, next-round test\)", re.I)
HISTORY_SECTIONS = ("### Crown confirmation record", "## Rule changelog")


def unclassified(text: str) -> list[str]:
    """Every z_crown / z_bar / confirm hit that is neither in a history section nor marked as history / not used."""
    bad, history = [], False
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#"):
            history = line.startswith(HISTORY_SECTIONS)
        if history or not STALE.search(line):
            continue
        window = " ".join(" ".join(lines[max(0, i - 1):i + 2]).split())  # a wrapped sentence may carry its marker on the next line
        if not ALLOWED_LINE.search(line) and not ALLOWED_LINE.search(window):
            bad.append(line)
    return bad


# ------------------------------------------------------------------ (i) the rendered texts


def test_sprt_mode_llms_txt_has_no_live_rule_stale_text_and_the_pair_is_clean(tmp_path):
    world = sprt_world(tmp_path)
    for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
        world.register(uid, quality)
    world.round()
    world.round()
    assert world.controller.state.kings, "the strong entry crowned"
    assert_pair(world)
    text = world.store.get(layout.LLMS_TXT).decode()
    assert not [phrase for phrase in FORBIDDEN if phrase in text]
    assert unclassified(text) == []
    assert "8. **Paid at the crown.**" in text
    assert "Crowned, still-registered kings split weight equally" in " ".join(text.split())
    assert "apply ONLY to crowns made before 2026-12-05T22:21:51Z" in " ".join(text.split())
    doc = mining(world)
    assert doc["sprt"]["screen_target"] == sprt.screen_target(world.params.sprt_config())
    assert " ".join(doc["sprt"]["screen_target"].split()[:6]) in " ".join(text.split())


def test_live_screen_target_states_the_measured_single_entry_odds():
    target = sprt.screen_target(CFG)
    assert "`sprt_delta1` = +1.00 pp" in target and "not from a z bar" in target
    assert "about 93%" in target and "about 7-9 rounds" in target and "about 5%" in target
    assert "about 60% and about 2%" in target
    other = sprt.screen_target(Config(0.05, 0.1, 0.02, 0.006, 2, 4, 4.0))
    assert "+2.00 pp" in other and "93%" not in other and "simulate` gives the odds" in other


# The llms.txt of these SPRT-off worlds, rendered by the code before the SPRT docs change (origin/affineii/sprt,
# ad0bcd93; 5dce796e… and 1ff9ee0d…), then with only the shared REPLICATE.md section references replaced by the
# headings and anchors that exist (tests/test_replicate_refs.py). No other byte of the SPRT-off text changed.
OFF_BASE_SHA256 = (
    "099cc16de71a2d7aca3ece0a4c80ceb6f66b8ff8fc0efe5f0afe70be269156bd",  # no confirm round
    "16874604e82c60de8c7d130eadab9a7f8f255df31bf8938643e8856755c3df12",  # confirm_next_round + merge_after_confirm + z_crown
)


def test_sprt_off_llms_txt_is_byte_identical_to_the_base(tmp_path):
    shas = []
    for n, changes in enumerate(({}, {"confirm_next_round": True, "merge_after_confirm": True, "z_crown": 1.5})):
        world = SimWorld(tmp_path / f"world{n}", sim_params(crown_gate="argmax_symmetric", batch_cap=6, **changes))
        world.controller.publisher = StorePublisher(world.store, "https://files.example")
        world.controller.head = HeadPublish(chain=ChainWriter(world.store))
        for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
            world.register(uid, quality)
        for _ in range(3):
            world.round()
        assert not world.params.sprt and "sprt" not in mining(world)
        assert_pair(world)
        shas.append(hashlib.sha256(world.store.get(layout.LLMS_TXT)).hexdigest())
    assert tuple(shas) == OFF_BASE_SHA256


def test_extra_screen_target_field_breaks_no_reader(tmp_path):
    world = sprt_world(tmp_path)
    world.register(1, 0.3)
    world.round()
    raw = world.store.get(layout.MINING_JSON)
    doc = json.loads(raw)
    assert "screen_target" in doc["sprt"]
    assert check_pair(raw, world.store.get(layout.LLMS_TXT)) == []
    assert Params.from_public_dict(doc["params"]).params_hash == world.params.params_hash
    assert sprt.config_from_mining(doc) == world.params.sprt_config()
    site = subprocess.run(["node", "--check", str(V2 / "site" / "static" / "site.js")], capture_output=True, text=True)
    assert site.returncode == 0, site.stderr


# ------------------------------------------------------------------ (ii) the tool on the live fixture


def run_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "sn120_v2.sprt", *args, "--mining-json", str(FIXTURES / "sprt_live_params.json")],
                          cwd=V2, capture_output=True, text=True, timeout=timeout)


def test_live_fixture_params_reproduce_the_hash_and_the_sprt_block():
    params = Params.from_public_dict(LIVE_FIXTURE["params"])
    assert params.params_hash == LIVE_FIXTURE["params_hash"] == SPRT_LIVE_HASH
    assert Params.from_public_dict(sprt_live()).params_hash == SPRT_LIVE_HASH
    cfg = sprt.config_from_params(params)
    assert cfg == CFG == params.sprt_config()
    assert (cfg.upper, cfg.lower) == (LIVE_A, LIVE_B)
    block = LIVE_FIXTURE["sprt"]
    assert block["A"] == LIVE_A and block["B"] == LIVE_B
    assert {k: block[k] for k in sprt.CONFIG_KEYS} == {k: getattr(cfg, k) for k in sprt.CONFIG_KEYS}
    view = sprt_view(SimpleNamespace(carried=[], sprt_pending_drops=[]), params)
    assert {k: view[k] for k in (*sprt.CONFIG_KEYS, "A", "B")} == {k: block[k] for k in (*sprt.CONFIG_KEYS, "A", "B")}
    assert sprt.config_from_mining(LIVE_FIXTURE) == cfg
    assert sprt.config_from_mining({"params": LIVE_FIXTURE["params"]}) == cfg  # without the block: from the params


def test_steps_fixture_matches_llr_step_and_settle():
    cfg = Config(**{k: STEPS["config"][k] for k in sprt.CONFIG_KEYS})
    assert cfg == CFG and cfg.upper == pytest.approx(STEPS["config"]["A"]) and cfg.lower == pytest.approx(STEPS["config"]["B"])
    for case in STEPS["steps"]:
        assert sprt.llr_step(case["d"], case["se"], cfg) == pytest.approx(case["step"], abs=1e-12), case["name"]
        assert (abs(case["d"] / case["se"]) > cfg.clip_z) == case["clipped"]
    assert any(case["clipped"] for case in STEPS["steps"]) and any(case["se"] != 0.01 for case in STEPS["steps"])
    for name in ("sequence", "early"):
        track = Track()
        for row, score, status in zip(STEPS[name]["rounds"], STEPS[name]["score_after"], STEPS[name]["status_after"]):
            (out,) = sprt.settle([Seat(0, "r000001", track, track.rounds > 0, Obs(SCORED, row["d"], row["se"]))], cfg)
            assert out.track.score == pytest.approx(score, abs=1e-12) and out.status == status
            track = out.track


def test_cli_show_on_the_live_fixture():
    out = run_cli("show")
    assert out.returncode == 0, out.stderr
    for words in ("alpha      0.08", "beta       0.1", "A          2.4204", "B          -2.2192", "min_rounds 2", "carry_cap  4",
                  "clip_z     4", "there is no confirm round", SPRT_LIVE_HASH):
        assert words in out.stdout


def test_cli_step_on_the_live_fixture():
    out = run_cli("step", "--delta", "0.01", "--se", "0.012")
    assert out.returncode == 0, out.stderr
    step = sprt.llr_step(0.01, 0.012, CFG)
    assert out.stdout.splitlines()[0] == sprt.step_line(0.01, 0.012, CFG)
    assert f"SPRT step this round: {step:+.2f} (z 0.83, d 1.00 pp, se 1.20 pp)" in out.stdout
    assert "a crown needs the running score to reach A = 2.42 after at least 2 rounds; one round's step is not a crown" in out.stdout
    clipped = run_cli("step", "--delta", "0.05", "--se", "0.005", "--score", "1.0", "--rounds", "1")
    assert clipped.returncode == 0 and "clipped to +4" in clipped.stdout and "crowned" in clipped.stdout


def test_cli_simulate_is_deterministic_and_matches_the_rule():
    first = run_cli("simulate", "--delta", "0.01", "--se", "0.012", "--paths", "20000", "--json")
    again = run_cli("simulate", "--delta", "0.01", "--se", "0.012", "--paths", "20000", "--json", "--jobs", "1")
    assert first.returncode == 0, first.stderr
    assert first.stdout == again.stdout, "the result does not depend on --jobs"
    result = json.loads(first.stdout)
    assert result["p_crown"] + result["p_drop"] + result["p_carried"] == pytest.approx(1.0)
    assert result["p_crown"] + result["p_drop"] == pytest.approx(1.0, abs=2e-3)
    assert 0.92 <= result["p_crown"] <= 0.95 and 8.0 <= result["rounds_to_crown"] <= 10.5
    text = run_cli("simulate", "--delta", "0.01", "--se", "0.012", "--paths", "20000")
    assert "ONE entry" in text.stdout and "lower" in text.stdout and "P(crown)" in text.stdout


def test_simulate_numbers_for_the_screen_target():
    plus_12 = sprt.simulate(CFG, 0.01, 0.012, paths=40_000, jobs=1)
    plus_10 = sprt.simulate(CFG, 0.01, 0.010, paths=40_000, jobs=1)
    null_12 = sprt.simulate(CFG, 0.0, 0.012, paths=40_000, jobs=1)
    assert 0.92 <= plus_12["p_crown"] <= 0.95 and 0.92 <= plus_10["p_crown"] <= 0.955
    assert 6.5 <= plus_10["rounds_to_crown"] <= 8.0 and 8.5 <= plus_12["rounds_to_crown"] <= 10.0
    assert 0.04 <= null_12["p_crown"] <= 0.07, "delta 0 crowns rarely (about alpha)"
    assert sprt.simulate(CFG, 0.01, 0.012, paths=5_000, seed=3, jobs=1) == sprt.simulate(CFG, 0.01, 0.012, paths=5_000, seed=3, jobs=2)


@pytest.mark.parametrize("mu_mean, delta", [(1.0, 0.01), (0.0, 0.0)])
def test_simulate_matches_the_single_entry_validator_monte_carlo(mu_mean, delta):
    module = mc()
    stats = module.simulate(120_000, 1, CFG, seats=1, shared_z=0.6, mu_mean=mu_mean, mu_sd=0.0, plant_share=0.0)
    ours = sprt.simulate(CFG, delta, module.SE, paths=40_000, jobs=1)
    theirs = stats["crowns"] / stats["entries"]
    assert abs(theirs - ours["p_crown"]) <= 0.015, (theirs, ours["p_crown"])


# ------------------------------------------------------------------ (iii) the controller equals the pure rule


def test_controller_settlement_and_replay_equal_llr_step_and_settle(tmp_path):
    world = sprt_world(tmp_path)
    for uid, quality in ((1, 0.12), (2, 0.05), (3, -0.5), (4, 0.02), (5, 0.3)):
        world.register(uid, quality)
    cfg = world.params.sprt_config()
    statuses = set()
    for _ in range(5):
        before = {c.reg.uid: c for c in world.controller.state.carried}
        record = world.round()
        rows = settled(record)
        entries = {e.uid: e for e in record.decision.entries}
        seats = []
        for uid, row in rows.items():
            old = before.get(uid)
            track = old.track if old is not None else Track()
            entry = entries[uid]
            score = entry.score
            if score is not None and score.eligible and score.se > 0:
                obs = Obs(SCORED, score.delta, score.se)
            elif row["status"] == DROPPED:
                obs = Obs(FAILED, reason=row["reason"].removeprefix("dropped: "))
            else:
                obs = Obs(MISSED, reason=row["reason"])
            seats.append(Seat(row["queue_pos"], old.first_round_id if old is not None else record.round_id, track, old is not None, obs))
            if obs.kind == SCORED and row["status"] != RESTARTED:
                assert row["score"] == pytest.approx(track.score + sprt.llr_step(entry.score.delta, entry.score.se, cfg))
                assert row["rounds"] == track.rounds + 1
        expected = {o.pos: o for o in sprt.settle(seats, cfg)}
        for row in rows.values():
            assert row["status"] == expected[row["queue_pos"]].status
            assert sprt.row_track(row) == expected[row["queue_pos"]].track
            statuses.add(row["status"])
        assert world.reopen().state.carried == world.controller.state.carried
        assert_pair(world)
    assert CROWNED in statuses and DROPPED in statuses
