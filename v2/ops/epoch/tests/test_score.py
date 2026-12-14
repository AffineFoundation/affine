import math
from statistics import NormalDist

import pytest

from sn120_epoch import score

W = [1.0, 2.0, 1.0, 4.0]


def test_score_weights_rollouts_and_failure_codes():
    s = score.score_batch(["PFCE", "PPFP"], W)
    # per task: 1, .5, 0, .5 -> (1 + 1 + 0 + 2) / 8
    assert s["complete"] and math.isclose(s["score"], 0.5)
    assert score.score_batch(["PPPP"], W)["score"] == 1.0


def test_incomplete_and_partial():
    s = score.score_batch(["PP--"], W)
    assert not s["complete"] and s["score"] is None and s["tasks_done"] == 2
    assert math.isclose(s["score_so_far"], 1.0)
    # one rollout ran a task the other did not: still complete
    assert score.score_batch(["PP-F", "--PP"], W)["complete"]
    assert not score.is_complete(["PPP"], 4) and score.is_complete(["PPPP"], 4)


def test_king_score_and_paired_formula():
    king = score.king_score(["PFPF", "PPFF"], W)
    assert king["rates"] == [1.0, 0.5, 0.5, 0.0] and king["K"] == 2
    x = [1.0, 1.0, 0.0, 1.0]
    p = score.paired(x, king, W)
    d = [0.0, 0.5, -0.5, 1.0]
    delta = sum(w * v for w, v in zip(W, d)) / 8
    var = (sum(w * w * (v - delta) ** 2 for w, v in zip(W, d)) + sum(w * w * q / 2 for w, q in zip(W, king["var"]))) / 64
    assert math.isclose(p["delta"], delta) and math.isclose(p["se"], math.sqrt(var))
    assert math.isclose(p["z"], delta / math.sqrt(var))
    with pytest.raises(ValueError):
        score.king_score(["PF-F"], W)


@pytest.mark.parametrize("m", [1, 10, 258])
def test_bonferroni_threshold(m):
    assert math.isclose(score.z_needed(m, 0.10), NormalDist().inv_cdf(1 - 0.10 / m))
    assert score.z_needed(1, 0.10) < score.z_needed(10, 0.10) < score.z_needed(258, 0.10)


def entry(pos, outcomes, **kw):
    return {"queue_pos": pos, "seat": f"s{pos}", "uid": pos, "hotkey": f"h{pos}", "outcomes": outcomes, **kw}


N = 400
WN = [1.0] * N
KING = score.king_score(["P" * 200 + "F" * 200] * 4, WN)  # king 0.5


def rate(r):
    k = int(r * N)
    return ["P" * k + "F" * (N - k)]


def test_tie_goes_to_earliest_queue_pos_and_incomplete_never_wins():
    entries = [entry(3, rate(0.6)), entry(2, rate(0.6)), entry(1, ["P" * (N - 1) + "-"])]
    r = score.decide(entries, WN, KING, rule="none", fwer=0.1)
    assert r["winner"]["queue_pos"] == 2 and r["crown"] and r["bar"]["M"] == 2


def test_bar_none_crowns_a_negative_delta_bonferroni_does_not():
    entries = [entry(1, rate(0.40)), entry(2, rate(0.45))]
    none = score.decide(entries, WN, KING, rule="none", fwer=0.1)
    assert none["crown"] and none["winner"]["seat"] == "s2" and none["winner"]["delta"] < 0
    bonf = score.decide(entries, WN, KING, rule="bonferroni", fwer=0.1)
    assert not bonf["crown"] and bonf["winner"]["seat"] == "s2" and "king keeps" in bonf["reason"]


@pytest.mark.parametrize("m,crowned", [(1, True), (10, True), (258, False)])
def test_bonferroni_depends_on_m(m, crowned):
    # One strong batch plus m-1 weak complete eligible ones.
    wn = [1.0] * N
    king = score.king_score(["".join("P" if i % 2 else "F" for i in range(N))] * 50, wn)
    strong = ["".join("P" if (i % 2 or i % 40 == 0) else "F" for i in range(N))]  # 10 extra passes: z ~ 3.2
    entries = [entry(1, strong)] + [entry(i + 2, rate(0.1)) for i in range(m - 1)]
    r = score.decide(entries, wn, king, rule="bonferroni", fwer=0.1)
    assert r["bar"]["M"] == m and r["winner"]["seat"] == "s1"
    assert 2.4 < r["winner"]["z"] < 3.5
    assert r["crown"] is crowned


def test_ineligible_and_hook_failures_move_to_next():
    entries = [entry(1, rate(0.9), eligible=False), entry(2, rate(0.8)), entry(3, rate(0.7))]
    r = score.decide(entries, WN, KING, rule="none", fwer=0.1, eligible=lambda row: row["seat"] != "s2")
    assert r["winner"]["seat"] == "s3" and r["bar"]["M"] == 2
    assert r["rejected"] == [{"seat": "s2", "reason": "eligibility hook failed"}]
    nobody = score.decide([entry(1, rate(0.9))], WN, KING, rule="none", fwer=0.1, eligible=lambda row: False)
    assert nobody["winner"] is None and not nobody["crown"]
    empty = score.decide([], WN, KING, rule="bonferroni", fwer=0.1)
    assert empty["reason"] == "no complete eligible batch" and empty["bar"]["z_needed"] is None
