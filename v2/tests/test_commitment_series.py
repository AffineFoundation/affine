"""Finalized feed regression tests. No chain access or wallet needed."""
import runpy
from pathlib import Path

import pytest

module = runpy.run_path(str(Path(__file__).parents[1] / 'site' / 'commitment_series.py'))
series = module['series']
burned = module['burned']
rao = module['RAO']
full = str(module['U64_MAX'])


def event(amount, uid=120, channel=1, mec=0):
    return {'event': dict(module_id='Commitments', event_id='CommitmentBurned',
                          attributes=dict(netuid=uid, channel=channel, mecid=mec, tao=amount))}


def test_paid_receipts_only():
    receipts = [event(12), event(13), event(90, 3), event(20, channel=2), event(10, mec=1)]
    assert burned(receipts, 2) == 25
    with pytest.raises(ValueError):
        burned(receipts, 1)


def test_rolling_hour_uses_each_price_excludes_left_boundary_and_counts_actual_blocks():
    rows = [(10, 0, 1, 1), (11, 1800, 3, 1), (12, 3600, 3, rao), (13, 5400, 4, 3)]
    obs = {10: (999, 1, 1, rao, full, 65535),
           11: (rao // 5, 2, 10, rao, full, 65535),
           12: (0, 3, 10, rao, full, 0),
           13: (10, 5, 10, rao, '0', 65535)}
    data = series(rows, obs)
    assert data['emissions'] == [[1800, 1, .2], [3600, 1, .3], [5400, 0, .5]]
    assert data['points'][1] == [3600, 2, 1.]
    assert data['points'][2] == [5400, 1, 3/rao]
    assert data['flows'] == [[3600, 2, .2, .5, .2], [5400, 2, 10/rao, .3, 0]]


def test_incomplete_window_is_absent_and_full_zero_is_real():
    rows = [(h, h * 900, 0, rao) for h in range(7)]
    obs = {h: (0, 1, 1, 0, full, 65535) for h in (1, 3, 4, 5, 6)}
    assert series(rows[:5], obs)['flows'] == []
    assert series(rows[:5], obs)['emissions'] == [[900, 0, 1], [2700, 0, 1], [3600, 0, 1]]
    assert series(rows, obs)['flows'] == [[5400, 4, 0, 0, 0]]
    assert len(series(rows, {})['points']) == 6


def test_finalized_example():
    rows = [(9815367, 0, 0, 1), (9815368, 3600, 1, 210903965)]
    obs = {9815368: (183394753, 69312474491397, 1866102723403814,
                     rao, '4611686018427387904', 58982)}
    data = series(rows, obs)
    _, blocks, burn, miner, training = data['flows'][0]
    t, alpha, price = data['emissions'][0]
    assert t == 3600 and alpha == .25
    assert price == pytest.approx(69312474491397 / 1866102723403814)
    assert alpha * price == pytest.approx(miner)
    assert blocks == 1
    assert burn == .183394753
    assert miner == pytest.approx(.25 * 69312474491397 / 1866102723403814)
    assert training == pytest.approx(miner * 58982 / 65535)
    assert data['points'][0][2] == .210903965
