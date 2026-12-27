"""Training earnings are derived from public values without signing or network access."""
import runpy
from pathlib import Path

import pytest

module = runpy.run_path(str(Path(__file__).parents[1] / 'site' / 'training_earnings.py'))
daily_pool = module['daily_pool']
training_receipts = module['training_receipts']
cumulative = module['cumulative']
rao = module['RAO']
full = 2**64 - 1


def test_project_training_pool_with_mechanism_share_and_observed_block_cadence():
    value = daily_pool(rao, 2**62, [58982, 6553], 2, 360, 4320)
    assert value == pytest.approx(7200 * 0.25 * 58982 / 65535)
    assert daily_pool(rao, full, [], 1, 360, 8640) == pytest.approx(3600)
    assert daily_pool(rao, full, None, 2, 360, 4320) is None
    assert daily_pool(rao, full, [], 1, 360, 0) is None
    assert daily_pool(rao, 0, [], 1, 360, 4320) == 0
    assert daily_pool(rao, full, [0, 65535], 2, 360, 4320) == 0


def event(emissions, netuid=120):
    return dict(module_id='SubtensorModule', event_id='IncentiveAlphaEmittedToMiners',
                attributes=dict(netuid=netuid, emissions=emissions))


def test_only_finalized_miner_receipts_excluding_burn():
    assert training_receipts([event([0, 42], 12), event([37, 0, 41])]) == {2: 41}
    assert training_receipts([event([0, 0, 0])]) == {}
    for invalid in [[], [event([])], [event([0, -1])], [event([0, 1])] * 2]:
        with pytest.raises(ValueError):
            training_receipts(invalid)


def test_totals_use_settlement_hotkeys_and_ignore_old_projections():
    epochs = [[20, 20, 30, 200, 300, []], [10, 12, 20, 120, 200, [('a', 1, 9999)]]]
    owners = {20: [(1, 'a', 1), (2, 'b', 1)], 30: [(1, 'c', 1), (2, 'b', 1)]}
    receipts = {20: {1: 2 * rao, 2: 7}, 30: {1: rao, 2: 8}}
    lines = {s['key']: s['points'] for s in cumulative(epochs, owners, receipts)}
    assert lines['a'] == [[120, 0, 12], [200, 2, 20], [300, 2, 30]]
    assert lines['b'][-1] == [300, 15 / rao, 30]
    assert lines['c'] == [[200, 0, 20], [300, 1, 30]]
    assert cumulative([], {}, {}) == []


def test_cache_does_not_need_chain_to_replay_a_settlement(tmp_path):
    db = module['open_settlements'](tmp_path)
    db.execute('INSERT INTO settlements VALUES (?,?)', (101, '{"42":123456}'))
    assert module['settlement'](db, None, 101) == {42: 123456}
    db.close()
