"""Fee publisher tests. The ledger uses raw integer RAO throughout."""
import asyncio
import runpy
import sqlite3
from pathlib import Path

import pytest

fees = runpy.run_path(str(Path(__file__).parents[1] / 'site' / 'miner_fees.py'))
identity = fees['identity']


def commitment(seq, key, amount, channel=1):
    attrs = dict(netuid=120, mecid=0, channel=channel, hotkey=key, seq=seq, tao=amount)
    return dict(module_id='Commitments', event_id='CommitmentBurned', attributes=attrs)


def registration(idx, total, key):
    return [dict(extrinsic_idx=idx, event=dict(module_id='SubtensorModule', event_id=name, attributes=a))
            for name, a in [('RAORecycledForRegistrationSet', (120, total)),
                            ('NeuronRegistered', (120, 5, key))]]


def test_fees_are_per_key_even_if_uid_reused(tmp_path):
    db = fees['open_cache'](tmp_path)
    history = sqlite3.connect(':memory:')
    history.execute('CREATE TABLE history(h INTEGER PRIMARY KEY, t INTEGER, n INTEGER)')
    history.executemany('INSERT INTO history VALUES(?,?,?)', [(7, 1, 3), (8, 2, 5), (9, 3, 6)])
    assert fees['outstanding'](history, db, 8, 9) == [(8, 4, 5), (9, 6, 6)]
    receipts = [commitment(1, 'other', 120, 2), commitment(4, 'first', 15), commitment(5, 'first', 25)]
    db.executemany('INSERT INTO paid VALUES(?,?,?,?)', fees['commitments'](receipts, 8, 4, 5))
    events = registration(1, 50, 'first') + registration(1, 70, 'second') + registration(2, 80, 'first')
    rows, total = fees['registration_rows'](events, 8, 20)
    db.executemany('INSERT INTO registrations VALUES(?,?,?,?)', rows)
    db.executemany('INSERT INTO checkpoints VALUES(?,?)', [(7, 20), (9, total)])
    with pytest.raises(ValueError, match='Incomplete paid'):
        fees['snapshot'](db, history, 8, 9)
    db.execute('INSERT INTO paid VALUES(?,?,?,?)', (6, 9, identity('second'), 55))
    assert fees['outstanding'](history, db, 8, 9) == []
    doc = fees['snapshot'](db, history, 8, 9)
    assert doc['byKey'] == {
        identity('first'): dict(commitCount=2, commitRao=40, registrationCount=2, registrationRao=40),
        identity('second'): dict(commitCount=1, commitRao=55, registrationCount=1, registrationRao=20)}
    assert doc['commitmentCount'] == 3 and doc['registrationRao'] == 60
    db.execute('DELETE FROM registrations')
    with pytest.raises(ValueError, match='Incomplete registration'):
        fees['snapshot'](db, history, 8, 9)


def test_rejects_missing_or_misassigned_fees():
    with pytest.raises(ValueError):
        fees['commitments']([commitment(5, 'other', 40)], 9, 4, 5)
    first, second = registration(1, 24, 'key')
    second['extrinsic_idx'] = 2
    with pytest.raises(ValueError):
        fees['registration_rows']([first, second], 10, 20)
    with pytest.raises(ValueError):
        fees['registration_rows']([first], 10, 20)


def test_recovers_fees_for_replaced_registrations(monkeypatch):
    async def hints(client, start, end):
        return [400]

    async def counter(client, h):
        return 10 if h < 75 else 15 if h < 400 else 23 if h < 500 else 42

    async def events(client, h):
        return registration(0, await counter(client, h), str(h))

    windows = fees['registration_windows']
    monkeypatch.setitem(windows.__globals__, 'hints', hints)
    monkeypatch.setitem(windows.__globals__, 'counter', counter)
    monkeypatch.setitem(windows.__globals__, 'events', events)

    async def collect():
        return [(h, total, sum(r[3] for r in rows)) async for h, total, rows in windows(None, 0, 10, 501, 42)]

    assert asyncio.run(collect()) == [(75, 15, 5), (399, 15, 0), (400, 23, 8),
                                     (500, 42, 19), (501, 42, 0)]
