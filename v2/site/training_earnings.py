"""Training rewards for Affine Live. This module only reads chain state."""
import json
import sqlite3

RAO = 10**9
NETUID = 120


def daily_pool(issuance, miner_fraction, split, mechanisms, blocks, seconds):
    """Project a day at the current allocation and the last epoch's block cadence."""
    if not split and mechanisms != 1:
        return None
    training = split[0] if split else 65535
    if (not 0 <= training <= 65535 or not 0 <= miner_fraction <= 2**64 - 1
            or issuance < 0 or blocks <= 0 or seconds <= 0):
        return None
    per_block = issuance / RAO * (miner_fraction / (2**64 - 1)) * (training / 65535)
    return per_block * blocks * 86400 / seconds


def training_receipts(events):
    """Read the miner-only payout vector. A missing event is not a zero payout."""
    matches = [e['attributes']['emissions'] for e in events
               if e.get('module_id') == 'SubtensorModule'
               and e.get('event_id') == 'IncentiveAlphaEmittedToMiners'
               and e.get('attributes', {}).get('netuid') == NETUID]
    if len(matches) != 1 or not matches[0]:
        raise ValueError('Expected one finalized SN120 miner reward vector')
    if any(type(v) is not int or v < 0 for v in matches[0]):
        raise ValueError('Invalid miner settlement')
    return {uid: v for uid, v in enumerate(matches[0]) if uid and v}


def open_settlements(root):
    db = sqlite3.connect(root / 'training-settlements.db')
    db.execute('CREATE TABLE IF NOT EXISTS settlements (block INTEGER PRIMARY KEY, amounts TEXT)')
    return db


def settlement(db, chain, block):
    saved = db.execute('SELECT amounts FROM settlements WHERE block=?', (block,)).fetchone()
    if saved:
        return {int(k): v for k, v in json.loads(saved[0]).items()}
    from bittensor._generated.storage import System
    amounts = training_receipts(chain.at(block).query(System.Events))
    with db:
        db.execute('INSERT OR IGNORE INTO settlements VALUES (?,?)', (block, json.dumps(amounts)))
    return amounts


def cumulative(periods, distributions, receipts):
    """Attribute each payment to the hotkey that held the UID at settlement.

    The legacy epoch cache also contains estimates from the full subnet pool.
    Only use its time boundaries. Sum the event values in integer base units.
    """
    lines, totals = {}, {}
    for _, begin, end, t0, t1, *_ in sorted(periods, key=lambda item: item[2]):
        owners = {uid: key for uid, key, _weight in distributions[end] if uid}
        for uid, amount in receipts[end].items():
            key = owners[uid]
            if key not in lines:
                lines[key] = dict(uid=uid, key=key, points=[[t0, 0, begin]])
            totals[key] = totals.get(key, 0) + amount
        for key, line in lines.items():
            line['points'].append([t1, totals[key] / RAO, end])
    return list(lines.values())
