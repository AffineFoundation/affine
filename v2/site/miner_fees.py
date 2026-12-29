"""Read-only SN120 fee accounting for Affine Live. No wallet or signer."""
import asyncio
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

NETUID = 120
TRAINING = 0
CHANNEL = 1
RECYCLED = "RAORecycledForRegistration"


def identity(hotkey):
    return hashlib.sha256(hotkey.encode()).hexdigest()[:16]


def open_cache(root):
    db = sqlite3.connect(root / "miner-fees.db", timeout=10, check_same_thread=False)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS paid(
            seq INTEGER PRIMARY KEY, block INTEGER NOT NULL, key TEXT NOT NULL, rao INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS registrations(
            block INTEGER NOT NULL, idx INTEGER NOT NULL, key TEXT NOT NULL, rao INTEGER NOT NULL,
            PRIMARY KEY(block,idx));
        CREATE TABLE IF NOT EXISTS checkpoints(block INTEGER PRIMARY KEY, recycled INTEGER NOT NULL);
    """)
    return db


def commitments(events, h, first, last):
    rows = []
    for item in events:
        event = item.get('event', item)
        if (event['module_id'], event['event_id']) != ('Commitments', 'CommitmentBurned'):
            continue
        a = event['attributes']
        if (a['netuid'], a['mecid'], a['channel']) != (NETUID, TRAINING, CHANNEL):
            continue
        if type(a['tao']) is not int or a['tao'] < 0 or not a['hotkey']:
            raise ValueError('Bad receipt')
        rows.append((a['seq'], h, identity(a['hotkey']), a['tao']))
    if [r[0] for r in rows] != list(range(first, last+1)):
        raise ValueError(f'Incomplete receipts at {h}')
    return rows


async def events(client, h):
    from bittensor._generated.storage import System
    state = await client.at(h)
    return await state.query(System.Events)


async def fetch_receipts(client, job):
    h, first, last = job
    return commitments(await events(client, h), h, first, last)


async def backfill_paid(client, db, jobs, concurrency=3):
    for i in range(0, len(jobs), concurrency):
        results = await asyncio.gather(*(fetch_receipts(client, j) for j in jobs[i:i+concurrency]),
                                       return_exceptions=True)
        with db:
            for result in results:
                if not isinstance(result, BaseException):
                    db.executemany('INSERT OR IGNORE INTO paid VALUES(?,?,?,?)', result)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if len(jobs) > 30:
            if i % 60 == 0:
                print('Paid commitment blocks', i, '/', len(jobs), flush=True)
            await asyncio.sleep(.20)


def outstanding(history, db, floor, end):
    jobs = history.execute('''SELECT b.h,a.n+1,b.n FROM history b
            JOIN history a ON a.h=b.h-1 WHERE b.h BETWEEN ? AND ? AND b.n>a.n ORDER BY b.h''',
                           (floor, end))
    known = {h for h, in db.execute('SELECT DISTINCT block FROM paid')}
    return [(h, first, last) for h, first, last in jobs if h not in known]


async def counter(client, h):
    state = await client.at(h)
    value = await state.query(('SubtensorModule', RECYCLED), [NETUID])
    if type(value) is not int or value < 0:
        raise ValueError(f'Invalid registration counter at {h}')
    return value


async def hints(client, lower, end):
    """Use current UID registration heights to accelerate the initial replay.
    Replaced UIDs are recovered independently from the cumulative fee counter.
    """
    raw = client._substrate.raw
    block = await raw.get_block_hash(end)
    codec = await raw._runtimes.codec_at(block)
    entry = codec.storage_entry('SubtensorModule', 'BlockAtRegistration')
    size = await (await client.at(end)).query(('SubtensorModule', 'SubnetworkN'), [NETUID])
    keys = ['0x'+codec.storage_key(entry, [NETUID, uid]).hex() for uid in range(size)]
    data = await raw.rpc_request('state_queryStorageAt', [keys, block])
    if len(data) != 1 or data[0]['block'] != block:
        raise ValueError('Invalid registration snapshot')
    heights = {int.from_bytes(bytes.fromhex(v[2:]), 'little') for _, v in data[0]['changes'] if v}
    return sorted(h for h in heights if lower < h <= end)


def registration_rows(entries, h, before):
    # The runtime emits the cumulative counter immediately before NeuronRegistered.
    # Match by extrinsic and event order, including multiple calls in a batch.
    pending = None
    rows = []
    last = before
    for idx, item in enumerate(entries):
        event = item.get('event', item)
        if event['module_id'] != 'SubtensorModule':
            continue
        name = event['event_id']
        if name not in ('RAORecycledForRegistrationSet', 'NeuronRegistered'):
            continue
        attrs = event['attributes']
        if attrs[0] != NETUID:
            continue
        if name == 'RAORecycledForRegistrationSet':
            if pending is not None or attrs[1] < last:
                raise ValueError(f'Unmatched registration fee at {h}')
            pending = (item['extrinsic_idx'], attrs[1]-last)
            last = attrs[1]
        elif pending is not None:
            if pending[0] != item['extrinsic_idx'] or not attrs[2]:
                raise ValueError(f'Wrong registration at {h}')
            rows.append((h, idx, identity(attrs[2]), pending[1]))
            pending = None
    if pending is not None:
        raise ValueError(f'Missing registration at {h}')
    return rows, last


async def registration_block(client, h):
    before, entries = await asyncio.gather(counter(client, h-1), events(client, h))
    rows, after = registration_rows(entries, h, before)
    return h, before, after, rows


async def registration_windows(client, start, initial, end, total, *, use_hints=True):
    """Yield consecutive reconciled windows, locating any missing fee by bisection."""
    if total < initial:
        raise ValueError('Registration counter fell')
    known = await hints(client, start, end) if use_hints and total > initial and end-start > 300 else []
    for i in range(0, len(known), 2):
        blocks = await asyncio.gather(*(registration_block(client, h) for h in known[i:i+2]))
        for h, before, after, rows in blocks:
            if initial != before:
                async for result in registration_windows(client, start, initial, h-1, before, use_hints=False):
                    yield result
            yield h, after, rows
            start, initial = h, after
    while initial < total:
        low, high = start+1, end
        while low < high:
            mid = (low+high)//2
            if await counter(client, mid) == initial:
                low = mid+1
            else:
                high = mid
        h, before, after, rows = await registration_block(client, low)
        if h > end or before != initial or not initial < after <= total:
            raise ValueError(f'Unreconciled registration at {h}')
        yield h, after, rows
        start, initial = h, after
    if initial != total:
        raise ValueError('Failed to balance registration fees')
    if start < end:
        yield end, total, []


async def backfill_registrations(client, db, floor, end):
    start = floor-1
    if not db.execute('SELECT 1 FROM checkpoints WHERE block=?', (start,)).fetchone():
        initial = await counter(client, start)
        with db:
            db.execute('INSERT INTO checkpoints VALUES(?,?)', (start, initial))
    start, initial = db.execute('SELECT block,recycled FROM checkpoints WHERE block BETWEEN ? AND ? '
                                'ORDER BY block DESC LIMIT 1', (start, end)).fetchone()
    if start == end:
        return
    total = await counter(client, end)
    async for h, current, rows in registration_windows(client, start, initial, end, total):
        with db:
            db.executemany('INSERT OR IGNORE INTO registrations VALUES(?,?,?,?)', rows)
            db.execute('INSERT INTO checkpoints VALUES(?,?)', (h, current))


def snapshot(db, history, floor, end):
    """Publish only complete finalized intervals, including fees on failed jobs."""
    first = history.execute('SELECT n FROM history WHERE h=?', (floor-1,)).fetchone()[0]
    last, at = history.execute('SELECT n,t FROM history WHERE h=?', (end,)).fetchone()
    count, lo, hi = db.execute('SELECT count(*),min(seq),max(seq) FROM paid '
                               'WHERE block BETWEEN ? AND ?', (floor, end)).fetchone()
    if count != last-first or (count and (lo, hi) != (first+1, last)):
        raise ValueError('Incomplete paid history')
    boundaries = db.execute('SELECT recycled FROM checkpoints WHERE block IN (?,?) ORDER BY block',
                            (floor-1, end)).fetchall()
    ledger = defaultdict(lambda: dict(commitRao=0, registrationRao=0, commitCount=0, registrationCount=0))
    for table, prefix in [('paid', 'commit'), ('registrations', 'registration')]:
        for key, number, rao in db.execute(f'SELECT key,count(*),sum(rao) FROM {table} '
                                           'WHERE block BETWEEN ? AND ? GROUP BY key', (floor, end)):
            ledger[key][prefix+'Count'] = number
            ledger[key][prefix+'Rao'] = rao
    total = sum(row['registrationRao'] for row in ledger.values())
    if len(boundaries) != 2 or total != boundaries[1][0]-boundaries[0][0]:
        raise ValueError('Incomplete registration history')
    return dict(startBlock=floor, block=end, updated=at, commitmentCount=count,
                registrationRao=total, byKey=dict(ledger))


def publish(path, data):
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as out:
            json.dump(data, out, separators=(',', ':'), allow_nan=False)
        os.chmod(out.name, 0o644)
        os.replace(out.name, path)
    finally:
        if 'out' in locals():
            Path(out.name).unlink(missing_ok=True)


def run():
    import bittensor as bt
    config = json.loads(Path('live-config.json').read_text())
    root = Path(config['private_root'])
    floor = config['min_commit_block']
    public = Path.home()/'subnet120/affine/website/public/telemetry/miner-fees.json'
    db = open_cache(root)
    history = sqlite3.connect(f'file:{root}/commitments.db?mode=ro', uri=True)
    previous = None
    with bt.Subtensor('archive') as chain:
        while True:
            end = history.execute('SELECT max(h) FROM history').fetchone()[0]
            if end and end >= floor and end != previous:
                jobs = outstanding(history, db, floor, end)
                if jobs:
                    chain._call(backfill_paid(chain._client, db, jobs))
                chain._call(backfill_registrations(chain._client, db, floor, end))
                doc = snapshot(db, history, floor, end)
                publish(public, doc)
                if previous is None or jobs:
                    print('Fee snapshot', end, doc['commitmentCount'], 'commitments', flush=True)
                previous = end
            time.sleep(20)


if __name__ == '__main__':
    run()
