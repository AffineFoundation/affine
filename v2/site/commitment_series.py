"""Read finalized SN120 training commitments for the Live dashboard.

Run from the continuous service directory with the chain dependency installed.
The base history is the existing commitments.db cursor. --backfill fills a
separate cache from public archive data, newest first, without moving the cursor.
No account details or miner payloads are retained.
"""
import argparse
import asyncio
import bisect
import functools
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

Q = 1 << 32
HOUR = 3600
DAY = 24 * HOUR
NETUID = 120
CHANNEL = 1
TRAINING = 0
U64_MAX = 2**64 - 1
RAO = 10**9
ITEMS = ("SubnetTAO", "SubnetAlphaIn", "SubnetAlphaOutEmission",
         "SubnetEmissionWeights", "MechanismEmissionSplit", "MechanismCountCurrent")


def open_cache(root):
    db = sqlite3.connect(root / 'commitment-metrics.db', timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS observations(
        h INTEGER PRIMARY KEY, paid INTEGER NOT NULL, tao INTEGER NOT NULL,
        alpha INTEGER NOT NULL, issuance INTEGER NOT NULL,
        miner_fraction TEXT NOT NULL, training_fraction INTEGER NOT NULL)""")
    return db


def burned(events, expected):
    receipts = []
    for entry in events:
        ev = entry.get('event', entry)
        if ev.get('module_id') != 'Commitments' or ev.get('event_id') != 'CommitmentBurned':
            continue
        info = ev['attributes']
        if (info['netuid'], info['mecid'], info['channel']) == (NETUID, TRAINING, CHANNEL):
            receipts.append(int(info['tao']))
    if len(receipts) != expected or any(n < 0 for n in receipts):
        raise ValueError('Receipt count or amount does not match the finalized channel')
    return sum(receipts)


async def read_block(raw, h, count):
    """Read reserves, emission settings and any paid events at one block hash."""
    from bittensor._transport.interface import decode_storage_value
    block = await raw.get_block_hash(h)
    if not block:
        raise ValueError('Missing finalized block')
    codec = await raw._runtimes.codec_at(block)
    requests = [('SubtensorModule', name, [NETUID]) for name in ITEMS]
    if count:
        requests.append(('System', 'Events', []))
    entries = []
    for pallet, name, params in requests:
        entry = codec.storage_entry(pallet, name)
        entries.append((entry, '0x' + codec.storage_key(entry, params).hex()))
    data = await raw.rpc_request('state_queryStorageAt', [[key for _, key in entries], block])
    if len(data) != 1 or data[0]['block'] != block:
        raise ValueError('Snapshot mismatch')
    changes = dict(data[0]['changes'])
    def decode(entry, key):
        value = changes[key]
        return decode_storage_value(codec, entry, bytes.fromhex(value[2:]) if value else None)
    tao, alpha, issuance, weights, split, mechanisms, *rest = [decode(*pair) for pair in entries]
    fraction = split[TRAINING] if split else (65535 if mechanisms == 1 else None)
    if (not alpha or not tao or not 0 <= weights[4] <= U64_MAX
            or fraction is None or not 0 <= fraction <= 65535 or issuance < 0):
        raise ValueError('Incomplete miner emission snapshot')
    return (h, burned(rest[0] if rest else [], count), tao, alpha,
            issuance, str(weights[4]), fraction)


async def fetch(raw, jobs):
    return await asyncio.gather(*(read_block(raw, *job) for job in jobs), return_exceptions=True)


def pending(db, rows):
    if len(rows) < 2:
        return []
    known = {r[0] for r in db.execute('SELECT h FROM observations WHERE h BETWEEN ? AND ?',
                                      (rows[0][0], rows[-1][0]))}
    jobs = []
    for prev, cur in zip(rows, rows[1:]):
        h, _, seq, _ = cur
        if h != prev[0] + 1 or seq < prev[2]:
            raise ValueError('Non-contiguous block or counter history')
        if h not in known:
            jobs.append((h, seq - prev[2]))
    return jobs


def update(db, chain, jobs):
    results = chain._call(fetch(chain._client._substrate.raw, jobs))
    with db:
        db.executemany("INSERT OR IGNORE INTO observations VALUES(?,?,?,?,?,?,?)",
                       [r for r in results if not isinstance(r, BaseException)])
    for result in results:
        if isinstance(result, BaseException):
            raise result


def backfill(root):
    import bittensor as bt
    history = sqlite3.connect(f'file:{root}/commitments.db?mode=ro', uri=True)
    db = open_cache(root)
    chain = bt.Subtensor('archive')
    chain.connect()
    jobs = pending(db, recent(history))[::-1]
    print('Missing observations', len(jobs), flush=True)
    chunk_size = 2  # Leave capacity for live requests on the public archive.
    for i in range(0, len(jobs), chunk_size):
        if i % 200 == 0:
            print('Backfilled', i, 'of', len(jobs), flush=True)
        for attempt in range(10):
            try:
                update(db, chain, jobs[i:i+chunk_size])
                break
            except Exception as exc:
                print('Archive retry', jobs[i][0], type(exc).__name__, flush=True)
                if attempt == 9:
                    raise
                time.sleep(min(60, 5 * 2**attempt))
        time.sleep(6)
    print('Backfill complete', flush=True)


# Match the runtime's fixed-point decay, including rounding after each multiply.
def power(f, n):
    result = Q
    while n > 0:
        if n & 1:
            result = result * f >> 32
        f = f * f >> 32
        n >>= 1
    return result


@functools.lru_cache(maxsize=32)
def decay(half):
    if not half:
        return Q
    lo, hi = 0, Q
    while hi - lo > 1:
        m = (lo + hi) // 2
        if power(m, half) > Q // 2:
            hi = m
        else:
            lo = m
    return lo


def price(c, h):
    if not c or not c['enabled']:
        return None
    elapsed = max(0, h - c['last_update_block'])
    if not elapsed or not c['half_life']:
        return c['burn']
    scaled = c['burn'] * power(decay(c['half_life']), elapsed) >> 32
    return max(c['min_burn'], min(c['max_burn'], scaled))


async def receipt(client, h):
    s = await client.at(h)
    channel = [[NETUID, CHANNEL]]
    ts, n, c = await asyncio.gather(
        s.timestamp(),
        s.query(('Commitments', 'CommitBurnSequence'), channel),
        s.query(('Commitments', 'CommitBurnConfig'), channel),
    )
    return h, int(ts.timestamp()), n, price(c, h)


async def batch(client, start, end):
    return await asyncio.gather(*(receipt(client, h) for h in range(start, end + 1)))


def recent(db):
    last = db.execute('SELECT max(t) FROM history').fetchone()[0]
    if last is None:
        return []
    return db.execute('SELECT h,t,n,c FROM history WHERE t>=? ORDER BY h',
                      (last - DAY - 2 * HOUR,)).fetchall()


def series(rows, observations):
    """Keep hourly windows separate from the instantaneous block observations.

    flows = [unix time, blocks, TAO burned, miner TAO equivalent, training subset].
    emissions = [unix time, miner alpha issued on this block, TAO per alpha].
    Convert each block's issued alpha at that block's pool price before summing.
    The quoted next fee in history is never used as a proxy for the amount paid.
    """
    if len(rows) < 2:
        return None
    times = [r[1] for r in rows]
    points, flows, emissions = [], [], []
    missing = -1
    totals = [(0, 0., 0.)]
    for i, (h, t, n, cost) in enumerate(rows):
        paid, miner, training = totals[-1]
        obs = observations.get(h)
        if obs is None or (i and h != rows[i-1][0] + 1):
            missing = i
        if obs is not None:
            amount, tao, alpha, issuance, share, split = obs
            miner_alpha = issuance / RAO * (int(share) / U64_MAX)
            spot = tao / alpha
            if i and t >= times[-1] - DAY:
                emissions.append([t, miner_alpha, spot])
            block_value = miner_alpha * spot
            paid += amount
            miner += block_value
            training += block_value * split / 65535
        totals.append((paid, miner, training))
        if not i or t < times[-1] - DAY:
            continue
        # The interval is (t - 3600, t]. Count the real blocks in it.
        left = bisect.bisect_right(times, t - HOUR)
        count = n - rows[max(0, left-1)][2]
        points.append([t, count, cost / RAO if cost is not None else None])
        if left == 0 or missing >= left:
            continue
        before_paid, before_miner, before_training = totals[left]
        flows.append([t, i + 1 - left, (paid - before_paid) / RAO,
                      round(miner - before_miner, 12), round(training - before_training, 12)])
    return dict(block=rows[-1][0], points=points, flows=flows,
                emissions=emissions, partial=times[-1]-times[0] < HOUR)


def publish(rows, db, out):
    observations = {h: values for h, *values in db.execute(
        'SELECT * FROM observations WHERE h BETWEEN ? AND ?', (rows[0][0], rows[-1][0]))}
    data = series(rows, observations)
    if not data:
        return
    with tempfile.NamedTemporaryFile('w', dir=out.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False, separators=(',', ':'))
        f.flush()
        os.fsync(f.fileno())
        os.fchmod(f.fileno(), 0o644)
    os.replace(f.name, out)


def monitor(cfg, root, out):
    import bittensor as bt
    db = sqlite3.connect(root / 'commitments.db')
    db.execute('CREATE TABLE IF NOT EXISTS history(h INTEGER PRIMARY KEY,t INTEGER,n INTEGER,c INTEGER)')
    cache = open_cache(root)
    chain = bt.Subtensor('finney')
    chain.connect()
    raw = chain._client._substrate.raw
    first = True
    while True:
        end = chain._call(raw.get_block_number(chain._call(raw.get_chain_finalised_head())))
        last = db.execute('SELECT max(h) FROM history').fetchone()[0]
        start = cfg['min_commit_block'] - 1 if last is None else last + 1
        for h in range(start, end + 1, 6):
            rows = chain._call(batch(chain._client, h, min(h + 5, end)))
            with db:
                db.executemany('INSERT INTO history VALUES (?,?,?,?)', rows)
        if first or start <= end or not out.exists():
            rows = recent(db)
            if len(rows) > 1:
                # Live nodes prune historical state. Leave older holes to --backfill.
                # A missing snapshot must never suppress publication of fee and count.
                try:
                    jobs = pending(cache, rows[-201:])[::-1]
                    if jobs:
                        update(cache, chain, jobs[:6])
                except Exception as exc:
                    print('Flow data incomplete', type(exc).__name__, flush=True)
                publish(rows, cache, out)
                first = False
        time.sleep(7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backfill', action='store_true')
    parser.add_argument('--output', type=Path, default=Path.home() /
                        'subnet120/affine/website/public/telemetry/commitments.json')
    args = parser.parse_args()
    config = json.loads(Path('live-config.json').read_text())
    private = Path(config['private_root'])
    if args.backfill:
        backfill(private)
    else:
        monitor(config, private, args.output)
