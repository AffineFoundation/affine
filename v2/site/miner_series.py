"""Publish Affine Live standings from the continuous validator service directory.

Uses the service's local ledger, scoring and atomic JSON writer modules. The
dashboard caches and public file are independent of the weight writer.
"""
import json,sqlite3,time,os,hashlib
from pathlib import Path
from continuous import Ledger,Policy
from continuous_scoring import MODEL_V10, TOP_K, payout, resolve_model
from coordinator import write_json
import bittensor as bt
from incentive_shares import share_history
from training_earnings import cumulative, daily_pool, open_settlements, settlement

cfg=json.load(open('live-config.json'))
root=Path(cfg['private_root'])
floor=cfg['min_commit_block']
public=Path.home()/'subnet120/affine/website/public/telemetry/miner-series.json'
db=sqlite3.connect(f'file:{root}/scores.db?mode=ro',uri=True)
settlements=open_settlements(root)
cache=sqlite3.connect(root/'miner-history.db')
cache.executescript('''
CREATE TABLE IF NOT EXISTS incentives(block INTEGER PRIMARY KEY,data TEXT);
CREATE TABLE IF NOT EXISTS times(seq integer primary key,t integer);
CREATE TABLE IF NOT EXISTS epochs(block integer primary key, data text);
''')
chain=bt.Subtensor('finney')
chain.connect()
rpc=chain._client._substrate.raw

def read(s,k,*extra):
    return s.query(('SubtensorModule',k),[120,*extra])

def identity(h):
    return hashlib.sha256(h.encode()).hexdigest()[:16]

# Replay the immutable result log once on startup. Refit only on new evidence.
book=Ledger(':memory:','display',Policy(**cfg['policy']))
book_expire=cfg['policy']
history={}
last_seq=last_time=0
ranked={}

def live_policy():
    # Same policy source as weights_bridge.py (live-config.json, read on every run).
    return json.load(open('live-config.json'))['policy']


def scores(now):
    global last_seq,last_time,ranked,book,book_expire,history
    policy=live_policy()
    if policy!=book_expire:
        # Policy changed on disk: replay the whole result log under the new policy.
        book=Ledger(':memory:','display',Policy(**policy))
        book_expire=policy
        history={}
        last_seq=last_time=0
        ranked={}
    rows=db.execute('select s.seq,s.hotkey,s.delta,s.variance,s.king,s.challenger,j.id from scores s join jobs j using(commitment) where s.seq>? order by s.seq',(last_seq,))
    t=last_time
    for seq,h,d,v,king,challenger,job in rows:
        folder=root/'jobs'/job
        uid=json.loads((folder/'receipt.json').read_bytes())['uid']
        cache.execute('insert or ignore into times values (?,?)',(seq, min(now,int((folder/'result.json').stat().st_mtime))))
        t=max(t,cache.execute('select t from times where seq=?',(seq,)).fetchone()[0])
        book.db.execute('insert into scores values(?,?,?,?,?,?,?,?,?,?,?)',(seq,str(seq),h,'','',d,v,0,king,challenger,''))
        ranked={r['hotkey']:r for r in book.rankings()}
        for old in list(history):
            if old not in ranked: del history[old]
        r=ranked[h]
        if h not in history or history[h]['uid']!=uid or r['n']==1:
            history[h]=dict(uid=uid,key=identity(h),points=[],evidence=[])
        # Refit all active miners at each result. Future batches never affect earlier points.
        for key, v in ranked.items():
            if key not in history:
                # A history can become active again without scoring (expiry schedule /
                # grandfather limit rising): recover its uid from its latest scored job.
                prev=db.execute('select j.id from scores s join jobs j using(commitment) where s.hotkey=? and s.seq<=? order by s.seq desc limit 1',(key,seq)).fetchone()
                puid=json.loads((root/'jobs'/prev[0]/'receipt.json').read_bytes())['uid']
                history[key]=dict(uid=puid,key=identity(key),points=[],evidence=[])
            series=history[key]
            point=[t,100*v['score'],100*v['mean'],100*v['posterior_sd'],v['n']]
            if key==h or not series['points'] or point[1:]!=series['points'][-1][1]:
                series['points'].append(point)
                series['evidence'].append([v['samples'],100*v['observed']])
        last_seq,last_time=seq,t
    book.db.commit()
    cache.commit()
    return [history[key] for key in ranked]


def expiry_limit(policy, key, last, last_seq):
    # Same limit Ledger.allocation applies to this history now (schedule + grandfather).
    pol = Policy(**policy)
    if pol.grandfather:
        at_seq, g, revert = pol.grandfather
        if last < revert:
            rows = db.execute('select seq,hotkey from scores where seq<=? order by seq', (at_seq,)).fetchall()
            if key in pol.grandfathered([(r[0], r[1]) for r in rows]):
                return g
    return pol.limit_at(last_seq + 1)


def projected(snap, now):
    # Recheck registration for recipients and the first excluded rank.
    # A new holder of a UID cannot inherit an old hotkey's score.
    scores(now)
    policy = live_policy()
    if policy != book_expire:
        scores(now)
    # One source of truth with the hourly weights writer: weights_bridge.py builds
    # its payout from Ledger.allocation_snapshot(scores.db, Policy(**live-config policy)).
    allocation = Ledger.allocation_snapshot(root/'scores.db', Policy(**policy))
    eligible = set()
    sum_model = allocation.get('scoring_model') == MODEL_V10
    for row in allocation['ranking']:
        key = row['hotkey']
        # decaying-sum-lcb-v10 has no top_k cap: check registration for every ranked hotkey.
        if not sum_model and len(eligible) > TOP_K:
            break
        uid = history.get(key, {}).get('uid')
        if uid and str(read(snap, 'Keys', uid)) == key:
            eligible.add(key)
    rows, weights = payout(allocation['ranking'], eligible, model=allocation.get('scoring_model'))
    out = []
    for row in rows:
        key = row['hotkey']
        series = history.get(key)
        if series is None:
            continue
        # decaying-sum-lcb-v10 has no hard expiry (scores decay with half-life 32), so
        # remaining is null there and the site shows a dash.
        remaining = None if sum_model else expiry_limit(policy,key,row['last'],last_seq)-(last_seq-row['last'])
        item = dict(series, projectedWeight=weights.get(key, 0.0), remaining=remaining)
        if series['points'][-1][1] != 100*row['score']:
            point = list(series['points'][-1])
            point[0:2] = [now, 100*row['score']]
            item['points'] = series['points']+[point]
            item['evidence'] = series['evidence']+[series['evidence'][-1]]
        out.append(item)
    return out

def epoch(end):
    saved=cache.execute('select data from epochs where block=?',(end,)).fetchone()
    if saved:return json.loads(saved[0])
    s,prev=chain.at(end),chain.at(end-1)
    start=int(read(prev,'LastEpochBlock'))
    if not 0<start<end:raise ValueError('epoch boundary')
    begin=max(floor-1,start)
    entry=[start,begin,end,int(chain.at(begin).timestamp().timestamp()),int(s.timestamp().timestamp()),[]]
    with cache:cache.execute('insert into epochs values (?,?)',(end,json.dumps(entry)))
    return entry

def distribution(block):
    saved=cache.execute('select data from incentives where block=?',(block,)).fetchone()
    if saved:return json.loads(saved[0])
    state=chain.at(block)
    rows=[]
    for uid,weight in enumerate(read(state,'Incentive')):
        if weight:
            key=identity(str(read(state,'Keys',uid))) if uid else 'burn'
            rows.append([uid,key,int(weight)])
    if not rows:raise ValueError('empty incentive vector')
    sample=[block,int(state.timestamp().timestamp()),rows]
    with cache:cache.execute('insert or ignore into incentives values (?,?)',(block,json.dumps(sample)))
    return sample

def snapshot():
    b=chain._call(rpc.get_block_number(chain._call(rpc.get_chain_finalised_head())))
    snap=chain.at(b)
    end=int(read(snap,'LastEpochBlock'))
    fraction=int(read(snap,'SubnetEmissionWeights')[4])
    pct=100*fraction/(2**64-1)
    periods=[]
    while end>=floor:
        item=epoch(end)
        periods.append(item)
        end=item[0]
    daily=None
    if periods:
        _,begin,end,t0,t1=periods[0][:5]
        daily=daily_pool(int(read(snap,'SubnetAlphaOutEmission')),fraction,
                         read(snap,'MechanismEmissionSplit'),read(snap,'MechanismCountCurrent'),
                         end-begin,t1-t0)
    # Do not infer past weights from paid amounts. Zero-emission epochs still have incentives.
    blocks=sorted({floor,*(period[2] for period in periods)})
    samples=[distribution(h) for h in blocks]
    if b>blocks[-1]:
        # Include the live vector without persisting every block.
        weights=[(i,int(w)) for i,w in enumerate(read(snap,'Incentive')) if w]
        if weights and weights!=[(uid,w) for uid,key,w in samples[-1][2]]:
            samples.append(distribution(b))
    shares=share_history(samples)
    owners={block: rows for block,_,rows in samples}
    # A delayed settlement must not stall standings or be published as a zero.
    receipts = {}
    for period in reversed(periods):
        block = period[2]
        try:
            amounts = settlement(settlements, chain, block)
            if not amounts.keys() <= {uid for uid, _, _ in owners[block]}:
                raise ValueError("No training hotkey at settlement")
        except Exception as exc:
            print("Training settlement pending", block, type(exc).__name__, flush=True)
            break
        receipts[block] = amounts
    payouts = cumulative([p for p in periods if p[2] in receipts], owners, receipts)
    now = int(time.time())
    model = resolve_model(live_policy().get('scoring_model'))
    doc = dict(scoring=model, updated=now, minerShare=pct, block=b,
               topK=None if model == MODEL_V10 else TOP_K,
               scores=projected(snap, now), incentiveShares=shares, payouts=payouts,
               trainingAlphaPerDay=daily, settledBlock=max(receipts, default=None),
               settlementDelayed=len(receipts) < len(periods))
    write_json(public,doc)
    os.chmod(public,0o644)

if __name__ == '__main__':
    while True:
        snapshot()
        time.sleep(15)
