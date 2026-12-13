"""Compare the normalized current feeds with their original published records."""
from terminal_data import build,urls,fetch_feed
from collections import Counter
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import math,copy
with ThreadPoolExecutor(5) as ex:
 feeds=dict(zip(urls,ex.map(fetch_feed,urls)))
d=build(copy.deepcopy(feeds))
print(datetime.now(timezone.utc).isoformat(),d['asof'])
rows=d['rows']
assert len(rows)==len(feeds['evals']['evals'])
for r,s in zip(rows,feeds['evals']['evals']):
 assert all(r[k]==v for k,v in s.items())
print('All original evaluation fields preserved',len(rows))
q=d['quotes']
assert len(q['holders'])==25
for n in [10,25]:
 total=sum(r['share'] for r in q['holders'][:n])
 assert abs(total-q[f'top{n}Share'])<.00005
 print('Holder share',n,total)
c=q['candles']
assert all(r['l']<=min(r['o'],r['c'])<=max(r['o'],r['c'])<=r['h'] and r['vol']>=0 for r in c)
assert all(b['t']>a['t'] for a,b in zip(c,c[1:]))
print('OHLC bounds, volume and time order',len(c))
m=d['market']
print('Market source',m['marketSource'],m['block'])
assert math.isclose(m['supplyAlpha']*m['tmcPrice'],m['marketCapTao'],rel_tol=.0001)
assert math.isclose(m['effectiveDailyAlpha']+m['dailyBurnAlpha'],m['dailyAlpha'])
print('Market cap and net issuance reconcile')
f=d['fees']
assert abs(f['credited']-f['charged']-f['balance'])<1e-6
print('Fee ledger balances',f['accounts'])
a=d['pool']['active']
assert all(sum(a[k].values())==d['pool']['active_size'] for k in ['by_env','by_source_prefix'])
assert sum(r['count'] for r in a['score_histogram'])==d['pool']['active_size']
print('Three independent pool totals',d['pool']['active_size'])
neurons=d['neurons']
assert len({r['uid'] for r in neurons})==len(neurons)
print('Unique neurons',len(neurons))
ranked=sorted(neurons,key=lambda r:r['emissionRank'])
assert [r['emissionRank'] for r in ranked]==list(range(1,len(ranked)+1))
assert all(a['emission']>=b['emission'] for a,b in zip(ranked,ranked[1:]))
print('Contiguous ranks, descending including ties',len(ranked),'distinct rounded values',len({r['emission'] for r in ranked}))
print('Current keys matching recorded seats',sum(r['hotkey']==next((n['hotkey'] for n in neurons if n['uid']==r['uid']),None) for r in rows))
print('Terminal and Affine payout UID agreement',set(r['uid'] for r in feeds['live']['kings'])==set(r['uid'] for r in d['kings']))
print('Loaded rollout index',len(d['roll']['seats']),len(d['roll']['kings']))
