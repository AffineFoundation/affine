#!/usr/bin/env python3
"""Opening-crown ranking for the SN120 epoch cutover (Jacob t1364u, 2026-12-14). Read-only. UTC only."""
import json, math, re, collections, sys
from datetime import datetime, timezone
P = '/home/operator/subnet120/affine/website/public/evals.json'
FREEZE = '2026-12-14T15:21:12Z'; START = '2026-12-14T00:21:12Z'; HEAD = '8af29056'
DIGEST = '34786d2c12eed105129c7895f656aaf50d597ca1d8d391cc2a316425015c705b'
d = json.load(open(P)); DQ = json.load(open('/home/operator/sn120-liquid/disqualified_seats.json'))['seats']
ev = [e for e in d['evals'] if str(e.get('head_version_id', '')).startswith(HEAD)]
def batch(s): return re.sub(r'-r\d+$', '', s)
incl, excl = [], []
for e in ev:
    s = e['seat']; fa = e.get('finished_at') or ''
    if not (START <= fa < FREEZE) and e['status'] != 'interrupted':
        excl.append((s, e['uid'], 'outside window (finished %s)' % fa)); continue
    if e['status'] == 'interrupted': excl.append((s, e['uid'], 'incomplete: interrupted at crown freeze 15:21:12Z')); continue
    if e['status'] not in ('lost', 'won', 'win'): excl.append((s, e['uid'], 'status %s: %s' % (e['status'], (e.get('reason') or '')[:80]))); continue
    co = e.get('candidate_outcomes') or ''
    if isinstance(co, list): co = co[0] if len(co) == 1 else None
    if not co: excl.append((s, e['uid'], 'no saved per-task outcomes')); continue
    if e.get('draw_digest') != DIGEST: excl.append((s, e['uid'], 'different task draw')); continue
    rec = dict(seat=s, batch=batch(s), uid=e['uid'], hotkey8=e['hotkey'][:8], oc=co.rstrip('-'), status=e['status'], n=e.get('n'), started=e.get('started_at'), finished=fa, official_pass_rate=e.get('pass_rate'), reason=(e.get('reason') or '')[:90], ln_lambda=e.get('ln_lambda'))
    if s in DQ: rec['dq'] = DQ[s]['reason']
    incl.append(rec)
# group seats per batch: per-task average over seats covering the task
B = collections.OrderedDict()
for r in sorted(incl, key=lambda r: r['started'] or ''):
    B.setdefault(r['batch'], []).append(r)
rows = []
codes = collections.Counter()
for b, rs in B.items():
    L = max(len(r['oc']) for r in rs)
    per = []
    for i in range(L):
        v = [1.0 if r['oc'][i] == 'P' else 0.0 for r in rs if i < len(r['oc'])]
        per.append(sum(v) / len(v))
    for r in rs: codes.update(r['oc'])
    rows.append(dict(batch=b, uid=rs[0]['uid'], seats=[r['seat'] for r in rs], per=per, n=L, dq=next((r['dq'] for r in rs if 'dq' in r), None), statuses=[r['status'] for r in rs], reasons=[r['reason'] for r in rs], official=[r['official_pass_rate'] for r in rs], finished=max(r['finished'] for r in rs), started=min(r['started'] for r in rs)))
elig = [r for r in rows if not r['dq']]
dq = [r for r in rows if r['dq']]
N = min(r['n'] for r in elig)
def score(r, n): return sum(r['per'][:n]) / n
def rank(pool, n):
    return sorted([r for r in pool if r['n'] >= n], key=lambda r: (-score(r, n), r['started']))
out = {'window': [START, FREEZE], 'head': HEAD, 'draw_digest': DIGEST, 'outcome_codes_seen': dict(codes), 'n_eligible_batches': len(elig), 'shared_prefix_N': N, 'excluded_seats': excl, 'disqualified': [(r['batch'], r['uid'], r['dq'], r['n']) for r in dq]}
def tbl(pool, n, k=10):
    t = rank(pool, n)
    res = []
    for i, r in enumerate(t[:k]):
        p = score(r, n); res.append(dict(rank=i + 1, uid=r['uid'], batch=r['batch'], score=round(p, 5), se=round(math.sqrt(p * (1 - p) / n), 5), tasks_run=r['n'], seats=len(r['seats']), status=r['statuses'], official_pass_rate_own_n=[round(x, 5) if x else x for x in r['official']]))
    pos = {r['batch']: i + 1 for i, r in enumerate(t)}
    return res, pos, len(t)
out['ranking'] = {}
for n in sorted(set([N, 512, 1024, 2048, 3072, 4000])):
    res, pos, cnt = tbl(elig, n)
    p385 = {}
    allpool = rank(elig + dq, n)
    for i, r in enumerate(allpool):
        if r['dq']: p385[r['batch']] = dict(rank_if_eligible=i + 1, score=round(score(r, n), 5))
    u223 = [(b, pos[b]) for b in pos if b.startswith('223-')]
    out['ranking'][n] = dict(cohort=cnt, top10=res, uid223=u223, uid223_score=[round(score(r, n), 5) for r in elig if r['uid'] == 223 and r['n'] >= n], dq_if_eligible=p385)
# paired diff top1 vs 223 at N and at 4000
def paired(a, b, n):
    dd = [a['per'][i] - b['per'][i] for i in range(n)]; m = sum(dd) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in dd) / (n - 1)); return round(m, 5), round(sd / math.sqrt(n), 5)
r223 = [r for r in elig if r['uid'] == 223]
for n in (N, 4000):
    t = rank(elig, n)
    if t and r223 and r223[0]['n'] >= n: out['ranking'][n]['top1_minus_223_paired'] = paired(t[0], r223[0], n)
json.dump(out, open('/home/operator/sn120-liquid/epoch/opening_crown_ranking.json', 'w'), indent=1)

print('EXCL', collections.Counter(x[2].split(' (')[0].split(':')[0] for x in excl))
print([x for x in excl if not x[2].startswith('outside')])

# ---- weighted (official judge draw weights) ----
import os, glob
sys.path.insert(0, '/home/operator/sn120-liquid/current-code/v2')
from sn120_v2.irt import draw_from_snapshot
from sn120_v2.liquid.runner import digest
LIQ = '/home/operator/sn120-liquid'
W = None
for r in incl:
    try:
        job = json.load(open(f"{LIQ}/seats/{r['seat']}/job.json")); seat = json.load(open(f"{LIQ}/seats/{r['seat']}/seat.json"))
        snap = json.load(open(f"{LIQ}/irt/{seat['irt_snapshot_id']}.json"))
        dr = draw_from_snapshot(snap, job['round_seed'], 4000)
        if digest(dr.to_dict()) == DIGEST: W = list(dr.weights); break
    except Exception as ex: continue
print('weights', len(W), round(min(W),4), round(max(W),4))
def wscore(r, n): return sum(W[i] * r['per'][i] for i in range(n)) / sum(W[:n])
# check vs official pass_rate at own n
chk = []
for r in rows[:6]:
    chk.append((r['batch'], r['n'], round(wscore(r, r['n']), 5), r['official']))
print('CHECK', chk)
DQS = set(DQ)
print('DQ 385 keys', [k for k in DQS if k.startswith('385')])
def wrank(pool, n): return sorted([r for r in pool if r['n'] >= n], key=lambda r: (-wscore(r, n), r['started']))
summ = {}
for n in sorted(set([N, 512, 1024, 2048, 3072, 4000])):
    t = wrank(elig, n); tu = rank(elig, n)
    summ[n] = dict(cohort=len(t), w_top=[(i+1, r['uid'], r['batch'][-8:], round(wscore(r, n), 5), round(score(r, n), 5), r['n']) for i, r in enumerate(t[:10])],
      w_pos223=[i+1 for i, r in enumerate(t) if r['uid'] == 223], u_pos223=[i+1 for i, r in enumerate(tu) if r['uid'] == 223],
      w_pos385=[(i+1, r['batch'][-8:]) for i, r in enumerate(t) if r['uid'] == 385], u_top3=[(r['uid'], round(score(r, n), 5)) for r in tu[:3]])
    if t[0]['uid'] != 223 and any(r['uid'] == 223 for r in t):
        a = t[0]; b = [r for r in t if r['uid'] == 223][0]
        dd = [W[i] * (a['per'][i] - b['per'][i]) for i in range(n)]; sw = sum(W[:n]); m = sum(dd) / sw
        summ[n]['w_top1_minus_223'] = round(m, 5)
for n, v in summ.items(): print('N', n, json.dumps(v))
out['weighted'] = {str(k): v for k, v in summ.items()}
json.dump(out, open('/home/operator/sn120-liquid/epoch/opening_crown_ranking.json', 'w'), indent=1)
