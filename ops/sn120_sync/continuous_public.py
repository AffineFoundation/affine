"""Project only public fields from the SN120 continuous coordinator."""
import json, sqlite3, time, datetime, os, re
from pathlib import Path
from sn120_v2.canonical import digest
from sn120_v2.publisher import Params
from sn120_v2.types import HeadManifest
from coordinator import write_json
from publish_live import SITE,BASE
ROOT=Path('live')

# AFF-297 (Dec 30 2026): the continuous coordinator is stopped; synchronous rounds
# (sync_state.db) decide which admitted submissions are still queued. The continuous
# ledger keeps finished sync submissions as 'waiting'/'running', so the public queue
# is filtered against the sync state. Read-only; never changes admission or the ledger.
SYNC_DB = Path('/home/const/sn120-liquid/sync/pulled/sync_state.db')
SYNC_FEED = SITE/'public/telemetry/sync-rounds.json'
def sync_queue_state():
    """Return (consumed_ids, current_round_ids) or None when the sync state is unavailable."""
    try:
        sdb = sqlite3.connect(f'file:{SYNC_DB}?mode=ro', uri=True, timeout=2)
        consumed = {r[0] for r in sdb.execute("select submission_id from submissions where status in ('evaluated','skipped')")}
        current = set()
        for rid, in sdb.execute("select round_id from rounds where status != 'completed'"):
            for (jd,) in sdb.execute("select job_dir from candidates where round_id=?", (rid,)):
                current.add(Path(jd.rstrip('/')).name)
        sdb.close()
        return consumed, current
    except Exception:
        return None
def sync_rules():
    """Live synchronous-round labels from the public sync feed, or None."""
    try:
        feed = read(SYNC_FEED)
        rules = feed.get('rules') or {}
        cur = feed.get('current_round') or {}
        return dict(design=rules.get('design', 'synchronous-rounds'),
                    weights_rule=rules.get('weights_rule'),
                    paired_tasks_per_round=rules.get('paired_tasks_per_round'),
                    candidates_per_round=rules.get('candidates_per_round'),
                    draw=(rules.get('draw') or {}).get('rule'),
                    current_round=cur.get('round_id'),
                    feed='https://affine.io/public/telemetry/sync-rounds.json')
    except Exception:
        return None

# Post-eval telemetry (Jacob approved c0prhd #3, Dec 27 2026).
# Only aggregate numbers from finished evals and structured failure reasons.
# Never publishes hotkeys, UIDs, batch hashes, batch contents or paths of failed submissions.
RECOVERED_REASONS = ROOT/'admission_reasons_recovered.json'
FLOP_CAP = 270_000_000_000_000_000
_PATHISH = re.compile(r'(/\S+)|(\b\d{1,3}(?:\.\d{1,3}){3}\b)|(:\d{2,5}\b)')

def _outcome_metrics(folder, challenger, king, n):
    """cap_rate from the stored outcome codes; kl_tok / avg_tokens only if the eval recorded them."""
    out = dict(cap_rate=challenger.count('C')/n, king_cap_rate=king.count('C')/n,
               n_cap=challenger.count('C'), king_n_cap=king.count('C'))
    recorded = {}
    try:
        recorded = read(folder/'result.json')
    except Exception:
        recorded = {}
    for key in ('kl_tok', 'avg_tokens', 'king_avg_tokens'):
        value = recorded.get(key) if isinstance(recorded, dict) else None
        out[key] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    out['kl_tok_measured'] = out['kl_tok'] is not None
    out['avg_tokens_measured'] = out['avg_tokens'] is not None
    return out

def _clean(text):
    text = _PATHISH.sub('[redacted]', str(text or '')).strip()
    return text[:200]

def failure_reason(category, detail, recovered=None):
    """Structured, content-free reason for one failed submission."""
    detail = detail or ''
    recovered = recovered or {}
    if category == 'admission':
        if 'duplicate content' in detail:
            return 'duplicate_content', 'admission: duplicate content (identical training content was already admitted, from any hotkey including resubmits)'
        if 'rejected by FLOP check' in detail or recovered.get('flop_ok') is False:
            flops = recovered.get('flops')
            extra = f': estimated {int(flops):,} FLOPs = {100.0*flops/FLOP_CAP:.2f}% of the cap' if isinstance(flops, (int, float)) else ''
            return 'flop_cap_exceeded', f'rejected by FLOP check: training cost over the {FLOP_CAP:,} FLOP cap (qwen4-35b-a3b-v1){extra}'
        if 'LoRA rank' in detail:
            return 'lora_rank_over_limit', 'LoRA rank over the serving limit (max_lora_rank)'
        rule, reason = recovered.get('admission_rule'), recovered.get('admission_reason')
        if not reason and 'admission.Invalid:' in detail:
            reason = detail.split('admission.Invalid:', 1)[1].strip()
        if reason:
            if rule is None:
                rule = 'output_tokens' if 'tokens; the cap is' in reason else 'hotkey' if 'hotkey' in reason else 'admission_rule'
            return f'admission_{rule}', _clean(reason)
        if detail.strip() in ('admission rule', ''):
            return 'admission_rule', 'rejected by an admission rule (exact rule was not recorded)'
        return 'admission_rule', _clean(detail)
    if category == 'infra':
        return 'infra', _clean(detail) or 'infrastructure error'
    if category == 'runtime':
        return 'runtime', 'validator runtime error (' + _clean(detail) + ')' if detail else 'validator runtime error'
    return 'unclassified', 'failure reason not classified'

def public_failures(db):
    try:
        recovered = read(RECOVERED_REASONS) if RECOVERED_REASONS.exists() else {}
    except Exception:
        recovered = {}
    known = {}
    if db.execute("select 1 from sqlite_master where type='table' and name='job_failures'").fetchone():
        known = {r[0]: (r[1], r[2], r[3]) for r in db.execute('select id, category, detail, at from job_failures')}
    rows = []
    for jid, block in db.execute("select id, block from jobs where status='failed' order by block, id"):
        cat, detail, at = known.get(jid, (None, None, None))
        if cat is None:
            cat = 'admission' if not (ROOT/'jobs'/jid).is_dir() else 'unclassified'
        code, reason = failure_reason(cat, detail, recovered.get(jid))
        item = dict(block=int(block) if block is not None else None, category=cat, reason_code=code, reason=reason)
        if at:
            item['failed_at'] = int(at)
        rows.append(item)
    counts = {}
    for item in rows:
        counts[item['reason_code']] = counts.get(item['reason_code'], 0) + 1
    return rows, dict(sorted(counts.items()))
TEMPLATE=Path('../code-onebox-20261222/epoch/refjob-onebox-4894835e.json')
def read(p): return json.loads(p.read_bytes())
def sync_notice(conf):
    if sync_rules() is None:
        return conf['text']
    if conf['state']=='open':
        return 'SN120 intake is OPEN from Finney block ' + str(conf['min_commit_block']) + ' inclusive.'
    return 'SN120 intake is PAUSED. Do not upload or pay a commitment burn.'
def publish(out):
    pub=out/'public'
    conf=read(SITE/'public/epoch-status.json')
    epoch=conf['epoch']
    assert epoch==8 and conf['min_commit_block']==read(ROOT/'start.json')['floor']
    enabled=conf['state']=='open'
    state='open' if enabled else 'paused'
    now=int(time.time())
    stamp=datetime.datetime.fromtimestamp(now,datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    db=sqlite3.connect('file:live/scores.db?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    db.execute('BEGIN')
    head=db.execute('select version from head').fetchone()[0]
    manifest=read(ROOT/'heads'/head)
    assert HeadManifest.from_dict(manifest).head.version_id==head
    counts=dict(db.execute('select status,count(*) from jobs group by status'))
    waiting=counts.get('waiting',0)+len(list((ROOT/'inbox').glob('*/READY')))
    active=sum(counts.get(k,0) for k in ['running','promoting','waiting_score'])
    _syncq = sync_queue_state()
    if _syncq is not None:
        _consumed, _current = _syncq
        waiting = len([1 for (i,) in db.execute("select id from jobs where status='waiting'") if i not in _consumed and i not in _current]) + len(list((ROOT/'inbox').glob('*/READY')))
        active = len(_current)
    promoting=counts.get('promoting',0)>0
    stage='promoting' if promoting else 'draining' if (ROOT/'STOP').exists() else 'running' if active else 'idle'
    results=[]
    for row in db.execute('select j.id,s.* from scores s join jobs j using(commitment) order by seq desc'):
        folder=ROOT/'jobs'/row['id']
        uid=int(read(folder/'receipt.json')['uid'])
        n=len(row['king'])
        results.append(dict(uid=uid,epoch_id=epoch,seq=row['seq'],head_version_id=row['parent'],
            n_tasks=n,n=n,pass_rate=row['challenger'].count('P')/n,king_pass_rate=row['king'].count('P')/n,
            delta=row['delta'],se=row['variance']**.5,crowned=bool(row['crowned']),status='finished',
            finished_at=int((folder/'result.json').stat().st_mtime),
            **_outcome_metrics(folder,row['challenger'],row['king'],n)))
    versions=[read(ROOT/'start.json')['genesis']]+[r[0] for r in db.execute('select candidate from scores where crowned=1 order by seq')]
    # Coarse aggregate failure categories only (counts, never per-UID).
    failed_by_reason=None
    try:
        if db.execute("select 1 from sqlite_master where type='table' and name='job_failures'").fetchone():
            failed_by_reason={'admission':0,'infra':0,'runtime':0,'unclassified':0}
            known=dict(db.execute("select f.id,f.category from job_failures f join jobs j using(id) where j.status='failed'"))
            for (jid,) in db.execute("select id from jobs where status='failed'"):
                cat=known.get(jid)
                if cat is None:
                    # Failures before job dirs were written never reached a GPU: FLOP/admission rejection.
                    cat='admission' if not (ROOT/'jobs'/jid).is_dir() else 'unclassified'
                failed_by_reason[cat if cat in failed_by_reason else 'unclassified']+=1
    except Exception:
        failed_by_reason=None
    # Public queue line: commitment block and position only (no UID, hotkey or batch data).
    try:
        syncq = sync_queue_state()
        wrows = list(db.execute("select id,block from jobs where status='waiting' order by block,id"))
        rrows = list(db.execute("select id,block from jobs where status in ('running','promoting','waiting_score')"))
        if syncq is not None:
            consumed, current = syncq
            # Waiting = admitted, not yet consumed by a sync round and not in the round now evaluating.
            wrows = [(i,b) for i,b in wrows if i not in consumed and i not in current]
            # In flight = submissions in the sync round that is open now.
            rrows = [(i,b) for i,b in db.execute("select id,block from jobs") if i in current]
        line=[dict(position=n+1,block=int(b)) for n,(i,b) in enumerate(wrows)]
        running_blocks=sorted(int(b) for i,b in rrows)
    except Exception:
        line,running_blocks=[],[]
    try:
        failures,failed_by_exact_reason=public_failures(db)
    except Exception:
        failures,failed_by_exact_reason=None,None
    db.close()
    telemetry=read(SITE/'public/telemetry/miner-series.json')
    pct=telemetry['minerShare'] if now-telemetry['updated']<180 else None
    live=dict(epoch_id=epoch,mode='synchronous-rounds' if sync_rules() else 'continuous',status=state,head8=head[:8],worker_state=stage)
    summary=dict(in_flight=active,waiting=waiting,finished=len(results),failed=counts.get('failed',0))
    if failed_by_reason is not None:
        summary['failed_by_reason']=failed_by_reason
    rules=dict(tasks=conf.get('task_counts',[50]),promotion='First strict win on the current head',scoring=conf['scoring'],top_k=conf['top_k'],expiry_completed_scores=conf['expiry_completed_scores'])
    _sr = sync_rules()
    if _sr is not None:
        # The continuous evaluation rules above are retired; live rules are the synchronous rounds.
        rules = dict(rules, legacy_continuous_scoring=rules['scoring'], scoring=_sr['weights_rule'] or rules['scoring'],
                     promotion='Highest paired delta > 0 vs the king is crowned each round',
                     tasks=[_sr['paired_tasks_per_round']] if _sr['paired_tasks_per_round'] else rules['tasks'],
                     sync=_sr)
    ev=dict(schema='sn120-continuous-evals-1',generated_at=stamp,netuid=120,epoch=live,
            head=dict(version_id=head),counts=summary,evals=results,waiting_count=waiting,
            rules=rules,live=summary,note='Unfinished and failed submissions are counts only.',
            archive='https://affine.io/public/evals/pre-continuous.json')
    if failures is not None:
        ev['failures']=failures
        ev['failed_by_exact_reason']=failed_by_exact_reason
        ev['failures_note']=('Failed submissions by commitment block with the exact admission or failure reason. '
                             'No hotkey, UID, batch hash or batch content is published.')
    ev['telemetry_fields']=dict(
        cap_rate='share of the challenger evaluation tasks graded C (hit the output token cap)',
        king_cap_rate='share of the king evaluation tasks graded C on the same draw',
        kl_tok='per-token KL of the trained candidate against the head; null when the continuous eval did not record it',
        avg_tokens='mean challenger output tokens per evaluation task; null when the continuous eval did not record it')
    source=read(TEMPLATE)['contract']
    # Public projection only: synchronous training enforces a 1,200 s limit.
    # The separate admission template remains unchanged.
    public_source_params=dict(source['params'])
    public_source_params['train_time_budget_s']=1200
    params=Params.from_public_dict(public_source_params)
    public=dict(netuid=120,mode='synchronous-rounds' if sync_rules() else 'continuous',epoch=epoch,epoch_id=epoch,status=state,updated_at=stamp,
        submissions_open=enabled,payments_open=None if pct is None else pct>0,miner_share_percent=pct,
        phase=stage.upper(),queue=dict(accepting_submissions=enabled,status=stage,count=waiting,length=waiting,line=line,next=(line[0] if line else None),running_blocks=running_blocks),
        service=dict(mode='synchronous-rounds' if sync_rules() else 'continuous',state=stage,updated_at=stamp,running_seats=active,waiting_seats=waiting,head=head[:8]),
        failed_submissions=failures if failures is not None else [],
        failed_by_exact_reason=failed_by_exact_reason if failed_by_exact_reason is not None else {},
        head=manifest,env='math',params=public_source_params,params_hash=params.params_hash,recipe_id=params.recipe_id,
        schema='sn120-v2-public-1',generated_at=now,counts=summary,notice=sync_notice(conf),evaluation=rules,
        irt_snapshot_id=source['irt_snapshot_id'])
    fields=('miner_settable','lora_contract','outcome_codes')
    contract={k:source['contract'][k] for k in fields}
    contract.update(params_hash=params.params_hash,recipe_id=params.recipe_id,
        guide='https://affine.io/llms.txt',upload=dict(manifest=BASE+'/manifest.json',lora_required=True),
        training=dict(flops_cap=conf['training_flops_cap'],rewards='miner supplied'),candidate_evaluation=rules)
    # Only committed versions count. Promotions are recorded in the score transaction.
    if versions[-1]!=head:
        raise ValueError('head lineage mismatch')
    public['heads']=[]
    for vid in versions:
        item=read(ROOT/'heads'/vid)
        public['heads'].append({k:item['head'][k] for k in ('version_id','round_id','applied_at','folded')})
        dst=pub/'heads'/(vid+'.json')
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            write_json(dst,item)
            dst.chmod(0o644)
    release=ROOT/'releases'/(head+'.json')
    bundle=read(release) if release.is_file() else None
    ready=bool(bundle and bundle['links']['head_version_id']==head and
               bundle['chain']['head_version_id']==head and bundle['links']['expires_at']>now+60)
    links=dict(head_version_id=head,status='publishing',generated_at=now,expires_at=0,base=None,master=None,loras=[])
    chain=dict(head_version_id=head,status='publishing')
    public['download_status']='ready' if ready else 'publishing'
    if ready:
        from sn120_v2.headchain import tail
        links=bundle['links']
        chain=bundle['chain']
        public['head_chain']=tail(chain)
        contract.update(public_url='https://affine.io',read_links='public/read_links.json')
    public.update(snapshot_digest=digest(public),contract=contract)
    version=manifest['head']
    head_now=dict(schema='sn120-head-now-v1',head=manifest,version_id=head,
                  **{k:version[k] for k in ('applied_at','parent_version_id','round_id','folded')})
    site=dict(generated_at=now,netuid=120,env='math',phase=stage.upper(),head=head,
              epoch=epoch,queue=public['queue'],history=results,heads=[version],
              train_settable=contract['miner_settable'],max_output_tokens=params.max_output_tokens)
    status=dict(schema_version='sn120-continuous-1',run='run2',epoch_id='e0008',
                phase=state,worker_state=stage,active_seats=active,queued_batches=waiting,
                completed_tasks=len(results),failed_evaluations=counts.get('failed',0),
                total_rollouts=sum(r['n']*2 for r in results),updated_at=stamp,
                note='Completed tasks count scored batches. Rollouts count only completed comparisons.')
    history=dict(schema_version='sn120-continuous-1',updated_at=stamp,
                 evaluations=results,king=read(SITE/'public/telemetry/king-accuracy.json')['points'])
    series_file=pub/'telemetry/live_series.json'
    series=read(series_file) if series_file.exists() else {}
    points=series.get('points',[]) if series.get('epoch_id')=='e0008' else []
    if not points or now-points[-1]['ts']>=60:
        points.append(dict(ts=now,running_seats=active,queued_batches=waiting))
    series=dict(epoch_id='e0008',schema_version='sn120-continuous-1',bucket_seconds=60,updated_at=stamp,points=points[-1440:])
    if ready:
        head_now['head_chain']=public['head_chain']
    for path,obj in [('public/head.json',manifest),('public/head_chain.json',chain),
                     ('public/read_links.json',links),('public/head_now.json',head_now),
                     ('site-data.json',site),('head.json',head_now),
                     ('public/telemetry/epoch_status.json',status),
                     ('public/telemetry/live_history.json',history),
                     ('public/telemetry/live_series.json',series),('mining.json',public),('public/mining.json',public),('public/evals.json',ev),
                     ('public/evals/live.json',dict(epoch=live,head=head,generated_at=stamp,live=summary))]:
        dest=out/path
        dest.parent.mkdir(exist_ok=True,parents=True)
        write_json(dest,obj)
        dest.chmod(0o644)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:publish(Path(sys.argv[1]))
    else:
        while True:
            publish(SITE)
            time.sleep(15)
