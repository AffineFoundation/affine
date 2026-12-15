"""Build a portable snapshot. The optional local server refreshes it in memory."""
from pathlib import Path
import concurrent.futures as cf,datetime as dt,json,subprocess,time,math
ROOT=Path(__file__).resolve().parent
A='https://affine.io/'
T='https://afn-terminal-6fceac.netlify.app/api/'
urls=dict(evals='public/evals.json',mining='mining.json',index='public/evals/rollouts/index.json',benchmarks='public/benchmarks.json',pool='public/pool/summary.json',credits='public/fees/credits.json',registration='reg-cost-recent.json',prices='incentive-live.json',v1='v1-data.json',confirmation='public/confirmation-stats.json',llms='public/llms.txt',supply='miner-supply.json',site='site-data.json')
urls={k:A+v for k,v in urls.items()}|dict(live=T+'live',market=T+'market',market_history90=T+'market/history90')
urls['subnet']='https://api.taomarketcap.com/public/v1/subnets/120/'
def subnet_metrics(feed):
 """Translate TaoMarketCap snapshot values. Atomic balances use nine decimals."""
 if feed['netuid']!=120:raise ValueError('wrong subnet')
 s=feed['latest_snapshot']
 d=s['dtao']
 def units(v):return int(v)/1e9
 result=dict(block=s['block_number'],poolTao=units(s['subnet_tao']),poolAlpha=units(s['subnet_alpha_in']),
   tmcPrice=float(s['price']),movingPrice=float(s['subnet_moving_price']),priceRank=d['price_rank'],
   marketCapTao=d['marketCap'],marketCapRank=d['market_cap_rank'],fdvTao=units(d['fdv']),
   minersTaoPerDay=feed['miners_tao_per_day'],emissionPct=d['emission'],rootProp=d['root_prop'],
   dailyAlpha=units(d['daily_alpha_emission']),dailyBurnAlpha=units(d['daily_burn']),
   effectiveDailyAlpha=units(d['effective_daily_emission']),totalSupplyAlpha=units(d['total_supply']),
   stakedAlpha=units(d['total_staked_alpha']),supplyAlpha=units(d['supply']),protocolAlpha=units(d['protocol_alpha']),
   burnedAlpha=units(d['alpha_burned']),totalBurnAlpha=units(d['total_burn']),lockedAlpha=units(feed['total_locked_alpha']),
   nextHalvingDate=d['next_halving_date'],blocksUntilEpoch=feed['blocks_until_next_epoch'],nextDistribution=d['nextDistribution'],
   regsBurned24hTao=units(feed['neuron_regs_burned_24h']),recycledRegTao=units(s['rao_recycled_for_registration']),
   burnHalfLife=feed['burn_half_life'],mechanismSplit=feed['mechanism_emission_split'],flowTao=float(s['subnet_ema_tao_flow'])/1e9,
   volumeTao=d['volume'],tempo=s['tempo'],immunityBlocks=s['immunity_period'],marketSource='TaoMarketCap',
   currentBurn=units(s['burn']))
 for period in ['hour','day','week','month']:result['change'+period.title()]=d['price_diff_'+period]
 return result
def get(k):
 data=subprocess.check_output(['curl','-fsSL','--max-time','40','--retry','1',urls[k]])
 return data.decode() if k=='llms' else json.loads(data)
def stamp(t):return int(dt.datetime.fromisoformat(t.replace('Z','+00:00')).timestamp()) if isinstance(t,str) else t
def guide_rules(text):
 """Rules shown on the dashboard: sections 4-6 of the short miner guide (llms.txt), each as a ### chunk; no changelog."""
 i=text.find('\n## 4. ');j=text.find('\n## 7. ',i)
 if i<0 or j<0:return 'The miner guide is at https://affine.io/llms.txt.\n',''
 body=text[i+1:j].replace('\n### ','\n#### ')
 body=('\n'+body).replace('\n## ','\n### ').lstrip('\n')
 return 'The short rule summary is below; the full miner guide is at https://affine.io/llms.txt.\n\n'+body,'The rule changelog was retired with the short guide; https://affine.io/llms.txt is the current rule set.'
def build(source):
 e,m,b,p,c,r,idx=[source[k] for k in ('evals','mining','benchmarks','pool','credits','registration','index')]
 aux=source.get('live',{})
 assert e['netuid']==120 and e['schema']=='sn120-liquid-public-evals-1'
 market=aux.get('market',{}).copy()
 market['marketSource']='AFN Terminal'
 if source.get('subnet'):
  try:
   fresh=subnet_metrics(source['subnet'])
   if fresh['block']>=(market.get('block') or 0):market.update(fresh)
  except (KeyError,TypeError,ValueError):pass
 market.update(networkRegTao=r['network']['current']['tao'],regAt=r['sn120']['current']['as_of'])
 prices=source['prices']['incentive_prices']
 market.update(alphaAt=prices['alpha_tao_at'],taoUsdAt=prices['tao_usd_at'],alphaTao=prices['alpha_tao'],taoUsd=prices['tao_usd'],regTao=r['sn120']['current']['tao'],regPoints=[dict(t=t,c=c,h=h,l=l) for t,c,h,l in r['sn120']['points']])
 fee=dict(accounts=len(c['accounts']),netuid=c['netuid'],amount=float(c['fee_gamma']),flags=aux.get('fees',{}).get('flagCounts',[]),enforced=c['enforced'])
 for key in ['charged','balance','credited']:fee[key]=sum(float(i[key+'_gamma']) for i in c['accounts'].values())
 bench=[]
 for model in b['models']:
  if model['kind'] not in ['king','reference']:continue
  cells={cell['benchmark_id']:{k:cell[k] for k in ['score','se','n','samples','complete']} for cell in b['results'] if cell['model_id']==model['model_id'] and cell['score'] is not None and cell['benchmark_id'] in cols}
  if not cells:continue
  bench.append(dict(label=model['label'],ref=model['kind']=='reference',cells=cells,avg=sum(x['score'] for x in cells.values())/len(cols) if len(cells)==len(cols) else None))
 bench.sort(key=lambda row:(not row['ref'],row['label']),reverse=True)
 bench.sort(key=lambda row:not row['ref'])
 rows=e['evals']
 tags={v['seat']:v for v in aux.get('evals',[])}
 for row in rows:
  v=tags.get(row['seat'],{})
  row.update(at=stamp(row['finished_at']),start=stamp(row['started_at']),crown=v.get('crown'),note=v.get('crownNote'))
 weights=e['weights']['weights']
 kings=[]
 for uid,w in weights.items():
  hit=next((v for v in rows if v['uid']==int(uid) and v['status']=='win' and v['phase'] in ('confirm','sequential')),None)
  match=next((k for k in m['kings'] if k['uid']==int(uid)),None)
  kings.append(dict(uid=int(uid),share=w,seat=hit['seat'] if hit else None,at=match['applied_at'] if match else hit['at'] if hit else None))
 kings.sort(key=lambda x:x['at'] or 0,reverse=True)
 rules=source['llms']
 live,change=guide_rules(rules)
 params=m['params']
 return dict(asof=e['generated_at'],head=e['head'],rules=e['rules'],weights=e['weights'],kings=kings,lineage=m['kings'],rows=rows,running=e['in_flight'],waiting=e['waiting'],counts=e['counts'],bench=bench,cols=cols,benchAt=b['updated_at'],market=market,quotes=source.get('market',{}),long=source.get('market_history90',{}).get('candles',[]),neurons=aux.get('neurons',[]),fees=fee,pool={k:p[k] for k in ['active_size','reserve_size','active_sha','active']},roll=idx,params=params,hash=m['params_hash'],notes=live,changelog=change,legacy=source['confirmation']['total'],v1=source['v1']['kings'],archive=source['v1']['archived_at'],other=aux.get('rules',{}).get('alsoPublished',[]),sources=urls,auxAt=aux.get('fetchedAt'),updates={k:v.get('generated_at') for k,v in source.items() if isinstance(v,dict) and v.get('generated_at')})
cols=dict(hmmt_feb_2025='HMMT Feb 2025',hmmt_nov_2025='HMMT Nov 2025',hmmt_feb_2026='HMMT Feb 2026',brumo_2025='BRUMO 2025',cmimc_2025='CMIMC 2025',beyondaime='BeyondAIME',gpqa_diamond='GPQA Diamond',mmlu_pro='MMLU-Pro',ifeval='IFEval',ifbench='IFBench')
def fetch_feed(k):
 try:return get(k)
 except (subprocess.CalledProcessError,ValueError):
  if k in ('subnet','market_history90','live','market'):return {}
  raise
def refresh():
 with cf.ThreadPoolExecutor(5) as ex:
  return build(dict(zip(urls,ex.map(fetch_feed,urls))))
def encode(d):return json.dumps(d,separators=(',',':'),allow_nan=False)
if __name__=='__main__':
 data=refresh()
 out=ROOT/'terminal-data.js'
 out.with_suffix('.tmp').write_text('window.affineSnapshot='+encode(data)+';')
 out.with_suffix('.tmp').replace(out)
 print(data['asof'],len(data['rows']),len(data['bench']))
