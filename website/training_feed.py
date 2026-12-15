"""Small read-only homepage feeds. Keep the two source clocks independent."""
from terminal_data import get,A
from functools import wraps
import html,json,math,re,subprocess,threading,time

def cached(fn):
    lock=threading.Lock()
    result=None
    expires=0
    @wraps(fn)
    def read():
        nonlocal result,expires
        with lock:
            if time.monotonic()>=expires:
                result=fn()
                expires=time.monotonic()+55
            return result
    return read

@cached
def training():
    page=subprocess.check_output(['curl','-fsSL','--max-time','12',A]).decode()
    raw=re.search(r"""data-hero=['"]([^'"]+)""",page)
    hero=json.loads(html.unescape(raw[1]))
    result={k:hero[k] for k in ('x1','s','k','g','r','n')}
    assert all(math.isfinite(result[k]) for k in ('x1','k','g','r','n'))
    assert result['s'][0][0]==0 and result['s'][-1][0]<=result['x1']
    assert all(math.isfinite(x) and math.isfinite(y) for x,y in result['s'])
    return result

def activity_data(evals,mining):
    end=evals['generated_at']
    def scores(r):
        fields=('n','n_scored','n_tasks','pass_rate','king_pass_rate','delta','se','epoch_rank',
                'checkpoints','live','sequential')
        return {k:r[k] for k in fields if k in r}
    rows=[[r['uid'],r['started_at'],r['finished_at'],r['status'],r['seat'],scores(r)]
          for r in evals['evals'] if r.get('started_at') and r.get('finished_at') and r['status']!='infra']
    rows.extend([r['uid'],r['started_at'],end,'running',r['seat'],scores(r)]
                for r in evals['in_flight'] if r.get('started_at'))
    return dict(asof=end,rows=rows,
                kings=sorted([k['applied_at'],k['uid']] for k in mining.get('kings',[])))

@cached
def activity():
    evals=get('evals')
    try:
        mining=get('mining')
    except (subprocess.SubprocessError,ValueError):
        mining={}
    return activity_data(evals,mining)
