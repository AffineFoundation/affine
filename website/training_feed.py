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
    def row(r,live=False):
        seq=r.get('sequential') or {}
        points=[[v['n'],v['ln_lambda'],v.get('ln_fut')] for v in seq.get('trajectory',[]) if v.get('ln_lambda') is not None]
        return [r['uid'],r['started_at'],end if live else r['finished_at'],
                'running' if live else r['status'],r['seat'],seq.get('L'),points,seq.get('K')]
    rows=[row(r) for r in evals['evals'] if r.get('started_at') and r.get('finished_at') and r['status']!='infra']
    rows.extend(row(r,True) for r in evals['in_flight'] if r.get('started_at'))
    return dict(asof=end,rows=rows,threshold=evals['rules']['sequential_params']['L'],
                dropK=evals['rules']['sequential_params']['K'],
                kings=sorted([k['applied_at'],k['uid']] for k in mining['kings']))

@cached
def activity():
    return activity_data(get('evals'),get('mining'))
