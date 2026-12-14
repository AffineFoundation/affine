"""affine.io live feeds for the new website: /training /activity /data /trace (read-only, public data only).

Production port of the website/ preview server (serve_dashboard.py, training_feed.py, trace_store.py).
- Sources are the validator's own public files, read through the local dash (127.0.0.1:8787) -- the same bytes
  affine.io serves -- plus the two public third-party feeds terminal_data.py already used (AFN Terminal, TaoMarketCap).
- A background thread rebuilds every feed on a timer; requests only ever read pre-encoded (and pre-gzipped) bytes,
  so traffic never reaches the validator's data sources.
- Every response is scanned for IPv4 addresses and secret-looking strings before it is published (fail closed:
  the last good copy keeps serving).
- /trace reads only rollout files listed in public/evals/rollouts/index.json, verifies sha256, and returns only the
  fields declared in the index's public row_schema.
"""
import io
import gzip, hashlib, json, logging, math, os, re, sqlite3, threading, time, zlib, sys
from contextlib import closing
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import terminal_data as td  # copied verbatim from AffineFoundation/affine website/terminal_data.py

DASH = 'http://127.0.0.1:8787/'
WEB = Path(os.getenv('AFFINE_WEB', '/home/operator/subnet120/affine/website'))
CACHE = Path(os.getenv('FEEDS_CACHE', str(HERE / 'cache')))
PORT = int(os.getenv('FEEDS_PORT', '8793'))
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logging.Formatter.converter = time.gmtime
log = logging.getLogger('feeds')

# public URLs (what the site shows as sources) vs the local fetch URLs (same files, no round trip through Cloudflare)
PUBLIC_URLS = dict(td.urls)
td.urls = {k: (DASH + v[len(td.A):] if v.startswith(td.A) else v) for k, v in td.urls.items()}

IPV4 = re.compile(r'(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![\d.])')
SECRET = re.compile(r'(?:BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|xox[bp]-|AKIA[0-9A-Z]{16}|cpk_[A-Za-z0-9]{16,}|\.ts\.net|TAILNET_REDACTED|lium\.io/pods|ssh -p)', re.I)
IP_OK = {'0.0.0.0'}

def check_public(name, text, ips_too=True):
    ips = set() if not ips_too else {m for m in IPV4.findall(text) if m not in IP_OK}
    if ips: raise ValueError(f'{name}: refusing to publish, found IPv4-like strings {sorted(ips)[:5]}')
    s = SECRET.search(text)
    if s: raise ValueError(f'{name}: refusing to publish, secret-like pattern {s.group(0)[:12]!r}')

def utcnow(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def local(path):
    import urllib.request
    with urllib.request.urlopen(DASH + path, timeout=30) as r: return json.loads(r.read())

# ---------------------------------------------------------------- feeds
def build_data():
    data = td.refresh()
    data['sources'] = PUBLIC_URLS
    # third-party AFN Terminal fee flags: every evaluated batch is paid (Jacob, 2026-12-10); drop the stale 'unpaid' bucket
    data['fees']['flags'] = [f for f in data['fees'].get('flags') or [] if 'unpaid' not in str(f.get('flag', '')).lower()]
    data['servedAt'] = utcnow()
    return data

def build_training():
    """Homepage training series. Same numbers build.py baked into the old site's data-hero (king average on the
    finished public benchmarks shared by king, starting model and Qwen3.5-9B, stepped at each crowning)."""
    site, mining = local('site-data.json'), local('mining.json')
    rows = site['bench']['rows']
    def finished(r): return {k: c['score'] for k, c in (r.get('cells') or {}).items() if c.get('score') is not None and not c.get('partial')}
    king = next(r for r in rows if r['kind'] == 'king' and r.get('avg') is not None and not r.get('avg_partial'))
    gen = next(r for r in rows if r['kind'] == 'genesis'); ref = next(r for r in rows if r['kind'] == 'reference')
    fk, fg, fr = finished(king), finished(gen), finished(ref)
    ids = sorted(set(fk) & set(fg) & set(fr))
    if not ids: raise ValueError('no shared finished benchmarks')
    mean = lambda f: 100 * sum(f[i] for i in ids) / len(ids)
    hk, hg, hr = mean(fk), mean(fg), mean(fr)
    series = [(0, hg)] + sorted((int(r['round_id'][1:]), 100 * r['avg']) for r in rows
                                if r['kind'] == 'king' and r.get('avg') is not None and not r.get('avg_partial') and str(r.get('round_id', '')).startswith('r'))
    rounds_run = int(mining['last_round']['round_id'][1:])
    x1 = max(rounds_run, series[-1][0])
    out = dict(x1=x1, s=[[n, round(v, 3)] for n, v in series], k=round(hk, 3), r=round(hr, 3), g=round(hg, 3), n=len(ids), asof=utcnow())
    assert all(math.isfinite(out[k]) for k in ('x1', 'k', 'g', 'r', 'n'))
    assert out['s'][0][0] == 0 and out['s'][-1][0] <= out['x1']
    return out

def build_activity():
    evals, mining = local('public/evals.json'), local('mining.json')
    end = evals['generated_at']
    rows = [[r['uid'], r['started_at'], r['finished_at'], r['status']] for r in evals['evals']
            if r.get('started_at') and r.get('finished_at') and r['status'] != 'infra']
    rows.extend([r['uid'], r['started_at'], end, 'running'] for r in evals['in_flight'] if r.get('started_at'))
    return dict(asof=end, rows=rows, kings=sorted([k['applied_at'], k['uid']] for k in mining['kings']))

class Feed:
    def __init__(self, name, fn, every):
        self.name, self.fn, self.every = name, fn, every
        self.raw = self.gz = None; self.ok_at = 0.0; self.err = None; self.lock = threading.Lock(); self.value = None
    def refresh(self):
        try:
            value = self.fn()
            text = json.dumps(value, separators=(',', ':'), allow_nan=False)
            check_public(self.name, text)
            raw = text.encode(); gz = gzip.compress(raw, 6)
            with self.lock: self.raw, self.gz, self.value, self.ok_at, self.err = raw, gz, value, time.time(), None
            log.info('%s refreshed: %d bytes (%d gz)', self.name, len(raw), len(gz))
        except Exception as e:  # keep serving the last good copy
            self.err = repr(e)[:300]; log.warning('%s refresh failed: %s', self.name, self.err)

FEEDS = {f.name: f for f in (Feed('training', build_training, 30), Feed('activity', build_activity, 30), Feed('data', build_data, 60))}

def loop(feed):
    while True:
        t = time.monotonic(); feed.refresh()
        time.sleep(max(5, feed.every - (time.monotonic() - t)))

# ---------------------------------------------------------------- /trace (bounded, local, verified)
index_locks = {}; index_gate = threading.BoundedSemaphore(1); read_gate = threading.BoundedSemaphore(4)
MAX_BYTES = 400 * 1024 * 1024

def trace_index(file, fields):
    digest = file['sha256']
    if not re.fullmatch('[a-f0-9]{64}', digest): raise ValueError('invalid checksum')
    path = file['path']
    if not re.fullmatch(r'evals/rollouts/(seats|kings)/[A-Za-z0-9._-]+\.jsonl\.gz', path) or '..' in path: raise ValueError('bad path')
    if not isinstance(file.get('bytes'), int) or not isinstance(file.get('rows'), int) or not (0 < file['bytes'] <= MAX_BYTES): raise ValueError('rollout file not available')
    CACHE.mkdir(parents=True, exist_ok=True)
    db = CACHE / (digest + '.sqlite')
    with index_locks.setdefault(digest, threading.Lock()):
        if db.exists():
            db.touch(); return db
        src = WEB / 'public' / path
        # live rollout files (index entry live=true) are append-only gzip members that keep growing: verify and index the exact prefix the index entry describes
        live = bool(file.get('live')); size = src.stat().st_size; blob = None
        if (size < int(file['bytes'])) if live else (size != int(file['bytes'])): raise ValueError('size mismatch')
        h = hashlib.sha256()
        if live:
            with src.open('rb') as f: blob = f.read(int(file['bytes']))
            h.update(blob)
        else:
            with src.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
        if h.hexdigest() != digest: raise ValueError('checksum mismatch')
        temp = db.with_suffix('.part')
        for p in (temp, Path(str(temp) + '-journal')): p.unlink(missing_ok=True)
        try:
            with index_gate, closing(sqlite3.connect(temp)) as con, (gzip.GzipFile(fileobj=io.BytesIO(blob)) if blob is not None else gzip.open(src)) as f:
                con.execute('pragma journal_mode=off'); con.execute('pragma synchronous=off')
                con.execute('create table traces (pos integer, sample integer, anchor integer, body blob)')
                for _ in range(int(file['rows'])):
                    r = json.loads(f.readline(64 << 20))
                    pub = {k: r[k] for k in fields if k in r}
                    if 'anchor' in r: pub['anchor'] = bool(r['anchor'])
                    line = json.dumps(pub, separators=(',', ':'), allow_nan=False)
                    check_public('trace ' + path, line, ips_too=False)  # model math output is full of dotted numbers; files are already public
                    con.execute('insert into traces values(?,?,?,?)', (r['task_pos'], r.get('sample_index', 0), int(bool(r.get('anchor'))), zlib.compress(line.encode(), 1)))
                if f.read(1): raise ValueError('row count mismatch')
                con.execute('create index positions on traces(pos)'); con.commit()
            temp.replace(db)
        finally:
            for p in (temp, Path(str(temp) + '-journal')): p.unlink(missing_ok=True)
        for old in sorted(CACHE.glob('*.sqlite'), key=lambda p: p.stat().st_mtime, reverse=True)[8:]: old.unlink(missing_ok=True)
        return db

def trace(q):
    data = FEEDS['data'].value
    if not data: raise LookupError('warming up')
    roll = data['roll']
    path = q.get('path', [''])[0]
    file = next((f for f in roll['seats'] + roll['kings'] if f['path'] == path), None)
    if not file: raise KeyError('unknown rollout file')
    schema = roll.get('row_schema') or {}
    fields = sorted({k for v in schema.values() for k in v if isinstance(k, str)}) if isinstance(schema, dict) else [k for k in schema if isinstance(k, str)]
    if not fields: fields = ['seat','phase','uid','hotkey','head_version_id','role','model','sample_index','task_pos','task_id','prompt','gold_answer','completion','extracted_answer','outcome','reward','capped','output_tokens','finish_reason']
    pos = [int(x) for x in q.get('pos', [''])[0].split(',') if x]
    if len(pos) > 40: raise ValueError('too many positions')
    offset = max(0, min(10 ** 6, int(q.get('offset', ['0'])[0] or 0)))
    with read_gate:
        db = trace_index(file, fields)
        with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as con:
            clause = 'anchor=0' if q.get('anchors') != ['1'] else '1'
            if pos:
                if q.get('pair') == ['1']: clause += ' and sample=0'
                clause += ' and pos in (' + ','.join('?' for _ in pos) + ')'
            else: clause += ' and sample=0'
            rows = con.execute('select body from traces where ' + clause + ' order by rowid limit 40 offset ?', pos + [offset])
            return json.dumps([json.loads(zlib.decompress(r[0])) for r in rows], separators=(',', ':')).encode()

# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = 'affine-feeds'; sys_version = ''
    def log_message(self, fmt, *args): pass
    def send(self, status, body, cache='no-store', gz=None):
        use_gz = gz is not None and 'gzip' in (self.headers.get('Accept-Encoding') or '')
        payload = gz if use_gz else body
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', cache)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Access-Control-Allow-Origin', '*')
        if use_gz: self.send_header('Content-Encoding', 'gzip')
        self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        if self.command != 'HEAD': self.wfile.write(payload)
    def error(self, status, msg): self.send(status, json.dumps({'error': msg}).encode())
    def do_HEAD(self): self.do_GET()
    def do_GET(self):
        url = urlsplit(self.path); name = url.path.strip('/')
        try:
            if name == 'health':
                return self.send(200, json.dumps({k: dict(ok_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(f.ok_at)) if f.ok_at else None, error=f.err) for k, f in FEEDS.items()}).encode())
            if name in FEEDS:
                f = FEEDS[name]
                with f.lock: raw, gz = f.raw, f.gz
                if raw is None: return self.error(503, 'warming up')
                return self.send(200, raw, 'public, max-age=15, stale-while-revalidate=30', gz)
            if name == 'trace':
                return self.send(200, trace(parse_qs(url.query)), 'public, max-age=300')
            return self.error(404, 'not found')
        except (KeyError, ValueError) as e:
            return self.error(400, 'bad request')
        except LookupError: return self.error(503, 'warming up')
        except Exception as e:
            log.warning('%s failed: %r', name, e); return self.error(502, 'upstream unavailable')

class Server(ThreadingHTTPServer):
    daemon_threads = True; request_queue_size = 64

if __name__ == '__main__':
    for f in FEEDS.values(): threading.Thread(target=loop, args=(f,), daemon=True).start()
    log.info('listening on 127.0.0.1:%d', PORT)
    Server(('127.0.0.1', PORT), Handler).serve_forever()
