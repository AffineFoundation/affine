"""Index verified Affine rollout files locally. Completions stay compressed until requested."""
import gzip,hashlib,json,re,sqlite3,subprocess,threading,zlib
from contextlib import closing
from terminal_data import ROOT,A
cache=ROOT/'review'/'terminal'/'trace-cache'
locks={}
def index(file):
 digest=file['sha256']
 if not re.fullmatch('[a-f0-9]{64}',digest):raise ValueError('invalid checksum')
 cache.mkdir(exist_ok=True)
 db=cache/(digest+'.sqlite')
 with locks.setdefault(digest,threading.Lock()):
  if db.exists():
   db.touch()
   return db
  raw=db.with_suffix('.gz')
  temp=db.with_suffix('.part')
  try:
   subprocess.run(['curl','-fsS','--max-time','120','--max-filesize',str(file['bytes']),'-o',str(raw),A+'public/'+file['path']],check=True)
   with raw.open('rb') as src:
    h=hashlib.sha256()
    for chunk in iter(lambda:src.read(1048576),b''):h.update(chunk)
   if h.hexdigest()!=digest:raise ValueError('checksum mismatch')
   temp.unlink(missing_ok=True)
   with closing(sqlite3.connect(temp)) as con,gzip.open(raw) as f:
    con.execute('create table traces (pos integer, sample integer, anchor integer, body blob)')
    for _ in range(file['rows']):
     line=f.readline(2097152)
     r=json.loads(line)
     con.execute('insert into traces values(?,?,?,?)',(r['task_pos'],r.get('sample_index',0),int(bool(r.get('anchor'))),zlib.compress(line,1)))
    if f.read(1):raise ValueError('row count mismatch')
    con.execute('create index positions on traces(pos)')
    con.commit()
   temp.replace(db)
   for old in sorted(cache.glob('*.sqlite'),key=lambda p:p.stat().st_mtime,reverse=True)[8:]:
    old.unlink(missing_ok=True)
   return db
  finally:
   raw.unlink(missing_ok=True)
   temp.unlink(missing_ok=True)
def read(file,q):
 db=index(file)
 with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as con:
  pos=[int(x) for x in q.get('pos',[''])[0].split(',') if x]
  if len(pos)>40:raise ValueError()
  clause='anchor=0' if q.get('anchors')!=['1'] else '1'
  if pos:
   if q.get('pair')==['1']:clause+=' and sample=0'
   clause+=' and pos in ('+','.join('?' for i in pos)+')'
  else:clause+=' and sample=0'
  result=con.execute('select body from traces where '+clause+' order by rowid limit 40 offset ?',pos+[max(0,int(q.get('offset',[0])[0]))])
  return [json.loads(zlib.decompress(row[0])) for row in result]
