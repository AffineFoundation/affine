"""Local-only Affine preview with shared public feed cache and bounded trace reads."""
import guest_api
from trace_store import read
from training_feed import activity,training
import json, threading, time, re
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit,parse_qs
from terminal_data import ROOT,refresh,encode,A
from mimetypes import guess_type
snapshot=json.loads((ROOT/'terminal-data.js').read_text().removeprefix('window.affineSnapshot=')[:-1])
lock=threading.Lock()
last=0
slots=threading.BoundedSemaphore(3)
def data():
 global last,snapshot
 with lock:
  if time.monotonic()-last>=60 or not last:
   new=refresh()
   encoded=encode(new)
   snapshot=new
   last=time.monotonic()
   return encoded
  return encode(snapshot)
def traces(q):
 path=q['path'][0]
 roll=snapshot['roll']
 file=next((f for f in roll['seats']+roll['kings'] if f['path']==path),None)
 if not file or not path.startswith('evals/rollouts/') or '..' in path:raise ValueError()
 with slots:return encode(read(file,q))
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):guest_api.handle(self)
 def do_GET(self):
  if self.path=="/v1/models":return guest_api.handle(self)
  url=urlsplit(self.path)
  if self.headers.get('Host') not in ('localhost:52820','127.0.0.1:52820'):return self.send_error(403)
  name=url.path[1:] or 'index.html'
  content='application/json'
  try:
   if name=='data':body=data().encode()
   elif name=='training':body=encode(training()).encode()
   elif name=='activity':body=encode(activity()).encode()
   elif name=='trace':body=traces(parse_qs(url.query)).encode()
   elif re.fullmatch(r'page-demos/[a-z]+_(king|qwen|genesis)\.(mp4|jpg)',name) and (ROOT/name).resolve().parent==ROOT/'page-demos':
    body=(ROOT/name).read_bytes()
    content=guess_type(name)[0]
   elif '/' not in name and (name.endswith(('.html','.css','.js','.woff2','.mp4','.jpg')) or name=='llms.txt') and (ROOT/name).resolve().parent==ROOT:
    body=(ROOT/name).read_bytes()
    content=guess_type(name)[0] or 'application/octet-stream'
   else:return self.send_error(404)
  except FileNotFoundError:return self.send_error(404)
  except Exception as e:
   self.log_error('%r',e)
   return self.send_error(502)
  size=len(body)
  requested=self.headers.get('Range','')
  partial=content=='video/mp4' and re.fullmatch(r'bytes=(\d+)-(\d*)',requested)
  if partial:
   start=int(partial[1])
   end=min(int(partial[2] or size-1),size-1)
   if start>end:
    self.send_response(416)
    self.send_header('Content-Range',f'bytes */{size}')
    self.end_headers()
    return
   body=body[start:end+1]
  self.send_response(206 if partial else 200)
  if content=='video/mp4':self.send_header('Accept-Ranges','bytes')
  if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
  self.send_header('Content-type',content)
  self.send_header('Cache-Control','no-store')
  self.send_header('Content-Length',str(len(body)))
  self.end_headers()
  self.wfile.write(body)
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',52820),Handler).serve_forever()
