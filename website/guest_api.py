"""Loopback guest gateway. AFFINE_INFERENCE_ORIGIN is the model server root, without /v1."""
import hashlib, json, os, secrets, threading, time
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError

MODEL='Affine-I-9B'
origin=os.getenv('AFFINE_INFERENCE_ORIGIN','').rstrip('/')
if origin:
    url=urlsplit(origin)
    if url.scheme!='https' and not (url.scheme=='http' and url.hostname in ('localhost','127.0.0.1','::1')):
        raise ValueError('Use HTTPS or a local model server')
    if url.path or url.query or url.fragment or url.username or not url.hostname:
        raise ValueError('Supply only the inference server origin')
lock=threading.Lock()
keys={}
def digest(token):
    return hashlib.sha256(token.encode()).digest()

def send(h,status,payload):
    body=json.dumps(payload).encode()
    h.send_response(status)
    h.send_header('Cache-Control','no-store')
    h.send_header('Content-Type','application/json')
    h.send_header('Content-Length',str(len(body)))
    h.end_headers()
    h.wfile.write(body)

def fail(h,status,message):
    send(h,status,{'error':{'message':message,'type':'guest_api_error'}})

def issue(h):
    if h.headers.get('Origin')!='http://'+h.headers['Host'] or h.headers.get('X-Affine-Guest')!='1':
        return fail(h,403,'Open the Affine website to request a key.')
    now=time.time()
    with lock:
        for k in list(keys):
            if keys[k]<=now:del keys[k]
        if len(keys)>=128:return fail(h,429,'Guest capacity reached.')
        key='af_guest_'+secrets.token_urlsafe(32)
        keys[digest(key)]=now+3600
    send(h,201,dict(key=key,expires=int(now+3600),configured=bool(origin),model=MODEL))

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def handle(h):
    if h.headers.get('Host') not in ('localhost:52820','127.0.0.1:52820'):
        return fail(h,403,'Invalid host')
    path=h.path
    if path=='/guest-key' and h.command=='POST':return issue(h)
    auth=h.headers.get('Authorization','')
    token=auth[7:] if auth.startswith('Bearer ') else h.headers.get('x-api-key','')
    with lock:valid=keys.get(digest(token),0)>time.time()
    if not valid:return fail(h,401,'Invalid or expired guest key.')
    if h.command=='GET' and path=='/v1/models':
        return send(h,200,{'object':'list','data':[{'id':MODEL,'object':'model','owned_by':'affine'}] if origin else []})
    if path not in ('/v1/chat/completions','/v1/messages','/v1/messages/count_tokens','/v1/responses'):
        return fail(h,404,'Unknown endpoint')
    if not origin:return fail(h,503,'The Affine model server is not connected.')
    try:
        size=int(h.headers.get('Content-Length','0'))
        if not 0<size<=1048576:return fail(h,413,'Expected up to 1 MiB of JSON.')
        data=json.loads(h.rfile.read(size))
        if not isinstance(data,dict) or data.get('model')!=MODEL:return fail(h,400,'Select '+MODEL)
    except (ValueError,UnicodeError):return fail(h,400,'Invalid request')
    headers={'Content-Type':'application/json'}
    secret=os.getenv('AFFINE_INFERENCE_TOKEN')
    if secret:headers['Authorization']='Bearer '+secret
    if path.startswith('/v1/messages'):
        headers['anthropic-version']=h.headers.get('anthropic-version','2023-06-01')
    req=Request(origin+path,json.dumps(data).encode(),headers)
    try:
        upstream=build_opener(NoRedirect).open(req,timeout=90)
    except HTTPError as exc:return fail(h,exc.code if exc.code>=400 else 502,'Model server rejected the request.')
    except (URLError,TimeoutError):return fail(h,502,'Model server unavailable.')
    with upstream:
        h.send_response(upstream.status)
        h.send_header('Content-Type','text/event-stream' if upstream.headers.get_content_type()=='text/event-stream' else 'application/json')
        h.send_header('Cache-Control','no-store')
        h.end_headers()
        while True:
            chunk=upstream.read1(16384)
            if not chunk:break
            h.wfile.write(chunk)
