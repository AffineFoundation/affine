"""Minimal async Cathedral broker client. Reads CONST_KEY/BROKER from env (source ~/.secrets/cathedral.env). Never logs the key."""
import os, time, asyncio, json, aiohttp
BROKER = os.environ.get('BROKER', 'https://live.cathedral.computer')
def _hdr(): return {'Authorization': 'Bearer ' + os.environ['CONST_KEY'], 'Content-Type': 'application/json'}

class Cath:
    def __init__(self, conc=256):
        self.s = aiohttp.ClientSession(headers=_hdr(), connector=aiohttp.TCPConnector(limit=conc * 2 + 32, ttl_dns_cache=300),
                                       timeout=aiohttp.ClientTimeout(total=900))
    async def close(self): await self.s.close()
    async def req(self, method, path, body=None, data=None, params=None, hdr=None):
        t0 = time.time()
        kw = {}
        if body is not None: kw['json'] = body
        if data is not None: kw['data'] = data
        async with self.s.request(method, BROKER + path, params=params, headers=hdr, **kw) as r:
            txt = await r.read()
            rt = time.time() - t0
            try: j = json.loads(txt) if txt else None
            except Exception: j = {'raw': txt[:300].decode('utf8', 'replace')}
            return r.status, j, rt
    async def create(self, **body):
        return await self.req('POST', '/v1/sandboxes', body)
    async def get(self, sid): return await self.req('GET', f'/v1/sandboxes/{sid}')
    async def wait_running(self, sid, timeout=900, poll=1.0):
        t0 = time.time(); last = None
        while time.time() - t0 < timeout:
            st, j, _ = await self.get(sid)
            if st == 200:
                last = j.get('state')
                if last == 'running': return time.time() - t0, j
                if last in ('failed', 'error', 'deleted', 'stopped'): raise RuntimeError(f'state {last}: {json.dumps(j)[:300]}')
            await asyncio.sleep(poll)
        raise TimeoutError(f'not running after {timeout}s (last={last})')
    async def exec(self, sid, cmd, timeout=90):
        return await self.req('POST', f'/v1/sandboxes/{sid}/exec', {'cmd': cmd, 'timeout_seconds': timeout})
    async def put_file(self, sid, path, data: bytes):
        return await self.req('PUT', f'/v1/sandboxes/{sid}/files', data=data, params={'path': path}, hdr={'Content-Type': 'application/octet-stream'})
    async def snapshot(self, sid): return await self.req('POST', f'/v1/sandboxes/{sid}/snapshot', {})
    async def delete(self, sid): return await self.req('DELETE', f'/v1/sandboxes/{sid}')
    async def delete_label(self, label): return await self.req('DELETE', '/v1/sandboxes', params={'label': label})
    async def list_label(self, label): return await self.req('GET', '/v1/sandboxes', params={'label': label})
    async def del_snapshot(self, snap): return await self.req('DELETE', f'/v1/snapshots/{snap}')
