"""Pilot SWE grader on Cathedral sealed rooms (deny_all). Mirrors Prime's scaleswe / swerebench_v2 scoring.
One grading job = fresh room -> setup -> apply patch -> restore tests -> run F2P+P2P -> parse -> delete. Infra errors retry on a FRESH room (max 3 attempts).
Never logs the broker key (cath.py reads CONST_KEY from env only)."""
import os, shlex, asyncio, json, random, re, time, secrets, aiohttp
from .cath import Cath, BROKER
from . import log_parsers

ENVP = ('export PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/opt/conda/envs/testbed/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; '
        'export PAGER=cat PIP_PROGRESS_BAR=off TQDM_DISABLE=1 CI=1; ')
RESTORE = r"""
git checkout "$base" -- tests/ test/ Test/ Tests/ 2>/dev/null || true
git ls-tree -r --name-only "$base" 2>/dev/null | while IFS= read -r path; do
  case "$path" in
    test_*.py|*/test_*.py|*_test.py|*/*_test.py|conftest.py|*/conftest.py)
      git checkout "$base" -- "$path" 2>/dev/null || true ;;
  esac
done
git ls-files --cached --others --exclude-standard 2>/dev/null | while IFS= read -r path; do
  case "$path" in
    tests/*|test/*|Test/*|Tests/*|test_*.py|*/test_*.py|*_test.py|*/*_test.py|conftest.py|*/conftest.py)
      if ! git cat-file -e "$base:$path" 2>/dev/null; then
        rm -f -- "$path"; git rm -q --cached -- "$path" 2>/dev/null || true
      fi ;;
  esac
done
"""
REVERT_TEST_FILES = r"""
set -euo pipefail
git apply --numstat "$patch" | cut -f3- | while IFS= read -r path; do
  path=${path#\"}; path=${path%\"}
  if git cat-file -e "$base:$path" 2>/dev/null; then git checkout "$base" -- "$path"; else rm -f -- "$path"; fi
done
"""
SCALE_APPLY = ('for c in "git apply --verbose {p}" "git apply --verbose --ignore-space-change --ignore-whitespace {p}" '
               '"patch --batch --fuzz=5 -p1 -i {p}" "git apply --verbose --reject --ignore-whitespace {p}"; do sh -c "$c" >/dev/null 2>&1 && exit 0; done; exit 17')
REB_APPLY = ('for c in "git apply -v --3way --recount --ignore-space-change --whitespace=nowarn {p}" "patch --fuzz=5 -p1 -i {p}"; do sh -c "$c" >/dev/null 2>&1 && exit 0; done; exit 17')

GREPP = os.environ.get('SCORE_GREP', 'FAILED|ERROR|score|not found|passed|failed')
class Infra(Exception): pass

class Rooms(Cath):
    """Cath with a hard per-request timeout (the old client had only 900 s)."""
    async def r(self, method, path, to, body=None, data=None, params=None, hdr=None):
        t0 = time.time(); kw = {}
        if body is not None: kw['json'] = body
        if data is not None: kw['data'] = data
        try:
            async with self.s.request(method, BROKER + path, params=params, headers=hdr, timeout=aiohttp.ClientTimeout(total=to), **kw) as resp:
                txt = await resp.read()
                try: j = json.loads(txt) if txt else None
                except Exception: j = {'raw': txt[:300].decode('utf8', 'replace')}
                return resp.status, j, time.time() - t0
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as e:
            raise Infra(f'{method} {path.split("/")[-1][:12]} {type(e).__name__}')

async def grade_once(c, t, patch, label, tm):
    """Returns dict(reward, reason, ...). Raises Infra on anything that is not a deterministic test outcome."""
    nonce = secrets.token_hex(6)
    t0 = time.time()
    st, j, rt = await c.r('POST', '/v1/sandboxes', 300, body=dict(image=t['image'], sealed=True, hotels=['nc-sealed'], vcpus=2, memory_mib=4096,
                          network={'mode': 'deny_all'}, ttl_seconds=2400, labels={'job': label}))
    if st != 202: raise Infra(f'create {st} {str(j)[:120]}')
    sid = j['id']; tm['create_api'] = rt
    try:
        # wait for running (cold image pulls take 30-150 s)
        w0 = time.time()
        while True:
            if time.time() - w0 > 420: raise Infra('not_running_420s')
            st, j, _ = await c.r('GET', f'/v1/sandboxes/{sid}', 20)
            if st == 200:
                s = j.get('state')
                if s == 'running': break
                if s in ('failed', 'error', 'deleted', 'stopped'): raise Infra(f'state_{s} {json.dumps(j)[:160]}')
            elif st in (404,): raise Infra('room_404_while_starting')
            await asyncio.sleep(0.5 if time.time() - w0 < 10 else 1.5)
        tm['to_running'] = time.time() - t0
        async def put(path, data):
            st, j, _ = await c.r('PUT', f'/v1/sandboxes/{sid}/files', 60, data=data, params={'path': path}, hdr={'Content-Type': 'application/octet-stream'})
            if st != 200 and st != 201 and st != 204: raise Infra(f'put {st} {str(j)[:100]}')
        async def ex(script, timeout):
            st, j, rt = await c.r('POST', f'/v1/sandboxes/{sid}/exec', timeout + 40, body={'cmd': ['bash', '-lc', script], 'timeout_seconds': timeout + 20})
            if st != 200: raise Infra(f'exec {st} {str(j)[:100]}')
            return j
        wd = t['workdir']
        if t['src'] == 'scale':
            ids = json.dumps(t['f2p'] + t['p2p']).encode()
            src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scale_score.py')).read().replace('<score>', f'<score-{nonce}>').replace('</score>', f'</score-{nonce}>')
            await put('/work/scorer.py', src.encode()); await put('/work/ids.json', ids)
            if patch.strip(): await put('/work/model.patch', patch.encode())
            if t['f2p_patch'].strip(): await put('/work/f2p.patch', t['f2p_patch'].encode())
            if t['f2p_script']: await put('/work/f2p_script.py', t['f2p_script'].encode())
            s0 = time.time()
            r1 = await ex(ENVP + f'cd {wd} && sh -c {shlex.quote(t["pre"])} >/work/pre.log 2>&1 || {{ echo SETUP_FAILED; tail -c 300 /work/pre.log; exit 3; }}; ' +
                          ('echo OK' if not patch.strip() else f'( {SCALE_APPLY.format(p="/work/model.patch")} ) && echo APPLIED || echo APPLY_FAILED'), 300)
            tm['setup_s'] = time.time() - s0
            if 'SETUP_FAILED' in (r1.get('stdout') or ''): raise Infra('setup_failed ' + (r1.get('stdout') or '')[-200:])
            if 'APPLY_FAILED' in (r1.get('stdout') or ''): return dict(reward=0.0, reason='apply_failed')
            s1 = time.time()
            script = (ENVP + f'cd {wd} && base={t["base"]} sh -c {shlex.quote(RESTORE)} ; ' +
                      ('( ' + SCALE_APPLY.format(p='/work/f2p.patch') + ' ) >/dev/null 2>&1; ' if t['f2p_patch'].strip() else '') +
                      ('cp /work/f2p_script.py test_fail_to_pass.py; ' if t['f2p_script'] else '') +
                      f'python /work/scorer.py /work/ids.json 2>&1 | grep -aE "{GREPP}" | tail -c 4000')
            r2 = await ex(script, 600)
            tm['test_s'] = time.time() - s1; tm['test_srv_s'] = (r2.get('duration_ms') or 0) / 1000
            m = re.findall(rf'<score-{nonce}>([0-9.]+)</score-{nonce}>', r2.get('stdout') or '')
            if r2.get('exit_code') == 124: return dict(reward=0.0, reason='test_timeout')
            return dict(reward=float(m[-1]) if m else 0.0, reason='ok' if m else 'no_score', tail=(r2.get('stdout') or '')[-160:] if not m else '')
        else:  # rebv2
            ic = t['install_config']; cmd = ic['test_cmd']; cmds = [cmd] if isinstance(cmd, str) else [x for x in cmd if x.strip()]
            eval_sh = '\n'.join(['#!/bin/bash', 'set -uo pipefail', '', 'echo "SWEREBENCH_V2_TEST_OUTPUT_START"', 'FAIL=0'] + [f'{c} || FAIL=1' for c in cmds] +
                                ['echo "SWEREBENCH_V2_TEST_OUTPUT_END"', '', 'exit "$FAIL"', '']).encode()
            await put('/work/eval.sh', eval_sh); await put('/work/test_patch.patch', t['test_patch'].encode())
            if patch.strip(): await put('/work/model.patch', patch.encode())
            s0 = time.time()
            r1 = await ex(ENVP + f'cd {wd} && ' + ('' if not patch.strip() else f'( {REB_APPLY.format(p="/work/model.patch")} ) || {{ echo APPLY_FAILED; exit 0; }}; ') +
                          f'patch=/work/test_patch.patch base={t["base"]} bash -c {shlex.quote(REVERT_TEST_FILES)} || {{ echo RESTORE_FAILED; exit 0; }}; ' +
                          f'( {REB_APPLY.format(p="/work/test_patch.patch")} ) || {{ echo TESTPATCH_FAILED; exit 0; }}; echo READY', 300)
            tm['setup_s'] = time.time() - s0
            o = r1.get('stdout') or ''
            if 'APPLY_FAILED' in o: return dict(reward=0.0, reason='apply_failed')
            if 'RESTORE_FAILED' in o or 'TESTPATCH_FAILED' in o: return dict(reward=0.0, reason='test_patch_failed')
            s1 = time.time()
            r2 = await ex(ENVP + f'cd {wd} && chmod +x /work/eval.sh && bash /work/eval.sh > /work/test_output.txt 2>&1; echo EXIT=$?; tail -c 2500000 /work/test_output.txt', 600)
            tm['test_s'] = time.time() - s1; tm['test_srv_s'] = (r2.get('duration_ms') or 0) / 1000
            out = r2.get('stdout') or ''
            m = re.search(r'EXIT=(\d+)\n', out); code = int(m.group(1)) if m else -1
            region = out.split('SWEREBENCH_V2_TEST_OUTPUT_START', 1)[-1].rsplit('SWEREBENCH_V2_TEST_OUTPUT_END', 1)[0]
            parser = log_parsers.NAME_TO_PARSER.get(ic.get('log_parser')) or getattr(log_parsers, str(ic.get('log_parser')), None)
            if parser is None: return dict(reward=0.0, reason='no_parser')
            try: sm = parser(region) or {}
            except Exception: sm = {}
            if not sm: return dict(reward=0.0, reason='empty_parse')
            def nn(x):
                for p in (re.compile(r'\s*\[\s*[\d.]+\s*(?:ms|s)\s*\]\s*$'),): x = p.sub('', x)
                return x.strip()
            norm = {nn(k): v for k, v in sm.items()}
            exp = [nn(x) for x in t['f2p'] + t['p2p']]
            return dict(reward=1.0 if exp and all(norm.get(x) == log_parsers.TestStatus.PASSED.value for x in exp) else 0.0, reason='ok')
    finally:
        try: await asyncio.shield(c.r('DELETE', f'/v1/sandboxes/{sid}', 30))
        except BaseException: pass

async def grade(c, t, patch, label, max_attempts=3):
    """Full job with retries on a fresh room. Outcome P/F/E."""
    rec = dict(task=t['id'], src=t['src'], attempts=[], t_start=time.time())
    for a in range(1, max_attempts + 1):
        tm = {}; t0 = time.time()
        try:
            r = await grade_once(c, t, patch, label, tm)
            rec['attempts'].append(dict(n=a, ok=True, wall=time.time() - t0, **tm, reason=r['reason'])); rec.update(r); rec['outcome'] = 'P' if r['reward'] == 1.0 else 'F'
            rec['wall'] = time.time() - rec['t_start']; rec.update({k: v for k, v in tm.items()}); rec['n_attempts'] = a
            return rec
        except Infra as e:
            rec['attempts'].append(dict(n=a, ok=False, wall=time.time() - t0, err=str(e)[:200], **tm))
            await asyncio.sleep(random.uniform(1, 3) * a)
    rec.update(outcome='E', reward=0.0, reason='infra_exhausted', wall=time.time() - rec['t_start'], n_attempts=max_attempts)
    return rec
