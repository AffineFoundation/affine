#!/usr/bin/env python3
"""(code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
bank_burst.py BN NEW_BASE_HASH [--kingbox-share F] [--cap N] [--dry-run] [--keep-engines] [--stop-only] [--no-workers] [--rescan S]
AV, stdlib only. Builds the king bank R/kingbank/BN/out.jsonl from R/kingbank/BN/requests.jsonl IN PARALLEL on the frozen eval fleet
plus the king box, instead of the king box alone (~2.7 h for 32,000 requests).

 1. workers: every endpoint in allowed_endpoints.txt with cache/NEW_BASE_HASH complete (final dir == complete) and NO live
    liquid runner process; per GPU: free (< 2 GiB used, port 810g free) or already running this script's vLLM on the same model.
    Refuses (exit 3) unless R/DISPATCH_FROZEN exists (env BANK_BURST_FROZEN_FILE overrides the path); --no-workers = king box only
    (no freeze needed). If the marker disappears mid-run, eval-node workers are dropped at once (their requests requeued) and
    their engines stopped; the king box continues.
 2. per worker GPU one vLLM with EXACTLY the king-box args (src/kingbox/serve-kingbox.sh): model = cache dir, served name null,
    127.0.0.1:8100+g, bfloat16, fp8 KV, max-model-len 69632, prefix caching, max-num-seqs 512, no image/video, gpu util 0.90,
    priority scheduling; VLLM_CACHE_ROOT=/root/liq/bankburst/vllm-cache; first GPU pre-warmed alone, then 20 s stagger.
    pids /root/liq/bankburst/pids/vllm-<g>.pid, logs /root/liq/bankburst/logs/. Never touches /root/liq/seats or runners.
 3. one asyncio coordinator: shared queue of not-yet-done (i,s); one ssh -N -L tunnel per worker GPU (<=cap channels per ssh
    connection, below sshd's 1024 fd soft limit) and per king-box engine; in-flight cap per engine --cap (320); king box cap =
    round(cap * --kingbox-share) (default 0.5 -> 160, it also serves the generator; 0 = do not use the king box).
    Engines join as soon as /health and /v1/models answer. 4 attempts per request like kb_sample.py (connection-level failures
    -- tunnel/engine down -- requeue without spending an attempt and trip a per-engine breaker). Rows are written in exactly
    kb_sample.py's format; resumable (pairs already in out.jsonl are skipped; a torn last line is truncated). progress.json every
    30 s. Tail: when the queue is empty and <= 2% of the total is left, each remaining in-flight request is duplicated ONCE to a
    second engine; the first answer wins (dedupe by (i,s) on write).
 4. when finished: stop the burst vLLMs (pid files; kill, wait, KILL), check GPU memory is freed, run /root/liq/reapgpu.sh all
    (only when no runner is live on the node), close tunnels, print a summary. --keep-engines skips the stop (golive heal loop),
    --stop-only only stops (idempotent, every allowed endpoint).
Exit: 0 complete, 2 usage, 3 refused / no engine, 4 incomplete, 5 another bank_burst holds the bank lock.
Prints/logs worker LABELS (n<NN>-<sha6 of host:port>, kingbox), never addresses, keys or request/response contents. UTC only.
"""
import argparse, asyncio, collections, fcntl, hashlib, json, math, os, re, resource, shlex, signal, socket, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("BANK_BURST_ROOT", "/home/operator/sn120-liquid"))
GEN_CONFIG = os.environ.get("BANK_BURST_GEN_CONFIG", "/home/operator/sn120-generator/config.json")
NODE_CACHE = "/root/liq/fleet/shared/cache"
NODE_ROOT = "/root/liq/bankburst"
NODE_VENV = "/root/liq/venv"
NGPU, BASE_PORT = 8, 8100
CHAT_PATH = "/v1/chat/completions"


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(*a):
    print(utc(), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------------------
# transport (injectable): minimal HTTP/1.1 client on asyncio streams, one connection per request (Connection: close)
# ----------------------------------------------------------------------------------------------------------------------------
class TransportError(Exception):
    """Connection-level failure: no HTTP response at all (tunnel down, engine not listening, reset before a status line)."""


class HttpTransport:
    async def request(self, host, port, method, path, body=None, timeout=60.0):
        return await asyncio.wait_for(self._request(host, port, method, path, body), timeout)

    async def _request(self, host, port, method, path, body):
        try:
            reader, writer = await asyncio.open_connection(host, port, limit=1 << 20)
        except OSError as e:
            raise TransportError("connect: %s" % type(e).__name__) from None
        try:
            head = "%s %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\nAccept: application/json\r\n" % (method, path, host, port)
            if body is not None:
                head += "Content-Type: application/json\r\nContent-Length: %d\r\n" % len(body)
            writer.write(head.encode("latin-1") + b"\r\n" + (body or b""))
            await writer.drain()
            line = await reader.readline()
            if not line:
                raise TransportError("empty response")
            parts = line.split(None, 2)
            if len(parts) < 2 or not parts[0].startswith(b"HTTP/"):
                raise TransportError("bad status line")
            status = int(parts[1])
            headers = {}
            while True:
                h = await reader.readline()
                if h in (b"\r\n", b"\n", b""):
                    break
                k, _, v = h.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()
            if "chunked" in headers.get("transfer-encoding", "").lower():
                data = bytearray()
                while True:
                    n = int((await reader.readline()).split(b";")[0].strip() or b"0", 16)
                    if n == 0:
                        while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                            pass
                        break
                    data += await reader.readexactly(n)
                    await reader.readexactly(2)
                return status, bytes(data)
            if "content-length" in headers:
                return status, await reader.readexactly(int(headers["content-length"]))
            return status, await reader.read()
        except (ConnectionError, asyncio.IncompleteReadError) as e:
            raise TransportError("io: %s" % type(e).__name__) from None
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


# ----------------------------------------------------------------------------------------------------------------------------
# coordinator
# ----------------------------------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, worker, gpu, host, port, cap):
        self.worker, self.gpu, self.host, self.port, self.cap = worker, gpu, host, port, cap
        self.name = "%s/g%d" % (worker, gpu)
        self.state, self.state_since = "booting", time.time()
        self.consec_fail = 0
        self.inflight = 0
        self.done = 0
        self.ready_ev = None  # asyncio.Event, created inside the loop


class Coordinator:
    def __init__(self, todo, total, already_done, out_f, transport, progress_path=None, *, max_attempts=4, dup_frac=0.02,
                 retry_sleep=5.0, req_timeout=7200.0, boot_timeout=1800.0, suspect_timeout=600.0, health_every=5.0, breaker=5,
                 progress_every=30.0, free_requeue_limit=20, served_name="null", log=say):
        self.reqs = collections.OrderedDict(((r["i"], r["s"]), r) for r in todo)
        self.queue = collections.deque(self.reqs)
        self.remaining = set(self.reqs)
        self.total, self.already = total, already_done
        self.out, self.transport, self.progress_path = out_f, transport, progress_path
        self.max_attempts, self.retry_sleep, self.req_timeout = max_attempts, retry_sleep, req_timeout
        self.boot_timeout, self.suspect_timeout, self.health_every, self.breaker = boot_timeout, suspect_timeout, health_every, breaker
        self.progress_every, self.free_requeue_limit, self.served_name, self.log = progress_every, free_requeue_limit, served_name, log
        self.dup_limit = max(1, math.floor(dup_frac * total)) if dup_frac > 0 else 0
        self.inflight = {}  # (i,s) -> {engine name: start ts}
        self.duped, self.dup_cands, self.straggler = set(), collections.deque(), False
        self.attempts, self.free_requeues = collections.Counter(), collections.Counter()
        self.engines, self.slot_tasks, self.health_tasks = {}, {}, {}
        self.written = 0; self.error_rows = 0; self.fail_events = 0; self.dup_sent = 0; self.dup_won = 0
        self.per_worker = collections.Counter()
        self.window = collections.deque()
        self.finished = False
        self.pending_additions = 0  # engines that may still be added (rescan); prevents an early "all dead" abort
        self._changed = None
        self.done_ev = None
        self.t0 = time.time()

    # -- small helpers ---------------------------------------------------------------------------------------------------
    def kick(self):
        ev, self._changed = self._changed, asyncio.Event()
        ev.set()

    async def wait_change(self, t):
        ev = self._changed
        try:
            await asyncio.wait_for(ev.wait(), t)
        except asyncio.TimeoutError:
            pass

    def _set_state(self, e, st):
        if e.state == st:
            return
        e.state, e.state_since = st, time.time()
        if st == "ready":
            e.consec_fail = 0
            e.ready_ev.set()
        elif st == "disabled":
            e.ready_ev.set()  # wake waiters so they exit
        else:
            e.ready_ev.clear()
        if st == "disabled":
            self._check_alive()

    def _check_alive(self):
        if self.finished or self.pending_additions > 0:
            return
        if self.remaining and not any(x.state != "disabled" for x in self.engines.values()):
            self.log("no live engine left: stopping with %d requests not done" % len(self.remaining))
            self._finish()

    def _finish(self):
        if not self.finished:
            self.finished = True
            self.done_ev.set()
            self.kick()

    # -- engines ---------------------------------------------------------------------------------------------------------
    def add_engine(self, e):
        e.ready_ev = asyncio.Event()
        self.engines[e.name] = e
        self.slot_tasks[e.name] = [asyncio.ensure_future(self._slot(e)) for _ in range(e.cap)]
        self.health_tasks[e.name] = asyncio.ensure_future(self._health(e))

    def disable_worker(self, worker, why):
        n = 0
        for e in self.engines.values():
            if e.worker == worker and e.state != "disabled":
                self._set_state(e, "disabled"); n += 1
                for t in self.slot_tasks.get(e.name, []):
                    t.cancel()
        if n:
            self.log("worker %s dropped (%s): %d engines disabled, in-flight requests requeued" % (worker, why, n))

    async def _check(self, e):
        try:
            st, _ = await self.transport.request(e.host, e.port, "GET", "/health", None, 10)
            if st != 200:
                return False
            st, data = await self.transport.request(e.host, e.port, "GET", "/v1/models", None, 10)
            return st == 200 and ('"%s"' % self.served_name).encode() in data
        except (TransportError, asyncio.TimeoutError, OSError, ValueError):
            return False

    async def _health(self, e):
        while not self.finished and e.state != "disabled":
            if e.state in ("booting", "suspect"):
                if await self._check(e):
                    self.log("engine %s %s" % (e.name, "ready" if e.state == "booting" else "recovered"))
                    self._set_state(e, "ready")
                else:
                    lim = self.boot_timeout if e.state == "booting" else self.suspect_timeout
                    if time.time() - e.state_since > lim:
                        self.log("engine %s disabled (%s for %ds)" % (e.name, e.state, lim))
                        self._set_state(e, "disabled")
                        return
            await asyncio.sleep(self.health_every)

    # -- work selection --------------------------------------------------------------------------------------------------
    def _maybe_straggler(self):
        if not self.straggler and self.dup_limit and not self.queue and 0 < len(self.remaining) <= self.dup_limit:
            self.straggler = True
            self.dup_cands = collections.deque(sorted((k for k in self.inflight if k in self.remaining),
                                                      key=lambda k: min(self.inflight[k].values())))
            self.log("tail: %d requests left (<= %d), duplicating stragglers to a second engine" % (len(self.remaining), self.dup_limit))
            self.kick()

    def take(self, e):
        while self.queue:
            k = self.queue.popleft()
            if k in self.remaining and not self.inflight.get(k):
                return k, False
        self._maybe_straggler()
        if self.straggler:
            for _ in range(len(self.dup_cands)):
                k = self.dup_cands.popleft()
                cur = self.inflight.get(k)
                if k not in self.remaining or k in self.duped or not cur or len(cur) != 1:
                    continue  # done, already duplicated, or no longer in flight (requeued -> it comes back via the queue)
                if e.name in cur:
                    self.dup_cands.append(k)  # running on this very engine; let another engine take it
                    continue
                self.duped.add(k)
                return k, True
        return None, False

    # -- writing ---------------------------------------------------------------------------------------------------------
    def _write(self, k, row, e):
        if k not in self.remaining:
            return False
        self.remaining.discard(k)
        self.out.write(json.dumps(row) + "\n")
        self.out.flush()
        self.written += 1
        now = time.time()
        self.window.append(now)
        if e is not None:
            e.done += 1; self.per_worker[e.worker] += 1
        if not self.remaining:
            self._finish()
        else:
            self._maybe_straggler()
        return True

    def _after_fail(self, k, counted):
        if k not in self.remaining:
            return
        if counted:
            self.attempts[k] += 1
        if self.inflight.get(k):
            return  # the other copy is still running
        if self.attempts[k] >= self.max_attempts:
            r = self.reqs[k]
            self.error_rows += 1
            self._write(k, {"i": r["i"], "s": r["s"], "t": r["t"], "error": True}, None)
            return
        if not self.finished:
            self.queue.appendleft(k)
            self.kick()

    def _release(self, k, e):
        e.inflight -= 1
        d = self.inflight.get(k)
        if d is not None:
            d.pop(e.name, None)
            if not d:
                del self.inflight[k]

    async def _one(self, e, k, dup):
        r = self.reqs[k]
        self.inflight.setdefault(k, {})[e.name] = time.time()
        e.inflight += 1
        if dup:
            self.dup_sent += 1
        try:
            st, data = await self.transport.request(e.host, e.port, "POST", CHAT_PATH, json.dumps(r["body"]).encode(), self.req_timeout)
            if st >= 400:
                raise RuntimeError("http %d" % st)
            j = json.loads(data)
            ch = j["choices"][0]; text = ch["message"]["content"]; reason = ch["finish_reason"]
            if not isinstance(text, str) or reason not in ("stop", "length"):
                raise RuntimeError("bad reply")
            tok = int((j.get("usage") or {}).get("completion_tokens") or 0)
        except asyncio.CancelledError:
            self._release(k, e)
            self._after_fail(k, counted=False)
            raise
        except TransportError:
            self._release(k, e)
            self.fail_events += 1
            e.consec_fail += 1
            if e.consec_fail >= self.breaker and e.state == "ready":
                self.log("engine %s suspect after %d consecutive failures" % (e.name, e.consec_fail))
                self._set_state(e, "suspect")
            self.free_requeues[k] += 1
            self._after_fail(k, counted=self.free_requeues[k] > self.free_requeue_limit)
            await asyncio.sleep(min(1.0, self.retry_sleep))
            return
        except Exception:
            self._release(k, e)
            self.fail_events += 1
            e.consec_fail += 1
            if e.consec_fail >= self.breaker and e.state == "ready":
                self.log("engine %s suspect after %d consecutive failures" % (e.name, e.consec_fail))
                self._set_state(e, "suspect")
            self._after_fail(k, counted=True)
            await asyncio.sleep(self.retry_sleep)
            return
        self._release(k, e)
        e.consec_fail = 0
        if self._write(k, {"i": r["i"], "s": r["s"], "t": r["t"], "text": text, "capped": reason == "length", "tokens": tok}, e) and dup:
            self.dup_won += 1

    async def _slot(self, e):
        while not self.finished:
            if e.state == "disabled":
                return
            if e.state != "ready":
                await e.ready_ev.wait()
                continue
            k, dup = self.take(e)
            if k is None:
                if not self.remaining:
                    return
                await self.wait_change(5.0)
                continue
            await self._one(e, k, dup)

    # -- progress ------------------------------------------------------------------------------------------------------
    def progress(self, final=False):
        now = time.time(); el = max(now - self.t0, 1e-6)
        while self.window and self.window[0] < now - 300:
            self.window.popleft()
        win = min(300.0, el)
        rpm = len(self.window) * 60.0 / win if win > 0 else 0.0
        left = len(self.remaining)
        workers = collections.defaultdict(lambda: {"done": 0, "ready": 0, "booting": 0, "suspect": 0, "disabled": 0, "inflight": 0})
        for e in self.engines.values():
            w = workers[e.worker]; w[e.state] += 1; w["inflight"] += e.inflight
        for w, n in self.per_worker.items():
            workers[w]["done"] = n
        p = {"utc": utc(), "done": self.already + self.written, "total": self.total, "left": left,
             "req_per_min": round(rpm, 1), "req_per_min_avg": round(self.written * 60.0 / el, 1),
             "eta_s": (round(left * 60.0 / rpm) if rpm > 0 else None), "elapsed_s": round(el),
             "error_rows": self.error_rows, "fail_events": self.fail_events, "inflight": sum(len(v) for v in self.inflight.values()),
             "queued": len(self.queue), "dup_sent": self.dup_sent, "dup_won": self.dup_won,
             "engines": dict(collections.Counter(e.state for e in self.engines.values())), "workers": dict(workers)}
        if final:
            p["finished"] = True; p["complete"] = not self.remaining
        if self.progress_path:
            tmp = str(self.progress_path) + ".tmp"
            with open(tmp, "w") as f:
                f.write(json.dumps(p))
            os.replace(tmp, self.progress_path)
        return p

    async def _progress_loop(self):
        while not self.finished:
            await asyncio.sleep(self.progress_every)
            p = self.progress()
            self.log("progress %d/%d %.0f req/min eta %ss inflight %d engines %s" % (p["done"], p["total"], p["req_per_min"],
                     p["eta_s"], p["inflight"], p["engines"]))

    async def run(self, engines=(), extra=()):
        """Run until every (i,s) has a row or no engine is left. extra: coroutine functions taking the coordinator."""
        self._changed = asyncio.Event(); self.done_ev = asyncio.Event(); self.t0 = time.time()
        for e in engines:
            self.add_engine(e)
        if not self.remaining:
            self._finish()
        elif not self.engines:
            self._check_alive()
        side = [asyncio.ensure_future(self._progress_loop())] + [asyncio.ensure_future(f(self)) for f in extra]
        try:
            await self.done_ev.wait()
        finally:
            self.finished = True
            allt = [t for ts in self.slot_tasks.values() for t in ts] + list(self.health_tasks.values()) + side
            for t in allt:
                t.cancel()
            await asyncio.gather(*allt, return_exceptions=True)
            self.progress(final=True)
        return not self.remaining


# ----------------------------------------------------------------------------------------------------------------------------
# bank files
# ----------------------------------------------------------------------------------------------------------------------------
def load_requests(d):
    return [json.loads(l) for l in open(d / "requests.jsonl") if l.strip()]


def load_done(outp, repair=True):
    """(i,s) pairs already in out.jsonl (any row, error rows included, like kb_sample.py). A torn LAST line (crash mid-write) is
    truncated so new rows never get glued to it (repair=False: report only); other unparsable lines are left as they are (ignored)."""
    done = set()
    if not outp.exists():
        return done
    raw = outp.read_bytes()
    if repair and raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        tail = raw[cut:]
        try:
            json.loads(tail); ok = True
        except Exception:
            ok = False
        with open(outp, "r+b") as f:
            if ok:
                f.seek(0, 2); f.write(b"\n")
            else:
                f.truncate(cut)
        raw = outp.read_bytes()
    for l in raw.decode("utf-8", "replace").splitlines():
        try:
            r = json.loads(l); done.add((r["i"], r["s"]))
        except Exception:
            pass
    return done


# ----------------------------------------------------------------------------------------------------------------------------
# fleet ops (ssh): probe, start, stop, tunnels
# ----------------------------------------------------------------------------------------------------------------------------
def node_ssh(host, port):
    return ["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "UserKnownHostsFile=%s/known_hosts_nodes" % ROOT,
            "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
            "root@%s" % host]


def kb_ssh():
    """King box ssh argv: env KB_SSH (command prefix ending in the destination), else sn120-generator/config.json."""
    if os.environ.get("KB_SSH"):
        argv = shlex.split(os.environ["KB_SSH"])
    else:
        c = json.load(open(GEN_CONFIG))["ssh"]
        argv = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
                "-o", "IdentitiesOnly=yes", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=15", "-i", c["key_path"],
                "-p", str(c["port"]), "%s@%s" % (c.get("user", "root"), c["host"])]
    if not argv or os.path.basename(argv[0]) != "ssh":
        raise SystemExit("KB_SSH must be an ssh command prefix (it is also used for port forwards)")
    return argv


def run_remote(argv, script, args=(), timeout=120):
    """Run a bash script on the remote side (stdin). Returns (rc, stdout). stderr is dropped (it can carry addresses)."""
    try:
        p = subprocess.run(argv + ["bash -s -- " + " ".join(shlex.quote(a) for a in args)], input=script, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, ""
    except OSError:
        return 127, ""


PROBE = r'''
NB=$1; C=/root/liq/fleet/shared/cache/$NB; ROOT=/root/liq/bankburst
B=0; [ -d "$C" ] && [ -f "$C/config.json" ] && B=1
echo "base $B"
echo "runners $(pgrep -fc '[s]n120_v2.liquid.runner' || true)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sed 's/^/gpu /'
for g in 0 1 2 3 4 5 6 7; do
  f=$ROOT/pids/vllm-$g.pid; st=none
  if [ -f "$f" ]; then
    read -r p < "$f" || true; st=stale
    if [[ $p =~ ^[0-9]+$ ]] && cl=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null) && grep -Fq -- "--port $((8100+g))" <<<"$cl" \
       && grep -Fq vllm.entrypoints.openai.api_server <<<"$cl"; then
      if grep -Fq -- "--model $C " <<<"$cl"; then st=same; else st=other; fi
    fi
  fi
  busy=0; (exec 3<>/dev/tcp/127.0.0.1/$((8100+g))) 2>/dev/null && busy=1
  echo "burst $g $st $busy"
done
echo "end"
'''

START = r'''
# bank_burst vLLM launcher (king-box args, serve-kingbox.sh): MODEL GPU...
set -u
ROOT=/root/liq/bankburst; VENV=/root/liq/venv; MODEL=$1; shift
mkdir -p "$ROOT/logs" "$ROOT/pids" "$ROOT/vllm-cache"
ulimit -n 65536 2>/dev/null || true
stop_g() { local g=$1 f p; f=$ROOT/pids/vllm-$g.pid; [ -f "$f" ] || return 0; read -r p < "$f" || true
  if [[ $p =~ ^[0-9]+$ ]] && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -Fq -- "--port $((8100+g))"; then
    kill "$p" 2>/dev/null; for _ in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done; kill -KILL "$p" 2>/dev/null; fi
  rm -f "$f"; }
first=1
for g in "$@"; do
  stop_g "$g"
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$ROOT/vllm-cache setsid nohup "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name null --host 127.0.0.1 --port $((8100+g)) \
    --dtype bfloat16 --kv-cache-dtype fp8 --max-model-len 69632 --enable-prefix-caching \
    --max-num-seqs 512 --limit-mm-per-prompt '{"image":0,"video":0}' --gpu-memory-utilization 0.90 \
    --scheduling-policy priority > "$ROOT/logs/vllm-$g.log" 2>&1 < /dev/null &
  echo $! > "$ROOT/pids/vllm-$g.pid"
  if [ $first = 1 ]; then for _ in $(seq 180); do curl -sf -m 5 http://127.0.0.1:$((8100+g))/health >/dev/null && break; sleep 5; done; first=0; fi  # pre-warm alone (compile-cache race)
  sleep 20  # stagger: concurrent torch.compile on a shared cache raced (InductorError) on the king box
done
echo "$(date -u +%FT%TZ) started gpus $*"
'''

LAUNCH = r'''
ROOT=/root/liq/bankburst; mkdir -p "$ROOT/logs" "$ROOT/pids"
pkill -f "[b]ash $ROOT/start.sh" 2>/dev/null
cat > "$ROOT/start.sh" <<'EOS'
%s
EOS
setsid nohup bash "$ROOT/start.sh" "$@" >> "$ROOT/logs/start.log" 2>&1 < /dev/null &
echo launched
'''

STOP = r'''
ROOT=/root/liq/bankburst; had=""
pkill -f "[b]ash $ROOT/start.sh" 2>/dev/null
for g in 0 1 2 3 4 5 6 7; do f=$ROOT/pids/vllm-$g.pid; [ -f "$f" ] || continue; read -r p < "$f" || true
  if [[ $p =~ ^[0-9]+$ ]] && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -Fq -- "--port $((8100+g))" \
     && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -Fq vllm.entrypoints.openai.api_server; then kill "$p" 2>/dev/null; had="$had $g"; fi; done
for g in 0 1 2 3 4 5 6 7; do f=$ROOT/pids/vllm-$g.pid; [ -f "$f" ] || continue; read -r p < "$f" || true
  if [[ $p =~ ^[0-9]+$ ]] && [[ " $had " == *" $g "* ]]; then for _ in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done; kill -KILL "$p" 2>/dev/null; fi
  rm -f "$f"; done
if [ -z "$had" ]; then echo "stopped none"; exit 0; fi
left=""
for _ in $(seq 24); do left=""
  while IFS=, read -r i m; do i=${i// /}; m=${m// /}; [[ " $had " == *" $i "* ]] && [ "${m:-0}" -ge 2048 ] && left="$left $i:${m}MiB"; done \
    < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)
  [ -z "$left" ] && break; sleep 5; done
echo "stopped gpus$had; ${left:+NOT FREED$left}${left:-memory freed}"
runners=$(pgrep -fc '[s]n120_v2.liquid.runner' || true)
if [ "${runners:-0}" = 0 ] && [ -x /root/liq/reapgpu.sh ]; then /root/liq/reapgpu.sh all > /dev/null 2>&1; echo "reapgpu all rc=$?"
else echo "reapgpu skipped (runners=${runners:-?})"; fi
'''


def label_for(idx, ep):
    return "n%02d-%s" % (idx, hashlib.sha256(ep.encode()).hexdigest()[:6])


def read_endpoints():
    f = ROOT / "allowed_endpoints.txt"
    eps = f.read_text().split() if f.exists() else []
    return [(label_for(i + 1, ep), ep.rsplit(":", 1)[0], int(ep.rsplit(":", 1)[1])) for i, ep in enumerate(eps) if ":" in ep]


def probe_node(ep, nb):
    label, host, port = ep
    rc, out = run_remote(node_ssh(host, port), PROBE, [nb], 90)
    info = {"label": label, "host": host, "port": port, "ok": rc == 0 and out.rstrip().endswith("end"), "base": False, "runners": None,
            "gpus": {}, "burst": {}}
    for l in out.splitlines():
        p = l.split()
        try:
            if p[0] == "base": info["base"] = p[1] == "1"
            elif p[0] == "runners": info["runners"] = int(p[1] or 0)
            elif p[0] == "gpu":
                i, used, tot = p[1].split(","); info["gpus"][int(i)] = (int(used), int(tot))
            elif p[0] == "burst": info["burst"][int(p[1])] = (p[2], p[3] == "1")
        except (IndexError, ValueError):
            pass
    reuse, start, why = [], [], ""
    if not info["ok"]: why = "unreachable/probe failed"
    elif not info["base"]: why = "new base not complete in cache"
    elif info["runners"] != 0: why = "%s live runner process(es)" % info["runners"]
    else:
        for g in range(NGPU):
            st, busy = info["burst"].get(g, ("none", False))
            used = info["gpus"].get(g, (None, None))[0]
            if st == "same": reuse.append(g)
            elif g not in info["gpus"]: continue
            elif st == "other": start.append(g)  # our own stale engine on an older model: restarted on the new one
            elif used is not None and used < 2048 and not busy: start.append(g)
        if not reuse and not start: why = "no free GPU"
    info.update(reuse=reuse, start=start, why=why, eligible=bool(reuse or start))
    return info


def launch_node(info, nb):
    if not info["start"]:
        return 0
    rc, out = run_remote(node_ssh(info["host"], info["port"]), LAUNCH % START.strip(), ["%s/%s" % (NODE_CACHE, nb)] + [str(g) for g in info["start"]], 120)
    return 0 if rc == 0 and "launched" in out else (rc or 1)


def stop_node(ep):
    label, host, port = ep
    rc, out = run_remote(node_ssh(host, port), STOP, [], 300)
    return label, rc, " ".join(out.split())[-200:] if out else ""


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class Tunnel:
    def __init__(self, label, argv, rport):
        self.label, self.rport, self.lport = label, rport, free_port()
        self.argv = [argv[0], "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                     "-L", "127.0.0.1:%d:127.0.0.1:%d" % (self.lport, rport)] + argv[1:]
        self.proc, self.restarts, self.next_try = None, 0, 0.0

    def start(self):
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     start_new_session=True)

    def check(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        if time.time() < self.next_try:
            return
        self.restarts += 1; self.next_try = time.time() + min(60, 2 * self.restarts)
        self.start()

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def raise_nofile(need):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = hard if hard != resource.RLIM_INFINITY else max(need + 1024, soft)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ValueError, OSError):
        want = soft
    return want


def _sig(*_):
    raise KeyboardInterrupt


# ----------------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="parallel king-bank build on the frozen eval fleet + king box (AV)")
    ap.add_argument("bn"); ap.add_argument("new_base_hash")
    ap.add_argument("--kingbox-share", type=float, default=0.5, help="king box per-engine cap = round(cap * F); 0 = do not use the king box")
    ap.add_argument("--cap", type=int, default=320, help="in-flight cap per worker engine")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--keep-engines", action="store_true")
    ap.add_argument("--stop-only", action="store_true"); ap.add_argument("--no-workers", action="store_true")
    ap.add_argument("--rescan", type=int, default=0, help="every S s, add endpoints that became eligible (0 = off)")
    ap.add_argument("--dup-frac", type=float, default=0.02)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.bn) or not re.fullmatch(r"[0-9a-f]{16,128}", a.new_base_hash):
        say("invalid bank name or base hash"); return 2
    if not 0 <= a.kingbox_share <= 1 or a.cap < 1:
        say("--kingbox-share must be in [0,1], --cap >= 1"); return 2
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _sig)
    D = ROOT / "kingbank" / a.bn
    eps = [] if a.no_workers else read_endpoints()
    if a.stop_only:
        eps = read_endpoints()
        with ThreadPoolExecutor(32) as ex:
            for label, rc, msg in ex.map(stop_node, eps):
                say("stop %s rc=%s %s" % (label, rc, msg))
        return 0
    if not (D / "requests.jsonl").exists():
        say("no requests.jsonl for bank %s" % a.bn); return 2
    if not a.dry_run:
        lk = open(D / ".bank_burst.lock", "a")
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            say("another bank_burst holds the lock for %s" % a.bn); return 5
    frozen_file = Path(os.environ.get("BANK_BURST_FROZEN_FILE", str(ROOT / "DISPATCH_FROZEN")))
    reqs = load_requests(D)
    done = load_done(D / "out.jsonl", repair=not a.dry_run)
    want = {(r["i"], r["s"]) for r in reqs}
    todo = [r for r in reqs if (r["i"], r["s"]) not in done]
    say("bank %s: %d requests, %d already in out.jsonl, %d to do" % (a.bn, len(reqs), len(want & done), len(todo)))
    kb_cap = a.cap if a.no_workers else int(round(a.cap * a.kingbox_share))
    if a.no_workers and a.kingbox_share == 0:
        say("--no-workers with --kingbox-share 0 leaves no engine"); return 3
    frozen = frozen_file.exists()
    if eps and not frozen:
        say("REFUSED: %s absent (eval dispatch not frozen); use --no-workers for a king-box-only build" % frozen_file.name)
        if not a.dry_run:
            return 3
    infos = []
    if eps:
        with ThreadPoolExecutor(32) as ex:
            infos = list(ex.map(lambda e: probe_node(e, a.new_base_hash), eps))
    used = [i for i in infos if i["eligible"]]
    say("PLAN bank %s base %s: %d/%d eval endpoints eligible, %d GPUs (%d reused, %d to start), cap %d/engine; king box %s" % (
        a.bn, a.new_base_hash[:8], len(used), len(infos), sum(len(i["reuse"]) + len(i["start"]) for i in used),
        sum(len(i["reuse"]) for i in used), sum(len(i["start"]) for i in used), a.cap,
        ("8 engines cap %d" % kb_cap) if kb_cap > 0 else "not used"))
    for i in infos:
        say("  %s %s%s" % (i["label"], "USE reuse=%s start=%s" % (i["reuse"], i["start"]) if i["eligible"] else "SKIP",
                           "" if i["eligible"] else " (%s)" % i["why"]))
    if a.dry_run:
        say("DRY RUN: no engines started, no tunnels, no requests sent"); return 3 if (eps and not frozen) else 0
    if not todo:
        say("bank already complete")
        if not a.keep_engines and used:
            with ThreadPoolExecutor(32) as ex:
                for label, rc, msg in ex.map(stop_node, [(i["label"], i["host"], i["port"]) for i in used]):
                    say("stop %s rc=%s %s" % (label, rc, msg))
        return 0
    if not used and kb_cap <= 0:
        say("no eligible engine (no eval worker, king box not used)"); return 3
    n_eng = sum(len(i["reuse"]) + len(i["start"]) for i in used)
    need = n_eng * a.cap + (8 * kb_cap if kb_cap > 0 else 0) + 2048
    lim = raise_nofile(need)
    cap = a.cap
    if lim < need:
        scale = max(0.05, (lim - 2048) / max(1, need - 2048))
        cap = max(8, int(a.cap * scale)); kb_cap = max(8, int(kb_cap * scale)) if kb_cap > 0 else 0
        say("WARN nofile limit %d < %d: caps scaled to %d (king box %d)" % (lim, need, cap, kb_cap))
    tunnels, active, started = [], {}, []
    out_f = open(D / "out.jsonl", "a")
    t_run = time.time()
    complete = False
    pool = ThreadPoolExecutor(32)

    def setup_worker(info):
        rc = launch_node(info, a.new_base_hash)
        if rc != 0:
            say("worker %s: launch failed rc=%s; only reused engines (if any) are used" % (info["label"], rc))
        gpus = sorted(info["reuse"] + (info["start"] if rc == 0 else []))
        argv = node_ssh(info["host"], info["port"])
        engs = []
        for g in gpus:
            t = Tunnel(info["label"], argv, BASE_PORT + g); t.start(); tunnels.append(t)
            engs.append(Engine(info["label"], g, "127.0.0.1", t.lport, cap))
        started.append(info)
        say("worker %s: %d engines (%s booting%s)" % (info["label"], len(engs), "start=%s" % info["start"] if rc == 0 else "none",
                                                       ", reuse=%s" % info["reuse"] if info["reuse"] else ""))
        return engs

    try:
        engines = []
        if kb_cap > 0:
            kargv = kb_ssh()
            for g in range(NGPU):
                t = Tunnel("kingbox", kargv, BASE_PORT + g); t.start(); tunnels.append(t)
                engines.append(Engine("kingbox", g, "127.0.0.1", t.lport, kb_cap))
        for engs in pool.map(setup_worker, used):
            engines += engs
        for i in used:
            active[i["label"]] = i

        async def tunnel_watch(c):
            while True:
                await asyncio.sleep(5)
                for t in tunnels:
                    t.check()

        async def frozen_watch(c):
            while True:
                await asyncio.sleep(15)
                if active and not frozen_file.exists():
                    say("%s removed mid-run: dropping every eval-node worker; king box continues" % frozen_file.name)
                    labels = list(active)
                    for l in labels:
                        c.disable_worker(l, "dispatch unfrozen")
                    infos_now = [active.pop(l) for l in labels]
                    loop = asyncio.get_running_loop()
                    res = await asyncio.gather(*[loop.run_in_executor(pool, stop_node, (i["label"], i["host"], i["port"])) for i in infos_now])
                    for label, rc, msg in res:
                        say("stop %s rc=%s %s" % (label, rc, msg))
                    c._check_alive()

        async def rescan(c):
            if not a.rescan or a.no_workers:
                return
            while True:
                await asyncio.sleep(a.rescan)
                p = c.progress()
                if not frozen_file.exists() or (p["eta_s"] is not None and p["eta_s"] < 900):
                    continue  # a new engine needs ~5 min to boot: not worth it for the last 15 min
                rest = [e for e in eps if e[0] not in active and e[0] not in {i["label"] for i in started}]
                if not rest:
                    return
                loop = asyncio.get_running_loop()
                c.pending_additions += 1
                try:
                    found = await asyncio.gather(*[loop.run_in_executor(pool, probe_node, e, a.new_base_hash) for e in rest])
                    for info in [f for f in found if f["eligible"]]:
                        engs = await loop.run_in_executor(pool, setup_worker, info)
                        active[info["label"]] = info
                        for e in engs:
                            c.add_engine(e)
                        say("rescan: worker %s joined with %d engines" % (info["label"], len(engs)))
                finally:
                    c.pending_additions -= 1
                    c._check_alive()

        coord = Coordinator(todo, len(want), len(want & done), out_f, HttpTransport(), D / "progress.json")
        extra = [tunnel_watch, frozen_watch, rescan]
        complete = asyncio.run(coord.run(engines, extra))
        p = coord.progress(final=True)
        el = time.time() - t_run
        say("SUMMARY bank %s %s: %d/%d rows, %d written this run in %ds (%.0f req/min), error rows %d, failures %d, dups sent %d won %d" % (
            a.bn, "COMPLETE" if complete else "INCOMPLETE", p["done"], p["total"], coord.written, el, coord.written * 60 / max(el, 1),
            coord.error_rows, coord.fail_events, coord.dup_sent, coord.dup_won))
        for w, n in sorted(coord.per_worker.items()):
            say("  %s %d" % (w, n))
    except KeyboardInterrupt:
        say("interrupted (resumable: re-run the same command)")
    finally:
        for t in tunnels:
            t.close()
        out_f.close()
        if not a.keep_engines and started:
            for label, rc, msg in pool.map(stop_node, [(i["label"], i["host"], i["port"]) for i in started]):
                say("stop %s rc=%s %s" % (label, rc, msg))
        elif started:
            say("--keep-engines: burst vLLMs left running on %d workers (stop: bank_burst.py %s %s --stop-only)" % (len(started), a.bn, a.new_base_hash))
        pool.shutdown(wait=False)
    return 0 if complete else 4


if __name__ == "__main__":
    sys.exit(main())
