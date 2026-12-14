"""Affine inference gateway.

Public face of the Affine model server (affine.io "Use models"):
  POST /guest-key                  -> mints a persistent API key (contract: website/inference.js)
  GET  /v1/models                  -> advertised model list
  POST /v1/chat/completions        -> OpenAI chat   (curl, Cursor, ...)
  POST /v1/completions             -> OpenAI text
  POST /v1/responses               -> OpenAI Responses (Codex wire_api="responses")
  POST /v1/messages[/count_tokens] -> Anthropic Messages (Claude Code)
  GET  /health                     -> liveness + upstream reachability
  /admin/*                         -> loopback-only metrics and key management

Everything under /v1 is forwarded to one vLLM server, which sits behind an internal bearer
secret and is never reached directly by users. Prefix (KV) caching is shared across all
users because the gateway never adds per-user content to the prompt and strips cache_salt.
Credits are unlimited for now (credits IS NULL); a numeric balance is supported for later.
Run:  uvicorn gateway:app --host 127.0.0.1 --port 8794   (env: see Config.from_env)
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import sqlite3
import threading
from contextlib import asynccontextmanager
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

PUBLIC_MODEL = "Affine-I-9B"
INFERENCE_PATHS = {
    "/v1/chat/completions": "openai",
    "/v1/completions": "openai",
    "/v1/responses": "openai",
    "/v1/messages": "anthropic",
    "/v1/messages/count_tokens": "anthropic",
}
STREAMING_PATHS = {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"}
# Fields users must not control: they would split or poison the shared prefix cache or jump the queue.
STRIPPED_FIELDS = ("cache_salt", "priority", "kv_transfer_params", "request_id")
CTX_ERR = re.compile(rb"maximum context length|max_model_len|context length|maximum model length|too large|too long|exceeds", re.I)
HOP = {"content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding", "server", "date"}


def _env(name: str, default, cast=str):
    raw = os.getenv(name)
    return default if raw in (None, "") else cast(raw)


@dataclass
class Config:
    upstream: str = "http://127.0.0.1:8000"          # vLLM origin, no /v1 (loopback or SSH tunnel): native-context instance
    upstream_long: str = ""                           # optional YaRN long-context instance; used when a request will not fit short_ctx
    short_ctx: int = 262144                           # max_model_len of upstream
    long_ctx: int = 1010000                           # max_model_len of upstream_long
    upstreams: tuple = ()                             # data-parallel replicas (all serve the full context); overrides upstream/upstream_long
    replica_concurrency: int = 0                      # max in-flight per replica (0 = unlimited; extra requests queue in the gateway)
    long_concurrency: int = 1                         # requests in flight on upstream_long (mixed load stalls the 1M-context engine)
    upstream_token: str = ""                          # vLLM --api-key
    db_path: str = "affine_gateway.sqlite3"
    served_model: str = PUBLIC_MODEL                  # vLLM --served-model-name
    aliases: tuple = ("affine-i-9b", "affine", "affine-i")
    key_prefix: str = "af-"
    allowed_origins: tuple = ("https://affine.io", "https://www.affine.io", "http://127.0.0.1:52820", "http://localhost:52820")
    require_origin: bool = True
    trusted_proxies: tuple = ("127.0.0.1", "::1")
    display_expiry_s: int = 14 * 86400                # "expires" the website shows; keys themselves do not expire.
    # keep < 2**31 ms (24.8 d): the website feeds it to setTimeout
    max_body_bytes: int = 64 * 1024 * 1024
    max_output_tokens: int = 0                        # 0 = no gateway clamp (vLLM caps at the remaining context)
    default_max_tokens: int = 0                       # 0 = leave max_tokens unset (vLLM uses the remaining context)
    max_n: int = 1
    # rate limits (all configurable by env)
    key_rpm: int = 60
    key_tpm: int = 20_000_000
    key_concurrency: int = 4
    ip_rpm: int = 120
    ip_tpm: int = 40_000_000
    ip_concurrency: int = 8
    global_concurrency: int = 128
    mint_per_ip_hour: int = 10
    mint_per_ip_day: int = 40
    mint_global_hour: int = 3000
    bad_auth_per_ip_min: int = 30
    lease_ttl_s: int = 86400
    keepalive_s: float = 15.0
    slow_after_s: float = 12.0   # non-streaming: after this long, send headers + whitespace keepalives (Cloudflare 524s at ~100-120s)
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 0.0                      # 0 = no read timeout (hour-long non-streaming generations)
    admin_token: str = ""

    @classmethod
    def from_env(cls) -> "Config":
        c = cls()
        for f in c.__dataclass_fields__:
            v = os.getenv("AFFINE_GW_" + f.upper())
            if v in (None, ""):
                continue
            cur = getattr(c, f)
            if isinstance(cur, bool):
                setattr(c, f, v.lower() in ("1", "true", "yes"))
            elif isinstance(cur, tuple):
                setattr(c, f, tuple(x.strip() for x in v.split(",") if x.strip()))
            elif isinstance(cur, int):
                setattr(c, f, int(v))
            elif isinstance(cur, float):
                setattr(c, f, float(v))
            else:
                setattr(c, f, v)
        return c


# ---------------------------------------------------------------- storage
class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS keys(
                  id INTEGER PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, hint TEXT NOT NULL,
                  created_at REAL NOT NULL, created_ip TEXT, credits REAL,   -- NULL = unlimited
                  disabled INTEGER NOT NULL DEFAULT 0, requests INTEGER NOT NULL DEFAULT 0,
                  prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0,
                  cached_tokens INTEGER NOT NULL DEFAULT 0, rate_limited INTEGER NOT NULL DEFAULT 0,
                  last_used REAL);
                CREATE INDEX IF NOT EXISTS keys_ip ON keys(created_ip, created_at);
                """
            )

    @staticmethod
    def digest(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def mint(self, key: str, ip: str, now: float) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO keys(key_hash,hint,created_at,created_ip) VALUES(?,?,?,?)",
                (self.digest(key), key[:7] + "…" + key[-4:], now, ip),
            )
            return cur.lastrowid

    def lookup(self, key: str):
        with self.lock:
            return self.db.execute(
                "SELECT id,credits,disabled FROM keys WHERE key_hash=?", (self.digest(key),)
            ).fetchone()

    def count_mints(self, ip: str | None, since: float) -> int:
        with self.lock:
            if ip is None:
                return self.db.execute("SELECT COUNT(*) FROM keys WHERE created_at>?", (since,)).fetchone()[0]
            return self.db.execute(
                "SELECT COUNT(*) FROM keys WHERE created_ip=? AND created_at>?", (ip, since)
            ).fetchone()[0]

    def record(self, key_id: int, prompt: int, completion: int, cached: int, now: float):
        with self.lock:
            self.db.execute(
                "UPDATE keys SET requests=requests+1, prompt_tokens=prompt_tokens+?, completion_tokens=completion_tokens+?,"
                " cached_tokens=cached_tokens+?, last_used=?,"
                " credits=CASE WHEN credits IS NULL THEN NULL ELSE credits-? END WHERE id=?",
                (prompt, completion, cached, now, prompt + completion, key_id),
            )

    def bump_limited(self, key_id: int):
        with self.lock:
            self.db.execute("UPDATE keys SET rate_limited=rate_limited+1 WHERE id=?", (key_id,))

    def rows(self, limit: int = 200):
        with self.lock:
            cur = self.db.execute(
                "SELECT id,hint,created_at,created_ip,credits,disabled,requests,prompt_tokens,completion_tokens,"
                "cached_tokens,rate_limited,last_used FROM keys ORDER BY COALESCE(last_used,created_at) DESC LIMIT ?",
                (limit,),
            )
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def totals(self):
        with self.lock:
            r = self.db.execute(
                "SELECT COUNT(*),COALESCE(SUM(requests),0),COALESCE(SUM(prompt_tokens),0),COALESCE(SUM(completion_tokens),0),"
                "COALESCE(SUM(cached_tokens),0) FROM keys"
            ).fetchone()
        return dict(zip(("keys", "requests", "prompt_tokens", "completion_tokens", "cached_tokens"), r))

    def admin_update(self, key_id: int, credits, disabled):
        with self.lock:
            if credits != "keep":
                self.db.execute("UPDATE keys SET credits=? WHERE id=?", (credits, key_id))
            if disabled is not None:
                self.db.execute("UPDATE keys SET disabled=? WHERE id=?", (int(disabled), key_id))
            return self.db.execute("SELECT COUNT(*) FROM keys WHERE id=?", (key_id,)).fetchone()[0]


# ---------------------------------------------------------------- rate limiting
class Window:
    """Sliding 60 s window of [timestamp, amount] entries per subject."""

    def __init__(self, span: float = 60.0):
        self.span = span
        self.data: dict = defaultdict(deque)

    def _trim(self, subject, now):
        q = self.data[subject]
        while q and q[0][0] <= now - self.span:
            q.popleft()
        if not q:
            self.data.pop(subject, None)
            return self.data[subject]
        return q

    def total(self, subject, now) -> float:
        return sum(a for _, a in self._trim(subject, now))

    def add(self, subject, amount, now):
        entry = [now, amount]
        self.data[subject].append(entry)
        return entry

    def retry_after(self, subject, now, limit, extra=0) -> int:
        """Seconds until total+extra fits under limit."""
        q = self._trim(subject, now)
        total = sum(a for _, a in q) + extra
        for ts, a in q:
            if total <= limit:
                break
            total -= a
            if total <= limit:
                return max(1, math.ceil(ts + self.span - now))
        return max(1, math.ceil(self.span))


@dataclass(eq=False)
class Lease:
    key_id: int
    ip: str
    started: float
    done: bool = False


def error_body(flavor: str, status: int, message: str, code: str, etype: str):
    if flavor == "anthropic":
        return {"type": "error", "error": {"type": etype, "message": message}}
    return {"error": {"message": message, "type": etype, "param": None, "code": code}}


def extract_usage(obj, acc: dict):
    if not isinstance(obj, dict):
        return
    u = obj.get("usage")
    if not isinstance(u, dict):
        u = (obj.get("response") or {}).get("usage") if isinstance(obj.get("response"), dict) else None
    if not isinstance(u, dict):
        u = (obj.get("message") or {}).get("usage") if isinstance(obj.get("message"), dict) else None
    if not isinstance(u, dict):
        return
    p = u.get("prompt_tokens", u.get("input_tokens"))
    c = u.get("completion_tokens", u.get("output_tokens"))
    det = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached = (det.get("cached_tokens") if isinstance(det, dict) else None) or u.get("cache_read_input_tokens")
    for name, v in (("prompt", p), ("completion", c), ("cached", cached)):
        if isinstance(v, int) and v > acc.get(name, 0):
            acc[name] = v


def client_ip(request: Request, cfg: Config) -> str:
    peer = request.client.host if request.client else "0.0.0.0"
    ip = peer
    if peer in cfg.trusted_proxies:
        ip = (request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip() or peer)
    try:
        a = ipaddress.ip_address(ip.strip())
        if a.version == 6:  # one household/provider owns a whole /64
            return str(ipaddress.ip_network(f"{a}/64", strict=False).network_address) + "/64"
        return str(a)
    except ValueError:
        return peer


def create_app(cfg: Config | None = None, upstream_transport=None) -> FastAPI:
    cfg = cfg or Config.from_env()
    store = Store(cfg.db_path)
    key_rpm, key_tpm, ip_rpm, ip_tpm, bad_auth = Window(), Window(), Window(), Window(), Window()
    leases: set[Lease] = set()
    counters = defaultdict(int)
    started_at = time.time()
    def _client(base):
        return httpx.AsyncClient(
            base_url=base,
            transport=upstream_transport,
            timeout=httpx.Timeout(cfg.read_timeout_s if cfg.read_timeout_s > 0 else None, connect=cfg.connect_timeout_s),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=64),
        )
    http = _client(cfg.upstream)
    http_long = _client(cfg.upstream_long) if cfg.upstream_long and not cfg.upstreams else None
    pool = [_client(u) for u in cfg.upstreams]
    if pool:
        http = pool[0]
    inflight = {id(c): 0 for c in pool}
    rep_sem = {id(c): asyncio.Semaphore(cfg.replica_concurrency) for c in pool} if cfg.replica_concurrency > 0 else {}
    long_sem = asyncio.Semaphore(max(1, cfg.long_concurrency))

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await http.aclose()
        if http_long is not None:
            await http_long.aclose()
        for c in pool[1:]:
            await c.aclose()

    app = FastAPI(title="Affine inference gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.cfg, app.state.store, app.state.http = cfg, store, http

    def fail(flavor, status, message, code, etype, retry_after=None):
        h = {"Cache-Control": "no-store"}
        if retry_after:
            h["Retry-After"] = str(int(retry_after))
        return JSONResponse(error_body(flavor, status, message, code, etype), status_code=status, headers=h)

    def reap(now):
        for l in [l for l in leases if l.done or now - l.started > cfg.lease_ttl_s]:
            leases.discard(l)

    def flavor_of(path):
        return INFERENCE_PATHS.get(path, "openai")

    # ---------------------------------------------------------- /guest-key
    @app.post("/guest-key")
    async def guest_key(request: Request):
        now = time.time()
        ip = client_ip(request, cfg)
        if cfg.require_origin:
            origin = request.headers.get("origin", "")
            host = request.headers.get("host", "")
            ok = origin in cfg.allowed_origins or (origin and urlsplit(origin).netloc == host)
            if not ok or request.headers.get("x-affine-guest") != "1":
                return fail("openai", 403, "Open the Affine website to request a key.", "forbidden", "guest_api_error")
        if store.count_mints(ip, now - 3600) >= cfg.mint_per_ip_hour:
            counters["mint_limited"] += 1
            return fail("openai", 429, "Too many keys requested from this network. Reuse the key you already have.", "rate_limit_exceeded", "guest_api_error", 600)
        if store.count_mints(ip, now - 86400) >= cfg.mint_per_ip_day:
            counters["mint_limited"] += 1
            return fail("openai", 429, "Daily key limit reached for this network.", "rate_limit_exceeded", "guest_api_error", 3600)
        if store.count_mints(None, now - 3600) >= cfg.mint_global_hour:
            counters["mint_limited"] += 1
            return fail("openai", 429, "Guest capacity reached. Try again shortly.", "rate_limit_exceeded", "guest_api_error", 300)
        key = cfg.key_prefix + secrets.token_urlsafe(32)
        store.mint(key, ip, now)
        counters["keys_minted"] += 1
        body = {
            "key": key,
            "expires": int(now + cfg.display_expiry_s),
            "configured": True,
            "model": PUBLIC_MODEL,
            "credits": "unlimited",
            "limits": {"requests_per_minute": cfg.key_rpm, "tokens_per_minute": cfg.key_tpm, "concurrent_requests": cfg.key_concurrency},
        }
        return JSONResponse(body, status_code=201, headers={"Cache-Control": "no-store"})

    # ---------------------------------------------------------- auth + limits
    def authenticate(request: Request, flavor: str, ip: str, now: float):
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
        row = store.lookup(token) if token else None
        if row is None or row[2]:
            n = bad_auth.total(ip, now)
            if n >= cfg.bad_auth_per_ip_min:
                return None, fail(flavor, 429, "Too many failed authentication attempts.", "rate_limit_exceeded", "rate_limit_error", bad_auth.retry_after(ip, now, cfg.bad_auth_per_ip_min))
            bad_auth.add(ip, 1, now)
            msg = "This API key is disabled." if row else "Invalid API key. Get a key at https://affine.io (Use models)."
            return None, fail(flavor, 401, msg, "invalid_api_key", "authentication_error")
        return row, None

    def check_limits(key_id, ip, est, flavor, now):
        reap(now)
        key_c = sum(1 for l in leases if l.key_id == key_id)
        ip_c = sum(1 for l in leases if l.ip == ip)
        checks = [
            (key_rpm.total(key_id, now) >= cfg.key_rpm, key_rpm.retry_after(key_id, now, cfg.key_rpm - 1), "requests per minute for this key"),
            (key_tpm.total(key_id, now) + est > cfg.key_tpm and key_tpm.total(key_id, now) > 0, key_tpm.retry_after(key_id, now, cfg.key_tpm, est), "tokens per minute for this key"),
            (ip_rpm.total(ip, now) >= cfg.ip_rpm, ip_rpm.retry_after(ip, now, cfg.ip_rpm - 1), "requests per minute for this network"),
            (ip_tpm.total(ip, now) + est > cfg.ip_tpm and ip_tpm.total(ip, now) > 0, ip_tpm.retry_after(ip, now, cfg.ip_tpm, est), "tokens per minute for this network"),
            (key_c >= cfg.key_concurrency, 2, f"{cfg.key_concurrency} concurrent requests per key"),
            (ip_c >= cfg.ip_concurrency, 2, f"{cfg.ip_concurrency} concurrent requests per network"),
        ]
        for hit, retry, what in checks:
            if hit:
                counters["rate_limited"] += 1
                store.bump_limited(key_id)
                return fail(flavor, 429, f"Rate limit reached: {what}. Retry in {retry}s.", "rate_limit_exceeded", "rate_limit_error", retry)
        if len(leases) >= cfg.global_concurrency:
            return fail(flavor, 503, "The model is at capacity. Retry shortly.", "overloaded", "overloaded_error", 5)
        return None

    # ---------------------------------------------------------- models
    @app.get("/v1/models")
    @app.get("/v1/models/{model_id}")
    async def models(request: Request, model_id: str | None = None):
        now = time.time()
        ip = client_ip(request, cfg)
        row, err = authenticate(request, "openai", ip, now)
        if err:
            return err
        item = {"id": PUBLIC_MODEL, "object": "model", "created": int(started_at), "owned_by": "affine",
                "max_model_len": cfg.long_ctx if (http_long is not None or pool) else cfg.short_ctx}
        if model_id is not None:
            if canonical_model(model_id, "openai") is None:
                return fail("openai", 404, f"The model '{model_id}' does not exist.", "model_not_found", "invalid_request_error")
            return JSONResponse(item, headers={"Cache-Control": "no-store"})
        return JSONResponse({"object": "list", "data": [item]}, headers={"Cache-Control": "no-store"})

    def canonical_model(name, flavor):
        if not isinstance(name, str):
            return None
        n = name.strip().lower()
        if n in (PUBLIC_MODEL.lower(), cfg.served_model.lower(), *cfg.aliases):
            return cfg.served_model
        if flavor == "anthropic" and n.startswith("claude"):  # Claude Code's background "haiku" calls
            return cfg.served_model
        return None

    # ---------------------------------------------------------- inference proxy
    async def proxy(request: Request, path: str):
        flavor = flavor_of(path)
        now = time.time()
        ip = client_ip(request, cfg)
        row, err = authenticate(request, flavor, ip, now)
        if err:
            return err
        key_id, credits, _ = row
        if credits is not None and credits <= 0:
            return fail(flavor, 402, "This key has no credits left.", "insufficient_quota", "insufficient_quota")
        raw = await request.body()
        if not raw or len(raw) > cfg.max_body_bytes:
            return fail(flavor, 413, f"Expected a JSON body up to {cfg.max_body_bytes // 1048576} MiB.", "request_too_large", "invalid_request_error")
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError
        except ValueError:
            return fail(flavor, 400, "Invalid JSON request body.", "invalid_request_error", "invalid_request_error")
        model = canonical_model(data.get("model"), flavor)
        if model is None:
            return fail(flavor, 404, f"The model '{data.get('model')}' does not exist. Use {PUBLIC_MODEL}.", "model_not_found", "not_found_error" if flavor == "anthropic" else "invalid_request_error")
        data["model"] = model
        for f in STRIPPED_FIELDS:
            data.pop(f, None)
        if isinstance(data.get("n"), int) and data["n"] > cfg.max_n:
            return fail(flavor, 400, f"n > {cfg.max_n} is not supported.", "invalid_request_error", "invalid_request_error")
        for f in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if isinstance(data.get(f), int) and cfg.max_output_tokens > 0:
                data[f] = max(1, min(data[f], cfg.max_output_tokens))
        if cfg.default_max_tokens > 0 and path in ("/v1/chat/completions", "/v1/completions") and not any(isinstance(data.get(f), int) for f in ("max_tokens", "max_completion_tokens")):
            data["max_tokens"] = cfg.default_max_tokens
        stream = bool(data.get("stream")) and path in STREAMING_PATHS
        injected_usage = False
        if stream and path in ("/v1/chat/completions", "/v1/completions"):
            so = data.get("stream_options")
            so = dict(so) if isinstance(so, dict) else {}
            if not so.get("include_usage"):
                injected_usage = True
                so["include_usage"] = True
            data["stream_options"] = so
        est = max(1, len(raw) // 4)
        lim = check_limits(key_id, ip, est, flavor, now)
        if lim:
            return lim
        lease = Lease(key_id, ip, now)
        leases.add(lease)
        e_rpm = key_rpm.add(key_id, 1, now)
        ip_rpm.add(ip, 1, now)
        e_ktpm = key_tpm.add(key_id, est, now)
        e_itpm = ip_tpm.add(ip, est, now)
        counters["requests"] += 1
        acc: dict = {}

        held = {"long": False, "rep": None}

        def finish():
            if held["rep"] is not None:
                c = held["rep"]; held["rep"] = None
                inflight[id(c)] -= 1
                if id(c) in rep_sem:
                    rep_sem[id(c)].release()
            if held["long"]:
                held["long"] = False
                long_sem.release()
            if lease.done:
                return
            lease.done = True
            p, c, ca = acc.get("prompt", est), acc.get("completion", 0), acc.get("cached", 0)
            e_ktpm[1] = e_itpm[1] = p + c
            counters["prompt_tokens"] += p
            counters["completion_tokens"] += c
            counters["cached_tokens"] += ca
            if path != "/v1/messages/count_tokens":
                store.record(key_id, p, c, ca, time.time())

        headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
        if cfg.upstream_token:
            headers["Authorization"] = "Bearer " + cfg.upstream_token
        if path.startswith("/v1/messages"):
            headers["anthropic-version"] = request.headers.get("anthropic-version", "2023-06-01")
        want_out = max([data[f] for f in ("max_tokens", "max_completion_tokens", "max_output_tokens") if isinstance(data.get(f), int)] or [0])
        if pool:
            route = sorted(pool, key=lambda c: inflight[id(c)])   # least-loaded replica first, others as failover
        elif http_long is None:
            route = [http]
        elif len(raw) // 3 + want_out > cfg.short_ctx:   # ~3 bytes/token is a conservative (high) estimate for text/code
            route = [http_long, http]
        else:
            route = [http, http_long]
        payload = json.dumps(data).encode()

        async def upstream_call():
            up = None
            long_down = False
            for n, client in enumerate(route):
                last = n == len(route) - 1
                try:
                    if pool:
                        if id(client) in rep_sem:
                            await rep_sem[id(client)].acquire()
                        inflight[id(client)] += 1
                        held["rep"] = client
                    if client is http_long:
                        await long_sem.acquire()      # queue behind the request already running on the long-context engine
                        held["long"] = True
                    up = await client.send(client.build_request("POST", path, content=payload, headers=headers), stream=True)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError, httpx.PoolTimeout):
                    counters["upstream_unavailable"] += 1
                    long_down = long_down or client is http_long
                    if pool and held["rep"] is client:
                        held["rep"] = None
                        inflight[id(client)] -= 1
                        if id(client) in rep_sem:
                            rep_sem[id(client)].release()
                    if client is http_long and held["long"]:
                        held["long"] = False
                        long_sem.release()
                    if not last:
                        continue                      # one instance restarting (head swap): the other serves
                    finish()
                    return fail(flavor, 503, "The model server is restarting or unavailable. Retry in 30s.", "model_unavailable", "overloaded_error", 30)
                except httpx.TimeoutException:
                    finish()
                    return fail(flavor, 504, "The model server timed out.", "timeout", "api_error")
                if up.status_code == 400 and not last and client is http and http_long is not None:
                    peek = await up.aread()
                    await up.aclose()
                    if CTX_ERR.search(peek):
                        counters["routed_long_after_400"] += 1
                        continue                      # too long for the native instance: retry on the long-context one
                    finish()
                    return Response(peek, status_code=400, media_type=up.headers.get("content-type", "application/json"), headers={"Cache-Control": "no-store"})
                if client is http_long:
                    counters["long_requests"] += 1
                break

            if up.status_code >= 400:
                body = await up.aread()
                await up.aclose()
                finish()
                if up.status_code == 400 and long_down and CTX_ERR.search(body):
                    return fail(flavor, 503, "The long-context model server is restarting. Retry in 60s.", "model_unavailable", "overloaded_error", 60)
                if up.status_code in (401, 403):
                    counters["upstream_auth_error"] += 1
                    return fail(flavor, 502, "The gateway cannot authenticate to the model server.", "bad_gateway", "api_error")
                if up.status_code in (429, 500, 502, 503, 504):
                    return fail(flavor, 503, "The model server is busy. Retry shortly.", "overloaded", "overloaded_error", 5)
                return Response(body, status_code=up.status_code, media_type=up.headers.get("content-type", "application/json"), headers={"Cache-Control": "no-store"})

            ctype = up.headers.get("content-type", "application/json")
            if not (stream and "text/event-stream" in ctype):
                try:
                    body = await up.aread()
                except httpx.HTTPError:
                    finish()
                    return fail(flavor, 502, "The model server closed the connection.", "bad_gateway", "api_error")
                finally:
                    await up.aclose()
                try:
                    extract_usage(json.loads(body), acc)
                except ValueError:
                    pass
                if path == "/v1/messages/count_tokens":
                    acc["prompt"], acc["completion"] = 0, 0
                finish()
                return Response(body, status_code=up.status_code, media_type=ctype.split(";")[0], headers={"Cache-Control": "no-store"})
            return up

        work = asyncio.ensure_future(upstream_call())
        try:
            done, _ = await asyncio.wait({work}, timeout=cfg.slow_after_s)
            if not done and stream:
                # long prefill (huge prompt) before vLLM sends its stream headers: open the SSE stream now
                counters["slow_stream_start"] += 1

                async def slow_stream():
                    try:
                        while True:
                            d, _ = await asyncio.wait({work}, timeout=cfg.keepalive_s)
                            if d:
                                break
                            yield b": keepalive\n\n"
                        res = work.result()
                        if isinstance(res, Response):
                            yield b"event: error\ndata: " + bytes(res.body) + b"\n\n"
                            return
                        g = events(res)
                        try:
                            async for chunk in g:
                                yield chunk
                        finally:
                            await g.aclose()
                    finally:
                        if not work.done():
                            work.cancel()
                            finish()

                return StreamingResponse(slow_stream(), status_code=200, media_type="text/event-stream",
                                         headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
            if not stream:
                if not done:
                    counters["slow_nonstream"] += 1

                    async def slow_body():
                        try:
                            while True:
                                d, _ = await asyncio.wait({work}, timeout=cfg.keepalive_s)
                                if d:
                                    break
                                yield b"\n"  # JSON allows leading whitespace; keeps Cloudflare from 524ing a long generation
                            res = work.result()
                            yield res.body
                        finally:
                            if not work.done():
                                work.cancel()
                            finish()

                    return StreamingResponse(slow_body(), status_code=200, media_type="application/json",
                                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
            up = await work
        except asyncio.CancelledError:
            work.cancel()
            finish()
            raise
        if isinstance(up, Response):
            return up

        async def events(up):
            buf = b""
            it = up.aiter_raw().__aiter__()
            nxt = None
            try:
                while True:
                    if nxt is None:
                        nxt = asyncio.ensure_future(it.__anext__())
                    done, _ = await asyncio.wait({nxt}, timeout=cfg.keepalive_s)
                    if not done:
                        yield b": keepalive\n\n"  # SSE comment: keeps Cloudflare/Caddy from idling out
                        continue
                    try:
                        chunk = nxt.result()
                    except StopAsyncIteration:
                        break
                    finally:
                        nxt = None
                    buf += chunk
                    while True:
                        i = buf.find(b"\n\n")
                        if i < 0:
                            break
                        ev, buf = buf[: i + 2], buf[i + 2 :]
                        drop = False
                        if b'"usage"' in ev:
                            for line in ev.split(b"\n"):
                                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                                    try:
                                        obj = json.loads(line[5:])
                                    except ValueError:
                                        continue
                                    extract_usage(obj, acc)
                                    if injected_usage and obj.get("choices") == [] and "usage" in obj:
                                        drop = True
                        if not drop:
                            yield ev
                if buf:
                    yield buf
            except httpx.HTTPError:
                yield b'event: error\ndata: {"error":{"message":"model server connection lost","type":"api_error"}}\n\n'
            finally:
                if nxt is not None:
                    nxt.cancel()
                await up.aclose()
                finish()

        return StreamingResponse(events(up), status_code=200, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    def make_route(path):
        async def handler(request: Request):
            return await proxy(request, path)
        return handler

    for _p in INFERENCE_PATHS:
        app.add_api_route(_p, make_route(_p), methods=["POST"])

    # ---------------------------------------------------------- health + admin
    @app.get("/health")
    async def health():
        ok = False
        try:
            for c in (pool or [http]):
                try:
                    ok = (await c.get("/health", timeout=3)).status_code == 200
                except httpx.HTTPError:
                    continue
                if ok:
                    break
        except httpx.HTTPError:
            pass
        return JSONResponse({"ok": True, "upstream": ok, "model": PUBLIC_MODEL, "uptime_s": int(time.time() - started_at)}, status_code=200 if ok else 503)

    def admin_denied(request: Request):
        peer = request.client.host if request.client else ""
        forwarded = any(h in request.headers for h in ("cf-connecting-ip", "x-forwarded-for", "forwarded", "x-real-ip"))
        if peer not in ("127.0.0.1", "::1") or forwarded:
            return JSONResponse({"error": "forbidden"}, status_code=403)
        if cfg.admin_token and request.headers.get("authorization") != "Bearer " + cfg.admin_token:
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return None

    METRIC = re.compile(r"^(vllm:[a-z_]+?)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")
    WANT = ("prefix_cache_queries", "prefix_cache_hits", "kv_cache_usage_perc", "gpu_cache_usage_perc", "num_requests_running", "num_requests_waiting", "prompt_tokens_total", "generation_tokens_total")

    async def vllm_metrics():
        try:
            r = await http.get("/metrics", timeout=3)
        except httpx.HTTPError:
            return {"reachable": False}
        out: dict = {"reachable": r.status_code == 200}
        for line in r.text.splitlines():
            m = METRIC.match(line)
            if m and any(w in m.group(1) for w in WANT):
                name = m.group(1).replace("vllm:", "")
                out[name] = out.get(name, 0.0) + float(m.group(2))
        q = next((v for k, v in out.items() if k.startswith("prefix_cache_queries")), 0)
        h = next((v for k, v in out.items() if k.startswith("prefix_cache_hits")), 0)
        out["prefix_cache_hit_rate"] = round(h / q, 4) if q else None
        return out

    @app.get("/admin/metrics")
    async def admin_metrics(request: Request):
        d = admin_denied(request)
        if d:
            return d
        now = time.time()
        reap(now)
        active_keys = [k for k in list(key_rpm.data) if key_rpm.total(k, now) > 0]
        return {
            "uptime_s": int(now - started_at),
            "in_flight": len(leases),
            "active_keys_1m": len(active_keys),
            "rpm_total": sum(key_rpm.total(k, now) for k in active_keys),
            "tpm_total": sum(key_tpm.total(k, now) for k in list(key_tpm.data)),
            "counters": dict(counters),
            "db_totals": store.totals(),
            "gateway_cache_hit_rate": (counters["cached_tokens"] / counters["prompt_tokens"]) if counters["prompt_tokens"] else None,
            "vllm": await vllm_metrics(),
        }

    @app.get("/admin/keys")
    async def admin_keys(request: Request, limit: int = 200):
        d = admin_denied(request)
        return d or {"keys": store.rows(min(limit, 2000))}

    @app.post("/admin/keys/{key_id}")
    async def admin_set_key(key_id: int, request: Request):
        d = admin_denied(request)
        if d:
            return d
        body = await request.json()
        credits = body.get("credits", "keep")
        if credits in ("unlimited", None):
            credits = None
        n = store.admin_update(key_id, credits, body.get("disabled"))
        return {"ok": bool(n)}

    return app




def __getattr__(name):  # lazy module-level "app" so importing for tests does not open a database
    global app
    if name == "app":
        app = create_app()
        return app
    raise AttributeError(name)
