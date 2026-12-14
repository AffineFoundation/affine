"""(code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
Local test of bank_burst.py's coordinator + HTTP transport against fake OpenAI servers (stdlib asyncio, real sockets on 127.0.0.1).
Run: python3 test_bank_burst.py   (no network, no GPUs, no ssh). Fake engines: normal, slow straggler, flaky (HTTP 500), dead
(closes without a response), late-booting (/health 503 first), chunked transfer-encoding, mid-run death."""
import asyncio, json, os, random, sys, tempfile, time, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bank_burst as bb


class FakeEngine:
    def __init__(self, delay=0.01, fail_every=0, dead=False, boot_s=0.0, chunked=False, die_after=0, always_500=False, slow_keys=None, slow_s=0):
        self.delay, self.fail_every, self.dead, self.boot_s, self.chunked = delay, fail_every, dead, boot_s, chunked
        self.die_after, self.always_500, self.slow_keys, self.slow_s = die_after, always_500, slow_keys or set(), slow_s
        self.seen = []; self.n = 0; self.t0 = time.time(); self.server = None; self.port = None

    async def start(self):
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def handle(self, r, w):
        try:
            line = await r.readline()
            if not line.strip(): return  # client went away before sending (cancelled at finish)
            hdr = {}
            while True:
                h = await r.readline()
                if h in (b"\r\n", b""): break
                k, _, v = h.decode().partition(":"); hdr[k.strip().lower()] = v.strip()
            body = await r.readexactly(int(hdr.get("content-length", "0")))
            method, path = line.split()[:2]
            if self.dead or (self.die_after and self.n >= self.die_after):
                w.close(); return
            if path == b"/health":
                ok = time.time() - self.t0 >= self.boot_s
                return await self.send(w, 200 if ok else 503, b"")
            if path == b"/v1/models":
                return await self.send(w, 200, json.dumps({"data": [{"id": "null"}]}).encode())
            req = json.loads(body); self.n += 1; self.seen.append(req["seed"])
            first = req["seed"] in self.slow_keys and req["seed"] not in STALLED  # the FIRST copy of a slow seed (any engine) stalls
            if first: STALLED.add(req["seed"])
            await asyncio.sleep(self.slow_s if first else self.delay * (0.5 + random.random()))
            if self.always_500 or (self.fail_every and self.n % self.fail_every == 0):
                return await self.send(w, 500, b'{"error":"boom"}')
            reason = "length" if req["seed"] % 7 == 0 else "stop"
            out = {"choices": [{"message": {"content": "ans-%d" % req["seed"]}, "finish_reason": reason}], "usage": {"completion_tokens": req["seed"] % 100}}
            await self.send(w, 200, json.dumps(out).encode())
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            try: w.close()
            except Exception: pass

    async def send(self, w, st, data):
        if self.chunked:
            w.write(b"HTTP/1.1 %d X\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n" % st)
            for i in range(0, len(data), 7):
                c = data[i:i + 7]; w.write(b"%x\r\n%s\r\n" % (len(c), c))
            w.write(b"0\r\n\r\n")
        else:
            w.write(b"HTTP/1.1 %d X\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (st, len(data), data))
        await w.drain()


STALLED = set()


def mkreqs(n, k=2):
    return [{"i": i, "s": s, "t": "task-%d" % i, "body": {"model": "null", "seed": s * 100000 + i, "priority": -10}} for s in range(k) for i in range(n)]


FAST = dict(retry_sleep=0.02, health_every=0.05, boot_timeout=5, suspect_timeout=1.0, progress_every=0.2, req_timeout=30)


async def run(reqs, specs, out, done=(), cap=8, **kw):
    fakes = [await FakeEngine(**s).start() for s in specs]
    engines = [bb.Engine("w%d" % (j // 2), j, "127.0.0.1", f.port, cap) for j, f in enumerate(fakes)]
    todo = [r for r in reqs if (r["i"], r["s"]) not in set(done)]
    with open(out, "a") as fh:
        c = bb.Coordinator(todo, len(reqs), len(reqs) - len(todo), fh, bb.HttpTransport(), Path(out).with_name("progress.json"),
                           log=lambda *a: None, **{**FAST, **kw})
        ok = await c.run(engines)
    for f in fakes: f.server.close()
    return ok, c, fakes


def rows(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.out = os.path.join(self.d, "out.jsonl")

    def check_rows(self, reqs, allow_err=0):
        rs = rows(self.out); keys = [(r["i"], r["s"]) for r in rs]
        self.assertEqual(len(keys), len(set(keys)), "duplicate (i,s) rows")
        self.assertEqual(set(keys), {(r["i"], r["s"]) for r in reqs})
        byk = {(r["i"], r["s"]): r for r in reqs}; err = 0
        for r in rs:
            q = byk[(r["i"], r["s"])]; self.assertEqual(r["t"], q["t"])
            if r.get("error"):
                self.assertEqual(list(r), ["i", "s", "t", "error"]); err += 1; continue
            self.assertEqual(list(r), ["i", "s", "t", "text", "capped", "tokens"])
            seed = q["body"]["seed"]
            self.assertEqual(r["text"], "ans-%d" % seed); self.assertEqual(r["capped"], seed % 7 == 0); self.assertEqual(r["tokens"], seed % 100)
        self.assertLessEqual(err, allow_err)
        return rs

    def test_mixed_fleet(self):
        reqs = mkreqs(600, 2)
        ok, c, fakes = asyncio.run(run(reqs, [{}, {"chunked": True}, {"fail_every": 9}, {"dead": True}, {"boot_s": 0.5}, {"delay": 0.05}], self.out))
        self.assertTrue(ok); self.check_rows(reqs)
        self.assertNotEqual(c.engines["w1/g3"].state, "ready")  # dead engine never became ready ...
        self.assertEqual(fakes[3].n, 0)  # ... and never got a request
        self.assertGreater(len(fakes[4].seen), 0, "late-booting engine joined")
        p = json.loads(Path(self.d, "progress.json").read_text()); self.assertTrue(p["finished"] and p["complete"]); self.assertEqual(p["done"], 1200)

    def test_resume_and_torn_line(self):
        reqs = mkreqs(200, 2)
        with open(self.out, "w") as f:
            for r in reqs[:150]:
                f.write(json.dumps({"i": r["i"], "s": r["s"], "t": r["t"], "text": "ans-%d" % r["body"]["seed"], "capped": r["body"]["seed"] % 7 == 0, "tokens": r["body"]["seed"] % 100}) + "\n")
            f.write('{"i": 7, "s": 1, "t": "ta')  # torn last line
        done = bb.load_done(Path(self.out))
        self.assertEqual(len(done), 150); self.assertTrue(Path(self.out).read_bytes().endswith(b"\n"))
        ok, c, fakes = asyncio.run(run(reqs, [{}, {}], self.out, done=done))
        self.assertTrue(ok); self.check_rows(reqs)
        sent = set(s for f in fakes for s in f.seen)
        self.assertFalse(sent & {r["body"]["seed"] for r in reqs[:150]}, "already-done pairs were re-sent")

    def test_straggler_duplication(self):
        reqs = mkreqs(400, 1)
        slow = {reqs[-1]["body"]["seed"], reqs[-2]["body"]["seed"]}
        t0 = time.time()
        # whichever engine gets the last requests first holds them 20 s; the tail duplicates them to the other engine and finishes long before that
        STALLED.clear()
        ok, c, fakes = asyncio.run(run(reqs, [{"slow_keys": slow, "slow_s": 20, "delay": 0.002}, {"slow_keys": slow, "slow_s": 20, "delay": 0.002}], self.out, cap=4, dup_frac=0.02))
        el = time.time() - t0
        self.assertTrue(ok); self.check_rows(reqs)
        self.assertLess(el, 10, "straggler duplication did not cut the tail")
        self.assertGreaterEqual(c.dup_won, 1)

    def test_all_500_gives_error_rows(self):
        reqs = mkreqs(30, 1)
        ok, c, fakes = asyncio.run(run(reqs, [{"always_500": True}], self.out, breaker=10**9))
        self.assertTrue(ok); rs = self.check_rows(reqs, allow_err=30)
        self.assertTrue(all(r.get("error") for r in rs)); self.assertEqual(fakes[0].n, 30 * 4, "exactly 4 attempts per request")

    def test_engine_dies_mid_run(self):
        reqs = mkreqs(500, 1)
        ok, c, fakes = asyncio.run(run(reqs, [{"die_after": 60}, {"delay": 0.02}], self.out))
        self.assertTrue(ok); self.check_rows(reqs)
        self.assertEqual(c.engines["w0/g0"].state, "disabled")

    def test_no_engine_left_is_incomplete(self):
        reqs = mkreqs(20, 1)
        ok, c, fakes = asyncio.run(run(reqs, [{"dead": True}], self.out, boot_timeout=0.3))
        self.assertFalse(ok)
        self.assertFalse(os.path.exists(self.out) and rows(self.out), "no rows without an engine")

    def test_disable_worker_requeues(self):
        reqs = mkreqs(300, 1)

        async def go():
            fakes = [await FakeEngine(delay=0.05).start(), await FakeEngine(delay=0.05).start()]
            engines = [bb.Engine("node", 0, "127.0.0.1", fakes[0].port, 16), bb.Engine("kingbox", 0, "127.0.0.1", fakes[1].port, 16)]
            with open(self.out, "a") as fh:
                c = bb.Coordinator(reqs, len(reqs), 0, fh, bb.HttpTransport(), None, log=lambda *a: None, **FAST)

                async def unfreeze(cc):
                    await asyncio.sleep(0.3); cc.disable_worker("node", "test")
                ok = await c.run(engines, [unfreeze])
            for f in fakes: f.server.close()
            return ok, c
        ok, c = asyncio.run(go())
        self.assertTrue(ok); self.check_rows(reqs)
        self.assertGreater(c.per_worker["kingbox"], c.per_worker["node"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
