"""SWE grade relay: keeps the Cathedral key OFF the GPU pods.

Server (trusted host only: the validator host; CONST_KEY in env, never logged):
    python -m swe_env.relay serve --refs swe_grade_refs_v1.jsonl.gz --port 18120          # binds 127.0.0.1 only
Pods reach it through the ssh session AV already holds (ssh -R 18120:127.0.0.1:18120 pod), so a pod gets a
localhost URL and no secret. The relay grades only (row_sha256 in the public refs, patch <= 200 kB) and returns
{reward, reason, outcome}; it cannot run arbitrary images or commands.

Client: SweScorer uses it when SN120_SWE_RELAY=http://127.0.0.1:18120 is set (see scorer.SweScorer._relay).
"""
from __future__ import annotations
import argparse, asyncio, gzip, json, os, time
import aiohttp
from aiohttp import web

MAX_PATCH = 200_000


def make_app(refs_path: str, concurrency: int) -> web.Application:
    from .swegrade import Rooms, grade
    op = gzip.open if refs_path.endswith(".gz") else open
    refs = {r["row_sha256"]: r for r in map(json.loads, op(refs_path, "rt"))}
    sem = asyncio.Semaphore(concurrency)
    state = {"rooms": None, "n": 0, "busy": 0}

    async def on_start(app):
        state["rooms"] = Rooms(concurrency)

    async def on_stop(app):
        await state["rooms"].close()

    async def health(req):
        return web.json_response({"ok": True, "refs": len(refs), "graded": state["n"], "busy": state["busy"]})

    async def grade_h(req):
        try:
            body = await req.json()
            sha, patch = str(body["row_sha256"]), str(body["patch"])
        except Exception:
            return web.json_response({"error": "bad_request"}, status=400)
        ref = refs.get(sha)
        if ref is None:
            return web.json_response({"error": "unknown_row"}, status=404)
        if len(patch) > MAX_PATCH:
            return web.json_response({"reward": 0.0, "reason": "patch_too_large", "outcome": "F"})
        async with sem:
            state["busy"] += 1
            try:
                r = await grade(state["rooms"], dict(ref, id=ref["instance_id"]), patch, "sn120-swe-relay")
            finally:
                state["busy"] -= 1
        state["n"] += 1
        return web.json_response({"reward": r.get("reward", 0.0), "reason": r.get("reason"), "outcome": r.get("outcome")})

    app = web.Application(client_max_size=MAX_PATCH * 2)
    app.router.add_get("/health", health)
    app.router.add_post("/grade", grade_h)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)
    return app


def client(url: str, timeout_s: float = 1800.0):
    """async (ref, patch) -> dict, for SweScorer(grader=...). Raises on transport errors (-> E after scorer's handling)."""
    session_box = {}

    async def g(ref, patch):
        s = session_box.get("s")
        if s is None or s.closed:
            s = session_box["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s))
        async with s.post(url.rstrip("/") + "/grade", json={"row_sha256": ref["row_sha256"], "patch": patch}) as r:
            if r.status != 200:
                raise RuntimeError(f"relay {r.status}")
            return await r.json()
    g.session_box = session_box
    return g


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--refs", required=True); s.add_argument("--port", type=int, default=18120)
    s.add_argument("--concurrency", type=int, default=256)
    a = ap.parse_args()
    if not os.environ.get("CONST_KEY"):
        raise SystemExit("CONST_KEY missing: run the relay only on a trusted host")
    web.run_app(make_app(a.refs, a.concurrency), host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
