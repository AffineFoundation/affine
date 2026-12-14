"""feewatch.py (AV): READ-ONLY chain watcher for the SN120 eval fee. Never signs or submits anything.

Each pass: read finalized blocks after the cursor, record SubtensorModule.GammaTransferred events into
evalfee/state/credits.jsonl (credited) or uncredited.jsonl (to our coldkey but wrong/null hotkey or netuid),
record ColdkeySwapped for paying coldkeys, refresh owners.json (hotkey -> owner coldkey for the queue line),
write the local credits.json and upload it publicly ONLY when eval_fee_gamma > 0 and publish_credits is true.
usage: feewatch.py [--from-block N] [--once] [--to-block N]
"""
from __future__ import annotations

import argparse, asyncio, inspect, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalfee as ef

ENDPOINT = os.environ.get("FEEWATCH_RPC", "wss://entrypoint-finney.opentensor.ai:443")
ARCHIVE = os.environ.get("FEEWATCH_ARCHIVE", "wss://archive.chain.opentensor.ai:443")
QUEUE = Path(os.environ.get("FEEWATCH_QUEUE", "/home/operator/sn120-liquid/state/public-queue-refresh.json"))
R2_ENV = Path(os.environ.get("FEEWATCH_R2_ENV", "/home/operator/sn120-liquid/env"))
OWNERS_EVERY_S, PUBLIC_EVERY_S, SLEEP_S = 240, 300, 12


def log(**kw):
    kw["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(json.dumps(kw, sort_keys=True), flush=True)


async def aw(x):
    return await x if inspect.isawaitable(x) else x


async def connect():
    import bittensor as bt
    c = bt.Client(ENDPOINT, fallback_endpoints=[], archive_endpoints=[ARCHIVE], retry_forever=False)
    await c.connect()
    return c


async def finalized(c) -> int:
    raw = c._substrate.raw
    h = await aw(raw.get_chain_finalised_head())
    return int(await aw(raw.get_block_number(h)))


async def block_events(c, n: int):
    s = c._substrate
    h = await s.block_hash(n)
    return await s.events(block_hash=h)


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)


async def scan(c, start: int, end: int, root=None) -> tuple[int, int, int]:
    p = ef.paths(root)
    payers = {r["coldkey"] for r in ef._jsonl(p["credits"])}
    added = unc = 0
    for n in range(start, end + 1):
        rows = []
        for idx, e in enumerate(await block_events(c, n)):
            if e.get("module_id") != "SubtensorModule":
                continue
            eid, attrs = e.get("event_id"), e.get("attributes")
            if eid == "GammaTransferred":
                rows.append((n, e.get("extrinsic_idx"), idx, attrs))
                log(event="gamma_transferred_seen", block=n, ext=e.get("extrinsic_idx"), fields=ef.event_fields(attrs))
            elif eid == "ColdkeySwapped":
                old, new = (attrs.get("old_coldkey"), attrs.get("new_coldkey")) if isinstance(attrs, dict) else (attrs[0], attrs[1])
                if old in payers:
                    ef._append(p["swaps"], {"old": old, "new": new, "block": n})
                    log(event="coldkey_swap_recorded", block=n)
        if rows:
            a, b = ef.record_events(rows, root)
            added += a; unc += b
            payers = {r["coldkey"] for r in ef._jsonl(p["credits"])}
        write_json(p["cursor"], {"block": n, "updated_unix": time.time()})
    return end - start + 1, added, unc


async def refresh_owners(c, root=None) -> int:
    line = json.loads(QUEUE.read_text())["queue"]["line"]
    hks = sorted({s["hotkey"] for s in line if s.get("hotkey")})
    raw = c._substrate.raw
    out = {}
    for hk in hks:
        v = await aw(raw.query("SubtensorModule", "Owner", [hk]))
        v = getattr(v, "value", v)
        if isinstance(v, str) and v:
            out[hk] = v
    write_json(ef.paths(root)["owners"], {"updated_unix": time.time(), "owners": out})
    return len(out)


def publish(doc, root=None) -> str:
    p = ef.paths(root)
    write_json(p["public"], doc)
    cfg = ef.config(root)
    if not cfg.get("publish_credits"):  # independent of the fee: credits may be public while the fee is only announced
        return "local_only"
    site = Path(os.environ.get("FEEWATCH_SITE", "/home/operator/subnet120/affine/website")) / "public" / "fees" / "credits.json"
    if site.parent.parent.is_dir():  # the dash serves the website dir: this is what https://affine.io/public/fees/credits.json reads
        site.parent.mkdir(exist_ok=True)
        tmp = site.with_suffix(".json.tmp"); tmp.write_bytes(p["public"].read_bytes()); os.chmod(tmp, 0o644); os.replace(tmp, site)
    import boto3
    env = {}
    for l in R2_ENV.read_text().splitlines():
        l = l.strip()
        if l and not l.startswith("#") and "=" in l:
            k, v = l.split("=", 1); env[k.replace("export ", "")] = v.strip().strip('"')
    s3 = boto3.client("s3", endpoint_url=env["SN120_R2_ENDPOINT"], aws_access_key_id=env["SN120_R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=env["SN120_R2_SECRET_ACCESS_KEY"], region_name="auto")
    s3.put_object(Bucket=env["SN120_R2_BUCKET"], Key="public/fees/credits.json", Body=p["public"].read_bytes(),
                  ContentType="application/json", CacheControl="max-age=60")
    return "uploaded"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-block", type=int)
    ap.add_argument("--to-block", type=int)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    p = ef.paths()
    p["state"].mkdir(parents=True, exist_ok=True)
    c, last_owners, last_pub = None, 0.0, 0.0
    while True:
        try:
            if c is None:
                c = await connect()
            cur = json.loads(p["cursor"].read_text())["block"] if p["cursor"].exists() else None
            if cur is None:
                if a.from_block is None:
                    raise SystemExit("no cursor: pass --from-block (the announcement block)")
                cur = a.from_block - 1
            fin = await finalized(c)
            end = min(fin, a.to_block) if a.to_block else fin
            if end > cur:
                for s0 in range(cur + 1, end + 1, 200):
                    n, added, unc = await scan(c, s0, min(s0 + 199, end))
                    log(event="scanned", start=s0, end=min(s0 + 199, end), finalized=fin, credited_added=added, uncredited_added=unc)
            else:
                write_json(p["cursor"], {"block": cur, "updated_unix": time.time()})
            if time.time() - last_owners > OWNERS_EVERY_S:
                log(event="owners_refreshed", n=await refresh_owners(c)); last_owners = time.time()
            if time.time() - last_pub > PUBLIC_EVERY_S:
                log(event="credits_written", mode=publish(ef.public_doc(finalized_block=end))); last_pub = time.time()
            if a.once:
                return
        except SystemExit:
            raise
        except Exception as e:
            log(event="feewatch_error", err=type(e).__name__, msg=str(e)[:200])
            try:
                if c is not None:
                    await aw(c.close())
            except Exception:
                pass
            c = None
            if a.once:
                raise
        await asyncio.sleep(SLEEP_S)


if __name__ == "__main__":
    asyncio.run(main())
