#!/usr/bin/env python3
"""AFF-237 R2 privacy publisher (Dec 22 2026).

The queue refresh (sn120-liquid-queue-refresh) writes R2 public/mining.json and public/llms.txt with the
queued rows' uid/hotkey/coldkey/batch hash. This loop runs beside it, without restarting it, and replaces
that pair with the privacy-filtered copy (privacy_filter.enforce_mining / filter_llms):

- It acts only when the pair is settled: both objects were written by the same refresh (their snapshot
  digests pair), and neither changed for SETTLE_S seconds, so the refresh's own readback is long done.
- snapshot_digest is kept as the refresh wrote it, so the pair check of the site pull still holds.
- Before each put it re-reads the object's ETag and skips if the refresh wrote again; the put itself is
  conditional (If-Match), so it can never overwrite a newer refresh write.
- It writes only public/mining.json and public/llms.txt, only when they still carry queued identities,
  and never touches local state. It keeps the previous unfiltered pair under private/aff237-r2-privacy/.
"""
import hashlib, json, os, sys, time
from pathlib import Path

sys.path.insert(0, os.environ.get("AFF237_PRIVACY_DIR", "/home/operator/sn120-liquid-publish"))
import privacy_filter as pf
import boto3
from botocore.exceptions import ClientError

MINING, LLMS = "public/mining.json", "public/llms.txt"
BACKUP = "private/aff237-r2-privacy/"
SETTLE_S = 45
POLL_S = 15
ONCE = "--once" in sys.argv
DRY = "--dry-run" in sys.argv


def log(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *a, flush=True)


def client():
    return boto3.client("s3", endpoint_url=os.environ["SN120_R2_ENDPOINT"],
                        aws_access_key_id=os.environ["SN120_R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["SN120_R2_SECRET_ACCESS_KEY"])


def get(c, b, key):
    r = c.get_object(Bucket=b, Key=key)
    return r["Body"].read(), r["ETag"], r["LastModified"]


def needs_filter_mining(doc):
    return bool(pf.check_mining(doc))


def render_mining(raw):
    doc = json.loads(raw)
    if not needs_filter_mining(doc):
        return None
    pf.enforce_mining(doc)
    if pf.check_mining(doc):
        raise RuntimeError("filtered mining.json still names queued identities")
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def render_llms(raw):
    text = raw.decode("utf-8")
    if not pf.check_llms(text):
        return None
    out = pf.filter_llms(text)
    if pf.check_llms(out):
        raise RuntimeError("filtered llms.txt still names queued identities")
    return out.encode("utf-8")


def put_if_match(c, b, key, data, etag, ctype):
    c.put_object(Bucket=b, Key=key, Body=data, ContentType=ctype, IfMatch=etag)
    back = c.get_object(Bucket=b, Key=key)["Body"].read()
    if hashlib.sha256(back).hexdigest() != hashlib.sha256(data).hexdigest():
        # the refresh may have written again right after us; that is fine, the next pass filters it
        log(key, "readback differs (a newer write followed); will recheck")


def step(c, b):
    m, me, mt = get(c, b, MINING)
    l, le, lt = get(c, b, LLMS)
    md = json.loads(m)
    new_m, new_l = render_mining(m), render_llms(l)
    if new_m is None and new_l is None:
        return "clean"
    digest = md.get("snapshot_digest")
    if not (isinstance(digest, str) and digest.encode() in l):
        return "pair not settled (digests differ)"
    age = time.time() - max(mt.timestamp(), lt.timestamp())
    if age < SETTLE_S:
        return f"pair written {age:.0f}s ago; waiting"
    if DRY:
        return f"dry-run: would filter mining={new_m is not None} llms={new_l is not None}"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    # keep the unfiltered pair privately (latest copy only)
    c.put_object(Bucket=b, Key=BACKUP + "mining.json", Body=m)
    c.put_object(Bucket=b, Key=BACKUP + "llms.txt", Body=l)
    done = []
    for key, raw, etag, new, ctype in ((MINING, m, me, new_m, "application/json"), (LLMS, l, le, new_l, "text/plain; charset=utf-8")):
        if new is None:
            continue
        _, cur, _ = get(c, b, key)
        if cur != etag:
            return "refresh wrote again; retry next pass"
        try:
            put_if_match(c, b, key, new, etag, ctype)
            done.append(key)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("PreconditionFailed", "412"):
                return f"{key}: refresh wrote first; retry next pass"
            raise
    return "filtered " + ", ".join(done) + f" (stamp {stamp})"


def main():
    c, b = client(), os.environ["SN120_R2_BUCKET"]
    last = None
    while True:
        try:
            msg = step(c, b)
        except Exception as e:
            msg = f"error {type(e).__name__}: {str(e)[:160]}"
        if msg != last or msg.startswith("filtered"):
            log(msg)
        last = msg
        if ONCE:
            return
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
