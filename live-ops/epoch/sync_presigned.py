#!/usr/bin/env python3
"""Mirror public R2 presigned/epoch_* sealed envelopes to the affine.io website dir (read-only on R2)."""
import sys, os, json
from pathlib import Path
sys.path.insert(0, "/home/operator/sn120-liquid/epoch/pkg")
from sn120_epoch import config as cfgmod, channel1_intake as ci
from sn120_epoch.util import read_json
import boto3
from botocore.config import Config
SITE = Path("/home/operator/subnet120/affine/website")
cfg = cfgmod.load("/home/operator/sn120-liquid/epoch/epoch_config.json"); i = cfg["intake"]
priv = read_json(i["private_r2_credentials"])
env = ci._parse_env_file(Path(i["public_r2_env"]))
ep = str(i.get("public_r2_endpoint") or env.get("R2_ENDPOINT") or priv.get("R2_ENDPOINT"))
c = boto3.client("s3", endpoint_url=ep, aws_access_key_id=env["R2_ACCESS_KEY_ID"], aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"], region_name="auto", config=Config(signature_version="s3v4"))
b = i["public_r2_bucket"]
prefixes = sys.argv[1:] or ["presigned/"]
n = 0; wrote = 0
for pfx in prefixes:
    tok = None
    while True:
        kw = {"Bucket": b, "Prefix": pfx}
        if tok: kw["ContinuationToken"] = tok
        r = c.list_objects_v2(**kw)
        for o in r.get("Contents", []):
            k = o["Key"]
            if not k.endswith(".json") or ".." in k: continue
            n += 1
            dst = SITE / k
            if dst.exists() and dst.stat().st_size == o["Size"] and dst.stat().st_mtime >= o["LastModified"].timestamp():
                continue
            body = c.get_object(Bucket=b, Key=k)["Body"].read()
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp"); tmp.write_bytes(body); os.chmod(tmp, 0o644); os.replace(tmp, dst); wrote += 1
        if not r.get("IsTruncated"): break
        tok = r["NextContinuationToken"]
print(json.dumps({"seen": n, "written": wrote}))
