"""Minimal SN120 liquid seat driver on AV (interim, until liquid.net run is wired).

prepare: next N valid queued seats -> private batch bytes (R2, AV only) + prod-exact Job (salted shared order).
Never prints secrets, salts or seeds.
"""
import hashlib, json, os, secrets, sys, time
from pathlib import Path
sys.path.insert(0, os.environ.get("SN120_CODE", "/home/operator/sn120-liquid/code") + "/v2")
import boto3
from sn120_v2.liquid.schema import Job
from sn120_v2.liquid.decide import DecisionSettings
from sn120_v2.irt import draw_from_snapshot
from sn120_v2.liquid.pooled import shared_schedule
from sn120_v2.replicate import Contract
from sn120_v2.params import Params
from sn120_v2.canonical import canonical_json
import dataclasses, urllib.request

ROOT = Path("/home/operator/sn120-liquid")
SEATS = ROOT / "seats"; SECRET = ROOT / "secret"
CONTRACT = ROOT / "fleet-mining.json"

def env(path):
    d = {}
    for l in open(path):
        l = l.strip()
        if l and not l.startswith("#") and "=" in l:
            k, v = l.split("=", 1); d[k.replace("export ", "")] = v.strip().strip('"')
    return d

def s3():
    e = env(ROOT / "env")
    return boto3.client("s3", endpoint_url=e["SN120_R2_ENDPOINT"], aws_access_key_id=e["SN120_R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=e["SN120_R2_SECRET_ACCESS_KEY"], region_name="auto"), e["SN120_R2_BUCKET"]

def salt_for(head):
    SECRET.mkdir(mode=0o700, exist_ok=True)
    p = SECRET / f"salt-{head}.hex"
    if not p.exists():
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_hex(32).encode()); os.close(fd)
    return p.read_text().strip()

def main():
    n = int(sys.argv[2])
    raw_public = urllib.request.urlopen("https://affine.io/mining.json", timeout=60).read()
    (ROOT / "public-mining.json").write_bytes(raw_public)
    pub = Contract.load(str(ROOT / "public-mining.json"))
    params = dataclasses.replace(Params.from_public_dict(pub.doc["params"]), eval_merged=True)
    c = Contract(dataclasses.replace(pub, params=params).doc, params, pub.manifest)
    contract = json.loads(canonical_json(c.doc))
    CONTRACT.write_bytes(canonical_json(c.doc) + b"\n")
    head = c.head.version_id
    n_tasks = int(params.n_tasks)
    client, bucket = s3()
    snap_id = sys.argv[3] if len(sys.argv) > 3 else contract["irt_snapshot_id"]
    snap_path = ROOT / "irt" / f"{snap_id}.json"
    if not snap_path.exists():
        snap_path.parent.mkdir(exist_ok=True)
        snap_path.write_bytes(client.get_object(Bucket=bucket, Key=f"public/irt/{snap_id}.json")["Body"].read())
    snapshot = json.loads(snap_path.read_text())
    salt = salt_for(head)
    seed = hashlib.sha256(f"liquid-sched|{head}|{salt}".encode()).hexdigest()
    draw = draw_from_snapshot(snapshot, seed, n_tasks)
    schedule = shared_schedule(draw.task_ids, head)
    queue = json.loads((ROOT / "state" / "public-queue-refresh.json").read_text())["queue"]["line"]
    SEATS.mkdir(mode=0o700, exist_ok=True)
    done = {p.name for p in SEATS.iterdir()}
    made = []
    for s in queue:
        if len(made) >= n: break
        if not s.get("file_valid") or s.get("held"): continue
        sid = f"{s['uid']}-{s['hotkey'][:8]}-{s['batch_sha256'][:8]}"
        if sid in done: continue
        try:
            raw = client.get_object(Bucket=bucket, Key=f"private/ff/v1/miners/{s['hotkey']}/batch.json")["Body"].read()
        except Exception as exc:
            print(sid, "fetch_error", type(exc).__name__); continue
        if hashlib.sha256(raw).hexdigest() != s["batch_sha256"]:
            print(sid, "sha_mismatch (file changed since check)"); continue
        d = SEATS / sid; d.mkdir(mode=0o700)
        (d / "batch.json").write_bytes(raw); os.chmod(d / "batch.json", 0o600)
        job = Job(contract, f"seat-{sid}", s["hotkey"], int(s["uid"]), int(s["registration_block"]), s["batch_sha256"],
                  "WORK/batch.json", draw.round_seed, seed, irt_snapshot=None, irt_snapshot_path="WORK/irt.json",
                  decision=DecisionSettings(preset="pooled"), king_mode="own", serve_mode="merged",
                  task_schedule=schedule, pod_id="PODID", vllm_version="0.32.0", worker_affinity="PODID:GPUIDX")
        (d / "job.template.json").write_text(json.dumps(job.to_dict(), sort_keys=True))
        (d / "seat.json").write_text(json.dumps({"seat": sid, "uid": s["uid"], "hotkey": s["hotkey"], "position": s["position"],
                                                 "registration_block": s["registration_block"], "batch_sha256": s["batch_sha256"],
                                                 "head": head, "irt_snapshot_id": snap_id, "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        made.append(sid); print(sid, "prepared")
    print("prepared", len(made))

if __name__ == "__main__":
    main()
