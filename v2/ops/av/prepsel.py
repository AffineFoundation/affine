"""prepq.py: repoint.py variant that prepares into a staging dir, counts uid-hk keys already prepared in seats/ (any -rN) as done,
and skips seats whose batch changed after judging only via judged set. usage same as repoint.py.
Original repoint: seatrun.py for a NEW head (Validator, Dec 9). usage: repoint.py MINING_JSON SEATS_DIR N [snapshot_id]
Same as seatrun prepare, but reads a given mining.json (dry store or the live one), writes to SEATS_DIR,
skips seats that already have a result, and sets king_mode=bank with /root/liq/kingbank/<head8>.json.
Original seatrun doc:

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
sys.path.insert(0, os.environ.get("EVALFEE_CODE", "/home/operator/sn120-liquid/evalfee"))
import evalfee as _EF  # eval fee gate (stdlib only); eval_fee_gamma=0 in evalfee/config.json = off, nothing written

ROOT = Path("/home/operator/sn120-liquid")
SEATS = Path(sys.argv[2]); SECRET = Path(os.environ.get("REPOINT_SECRET", str(ROOT / "secret")))
CONTRACT = SEATS / "fleet-mining.json"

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
    n = int(sys.argv[3])
    SEATS.mkdir(mode=0o700, parents=True, exist_ok=True)
    src = sys.argv[1]
    raw_public = urllib.request.urlopen(src, timeout=60).read() if src.startswith("http") else Path(src).read_bytes()
    (SEATS / "public-mining.json").write_bytes(raw_public)
    pub = Contract.load(str(SEATS / "public-mining.json"))
    params = dataclasses.replace(Params.from_public_dict(pub.doc["params"]), eval_merged=True)
    c = Contract(dataclasses.replace(pub, params=params).doc, params, pub.manifest)
    contract = json.loads(canonical_json(c.doc))
    CONTRACT.write_bytes(canonical_json(c.doc) + b"\n")
    head = c.head.version_id
    n_tasks = int(params.n_tasks)
    client, bucket = s3()
    snap_id = sys.argv[4] if len(sys.argv) > 4 else contract["irt_snapshot_id"]
    snap_path = ROOT / "irt" / f"{snap_id}.json"
    if not snap_path.exists():
        snap_path.parent.mkdir(exist_ok=True)
        snap_path.write_bytes(client.get_object(Bucket=bucket, Key=f"public/irt/{snap_id}.json")["Body"].read())
    snapshot = json.loads(snap_path.read_text())
    salt = salt_for(head)
    seed = hashlib.sha256(f"liquid-sched|{head}|{salt}".encode()).hexdigest()
    draw = draw_from_snapshot(snapshot, seed, n_tasks)
    schedule = shared_schedule(draw.task_ids, head)
    REF = json.loads(Path(os.environ.get("REPOINT_REF", str(ROOT / "seats/61-5HRkyvkS-e96bd191/job.template.json"))).read_text())
    assert REF["king_mode"] == "bank" and REF["decision"]["preset"] == "prod"
    queue = json.loads((ROOT / "state" / "public-queue-refresh.json").read_text())["queue"]["line"]
    SEATS.mkdir(mode=0o700, exist_ok=True)
    done = {p.name for p in SEATS.iterdir()} | {p.name for p in (ROOT / "seats").iterdir()}
    import tarfile
    judged = set()  # uid-hk8 with a final liquid record (win/lost/invalid/no_decision) on any head: their turn is served
    for r in (ROOT / "results").iterdir():
        t = r / "seat.tgz"
        if r.name.startswith(("_", "c")) or not t.exists(): continue
        try:
            with tarfile.open(t) as tf:
                m = next(x for x in tf.getmembers() if x.name.endswith("record.json"))
                st = json.loads(tf.extractfile(m).read()).get("status")
        except Exception:
            continue
        if st not in (None, "infra"):
            judged.add("-".join(r.name.split("-")[:2]))
    judged = set(); SEL = set(json.loads(Path(os.environ["SELECT"]).read_text()))
    made = []
    for s in queue:
        if len(made) >= n: break
        if not s.get("file_valid") or s.get("held"): continue
        sid = f"{s['uid']}-{s['hotkey'][:8]}-{s['batch_sha256'][:8]}"
        if sid not in SEL: continue
        if sid in done or f"{s['uid']}-{s['hotkey'][:8]}" in judged: continue
        try:
            raw = client.get_object(Bucket=bucket, Key=f"private/ff/v1/miners/{s['hotkey']}/batch.json")["Body"].read()
        except Exception as exc:
            print(sid, "fetch_error", type(exc).__name__); continue
        if hashlib.sha256(raw).hexdigest() != s["batch_sha256"]:
            print(sid, "sha_mismatch (file changed since check)"); continue
        if os.environ.get("FREE_REEVAL") == "1":
            _fee_ok, _fee_st = True, "free one-time carry-forward re-eval (superseded passer; Jacob 2026-12-11)"
        else:
            _fee_ok, _fee_st = _EF.gate(s, sid)  # after the sha check, before the seat dir: charge only what will run
        if not _fee_ok:
            print(sid, "fee_unpaid (skipped, keeps its place)"); continue
        d = SEATS / sid; d.mkdir(mode=0o700)
        (d / "batch.json").write_bytes(raw); os.chmod(d / "batch.json", 0o600)
        job = Job(contract, f"seat-{sid}", s["hotkey"], int(s["uid"]), int(s["registration_block"]), s["batch_sha256"],
                  "WORK/batch.json", draw.round_seed, seed, irt_snapshot=None, irt_snapshot_path="WORK/irt.json",
                  decision=DecisionSettings(preset="pooled"), king_mode="own", serve_mode="merged",
                  task_schedule=schedule, pod_id="PODID", vllm_version="0.32.0", worker_affinity="PODID:GPUIDX")
        jd = job.to_dict()
        # liquid bank-mode conversion: copy the live seats' execution fields (prod preset, single slot, no pod schedule)
        for k in ("decision", "pod_id", "task_schedule", "vgpu", "schedule_salt_mode", "king_pool_estimator", "king_pool_path", "king_pool_sha256"):
            jd[k] = REF[k]
        jd["king_mode"], jd["king_bank_path"] = "bank", f"/root/liq/kingbank/{head[:8]}.json"
        Job.from_json(json.dumps(jd).replace("WORK/", "/tmp/WORK/").replace("PODID", "h-1").replace("GPUIDX", "0").encode())  # validates
        (d / "job.template.json").write_text(json.dumps(jd, sort_keys=True))
        (d / "seat.json").write_text(json.dumps({"seat": sid, "uid": s["uid"], "hotkey": s["hotkey"], "position": s["position"],
                                                 "registration_block": s["registration_block"], "batch_sha256": s["batch_sha256"],
                                                 "head": head, "irt_snapshot_id": snap_id, "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        made.append(sid); print(sid, "prepared")
    print("prepared", len(made))

if __name__ == "__main__":
    main()
