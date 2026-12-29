#!/usr/bin/env python3
"""Signed read links for every past SN120 king head (folded weights), written to <site>/public/kings/.

One run: for each folded head in public/mining.json, load its manifest (public/heads/<id>.json, ids checked by
HeadManifest), look up every weight file in the store (size; a missing file marks the head missing) and sign a GET
link. Writes public/kings/read_links-<head8>.json (same schema as public/read_links.json) and public/kings/index.json.
--verify also hashes the stored files (sha256) and records the result in state/kings-verify.json.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
sys.path.insert(0, "/home/const/affine/v2")
sys.path.insert(0, "/home/const/affine/v2/site")
from sn120_v2.r2 import R2Store
from pull import read_links, store_env
from sn120_v2.types import HeadManifest

STATE = Path("/home/const/sn120-liquid-publish/state/kings-verify.json")

def iso(t): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))

def atomic(path: Path, data: str):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(data); os.chmod(tmp, 0o644); os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="/home/const/subnet120/affine/website")
    ap.add_argument("--ttl-s", type=int, default=86400)
    ap.add_argument("--verify", default="", help="'small' hashes files under 200 MB; 'all' hashes everything; a head8 list (comma) hashes all files of those heads")
    a = ap.parse_args()
    pub = Path(a.site) / "public"; out = pub / "kings"; out.mkdir(exist_ok=True)
    store = R2Store.from_env(store_env(os.environ))
    mining = json.loads((pub / "mining.json").read_text())
    uid_of = {k["round_id"]: k.get("uid") for k in mining.get("kings", [])}
    for h in mining.get("history", []):
        c = h.get("confirmation") or {}
        if c.get("pending_round_id") and c.get("pending_uid") is not None:
            uid_of.setdefault(c["pending_round_id"], c["pending_uid"])
    current = json.loads((pub / "head.json").read_text())["head"]["version_id"]
    try:
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
    except ValueError:
        state = {}
    now = int(time.time()); rows = []
    from sn120_v2.headchain import with_start
    from functools import lru_cache
    class Cached:
        size=staticmethod(lru_cache(None)(store.size))
        presign_get=staticmethod(lru_cache(None)(store.presign_get))
        get=staticmethod(lru_cache(None)(store.get))
    chain=json.loads((pub/'head_chain.json').read_bytes())
    if chain.get('head_version_id')!=current or 'steps' not in chain:
        raise RuntimeError('waiting for committed release')
    parts={s['version_id']:j for j,s in enumerate(chain['steps'])}
    legacy=[]
    for old in reversed(json.loads((STATE.parent/'legacy-kings.json').read_bytes())['kings']):
        legacy.append(json.loads((pub/'heads'/(old['head_version_id']+'.json')).read_bytes())['head'])
        uid_of[old['round_id']]=old['uid']
    for h in [x for x in legacy+mining["heads"] if x.get("folded")]:
        vid = h["version_id"]; h8 = vid[:8]
        row = {"uid": uid_of.get(h["round_id"]), "round_id": h["round_id"], "head_version_id": vid,
               "crowned_at": iso(h["applied_at"]), "form": "merged (folded full model, bf16 safetensors)", "current": vid == current}
        try:
            manifest = HeadManifest.from_json((pub / "heads" / (vid + ".json")).read_bytes())
            sub=None
            if vid in parts:
                sub=with_start(dict(chain,head_version_id=vid,steps=chain['steps'][:parts[vid]+1]))
                row["uid"]=sub['steps'][-1]['loras'][0]['miner_uid']
            links = read_links(Cached(), manifest, a.ttl_s, now,sub)
            if not links['base']:
                row['form']='checkpoint plus winning adapters'
                row['chain']='https://affine.io/public/head_chain.json'
                row['files']=sum(len(g['files']) for g in links['chain_loras'])
                row['bytes']=sum(g['bytes'] for g in links['chain_loras'])
                row['links']='https://affine.io/public/kings/read_links-%s.json'%h8
                row['available']=True
                atomic(out/('read_links-%s.json'%h8),json.dumps(links))
                rows.append(row)
                continue
            links["uid"], links["round_id"], links["crowned_at"] = row["uid"], h["round_id"], row["crowned_at"]
            files = links["base"]["files"] + [f for l in links["loras"] for f in l["files"]]
            want = a.verify
            for f in files:  # the fp32 master is not hashed here (needed only to check a fold)
                k = f["key"]
                do = want == "all" or (want == "small" and f["size"] < 200 << 20) or (want and h8 in want.split(","))
                if do and state.get(k, {}).get("size") != f["size"]:
                    got = store.sha256(k)
                    state[k] = {"size": f["size"], "sha256": got, "ok": got == f["sha256"], "at": iso(int(time.time()))}
                    atomic(STATE, json.dumps(state, indent=1))
                    print("hash", h8, f["name"], "ok" if got == f["sha256"] else "MISMATCH", flush=True)
            v = [state.get(f["key"]) for f in files]
            row["sha256_checked_files"] = sum(1 for x in v if x and x["size"] and x["ok"])
            row["sha256_mismatch_files"] = sum(1 for x in v if x and not x["ok"])
            row["files"] = len(files); row["bytes"] = links["base"]["bytes"]
            row["links"] = "https://affine.io/public/kings/read_links-%s.json" % h8
            row["available"] = True
            atomic(out / ("read_links-%s.json" % h8), json.dumps(links, indent=1))
        except KeyError as e:
            row["available"] = False; row["missing"] = "a weight file is not in the store: %s" % e
        except Exception as e:
            row["available"] = False; row["missing"] = "%s: %s" % (type(e).__name__, str(e)[:200])
            traceback.print_exc()
        rows.append(row)
    idx = {"schema": "sn120-v2-kings-index-1", "generated_at": now, "expires_at": now + a.ttl_s, "ttl_s": a.ttl_s,
           "how": "Each available king has a link file in the same format as /public/read_links.json: signed GET urls with the sha256 and size of every file. "
                  "When base is null, use the checkpoint and chain_loras to rebuild the requested head. "
                  "Links are signed again every 10 minutes and work until expires_at.",
           "kings": rows[::-1]}
    import fcntl
    with open(STATE.parent / "kings-index.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        batch_state = Path("/home/const/sn120-liquid/sync/king_batches.json")
        try:
            batches = json.loads(batch_state.read_text()) if batch_state.exists() else {}
        except (OSError, ValueError):
            traceback.print_exc()
            batches = {}
        for row in idx["kings"]:
            vid = row["head_version_id"]
            entry = batches.get(vid)
            if entry and (out / vid / "batch.json").is_file():
                row["batch"] = entry["batch"]
                row["sync_round"] = entry["sync_round"]
        atomic(out / "index.json", json.dumps(idx, indent=1))
    print("kings", sum(r["available"] for r in rows), "available of", len(rows))

if __name__ == "__main__":
    main()
