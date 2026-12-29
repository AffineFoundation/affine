#!/usr/bin/env python3
"""Publish synchronous-round results into the continuous ledger and the public head chain.

Runs on the validator. The sync eval server runs on the GPU pod and writes, for every
promotion, <work>/promotions/<round>/publish_bundle.json plus the folded head manifest.

For each finished sync round this tool:
  * records every scored candidate in continuous live/scores.db (jobs + scores), so the
    public result history continues;
  * for a live-folded promotion, installs the new head manifest into live/heads/<version>,
    stages the winning adapter on the pod where publish_shard.py expects it
    (/root/liq/continuous/<run_id>/<job>/store/...), marks the winner crowned and moves
    head.version, then lets the existing release_head.py / continuous_public.py /
    head_snapshot.py publishers push R2, head_chain.json and head-snapshot.json.

--dry-run never writes continuous state and never contacts R2: it builds the same records
under --dry-run-dir and validates the resulting head chain offline.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path


def log(**kw):
    kw.setdefault("at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(json.dumps(kw, sort_keys=True), flush=True)


def outcome_strings(rollouts: Path) -> dict[str, str]:
    per: dict[str, dict[int, str]] = {}
    if not rollouts.is_file():
        return {}
    for line in rollouts.read_text().splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        per.setdefault(o["model_id"], {})[int(o["task_idx"]) * 1000 + int(o["sample_idx"])] = str(o["code"])
    return {m: "".join(v[k] for k in sorted(v)) for m, v in per.items()}


class Pod:
    def __init__(self, ssh_args: list[str] | None, local: bool):
        self.ssh_args = ssh_args or []
        self.local = local

    def run(self, cmd: str, input_bytes: bytes | None = None, timeout: int = 600) -> bytes:
        argv = ["bash", "-c", cmd] if self.local else ["ssh", "-o", "BatchMode=yes", *self.ssh_args, cmd]
        return subprocess.run(argv, input=input_bytes, capture_output=True, check=True, timeout=timeout).stdout

    def read(self, path: str) -> bytes:
        return self.run(f"cat {path}")

    def exists(self, path: str) -> bool:
        try:
            self.run(f"test -e {path}")
            return True
        except subprocess.CalledProcessError:
            return False


def finished_rounds(db: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT round_id, head_version_id, status, started_at, finished_at, report_json FROM rounds ORDER BY started_at")]
    con.close()
    return [r for r in rows if str(r["status"]).lower() == "completed" and r["report_json"]]


def submission_id(cand: dict) -> str:
    return Path(cand["job_dir"]).name


def build_round_records(pod: Pod, work: str, rnd: dict, queue_meta) -> dict:
    report = json.loads(rnd["report_json"])
    rid = rnd["round_id"]
    codes = outcome_strings_from_pod(pod, f"{work}/rounds/{rid}/rollouts.jsonl")
    scoring = report.get("scoring") or {}
    king = scoring.get("king") or {}
    king_codes = codes.get(king.get("model_id") or "null", codes.get("null", ""))
    winner = scoring.get("winner") if isinstance(scoring.get("winner"), dict) else None
    promoted = bool(scoring.get("promoted"))
    promo = report.get("promotion") or {}
    accepted = {c["model_id"] if "model_id" in c else None: c for c in report["intake"]["accepted"]}
    by_hotkey_batch = {}
    for c in report["intake"]["accepted"]:
        by_hotkey_batch[(c["hotkey"], c["batch_sha256"])] = c
    records = []
    for m in scoring.get("models") or []:
        cand = next((c for c in report["intake"]["accepted"]
                     if f"cand_{c['hotkey'][:10]}_{c['batch_sha256'][:10]}" == m.get("model_id")), None)
        if cand is None:
            continue
        sid = submission_id(cand)
        is_winner = winner is not None and m.get("model_id") == winner.get("model_id")
        records.append({
            "submission_id": sid,
            "hotkey": m.get("hotkey"),
            "uid": m.get("uid"),
            "model_id": m.get("model_id"),
            "delta": float(m.get("delta") or 0.0),
            "variance": float(m.get("se") or 0.0) ** 2,
            "king": king_codes,
            "challenger": codes.get(m.get("model_id"), ""),
            "draw": report.get("round_seed"),
            "parent": rnd["head_version_id"],
            "crowned": bool(is_winner and promoted and promo.get("mode") == "live_folded"),
            "batch_sha256": cand["batch_sha256"],
        })
    bundle = None
    if promo.get("mode") == "live_folded":
        bundle = json.loads(pod.read(f"{work}/promotions/{rid}/publish_bundle.json"))
    return {"round_id": rid, "records": records, "bundle": bundle, "promotion": promo,
            "entropy_block": report.get("entropy_block"), "entropy_block_hash": report.get("entropy_block_hash")}


def outcome_strings_from_pod(pod: Pod, path: str) -> dict[str, str]:
    per: dict[str, dict[int, str]] = {}
    try:
        data = pod.read(path).decode()
    except subprocess.CalledProcessError:
        return {}
    for line in data.splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        per.setdefault(o["model_id"], {})[int(o["task_idx"]) * 1000 + int(o["sample_idx"])] = str(o["code"])
    return {m: "".join(v[k] for k in sorted(v)) for m, v in per.items()}


def commitment_meta(live: Path, sid: str, queue: Path | None) -> tuple[dict, str | None, str | None]:
    src = live / "inbox" / sid
    meta = {}
    if (src / "commitment.json").is_file():
        meta = json.loads((src / "commitment.json").read_bytes())
    elif queue and (queue / sid / "commitment.json").is_file():
        meta = json.loads((queue / sid / "commitment.json").read_bytes())
    return meta, str(src) if src.is_dir() else None, None


def stage_adapter_on_pod(pod: Pod, run_id: str, job: str, bundle: dict, dry_root: str | None) -> str:
    lora = bundle["candidate"]
    base = f"/root/liq/continuous/{run_id}/{job}" if dry_root is None else f"{dry_root}/pod/continuous/{run_id}/{job}"
    dest = f"{base}/store/sync/{lora}"
    src = bundle["adapter_path"]
    pod.run(f"mkdir -p {dest} && cp -L {src}/adapter_config.json {src}/adapter_model.safetensors {src}/train_report.json {dest}/ && "
            f"chmod -R go-rwx {base}")
    result = {"candidate": lora, "parent": bundle["parent"], "adapter_dir": dest,
              "artifact": {"lora_hash": lora, "files": bundle["adapter_files"], "rank": bundle["rank"],
                            "head_version_id": bundle["parent"]}}
    pod.run(f"cat > {base}/result.json", input_bytes=json.dumps(result).encode())
    return dest


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True))
    os.replace(tmp, path)


def apply_round(args, pod: Pod, live: Path, built: dict, state: dict) -> None:
    rid = built["round_id"]
    dry = args.dry_run
    target_live = Path(args.dry_run_dir) / "live" if dry else live
    db_path = target_live / "scores.db"
    bundle = built["bundle"]
    winner_sid = None
    if bundle is not None:
        for rec in built["records"]:
            if rec["crowned"]:
                winner_sid = rec["submission_id"]
        if winner_sid is None:
            raise RuntimeError(f"{rid}: folded promotion without crowned winner record")
        if bundle["parent"] != current_head(db_path):
            raise RuntimeError(f"{rid}: bundle parent {bundle['parent'][:12]} != ledger head {current_head(db_path)[:12]}")
        stage_adapter_on_pod(pod, args.run_id, winner_sid, bundle, str(Path(args.dry_run_dir)) if dry else None)
        manifest = bundle["head"]
        if manifest["head"]["version_id"] != bundle["version"]:
            raise RuntimeError("bundle head manifest mismatch")
        write_json(target_live / "heads" / bundle["version"], manifest)
    db = sqlite3.connect(db_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        for rec in built["records"]:
            sid = rec["submission_id"]
            meta, source, _ = commitment_meta(live, sid, Path(args.queue) if args.queue else None)
            row = db.execute("SELECT commitment, block, source FROM jobs WHERE id=?", (sid,)).fetchone()
            if row:
                commitment, block, source = row
            else:
                block = meta.get("block")
                commitment = f"sn120:{meta.get('channel', 1)}:{block}:{rec['hotkey']}:{rec['batch_sha256']}"
                db.execute("INSERT INTO jobs(id, commitment, hotkey, block, source, parent, gpu, status) VALUES (?,?,?,?,?,?,NULL,'done')",
                           (sid, commitment, rec["hotkey"], block, source, rec["parent"]))
            folder = target_live / "jobs" / sid
            folder.mkdir(parents=True, exist_ok=True)
            receipt = dict(meta)
            receipt.setdefault("uid", rec["uid"])
            receipt.setdefault("hotkey", rec["hotkey"])
            if not (folder / "receipt.json").exists() or dry:
                write_json(folder / "receipt.json", receipt)
            crowned = rec["crowned"]
            candidate = bundle["version"] if crowned else rec["model_id"]
            result = {"candidate": bundle["candidate"] if crowned else rec["model_id"], "parent": rec["parent"],
                      "hotkey": rec["hotkey"], "sync_round": rid}
            if crowned:
                result["artifact"] = {"lora_hash": bundle["candidate"], "files": bundle["adapter_files"],
                                      "rank": bundle["rank"], "head_version_id": bundle["parent"]}
            write_json(folder / "result.json", result)
            prior = db.execute("SELECT crowned FROM scores WHERE commitment=?", (commitment,)).fetchone()
            if prior is not None:
                # Shadow replays can reuse submissions continuous already scored. Never crown twice,
                # but a promotion must still be recorded or the head chain loses its winner.
                if crowned and not prior[0]:
                    db.execute("UPDATE scores SET crowned=1, candidate=?, parent=? WHERE commitment=?",
                               (candidate, rec["parent"], commitment))
                elif crowned and prior[0]:
                    raise RuntimeError(f"{sid[:12]} already crowned")
                continue
            db.execute("INSERT INTO scores(commitment, hotkey, parent, candidate, delta, variance, crowned, king, challenger, draw)"
                       " VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (commitment, rec["hotkey"], rec["parent"], candidate, rec["delta"], rec["variance"],
                        1 if crowned else 0, rec["king"], rec["challenger"], rec["draw"] or ""))
            db.execute("UPDATE jobs SET status='done', gpu=NULL WHERE id=?", (sid,))
        if bundle is not None:
            db.execute("UPDATE head SET version=? WHERE id=1", (bundle["version"],))
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    state["published_rounds"].append(rid)
    log(event="round_recorded", round=rid, dry_run=dry, scored=len(built["records"]),
        promoted=bundle is not None, head=(bundle or {}).get("version"))


def current_head(db_path: Path) -> str:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    v = db.execute("SELECT version FROM head").fetchone()[0]
    db.close()
    return v


def prepare_dry_ledger(args, live: Path) -> None:
    target = Path(args.dry_run_dir) / "live"
    if (target / "scores.db").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(f"file:{live}/scores.db?mode=ro", uri=True)
    dst = sqlite3.connect(target / "scores.db")
    src.backup(dst)
    dst.close()
    src.close()
    shutil.copytree(live / "heads", target / "heads", dirs_exist_ok=True)
    for j in (live / "jobs").iterdir():
        d = target / "jobs" / j.name
        d.mkdir(parents=True, exist_ok=True)
        for name in ("result.json", "receipt.json"):
            if (j / name).is_file():
                shutil.copy2(j / name, d / name)
    shutil.copy2(live / "start.json", target / "start.json")
    (target / "jobs").mkdir(exist_ok=True)


def verify_chain(args, live_dir: Path) -> dict:
    """Rebuild the winner chain exactly as publish_weights.build does, offline."""
    sys.path[:0] = [str(Path.home() / "affine/v2"), str(Path.home() / "affine/v2/site")]
    from sn120_v2 import headchain as hc
    from sn120_v2.canonical import manifest_digest
    from sn120_v2.types import HeadManifest
    db = sqlite3.connect(f"file:{live_dir}/scores.db?mode=ro", uri=True)
    vid = db.execute("select version from head").fetchone()[0]
    winners = dict(db.execute("select s.candidate,j.id from scores s join jobs j using(commitment) where crowned=1"))
    db.close()

    def manifest(v):
        m = HeadManifest.from_json((live_dir / "heads" / v).read_bytes())
        if m.head.version_id != v or not m.head.folded or m.lora_files:
            raise ValueError("unexpected head")
        return m
    ms = [manifest(vid)]
    while ms[-1].head.version_id in winners:
        ms.append(manifest(ms[-1].head.parent_version_id))
    ms.reverse()
    if ms[0].head.version_id != json.load(open(live_dir / "start.json"))["genesis"]:
        raise ValueError("missing winner")
    steps = []
    for m in ms[1:]:
        h = m.head
        folder = live_dir / "jobs" / winners[h.version_id]
        result = json.loads((folder / "result.json").read_bytes())
        a = result["artifact"]
        i = a["lora_hash"]
        if not (result["candidate"] == i == h.round_id == manifest_digest(a["files"]) and
                result["parent"] == h.parent_version_id == a["head_version_id"]):
            raise ValueError("winner manifest mismatch")
        uid = json.loads((folder / "receipt.json").read_bytes())["uid"]
        steps.append(dict(hc._ids(h), from_version_id=h.parent_version_id, round_id=i,
                          loras=[dict(lora_hash=i, round_id=i, miner_uid=uid, rank=a["rank"], files=a["files"])],
                          checkpoint=False, kernel=hc.FIXED_ORDER))
    chain = hc.with_start(dict(schema=hc.SCHEMA, head_version_id=vid, recipe=hc.RECIPE,
                               genesis=dict(hc._ids(ms[0].head), checkpoint=True), steps=steps, stacked=None))
    hc.check_chain(chain)
    return {"head": vid, "steps": len(steps), "last_step_round": steps[-1]["round_id"] if steps else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--continuous-dir", type=Path, default=Path("/home/const/sn120-liquid/continuous"))
    ap.add_argument("--db", required=True, help="sync_state.db (local copy pulled from the pod)")
    ap.add_argument("--work", required=True, help="sync work dir on the pod")
    ap.add_argument("--queue", default=None)
    ap.add_argument("--pod-ssh", default="", help="ssh args for the pod, empty with --pod-local")
    ap.add_argument("--pod-local", action="store_true")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--state", required=True, help="publisher state json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-dir", default="/tmp/sync_publish_dry")
    ap.add_argument("--release", action="store_true", help="live: run release_head.py after a promotion")
    ap.add_argument("--interval", type=float, default=0)
    args = ap.parse_args()
    live = args.continuous_dir / "live"
    pod = Pod(args.pod_ssh.split() if args.pod_ssh else [], args.pod_local)
    state_path = Path(args.state)
    while True:
        state = json.loads(state_path.read_text()) if state_path.exists() else {"published_rounds": []}
        if args.dry_run:
            prepare_dry_ledger(args, live)
        try:
            for rnd in finished_rounds(Path(args.db)):
                if rnd["round_id"] in state["published_rounds"]:
                    continue
                built = build_round_records(pod, args.work, rnd, None)
                before = current_head(Path(args.dry_run_dir) / "live/scores.db" if args.dry_run else live / "scores.db")
                apply_round(args, pod, live, built, state)
                write_json(state_path, state)
                target = Path(args.dry_run_dir) / "live" if args.dry_run else live
                after = current_head(target / "scores.db")
                if built["bundle"] is not None:
                    chain = verify_chain(args, target)
                    log(event="head_chain_verified", dry_run=args.dry_run, **chain)
                    if not args.dry_run and args.release:
                        subprocess.run([str(Path.home() / "affine/v2/.venv/bin/python"), "-Bu", "release_head.py"],
                                       cwd=args.continuous_dir, check=True, timeout=1800)
                        log(event="released", head=after)
                elif after != before:
                    raise RuntimeError("head changed without promotion")
        except Exception as exc:  # noqa: BLE001
            log(event="publish_error", error=f"{type(exc).__name__}: {exc}"[:300])
            if args.interval <= 0:
                return 1
        finally:
            batch_script = Path(__file__).resolve().with_name("sync_king_batches.py")
            if not args.dry_run and args.release and batch_script.is_file():
                try:
                    cmd = ["/usr/bin/python3", str(batch_script), "--db", str(args.db),
                           "--work", args.work, "--pod-ssh", args.pod_ssh, "--refresh-kings"]
                    if args.queue:
                        cmd += ["--queue", str(args.queue)]
                    subprocess.run(cmd, check=True, timeout=300)
                except Exception as exc:  # noqa: BLE001
                    log(event="king_batch_publish_error", error=f"{type(exc).__name__}: {exc}"[:300])
        if args.interval <= 0:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
