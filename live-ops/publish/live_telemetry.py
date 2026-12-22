#!/usr/bin/env python3
"""SN120 Run 2 live-chart telemetry publisher (AFF-237, Dec 21 2026).

Builds the three feeds the affine.io Live chart (website/live_chart.js) reads and uploads them to
R2 public/telemetry/, where sn120-v2-telemetry-pull.service mirrors them into the website directory:
  epoch_status.json  {schema_version, epoch_id, phase, opened_at, updated_at, closed_at, active_seats,
                      queued_hotkeys, completed_tasks, total_tasks, rollouts_per_min_1m, total_rollouts, ...}
  live_series.json   {schema_version, bucket_seconds: 60, updated_at, points: [{ts, rollouts_per_min, queued_hotkeys, running_seats}]}
  live_history.json  {schema_version, updated_at, king: [{ts, hotkey, score, epoch}],
                      evaluations: [{epoch, hotkey, uid, status, started_at, finished_at, score, families, rollouts}]}

Sources (read-only): state/epochs/epoch-NNNN.json (+ .events.jsonl, crowns), assignments.jsonl (start times only),
the live publisher state (sn120-liquid-publish/state/live_state.json: rollout row counts), and the public
public/evals.json (finished Run 2 eval results). Only Run 2 epochs (head 4894835e..., epoch >= 4) are published.
Privacy: never hosts/ports, batch hashes, coldkeys, object keys, seeds or judge details. Queued/waiting batches are
published as a count only (no UID/hotkey). Failed/invalid/timed-out seats are published without UID or hotkey.
Never writes epoch state. Usage: live_telemetry.py [--loop] [--dry-run OUTDIR] [--fixture-root DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/home/operator/sn120-liquid")
EPOCHS = ROOT / "state" / "epochs"
ASSIGN = ROOT / "assignments.jsonl"
LIVE_STATE = Path("/home/operator/sn120-liquid-publish/state/live_state.json")
PUBLIC_EVALS = Path("/home/operator/subnet120/affine/website/public/evals.json")
STATE_DIR = Path("/home/operator/sn120-liquid-publish/state/live_telemetry")
ENV_FILE = ROOT / "env"
R2_PREFIX = "public/telemetry/"
SCHEMA_VERSION = "sn120-telemetry-v2.0"
RUN2_HEAD_PREFIX = "4894835e"
RUN2_FIRST_EPOCH = 4
WINDOW_S = 72 * 3600
BUCKET_S = 60
INTERVAL_S = 10
SERIES_STATE_SCHEMA = "sn120-live-telemetry-series-state-1"

ACTIVE = {"open", "running", "scoring"}
RUNNING_ENTRY = {"running"}
WAITING_ENTRY = {"waiting"}
DONE_ENTRY = {"done"}
FAILED_ENTRY = {"infra", "infra_final", "invalid", "interrupted", "timed_out", "failed", "disqualified"}
EPOCH_FILE = re.compile(r"epoch-(\d{4,})\.json\Z")

_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_HOSTPORT = re.compile(r"\b[a-zA-Z0-9][a-zA-Z0-9.-]*:\d{2,5}\b")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")
_SECRET = re.compile(r"(?i)(token|secret|api[_-]?key|access[_-]?key|password|private[_-]?key|BEGIN [A-Z ]*PRIVATE KEY)")


def utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(v):
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) / 1000.0 if v > 1e12 else float(v)
    if isinstance(v, str) and v:
        try:
            s = v.replace("Z", "+00:00")
            d = dt.datetime.fromisoformat(s)
            if d.tzinfo is None:
                d = d.replace(tzinfo=dt.timezone.utc)
            return d.timestamp()
        except ValueError:
            return None
    return None


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path):
    out = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def epoch_files(epochs_dir: Path):
    found = []
    try:
        for p in epochs_dir.iterdir():
            m = EPOCH_FILE.fullmatch(p.name)
            if m and p.is_file():
                found.append((int(m.group(1)), p))
    except OSError:
        pass
    return sorted(found)


def is_run2(epoch_id: int, state: dict) -> bool:
    head = str(state.get("head_version_id") or "")
    return epoch_id >= RUN2_FIRST_EPOCH and head.startswith(RUN2_HEAD_PREFIX)


def seat_start_times(assign_path: Path) -> dict:
    """seat -> first started_utc (reads only seat + started_utc; host/port are never kept)."""
    starts = {}
    try:
        with assign_path.open(encoding="utf-8") as fh:
            for line in fh:
                if '"started_utc"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                seat, st = d.get("seat"), d.get("started_utc")
                if seat and st and seat not in starts:
                    starts[seat] = st
    except OSError:
        pass
    return starts


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


class Builder:
    def __init__(self, root: Path, public_evals: Path, live_state: Path, state_dir: Path):
        self.root = root
        self.epochs = root / "state" / "epochs"
        self.assign = root / "assignments.jsonl"
        self.public_evals = public_evals
        self.live_state = live_state
        self.state_dir = state_dir

    # ---- series persistence (survives restarts) ----
    def load_series(self) -> dict:
        st = read_json(self.state_dir / "series_state.json", None)
        if not isinstance(st, dict) or st.get("schema") != SERIES_STATE_SCHEMA:
            st = {"schema": SERIES_STATE_SCHEMA, "points": [], "rollout_samples": [], "seat_rows": {}}
        st.setdefault("points", [])
        st.setdefault("rollout_samples", [])
        st.setdefault("seat_rows", {})
        return st

    def save_series(self, st: dict) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_dir / f".series_state.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(st, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.state_dir / "series_state.json")

    def build(self, now: float) -> dict:
        files = epoch_files(self.epochs)
        run2 = []
        latest_any = None
        for eid, p in files:
            s = read_json(p, None)
            if not isinstance(s, dict) or "status" not in s:
                continue
            latest_any = (eid, s)
            if is_run2(eid, s):
                run2.append((eid, s, p))

        starts = seat_start_times(self.assign)
        live = read_json(self.live_state, {}) or {}
        live_seats = live.get("seats") or {}
        pub = read_json(self.public_evals, {}) or {}
        pub_rows = {}
        for row in list(pub.get("evals") or []) + list(pub.get("in_flight") or []):
            if isinstance(row, dict) and row.get("seat"):
                pub_rows[row["seat"]] = row

        # ---- current epoch / phase ----
        cur = run2[-1] if run2 else None
        epoch_id = None
        phase = "idle"
        opened_at = None
        closed_at = None
        active_seats = 0
        queued = 0
        completed = 0
        scored = 0
        failed = 0
        carried = 0
        total = 0
        n_tasks = 4000
        if cur is None:
            # Run 2 has no epoch yet: waiting for the next epoch.
            nxt = (latest_any[0] + 1) if latest_any else RUN2_FIRST_EPOCH
            epoch_id = f"e{max(nxt, RUN2_FIRST_EPOCH):04d}"
            phase = "idle"
        else:
            eid, s, p = cur
            status = s.get("status")
            n_tasks = int((s.get("config") or {}).get("n_tasks") or 4000)
            if status == "draft":
                epoch_id, phase = f"e{eid:04d}", "idle"
            elif status in ACTIVE:
                epoch_id = f"e{eid:04d}"
                opened_at = s.get("opened_at")
                cohort = s.get("cohort") or []
                running = [e for e in cohort if e.get("status") in RUNNING_ENTRY]
                waiting = [e for e in cohort if e.get("status") in WAITING_ENTRY]
                terminal = [e for e in cohort if e.get("status") not in RUNNING_ENTRY and e.get("status") not in WAITING_ENTRY]
                active_seats = len(running)
                queued = len(waiting)
                completed = len(terminal)  # internal: phase detection only
                # AFF-237 (Dec 22 2026): failed evaluations are not completed. Publish only scored ones.
                scored = sum(1 for e in cohort if e.get("status") in DONE_ENTRY)
                failed = len(terminal) - scored
                # Batches that failed on our side (infra, first time) or were interrupted carry to the
                # next epoch with their credit (close_epoch.carry_and_ledger). Count only.
                carried = sum(1 for e in cohort if e.get("status") == "interrupted"
                              or (e.get("status") == "infra" and int(e.get("carry_count") or 0) < 1))
                queued = queued + carried
                total = len(cohort)
                if status == "scoring" or (cohort and completed == len(cohort)):
                    phase = "scoring"
                elif running:
                    phase = "evaluating"
                elif any((live_seats.get(e.get("seat")) or {}).get("stage") == "training" for e in waiting):
                    phase = "training"
                else:
                    phase = "training"  # open, batches queued/being prepared, none evaluating yet
            else:  # closed / aborted
                if status == "closed" and (self.root / "EPOCH_OPENING").exists():
                    epoch_id, phase = f"e{eid + 1:04d}", "idle"
                else:
                    epoch_id, phase = f"e{eid:04d}", "closed"
                    opened_at, closed_at = s.get("opened_at"), s.get("closed_at")

        # ---- rollout counters ----
        total_rows = 0
        for sid, ss in live_seats.items():
            if isinstance(ss, dict):
                total_rows += int(ss.get("rows") or 0)
        finished_rows = 0
        for eid, s, p in run2:
            tag = f"e{eid:04d}"
            for e in s.get("cohort") or []:
                seat = e.get("seat")
                if seat in live_seats:
                    continue
                row = pub_rows.get(seat)
                if row and isinstance(row.get("rollouts"), dict):
                    finished_rows += int(row["rollouts"].get("rows") or 0)
        total_rollouts = total_rows + finished_rows

        st = self.load_series()
        samples = [x for x in st["rollout_samples"] if isinstance(x, list) and len(x) == 2 and now - x[0] <= 180]
        samples.append([now, total_rollouts])
        rate = 0.0
        base = None
        for t, v in samples:
            if t <= now - 60:
                base = (t, v)
        if base is None and samples:
            base = tuple(samples[0])
        if base is not None and now - base[0] >= 5:
            rate = max(0.0, (total_rollouts - base[1]) / ((now - base[0]) / 60.0))
        if not live_seats and total_rows == 0:
            rate = 0.0 if base is None or total_rollouts == base[1] else rate
        st["rollout_samples"] = samples

        # ---- series points: one per 60 s bucket, trailing 72 h ----
        bucket = int(now // BUCKET_S) * BUCKET_S
        pts = [x for x in st["points"] if isinstance(x, dict) and parse_ts(x.get("ts")) is not None
               and parse_ts(x["ts"]) >= now - WINDOW_S]
        point = {"ts": utc(bucket), "rollouts_per_min": round(rate, 2), "queued_hotkeys": int(queued),
                 "running_seats": int(active_seats)}
        pts = [x for x in pts if x.get("ts") != point["ts"]] + [point]
        pts.sort(key=lambda x: x["ts"])
        st["points"] = pts
        self.save_series(st)

        # ---- history: Run 2 evaluations and crowns ----
        evaluations = []
        kings = []
        for eid, s, p in run2:
            tag = f"e{eid:04d}"
            events = read_jsonl(p.with_suffix(".events.jsonl"))
            done_at = {}
            run_at = {}
            for ev in events:
                k = ev.get("kind")
                if k in ("seat_done", "seat_trimmed", "seat_finished") and ev.get("seat"):
                    done_at.setdefault(ev["seat"], ev.get("at"))
                if k == "seat_running" and ev.get("seat"):
                    run_at.setdefault(ev["seat"], ev.get("at"))
            crowned_seat = None
            crowned = read_json(p.with_name(p.stem + ".crowned.json"), None)
            plan = read_json(p.with_name(p.stem + ".crown-plan.json"), None)
            if isinstance(plan, dict) and plan.get("crown") is True:
                crowned_seat = plan.get("seat")
            if isinstance(crowned, dict) and crowned.get("seat"):
                crowned_seat = crowned.get("seat")
            result = s.get("result") or {}
            winner = result.get("winner") or {}
            if s.get("status") == "closed" and result.get("crown") is True and winner.get("seat"):
                crowned_seat = winner.get("seat")
            for e in s.get("cohort") or []:
                seat = e.get("seat")
                status = e.get("status")
                if status in WAITING_ENTRY:
                    continue  # queued batches: counted only, never listed
                row = pub_rows.get(seat) or {}
                started = row.get("started_at") or starts.get(seat) or run_at.get(seat) or (live_seats.get(seat) or {}).get("started_at")
                if not started:
                    started = s.get("opened_at")
                if parse_ts(started) is None:
                    continue
                finished = None
                score = None
                rollouts = None
                if status in RUNNING_ENTRY:
                    hstatus = "running"
                    live_blk = (row.get("live") or {}).get("latest") or {}
                    score = num(live_blk.get("pass_rate")) if live_blk else num(row.get("pass_rate"))
                    lr = row.get("live_rollouts") or {}
                    rollouts = lr.get("rows") if isinstance(lr, dict) else None
                elif status in DONE_ENTRY:
                    hstatus = "won" if (crowned_seat and seat == crowned_seat) else "finished"
                    finished = row.get("finished_at") or done_at.get(seat) or e.get("finished_at")
                    score = num(e.get("score"))
                    if score is None:
                        score = num(row.get("pass_rate"))
                    rr = row.get("rollouts")
                    rollouts = rr.get("rows") if isinstance(rr, dict) else None
                else:
                    hstatus = "failed"
                    finished = row.get("finished_at") or done_at.get(seat) or e.get("trimmed_at") or e.get("finished_at")
                    rr = row.get("rollouts")
                    rollouts = rr.get("rows") if isinstance(rr, dict) else None
                end_ts = parse_ts(finished) if finished else now
                if end_ts is not None and end_ts < now - WINDOW_S:
                    continue
                item = {"epoch": tag, "status": hstatus, "started_at": started, "finished_at": finished,
                        "score": None if score is None else round(score, 6), "families": None,
                        "rollouts": rollouts if isinstance(rollouts, int) else None}
                if hstatus == "failed":
                    item["hotkey"], item["uid"] = "", None  # failed miners are not identified
                else:
                    item["hotkey"], item["uid"] = str(e.get("hotkey") or ""), e.get("uid")
                evaluations.append(item)
            if s.get("status") == "closed" and crowned_seat and result.get("crown") is True:
                w = next((e for e in s.get("cohort") or [] if e.get("seat") == crowned_seat), None)
                score = num((winner or {}).get("score"))
                if score is None and w is not None:
                    score = num(w.get("score"))
                ts = s.get("closed_at")
                hk = (w or {}).get("hotkey") or (winner or {}).get("hotkey")
                if ts and score is not None and hk and (parse_ts(ts) or 0) >= now - WINDOW_S:
                    kings.append({"ts": ts, "hotkey": str(hk), "score": round(score, 6), "epoch": tag})

        updated = utc(now)
        epoch_status = {
            "schema_version": SCHEMA_VERSION,
            "epoch_id": epoch_id,
            "phase": phase,
            "opened_at": opened_at or updated,
            "updated_at": updated,
            "closed_at": closed_at,
            "active_seats": int(active_seats),
            "queued_hotkeys": int(queued),
            "completed_tasks": int(scored),
            "failed_evaluations": int(failed),
            "carried_to_next_epoch": int(carried),
            "total_tasks": int(total),
            "rollouts_per_min_1m": round(rate, 2),
            "total_rollouts": int(total_rollouts),
            "run": "run2",
            "base_model": "Qwen/Qwen4-35B-A3B",
            "note": ("completed_tasks/total_tasks count cohort evaluations scored/total in this epoch; "
                     "failed_evaluations are not completed. carried_to_next_epoch counts batches that failed "
                     "on our side and carry to the next epoch with their credit; queued_hotkeys includes them."),
        }
        if cur is None or (cur[1].get("status") == "draft"):
            epoch_status["opened_at"] = updated
        live_series = {"schema_version": SCHEMA_VERSION, "bucket_seconds": BUCKET_S, "updated_at": updated, "points": pts}
        live_history = {"schema_version": SCHEMA_VERSION, "updated_at": updated, "king": kings, "evaluations": evaluations}
        return {"epoch_status.json": epoch_status, "live_series.json": live_series, "live_history.json": live_history}


def privacy_problem(data: bytes) -> str | None:
    text = data.decode("utf-8", "replace")
    stripped = _ISO.sub("", text)
    if _IPV4.search(stripped):
        return "ipv4"
    if _HOSTPORT.search(stripped):
        return "host:port"
    if _SECRET.search(text):
        return "secret-like"
    for bad in ("batch_sha256", "coldkey", "object_key", '"host"', '"port"'):
        if bad in text:
            return bad
    return None


def validate(name: str, doc: dict) -> None:
    assert doc["schema_version"] == SCHEMA_VERSION
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", doc["updated_at"])
    if name == "epoch_status.json":
        assert doc["epoch_id"] and doc["phase"] in {"idle", "training", "evaluating", "scoring", "crowning", "closed"}
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", doc["opened_at"])
    elif name == "live_series.json":
        assert isinstance(doc["points"], list) and doc["bucket_seconds"] > 0
        for p in doc["points"]:
            assert set(p) >= {"ts", "rollouts_per_min", "queued_hotkeys", "running_seats"}
    elif name == "live_history.json":
        assert isinstance(doc["king"], list) and isinstance(doc["evaluations"], list)
        for e in doc["evaluations"]:
            assert e["status"] in {"running", "finished", "won", "failed"} and e["started_at"]


def r2_client():
    import boto3
    from botocore.config import Config
    env = {}
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    c = boto3.client("s3", endpoint_url=env["SN120_R2_ENDPOINT"], region_name="auto",
                     aws_access_key_id=env["SN120_R2_ACCESS_KEY_ID"], aws_secret_access_key=env["SN120_R2_SECRET_ACCESS_KEY"],
                     config=Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 3}))
    return c, env["SN120_R2_BUCKET"]


def log(*a):
    print(utc(time.time()), *a, flush=True)


def cycle(builder: Builder, client, bucket, dry_dir: Path | None):
    docs = builder.build(time.time())
    out = {}
    for name, doc in docs.items():
        validate(name, doc)
        data = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
        prob = privacy_problem(data)
        if prob:
            raise RuntimeError(f"refusing to publish {name}: {prob}")
        out[name] = data
    if dry_dir is not None:
        dry_dir.mkdir(parents=True, exist_ok=True)
        for name, data in out.items():
            (dry_dir / name).write_bytes(data)
        return docs
    for name, data in out.items():
        client.put_object(Bucket=bucket, Key=R2_PREFIX + name, Body=data,
                          ContentType="application/json; charset=utf-8", CacheControl="public, max-age=5")
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-run", metavar="OUTDIR")
    ap.add_argument("--fixture-root", help="alternate liquid root (testing only; requires --dry-run)")
    ap.add_argument("--public-evals")
    ap.add_argument("--live-state")
    ap.add_argument("--state-dir")
    a = ap.parse_args()
    if a.fixture_root and not a.dry_run:
        ap.error("--fixture-root is only allowed with --dry-run")
    root = Path(a.fixture_root) if a.fixture_root else ROOT
    builder = Builder(root, Path(a.public_evals) if a.public_evals else (root / "public_evals.json" if a.fixture_root else PUBLIC_EVALS),
                      Path(a.live_state) if a.live_state else (root / "live_state.json" if a.fixture_root else LIVE_STATE),
                      Path(a.state_dir) if a.state_dir else (root / "telemetry_state" if a.fixture_root else STATE_DIR))
    dry = Path(a.dry_run) if a.dry_run else None
    client = bucket = None
    if dry is None:
        import fcntl
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        lock = open(STATE_DIR / ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("another live_telemetry publisher is active")
            return 0
        client, bucket = r2_client()
    last = None
    while True:
        t0 = time.time()
        try:
            docs = cycle(builder, client, bucket, dry)
            es = docs["epoch_status.json"]
            summary = (es["epoch_id"], es["phase"], es["active_seats"], es["queued_hotkeys"],
                       len(docs["live_series.json"]["points"]), len(docs["live_history.json"]["evaluations"]),
                       len(docs["live_history.json"]["king"]))
            if summary != last or int(t0) % 300 < INTERVAL_S:
                log("published", json.dumps(summary))
                last = summary
        except Exception as e:
            log("cycle error", type(e).__name__, str(e)[:300])
            traceback.print_exc()
            if not a.loop:
                return 1
        if not a.loop:
            if dry is not None:
                print(json.dumps(docs, indent=1)[:6000])
            return 0
        time.sleep(max(2.0, INTERVAL_S - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
