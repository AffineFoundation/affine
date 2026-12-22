# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13): no dispatch while DISPATCH_FROZEN (crownfreeze.py) exists.
"""Interim refill loop (AV): when a seat's runner exits, pull its results, wipe the seat dir, start the next seat on that GPU.
Superseded by liquid.net run once wired. Never prints secrets."""
import json, subprocess, time, os, fcntl
from pathlib import Path
R = Path("/home/const/sn120-liquid"); ALLOWED = set(Path("/home/const/sn120-liquid/allowed_nodes.txt").read_text().split()) if Path("/home/const/sn120-liquid/allowed_nodes.txt").exists() else set(); A = R / "assignments.jsonl"; RES = R / "results"
O = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={R}/known_hosts_nodes", "-o", "ConnectTimeout=20"]

def ssh(h, p, cmd, t=60):
    return subprocess.run(["ssh", "-p", str(p), *O, f"root@{h}", cmd], capture_output=True, text=True, timeout=t)

def live_endpoints():
    f = R / "allowed_endpoints.txt"
    return set(x.strip() for x in f.read_text().split()) if f.exists() else None

def current():
    """GPU -> current seat from assignment lines only. Event lines never move a seat. Endpoints not in
    allowed_endpoints.txt (stale ports of live nodes, released nodes) are ignored."""
    cur, done = {}, set()
    eps = live_endpoints()
    for l in A.read_text().splitlines():
        d = json.loads(l)
        if "event" in d:
            if d.get("event") == "seat_finished": done.add(d["seat"])
            continue
        if "host" in d and "port" in d and "gpu" in d:
            if eps is not None and f"{d['host']}:{d['port']}" not in eps: continue
            cur[(d["host"], d["port"], d["gpu"])] = d["seat"]
            # multi-GPU training seats record every training GPU in "train_gpus" (e.g. "0,1,2"): each one is taken by this seat
            for _g in str(d.get("train_gpus") or "").split(","):
                if _g.strip().isdigit(): cur[(d["host"], d["port"], int(_g))] = d["seat"]
    return cur, done

def intentional_kills():
    """Seats killed on purpose (kill markers in killed/<seat>, or seat_requeued_infra events naming them)."""
    ks = set(x.name for x in (R / "killed").iterdir()) if (R / "killed").is_dir() else set()
    for l in A.read_text().splitlines():
        d = json.loads(l)
        if d.get("event") == "seat_requeued_infra" and d.get("seat"): ks.add(d["seat"])
    return ks

def frozen():
    """Crown freeze (crownfreeze.py): finished seats are still collected, nothing new is dispatched."""
    return (R / "DISPATCH_FROZEN").exists() or (R / "EPOCH_PAUSED").exists()

def log(**kw):
    kw["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(A, "a") as f: f.write(json.dumps(kw) + "\n")


# Epoch gate (Jacob 2026-12-14 15:51 UTC, one crown per completed epoch): while R/EPOCH_OPEN exists only the open epoch's cohort
# seats are dispatched, in cohort queue order (sn120_epoch.dispatch_gate); finished epoch seats are marked done in the epoch state.
import sys as _sys
_sys.path.insert(0, str(R / "epoch" / "pkg"))
def _seat_head_ok(sid, s):
    """2026-12-15 (Validator, epoch 3): a seat staged under an older head (moved/carried UIDs) must never start on the epoch head's bank:
    epoch/repoint_stale.py repoints it; until then it is held back (fail-closed), and it no longer gates the other seats."""
    try:
        v = json.loads((R / "seats" / sid / "job.template.json").read_text())["contract"]["head"]["head"]["version_id"]
        return v == s.get("head_version_id")
    except Exception:
        return True

def repoint_stale():
    """Run under R/.dispatch.lock: repoint waiting epoch seats whose template head != the epoch head (idempotent, no-op normally)."""
    try:
        subprocess.run([str(R / "venv/bin/python"), str(R / "epoch/repoint_stale.py"), "--apply"], env=dict(os.environ, REPOINT_HAVE_LOCK="1"),
                       capture_output=True, text=True, timeout=120, cwd=str(R))
    except Exception as e:
        print("repoint_stale_error", type(e).__name__, flush=True)

def epoch_queue(assigned):
    if not (R / "EPOCH_OPEN").exists(): return None
    _w = window_state()
    if _w and time.time() >= _w[2]: return []  # start window closed: no late epoch starts (carried to the next epoch instead)
    try:
        from sn120_epoch import state as _est
        s = _est.active(R)
        if not s: return []
        return [e["seat"] for e in sorted(s["cohort"], key=lambda e: e["queue_pos"]) if e["status"] == "waiting" and e["seat"] not in assigned and (R / "seats" / e["seat"]).is_dir() and _seat_head_ok(e["seat"], s)]
    except Exception as e:
        print("epoch_queue_error", type(e).__name__, str(e)[:200], flush=True); return []
def epoch_mark_done(sid):
    if not (R / "EPOCH_OPEN").exists() or "-e0" not in sid: return
    r = subprocess.run([str(R / "venv/bin/python"), str(R / "epoch/pkg/sn120_epoch/dispatch_gate.py"), "--root", str(R), "mark-done", "--seat", sid], capture_output=True, text=True, timeout=120)
    log(event="epoch_mark_done", seat=sid, out=(r.stdout or r.stderr).strip()[-200:])

def requeue_crashed(sid, tgz, host):
    """A runner that exits without record.json crashed (infra/code): requeue its batch under a new -rN seat id."""
    if no_auto_dispatch():
        log(event="crash_requeue_skipped_no_auto_dispatch", seat=sid, host=host)
        return
    import tarfile
    status = None
    try:
        with tarfile.open(tgz) as tf: status = json.load(tf.extractfile("./record.json")).get("status")
    except Exception: status = None
    if status not in (None, "infra"): return  # judged record (drop/crown/null/...) is final
    if sid in intentional_kills():
        log(event="crash_requeue_skipped_intentional_kill", seat=sid, host=host)
        print("skip_crash_requeue_intentional_kill", sid, flush=True)
        return
    src = R / "seats" / sid
    if not src.exists(): return
    base = sid.rsplit("-r", 1)[0] if "-r" in sid[-4:] else sid
    used = set()
    for l in A.read_text().splitlines():
        d = json.loads(l); used.add(d.get("seat")); used.add(d.get("new_seat"))
    k = 1
    while (R / "seats" / f"{base}-r{k}").exists() or f"{base}-r{k}" in used: k += 1
    if k > 5:  # spend guardrail (Jacob 2026-12-11): an eval is retried at most 5x after infra crashes, never in an unbounded loop
        log(event="crash_requeue_capped", seat=sid, host=host, retries=k - 1)
        print("crash_requeue_capped", sid, flush=True)
        return
    dst = R / "seats" / f"{base}-r{k}"; src.rename(dst)
    log(event="seat_requeued_crash", seat=sid, new_seat=dst.name, host=host)
    print("requeued_crash", sid, "->", dst.name, flush=True)

# FCFS dispatch order (Validator 2026-12-13, after miners saw string-sorted UID order on 8af29056): waiting seats go first come,
# first served by payment confirmation time, falling back to upload time, then prepared time, then numeric uid.
#   upload_ts  = queue.files checked_at of the seat's hotkey + batch sha (first check of those bytes, ~ upload time)
#   pay_ts     = time of the coldkey top-up that covered this seat's fee, FIFO over its debits (block -> UTC, 12 s/block)
#   confirm_ts = max(upload_ts, pay_ts); exempt / free re-eval seats use upload_ts. Read-only; any failure falls back to name order.
_ANCHOR_BLOCK, _ANCHOR_TS = 9715469, 1797189900  # block 9715469 = 2026-12-13T19:25:00Z
def _iso(v):
    try: return time.mktime(time.strptime(v, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    except Exception: return None
def seat_order(names):
    try:
        q = json.loads((R / "state" / "public-queue-refresh.json").read_text())["queue"]
        up, ck = {}, {}
        for r in list((q.get("files") or {}).get("verdicts") or []) + list(q.get("line") or []):
            k = (r.get("hotkey"), r.get("batch_sha256"))
            if isinstance(r.get("checked_at"), int): up[k] = min(up.get(k, r["checked_at"]), r["checked_at"])
            if r.get("coldkey"): ck[r.get("hotkey")] = r["coldkey"]
        fee = 30 * 10**9
        try: fee = int(float(json.loads((R / "evalfee" / "config.json").read_text()).get("eval_fee_gamma", 30)) * 10**9)
        except Exception: pass
        credits = {}  # coldkey -> [(ts, nano)] in chain order
        for l in (R / "evalfee" / "state" / "credits.jsonl").read_text().splitlines():
            try: c = json.loads(l)
            except ValueError: continue
            if c.get("block"): credits.setdefault(c.get("coldkey"), []).append((_ANCHOR_TS + (int(c["block"]) - _ANCHOR_BLOCK) * 12, int(c.get("nano") or 0)))
        deb, bycold = {}, {}
        for l in (R / "evalfee" / "state" / "debits.jsonl").read_text().splitlines():
            try: d = json.loads(l)
            except ValueError: continue
            if d.get("seat"): deb[d["seat"]] = d
            if int(d.get("nano") or 0) > 0: bycold.setdefault(d.get("coldkey"), []).append(d)
        pay = {}  # seat -> time of the top-up that covered its fee (FIFO: this debit plus all earlier debits of the coldkey)
        for k, ds in bycold.items():
            cs = sorted(credits.get(k, [])); need = 0
            for d in sorted(ds, key=lambda x: x.get("seated_utc") or ""):
                need += int(d["nano"]); acc = 0
                for ts, nano in cs:
                    acc += nano
                    if acc >= need: pay[d["seat"]] = ts; break
    except Exception as e:
        print("seat_order_fallback", type(e).__name__, flush=True); return sorted(names)
    def key(n):
        try: sj = json.loads((R / "seats" / n / "seat.json").read_text())
        except Exception: sj = {}
        hk, sha = sj.get("hotkey"), sj.get("batch_sha256")
        u = up.get((hk, sha))
        prep = _iso(sj.get("prepared_utc") or "")
        d = deb.get(n) or {}
        free = bool(sj.get("free_reeval")) or d.get("exempt")
        c = d.get("coldkey") or ck.get(hk)
        base = u if u is not None else prep
        conf = base if (free or base is None or n not in pay) else max(base, pay[n])
        try: uid = int(n.split("-")[0])
        except ValueError: uid = 10**9
        return (conf if conf is not None else 9e18, base if base is not None else 9e18, uid, n)
    return sorted(names, key=key)

def step():
    global ALLOWED
    ALLOWED = set(Path("/home/const/sn120-liquid/allowed_nodes.txt").read_text().split())  # re-read each step so new nodes join without a restart
    cur, done = current()
    assigned = {json.loads(l).get("seat") for l in A.read_text().splitlines()}
    eps = live_endpoints()
    for (h, p, g), sid in sorted(cur.items()):
        if sid in done or h not in ALLOWED: continue
        if eps is not None and f"{h}:{p}" not in eps: continue
        w = f"/root/liq/seats/{sid}"
        try:
            r = ssh(h, p, f"test -f {w}/pid && kill -0 $(cat {w}/pid) 2>/dev/null && echo alive || echo dead")
        except subprocess.TimeoutExpired:
            continue
        if "alive" in r.stdout or r.returncode == 255: continue
        if current()[0].get((h, p, g)) != sid: continue  # stale snapshot: this GPU was reassigned since the scan began (05:28Z c107 race)
        out = RES / sid; out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["bash", "-c", f"ssh -p {p} {' '.join(O)} root@{h} 'cd {w} && tar czf - --exclude=batch.json --exclude=cache --exclude=store --exclude=train --exclude=vllm-cache --exclude=triton --exclude=slot0 --exclude=slot1 --exclude=fetch --exclude=genesis-metadata --exclude=merged-candidates .' > {out}/seat.tgz"], timeout=600)
        ssh(h, p, f"pgrep -f {w} >/dev/null 2>&1 || rm -rf {w}", 120)
        log(event="seat_finished", seat=sid, host=h, port=p, gpu=g)
        epoch_mark_done(sid)
        requeue_crashed(sid, out / "seat.tgz", h)
        with open(R / ".dispatch.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            assigned = {json.loads(l).get("seat") for l in A.read_text().splitlines()}
            _eq = epoch_queue(assigned)
            nxt = (_eq[0] if _eq else None) if _eq is not None else next((s for s in seat_order(os.listdir(R / "seats")) if s not in assigned), None)
            now_sid = current()[0].get((h, p, g))
            if nxt and frozen():
                print("dispatch_held_crown_freeze", sid, flush=True)
            elif nxt and now_sid != sid:
                # GPU was reassigned while we collected (e.g. a confirmation c* was placed there): never dispatch over it.
                log(event="dispatch_skipped_gpu_reassigned_or_confirmation", seat=sid, now=now_sid, host=h, port=p, gpu=g)
            elif nxt and no_auto_dispatch():
                print("dispatch_held_no_auto_dispatch", nxt, flush=True)
            elif nxt and sync_phase():
                print("dispatch_held_sync_phase", nxt, flush=True)
            elif nxt:
                subprocess.run([str(R / "dispatch.sh"), nxt, h, str(p), str(g)], timeout=600)

_READY = {}
def node_ready(h, p, sid):
    """Cache guard (Dec 10 2026 22:25Z): True when the node's shared cache holds the seat head's complete base and fp32 master
    (they are renamed into place only after a full copy). Checked fresh each fill cycle; lifts itself once the copies land."""
    try:
        d = json.loads((R / "seats" / sid / "job.template.json").read_text())
        c = d["contract"]; hd = c["head"]["head"]; bh = hd["base_hash"]; mh = hd["base_fp32_master_digest"] if c["params"].get("eval_merged") else ""
        cmd = " && ".join([f"test -f /root/liq/fleet/shared/cache/{bh}/{n}" for n in sorted(c["head"]["base_files"])] +
                          ([f"test -f /root/liq/fleet/shared/cache/{mh}/{n}" for n in sorted(c["head"]["master_files"])] if mh else []))
    except Exception:
        return True  # unreadable template: leave the decision to dispatch.sh
    key = (h, p, bh, mh)
    if key not in _READY or not _READY[key][0] and time.time() - _READY[key][1] > 30:
        try: ok = ssh(h, p, cmd, 40).returncode == 0
        except Exception: ok = False
        _READY[key] = (ok, time.time())
    return _READY[key][0]

NODE_STAGGER_S = 45
_PUSHED = {}
def ensure_push(sid):
    """Proactive head-files push (2026-12-13 Validator): a node without the seat head's base/master (e.g. a node added after the
    crown, or a failed golive push) gets AV pushhead.sh for that head in the background, at most once per 10 min per head.
    pushhead.sh is idempotent (rsync to .tmp, verify, rename) and covers every allowed endpoint."""
    try:
        d = json.loads((R / "seats" / sid / "job.template.json").read_text()); bh = d["contract"]["head"]["head"]["base_hash"]
        if time.time() - _PUSHED.get(bh, 0) < 600: return
        if subprocess.run(["pgrep", "-f", "[p]ushhead.sh"], capture_output=True).stdout.strip(): return
        for f in (R / "headapply" / "folds").glob("*/fold.json"):
            if json.loads(f.read_text()).get("base_hash") == bh:
                w = f.parent.name; _PUSHED[bh] = time.time()
                subprocess.Popen(["bash", "-c", f"cd {R} && setsid nohup ./pushhead.sh {w} > basepush-refill-{w}.out 2>&1 < /dev/null &"])
                print("ensure_push started pushhead", w, bh[:8], flush=True); return
        print("ensure_push no fold for base", bh[:8], flush=True); _PUSHED[bh] = time.time()
    except Exception as e:
        print("ensure_push_error", type(e).__name__, flush=True)

SYNC_STAGGER_S = 0          # start-window burst: every ready seat starts at once, in parallel, no stagger (Jacob 2026-12-15 18:51Z)

def window_state():
    """Epoch start window (Jacob pt1434u + 18:51Z correction): all cohort seats start in one burst right after the open; the window is
    epoch_config start_window_minutes (default 30) from opened_at. Returns (epoch_id, opened_ts, window_end_ts, n_cohort) while EPOCH_OPEN,
    else None. After window_end no epoch seat is started (epoch/start_window.py expire carries the unstarted ones to the next epoch)."""
    if not (R / "EPOCH_OPEN").exists(): return None
    try:
        from sn120_epoch import state as _est
        import calendar
        s = _est.active(R)
        if not s: return None
        cfg = json.loads((R / "epoch" / "start_window.json").read_text()) if (R / "epoch" / "start_window.json").exists() else {}
        ov = (cfg.get("epoch_overrides") or {}).get(str(s["epoch_id"])) or {}
        wm = float(ov.get("start_window_minutes") or cfg.get("start_window_minutes") or 30)
        t_str = str(ov.get("window_start_utc") or s.get("opened_at"))[:19]
        t = calendar.timegm(time.strptime(t_str, "%Y-%m-%dT%H:%M:%S"))
        return s["epoch_id"], t, t + wm * 60, len(s["cohort"])
    except Exception as e:
        print("window_state_error", type(e).__name__, str(e)[:120], flush=True); return None

def sync_phase():
    """True only inside an open epoch's start window (burst mode)."""
    w = window_state()
    return (w[0], w[1], w[3]) if w and time.time() < w[2] else None

def sync_note(E, d):
    try:
        f = R / "epoch" / ("sync_start-e%04d.json" % E); d["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        f.write_text(json.dumps(d)); log(event="epoch_sync_start", epoch=E, **{k: v for k, v in d.items() if k != "utc"})
    except Exception: pass


def no_auto_dispatch():
    return (R / "EPOCH_NO_AUTO_DISPATCH").exists()

def fill_idle():
    """GPU-idle fill (Validator 2026-12-09 ~15:50Z): the finish->dispatch path above only places a seat when a runner finishes.
    Seats that become available later (new submissions prepared after the queue emptied, requeues) would sit while GPUs idle.
    Every cycle: for each live endpoint, any GPU whose last assignment is finished (or never assigned) AND whose node-side memory is
    ~empty gets the next unassigned non-confirmation seat. Same .dispatch.lock as launchconf2 / finish path; no kills (dispatch.sh reaps only orphans)."""
    eps = live_endpoints()
    if not eps or frozen() or no_auto_dispatch(): return
    with open(R / ".dispatch.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if frozen(): return
        lines = [json.loads(l) for l in A.read_text().splitlines()]
        # AFF-145 2026-12-12: only dispatch records (lines with "seat" + host/port/gpu) mark a seat as taken. A requeue event's
        # "new_seat" is a prepared, undispatched seat; counting it as assigned hid every -rN requeue from idle GPUs (only the
        # finish path, which uses dispatch records only, could place them). Old ids are renamed out of seats/, so no double dispatch.
        assigned = {d.get("seat") for d in lines if "event" not in d}
        if (R / "EPOCH_OPEN").exists(): repoint_stale()
        _eq = epoch_queue(assigned)
        queue = _eq if _eq is not None else [s for s in seat_order(os.listdir(R / "seats")) if s not in assigned and not s.startswith((".", "c"))]
        if not queue: return
        cur, done = current()
        sp = sync_phase()
        plan = []
        for ep in eps:
            h, p = ep.rsplit(":", 1); p = int(p)
            if h not in ALLOWED: continue
            if not any(node_ready(h, p, q_) for q_ in queue): ensure_push(queue[0]); continue  # per-seat readiness: one seat's missing base no longer gates the node
            try:
                rg = ssh(h, p, "nvidia-smi --query-gpu=index --format=csv,noheader,nounits", 40)
                gpus = [int(x.strip()) for x in rg.stdout.splitlines() if x.strip().isdigit()]
            except Exception:
                gpus = []
            if not gpus:
                continue
            free = [g for g in gpus if cur.get((h, p, g)) is None or cur.get((h, p, g)) in done]  # Jacob 2026-12-10: use whatever GPU count the rented node has
            if free: plan.append((len(free), h, p, free))
        jobs = {}
        plan.sort()  # fill the busiest nodes first (fewest free GPUs) so other nodes can go fully idle and be released
        for _, h, p, free in plan:
            if not queue: break
            try:
                r = ssh(h, p, "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits", 40)
            except subprocess.TimeoutExpired:
                continue
            if r.returncode != 0: continue
            mem = {}
            for ln in r.stdout.splitlines():
                try: i, m = [x.strip() for x in ln.split(",")]; mem[int(i)] = int(m)
                except Exception: pass
            for g in free:
                if not queue: break
                if mem.get(g, 99999) > 2000: continue  # not verifiably empty: leave it
                pick = next((q_ for q_ in queue if node_ready(h, p, q_)), None)
                if pick is None: break
                queue.remove(pick); jobs.setdefault((h, p), []).append((pick, g))
        if sp and jobs:
            E, opened, ncoh = sp
            sync_note(E, {"state": "burst", "starting": sum(len(v) for v in jobs.values()), "still_waiting_for_slots": len(queue), "cohort": ncoh,
                          "nodes": len(jobs), "min_after_open": round((time.time() - opened) / 60, 1)})
        # 2026-12-13 Validator: dispatch nodes in parallel (serial within a node, FCFS order kept by the queue pop above).
        # One serial dispatch is ~15-20 s, so 33 waiting seats took ~7.5 min to place after the 8af29056 swap.
        def run_seat(a):
            (h, p), k, sid, g = a
            time.sleep(k * SYNC_STAGGER_S)
            print("sync_start", sid, h, p, "gpu", g, flush=True)
            try: subprocess.run([str(R / "dispatch.sh"), sid, h, str(p), str(g)], timeout=600)
            except Exception as e: print("sync_start_error", sid, type(e).__name__, flush=True)
        if sp and jobs:
            from concurrent.futures import ThreadPoolExecutor
            work = [(hp, k, sid, g) for hp in jobs for k, (sid, g) in enumerate(jobs[hp])]
            with ThreadPoolExecutor(max_workers=min(256, len(work))) as ex: list(ex.map(run_seat, work))
            return
        def run_node(hp):
            h, p = hp
            for k, (sid, g) in enumerate(jobs[hp]):
                if frozen(): return
                if k: time.sleep(NODE_STAGGER_S)  # 2026-12-13: stagger starts on one node; 8 simultaneous admission re-checks overloaded the node grader (InfraError: probe failed)
                print("idle_fill", sid, h, p, "gpu", g, flush=True)
                try: subprocess.run([str(R / "dispatch.sh"), sid, h, str(p), str(g)], timeout=600)
                except Exception as e: print("idle_fill_error", sid, type(e).__name__, flush=True)
        if jobs:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(64, len(jobs))) as ex: list(ex.map(run_node, list(jobs)))

def sync_dry(n, seat):
    """refill.py --sync-dry N SEAT: boundary simulation, no dispatch. Assume every GPU on the live endpoints is free (the previous epoch
    finished) and N waiting seats with SEAT's head; print the per-node placement and the sync-burst start offsets."""
    eps = sorted(live_endpoints() or []); slots = []; notready = 0
    for ep in eps:
        h, p = ep.rsplit(":", 1); p = int(p)
        if h not in ALLOWED: continue
        if not node_ready(h, p, seat): notready += 1; continue
        rg = ssh(h, p, "nvidia-smi --query-gpu=index --format=csv,noheader,nounits", 40)
        for k, g in enumerate(int(x) for x in rg.stdout.split() if x.isdigit()): slots.append((ep, k, g))
    slots.sort(key=lambda x: (x[1], x[0])); use = slots[:n]
    per = {}
    for ep, k, g in use: per.setdefault(ep, []).append(k * SYNC_STAGGER_S)
    print(json.dumps({"seats": n, "ready_gpus": len(slots), "nodes_ready": len({x[0] for x in slots}), "nodes_not_ready_for_head": notready,
                      "placed": len(use), "would_hold": len(use) < n, "nodes_used": len(per), "max_start_offset_s": max((max(v) for v in per.values()), default=0),
                      "per_node_offsets_s": sorted(len(v) for v in per.values())}))

if __name__ == "__main__":
    if "--sync-dry" in _sys.argv:
        i = _sys.argv.index("--sync-dry"); sync_dry(int(_sys.argv[i + 1]), _sys.argv[i + 2]); raise SystemExit(0)
    while True:
        try: step()
        except Exception as e: print("refill_error", type(e).__name__, str(e)[:200], flush=True)
        try: fill_idle()
        except Exception as e: print("refill_idle_error", type(e).__name__, str(e)[:200], flush=True)
        (R / "refill.heartbeat").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        time.sleep(60)
