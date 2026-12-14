#!/usr/bin/env python3
# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13): crown freeze at decision time (AV crownfreeze.py) right before a SEQ
# crown; an active freeze crowns ONLY its winner; without a freeze the EARLIEST crossing (record finished_at) is chosen, not highest z.
"""crownwatch.py [--arm] [--loop] [--interval S]   (box; pm2 service sn120-crownwatch)
Automatic SN120 liquid-network crowning, per Jacob t952u/t953u/t956u-t958u:
  Phase 1 (head still BASELINE 787147e2): drain the whole current queue with NO install, finish every gate win's confirmation
    (auto-launch any missing one), then crown the single confirmed challenger with the highest confirmation z (z>0.5 on tasks
    2000:4000, delta>0), via golive.sh --execute.
  Phase 2 (after the first crown): crown immediately whenever a challenger passes confirmation on the CURRENT head (higher z if two);
    NO bulk retest: only new/changed submissions after the crown are queued (newsubs.py --apply).
Guards: observe-only without --arm; one golive at a time (flock + pgrep on box and AV); preflight (LoRA sha == record, fold base_hash ==
record merged_weights_sha256, golive dry run passes and the real journal is unchanged); golive.sh/apply_head.py abort on any mismatch;
after any failed or interrupted golive the watcher FREEZES (no retry; the head may have moved) and writes GOLIVE_FAILED + WATCHER_DOWN.
Errors/death -> /workspace/sn120-kingbox/WATCHER_DOWN. Heartbeat: crownwatch.heartbeat. UTC only.
2026-12-13 (Validator crown-atomic fast path): if /workspace/sn120-kingbox/GOLIVE_FAST_ENABLED exists AND headapply/golive_fast.sh
  exists, the preflight dry run and the --execute run use golive_fast.sh (else golive.sh; recorded in state crowning.script).
  Fallback: if golive_fast.sh --execute fails (rc!=0), its log has no "FASTMARK journal_begin" line (printed right before
  apply_head.py --execute), the AV journal sha is unchanged AND AV kingbank/CURRENT is still the old head, golive.sh --execute
  runs once (log ...-fallback.log); any other failure freezes as before.
  Freeze watchdog: every cycle, if crownfreeze.py status shows DISPATCH_FROZEN older than CW_FREEZE_IDLE_MAX_S (default 1200 s)
  and no go-live/apply/fold/bank process runs on box or AV, it unfreezes (armed only); only a successful unfreeze is recorded and
  flagged (that head is never re-frozen); a failed unfreeze is logged at most once per 10 min.
  The crown then proceeds without a freeze, as before."""
import os as _ep_os, sys as _ep_sys
if _ep_os.path.exists("/workspace/sn120-kingbox/EPOCH_CUTOVER_PAUSE"):
    print("crownwatch: EPOCH_CUTOVER_PAUSE present (Jacob t1364u); old-rule crowning retired, exiting"); _ep_sys.exit(0)

import calendar, fcntl, json, os, re, signal, subprocess, sys, time, atexit, traceback
from pathlib import Path
D = Path("/workspace/sn120-cutover2"); KB = Path("/workspace/sn120-kingbox"); HA = KB / "headapply"
STATE = D / "crownwatch.state.json"; LOG = D / "crownwatch.log"; HB = D / "crownwatch.heartbeat"
FLAG = KB / "WATCHER_DOWN"; AVR = "/home/operator/sn120-liquid"; BASELINE = "787147e2"
ARM = "--arm" in sys.argv; LOOP = "--loop" in sys.argv
INTERVAL = int(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 90
CONF_Z = 0.5
FAST_FLAG = KB / "GOLIVE_FAST_ENABLED"  # 2026-12-13: golive_fast.sh opt-in (both the flag and headapply/golive_fast.sh must exist)
FREEZE_IDLE_MAX_S = int(os.environ.get("CW_FREEZE_IDLE_MAX_S", "1200"))  # freeze watchdog: max age of a crown freeze with no go-live running
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def log(*a):
    line = utc() + " " + " ".join(str(x) for x in a)
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)
def flag(who, reason):
    with open(FLAG, "a") as f: f.write(f"{utc()} {who} {reason}\n")
    log("WATCHER_DOWN flag:", who, reason)
def av(cmd, t=300, inp=None):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", cmd], capture_output=True, text=True, timeout=t, input=inp)
def st_load(): return json.loads(STATE.read_text()) if STATE.exists() else {"crowns": [], "launches": {}, "prep_attempts": 0, "halted": None, "crowning": None}
def st_save(s): STATE.write_text(json.dumps(s, indent=1))
def hb(info): HB.write_text(json.dumps({"utc": utc(), "ts": time.time(), "pid": os.getpid(), "arm": ARM, "info": info}))
def scan():
    p = av("python3 %s/cw_scan.py" % AVR, 360)
    for l in p.stdout.splitlines():
        if l.startswith("JSON"): return json.loads(l[4:])
    raise RuntimeError("scan failed rc=%s %s" % (p.returncode, p.stderr[-200:]))
def golive_running():
    a = subprocess.run("pgrep -f '[g]olive.sh|[g]olive_fast.sh|[a]pply_head.py|[c]2000bank.sh' | grep -v $$ | head -1", shell=True, capture_output=True, text=True).stdout.strip()
    b = av("pgrep -f '[a]pply_head.py|[f]old_local.py|[s]wap_seats.sh|[b]ank_burst.py|[p]ushhead_fold.sh|[k]ingbox_fold.sh|[n]ode_fold.py' | head -1", 60).stdout.strip()  # fix 19:55Z: bracket regex so pgrep does not match its own ssh command line (was always true, crown skipped forever)
    return bool(a or b)
def golive_script():
    return "golive_fast.sh" if FAST_FLAG.exists() and (HA / "golive_fast.sh").exists() else "golive.sh"
def run_golive(script, w, env, logf):
    """run `bash <script> <w> --execute` in HA (own session), heartbeat every 20 s, give up waiting after 6 h (rc 98)."""
    f = open(logf, "w")
    pr = subprocess.Popen(["bash", script, w, "--execute"], cwd=HA, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while pr.poll() is None:
        hb("golive %s running %ds" % (w, time.time() - t0)); time.sleep(20)
        if time.time() - t0 > 6 * 3600: break
    return pr.poll() if pr.poll() is not None else 98
def fast_fallback_ok(state, logf):
    """golive_fast.sh failed: True only if it provably changed nothing (no "FASTMARK journal_begin" line, journal and CURRENT unchanged)."""
    try: txt = Path(logf).read_text(errors="replace")
    except Exception as e: log("cannot read", logf, type(e).__name__, "; no fallback"); return False
    if "FASTMARK journal_begin" in txt: return False  # golive_fast.sh prints it immediately before apply_head.py --execute
    cr = state["crowning"]; js = journal_sha()
    if not js or js != cr.get("journal_before"): return False
    cur = av("cat %s/kingbank/CURRENT" % AVR, 60).stdout.strip()
    return bool(cur) and cur == cr["old"]
def freeze_watchdog(state):
    """a stuck crown freeze must never idle the eval GPUs indefinitely: unfreeze if older than FREEZE_IDLE_MAX_S with no go-live running."""
    try:
        p = av("cd %s && python3 crownfreeze.py status 2>&1" % AVR, 120)
        j = None
        for l in p.stdout.splitlines():
            if l.startswith("STATUS "): j = json.loads(l[7:]); break
        if j is None: log("freeze watchdog: no STATUS line rc=%s %s" % (p.returncode, (p.stdout + p.stderr)[-200:].replace("\n", " | "))); return
        d = j.get("dispatch_frozen")
        if d is None: return
        parts = str(d).split()
        head8, frozen_at = parts[0], parts[-1]
        if not re.match(r"^[0-9a-f]{8}$", head8): log("freeze watchdog: unexpected DISPATCH_FROZEN", repr(d)[:120]); return
        age = int(time.time() - calendar.timegm(time.strptime(frozen_at, "%Y-%m-%dT%H:%M:%SZ")))
        if age <= FREEZE_IDLE_MAX_S: return
        if golive_running(): return  # a running go-live legitimately holds the freeze (it uses the freed GPUs for the bank)
        if not ARM: log("FREEZE WATCHDOG (observe-only): would unfreeze", head8, "frozen %ds, no go-live running" % age); return
        o = av("cd %s && python3 crownfreeze.py unfreeze %s --reason 'watchdog: frozen %ds with no go-live running' 2>&1" % (AVR, head8, age), 300)
        out = (o.stdout + o.stderr).strip().replace("\n", " | ")[:600]
        if o.returncode != 0 or "UNFROZEN" not in o.stdout:
            if time.time() - state.get("freeze_watchdog_err_ts", 0) >= 600:
                state["freeze_watchdog_err_ts"] = time.time(); st_save(state)
                log("FREEZE WATCHDOG: unfreeze of", head8, "FAILED rc=%s (frozen %ds; retried every cycle, logged every 10 min):" % (o.returncode, age), out)
            return
        log("FREEZE WATCHDOG: unfroze", head8, age, out)
        state.setdefault("freeze_watchdog", {})[head8] = utc(); st_save(state)
        flag("crownwatch", "freeze watchdog unfroze %s after %ds (no go-live running)" % (head8, age))
    except Exception as e:
        log("freeze watchdog error:", type(e).__name__, str(e)[:300])
def passes(rec, grec):
    if not rec or rec.get("z") is None: return False
    if rec["status"] in (None, "infra", "invalid"): return False
    return rec["n"] == 2000 and rec["z"] > CONF_Z and (rec.get("delta") or 0) > 0 and \
        (rec["uid"], rec["hotkey"], rec["batch"]) == (grec["uid"], grec["hotkey"], grec["batch"])
def conf_name(g): return "c" + re.sub(r"-r\d+$", "", g)
def prep_missing(s, state):
    """try to prepare unprepared line miners (dedup against existing seats); counts attempts."""
    stage = "prep-stage-auto"
    cmd = ("cd %s && rm -rf %s && SN120_CODE=%s/code timeout 900 venv/bin/python prepq.py https://affine.io/mining.json %s 60 "
           "irt-fc0e94b908e4da813d0053c62c07f2e1b1bd930de4553b2f77e6e58e5099da55 | tail -3; python3 movestage.py %s | cut -c1-300" % (AVR, stage, AVR, stage, stage))
    out = av(cmd, 1000).stdout.strip(); state["prep_attempts"] = state.get("prep_attempts", 0) + 1
    state["prep_ts"] = time.time()
    if re.search(r"moved [1-9]", out): state["prep_attempts"] = 0  # progress: new seats staged -> the 4-attempt cap restarts (fix 15:43Z: cap was global, new submissions after 11:49Z were never prepared)
    log("auto-prep unprepared miners:", out.replace("\n", " | ")[:400])
def launch_missing(s, state, missing):
    if not s["c2000_ready"]: log("confirmation bank for", s["current_head"], "not pushed yet; cannot launch", missing); return
    g = missing[0]; c = conf_name(g)
    if not re.match(r"^[0-9a-zA-Z-]+$", g): return
    if s["idle_gpus"]: hp = s["idle_gpus"][0]; x = "-"
    elif s["newest_started"]: hp = s["newest_started"][0][1]; x = s["newest_started"][0][2]
    else: log("no GPU to place", c); return
    h, p, gpu = hp.split(":")
    if not re.match(r"^[0-9.]+$", h) or not p.isdigit(): return
    out = av("cd %s && bash launchconf2.sh %s %s %s %s %s %s 2>&1 | tail -3" % (AVR, g, c, h, p, gpu, x), 300).stdout.strip()
    log("auto-launched confirmation", c, "on", hp, "displacing", x, "->", out.replace("\n", " | ")[:300])
    state["launches"][c] = utc()
def launch_retries(s, state):
    """Dec 10 14Z fix: a crash-requeued confirmation c...-rN is a seat nobody places (refill skips c* in fill_idle and picks the finish-path seat
    in sorted order, so it sits behind every undispatched numeric seat). Place ONE unstarted retry per cycle: idle GPU first, else displace the newest
    started non-confirmation seat (same as launch_missing). Bank is pushed by launchretry.sh."""
    un = s.get("unstarted_confs") or []
    if not un or not s["c2000_ready"]: return
    c = un[0]
    if not re.match(r"^[0-9a-zA-Z-]+$", c): return
    if s["idle_gpus"]: hp = s["idle_gpus"][0]; x = "-"
    elif s["newest_started"]: hp = s["newest_started"][0][1]; x = s["newest_started"][0][2]
    else: log("no GPU to place retry", c); return
    h, p, gpu = hp.split(":")
    if not re.match(r"^[0-9.]+$", h) or not p.isdigit(): return
    out = av("cd %s && bash launchretry.sh - %s %s %s %s %s 2>&1 | tail -3" % (AVR, c, h, p, gpu, x), 300).stdout.strip()
    log("auto-placed retry confirmation", c, "on", hp, "displacing", x, "->", out.replace("\n", " | ")[:300])
def ensure_fold(w, rec, head8):
    """fold on demand + verification; returns (ok, why)"""
    lora = "%s/loras/%s" % (AVR, w)
    p = av("cd %s && test -s loras/%s/train_report.json && sha256sum loras/%s/adapter_model.safetensors | cut -d' ' -f1" % (AVR, w, w), 120)
    sha = p.stdout.strip()
    if not sha: return False, "no saved LoRA for %s" % w
    if rec["adapter_sha"] and sha != rec["adapter_sha"]: return False, "LoRA sha %s != confirmation record %s" % (sha[:8], rec["adapter_sha"][:8])
    chk = "cd %s/headapply && python3 -c \"import json;print(json.load(open('folds/%s/fold.json'))['base_hash'])\" 2>/dev/null" % (AVR, w)
    bh = av(chk, 60).stdout.strip()
    if not bh:
        log("fold on demand for", w, "on", head8)
        r = av("cd %s/headapply && rank=$(python3 -c \"import json;print(json.load(open('../loras/%s/adapter_config.json'))['r'])\") && "
               "SN120_CODE=%s/code ../venv/bin/python fold_local.py %s ../loras/%s $rank folds/%s 32 2>&1 | tail -2" % (AVR, w, AVR, head8, w, w), 3600)
        log("fold output:", r.stdout.strip()[:300]); bh = av(chk, 60).stdout.strip()
        if not bh: return False, "fold failed"
    if bh != rec["tested_base"]: return False, "fold base_hash %s != record merged_weights_sha256 %s" % (bh[:8], rec["tested_base"][:8])
    return True, "fold ok base %s lora %s" % (bh[:8], sha[:8])
def journal_sha(): return av("sha256sum %s/state/journal.jsonl | cut -c1-16" % AVR, 60).stdout.strip()
def link_heads(w, newh8):
    cmd = ("cd %s/headapply && python3 - <<'EOF'\nimport json,os\nfrom pathlib import Path\nf=json.load(open('folds/%s/fold.json'))\nH=Path('heads/%s')\n"
           "for kind,dig in (('base',f['base_hash']),('master',f['master_digest'])):\n    c=H/kind/'cache'; c.mkdir(parents=True,exist_ok=True)\n"
           "    l=c/dig\n    if not l.exists(): l.symlink_to(Path('%s/headapply/folds/%s')/kind)\nprint(sorted(os.listdir(H/'base'/'cache')),sorted(os.listdir(H/'master'/'cache')))\nEOF" % (AVR, w, newh8, AVR, w))
    return av(cmd, 120).stdout.strip()
def seq_lora(w, seat):
    """SEQ-Balanced winner: the evaluated LoRA rides in results/<seat>/seat.tgz (runner keeps work/lora-keep on a seq win)."""
    cmd = ("cd %s && mkdir -p loras/%s && python3 - %s %s <<'EOF'\nimport tarfile,sys,shutil\nfrom pathlib import Path\n"
           "seat,w=sys.argv[1],sys.argv[2]; out=Path('loras')/w; n=0\nwith tarfile.open('results/%%s/seat.tgz'%%seat) as t:\n"
           "    for m in t.getmembers():\n        if m.isfile() and '/lora-keep/' in '/'+m.name:\n"
           "            (out/Path(m.name).name).write_bytes(t.extractfile(m).read()); n+=1\nprint('extracted',n)\nEOF") % (AVR, w, seat, w)
    return av(cmd, 300).stdout.strip()
def crown_seq(name, r, s, state):
    w = "s" + re.sub(r"-r\d+$", "", name)
    if not re.match(r"^[0-9a-zA-Z-]+$", w): return
    if ARM: log("seq winner LoRA:", seq_lora(w, name))
    crown(w, name, name, r, r, s, state, seq=True)
def crown(w, g, c, rec, grec, s, state, seq=False):
    head8 = s["current_head"]
    log("CROWN candidate", w, "gate", g, "conf", c, "conf z", round(rec["z"], 3), "head", head8, "arm" if ARM else "OBSERVE")
    if not ARM: return
    b = state.get("blocked", {}).get(c)
    if b and time.time() - b["ts"] < 1800 and b["why"] != "no saved LoRA for %s" % w: log("crown of", c, "blocked recently:", b["why"]); return
    lockf = open(D / "golive.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: log("golive lock held; skip"); return
    if golive_running(): log("another golive/apply/fold process is running; skip"); return
    ok, why = ensure_fold(w, rec, head8)
    log("preflight lora/fold:", ok, why)
    if not ok: state.setdefault("blocked", {})[c] = {"why": why, "ts": time.time()}; (KB / "CROWN_BLOCKED").write_text("%s %s %s\n" % (utc(), c, why)); return
    j0 = journal_sha(); env = dict(os.environ, GOLIVE_GATE=g, GOLIVE_CONF=c, GOLIVE_SEQ="1" if seq else "0")
    script = golive_script()
    dry = subprocess.run(["bash", script, w], cwd=HA, env=env, capture_output=True, text=True, timeout=1800)
    (HA / ("golive-%s-preflight-dry.log" % w)).write_text(dry.stdout + dry.stderr)
    j1 = journal_sha()
    if dry.returncode != 0 or j0 != j1 or not j0:
        why = "preflight dry run rc=%s journal %s->%s" % (dry.returncode, j0, j1); log("PREFLIGHT FAILED:", why); state.setdefault("blocked", {})[c] = {"why": why, "ts": time.time()}; (KB / "CROWN_BLOCKED").write_text("%s %s %s\n" % (utc(), c, why))
        if j0 != j1: state["halted"] = "journal changed during dry run"; flag("crownwatch", "journal changed during dry run; frozen")
        return
    old = av("cat %s/kingbank/CURRENT" % AVR, 60).stdout.strip()
    state["crowning"] = {"w": w, "gate": g, "conf": c, "old": old, "start": utc(), "journal_before": j0, "seq": seq, "script": script}; st_save(state)
    logf = HA / ("golive-%s-exec-%s.log" % (w, utc().replace(":", "")))
    log("EXECUTING golive", w, "script", script, "log", logf)
    rc = run_golive(script, w, env, logf)
    if rc != 0 and script == "golive_fast.sh" and fast_fallback_ok(state, logf):
        log("golive_fast failed before the journal step (rc=%s, no FASTMARK journal_begin); falling back to golive.sh" % rc)
        state["crowning"].update(script="golive.sh", fast_rc=rc, fast_log=str(logf)); st_save(state)
        logf = HA / ("golive-%s-exec-%s-fallback.log" % (w, utc().replace(":", "")))
        log("EXECUTING golive", w, "script", "golive.sh", "(fallback) log", logf)
        rc = run_golive("golive.sh", w, env, logf)
    finish_crown(state, rc, logf)
def finish_crown(state, rc, logf):
    cr = state["crowning"]; new = av("cat %s/kingbank/CURRENT" % AVR, 60).stdout.strip()
    if rc == 0 and new != cr["old"]:
        out = link_heads(cr["w"], new); log("heads linked for", new, out[:200])
        state["crowns"].append({"w": cr["w"], "gate": cr["gate"], "conf": cr["conf"], "old": cr["old"], "new": new, "utc": utc(), "log": str(logf)})
        state["crowning"] = None; st_save(state)
        (KB / "CROWNED").write_text(json.dumps(state["crowns"], indent=1))
        log("CROWNED", cr["w"], cr["old"], "->", new)
        # stale-head abort happened in swap_seats; honour each aborted/unscored paid eval ONCE on the new head (free, ledger-bounded)
        o = av("cd %s && test -f state/aborted-at-crown-%s.json && venv/bin/python carryfwd.py aborted %s $(python3 -c \"import json;print(' '.join(json.load(open('state/aborted-at-crown-%s.json'))))\") 2>&1 | tail -30" % (AVR, new, new, new), 1800).stdout.strip()
        log("aborted-at-crown free re-evals:", o.replace("\n", " | ")[:1200])
    else:
        state["halted"] = "golive %s rc=%s head %s->%s (see %s)" % (cr["w"], rc, cr["old"], new, logf); st_save(state)
        (KB / "GOLIVE_FAILED").write_text(state["halted"] + "\n"); flag("crownwatch", "golive failed; watcher frozen (no retry): " + state["halted"])
def cycle(state):
    if not (state.get("crowning") and golive_running()): freeze_watchdog(state)
    s = scan(); head = s["current_head"]
    if state.get("crowning"):
        if golive_running(): hb("golive running"); log("golive in progress; waiting"); return
        # interrupted golive (watcher restarted): never retry
        cr = state["crowning"]; new = av("cat %s/kingbank/CURRENT" % AVR, 60).stdout.strip()
        logs = sorted(HA.glob("golive-%s-exec-*.log" % cr["w"])); lf = logs[-1] if logs else "?"
        tail = lf.read_text()[-300:] if logs else ""
        finish_crown(state, 0 if ("network repointed" in tail or "c2000 confirmation bank build started" in tail) else 99, lf); return
    if state.get("halted"): hb("halted: " + state["halted"]); return
    phase = 1 if head == BASELINE else 2
    gw, confs = s["gate_wins"], s["confs"]
    passers, pending, missing = [], [], []
    for g, gr in gw.items():
        c = conf_name(g); rec = confs.get(c)
        if rec is None and c not in confs and c not in s["assigned_confs"]: missing.append(g); continue
        # fix 15:48Z: an infra record is NOT a finished confirmation; the crash-requeue seat c...-rN is the live retry. Use the latest -rN variant.
        vs = sorted((int(k.rsplit("-r", 1)[1]), k) for k in confs if re.fullmatch(re.escape(c) + r"-r\d+", k))
        if vs and (rec is None or rec["status"] in (None, "infra")): c = vs[-1][1]; rec = confs[c]
        if rec is not None and rec["status"] in (None, "infra"): rec = None
        if rec is None: pending.append(c); continue
        if rec["head"] != head: continue
        if passes(rec, gr): passers.append((rec["z"], g, c, rec, gr))
    if missing: launch_missing(s, state, missing)
    elif not state.get("crowning"): launch_retries(s, state)
    drained = s["unjudged_prepared"] == 0 and s["undispatched"] == 0
    paused = phase == 1 and (D / "PAUSE_NEW_SUBS").exists()  # Jacob t986u: pause new submissions until this epoch crowns
    if paused and s["unprepared_unjudged"] > 0: log("new submissions paused until crown; leaving", s["unprepared_unjudged"], "unprepared")
    if s["unprepared_unjudged"] > 0 and phase == 1 and not paused:
        if state.get("prep_attempts", 0) < 4: prep_missing(s, state)
        elif time.time() - state.get("prep_ts", 0) > 600: prep_missing(s, state)  # keep retrying every 10 min after the cap: new submissions keep arriving
        if state.get("prep_attempts", 0) >= 4 and drained: log("proceeding despite", s["unprepared_unjudged"], "unprepared valid miners (prep failed 4x; e.g. changed batch)")
    summary = {"head": head, "phase": phase, "unjudged_prepared": s["unjudged_prepared"], "undispatched": s["undispatched"], "unprepared": s["unprepared_unjudged"],
               "seq_wins": sorted((s.get("seq_wins") or {})), "s4000_ready": s.get("s4000_ready"), "gate_wins": len(gw), "conf_passers": [(c, round(z, 3)) for z, g, c, _, _ in passers], "pending_confs": pending, "missing_confs": missing, "running": s["running"]}
    hb(summary); log(json.dumps(summary))
    if phase == 1:
        if not drained or (not paused and s["unprepared_unjudged"] > 0 and state.get("prep_attempts", 0) < 4) or pending or missing: return
    if phase == 2:
        # post-crown: queue only new/changed submissions
        snap = "queue-at-crown-%s.json" % head
        o = av("cd %s && test -f %s && python3 newsubs.py %s --apply 2>&1 | tail -4 | cut -c1-300" % (AVR, snap, snap), 1000).stdout.strip()
        if o: log("newsubs:", o.replace("\n", " | ")[:400])
    # SEQ-Balanced: a sequential win on the CURRENT head crowns directly (no confirmation round); higher z wins if two
    crowned = {x.get("gate") for x in state.get("crowns", [])}
    seqw = sorted(((r["z"], n, r) for n, r in (s.get("seq_wins") or {}).items() if n not in crowned), key=lambda t: -t[0])
    # crown freeze (AV crownfreeze.py): the FIRST crossing on a head is frozen at decision time and is the only seat crowned on it.
    fz = s.get("frozen")
    if fz and fz.get("head8") == head:
        pick = [t for t in seqw if t[1] == fz.get("winner")]
        if pick: seqw = pick
        elif any(str(e).startswith((str(fz.get("winner")) + " ", "FATAL")) for e in s.get("decontam_errors") or []):
            log("frozen winner", fz.get("winner"), "not screened this cycle (decontam error); freeze held, no crown"); seqw = []
        else:
            log("frozen winner not crownable", fz.get("winner"), "on", head, "(not in seq_wins, e.g. disqualified); unfreezing so the network resumes")
            if ARM:
                o = av("cd %s && python3 crownfreeze.py unfreeze %s --reason 'frozen winner not crownable' 2>&1" % (AVR, head), 300)
                log("crown unfreeze:", (o.stdout + o.stderr).strip().replace("\n", " | ")[:400])
            seqw = []  # next cycle: no freeze, the earliest remaining crossing (if any) is frozen and crowned
    else:
        fz = None
        seqw.sort(key=lambda t: (t[2].get("finished_at") or "9999", -t[0]))  # earliest crossing first (ties: higher z)
    if phase == 2:
        # one-time free carry-forward: SEQ passers on a superseded head (another model crowned first) never enter the king list;
        # each gets exactly one free re-eval on the new head (carryfwd.py passer: ledger, -cf1 seats are never carried again)
        done_cf = set(state.setdefault("carried", []))
        sup = [n for n in (s.get("seq_superseded") or {}) if n not in crowned and n not in done_cf]
        if sup:
            o = av("cd %s && venv/bin/python carryfwd.py passer %s %s 2>&1 | tail -20" % (AVR, head, " ".join(x for x in sup if re.match(r"^[0-9a-zA-Z-]+$", x))), 1800).stdout.strip()
            log("carry-forward (superseded SEQ passers):", o.replace("\n", " | ")[:1200]); state["carried"] = sorted(done_cf | set(sup))
    if seqw and (not passers or seqw[0][0] >= max(t[0] for t in passers)):
        z, n, r = seqw[0]; log("SEQ crown candidate", n, "z %.3f lnLambda %.3f n %s" % (z, r["ln_lambda"], r["n"]))
        if ARM and not fz and re.match(r"^[0-9a-f]{8}$", head) and re.match(r"^[0-9a-zA-Z-]+$", n) and head not in (state.get("freeze_watchdog") or {}):
            try:  # the freeze must never block a crown: any failure is logged and the crown proceeds as before
                o = av("cd %s && python3 crownfreeze.py freeze %s %s 2>&1" % (AVR, head, n), 1200)
                log("crown freeze rc=%s:" % o.returncode, (o.stdout + o.stderr).strip().replace("\n", " | ")[:600])
                m = re.search(r"^FROZEN (\{.*\})$", o.stdout, re.M)
                w = json.loads(m.group(1)).get("winner") if m else None
                if w and w != n:  # a freeze already stood for another seat: it is the only crown on this head
                    if w not in (s.get("seq_wins") or {}): log("frozen winner", w, "not in this scan; crown deferred to next cycle"); return
                    n, r = w, s["seq_wins"][w]; z = r["z"]; log("SEQ crown candidate (frozen winner)", n)
            except Exception as e:
                log("crown freeze failed (crown continues):", type(e).__name__, str(e)[:200])
        crown_seq(n, r, s, state)
    elif passers:
        passers.sort(key=lambda t: -t[0]); z, g, c, rec, gr = passers[0]
        crown("c" + g.split("-")[0], g, c, rec, gr, s, state)
    elif phase == 1: log("drained and all confirmations done: no challenger passed (z>%.1f); nothing to crown" % CONF_Z)
def main():
    state = st_load()
    atexit.register(lambda: None)
    def term(sig, fr):
        flag("crownwatch", "terminated by signal %s" % sig); sys.exit(0)
    signal.signal(signal.SIGTERM, term)
    log("crownwatch start", "ARMED" if ARM else "observe-only", "loop" if LOOP else "once")
    fails = 0
    while True:
        try:
            cycle(state); st_save(state); fails = 0
        except Exception as e:
            fails += 1; log("cycle error:", type(e).__name__, str(e)[:300], traceback.format_exc()[-300:].replace("\n", " | "))
            if fails == 3: flag("crownwatch", "3 consecutive cycle errors: %s %s" % (type(e).__name__, str(e)[:150]))
        if not LOOP: return
        time.sleep(INTERVAL)
if __name__ == "__main__":
    try: main()
    except SystemExit: raise
    except BaseException as e:
        flag("crownwatch", "fatal %s %s" % (type(e).__name__, str(e)[:200])); raise
