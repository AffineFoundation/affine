#!/usr/bin/env python3
"""bankguard.py [--arm] [--loop] [--interval S] [--selftest]   (box; pm2 service sn120-bankguard)   AFF-154, Jacob 2026-12-13 03:00 UTC.
Automatic king-bank deepening guard for the SN120 liquid network (SEQ-Balanced).
Trigger (per head, judged ONLY on finished evals that used the head's live bank, matched by king_bank_digest):
  >= 20 finished valid evals (status win/lost; infra/interrupted/no_decision/invalid ignored), 0 crowns (status win) on the head,
  and median paired delta < -0.5 pp.
Action (once per head, state file per head; K capped at 16): an extra king pass that raises the head's live bank from K to
min(2K, 16) (K=8 -> K=16; a legacy K=2 bank -> K=8): kb_prep KB_K=<target> on AV, kb_merge reuses every existing byte-identical
king rollout (samples 0..K-1 are identical requests), the king box samples only the missing samples, kb_grade (E-fraction gate),
pushbank, PUSHED. seqify then gives every NEW seat the deeper bank (highest-K PUSHED bank). Running evals are untouched.
Never touches vLLM/engines (uses the king box's existing resume_sampler.sh), never runs while golive or another bank build is in
progress, never loops: state/bankguard/<head8>.json records the pass; a failed pass freezes that head for a human.
Alerts: one line in /workspace/sn120-kingbox/BANKGUARD_ALERTS (and WATCHER_DOWN on failure) + AV state file (published in
evals.json head.bank_guard) so the hourly routine / Comms can tell #120. Observe-only without --arm. UTC only."""
import fcntl, json, os, statistics, subprocess, sys, time, traceback
from pathlib import Path
D = Path("/workspace/sn120-cutover2"); KBX = Path("/workspace/sn120-kingbox"); KBSH = "/workspace/sn120-liquid-watch/kb.sh"
LOG = D / "bankguard.log"; HB = D / "bankguard.heartbeat"; ALERTS = KBX / "BANKGUARD_ALERTS"; FLAG = KBX / "WATCHER_DOWN"
AVR = "/home/operator/sn120-liquid"; AVSTATE = AVR + "/state/bankguard"
ARM = "--arm" in sys.argv; LOOP = "--loop" in sys.argv
INTERVAL = int(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 300
MIN_SEATS, MEDIAN_PP, K_MAX = 20, -0.5, 16
VALID = ("win", "lost")
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def log(*a):
    line = utc() + " " + " ".join(str(x) for x in a)
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)
def alert(msg):
    with open(ALERTS, "a") as f: f.write(f"{utc()} {msg}\n")
    log("ALERT", msg)
def av(cmd, t=300):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", cmd], capture_output=True, text=True, timeout=t)
def kb(cmd, t=300):
    return subprocess.run([KBSH, cmd], capture_output=True, text=True, timeout=t)
def hb(info): HB.write_text(json.dumps({"utc": utc(), "ts": time.time(), "pid": os.getpid(), "arm": ARM, "info": info}))

def decide(evals, head_full, live_digest, crowned_on_head=False):
    """Pure trigger rule. evals: public evals.json rows. Returns (trigger, info)."""
    rows = [e for e in evals if (e.get("head_version_id") or "") == head_full and e.get("status") in VALID]
    crowns = sum(1 for e in rows if e.get("status") == "win") + (1 if crowned_on_head else 0)
    on_bank = [e for e in rows if live_digest and e.get("king_bank_digest") == live_digest and isinstance(e.get("delta"), (int, float))]
    med = statistics.median(100.0 * e["delta"] for e in on_bank) if on_bank else None
    trig = len(on_bank) >= MIN_SEATS and crowns == 0 and med is not None and med < MEDIAN_PP
    return trig, {"finished_seats": len(on_bank), "finished_seats_any_bank": len(rows), "crowns": crowns,
                  "median_delta_pp": round(med, 3) if med is not None else None}

AV_PROBE = r'''
import json, hashlib, sys
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); KB = R / "kingbank"
h8 = (KB / "CURRENT").read_text().strip()
banks, building = [], []
for d in sorted(KB.glob(h8 + "-s4000*")):
    if not d.is_dir(): continue
    if (d / "PUSHED").exists() and (d / "bank.json").exists():
        b = (d / "bank.json").read_bytes(); j = json.loads(b)
        banks.append({"name": d.name, "k": len(j.get("null_outcomes") or ()), "digest": hashlib.sha256(b).hexdigest(), "head": j.get("head_version_id")})
    else:
        building.append(d.name)
gs = R / "state" / "bankguard" / (h8 + ".json")
print("JSON" + json.dumps({"h8": h8, "banks": banks, "building": building, "guard": json.loads(gs.read_text()) if gs.exists() else None}))
'''
def probe():
    p = subprocess.run(["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", "python3 -"], input=AV_PROBE, capture_output=True, text=True, timeout=120)
    for l in p.stdout.splitlines():
        if l.startswith("JSON"): return json.loads(l[4:])
    raise RuntimeError("AV probe failed rc=%s %s" % (p.returncode, p.stderr[-200:]))
def evals_doc():
    p = av("cat /home/operator/subnet120/affine/website/public/evals.json", 120)
    return json.loads(p.stdout)
def put_state(h8, st):
    st["updated_at"] = utc()
    cmd = ["ssh", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "validator-host", "mkdir -p %s && cat > %s/%s.json.tmp && mv %s/%s.json.tmp %s/%s.json" % (AVSTATE, AVSTATE, h8, AVSTATE, h8, AVSTATE, h8)]
    for i in range(4):  # transient AV ssh hangs must not kill a bank pass (2026-12-14 05:43Z)
        try:
            subprocess.run(cmd, input=json.dumps(st, indent=1), text=True, timeout=90, check=True); return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            if i == 3: raise
            time.sleep(15 * (i + 1))
def busy():
    g = subprocess.run("pgrep -f '[g]olive.sh|[a]pply_head.py|[c]2000bank.sh'", shell=True, capture_output=True, text=True).stdout.strip()
    if g: return "golive running on box"
    if (D / "golive.lock").exists():
        with open(D / "golive.lock") as f:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN)
            except OSError: return "golive lock held"
    a = kb("D=$(cat /root/kingbank/ACTIVE 2>/dev/null); n=$(wc -l < $D/out.jsonl 2>/dev/null || echo 0); t=$(wc -l < $D/requests.jsonl 2>/dev/null || echo 0); echo $D $n $t", 90).stdout.split()
    if len(a) == 3 and int(a[1]) < int(a[2]): return "king box sampler busy on %s (%s/%s)" % (a[0], a[1], a[2])
    return None

def resume():
    try: kb("timeout 60 bash /root/kingbank/resume_sampler.sh </dev/null >/root/kingbank/resume.out 2>&1; cat /root/kingbank/resume.out", 120)
    except subprocess.TimeoutExpired: log("resume_sampler ssh timed out (sampler detaches; progress checked by out.jsonl count)")

def out_size_sha(remote_kb, path):
    """(size, sha256) of a file on the king box (remote_kb=True) or on AV; None on any failure."""
    cmd = "stat -c %%s %s && sha256sum %s | cut -d' ' -f1" % (path, path)
    try: p = kb(cmd, 1800) if remote_kb else av(cmd, 1800)
    except subprocess.TimeoutExpired: return None
    o = p.stdout.split()
    return (int(o[0]), o[1]) if p.returncode == 0 and len(o) == 2 and o[0].isdigit() else None

def av_out_complete(BN, KD, want):
    """True iff AV out.jsonl is byte-identical to the king box's (size+sha256) and has the wanted row count."""
    a = out_size_sha(False, KD + "/out.jsonl")
    if not a: return False
    k = out_size_sha(True, "/root/kingbank/%s/out.jsonl" % BN)
    if not k or a != k: return False
    n = av("wc -l < %s/out.jsonl" % KD, 600).stdout.strip()
    return n.isdigit() and int(n) == want

def copy_back(BN, KD, want):
    """King box -> AV out.jsonl. Resumable (appends from AV .tmp size), gzip on the wire, verified by size+sha256 BEFORE the final mv.
    Fixes 2026-12-14: the old 'cat > tmp && mv tmp out' pipeline renamed a truncated tmp to out.jsonl whenever the ssh pipe died."""
    src = "/root/kingbank/%s/out.jsonl" % BN; tmp = KD + "/out.jsonl.tmp"
    ks = out_size_sha(True, src)
    if not ks: raise RuntimeError("cannot stat king-box out.jsonl")
    for i in range(12):
        t = av("test -f %s && stat -c %%s %s || echo 0" % (tmp, tmp), 120).stdout.strip()
        have = int(t) if t.isdigit() else 0
        if have > ks[0]: av("rm -f %s" % tmp, 60); have = 0
        if have < ks[0]:
            c = "%s 'tail -c +%d %s | gzip -1' | ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 validator-host 'gunzip | cat >> %s'" % (KBSH, have + 1, src, tmp)
            try: subprocess.run(["bash", "-o", "pipefail", "-c", c], timeout=3600)
            except subprocess.TimeoutExpired: pass
        t = av("stat -c %%s %s 2>/dev/null || echo 0" % tmp, 120).stdout.strip()
        if t.isdigit() and int(t) == ks[0]:
            a = out_size_sha(False, tmp)
            if a == ks:
                av("mv %s %s/out.jsonl" % (tmp, KD), 120); return
            log("copy_back sha mismatch, restarting from zero"); av("rm -f %s" % tmp, 60)
        log("copy out.jsonl back attempt %d incomplete (%s/%d bytes); resuming" % (i + 1, t, ks[0])); time.sleep(30)
    raise RuntimeError("copy out.jsonl back failed after 12 resumable attempts")

def deepen(h8, live, target, st):
    """Extra king pass live(K) -> target K. Idempotent per step; raises on any failure."""
    BN = "%s-s4000-k%d" % (h8, target); KD = "%s/kingbank/%s" % (AVR, BN)
    st.update(status="building", bank=BN); put_state(h8, st)
    # (2026-12-14) Idempotent resume: if AV out.jsonl is already byte-identical to the king box's (size+sha256) and complete,
    # skip prep/merge (kb_merge would OVERWRITE out.jsonl with the prefilled rows), sampling and copy-back; go straight to grading.
    rq = av("wc -l < %s/requests.jsonl 2>/dev/null || echo 0" % KD, 120).stdout.strip()
    if rq.isdigit() and int(rq) > 0 and av_out_complete(BN, KD, int(rq)):
        log("AV out.jsonl already complete and verified (size+sha256 == king box, %s rows); skipping prep/merge/sample/copy-back" % rq)
        st.update(progress="%s/%s" % (rq, rq)); put_state(h8, st)
    else:
        # 1) requests for target K on the head's 4000-task draw (from the live bank's own seq seat job)
        o = av("cd %s && J=$(grep -l '\"king_bank_path\": \"/root/liq/kingbank/%s.json\"' seats*/*/job.template.json 2>/dev/null | head -1); "
               "test -n \"$J\" || { echo NOJOB; exit 4; }; mkdir -p %s && KB_K=%d SN120_CODE=%s/current-code venv/bin/python kb_prep.py $J %s >/dev/null && "
               "echo $J > %s/SEATJOB && wc -l < %s/requests.jsonl" % (AVR, live["name"], KD, target, AVR, KD, KD, KD), 900)
        if o.returncode != 0: raise RuntimeError("kb_prep failed: " + (o.stdout + o.stderr)[-300:])
        want = int(o.stdout.strip().splitlines()[-1])
        # 2) reuse every byte-identical king rollout already sampled for this head (exit 2 = some missing, expected)
        srcs = " ".join("kingbank/%s" % b for b in [live["name"]] + [x for x in st.get("other_banks", []) if x != live["name"]])
        o = av("cd %s && python3 kb_merge.py %s %s; true" % (AVR, KD, srcs), 900); log("kb_merge:", o.stdout.strip()[-300:])
        # 3) king box: copy requests + prefilled out, sample only the missing rows with the existing engines
        if kb("test -d /root/kingbank/%s && echo y" % BN, 60).stdout.strip() != "y":
            for f in ("requests.jsonl", "out.jsonl"):
                c = "ssh -o BatchMode=yes validator-host 'cat %s/%s' | %s 'mkdir -p /root/kingbank/%s && cat > /root/kingbank/%s/%s.tmp && mv /root/kingbank/%s/%s.tmp /root/kingbank/%s/%s'" % (KD, f, KBSH, BN, BN, f, BN, f, BN, f)
                if subprocess.run(c, shell=True, timeout=3600).returncode != 0: raise RuntimeError("copy %s to king box failed" % f)
        if kb("cat /root/kingbank/ACTIVE", 60).stdout.strip() != "/root/kingbank/%s" % BN:
            kb("cp -p /root/kingbank/ACTIVE /root/kingbank/ACTIVE.bak-bankguard-$(date -u +%%Y%%m%%dT%%H%%M%%SZ); echo /root/kingbank/%s > /root/kingbank/ACTIVE" % BN, 60)
        resume()
        t0 = time.time()
        while True:
            n = kb("wc -l < /root/kingbank/%s/out.jsonl" % BN, 90).stdout.strip()
            n = int(n) if n.isdigit() else 0
            hb("deepen %s %d/%d" % (BN, n, want)); st.update(progress="%d/%d" % (n, want)); put_state(h8, st)
            if n >= want: break
            if time.time() - t0 > 6 * 3600: raise RuntimeError("king box sampling did not finish within 6 h (%d/%d)" % (n, want))
            resume(); time.sleep(120)
        copy_back(BN, KD, want)
    # 4) grade (E-fraction gate) + push + PUSHED (seqify switches new seats to the deepest PUSHED bank)
    o = av("cd %s && SN120_CODE=%s/current-code venv/bin/python kb_grade.py $(cat %s/SEATJOB) kingbank/%s | tail -2" % (AVR, AVR, KD, BN), 3600)
    if o.returncode != 0: raise RuntimeError("kb_grade failed/rejected: " + (o.stdout + o.stderr)[-300:])
    log("kb_grade:", o.stdout.strip()[-300:])
    o = av("cd %s && ./pushbank.sh %s && touch kingbank/%s/PUSHED" % (AVR, BN, BN), 3600)
    if o.returncode != 0: raise RuntimeError("pushbank failed: " + (o.stdout + o.stderr)[-300:])

def cycle(state):
    pr = probe(); h8 = pr["h8"]
    if not pr["banks"]: hb({"head": h8, "note": "no pushed s4000 bank"}); return
    live = max(pr["banks"], key=lambda b: (b["k"], b["name"]))
    gs = pr["guard"] or {}
    doc = evals_doc(); head_full = live["head"]
    trig, info = decide(doc.get("evals") or [], head_full, live["digest"])
    target = min(K_MAX, 16 if live["k"] >= 8 else 8)
    summary = dict(head=h8, live_bank=live["name"], k_now=live["k"], building=pr["building"], guard=gs.get("status"), trigger=trig, **info)
    hb(summary); log(json.dumps(summary))
    if gs.get("status") == "resume" and ARM:  # human-approved resume of a failed/interrupted pass (idempotent steps)
        st = dict(gs); st.pop("error", None)
        try:
            deepen(h8, live, gs["k_target"], st)
            st.update(status="done", finished_at=utc(), bank="%s-s4000-k%d" % (h8, gs["k_target"])); put_state(h8, st)
            alert("BANK DEEPENED %s: new seats now use %s-s4000-k%d (K=%d). Tell #120." % (h8, h8, gs["k_target"], gs["k_target"]))
        except Exception as e:
            st.update(status="failed", error="%s %s" % (type(e).__name__, str(e)[:300]), failed_at=utc()); put_state(h8, st)
            alert("BANK DEEPENING FAILED %s: %s" % (h8, st["error"]))
            with open(FLAG, "a") as f: f.write("%s bankguard deepening failed on %s: %s\n" % (utc(), h8, st["error"]))
        return
    if gs.get("status") in ("building", "failed") or (gs.get("status") == "done" and gs.get("k_target", 0) >= target):
        return  # once per head (failed = frozen for a human)
    if not trig or live["k"] >= K_MAX: return
    if pr["building"]: log("another bank build in progress on AV:", pr["building"], "- not deepening now"); return
    why = busy()
    if why: log("deepen deferred:", why); return
    st = {"status": "triggered", "head": head_full, "k_now": live["k"], "k_target": target, "triggered_at": utc(), "live_bank": live["name"],
          "other_banks": [b["name"] for b in pr["banks"]], "reason": "%d finished valid seats on %s, %d crowns, median delta %.2f pp < %.1f pp" % (
              info["finished_seats"], live["name"], info["crowns"], info["median_delta_pp"], MEDIAN_PP), **info}
    alert("BANK DEEPENING %s: %s -> K=%d (%s)%s" % (h8, live["name"], target, st["reason"], "" if ARM else " [observe-only, not run]"))
    if not ARM: return
    put_state(h8, st)
    try:
        deepen(h8, live, target, st)
        st.update(status="done", finished_at=utc(), bank="%s-s4000-k%d" % (h8, target)); put_state(h8, st)
        alert("BANK DEEPENED %s: new seats now use %s-s4000-k%d (K=%d). Tell #120." % (h8, h8, target, target))
    except Exception as e:
        st.update(status="failed", error="%s %s" % (type(e).__name__, str(e)[:300]), failed_at=utc()); put_state(h8, st)
        alert("BANK DEEPENING FAILED %s: %s" % (h8, st["error"]))
        with open(FLAG, "a") as f: f.write("%s bankguard deepening failed on %s: %s\n" % (utc(), h8, st["error"]))

def selftest():
    H = "h" * 64; dg = "d" * 64
    def ev(n, delta, status="lost", digest=dg, head=H): return [{"head_version_id": head, "status": status, "delta": delta, "king_bank_digest": digest} for _ in range(n)]
    cases = [
        ("20 seats median -1.0pp -> trigger", ev(20, -0.010), True),
        ("19 seats -> no", ev(19, -0.010), False),
        ("median -0.4pp -> no", ev(25, -0.004), False),
        ("exactly -0.5pp -> no (strict)", ev(25, -0.005), False),
        ("one crown -> no", ev(25, -0.010) + ev(1, 0.02, "win"), False),
        ("infra/interrupted ignored", ev(19, -0.010) + ev(10, -0.02, "infra") + ev(5, -0.02, "interrupted"), False),
        ("old-bank seats ignored", ev(68, -0.013, digest="o" * 64) + ev(5, -0.010), False),
        ("other head ignored", ev(30, -0.010, head="x" * 64), False),
        ("mixed: 20 on bank median -0.6", ev(12, -0.010) + ev(8, 0.001), True),
    ]
    bad = 0
    for name, rows, want in cases:
        got, info = decide(rows, H, dg)
        ok = got == want; bad += not ok
        print(("PASS " if ok else "FAIL ") + name, info)
    print("SELFTEST", "ALL PASS" if not bad else "%d FAILED" % bad); return bad

def main():
    if "--selftest" in sys.argv: sys.exit(1 if selftest() else 0)
    log("bankguard start", "ARMED" if ARM else "observe-only", "loop" if LOOP else "once")
    state = {}
    while True:
        try: cycle(state)
        except Exception as e: log("cycle error:", type(e).__name__, str(e)[:300], traceback.format_exc()[-300:].replace("\n", " | "))
        if not LOOP: return
        time.sleep(INTERVAL)
if __name__ == "__main__":
    main()
