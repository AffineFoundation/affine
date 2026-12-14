#!/usr/bin/env python3
# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
"""crownfreeze.py freeze HEAD8 WINNER_SEAT | status | unfreeze HEAD8 --reason TEXT      (AV, stdlib)

Freeze at decision time: the moment a SEQ crown is decided on the current head (crownwatch, before golive), stop the old head.
  freeze   needs R/CROWNFREEZE_ENABLED, HEAD8 == kingbank/CURRENT and results/WINNER/seat.tgz a win on HEAD8. Idempotent (an active
           state/frozen-HEAD8.json is printed, exit 0). Under .dispatch.lock: DISPATCH_FROZEN (dispatch.sh / refill refuse new seats),
           killed/<seat> markers for every running seat, state/aborted-at-freeze-HEAD8.json (killed running seats, leading "c" stripped,
           + undispatched non-c seats without a result; swap_seats.sh unions it into aborted-at-crown), state/frozen-HEAD8.json
           {head8, winner, winner_finished_at, frozen_at, killed, also_crossed}. Then, lock released, runners on all live endpoints
           are killed in parallel (only /root/liq/seats/*/pid process groups). Seats in also_crossed (other SEQ wins on HEAD8) are
           untouched: after go-live they are seq_superseded and get one free re-eval (carryfwd passer).
  unfreeze removes DISPATCH_FROZEN (the json is kept, with unfrozen_at / unfrozen_reason): aborts a freeze whose go-live is abandoned.
           Killed seats are NOT restarted by unfreeze (they are listed in aborted-at-freeze-HEAD8.json for an operator decision).
  status   prints DISPATCH_FROZEN and the frozen-*.json summaries.
Swap_seats.sh removes DISPATCH_FROZEN at the end of a go-live. Output is one "FROZEN {json}" / "STATUS {json}" line. No IPs, no secrets.
Env (tests): CROWNFREEZE_R (root), CROWNFREEZE_NO_SSH=1 (skip the node kill step), CROWNFREEZE_LOCK_WAIT (s, default 900). UTC only."""
import datetime, fcntl, json, os, re, subprocess, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(os.environ.get("CROWNFREEZE_R", "/home/operator/sn120-liquid"))
A = R / "assignments.jsonl"; FROZEN = R / "DISPATCH_FROZEN"; ST = R / "state"
KILL = ("for f in /root/liq/seats/*/pid; do [ -f \"$f\" ] && kill -- -$(cat \"$f\") 2>/dev/null; done; sleep 8; "
        "for f in /root/liq/seats/*/pid; do [ -f \"$f\" ] && kill -9 -- -$(cat \"$f\") 2>/dev/null; done; echo killed-old-head-runners")


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def norm_utc(v):
    """Record timestamp (ISO string or epoch seconds) -> YYYY-MM-DDTHH:MM:SSZ; None if unparseable."""
    try:
        if isinstance(v, (int, float)): return utc(float(v))
        d = datetime.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        if d.tzinfo is None: d = d.replace(tzinfo=datetime.timezone.utc)
        return d.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OverflowError):
        return None


def rec(seat):
    """record.json from results/<seat>/seat.tgz (same reader as cw_scan.rec), or None."""
    t = R / "results" / seat / "seat.tgz"
    if not t.exists(): return None
    try:
        with tarfile.open(t) as tf:
            m = next(x for x in tf.getmembers() if x.name.endswith("record.json"))
            return json.load(tf.extractfile(m))
    except Exception:
        return None


def finished_at(seat, r):
    return norm_utc((r or {}).get("finished_at")) or utc((R / "results" / seat / "seat.tgz").stat().st_mtime)


def win_on(r, h8):
    return bool(r) and r.get("status") == "win" and (r.get("head_version_id") or "")[:8] == h8


def seq_win_on(r, h8):
    return win_on(r, h8) and (r.get("sequential") or {}).get("verdict", "win") == "win" and (bool(r.get("sequential")) or r.get("n") != 2000)


def lines():
    out = []
    if A.exists():
        for l in A.read_text().splitlines():
            try: out.append(json.loads(l))
            except ValueError: pass
    return out


def live_endpoints():
    f = R / "allowed_endpoints.txt"
    return set(f.read_text().split()) if f.exists() else set()


def running(live, al):
    """Same 'current' logic as swap_seats.sh: last dispatch line per live GPU, minus seats with a seat_finished event."""
    cur, done = {}, set()
    for d in al:
        if d.get("event") == "seat_finished": done.add(d["seat"]); continue
        if "event" in d or not ("host" in d and "port" in d and "gpu" in d): continue
        if f"{d['host']}:{d['port']}" not in live: continue
        cur[(d["host"], d["port"], d["gpu"])] = d["seat"]
    return sorted({s for s in cur.values() if s and s not in done})


def log_event(**kw):
    kw["utc"] = utc()
    with open(A, "a") as f: f.write(json.dumps(kw) + "\n")


def write_json(p, obj):
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n"); os.replace(tmp, p)


def lock():
    lk = open(R / ".dispatch.lock", "w"); deadline = time.time() + float(os.environ.get("CROWNFREEZE_LOCK_WAIT", "900"))
    while True:
        try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB); return lk
        except OSError:
            if time.time() > deadline: lk.close(); return None
            time.sleep(1)


def kill_nodes(live):
    """Kill runner process groups on every live endpoint in parallel (timeout 60 s each). Returns (ok, failed) counts; no IPs printed."""
    if os.environ.get("CROWNFREEZE_NO_SSH") == "1": return len(live), 0
    def one(hp):
        h, p = hp.rsplit(":", 1)
        try:
            r = subprocess.run(["ssh", "-p", p, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", f"UserKnownHostsFile={R}/known_hosts_nodes",
                                f"root@{h}", KILL], capture_output=True, text=True, timeout=60)
            return "killed-old-head-runners" in r.stdout
        except Exception:
            return False
    with ThreadPoolExecutor(max_workers=max(1, min(32, len(live)))) as ex:
        res = list(ex.map(one, sorted(live)))
    return sum(res), len(res) - sum(res)


def die(code, msg):
    print("crownfreeze refused:", msg, file=sys.stderr); sys.exit(code)


def freeze(h8, winner):
    if not (R / "CROWNFREEZE_ENABLED").exists(): die(2, "CROWNFREEZE_ENABLED absent")
    fz = ST / f"frozen-{h8}.json"

    def active(restore=False):
        if fz.exists():
            j = json.loads(fz.read_text())
            if not j.get("unfrozen_at"):
                if restore: FROZEN.write_text(f"{h8} {j['winner']} {j['frozen_at']}\n")  # a concurrent freeze won the lock: undo our early write
                print("FROZEN " + json.dumps(j, sort_keys=True)); return True
        return False
    if active(): return 0  # idempotent; never re-creates DISPATCH_FROZEN (swap_seats may already have removed it after the go-live)
    cur = (R / "kingbank" / "CURRENT").read_text().strip()
    if cur != h8: die(3, f"head {h8} is not the current head {cur}")
    r = rec(winner)
    if not win_on(r, h8): die(4, f"{winner} has no win record on {h8}")
    FROZEN.write_text(f"{h8} {winner} {utc()}\n")  # early: dispatches queued behind the lock already refuse (rewritten under the lock)
    lk = lock()
    if lk is None:
        FROZEN.unlink(missing_ok=True); die(5, ".dispatch.lock not acquired in time")
    try:
        if active(restore=True): return 0
        if fz.exists():  # an earlier freeze on this head was unfrozen: keep it for audit, freeze afresh
            old = json.loads(fz.read_text()); fz.rename(ST / f"frozen-{h8}.unfrozen-{old['unfrozen_at'].replace(':', '')}.json")
        frozen_at = utc()
        FROZEN.write_text(f"{h8} {winner} {frozen_at}\n")
        live, al = live_endpoints(), lines()
        killed = [s for s in running(live, al) if s != winner]
        (R / "killed").mkdir(exist_ok=True)
        for s in killed:
            (R / "killed" / s).write_text(json.dumps({"reason": f"crown freeze {h8}: {winner} crossed; old-head eval stopped at decision time, one free re-eval on the new head"}) + "\n")
        aborted = [s[1:] if s.startswith("c") else s for s in killed]
        started = {d.get("seat") for d in al if d.get("seat")}
        if (R / "seats").is_dir():
            for d in (R / "seats").iterdir():  # same rule as swap_seats.sh
                if d.is_dir() and not d.name.startswith("c") and d.name not in started and not (R / "results" / d.name / "seat.tgz").exists():
                    aborted.append(d.name)
        also = []
        if (R / "results").is_dir():
            for d in sorted((R / "results").iterdir()):
                if d.name != winner and not d.name.startswith(("_", "c", ".")) and seq_win_on(rec(d.name), h8): also.append(d.name)
        ST.mkdir(exist_ok=True)
        write_json(ST / f"aborted-at-freeze-{h8}.json", sorted(set(aborted)))
        out = {"head8": h8, "winner": winner, "winner_finished_at": finished_at(winner, r), "frozen_at": frozen_at, "killed": killed, "also_crossed": also}
        write_json(fz, out)  # written last: its presence means the freeze is complete
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
    ok, bad = kill_nodes(live)
    out = dict(out, kill_endpoints_ok=ok, kill_endpoints_failed=bad)
    write_json(fz, out)
    log_event(event="crown_freeze", head8=h8, winner=winner, killed=len(killed), aborted=len(set(aborted)), also_crossed=also,
              kill_endpoints_ok=ok, kill_endpoints_failed=bad)
    print("FROZEN " + json.dumps(out, sort_keys=True))
    return 0


def unfreeze(h8, reason):
    fz = ST / f"frozen-{h8}.json"
    cur = FROZEN.read_text().split() if FROZEN.exists() else []
    if cur and cur[0] != h8: die(6, f"DISPATCH_FROZEN is for head {cur[0]}, not {h8}")
    lk = lock()
    if lk is None: die(5, ".dispatch.lock not acquired in time")
    try:
        FROZEN.unlink(missing_ok=True)
        if fz.exists():
            j = json.loads(fz.read_text())
            if not j.get("unfrozen_at"): write_json(fz, dict(j, unfrozen_at=utc(), unfrozen_reason=reason))
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()
    log_event(event="crown_unfreeze", head8=h8, reason=reason)
    print("UNFROZEN " + json.dumps({"head8": h8, "reason": reason, "was_frozen": bool(cur)}))
    return 0


def status():
    out = {"dispatch_frozen": FROZEN.read_text().strip() if FROZEN.exists() else None, "enabled": (R / "CROWNFREEZE_ENABLED").exists(), "freezes": []}
    for p in sorted(ST.glob("frozen-*.json")):
        try: j = json.loads(p.read_text())
        except ValueError: continue
        out["freezes"].append({k: j.get(k) for k in ("head8", "winner", "winner_finished_at", "frozen_at", "unfrozen_at", "unfrozen_reason")}
                              | {"file": p.name, "killed": len(j.get("killed") or []), "also_crossed": j.get("also_crossed")})
    print("STATUS " + json.dumps(out, sort_keys=True))
    return 0


def main(argv):
    H8 = re.compile(r"[0-9a-f]{8}"); SEAT = re.compile(r"[0-9a-zA-Z][0-9a-zA-Z-]*")
    if len(argv) == 3 and argv[0] == "freeze" and H8.fullmatch(argv[1]) and SEAT.fullmatch(argv[2]): return freeze(argv[1], argv[2])
    if argv == ["status"]: return status()
    if len(argv) == 4 and argv[0] == "unfreeze" and H8.fullmatch(argv[1]) and argv[2] == "--reason" and argv[3].strip(): return unfreeze(argv[1], argv[3])
    print(__doc__.split("\n\n")[0], file=sys.stderr); return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
