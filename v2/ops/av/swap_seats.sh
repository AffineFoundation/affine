#!/bin/bash
# swap_seats.sh NEW_SEATS_DIR H8   (run on AV)  -- golive step 6
# Stops refill; under .dispatch.lock: writes kill markers killed/<seat> for every running old-head normal seat (current, live
# endpoints only, not finished, c* confirmations included since 2026-12-11 stale-head abort), swaps seats dir to the new-head seats, logs head_changed, kills old-head normal
# runners on live endpoints only (c* confirmations keep running), restarts refill.
# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13): unions state/aborted-at-freeze-OLD8.json into aborted-at-crown-H8.json;
# removes DISPATCH_FROZEN (crownfreeze.py) after the kills, before refill restarts.
set -euo pipefail
cd /home/operator/sn120-liquid
NEW=$1; H8=$2; OLD8=${3:-787147e2}
[ -d "$NEW" ] || { echo "no new seats dir $NEW"; exit 2; }
sudo systemctl stop sn120-liquid-refill
exec 9>.dispatch.lock; flock 9
python3 - "$H8" "$OLD8" <<'PY'
import json, sys
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); H8 = sys.argv[1]; OLD8 = sys.argv[2]
live = set((R / "allowed_endpoints.txt").read_text().split())
cur, done = {}, set()
for l in open(R / "assignments.jsonl"):
    d = json.loads(l)
    if d.get("event") == "seat_finished": done.add(d["seat"]); continue
    if "event" in d or not ("host" in d and "port" in d and "gpu" in d): continue
    if f"{d['host']}:{d['port']}" not in live: continue
    cur[(d["host"], d["port"], d["gpu"])] = d["seat"]
(R / "killed").mkdir(exist_ok=True)
n = 0; aborted = []
# Stale-head abort (Jacob 2026-12-11): every in-flight eval on the superseded head stops at the crown, legacy c* confirmations included
# (they can no longer crown). Unscored seats (killed now, or prepared but never dispatched) get ONE free re-eval on the new head
# (carryfwd.py aborted; ledger-bounded, never a retest of a scored commit).
for s in cur.values():
    if s and s not in done:
        (R / "killed" / s).write_text(json.dumps({"reason": f"head change {H8}: stale-head abort (old-head eval stopped at crown)"}) + "\n"); n += 1
        aborted.append(s[1:] if s.startswith("c") else s)
started = {d.get("seat") for d in map(json.loads, open(R / "assignments.jsonl")) if d.get("seat")}
for d in (R / "seats").iterdir():
    if d.is_dir() and not d.name.startswith("c") and d.name not in started and not (R / "results" / d.name / "seat.tgz").exists():
        aborted.append(d.name)
fz = R / "state" / f"aborted-at-freeze-{OLD8}.json"  # crownfreeze.py: seats stopped at decision time (already finished/killed by now)
if fz.exists(): aborted += json.loads(fz.read_text())
(R / "state" / f"aborted-at-crown-{H8}.json").write_text(json.dumps(sorted(set(aborted))))
print("kill markers written", n, "aborted/unscored for one free re-eval", len(set(aborted)))
PY
[ -d seats-$OLD8 ] && { echo "seats-$OLD8 already exists"; exit 3; }
mv seats seats-$OLD8
mv "$NEW" seats
echo "{\"event\":\"head_changed\",\"old\":\"$OLD8\",\"new\":\"$H8\",\"utc\":\"$(date -u +%FT%TZ)\"}" >> assignments.jsonl
for hp in $(cat allowed_endpoints.txt); do
  timeout 60 ssh -p ${hp#*:} -o BatchMode=yes -o ConnectTimeout=15 -o UserKnownHostsFile=known_hosts_nodes root@${hp%:*} 'for f in /root/liq/seats/*/pid; do [ -f "$f" ] && kill -- -$(cat "$f") 2>/dev/null; done; sleep 8; for f in /root/liq/seats/*/pid; do [ -f "$f" ] && kill -9 -- -$(cat "$f") 2>/dev/null; done; echo killed-old-head-runners $(hostname)' || echo "kill step failed on $hp"
done
rm -f DISPATCH_FROZEN
flock -u 9
sudo systemctl start sn120-liquid-refill
echo "swapped to $H8; refill restarted $(date -u +%H:%M:%SZ)"
