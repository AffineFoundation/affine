#!/usr/bin/env bash
# One JSON line of continuous-eval health, run from any machine with ssh access to the pod.
# usage: health.sh "<ssh args...>"   e.g. health.sh "-i KEY -p PORT root@HOST"
# Prints no hotkeys, batch ids or task text. Read-only.
set -euo pipefail
SSH_ARGS=${1:-${SN120_CONT_SSH:?pass ssh args or set SN120_CONT_SSH}}
HOME_DIR=${SN120_CONT_HOME:-/root/sn120-cont}
# shellcheck disable=SC2086
exec ssh -o BatchMode=yes -o ConnectTimeout=15 $SSH_ARGS "python3 - '$HOME_DIR'" <<'PY'
import json, os, sys, time, glob, collections
home = sys.argv[1]; full = os.path.join(home, "full"); now = time.time()
def pid_alive(path):
    try:
        os.kill(int(open(path).read().split()[0]), 0); return True
    except Exception:
        return False
cur = os.path.realpath(os.path.join(full, "current"))
try:
    st = json.load(open(os.path.join(cur, "status.json")))
except Exception:
    st = {}
run_alive = False
try:
    os.kill(int(st.get("pid") or 0), 0); run_alive = bool(st.get("pid"))
except Exception:
    pass
roles = collections.Counter((st.get("roles") or {}).values())
total = last15 = 0; last_commit = None; crowns = 0; removals = collections.Counter(); infra_1h = 0; voided = 0; seg_infra = 0
for seg in sorted(glob.glob(os.path.join(full, "segments", "*"))):
    draws = set()
    for f in glob.glob(os.path.join(seg, "draws", "*.jsonl")):
        if os.path.getsize(f):
            last_commit = max(last_commit or 0, os.path.getmtime(f))
        for line in open(f):
            try:
                draws.add(json.loads(line)["draw"])
            except Exception:
                pass
    total += len(draws)
    jp = os.path.join(seg, "journal.jsonl")
    if os.path.exists(jp):
        for line in open(jp):
            try:
                d = json.loads(line)
            except Exception:
                continue
            k, at, data = d.get("kind"), float(d.get("at") or 0), d.get("data") or {}
            if k == "crown_continuous":
                crowns += 1
            elif k == "seat_removed":
                removals[data.get("reason", "?")] += 1
                if data.get("reason") == "infra" and now - at < 3600:
                    infra_1h += 1
            elif k == "refresh_failed" and now - at < 3600:
                infra_1h += 1
    if os.path.realpath(seg) == cur:
        seg_infra = sum(1 for _ in open(os.path.join(seg, "logs", "infra.log"))if _.startswith("--- ")) if os.path.exists(os.path.join(seg, "logs", "infra.log")) else 0
    il = os.path.join(seg, "logs", "infra.log")
    if os.path.exists(il):
        for line in open(il):
            if line.startswith("--- "):
                try:
                    if now - float(line.split()[1]) < 3600:
                        infra_1h += 1
                except Exception:
                    pass
print(json.dumps({
    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
    "alive": pid_alive(os.path.join(full, "supervisor.pid")) and run_alive,
    "supervisor_alive": pid_alive(os.path.join(full, "supervisor.pid")), "run_alive": run_alive,
    "stopped": os.path.exists(os.path.join(full, "STOP")),
    "segment": os.path.basename(cur), "status_age_s": round(now - st["ts"]) if st.get("ts") else None,
    "gpus": dict(roles), "seats": len([r for r in (st.get("roles") or {}).values() if r == "seat"]),
    "training": st.get("training"), "pending": st.get("pending"),
    "draws_committed_total": total, "draws_committed_segment": (st.get("draw", -1) + 1) if st else None,
    "draws_last_15m": st.get("draws_last_15m"),
    "last_commit_age_s": round(now - last_commit) if last_commit else None,
    "inflight_draws": st.get("inflight_draws"),
    "head_of_line_age_s": (st.get("head_of_line") or {}).get("age_s"),
    "voided_pairs": st.get("voided_pairs"), "infra_errors_1h": infra_1h, "infra_errors_segment": seg_infra,
    "crowns": crowns, "removals": dict(removals), "gated_out": st.get("gated_out"),
}, sort_keys=False))
PY
