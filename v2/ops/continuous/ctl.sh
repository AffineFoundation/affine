#!/usr/bin/env bash
# ctl.sh start|stop|status|health|logs|install-boot   (full 2+6 run; state $SN120_CONT_HOME/full)
set -uo pipefail
: "${SN120_CONT_HOME:=/root/sn120-cont}"
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
STATE="$SN120_CONT_HOME/full"
alive() { [[ -f "$STATE/supervisor.pid" ]] && kill -0 "$(cat "$STATE/supervisor.pid")" 2>/dev/null; }
case "${1:-}" in
  start)
    rm -f "$STATE/STOP"; mkdir -p "$STATE" "$SN120_CONT_HOME/logs"
    alive && { echo "already running"; exit 0; }
    setsid nohup "$HERE/run.sh" --supervise >> "$SN120_CONT_HOME/logs/supervisor.log" 2>&1 < /dev/null &
    echo "started" ;;
  stop)   # graceful: the run drains in-flight requests, writes its summary and the supervisor exits
    mkdir -p "$STATE"; touch "$STATE/STOP"; echo "stop requested" ;;
  status) cat "$STATE/current/status.json" 2>/dev/null; echo ;;
  health)
    "$HERE/../../.venv/bin/python" - "$STATE" <<'P'
import json, os, sys, time
state = sys.argv[1]
pid = os.path.join(state, "supervisor.pid")
try:
    alive = os.path.exists(pid) and (os.kill(int(open(pid).read()), 0) is None)
except OSError:
    alive = False
cur = os.path.join(state, "current")
st = json.load(open(os.path.join(cur, "status.json"))) if os.path.exists(os.path.join(cur, "status.json")) else {}
journal = os.path.join(cur, "journal.jsonl")
age = time.time() - os.path.getmtime(journal) if os.path.exists(journal) else None
try:
    child = st.get("pid") and os.kill(st["pid"], 0) is None
except OSError:
    child = False
status_age = time.time() - os.path.getmtime(os.path.join(cur, "status.json")) if st else None
print(json.dumps({"supervisor_alive": alive, "run_alive": bool(child), "status_age_s": status_age and round(status_age),
                  "last_journal_age_s": age and round(age), "draws_last_15m": st.get("draws_last_15m"),
                  "draw": st.get("draw"), "seats": st.get("seats"), "training": st.get("training"),
                  "pending": st.get("pending"), "kings": st.get("kings"), "removed": st.get("removed"),
                  "gated_out": st.get("gated_out"), "voided": st.get("voided_pairs"),
                  "head_of_line_age_s": (st.get("head_of_line") or {}).get("age_s"),
                  "stopped": os.path.exists(os.path.join(state, "STOP"))}))
P
    ;;
  logs) tail -n "${2:-50}" "$SN120_CONT_HOME/logs/full.log" "$SN120_CONT_HOME/logs/supervisor.log" ;;
  install-boot)   # restart after a reboot: cron @reboot when a cron daemon exists, else the container's /post_start.sh hook
    if command -v crontab >/dev/null; then
      line="@reboot $HERE/ctl.sh start-if-not-stopped >> $SN120_CONT_HOME/logs/supervisor.log 2>&1"
      ( crontab -l 2>/dev/null | grep -v 'ops/continuous/ctl.sh'; echo "$line" ) | crontab - && echo "cron @reboot installed"
    else
      printf '#!/bin/bash\n(sleep 60; %s/ctl.sh start-if-not-stopped >> %s/logs/supervisor.log 2>&1) &\n' "$HERE" "$SN120_CONT_HOME" > /post_start.sh
      chmod +x /post_start.sh && echo "no cron daemon: installed /post_start.sh entrypoint hook"
    fi ;;
  start-if-not-stopped) [[ -e "$STATE/STOP" ]] && { echo "STOP present; not starting"; exit 0; }; exec "$0" start ;;
  *) echo "usage: ctl.sh start|stop|status|health|logs [n]|install-boot" >&2; exit 64 ;;
esac
