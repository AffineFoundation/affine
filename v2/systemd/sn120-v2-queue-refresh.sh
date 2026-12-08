#!/bin/bash
# Public miner-queue refresh: re-check waiting files about every five minutes,
# including while a round is RUNNING, and publish mining.json.
#
# Read-only for the journal: never takes the journal lock, never starts a second
# run loop, never runs a journal-taking command. Safe beside the supervisor.
#
# Start (prod box, one process):
#   nohup /root/sn120/v2/systemd/sn120-v2-queue-refresh.sh >> /root/sn120-run/work/logs/queue-refresh.log 2>&1 &
# Stop: kill the pid in /root/sn120-run/work/logs/queue-refresh.pid
set -eu
STATE_DIR=${STATE_DIR:-/root/sn120-run/state}
VENV_PY=${VENV_PY:-/root/sn120/v2/.venv/bin/python}
STACK=${STACK:-sn120_v2.assembly:stack}
INTERVAL_S=${INTERVAL_S:-300}
LOG_DIR=${LOG_DIR:-/root/sn120-run/work/logs}
PID_FILE=${PID_FILE:-$LOG_DIR/queue-refresh.pid}
LOCK_FILE=${LOCK_FILE:-$LOG_DIR/queue-refresh.lock}
ENV_FILE=${ENV_FILE:-/root/sn120-run/env.sh}
# The env file loads store credentials; never echo it.
set -a
# shellcheck disable=SC1091
. "$ENV_FILE"
set +a
# The admission here reads the same live reserve as the run loop (supervisor: reserve-live.path -> SN120_RESERVE_DIR).
if [ -f /root/sn120-run/reserve-live.path ]; then
  IFS= read -r SN120_RESERVE_DIR < /root/sn120-run/reserve-live.path
  case $SN120_RESERVE_DIR in
    /*) export SN120_RESERVE_DIR ;;
    *) echo "reserve-live.path must contain one absolute path" >&2; exit 64 ;;
  esac
fi
cd /root/sn120/v2
mkdir -p "$LOG_DIR"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) queue-refresh: already running; exiting"
  exit 0
fi
echo $$ >"$PID_FILE"
log(){ echo "$(date -u +%FT%TZ) queue-refresh: $*"; }
log "started pid $$ interval ${INTERVAL_S}s"
# Build the stack once (--loop). This command does not construct PoolRuntime
# and does not take the reserve ingest lock the run loop may need.
log "starting --loop interval ${INTERVAL_S}s"
exec "$VENV_PY" -m sn120_v2 refresh-public-queue --state-dir "$STATE_DIR" --stack "$STACK" --loop --interval "$INTERVAL_S"
