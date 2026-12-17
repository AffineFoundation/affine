#!/usr/bin/env bash
# Idempotent bootstrap script for a rented Lium sandbox pod (AFF-221).
#
# Usage (run on pod via `lium exec`):
#   SANDBOX_FLEET_TOKEN=... bash /opt/sandbox_fleet/bootstrap_pod.sh
#   or pipe token via stdin:
#   printf '%s' "$TOKEN" | bash /opt/sandbox_fleet/bootstrap_pod.sh --token-stdin
#
# Never prints or logs the bearer token.
set -euo pipefail

WORK_DIR="${SANDBOX_FLEET_DIR:-/opt/sandbox_fleet}"
DAEMON_PY="${WORK_DIR}/daemon.py"
TOKEN_FILE="${WORK_DIR}/token"
PID_FILE="${WORK_DIR}/daemon.pid"
LOG_FILE="${WORK_DIR}/daemon.log"
HOST="${SANDBOX_FLEET_HOST:-127.0.0.1}"
PORT="${SANDBOX_FLEET_PORT:-8780}"
RUNTIME="${SANDBOX_FLEET_RUNTIME:-runc}"
MAX_CONTAINERS="${SANDBOX_FLEET_MAX_CONTAINERS:-1024}"
TOKEN_FROM_STDIN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --token-stdin) TOKEN_FROM_STDIN=1; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --runtime) RUNTIME="$2"; shift 2 ;;
    --max-containers) MAX_CONTAINERS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$WORK_DIR"
chmod 700 "$WORK_DIR"

# Write token with 0600 permissions without echoing it anywhere
if [[ "$TOKEN_FROM_STDIN" -eq 1 ]]; then
  umask 077
  cat > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
elif [[ -n "${SANDBOX_FLEET_TOKEN:-}" ]]; then
  umask 077
  printf '%s' "$SANDBOX_FLEET_TOKEN" > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
fi

if [[ ! -s "$TOKEN_FILE" ]]; then
  echo "error: token file missing or empty (pass SANDBOX_FLEET_TOKEN or --token-stdin)" >&2
  exit 1
fi

if [[ ! -f "$DAEMON_PY" ]]; then
  echo "error: daemon script not found at $DAEMON_PY" >&2
  exit 1
fi

# Ensure python3 is available; best-effort install of aiohttp (daemon also has stdlib fallback)
if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 not found on pod" >&2
  exit 1
fi

if ! python3 -c "import aiohttp" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system --quiet aiohttp 2>/dev/null || true
  elif command -v pip3 >/dev/null 2>&1; then
    pip3 install --quiet --no-input aiohttp 2>/dev/null || true
  fi
fi

# Idempotency check: if existing PID is alive, exit cleanly
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "sandbox daemon already running (pid=$OLD_PID, port=$PORT)"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

# Start daemon detached under setsid/nohup
setsid nohup python3 "$DAEMON_PY" \
  --host "$HOST" \
  --port "$PORT" \
  --token-file "$TOKEN_FILE" \
  --runtime "$RUNTIME" \
  --max-containers "$MAX_CONTAINERS" \
  </dev/null >>"$LOG_FILE" 2>&1 &

NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
echo "sandbox daemon started (pid=$NEW_PID, port=$PORT)"
