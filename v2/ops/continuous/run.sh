#!/usr/bin/env bash
# Continuous eval, local test machine. Reads production through a read-only R2 token; writes only below $SN120_CONT_HOME.
#   run.sh --smoke         1 king + 1 seat on GPUs 0-1, 300 draws, foreground, state $HOME/smoke
#   run.sh --stage2        2 kings + 2 seats on GPUs 0-3, foreground, state $HOME/stage2 (stop: touch $HOME/stage2/STOP)
#   run.sh --supervise     full 2+6 on GPUs 0-7 under an auto-restart loop (use ctl.sh start)
set -uo pipefail
: "${SN120_CONT_HOME:=/root/sn120-cont}"
# Optional non-secret settings (e.g. SN120_CONT_IRT_ID fallback); never put credentials here.
[[ -f "$SN120_CONT_HOME/cont.env" ]] && . "$SN120_CONT_HOME/cont.env"
: "${SN120_CONT_R2_ENV:=$SN120_CONT_HOME/secrets/r2-ro.env}"
: "${SN120_CONT_CODE_DIGEST:=cac896e4b4c825522e57cdaa15406052f35de4074f068c6eb240f16a8db12e0b}"
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
ulimit -n 65536 || true

digests=$(cd "$ROOT" && "$PY" -m sn120_v2.gpu.plan) || exit 2
code=$(printf '%s' "$digests" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["code_digest"])')
image=$(printf '%s' "$digests" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["image_digest"])')
[[ "$code" == "$SN120_CONT_CODE_DIGEST" ]] || { echo 'code digest differs from the live recipe' >&2; exit 2; }
[[ -r "$SN120_CONT_R2_ENV" ]] || { echo 'read-only R2 env file missing' >&2; exit 2; }

launch() {  # state config gpus [extra args]
  local state=$1 config=$2 gpus=$3; shift 3
  mkdir -p "$state"
  # vLLM servers of an earlier (killed) run of this state hold their GPUs: stop them first.
  pkill -f -- "vllm.entrypoints.openai.api_server --model $state/" 2>/dev/null && sleep 10
  pkill -9 -f -- "vllm.entrypoints.openai.api_server --model $state/" 2>/dev/null
  "$PY" -m sn120_v2.continuous run --config "$config" --state "$state" \
    --production-r2-env "$SN120_CONT_R2_ENV" --pin-local-install \
    --image-digest "$image" --gpus "$gpus" ${SN120_CONT_IRT_ID:+--irt-snapshot-id "$SN120_CONT_IRT_ID"} "$@"
}

case "${1:-}" in
  --smoke)  launch "$SN120_CONT_HOME/smoke" "$ROOT/ops/continuous/config.smoke.toml" 0-1 --max-draws "${SMOKE_DRAWS:-300}" ;;
  --stage2) launch "$SN120_CONT_HOME/stage2" "$ROOT/ops/continuous/config.stage2.toml" 0-3 ;;
  --supervise)
    state="$SN120_CONT_HOME/full"; mkdir -p "$state" "$SN120_CONT_HOME/logs"
    echo $$ > "$state/supervisor.pid"
    while [[ ! -e "$state/STOP" ]]; do
      echo "$(date -u +%FT%TZ) start" >> "$SN120_CONT_HOME/logs/supervisor.log"
      launch "$state" "${SN120_CONT_CONFIG:-$ROOT/ops/continuous/config.example.toml}" 0-7 \
        >> "$SN120_CONT_HOME/logs/full.log" 2>&1
      rc=$?
      echo "$(date -u +%FT%TZ) exit $rc" >> "$SN120_CONT_HOME/logs/supervisor.log"
      [[ -e "$state/STOP" ]] && break
      sleep 30
    done
    rm -f "$state/supervisor.pid" ;;
  *) echo "usage: run.sh --smoke|--stage2|--supervise" >&2; exit 64 ;;
esac
