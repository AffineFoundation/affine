#!/usr/bin/env bash
set -euo pipefail

: "${SN120_CONT_STATE:?set a separate local state directory}"
: "${SN120_CONT_PROD_READ_ROOT:?set the local read-only production projection}"
: "${SN120_CONT_IMAGE_DIGEST:?set the pinned worker image digest}"
: "${SN120_CONT_CODE_DIGEST:?set the expected production code digest}"
: "${SN120_CONT_GIT_SHA:?set the immutable checked-out code commit}"
: "${SN120_CONT_GPUS:=0-7}"

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
ACTUAL_SHA=$(git -C "$ROOT" rev-parse HEAD)
ACTUAL_CODE_DIGEST=$(cd "$ROOT" && python3 -m sn120_v2.gpu.plan | python3 -c 'import json,sys; print(json.load(sys.stdin)["code_digest"])')
[[ "$ACTUAL_SHA" == "$SN120_CONT_GIT_SHA" ]] || { printf '%s\n' 'code commit differs from pin' >&2; exit 2; }
[[ "$ACTUAL_CODE_DIGEST" == "$SN120_CONT_CODE_DIGEST" ]] || { printf '%s\n' 'code digest differs from pin' >&2; exit 2; }

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Production VllmEvaluator binds 127.0.0.1. There is no public listener here.
exec python3 -m sn120_v2.continuous run \
  --config "${SN120_CONT_CONFIG:-$ROOT/ops/continuous/config.example.toml}" \
  --state "$SN120_CONT_STATE" \
  --production-read-root "$SN120_CONT_PROD_READ_ROOT" \
  --image-digest "$SN120_CONT_IMAGE_DIGEST" \
  --gpus "$SN120_CONT_GPUS" "$@"
