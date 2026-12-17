#!/usr/bin/env bash
set -euo pipefail
umask 077
freeze=${1:?pass a Python 3.12 freeze file}
mkdir -p /root/ts/models
rm -f /root/ts/{boot.ok,base.ready,venv.ready}
uv python install 3.12
(
  uv venv --allow-existing --python 3.12 /root/ts/venv
  uv pip install --python /root/ts/venv/bin/python -r "$freeze"
  uv pip install --python /root/ts/venv/bin/python trueskill
  /root/ts/venv/bin/python "$(dirname "$0")/vllm_patches.py" --allow-missing
  touch venv.ready
) &
installer=$!
trap 'kill "$installer" 2>/dev/null || true' EXIT
"$(uv python find 3.12)" "$(dirname "$0")/fetch.py"
wait "$installer"
trap - EXIT
touch /root/ts/boot.ok
