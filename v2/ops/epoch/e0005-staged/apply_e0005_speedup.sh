#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/const/sn120-liquid
E4_STATUS=$(python3 -c 'import json; print(json.load(open("/home/const/sn120-liquid/state/epochs/epoch-0004.json"))["status"])' 2>/dev/null || echo "missing")
if [ "$E4_STATUS" != "closed" ]; then
  echo "REFUSING TO APPLY: epoch-0004 status is '$E4_STATUS' (must be 'closed'). Wait for Epoch 4 to close first." >&2
  exit 1
fi
cp -a "$ROOT/epoch/epoch_config.json" "$ROOT/epoch/epoch_config.json.bak-pre-apply-e0005"
cp -a "$ROOT/epoch/start_window.json" "$ROOT/epoch/start_window.json.bak-pre-apply-e0005"
PYTHONPATH="$ROOT/current-code/v2:$ROOT/epoch/pkg" "$ROOT/venv/bin/python" -c '
from pathlib import Path
from sn120_epoch import config
c = config.load(Path("/home/const/sn120-liquid/epoch/epoch_config.json.e0005-staged"))
assert c["n_tasks"] == 1500 and c["ref_K"] == 4 and c["seat_minutes"] == 95
print("Validated staged config OK:", c["n_tasks"], c["ref_K"], c["seat_minutes"], c["ref_bank_name_fmt"])
'
mv -f "$ROOT/epoch/epoch_config.json.e0005-staged" "$ROOT/epoch/epoch_config.json"
mv -f "$ROOT/epoch/start_window.json.e0005-staged" "$ROOT/epoch/start_window.json"
echo "APPLIED Epoch 5 speedup configs (n_tasks=1500, ref_K=4, seat_minutes=95, start_window=15, bank_burst --cap 192)."
