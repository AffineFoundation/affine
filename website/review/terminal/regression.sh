#!/bin/bash
set -u
export PYTHONPATH=.
dir=review/terminal
node --check dashboard.js || exit 1
failures=0
for t in check status-test evidence-test compare-test kings-bench-test market-test miner-test support-test interact; do
  if uv run --with playwright python "$dir/$t.py" >"$dir/regress-$t.log" 2>&1; then echo "$t passed"; else failures=$((failures+1)); echo "$t FAILED"; tail -7 "$dir/regress-$t.log"; fi
done
exit "$failures"
