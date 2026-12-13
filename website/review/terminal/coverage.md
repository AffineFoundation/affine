---
title: Affine dashboard verification
description: Local preview, reference comparison, public feed dependencies and remaining limitations.
---
# Affine dashboard

Open [the local dashboard](http://127.0.0.1:52820/dashboard.html). Start it with `python3 serve_dashboard.py` from the site directory if needed. It binds only to loopback. Opening dashboard.html as a file uses the saved December 13 02:56 UTC snapshot. The server checks public data on demand with a one-minute cache. Times on the masthead refer to the evaluation feed. Other sources refresh separately.

## Coverage

| View | What was checked | Evidence |
| --- | --- | --- |
| Status | Seven panels, ten paid slots, unique passing miners, four busiest heads, 46 gate wins, reference averages and phase filters | status-test.py |
| Evaluations | 318 verdicts, 339 infrastructure or interrupted records, 657 combined, 202 KL measurements, CSV and JSON, filter combinations and keyboard comparison | evidence-test.py and compare-test.py |
| Rollouts | Published index, gzip verification, 40-task batches, position and answer filters, pair checks against task IDs, prompts and sample numbers | pair_audit.py and interact.py |
| Kings | All ten UID, seat, timestamp and share tuples, 16 promotions, both time axes, lineage and evaluation drill-downs | kings-bench-test.py |
| Benchmarks | 31 default rows × 10 suites, missing values, mean, standard errors, samples, all ten suite controls, additional older rows | kings-bench-test.py |
| Market | Inclusive price windows, moving averages, candlestick grouping, registration windows, 25 holders, slippage, chain balance checks | market-test.py |
| Miners | Ordered first 50, active count, lookup, local saved UID, live seat, comparison with current king | miner-test.py |
| Rules | Current and legacy parameters, source disclosures and rule changes | support-test.py |
| Fees | Aggregate gamma ledger, balance reconciliation and flags | support-test.py |
| Pool | All 20 histogram intervals and 11 prefixes sum to 10,000 active tasks | support-test.py |
| V1 | All ten archived UID, epoch, z and share rows | support-test.py |

Counts describe the saved comparison snapshot. The public feed changes. The current-test.py log covers 11 views and a miner detail on refreshed data at 390 and 1280 CSS pixels, checks invalid numeric text and page overflow, measures navigation and simulates failed refresh. See current-status-1280.jpg and current-status-390.jpg. Run static tests with bash review/terminal/regression.sh from the site directory and current checks with uv run --with playwright python review/terminal/current-test.py.

## Data and limits

- [Affine public evaluations](https://affine.io/public/evals.json), [mining parameters](https://affine.io/mining.json), [benchmarks](https://affine.io/public/benchmarks.json) and [rollout index](https://affine.io/public/evals/rollouts/index.json) provide the primary records. Expand Data sources on the dashboard for the complete endpoint list.
- [TaoMarketCap](https://api.taomarketcap.com/public/v1/subnets/120/) provides direct subnet data when fresher. The [reference terminal](https://afn-terminal-6fceac.netlify.app/) remains a dependency for historical candles, holder rankings, neuron metadata, fee flags, crown annotations and supplementary rules. Those fields have not all been independently reconstructed from chain history. A discrepancy between reported supply and its components appears on Market.
- The local server loads compressed rollout files only on request. Older files may disappear from the published index. The verified 4,000-task pair came from the earlier snapshot. Newer interrupted records can have multiple samples at one position and no corresponding king prompt. Only matched tasks appear side by side. The 90-day view has volume for the latest 30 days.
- Chrome desktop and emulated phone widths were tested. Physical phones, Safari, every possible drill-down and all historical traces remain unverified. This is a local implementation with no deployment. Keep review files, caches and reference scripts outside public distribution.

## Final checks

The 12:50 UTC evaluation feed preserved all fields across 682 records. The source check matched 682 recorded hotkeys to the current UID directory and confirmed the same payout UID set across Affine and the terminal. All 1,000 emission ranks were contiguous and descending, allowing ties in the rounded values. Checks also covered 720 candles, holder concentrations, issuance, market capitalization, the fee ledger and three totals for the task pool. See source-check.log. These checks verify consistency within the published data. They cannot independently establish the underlying chain history.

All nine regression checks passed on the last run (final-retest.log). The live interaction check covers empty outcome arrays and unmatched rollout draws in this capture. Current previews use the December 13 12:56 UTC evaluation feed. Additional reduced-motion navigation tests at nine widths from 320 to 1920 pixels exercised F1–F8, search, Escape and tab focus after navigation (viewport-test.log).
