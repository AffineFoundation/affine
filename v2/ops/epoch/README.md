# SN120 epoch crown system (`sn120_epoch`)

Owner decision, Jacob Steeves 2026-12-14 15:51 UTC; knobs decided 16:03 UTC:
`crown_bar="none"`, `participant_cap=null`, epoch 1 uses `epoch1_seed_source="head_refjob"`
(king bank `51f86a13-s4000-k8` is built on that draw). Stdlib only, Python 3.12, all times UTC.

**One crown per completed epoch.** An epoch opens with a snapshot of the eligible queue, one task
draw and the head. Every cohort batch runs all 4000 tasks (no early stop) on that draw. When every
entry is terminal, the highest-scoring complete eligible batch is the new head; exact ties go to
the earliest `queue_pos`. With `crown_bar="bonferroni"` (switch, off) the winner must also have
paired z >= Phi^-1(1 - fwer/M), M = complete eligible batches.

## Files (under the liquid root `R`, default `/home/const/sn120-liquid`)

| Path | Written by |
|---|---|
| `R/state/epochs/epoch-NNNN.json` | state (`sn120-epoch-v1`), atomic tmp+fsync+rename, fcntl lock |
| `R/state/epochs/epoch-NNNN.events.jsonl` | steps (resume points) and seat events |
| `R/state/epochs/epoch-NNNN.seed` | private (0600) seed until close; the state holds only `sha256(seed)` |
| `R/state/epochs/epoch-NNNN.seed-reveal.json` | close |
| `R/state/epochs/epoch-NNNN.crown-plan.json` | close (seat, uid, hotkey, score, king_score, delta, z) |
| `R/state/epochs/credits.jsonl` | append-only credit ledger: `credit_reserved`, `credit_consumed`, `credit_carried`, `credit_swapped`, `credit_released` |
| `R/EPOCH_OPEN` | open writes; close removes. Open also removes `EPOCH_PAUSED` and `DISPATCH_FROZEN` and prints what it removed |

Inputs read exactly as on AV: `state/public-queue-refresh.json`, `evalfee/state/{credits,debits}.jsonl`,
`state/aborted-at-freeze-<head8>.json`, `seats/<seat>/{seat,job.template}.json`,
`disqualified_seats.json`, `results/<seat>/seat.tgz` (`./record.json`), `kingbank/<name>/bank.json`.

## Credits and order

* A queue entry is eligible if `file_valid`, `file_verdict=="valid"`, not `held`, not disqualified, and it
  has an unconsumed debit for its (hotkey, batch) that is exempt or covered FIFO by the coldkey's
  top-ups. Entries without a debit stay in the queue (`no_fee_debit`); the epoch layer never creates
  charges. Each hotkey needs its own credit (several hotkeys per coldkey are fine).
* FCFS: `confirm_ts = max(upload_ts, pay_ts)`; exempt uses `upload_ts`; ties by uid then seat name.
  `pay_ts` = block of the covering top-up, block 9715469 = 1797189900, 12 s/block.
* Runs interrupted at freeze join epoch 1 with their credit (`carry_interrupted`), keeping their
  original `confirm_ts` (upload time from the queue/verdicts; 0 if unknown). One swap per credit: if the
  hotkey has a newer valid queue entry, the cohort uses it and records `swapped_from`.
* Close: `done`/`invalid` consume the credit (once, ever); `infra` carries to the next epoch once
  (`carry_infra`, `carry_count=1`), a second infra becomes `infra_final` and the credit is released;
  `interrupted` carries without counting.

## Operator flow

```sh
E=v2/ops/epoch/sn120_epoch; C=v2/ops/epoch/epoch_config.json
python3 $E/restart_check.py --config $C --pre-open          # head/inference/payout/evals
python3 $E/open_epoch.py --config $C                        # dry-run: preconditions + cohort, no seed printed
python3 $E/open_epoch.py --config $C --apply --i-have-owner-decision
# dispatcher loop
seat=$(python3 $E/dispatch_gate.py --root $R --assigned-file $R/assignments.jsonl)
env $(python3 $E/dispatch_gate.py --root $R env --seat "$seat") ...   # SN120_SEQ_NO_EARLY_STOP=1
python3 $E/dispatch_gate.py --root $R mark-running --seat "$seat"
python3 $E/dispatch_gate.py --root $R mark-done --seat "$seat"       # reads results/<seat>/seat.tgz
python3 $E/restart_check.py --config $C                     # adds: cohort seats dispatched since open
python3 $E/close_epoch.py --config $C                       # dry-run crown plan
python3 $E/close_epoch.py --config $C --apply
python3 $E/publish.py --config $C --evals <site>/evals.json --write --llms-out <site>/llms-epoch.md
```

Open fails closed if any epoch is open/running/scoring, `decided_by` lacks `crown_bar` or
`participant_cap`, restart_check fails (`--skip-check` is dry-run only), or no king bank matches the
draw digest (unless `bank_building=true`; close then waits for the bank). A failed `--apply`
(e.g. `prepare_cmd`) leaves a draft; re-running resumes from the last recorded step.

`auto_crown=false` and `auto_next=false` by default: close writes the crown plan and exits 0. With
`auto_crown`, `crown_cmd` runs with `{seat}`/`{epoch}`; `eligibility_cmd` (exit 0 = eligible) runs on
candidates in rank order before crowning.

## Must be filled before production use

* `head_refjob`: path to the job.template.json carrying the head draw's `round_seed` and IRT snapshot
  (`irt_snapshot` or `irt_snapshot_path`). The production draw imports `sn120_v2.irt.draw_from_snapshot`
  and `sn120_v2.canonical.digest` (same function as `liquid.runner.digest`) lazily.
* `prepare_cmd` (AV seat preparer), `eligibility_cmd` (copy check), `crown_cmd`, `inference_status_cmd`,
  `crown_block`.

## Runner

`SN120_SEQ_NO_EARLY_STOP=1` (`sn120_v2.liquid.decide.no_early_stop`) makes `seq_decision`/
`prefix_decision`/`network_decision` return `continue` at every look before the horizon, and the
liquid schedulers skip early-look judging. Horizon logic and unset-env behaviour are unchanged.

## Tests

`cd v2/ops/epoch && python3 -m pytest tests` (no network, no GPUs), plus
`v2/tests/test_liquid_no_early_stop.py`.
