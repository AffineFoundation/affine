# Live SN120 (Affine) production code, published 2026-12-14 (UTC)

This branch, `live/code-epoch-20261214`, is the code that runs SN120 in production right now, copied from the
production validator and scrubbed of secrets and private data. It is the canonical public copy of the live system.

## Exact live revision

| Piece | Live location (on the validator) | Published here |
|---|---|---|
| Control plane, liquid runner, graders, publisher, miner tools | `sn120-liquid/current-code -> code-epoch-20261214` = git `56f0b7504341f40cc6136bdbf0831a96393ee948` **plus** an uncommitted working-tree diff (50 modified and ~90 new source files) | repository tree (this branch) |
| Epoch controls (open, cohort, dispatch gate, score, close, publish) | `sn120-liquid/epoch/pkg/sn120_epoch` | `v2/ops/epoch/sn120_epoch`, `v2/ops/epoch/tests` |
| Epoch eligibility hook (the close's `eligibility_cmd`) and epoch helpers | `sn120-liquid/epoch/*.py` | `v2/ops/epoch/av/` |
| External checkers called by eligibility (decontamination and king-copy scan), pin helpers, king-bank grading, crown freeze, operator scripts | `sn120-liquid/*.py, *.sh` | `v2/ops/av/` |
| Live epoch configuration (paths generalized) | `sn120-liquid/epoch/epoch_config.json` | `v2/ops/epoch/epoch_config.live-example.json` |

The branch is based on `validator/epoch-20261214` (bb14757) so history stays linear; the commit on top makes the tree match production.
Files from bb14757 that never reached production (the bb-only king-box sampler modules and tests) are removed here and remain on that branch.

## How eligibility and crowning are wired (from source)

1. `v2/ops/epoch/sn120_epoch/close_epoch.py` scores every cohort seat (`score.py`) once the epoch is complete.
2. For every complete batch it runs `eligibility_cmd` = `v2/ops/epoch/av/eligibility.py --seat S --epoch N`:
   * **pin**: the seat's batch still hashes to the batch frozen in the cohort at epoch open;
   * **disqualification**: the seat is not on the owner's disqualified list;
   * **copies and contamination** (`v2/ops/av/decontam.py` v3, `scan_seat`): 3 or more copies of published king completions, or eval-task overlap concentrated in the draw prefix (binomial z >= 5). `cw_scan.py` is the crown-watch scanner, not part of the epoch eligibility hook;
   * **duplicates**: a batch byte-identical to an earlier-queued cohort batch apart from the hotkey is ineligible (`--duplicates reject`); the earliest-queued copy competes.
   Exit 0 eligible, 1 ineligible, anything else aborts the close (it never guesses).
3. `score.decide` runs with `crown_bar = "none"` and `tie_break = "earliest_queue_pos"`: one crown per completed epoch, to the highest final eligible score.

## Replicate

* `cd v2 && pip install -e '.[dev]' && pytest -q tests` (control plane; standard library only).
* `cd v2/ops/epoch && pytest -q tests` (epoch controls).
* `v2/REPLICATE.md` explains re-scoring a published eval from the public feed.
* Scripts under `v2/ops/av` and `v2/ops/epoch/av` are operator scripts. They assume an operator home of `/home/operator`
  (the live host uses a different path) and node addresses and ports supplied at run time.

## Intentionally withheld (and why)

* Secrets: API keys, tokens, wallets, `.env` files, SSH keys, Lium/Hippius/S3/R2 credentials.
* Private infrastructure: node IPs, SSH ports and hostnames are replaced with `NODE_IP_REDACTED` / `$SSH_PORT`.
* Miners' submitted batches and hotkey-linked private data, including opening-crown ranking data.
* Epoch seeds, round_seed/block hash, the epoch-1 head refjob (epoch 1's seed is the head's round_seed and is never revealed), task indexes.
* Task data: generator reserve shards added after the last public shard, reserve guard/retired lists and manifest updates, king bank rows.
* Backup copies (`*.bak*`, `*.pre-*`) that are not live code.

## Other live pieces

Systemd units, the public feed publisher and llms.txt augmenter, the affine.io deploy scripts, the inference gateway, eval fee
accounting, the node teardown service, the king-bank scripts and the second live checkout that runs payout and the weights writer
are in `live-ops/` (see `live-ops/README.md`).

## Not live

Concurrent epoch execution (king reference generation in parallel with miner work) is **staging**, not live. It will be
published separately on a branch labeled staging.
