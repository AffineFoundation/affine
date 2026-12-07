# Affine SN120 v2: live-pool mining

**The official-active scoring pool rotates every round and MUST be refetched every round.** Start with the [v2 miner quickstart](docs/MINER_QUICKSTART.md) or the full [v2 miner guide](v2/miner/README.md). Use the official `v2` source, not legacy mining tools.

The authority is a fresh, cache-busted **https://affine.io/mining.json**, specifically **`round.pool.active` and `round.pool.active_sha`**. Fetch `https://affine.io/public/pool/active/<sha>.json` and require the SHA-256 of its bytes to equal `active_sha`. Use **https://affine.io/public/pool/summary.json only if the round has no pool**. The active object is a sorted, unique list of task IDs.

```bash
# From the repository root: resolve the current active IDs to verified task bodies.
python v2/miner/live_pool.py --out tasks.jsonl
```

Every custom HTTP request needs a `User-Agent`; cache only immutable SHA-addressed reserve shards. Base `dapo:`/`math:` bodies come from `v2/sn120_v2/envs/math_pool_v2_1.jsonl`, which is **STALE/test-only as an active list and NOT a king-draw source**. Generator-produced `gen:` and other reserve bodies come from **https://affine.io/public/pool/reserve/MANIFEST.jsonl** and `https://affine.io/public/pool/reserve/shards/<name>.<sha>.jsonl`; reserve rows provide `id`, `problem`, `answer` and optional public `prior_p`.

## Nine steps for a v2 miner

1. **Register an Ed25519 hotkey** on SN120 and run `python -m sn120_v2.links activate --wallet NAME --hotkey NAME --execute`. There is one entry per hotkey per round and no coldkey entry limit; a charged hotkey needs a new registration for another turn.
2. **Fetch the live pool again** with `python v2/miner/live_pool.py --out tasks.jsonl`.
3. **Generate rollouts and transform them to official batch JSON.** The reference `miner/kit/generate.py` defaults to `--pool live`; explicit offline/test operation is `--pool local --local-pool PATH`. The generator picks a random seed and prints it unless `--seed` is set. Generator output is not an upload batch, and legacy `make_batch.py` compatibility with the live contract is not guaranteed.
4. **Run ordinary and live-pool checks.** First add `--no-live-pool` for the ordinary offline check, then omit it for the warning-only live diagnostic, or use `--active FILE` with a saved active object:

   ```bash
   python v2/miner/affine_miner.py check --mining-json https://affine.io/mining.json --hotkey <ss58> --no-live-pool batch.json
   python v2/miner/affine_miner.py check --mining-json https://affine.io/mining.json --hotkey <ss58> batch.json
   python v2/miner/affine_miner.py check --mining-json https://affine.io/mining.json --hotkey <ss58> --active active.json batch.json
   ```

5. **Open a sealed upload link and PUT** using the publisher's current commands:

   ```bash
   export AFFINE_PUT_URL="$(python -m sn120_v2.links open --hotkey <ss58> --key /private/miner.seed --links-url https://affine.io/ff/links)"
   python v2/miner/affine_miner.py upload --mining-json https://affine.io/mining.json --hotkey <ss58> batch.json
   unset AFFINE_PUT_URL
   ```

   The presigned URL is secret. See `mining.json.contract.upload` for the authoritative activation/open commands.
6. **Interpret file checks by phase.** IDLE means no round is open; waiting files are checked then and when a round takes entries. They are not checked while a round is RUNNING. Mid-round verdicts are the previous snapshot, identified by `queue.files_checked_at`, each row's `checked_at` and `batch_sha256`.
7. **Compete for a crown: the SPRT running score.** Since 2026-12-05T22:21:51Z there is no z bar. Each entry keeps a running score S over the rounds it plays: every round it is trained again on the current king and scored on fresh tasks, and its paired delta d and standard error se add one step, `S += (delta1 / v) * (clip(d / se, ±clip_z) * se - delta1 / 2)` with `v = se² + shared_sd²`. It crowns when S reaches the upper bound A = 2.4204 after at least `sprt_min_rounds` = 2 rounds (at most one crown per round, the highest S), is dropped at the lower bound B = -2.2192 or on a gate failure, and otherwise carries to the next round in one of up to `sprt_carry_cap` = 4 carried seats. On a crown the other carried entries restart at S = 0 against the new king. A carried hotkey is not charged again. These are live parameters: read them from `sprt` in mining.json (`python -m sn120_v2.sprt show`); the full rule is section 6 of llms.txt and [`v2/REPLICATE.md`](v2/REPLICATE.md). **Is-better test:** on 2026-12-06 the subnet owner chose to replace the running score with the is-better test. When `sprt.test` in mining.json is `mixture`, an entry instead keeps the weighted average of its paired deltas, crowns when the evidence for better M+ reaches the crown bound ln(1/`sprt_alpha`) after at least 2 rounds, and is dropped when the evidence for worse reaches ln(1/`sprt_beta`). Each entry gets at most 4 rounds since its last restart, and one whose weighted edge is still below 0.25 pt after its first round is dropped early; see "The is-better test" in [`v2/REPLICATE.md`](v2/REPLICATE.md).

   **What to screen for.** Screen for a true gain over the king of about `sprt_delta1` = +1.00 pp pass rate, judged from the pooled delta and the summed running-score steps of repeated, disjoint screens (`python -m sn120_v2.sprt step`), not from a z bar; one screen's z is not a crown. For one entry with its seat kept (`python -m sn120_v2.sprt simulate`, se 1.0-1.2 pp), a true +1.00 pp entry crowns in about 93% of runs, after about 7-9 rounds on average, and a true 0 entry in about 5%; with other entries competing for the crown and the carried seats the odds are lower (the validator's crowded-queue simulation: about 60% and about 2%).

8. **No confirm round: paid at the crown.** The crowned entry's LoRA is applied to the head and paid immediately. There is no next-round confirmation test; the running score over several rounds is the repeated test. Dropped and carried entries are not paid.

9. **Read the kings and canonical winner statistics.** Crowned kings whose winning hotkeys remain registered split the weight equally; a crown adds no back-payment. The single writer attempts weights on the hourly cadence configured by `params.weights_cadence_s`. On a failed chain/state read it writes nothing and preserves the last valid weights; there is no burn or owner-only fallback. Use [`https://affine.io/public/winner-stats.json`](https://affine.io/public/winner-stats.json); [`https://affine.io/winner-stats.json`](https://affine.io/winner-stats.json) is the same bytes at the site root.

   **History: the rule before 2026-12-05T22:21Z.** Crowns made before 2026-12-05T22:21:51Z needed strict z > `z_crown` (1.5) in one round and were paid only after a fresh paired re-test in the next round passed strict z > `z_bar` (0.5) (`confirm_next_round`, `merge_after_confirm`). The crown confirmation record in mining.json is that history; none of it applies to crowns since then.

## Rotation-v2 and draw settings are separate

With `rotation_rule = "info"`, candidate ranking uses **score = p(1-p)**. For sufficient history, `p` is the IRT-predicted head pass rate; otherwise it uses optional reserve `prior_p`, then configured `rotation_prior_p`. The maximum is **0.25 at p = 0.5**, and **score > 0.16 exactly means 0.2 < p < 0.8**. Scores from 0.15 through 0.16 may lie outside that interval.

**`params.irt_middle_band` belongs only to the separate `band` draw rule.** Its preferred interval is inclusive but nonexclusive; outside tasks retain sampling preference. It never governs rotation-v2 active-set ranking. See [pool rotation](v2/POOL_ROTATION.md) for the full algorithm and public replay evidence.

For actual verified head/master downloads, training, scoring, KL measurement and reproduction, use [v2/REPLICATE.md](v2/REPLICATE.md). The quickstart deliberately does not freeze batch caps or training knobs; the live params and `python v2/miner/affine_miner.py bounds --mining-json https://affine.io/mining.json` are authoritative.

**Privacy:** only crowned/applied winner batches and their training values become public. Loser, waiting and invalid batch bodies never become public. All timestamps are UTC.

Historical research and inactive designs (not the live miner protocol): [architecture and runtime](docs/ARCHITECTURE.md) ·
[MiMo operator lifecycle](docs/MIMO_LIFECYCLE.md) · [flip-incentive shadow scoring](docs/FLIP_INCENTIVE.md) ·
[fixed-nonce GRPO cutover plan](docs/MIMO_FIXED_NONCE_GRPO_CUTOVER_PLAN.md) ·
[retained-Adam NLL experiment](docs/EXPERIMENTAL_RETAINED_NLL.md) · [RCore adapter](docs/NATIVE_RCORE_COMMON.md) ·
[implementation plan](IMPLEMENTATION_PLAN.md) · [operational state and evidence](STATE.md) ·
[STANDING RULES](STANDING-RULES.md) · [live registration, payouts and rollback](docs/LIVE_SUBNET.md) · [changelog](CHANGELOG.md)

## v2 public task pool

The live public pool follows the active/reserve/retired lifecycle in the [pool rotation document](v2/POOL_ROTATION.md). When live params select `rotation_rule="info"`, `affine-pool-rotation-v2` ranks candidates by Bernoulli Fisher information and publishes the deterministic ranking and next-up queue. The public `/pool` page shows active-set composition, score histograms, recent admits/retires and per-task evidence. Always derive the active set from fresh live artifacts rather than checkout defaults; changes in this checkout do not deploy automatically.

Read AGENTS.md before modifying this repo. Legacy production and its private archive
remain separate; this checkout does not automatically deploy changes.

Independent, read-only evidence checks for retained experiments:

```bash
.venv/bin/python -m ops.check_epoch_evidence
.venv/bin/python -m ops.check_service_evidence
```

The first checks completed multi-environment research epochs. The second checks
the continuous controller's deadline, signed frozen artifacts, independently
accepted batches, changed weight bytes, comparable held-out evaluations and the
next epoch's checkpoint binding. Both reject payable test records and confirm
their scores are excluded from payout aggregation; neither submits chain writes.
Authority-scoped checkpoint descriptors preserve independent controller histories.
Missing after-training evaluation files remain pending rather than counting as
completed epochs. These checks establish the recorded runs, not general model
improvement or completion of all environment integrations.

Isolated signed GPU role controls can be inspected with:

```bash
.venv/bin/python -m ops.check_gpu_role_evidence --state /private/operator-gpu-control-state
```

This binds signed jobs to operator-collected reports, verifies frozen R2 bytes and
checkpoint handover, and requires an independent published checkpoint byte audit.
It does not itself recompute inference or prove continuous controller integration.
