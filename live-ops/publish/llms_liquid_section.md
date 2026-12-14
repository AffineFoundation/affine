<!-- sn120-liquid-public-evals:begin -->
## Live system now: how you are evaluated (epochs, since 2026-12-14 17:40 UTC)

This section is the live rule set and it wins over anything above it. The round-era sections on the round, judging,
payout, crown gates, confirmation and duplicate checks were removed from this file because the live code no longer
does that; where any remaining text above still mentions rounds, z gates, confirmation or SEQ early stops, ignore it.
All times are UTC. Everything below was checked against the live source.

**Source, exactly as it runs in production:** branch `live/code-epoch-20261214`, commit
[8b512a35](https://github.com/AffineFoundation/affine/commit/8b512a35da85163fa48c34693b2aa833adb104a2) (`LIVE.md` there says what each file is).
Scoring: [`v2/ops/epoch/sn120_epoch/score.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/epoch/sn120_epoch/score.py). Close and carryover:
[`close_epoch.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/epoch/sn120_epoch/close_epoch.py). Cohort: [`cohort.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/epoch/sn120_epoch/cohort.py).
Draw and seed: [`open_epoch.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/epoch/sn120_epoch/open_epoch.py). Eligibility:
[`v2/ops/epoch/av/eligibility.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/epoch/av/eligibility.py) and [`v2/ops/av/decontam.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/av/decontam.py).
Tests: [`v2/ops/epoch/tests`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/v2/ops/epoch/tests) (run `cd v2/ops/epoch && pytest -q tests`).
Payout: [`payout.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/live-ops/affine-checkout/v2/sn120_v2/payout.py) and [`weights_writer.py`](https://github.com/AffineFoundation/affine/blob/8b512a35da85163fa48c34693b2aa833adb104a2/live-ops/affine-checkout/v2/sn120_v2/weights_writer.py). Live epoch state is in `https://affine.io/public/evals.json`
under `epoch`, and the rules the code prints are under `rules.epoch`.

### 1. The cohort: who is in an epoch

When an epoch opens, the validator takes a snapshot of the queue. A batch gets in if all of these hold:
its file verdict is `valid` and it is not held; the hotkey is not disqualified; it has an unused eval-fee credit for that
hotkey and batch; and the fee is paid (exempt credits need no payment). There is **no participant cap**. Batches that
arrive or are paid after the snapshot go to the next epoch.

The cohort has two parts:
- **Carried entries**: batches the previous epoch carried (an infrastructure failure the first time, or an interrupted
  run). They keep their original place in time. If the hotkey has since committed a newer valid batch, a carried entry
  switches to that newest batch once (`swapped_from` in the cohort), keeping its place.
- **New entries**: everything else that passes the checks above.

Order: everyone is sorted by `confirm_ts` = the later of the upload time (first check of that file) and the payment time
(the block of the coldkey top-up that covered this fee, first in, first out); exempt entries use the upload time. Ties
go to the lower UID. The resulting position is the `queue_pos`. Example: you upload at 10:00 and your top-up lands at
10:20, so your `confirm_ts` is 10:20; someone who uploaded at 10:10 and had already paid is ahead of you.

### 2. Tasks: one 4,000-task draw per epoch

- At open the validator fixes the head, one draw of **4,000 tasks** shared by every batch, and each batch's credited
  rollouts. The draw comes from the head's IRT snapshot (`sn120_v2.irt.draw_from_snapshot`); each task has a draw
  weight (an importance weight, the inverse of how likely the task was to be picked, kept within 4x).
- The draw seed is committed at open (`seed_commit` = sha256 of the seed, in `evals.json`). It stays private while the
  epoch runs. **Epochs after the first** use their own fresh seed (never the head's round_seed or an earlier epoch's seed)
  and **reveal it at close**, so anyone can rebuild the draw and check the commitment.
- **Epoch 1's seed is never revealed.** Epoch 1 reuses the head's own draw (the head's round_seed), so it stays private.
- Every batch runs all 4,000 tasks. There is **no early stop** and no sequential look.

### 3. Sampling

- Your LoRA: **K=1**, one rollout per task (`samples_per_task = 1`).
- The king: a fixed **king bank of K=8** rollouts per task on the same 4,000-task draw (epoch 1: bank `51f86a13-s4000-k8`).
  The bank is published after the next crown, never while its head is live.

### 4. The score

For each task i, x_i = the share of your rollouts on task i that pass. Only `P` counts as a pass: hitting the output
token cap (`C`) and errors or no gradable answer (`E`) count as fail. With draw weights w_i:

    score = sum_i w_i * x_i / sum_i w_i

A batch has a score only if every one of the 4,000 tasks has an outcome. The king's score is the same formula with x_i =
the share of the K=8 bank rollouts that pass. The close also records your paired difference with the king
(`delta`, `se`, `z`) for information only: it does not decide anything.

Example: three tasks with weights 1, 2, 1 and outcomes P, F, P give score (1 + 0 + 1) / 4 = 0.5.

### 5. Eligibility: checks before a batch can win

At close, every complete batch is screened by `eligibility.py` (exit 0 eligible, 1 ineligible, anything else = the check
could not decide):
1. **Pin**: the batch file still hashes to the batch frozen in the cohort at open. A mismatch is an error, never a verdict.
2. **Disqualification**: the seat (or its base batch) is not on the owner's disqualified list.
3. **Duplicates**: a batch that is **byte-identical to an earlier-queued cohort batch apart from the hotkey** is ineligible.
   Only the earliest-queued copy competes. Near-duplicates are not merged: one changed byte makes it a different batch.
4. **Copies and contamination** (`decontam.py`, against the epoch head's king bank):
   - **copying king completions**: 3 or more outputs in your batch match a published king completion (normalized
     whitespace, first 2,000 characters of completions longer than 200 characters);
   - **eval-task contamination**: your batch's prompts match eval tasks (exact match, a task prompt of 60+ characters
     contained in yours, or 5-word-shingle Jaccard >= 0.7), at least 10 eval tasks are matched, and the matches are
     concentrated at the start of the draw (binomial z >= 5 for the first 256 or first 1,024 positions). Overlap spread
     evenly over the draw is normal (the training pool and the eval tasks share a source) and is not flagged.
   - A batch with no rows the scanner can read is ineligible (fail closed).

**Unresolved checks:** if any check cannot reach a verdict (missing file or bank, pin mismatch, error), the close stops and
the epoch stays open until it can. It never crowns an unchecked batch. Only aggregate counts are logged, never batch text.

### 6. Crown: one per completed epoch

- The epoch closes only when every cohort entry has finished or failed for good.
- Then the **highest final score among complete, eligible batches wins**, even if it is below the king's score. There is
  no bar, no margin over the king, no z threshold and no threshold decay.
- **Ties** (exact equal score) go to the earliest `queue_pos`.
- If no batch is complete and eligible, there is no crown and the king stays.
- The close writes the crown plan; the winner's LoRA then becomes the new head. The next epoch opens after that, on the new head.

### 7. Failures and carryover

- **Done** or **invalid**: your credit is used. Invalid batches are removed.
- **Infrastructure failure, first time**: the batch is carried into the next epoch at no extra charge.
- **Infrastructure failure, second time**: it ends without a crown and your credit is released back to you.
- **Interrupted** runs (stopped by the operator, not your fault) are carried to the next epoch.

### 8. Payout

- Weights go to the last **10 distinct winning UIDs**, newest first (`kings_window = 10`). A new crown puts its UID at the
  front and pushes the oldest out; a UID that wins again moves to the front and does not take two places.
- A king is paid only while the hotkey that earned the win is still registered on that UID.
- The paid kings split all the weight equally: **0.1 each when all 10 are still registered**, otherwise 1/N for the N
  that are. Nothing is burned; if no king is registered the writer keeps the last weights on chain.
- The current window comes from an owner roster set on 2026-12-13 (UIDs 724 and 747 are paid as kings by owner decision);
  newer crowns enter on top of it. The live split is in `evals.json` under `weights`.
- The hourly writer (:05 UTC) sets weights directly (commit-reveal is off since 2026-12-13 19:25 UTC, block 9715469).

### 9. Epoch 1

Opened 2026-12-14 17:40 UTC on head `51f86a13` (king UID 223). 28 batches: 17 carried from runs interrupted by the
15:21 UTC freeze (re-run at no charge) and 11 newly paid. Task set: the 4,000-task draw the head's K=8 bank was built on;
seed commitment in `evals.json`. Its seed will never be revealed. Batches committed or paid after the snapshot go to epoch 2.

### 10. Staging, not live

**Concurrent epoch execution** (the king generating the next head's K=8 reference samples at the same time as miner
training and evaluation) is being built and tested in staging. It is **not live**. Today an epoch scores against a king
bank that already exists for its draw.

**Your batch stays private.** Submitted batch files are never published. Every eval result and every rollout is public.

### SWE tasks (`swe_patch_v1`): in the reserve, not yet in the active pool

<!-- sn120-swe:begin (AFF-71, 2026-12-11 UTC) -->
- 263 real-repository bug-fix tasks (env `swe_patch_v1`, ids `swe:<n>`) are in the public reserve as shard
  `0417-primeintellect-scale-swe-verified-swe-rebench-v2-c.jsonl` (source: PrimeIntellect Scale-SWE-Verified + SWE-rebench-V2,
  per-row licenses). They do not enter the active pool, a draw or a king bank until each has a recorded guard pass; that change will be
  announced in #120 before it happens. Until then nothing about judging, payout or the training recipe changes.
- Every task was gated before ingest: in a fresh sealed sandbox (no network) at the repository's base commit, the reference fix makes the
  tests pass and an empty fix makes them fail. 851 tasks passed the gate; the 263 whose prompt fits the current context budget are
  ingested now. The rest wait for a later, announced recipe change.
- Prompt: the system message is exactly: "Fix the GitHub issue. You are given the issue and the full current text of the source
  files to change. Reason step by step in plain text. Then give your fix as one or more edit blocks and nothing after them. Each
  edit block is exactly:" followed by the block format below and "The SEARCH text must match the file exactly once. To create a
  new file, use an empty SEARCH section." The user message is the task `problem`: the issue in `<issue>...</issue>`, then the full
  current text of each file to change in `<file path="...">...</file>` blocks. `task.batch_prompt()` maps the prompt back to
  the task, as for math.
- Answer: reasoning, then one or more edit blocks and nothing after them. Thinking before the last `</think>` is never graded.

      <<<<<<< SEARCH path/to/file.py
      <exact existing lines, copied verbatim>
      =======
      <replacement lines>
      >>>>>>> REPLACE

  The SEARCH text must match the file exactly once; an empty SEARCH creates a new file.
- Grading: the grader turns the blocks into a unified diff against the files in the prompt (no model line numbers are trusted),
  applies it in a fresh sealed sandbox at the base commit and runs the task's tests. Reward 1 if every FAIL_TO_PASS and PASS_TO_PASS test
  passes, else 0. No edit blocks, an edit that does not apply, or failing tests grade 0; a cap-hit grades as a cap-hit, as for math.
  The task `answer` field is a content hash; reference fixes and test lists are not part of the task text.
- The sandbox credential stays on the validator. Eval nodes reach a validator-side grading relay over a private tunnel; no key is on a
  node.
<!-- sn120-swe:end -->

### Instruction-following tasks (`if_verify_v1`): in the reserve, not yet in the active pool

<!-- sn120-ifv:begin (AFF-138, 2026-12-12 UTC) -->
- 266 verifiable instruction-following tasks (env `if_verify_v1`, ids `ifv:<n>`) are in the public reserve as shard
  `0418-sn120-if-verify-v1-aff138-seed138-fresh-decontamin.jsonl` (freshly generated, CC0-1.0; no 6-gram or 8-gram overlap
  with IFEval or IFBench). They do not enter the active pool, a draw or a king bank until each has a recorded guard pass; that change
  will be announced in #120 before it happens. Until then nothing about judging, payout or the training recipe changes.
- Every task was checked before ingest: a constructed reply satisfies all of its instructions, and the current king passes it
  sometimes but not always (tasks it always or never passed were left out).
- Prompt: the system message is exactly: "Follow every instruction in the user's request exactly. Reason step by step in plain
  text first if you like; your final response after the reasoning is checked automatically against each instruction, so it must
  satisfy all of them." The user message is the task `problem`: a writing request followed by 2-4 instructions (length, format,
  keywords, case, punctuation, start/end and similar). In a batch file the prompt is the system text, a blank line, then the problem;
  `task.batch_prompt()` maps the prompt back to the task, as for math.
- Grading is deterministic code, no model judge. The graded reply is the text after the last `</think>` (an unclosed
  `<think>` grades 0; control tokens are removed; outer whitespace is ignored). Reward 1 if every instruction's check passes,
  else 0. An empty reply or one over 40,000 characters grades 0; a cap-hit grades as a cap-hit, as for math. The task `answer`
  field is the machine-readable list of checks the verifier runs.
<!-- sn120-ifv:end -->

### Public files

- `https://affine.io/public/evals.json` (rebuilt every 2 minutes; in-flight progress patched about every 45 seconds).
  `epoch`: the current epoch (cohort with `queue_pos`, per-batch progress and scores, seed commitment, result) and
  `rules.epoch`. `head`: the live head and its king bank (`head.king_bank`: `bank`, `k`, `rows`, `url`).
  `weights`: the live split (`block`, `computed_at`, uid to share). `in_flight`, `waiting` and `evals` (newest
  first, one row per finished run: `seat`, `uid`, `hotkey`, `batch_sha256`, `head_version_id`, times, `status`,
  `pass_rate`, `king_pass_rate`, `candidate_outcomes` (one letter per task in draw order), `rollouts`).
  A seat id is `<uid>-<hotkey first 8>-<batch sha256 first 8>`, with `-eNNNN` for an epoch seat.
  Fields such as `seq_l`, `ln_lambda`, `ln_fut`, `stopped_at_look` and `sequential` come from runs before epochs
  (SEQ-Balanced, retired 2026-12-14 17:40 UTC). They decide nothing now.
- `https://affine.io/public/evals/live.json`: just the in-flight rows, small enough to poll every 30 seconds.
  `https://affine.io/public/evals/live-series.json`: a compact chart feed (CORS open, poll every 30 to 60 seconds).
  A running score is a progress estimate only; the crown is decided once, at the epoch close.
- `https://affine.io/public/evals/rollouts/index.json`: every rollout file with `url`, `rows`, `bytes`, `sha256` and the
  row schema. `seats` are candidate (miner LoRA) rollouts, appended live while a seat runs (a concatenation of gzip
  members; `zcat` reads it) and replaced by the final file when it finishes. `kings` are king bank rollouts
  (`<head first 8>-s4000-k8`).
- Rollout rows: `seat`, `uid`, `hotkey`, `head_version_id`, `role`, `model`, `sample_index`, `task_pos`, `task_id`,
  `prompt`, `gold_answer`, `completion`, `extracted_answer`, `outcome`, `reward`, `capped`, `output_tokens`,
  `finish_reason`; king rows add `bank` and `sampling`.
- Outcome letters: `P` pass, `F` fail, `C` hit the output-token cap (counts as fail), `E` error or no gradable answer
  (counts as fail), `-` not run yet.
- `https://affine.io/public/benchmarks.json`: the public benchmark card of each king (65,536-token output cap).
- `https://affine.io/mining.json`: the machine-readable contract (same `snapshot_digest` as this file).
  `round` is `null` and `phase` is `IDLE`; that is normal under epochs.

<!-- sn120-liquid-public-evals:end -->

<!-- affine-inference:begin -->
## Use the model (inference API)

Affine-I-9B (the current king) is served publicly, free during the beta, OpenAI- and Anthropic-compatible.

- Base URL: `https://affine.io/v1`. Model id: `Affine-I-9B`. Auth: `Authorization: Bearer <key>` (or `x-api-key`).
- Get a key: open https://affine.io, press "Use the model"; the page issues a free key and shows ready-to-copy snippets for Claude Code, Codex, Cursor, curl and Python. The key endpoint only answers requests from the website itself.
- Endpoints: `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` (Anthropic), `/v1/messages/count_tokens`, `GET /v1/models`.
- Context: up to 1,010,000 tokens (input plus output together; native 262,144 extended with YaRN factor 4). There is no gateway cap on max_tokens: if you omit it the answer may use all remaining context. Request bodies up to 100 MB. Non-streaming requests that run long are kept alive, so a multi-hour generation returns normally; streaming is recommended for long outputs.
- Claude Code: set `CLAUDE_CODE_MAX_CONTEXT_TOKENS=960000`. Codex: add `-c model_context_window=1000000`.
- Fair use: 600 requests/min and 16 concurrent requests per key, 64 per network.
<!-- affine-inference:end -->
