# The check of llms.txt against the params

`llms.txt` is written by the publisher from the same snapshot as `mining.json`. `mining.json` holds the params. This file says how to prove that a published `llms.txt` is true to them, and what to do when it is not.

There are two checks.

1. **In the test suite** (`tests/test_publisher_params.py`, with the focused duplicate/null contract checks in `tests/test_dedup_publication.py`). They run with every change of the code. Nothing to do on a host.
2. **A command**, for the published files. It reads; it changes nothing.

## The command

```
python -m sn120_v2.publisher check --url <public address>
```

It reads `<public address>/llms.txt` and `<public address>/mining.json`, as any browser does. The public address is the value of `SN120_PUBLIC_URL` ([CUTOVER.md](CUTOVER.md), "Hosts").

| Option | Use |
| --- | --- |
| `--url URL` | The public address. |
| `--mining-json FILE --llms-txt FILE` | Two files or two addresses, in place of `--url`. |
| `--state-dir DIR` | Also compare with the params of the validator's state (the journal in `DIR`). Read-only; safe while `run` writes. |
| `--values-only` | Do not compare the whole text. Use it when the code of this host is not the code that published the files. |
| `--tries N`, `--wait-s S` | Read again when the two files are not from the same snapshot (an update is in progress). Default: 3 tries, 5 seconds. |

### What it compares

1. `mining.json` is whole: its content has the `snapshot_digest` that it names, and its params have the `params_hash` and the `recipe_id` that it names.
2. `llms.txt` is the text of that `mining.json`: the same snapshot digest, the same `params_hash`, the same `recipe_id`, and each row of the table "Every parameter" has the value of `mining.json`. In SPRT mode the table also has every `sprt_*` row: the values left out of `params` at their default are read from the `sprt` object of `mining.json`, and each row of the rule before SPRT (`z_bar`, `z_field_bar`, and `z_crown`, `confirm_next_round`, `merge_after_confirm` when listed) must carry "(not used under SPRT)" after its value.
3. With `--state-dir`: the published params are the params of the state.
4. Without `--values-only`: `llms.txt` is, byte for byte, the text that the code of this host renders from that `mining.json`. This covers every sentence.

### The duplicate, null-update and seed contract

The generated text has exactly one subsection titled **Duplicate and null batches**. Read it together with section 2 (`train_seed_scope`), section 4 (queue and charged outcomes), the rule-code table in section 5, and section 11 (the values of every parameter). The same rules are in `mining.json`:

- `params` holds `train_seed_scope`, `dedup_enabled`, `dedup_rollout_overlap`, `dedup_cos_shared_seed`, `dedup_cos_own_seed`, `min_signal_rollouts` and `min_step_norm`. These fields need no separate hand-maintained list in the publisher: `Params.to_dict()` serializes them and `params_hash` covers them, exactly as it covers the other parameters.
- `contract.duplicate_policy` repeats the normalized-overlap and Stage-B cosine thresholds, greedy priority, terminal statuses, signal floor and the public cluster-member schema from the pinned params and dedup code.
- `round.duplicate_clusters` and each history/round-file equivalent publish only the keeper/dropped UID, hotkey, queue position, batch sha256, stage, similarity and UTC `first_seen_unix` evidence. A dropped member also has `keeper_queue_pos`; cluster members also retain `registration_block` as supplied by the public round record. Prompts, outputs, rewards and normalized rollout hashes are not public.

The text distinguishes admission from settlement. `min_rollouts` follows `no_signal`, and a below-floor static `global_norm_cap` has rule code `null_update`; both make a file invalid and uncharged before training GPU work. With `queue_drop_at_turn=false`, the seat is passed over and may later be demoted by squat-trim. With `queue_drop_at_turn=true`, a definitively missing, invalid or current-rule-refused file drops the seat permanently at its turn; its registration and hotkey cannot re-enter, no charge or turn is counted, and squat-trim demotions stop. The first successful round open after switching the mode on performs one cleanup of every unheld waiting seat with definitive evidence, regardless of zone or age. Transient, unknown, held, carried, same-hotkey, unreadable-ledger and infrastructure cases remain pass-overs. After training, a below-floor or non-finite stored `step_norm` is a charged `null_update` outcome that cannot win or be paid. A `duplicate` is also charged and cannot win or be paid. All published timestamps are UTC.

To check this part on a published pair, run the whole-text command without `--values-only`. To check it before publication:

```
PYTHONPATH=v2 .venv/bin/python -m pytest -q v2/tests/test_dedup_publication.py
```

The focused test renders both `round` and legacy `batch` training-seed formulas, asserts the required duplicate/null text and rule codes, checks the machine-readable fields and public cluster evidence, and calls `check_pair` on the generated bytes.

### Where to run it

| Host | Command | Covers |
| --- | --- | --- |
| Any host with a copy of the branch `v2` (Python 3.11 or later; no package to install) | `python -m sn120_v2.publisher check --url $SN120_PUBLIC_URL --values-only` | Points 1 and 2. |
| The same, at the commit that the GPU box runs | `python -m sn120_v2.publisher check --url $SN120_PUBLIC_URL` | Points 1, 2 and 4. |
| The GPU box, in the directory `v2` of its checkout | `python -m sn120_v2.publisher check --url $SN120_PUBLIC_URL --state-dir $STATE` | All four points. |

The command does not need the GPU box. It needs no restart, no credential and no change of a running service. On the GPU box it is a new process next to `run`; it reads the journal file and opens no store.

### What is right

Exit code 0 and one line:

```
ok: <address>/llms.txt is true to the params of <address>/mining.json (every line; params_hash <64 hex>; generated <time> UTC)
```

With `--values-only` the line says `every stated parameter` in place of `every line`.

### What is wrong, and what to do

Exit code 1, and a list on the error output. Exit code 2: the check did not run (the address gave no answer, or a file is missing).

| Line | Cause | Do |
| --- | --- | --- |
| `llms.txt and mining.json are not a pair` | The two files are from two snapshots. The public pull on AffineValidator copies them one after the other, so this can be true for a moment. | Run again after a minute. If it stays, look at the public pull (CUTOVER.md). |
| `` `<name>`: llms.txt states A, mining.json has B `` | The text states an old value of a parameter. | On the GPU box: `python -m sn120_v2 publish --state-dir $STATE --stack sn120_v2.assembly:stack`. It writes both files again from the state. Then wait for the public pull and run the check again. |
| `the published params are not the params of the state: ... differ` | A `set-params` was done and the files were not published after it. | The same `publish` command. |
| `mining.json: the content does not have the snapshot_digest ...` or `` `params_hash` is not the id of its own params `` | `mining.json` was changed after the publisher wrote it. | The same `publish` command. Then find what changed the file. |
| `llms.txt is not the text that this code renders from mining.json: N lines differ` | The code of this host is not the code that published the files. Or a sentence of the file was changed. | Compare the commit of this host with the commit of the GPU box (`git rev-parse HEAD`). If they differ: use `--values-only`, or check out the commit of the box. If they are the same: the `publish` command. |

`publish` is the command of [SMOKE.md](SMOKE.md), step 7. It reads the journal and does not take it over. It reads the file of every waiting seat again, so it can take some minutes.

### A timer

The exit code makes the command fit for a timer on any host with a copy of the code. An example line for `cron`, each hour. It is an example: it was not run on a host of the subnet.

```
7 * * * * cd <checkout>/v2 && python3 -m sn120_v2.publisher check --url <public address> --values-only || <your alert command>
```

### The way back

The command changes nothing, so there is nothing to undo. To stop a timer, remove its line.

## When the code changes the text

A change of a sentence in `sn120_v2/publisher.py` changes no public file by itself. The GPU box (Dublin) writes `llms.txt`, and it writes the new text from its first publish after it runs the new commit. Put a new commit on the box only between rounds, with the normal update of the box. AffineValidator needs no step: its pull copies the new file as it copies every file.

Between the merge and that update, the two hosts differ. This is expected:

- The check without `--values-only`, on a host with the new commit, reports `llms.txt is not the text that this code renders from mining.json`. It says the truth: the public file is the older text.
- The check with `--values-only` stays `ok`. The numbers of the older text are still those of the params.

What the operator sees when the new text is public (the text since the commit that names the local tool):

```
curl -fsS <public address>/llms.txt | grep -c '^## 10. Train and score your batch at home'
python -m sn120_v2.publisher check --url <public address>
```

The first line prints `1`. The second prints `ok` with `every line`, on a host at the commit of the box.

The way back: run the commit before on the box, between rounds. The box then writes the older text again. No state changes with the text: `llms.txt` is a pure function of `mining.json`, and `mining.json` has the same fields in both commits.

A note on reads of the site: it answers HTTP 403 to the default client name of Python's `urllib` on the files under `public/` and on the link files. The check command sends its own client name (`sn120-v2-publisher-check`), so this does not touch it. A script of yours that reads these files must send a client name too.

## What the two checks catch

The test suite fails when:

- a parameter or a recipe value changes and the text stays the same (each field is changed alone);
- a new parameter is added and the text does not state it;
- a sentence holds a number that no parameter gives and that is not on the list of the test. Each number on that list stands in a phrase that the test builds from the constant of the code, or it is a formula, a step number, or a fact of the chain, of a file format or of HTTP that the test lists by its phrase;
- the text from a snapshot and the text from the `mining.json` that was read back differ.

The command fails when a published pair has one of the faults of the table above.

Neither check catches:

- a number that is written as a word ("three", "twice");
- a rule in words that is no longer the rule of the code. The check proves the numbers and the identity of the two files, not the meaning of a sentence;
- a number that the publisher computes from a parameter with a wrong formula. Such a number moves with the parameter, so the test accepts it;
- a difference between the published params and the params that the box really runs, when the command runs without `--state-dir`.
