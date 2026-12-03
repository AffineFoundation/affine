# Continuous evaluation design

## Boundary

This package is a local test scheduler. It does not set weights, pay crowns,
publish a website, access a wallet, construct a production journal/mirror, or
pull production journal records. `ReadOnlyStore` denies mutation methods.
`assert_no_wallet` runs before the controller opens local state.

The input source is the full `queue.line` and `queue.files.verdicts` in
`public/mining.json`. Admission reads the matching miner batch and rechecks its
hash and contents. The local frozen batch, LoRA, merged model, rollout capture,
journal and draw log are separate from the read-only production projection.
Public model/master reads and local artifact writes use `LocalOutputStore`.

## Paired stream

The task source samples independently with replacement, proportional to current
IRT draw mass, and applies the configured anchor rate. For draw `k` the rollout
seed is `rollout_seed(stream_seed, f"{task_id}#{k}", sample)`. The seat and first
king copy share sample zero; the second king copy has an independent sample one.
Every model has its own draw cursor. A seat can receive no more than one result
per shared stream draw, bounding its lag to at most one outstanding draw.

The observed difference is the seat pass indicator minus the mean of the two
king pass indicators. Non-pass outcome codes are zero. Per-draw canonical JSONL
records contain the UTC Unix timestamp, GPU, model/version, generation, task,
seed and raw outcome. Every row is fsynced; rotation is contiguous and replay
rejects torn final records.

## Decisions and handover

`DecisionEngine` is shared by live control, simulation and replay. Its config
hash appears in every decision. MixBet is the default crown test; aGRAPA,
NormalMixtureCS and predictable empirical-Bernstein comparisons remain options.
Only the bounded betting methods are exact anytime tests. The crown needs its
signal, minimum draws, decision cadence and all cap, cover, anchor, recitation
and enabled KL guards. Futility and the per-seat task cap remove seats without
a crown.

On a crown, the winner's already-tested merged model becomes king copy zero;
one old king reloads that model as copy one and the other old king is freed.
Remaining seats reset their statistical evidence and cursors against the new
king generation. After a crown the existing local `LoraFolder` folds the
crowned LoRA into a new local base/master, using the tested merged-candidate
proof; subsequent batches train on that folded head. If the fold is not
available, intake continues on the last folded head rather than stalling. The
seat journal records `head_version_trained_on`; this fallback is a known
test-only difference from production's same-head crown/fold sequencing.
Training and serving never share a GPU. `repair_on_reset` is
currently disabled; no repair inference is performed.

A local chained journal records configuration, starts, trained artifact hashes,
merged-base identities, gates, serving, removals, crowns and generation resets.
Replay activates seats at their original joins, consumes raw paired rows and
compares the full emitted removal/crown/reset stream exactly.

## Public output and simulation

`public_summary.json` contains crowned-seat records and aggregate counts only.
It never contains current seat capital, means, outcomes or identities. Replay
and status open local files only. The simulator accepts JSON arrival times,
training durations, effects and task pass probabilities and reports simulated
queue wait, utilization, churn and crown timing. It uses the same decision
implementation, not a separate statistical shortcut.

The fake backend binds only to `127.0.0.1`, serves OpenAI-shaped replies and
uses the production request builder, reply parser and grader. The CPU scenario
uses eight logical GPUs and validates crown, handover, removals, exact replay,
public-summary redaction and read-only store mutation denial.

## Operational limits

The live adapter requires local cached production objects, the pinned worker
image and code digest, and GPUs supplied by the operator. It has no production
write path and no deployment integration. A live GPU run is not exercised by
the CPU tests; admission, training, merged serving and real KL must be qualified
on the intended test machine before an operator relies on live crowns.
