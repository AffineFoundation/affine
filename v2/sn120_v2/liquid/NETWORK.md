# Production liquid network (build/cutover preparation only)

`liquid.net` is the future sole SN120 journal owner. It reuses the production
reducer, journal/R2 mirror, queue/admission, train/serve/grade/judge, fold,
publication and hourly `weights_writer`. It does not run the archived round
loop or create another weight path. Nothing in this checkout deploys it.

## Secret shared order and seats

For head `H` (its exact head-version hash), the coordinator keeps 32 random
bytes `salt_H`, hex-encoded only when used in the derivation below. The draw
seed is

```
sha256("liquid-sched|" + H + "|" + salt_H_hex)
```

The IRT snapshot and this seed define one permutation. Gate seats consume
zero-based range `0:2000`; fresh confirmation consumes `2000:4000`. The seed is also the
`sn120_v2.replicate --salt` reproduction seed after revelation. A seat's
coordinator-derived train seed is

```
sha256("liquid-train|" + H + "|" + salt_H_hex + "|" + batch_sha256)
```

(the SHA strings are lowercase hex). The salt never enters pod jobs, pool
records or logs. On replacement it is revealed in public head/seat metadata and
`salt_revealed`; a fresh salt is then generated for the new head.

One challenger occupies one GPU and uses the production LoRA recipe and merged
serving. King samples contain measurements only and enter the existing exact
head/environment/weights-bound pool. `net run` uses shared king work: it stops
claiming a task after the merged eligible pool has `K=8` distinct rows from at
least two pods. Uncovered prefixes start striped across the eight running
seats; pool exchange lets those seats steal remaining uncovered tasks from
each other. There is no per-runner king floor by default, and king-skipping
seats still score paired-by-task through `pooled_score_tasks`. Only tasks with
eligible king samples count. Final decisions require K/two-pod coverage on every
scored task; insufficient coverage fails at the existing deadline as an
infrastructure retry, never a partial-evidence crown or loss. Skipped local nulls
remain empty in result/KL bookkeeping. Cap-hit comparisons use the eligible pool's
actual capped indicators. Local king shards are restored on restart, and only the
winner's own published rows seed its crown/confirmation evidence. Three-SE pod
exclusion, identity checks and merged-weights admission remain mandatory.

Pooled seats use one-task claims and production's streaming worker, refilling its
client slots as individual rollouts finish rather than waiting for a whole
500-task chunk. A look still requires its exact complete prefix; lookahead never
enters that prefix's statistic. The round deadline and cap-hit checks are the
production paths. At the training deadline production stops all training jobs;
a first full-budget batch is `TIMED_OUT`, while a later/interrupted batch is
`NOT_TRAINED`. Liquid does not extend either deadline. If a one-GPU liquid
attempt reaches the production training timeout, the liquid adapter returns
infrastructure rather than judging the miner. Its journal retry carries a
two-GPU capability and a new lease ID. Only an idle node's explicitly launched
capacity worker can receive it: ordinary workers are quiesced before dispatch,
and the trainer receives both physical devices. Ambient visibility alone never
grants this capability. Production's charged `TIMED_OUT` behavior is unchanged.

For scored tasks, `d_t = challenger_mean_t - pooled_king_mean_t`; production's
design-based paired estimator in `pooled.py` supplies `delta_n`, `se_n` and
`z_n = delta_n/se_n`. At looks `n = 250,500,...,2000`, with the confirmed
block size `N=2000`, futility uses the optimistic alternative
`delta_opt = delta_n + 2*se_n`. Let `s_n = se_n*sqrt(n)` and
`v_t` be the observed unbiased per-task variance (`s_n**2`); project
`v_projected = s_n**2 * N/n`. Conditional on the prefix, the future increment
is independent with mean `delta_opt*(N-n)` and variance `v_projected`. Thus

```
m = delta_n*n + delta_opt*(N-n)
P(Z_N > 1.5 | data_n, optimistic) = Phi((m - 1.5*sqrt(v_projected)) / sqrt(v_projected))
```

Stop as LOSS below `0.01`. With zero `se_n`, continue unless the projected
final statistic cannot exceed 1.5. Production invalid/KL/cap guards also stop.
Crown candidates require exactly `n=2000`, positive `se_n` and `z>1.5`; no
look can crown early. KL floor, cap-hit, anchor veto, dedup/copy protection and
SPEC 2.4 winner's-curse correction still apply before future pool seeding.

The offline Monte Carlo check uses paired Bernoulli tasks with true challenger
uplifts +1pp and +2pp, fixed seeds, the same 250-task looks and final `z>1.5`.
It reports futility rates for every trajectory that would otherwise crown and
binomial MC standard errors; it is a calibration check, not a claim that a
finite Monte Carlo result proves zero false futility.

## Confirmation, head and queue

A candidate immediately obtains one confirmation lease on a different node
than its trainer. One confirmation is in flight per head; later candidates
wait by z. The coordinator pulls the candidate LoRA, verifies every byte,
deterministically remerges on AV's CPU as `fp32 master + LoRA -> round_bf16`,
and requires the runner-reported served hash. Only the verified merged bytes go
to the confirming runner. Fresh tasks `2000:4000` require `z>0.5`; the same
futility rule may end a loss.

A pass uses production fold/publication and appends direct `head_applied` with
king `(uid, hotkey, batch, LoRA hash)` metadata, without `pending_king`. Its
payout ID is the next canonical `rNNNNNN` after inherited production rounds;
the separate seat ID remains the artifact, LoRA and public-lineage identifier.
It journals both the stacked LoRA parent and folded head, and requires the fold's
base hash to equal the served merged hash. A private durable pass intent fixes
the result before public writes; journal-guided recovery finishes publication,
head application, reveal, rebinding and finalization without double-crowning.
The private salt-transition record retains both old and new secrets until the
old salt's reveal commits. Expired confirmations requeue rather than becoming
losses. Admission applies queue drops, demotion and restoration atomically with
`seat_opened`; copies settle as duplicates without creating a seat.

On a crown, the old salt is revealed, a new salt installed, in-flight seats
requeued on the new head, old-king evidence dropped and the new pool reseeded
under SPEC 2.4 from the gate and confirmation measurement rows. Failure settles
LOSS and leaves head/kings unchanged. Registration order,
`queue_drop_at_turn`, valid-at-turn checks and frozen private batches are
unchanged, except private bytes live at `private/seats/<seat_id>/batch.json`.
Only the coordinator accesses R2; pods receive batch bytes over SSH.

## Payout semantics (Jacob's 2026-12-08 17:48 UTC decision)

Liquid has no accounting windows and never emits `accounting_round_closed`.
It creates no synthetic null rounds, and no liquid seat, time interval or
null-window rule prunes a king. Inherited production history is frozen and
read unchanged by the exact production writer: existing nulls are never
filtered or reinterpreted, so previously pruned kings cannot reappear.
Any number of losses, invalid outcomes, duplicates, infrastructure retries or
failed confirmations leaves the paid set unchanged. A paid king leaves the
payee set only when a later crown replaces it under the production crown and
`kings_window` rule. The existing sole hourly best-assessment writer,
transaction cursor, six-hour contribution half-life, UID mapping and last
valid assessment are preserved. No new null rounds reach the writer.

## Operation and safety

`python -m sn120_v2.liquid.net run --state-dir DIR --stack ...` takes a
lifetime nonblocking coordinator lock, checks leader liveness, and opens the
production journal. Competing leaders are refused. Each persistent poll replays
canonical state, requeues expired work, runs production registration/admission
and queue changes, and publishes `mining.json`/the public queue. The published
phase is `LIQUID NETWORK RUNNING`, with no synthetic `RUNNING rNNNNNN` round.
It then dispatches through SSH `FileTransport`, consumes heartbeats, pool
snapshots and results, and runs the exact-ID fleet controller. New nodes receive
`shared/mining.json` **after** publication, before code/dependency bootstrap and
shared-head prefetch. Worker leases last at least 600 seconds; the default is
3600 seconds. `poll_s` defaults to 30 seconds.

Reducer events are `seat_opened`, `seat_leased`, `seat_heartbeat`,
`seat_settled`, `seat_requeued`, `confirmation_opened`, `confirmation_requeued`,
`confirmation_resolved`, `salt_revealed`; existing `head_applied`, registrations
and params retain their behavior. `accounting_round_closed` is rejected as
corrupt if encountered, never emitted. Production verification recomputes the
result's exact zero-based draw, pool identity/snapshot and statistics on AV.
Each lease has an immutable dispatched job and immutable delivered pool; the
result must name that pool, not a newer mutable pool. Identical accepted
results are acknowledged idempotently; stale/conflicting results cannot settle.
Gate losses/futility settle without a crown. Invalid results remain unsettled;
infrastructure outcomes requeue within production retry limits. Confirmation
infrastructure outcomes wait for ordinary expiry/requeue, never a fabricated
loss or crown. The trainer is retained through candidate/confirmation work.

Whole 8x B300 nodes for every gate and confirmation runner are leased spot
first, with secure only as an availability fallback. Both tiers are untrusted;
tier never relaxes different-node confirmation, AV-built merged weights,
three-SE pod drift exclusion, dedup or copy guards. AV owns the fleet through
the already-authenticated Lium CLI; no separate box-side fleet service or
inbound coordinator service is used. Commands are constructed without a shell:
`lium ls --tier spot --format json` (and secure fallback), `lium up <exact-node>
-c 8 -y --json --name <name> --ttl <seconds> --template
bb50bd64-e363-4adc-8111-1d44c8e36807`, `lium ps --format json`, and `lium rm
<exact-pod-id>`. Provider effects require the service's explicit
`--execute-fleet`; `--dry-fleet --node-list FILE` never rents and registers only
explicit `pod_id<TAB>ssh ...` rows. Foreign/discovered pod IDs are never
released. The exact rental response, including its SSH endpoint, is persisted
before rental notices, so a restart cannot lose a billable pod. Released pods
are pruned from worker registration before subsequent dispatches.

The node target is `clamp(ceil(queue_depth/8*margin), min_nodes, max_nodes)`;
`--max-nodes` defaults to one and is capped at 16, with a USD 520/hour budget
cap. AV pushes an operator-supplied source tarball and exact dependency freeze,
installs a uv Python 3.12 venv plus cu130 PyTorch, copies the reserve catalog,
prefetches the published shared head, and starts eight PID-guarded foreground
workers with `setsid`. Pods have no signer, R2/chain credentials, journal access
or inbound service. V1 explicitly permits the reserve catalog on untrusted
pods. Rental and DevOps JSONL records default to
`/home/const/sn120-liquid/rentals.jsonl` and
`/home/const/sn120-liquid/devops_events.jsonl`.

This is build/cutover preparation, not live qualification. The persistent
runtime is covered by offline synthetic stores, journals and in-memory SSH;
real Lium response variations, actual pod setup/GPU execution, real R2
publication/mirroring and systemd operation still require operator-controlled
qualification. The alert monitor remains available but is not yet called by the
persistent loop. Increment 3 (AV-only grading, completion tails, bounded AV
grading/backpressure, and AV reserve-live/ingest ownership) is intentionally not
implemented here. The hourly writer is not started by this service and remains
the sole chain-weight writer.

Atomic current alerts, breach history and per-loop heartbeat live under
`/home/const/sn120-liquid/alerts`. Alerts cover no runner for ten minutes,
nonempty queue without settlement for two hours, three consecutive rental
failures, stuck leases beyond four expected durations, and coordinator
heartbeat. Public outputs contain only crowned batches, signed head links and
round-equivalent seat records: never loser/queued batches, task text, gold
answers or judge reasoning. No signing key or pod credentials leave AV.
