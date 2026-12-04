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

## Training: the one-hour rule

The continuous validator has no training-unit cap. Admission uses production
`Params`, with `max_train_token_steps` replaced by
`max_train_token_steps_override` (default 0, no cap). The replacement is made
with `dataclasses.replace`, and the `cont_inputs` journal record holds the
live and continuous values and both params hashes. The limit is time instead:
each seat gets one GPU and `train_wall_s` (3600 s) of training wall clock.

The clock starts at `/out/READY` if it appears within `load_cap_s` (300 s).
If READY is later than that, or never appears, the hour starts at 300 s and
the time already spent loading counts toward `train_wall_s`, so the deadline
is sandbox-start + 3600 s. At the deadline the seat gets SIGTERM, then after
`kill_grace_s` (10 s) SIGKILL and a cgroup or container kill. `TimedTrainer`
(`train1h.py`) then scores the newest COMPLETE checkpoint that passes the
adapter checks (`adapter.py`). `/out` is measured against the disk limit
every `disk_check_s` (5 s).

- Outcomes: `ok`, `timeout_scored`, `timeout_no_adapter`, `crash`,
  `invalid_adapter`, `infra`.
- A crash, OOM or nonzero exit before the deadline fails the seat even if an
  adapter exists.
- Runtime faults, pin mismatches and a failed trusted GPU probe raise
  `InfraError`. Docker exit codes 125–127 are infra only when that probe or
  a trusted `docker info` check also reports a fault. A batch is re-queued
  at most `max_infra_requeues` (2) times; the next infra-classed end fails
  it (`infra_limit`). The journal records `infra_requeues`.
- Other failures raise `TrainFailed`, a `BatchRejected`. They are journaled
  as `seat_removed` with reason `rejected` and the `outcome`.
- The jail loads a default-deny seccomp allowlist after setup (see
  `seccomp.py` and SANDBOX_RISKS.md). Docker keeps its default seccomp
  profile and `no-new-privileges`.

Each phase (stage, load, train, end) is journaled as `train_phase` with UTC
unix times, the seed (`train_seed`, also passed as `AFFINE_SEED` and
`/in/seed.json`), the pins, the exit code and the log size. The full per-seat
report is `<state>/train-reports/<batch>-<seed>.json`, and the capped
head+tail output is `<state>/train-logs/<batch>-<seed>.log`.

Two paths share the sandbox and the clock:

- **The recipe trainer** (`SandboxedRecipeTrainer`) is production
  `LoraTrainer` with only `_run` replaced. The job runs as
  `recipe_entry.py`, which calls production `train_job.train` unchanged and
  adds `READY` and periodic checkpoints. Pins, row reading, report checks,
  upload and the artifact are production code.
- **Miner training code** (`MinerCodeTrainer`, `affine-train-v1` bundles,
  `miner_code_enabled`) is described in MINER_TRAINING_CONTRACT.md. Its
  checkpoint is re-encoded into the production LoRA layout before upload.

The sandbox backends (`sandbox.py`) are:

- `jail` (default): namespaces, a pivot_root, cgroup v2 and uid 65534. It
  needs root.
- `docker`: a pinned `repo@sha256` image with `--network none` and
  `--cap-drop ALL`.
- `none`: refused unless `allow_unsandboxed_for_tests`.

`plan()` is a pure function, and the unit tests assert its argv, environment,
mounts and devices. Residual risks are in SANDBOX_RISKS.md.

Own-prompt exclusion: each `Batch` carries `excluded_tasks`, the pool task ids
of its own training prompts. For a recipe file these are the GRPO and SFT
prompts, read as production reads them; for a bundle, the declared data
files. A draw on one of those tasks is flagged `excluded` in the draw log and
voided for that seat only. The king and other seats still use it. The journal
records only counts (`excluded_tasks` at serving, `excluded_draws` at
removal). Replay reads the flag from the draw log, so it stays exact. A
crowned king's set is written to `local/audit/king-excluded/` for audit and
never changes its draws. A bundle's (prompt, target) rows feed the same
recitation gate as a recipe file.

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
