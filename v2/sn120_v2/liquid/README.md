# Liquid evaluation (not deployed)

Liquid evaluates one frozen batch per GPU worker on untrusted rented pods. It is
**not a production writer**: it neither acquires the SN120 journal lock nor starts
another validator loop. It reads public heads and a lock-free journal copy. Its
records and proposals require review before any integration. No prod behavior,
recipe, seed, or scoring rule is changed by the `prod` preset.

## Pod and coordinator

`bootstrap.sh` is the same launcher for one- and eight-GPU pods. The Python
helper runs `nvidia-smi -L` and starts one worker per GPU with
`CUDA_VISIBLE_DEVICES=i`; inside that process the card is device 0, so the
existing two logical vLLM slots remain train slot 0 / king slot 1 (normally
`0.45` memory each). Each GPU has its own work directory and log.

```sh
python -m sn120_v2.liquid.bootstrap run --work /var/lib/sn120/liquid --log /var/log/sn120-liquid
```

`Coordinator` owns the queue and persistent JSON lease table. Each lease records
its `lease_id`, `worker_id=pod_id:gpu_idx`, batch, pinned head, and UTC expiry.
Heartbeat files extend the lease. Expiry requeues the batch and increments its
infrastructure attempts. A result for an expired or reissued lease is ignored
by lease ID. Head changes requeue work; results are ranked by z and only the
highest winner is proposed for confirmation.

The default transport is coordinator-driven SSH, with no agent forwarding and
per-pod known-hosts. The coordinator writes each job to a per-GPU inbox; the
worker writes heartbeat/progress/record and measurement-only king rows to its
outbox. The coordinator polls these files. No pod receives R2, chain, signing,
or rental credentials. No inbound pod port is needed on AffineValidator.

Optional HTTP pull is represented in configuration but **disabled and not
implemented**. It would require Jacob's approval, per-pod short-lived scoped
tokens, and a DevOps ingress change to AffineValidator.

For the original single-job CLI:

```sh
python -m sn120_v2.liquid.runner run --job job.json --work DIR
```

Exit codes are 0 for decided, 2 for an invalid batch, and 3 for infrastructure.
The runner uses prod fetch/admission/train/merge/serve/grade/judge code. Full-n
`prod` decisions use `judging.decide`. Efficacy never skips that full-n rule;
futility returns `no_decision`, not a loss. Cleanup removes the job, private
batch, LoRA/merged weights, rollouts, caches and downloaded heads. Only the
canonical result and digest survive. The result carries identities, scores,
outcome codes, gates, merged hash, code/install hashes and UTC timings.

## Autoscaling (ships disabled)

`autoscaler.py` turns a whole node into N ordinary per-GPU workers. Its config
defaults to `enabled=false`; `run` requires both that setting and `--execute`.
It selects **B300-only** one- or eight-GPU offers by cheapest USD/GPU-hour
within `tier_preference`, default `("spot", "secure")`; secure is tried only
when spot cannot fit. One GPU wins a price tie. Every rental event records its
tier. Spot disappearance requeues the lease and records a preemption event;
it does **not** prove billing stopped. GPU names in records are audit
metadata only and do not affect pooling or scheduling. Exact IDs in its own durable ledger are the only pods it can
remove. Release verifies absence. Rentals and notifications are JSONL outbox
events for an operator/agent to relay; this module never posts them itself.
Every rent/release event is addressed to
`devops:452a1cfd-9bb2-42a8-b0ed-96af482b202b`.

The two dials are `max_usd_per_hour` (default 300) and `max_workers`; whichever
binds first wins, including in-flight rentals. Scale-down selects only idle or
expired workers, never a live lease. The target is

```
W_target = clamp(ceil(Q * T_batch / target_drain_h), 0, dials)
W_ss = (lambda_reg - prod_rate) * T_batch
drain_h = Q / (W/T_batch + prod_rate - lambda_reg)
```

`plan` reports these quantities, with defaults `lambda_reg=1.07/h` and
`prod_rate=2/h`. At those rates liquid is useful for an existing backlog, not
a new steady-state inflow. A nonpositive net drain rate has no finite estimate.

```sh
python -m sn120_v2.liquid.autoscaler plan --config config.json --state-dir state --queue-depth 100
python -m sn120_v2.liquid.autoscaler run --config config.json --state-dir state --queue-depth 100 --execute
```

## Small runtime, fleet and alerts

`LiquidRuntime` composes the persistent lease coordinator and existing trusted
crown verifier. It durably retains admitted pool rows and each lease's exact
immutable snapshot, then verifies and countersigns terminal results into
`liquid_results.jsonl` and `proposals.json`. `FleetManager` reuses the
autoscaler rather than adding another rental controller. Provider observations
requeue a vanished owned pod's leases before recording its disappearance;
preemption records never assert that billing stopped. Failure and rental alerts
are metadata-only JSONL outbox records with an injected notifier. These are
explicit one-pass APIs, not daemons. They create no journal lock, production
weight writer, R2/chain client, or pod credentials. The existing hourly
current-assessment writer remains the sole production weight path.

## Pooled king (public rule experiment; default OFF)

The original orchestrator's `--king-pool` enables the `pooled` preset; parity
and `prod` remain local-king/prod-exact. Each pod appends only reward, token
count, capped flag, task/sample identity, head hash, sampling digest, vLLM and
image identity, pod/runner IDs, merged weights hash and source. It never logs
task text or answers. The coordinator pulls rows through the same outbox,
merges only exact head/environment/**deployed merged weights** matches, and
returns a canonical snapshot plus SHA-256. A missing snapshot is valid
local-only operation. LoRA-served rows cannot seed a future merged head.

All runners follow the same chunked schedule. By default it is publicly
reproducible:

```
schedule_salt_mode = "none"
seed = sha256("liquid-sched|" + head_hash)
```

**Miners can compute this order from the public head hash.** Optional `secret`
mode instead hashes `liquid-sched|head_hash|salt`. The salt stays on the
coordinator, never enters a job/pod row/log/snapshot, and is revealed in the
head-change audit ledger. Secret mode is OFF.

For each actually scored task, `d_t = challenger_mean - weighted_king_mean`.
The default estimator is prod's design-based weighted paired task-cluster
estimator: `delta=sum(w*d)/sum(w)` and
`SE=sqrt(n/(n-1)*sum((w*(d-delta))**2))/sum(w)`; it reduces to
`sqrt(sum((d-delta)**2)/(n*(n-1)))` for equal weights. It includes both shared
task difficulty and rollout noise. The default pooled preset uses prod's alpha-spending
early-drop rule (`drop_alpha=.05`, early-drop `z_bar=1.0`) and crowns only at
full n with `z>z_crown`; it never crowns at an intermediate look. The separate
`sequential` preset retains its explicitly experimental calibrated efficacy
bound. An opt-in `bernoulli` diagnostic uses Jeffreys shrinkage
`p=(successes+.5)/(n+1)` on both sides, with
`var_c=p_c(1-p_c)/n_c` and `var_k=p_k(1-p_k)*sum(weights**2)/sum(weights)**2`.
Then `z=sum(d)/sqrt(sum(var_c+var_k))`. Only tasks with eligible king samples
enter the prefix. Crown bar remains `params.z_crown` (normally 1.5).

The fixed-seed, 20,000-trial-per-arm `simulate_realistic_pool` comparison uses
`p_t~Beta(1.206,0.594)` (mean .67, concentration 1.8), two challenger samples
per task, and 500/1000/2000-task looks. The first two looks use only prod's
`drop_alpha=.05`, `z_bar=1.0` drop rule; crowning is final-only. These are
synthetic results, not production measurements. `MC SE` is the binomial Monte
Carlo standard error; all four null rates are within .21 percentage points of
the normal final-test tail `.066807`.

| King arm | Null crown (MC SE) | +.02 crown (MC SE) | +.02 mean tasks |
|---|---:|---:|---:|
| local 1x2 | .06805 (.00178) | .76760 (.00299) | 1994.425 |
| local 1x1 | .06790 (.00178) | .62620 (.00342) | 1989.425 |
| pool 10x1 | .06740 (.00177) | .91990 (.00192) | 1998.175 |
| pool 10x2 | .06880 (.00179) | .93580 (.00173) | 1998.825 |

At +.02, few runs are futile, so mean tasks-to-decision is near 2000. Pooling's
benefit is a smaller task budget for equal power, not a shorter fixed-budget
run. Each arm's seed is `1200671 + arm_index`.

For an independent 20,000-trial budget sweep, local 1x2 at 2000 tasks crowned
`.77290` at +.02. Linear interpolation of the bracketing estimates below gives
the approximate task budget matching that power. These are not precise power
curves: each budget has a binomial MC SE around .0025-.0035, and interpolation
adds model error. Ratios use the 2000-task reference.

| King arm | Bracketing power estimates (tasks) | Approx. equal-power tasks | Reference budget / estimate |
|---|---|---:|---:|
| local 1x1 | .75965 (3000), .81280 (3500) | 3061 | 0.65x |
| pool 10x1 | .70250 (1000), .76845 (1200), .81800 (1400) | 1208 | 1.66x |
| pool 10x2 | .73905 (1000), .79760 (1200) | 1116 | 1.79x |

These are task counts per evaluation, not aggregate GPU sampling costs across
all ten king contributors. They do not measure end-to-end rental or GPU cost.

The coordinator compares each pod's overlapping-task king mean against peer
means. A configurable three-SE discrepancy excludes it, records the reason,
uses local king only for its own challenger and marks that result for rerun.
Pools never mix heads or weights. Old head pools are retained read-only for
audit. Every result records the snapshot SHA-256, per-task king counts,
excluded pods and reproducibility metadata.

After H -> H', possible seeds are the winner's merged crown samples and
confirmation samples produced by weights exactly equal to H'. Confirmation
samples have weight 1. Crown samples are **held** until confirmation exists.
On common tasks `b=mean(crown-confirmation)` and its paired SE yield
`b_hat=max(0,b*b**2/(b**2+se_b**2))`; it is subtracted from crown rewards.
Crown weight is `min(1,n_confirm_tasks/n_crown_tasks,cap)`, default cap 0.5.
Effective sample counts use these weights. Snapshot metadata includes sources,
b, SE, correction, lambda and admission/rejection counts.

**Open integration:** the read-only prod confirmation-row adapter still needs
to be bound to the actual sealed confirmation evidence path. It is injected
and faked in tests; no production journal read/write has been added here.

## Public eight-GPU smoke

This smoke test has no parity replay and no private miner batch. Its only
batch input is the operator-supplied public r000284 UID 702 file whose SHA-256
starts `6d20871b`. Supply that file and the public `mining.json` and IRT
snapshot locally on the control box. The driver checks the batch bytes, builds
eight distinct pooled jobs on the current head, uses `own1` king and merged
serving, and records its explicit `n_tasks=50` / `train_time_budget_s=600`
overrides in every job and result. They are not ordinary runner defaults. The
budget may be increased up to the production value (`6000` seconds); increasing
`--train-steps` makes training longer, not shorter.

On the pod, use the operator-supplied pinned prod-freeze requirements (do not
substitute a different package set), Python 3.12 and torch cu130:

```sh
uv venv /root/liq/venv --python 3.12
uv pip install --python /root/liq/venv/bin/python -r /root/liq/prod-freeze-requirements.txt
uv pip install --python /root/liq/venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
```

Copy only the requested source checkout and public inputs; do not copy a
wallet, signing key, R2 environment, or other pod credentials. From the
control box, set the path variables without printing any environment values,
then run:

```sh
python -m sn120_v2.liquid.smoke run \
  --ssh 'ssh -i /path/to/pod-key root@POD_HOST' \
  --known-hosts /path/to/pod-known-hosts \
  --remote-root /root/liq/fleet \
  --batch /path/to/public-r000284-uid702.json \
  --contract /path/to/public-mining.json \
  --irt-snapshot /path/to/public-irt-snapshot.json \
  --block-hash BLOCK_HASH --hotkey PUBLIC_HOTKEY --registration-block REGISTRATION_BLOCK \
  --pod-id smoke --vllm-version VLLM_VERSION \
  --state-dir /path/to/smoke-state --kill-after-heartbeat 0
```

The eight foreground SSH worker commands run beside the coordinator poll;
they are not detached background jobs. Resume the identical command and input
files after interruption. Durable jobs, leases and pool snapshots are reused;
changed inputs are refused. Each heartbeat/progress/result/pool file uses the
same `FileTransport`. `--lease-ttl-s 600` is the smoke default. Acceptance
emits an immediate heartbeat and continues on a background thread throughout
fetch, admission and model loading. Workers record vLLM server PIDs, reap their
descendants on exit, and clear exact `nvidia-smi` compute PIDs on their physical
GPU before a replacement seat. An intentional kill-test SSH termination is
expected; the supervisor continues with the replacement lease. After a failed
run exhausts a durable job's infrastructure retries, it is `infra_exhausted`;
rerunning that state reports failure without launching another worker. **Use a
fresh state directory to retry.** The kill test
waits for an observed heartbeat, kills only the recorded foreground worker
PID, expires/requeues its lease, and rejects a late old-lease record. It does
not claim rental billing stopped. A separate `kill-worker --gpu N` command is
available after preparing durable state.

The report contains worker/lease/last-heartbeat UTC, phase, per-phase wall
times, canonical records, trusted pool snapshot digest, and per-component
pass/fail. Use `python -m sn120_v2.liquid.smoke report` with the same SSH,
remote-root, pod-id and state-dir arguments. Append `--wipe` to `run`, or use
the same arguments with the `wipe` subcommand, to remove disposable pod
artifacts and print only a relative-path verification listing. No task text,
gold answers, miner batch contents, seeds, environment values or secrets are
logged.

On 2026-12-08 every Lium B300, spot and secure, was whole-node only (`-c 1`
was refused). The actual smoke rental unit is therefore an 8x whole node.

## Environment and safety

SSH key and known-host paths, the read-only R2 environment file, and the
liquid-only Ed25519 signing-seed path are read by the original orchestrator
from `SN120_LIQUID_SSH_KEY`, `SN120_LIQUID_KNOWN_HOSTS`,
`SN120_LIQUID_R2_ENV`, and `SN120_LIQUID_SIGNING_KEY`. Secrets are never
printed or copied to pods. No signing key belongs on a pod. All timestamps are
UTC. GPU execution, Lium/R2/chain calls, deployment, and prod confirmation
adapter integration remain unperformed and untested here.
