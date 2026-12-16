# Live B300 Pod Requests (`tsarena/pod/run_pod.py`)

Experiments that would most validate or unlock the next regret reduction on 8xB300 (drop outcomes + `eval_util` into `/home/bb/data/tsarena-v2/` etc.).

## 1. [HIGHEST PRIORITY] True Task-Major Dispatch + `M=48k`, `C=320`, `mtp:2`
**Why**:
- In `tsarena-v1` (`v1-mtp2-c384-m32k`), `base`, `337`, and `914` submitted all 2,048 tasks (`6,144` requests = 100% of `eval_inflight_mult=2.0`) between `t=125.6s..146.3s` before the other 6 LoRAs submitted a single request. As a result, `base/337/914` finished `1,023–1,223` tasks each while the other 6 LoRAs finished only `~610` each, costing ~30% of paired-complete tasks (`449` vs `~640` under true task-major).
- On the live-calibrated simulator (5-split CV holdout + in-sample), `M=48k` beats `M=32k` by **-0.027 holdout regret** (`0.838` vs `0.865`) and **-0.33 pts holdout acc gap** (`2.317` vs `2.648`) by eliminating `M=32k` truncation bias while still cutting off the 37%-accurate 49k–65k tail.
- `C=320` with `mtp:2` keeps Peak KV at **~83%** (0 preemptions), whereas `C=384` + `M=48k` + `mtp:2` hits `~98%` KV and triggers ~100+ preemptions.

**Exact `run_pod.py` args** (once `EvalDispatcher` adds all players before filling the queue, or with `--eval-inflight-mult 1.1`):
```bash
--samples-per-task 1 \
--max-tokens 49152 \
--max-num-seqs 320 \
--eval-inflight-mult 1.1 \
--priority task \
--eval-time-limit-s 1800 \
--spec-config mtp:2 \
--tasks 2048
```
*(Temperature: contract default.)*
**What we will check**:
1. Paired-complete tasks jump from `449` to `~475+` (at `M=48k`) or `~640` (at `M=32k`) with balanced per-player completion counts across all 9 players.
2. Peak KV stays `~80–85%` with `0` preemptions at `C=320, M=48k, mtp:2`.
3. Refit `R_mtp(320)` directly from `eval_util`.

## 2. [PENDING ROUND 3 MODEL CHECK] Multi-Sample `S=2` Measurement
Will be updated with exact args if model-based IRT analysis in Round 3 shows `S=2` beats `S=1` at fixed `T=30m` (currently G1b only has `S=1`, so within-task vs across-task variance is model-estimated).
