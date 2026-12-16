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

## 2. [CLOSED BY MODEL CHECK] Multi-Sample `S=2` — NOT Recommended
Under a 1PL IRT generative model calibrated to G1b (`sigma_b=1.45`), `S=1` strictly dominated `S=2` and `S=4` at fixed `T=30m` in both tight (`0.720` vs `0.722/0.748`) and clearer (`0.628` vs `0.648/0.706`) regimes because repeating tasks shrinks unique task count `K` and raises `Var_task / K`. **Do not spend B300 time on `S > 1`; keep `--samples-per-task 1`.**

## 3. [SECOND PRIORITY] Independent Epoch / Wider-Gap LoRA Set (for Clean Holdout)
**Why**: G1b has a 4-way tie within 0.9% (`65.1–66.0%`), which is smaller than the ~1.4% paired SE of a 991-task 50/50 holdout split (causing even the full-991-task sim oracle to get `0.895` holdout regret). A second full 2048-task eval run on a different epoch's LoRAs (or with `N=16` LoRAs to validate `score=surv1` live) will give a high-SNR out-of-sample benchmark.
