# Live B300 Pod Requests (`tsarena/pod/run_pod.py`)

## 1. [COMPLETED in `tsarena-v2`] Task-Major Dispatch + `M=48k`, `C=320`, `mtp:2`
Verified on GPUs 0–1 (`/home/bb/data/tsarena-v2/`): balanced `156–167` graded/player, `11.77k tok/s/GPU`, `0.827` peak KV, `0` preemptions — matching simulator predictions (`11.7k`, `80.2%` KV, `0` preempts).

## 2. [ACTIVE — 2-GPU LIVE CHECK ON GPUs 0–1] Uncapped `max_tokens=65536` + `C=320` + `mtp:2` + `priority=task`
**Why**:
- On real N=16 empirical replay AND 5-split CV holdout, **uncapped `65536` + `shards=2` + `score=surv1`** beat `M=48k` (`0.748` vs `0.832 pp` empirical gap; `4.325` vs `4.436 pp` CV holdout; `0.655` vs `0.625` `P(≤0.5pp)`) because `score=surv1` eliminates the paired-complete penalty of long answers while removing all truncation bias against verbose strong batches.
- Simulator predicts **87.6% peak KV and 0 preemptions** at `C=320, max_tokens=65536, mtp:2` (9 players/GPU). A 30-min 2-GPU check on GPUs 0 and 1 will verify whether uncapped 64k stays `< 92%` KV with `0` preemptions and measure steady-state `tok/s/GPU` at 64k vs `11.77k` at 48k.

**Exact `run_pod.py` args (2 idle B300s, GPUs 0 and 1 only, 9 players = 8 LoRAs + base)**:
```bash
CUDA_VISIBLE_DEVICES=0,1 python -m tsarena.pod.run_pod ... \
  --eval-gpus 0,1 \
  --samples-per-task 1 \
  --max-tokens 65536 \
  --max-num-seqs 320 \
  --eval-inflight-mult 1.1 \
  --priority task \
  --eval-time-limit-s 1800 \
  --spec-config mtp:2 \
  --tasks 1024
```
*(Drop outcomes + `eval_util` into `/home/bb/data/tsarena-v3/`.)*

**What we will check**:
1. Peak KV stays `<= 92%` with `0` preemptions at `C=320, max_tokens=65536, mtp:2`.
2. Steady-state `tok/s/GPU` with 9 players/GPU (expected `~10.7–11.5k`).
3. If KV preempts at `C=320, 64k`, fall back to `C=288` or `M=56k` (`57344`).

## 3. [CLOSED BY MODEL CHECK] Multi-Sample `S=2` — NOT Recommended
Under a 1PL IRT generative model calibrated to G1b (`sigma_b=1.45`), `S=1` strictly dominated `S=2` and `S=4` at fixed `T=30m` in both tight (`0.720` vs `0.722/0.748`) and clearer (`0.628` vs `0.648/0.706`) regimes because repeating tasks shrinks unique task count `K` and raises `Var_task / K`. **Keep `--samples-per-task 1`.**

## 4. [PENDING ~00:00–02:00 LOCAL] Real `N=64` Ground Truth (`/home/bb/data/tsarena-gt64`)
Once `tsarena-gt64` lands, re-run `eval_n16.py` generalized to `N=16, 32, 64` real paired cohorts, refit `sigma_true` and `lora_throughput_factor`, and verify `K*(N)` (`K*(32)=4`, `K*(64)=8`) + `score=surv1` empirically.
