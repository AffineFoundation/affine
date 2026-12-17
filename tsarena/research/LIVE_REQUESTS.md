# Live B300 Pod Requests (`tsarena/pod/run_pod.py`)

## 1. [COMPLETED in `tsarena-v2`] Task-Major Dispatch + `M=48k`, `C=320`, `mtp:2`
Verified on GPUs 0–1 (`/home/bb/data/tsarena-v2/`): balanced `156–167` graded/player, `11.77k tok/s/GPU`, `0.827` peak KV, `0` preemptions — matching simulator predictions (`11.7k`, `80.2%` KV, `0` preempts).

## 2. [COMPLETED in `tsarena-v3` (`gt-n16`)] Uncapped `max_tokens=65536` + `C=320` + `mtp:2` + `priority=task`
Answered directly by the 3.2h `gt-n16` run on GPUs 0–1 (`/home/bb/data/tsarena-v3/gt_n16_eval_util.jsonl.gz`), which ran the exact requested config (`max_tokens=65536, max_num_seqs=320, inflight=1.1x=352, mtp:2, priority=task, 9 players/GPU`):
- **Measured KV**: peak **0.859 (GPU0) / 0.869 (GPU1)** (sim predicted `0.876`!), mean `0.70` over 0–30m, **0 preemptions** in vLLM logs.
- **Measured throughput (`R_mtp_64k`)**: **11.40k tok/s/GPU** (0–30m), **11.15k** (5–30m), **10.81k** (full 3.2h); `from_eval_util` knots: `n=258 -> 9,738 tok/s`, `n=320 -> 11,027 tok/s` median (`ThroughputCurve.mtp_k2_64k_measured()`).
- **Measured completed gens (scaled x4 from 2 GPUs to 1x 8xB300 box, `t0=81.2s`)**: `5,208` @ 30m, `11,732` @ 60m, `22,848` @ 120m, `34,464` @ 180m, `36,864` @ 194.3m.
- **Verdict**: Uncapped 64k at `C=320 + mtp:2` is production-safe (0 preemptions, `<87%` KV) and is the recommended config.

## 3. [CLOSED BY MODEL CHECK] Multi-Sample `S=2` — NOT Recommended
Under a 1PL IRT generative model calibrated to G1b (`sigma_b=1.45`), `S=1` strictly dominated `S=2` and `S=4` at fixed `T=30m` in both tight (`0.720` vs `0.722/0.748`) and clearer (`0.628` vs `0.648/0.706`) regimes because repeating tasks shrinks unique task count `K` and raises `Var_task / K`. **Keep `--samples-per-task 1`.**

## 4. [PENDING ~00:00–02:00 LOCAL] Real `N=64` Ground Truth (`/home/bb/data/tsarena-gt64`)
Once `tsarena-gt64` lands, re-run `eval_n16.py` generalized to `N=16, 32, 64` real paired cohorts, refit `sigma_true` and `lora_throughput_factor`, and verify `K*(N)` (`K*(32)=4`, `K*(64)=8`) + `score=surv1` empirically.
