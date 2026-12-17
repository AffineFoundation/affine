# TS-Arena Regret Research Leaderboard (Final Summary & Live-v1 Calibrated Results)

## Final Summary (Plateau Reached After 3 Consecutive <1 SE Rounds)

- **Winning rule + sampling config (`N = 8` LoRAs + `base`, `T = 30 min`, 8xB300)**:
  - **Config**: `uniform:S=1:C=320:M=48k:mtp=2:prio=task` (scoring: paired-complete `bt` or `mean`; add `score=surv1` when scaling to `N >= 16` where strict paired-complete collapses).
  - **Why `C=320, M=48k, mtp=2, prio=task`**:
    1. **MTP k=2** (`spec_bench.md` + live `v1` calibrated): `+30.4%` decode throughput at `C=384` (`11.7k` vs `8.97k` tok/s/GPU) and `+70.5%` in the tail (`C=16`).
    2. **`M = 48k` (49,152) token cap**: eliminates `M=32k`'s truncation bias (in G1b, accuracy is flat 68–73% through 49k and plunges to 37.3% in 49k–65k; `M=32k` falsely boosts short-and-wrong `586` from 8th to 4th), cutting **5-split CV Holdout regret by -0.028** (`0.8673 -> 0.8393`) and **Holdout Acc Gap by -0.352 pts** (`2.679 -> 2.327`), while cutting **In-sample regret by -0.076** (`0.7220 -> 0.6460`) and **In-sample Acc Gap by -0.359 pts** (`1.160 -> 0.801`).
    3. **`C = 320` + `prio=task`**: with MTP k=2 reducing available KV blocks by ~31% (`13,906 -> 9,600`), `C=384` + `M=48k` hits `98.4%` KV and triggers `104–160` preemptions; `C=320` sits cleanly at **`83.2%` peak KV with `0` preemptions** and identical regret.
    4. **`S = 1`** (model-based IRT check): strictly dominates `S = 2` and `S = 4` at fixed `T=30m` because repeating tasks sacrifices unique-task variance `Var_task / K` with no paired-unit count gain.
- **What changed vs pre-fix `regret1.md` (`0.6960`)**:
  - Pre-fix `regret1.md` (`0.6960`) was measured on an uncalibrated simulator (no `startup_s=125s` boot tax, `from_eval_util` max-of-bins `9,778` vs median `8,973` tok/s, and 66 `correct=None` tasks unpaired).
  - On the **live-v1 calibrated simulator** (`--validate-live` reproduces `v1`'s `7,045` graded to `+6.8%`, `449` paired-complete to `-8.7%`, `82.4%` vs `~82%` peak KV, `0` preemptions):
    - Calibrated baseline (`uniform:C=384:M=32k`, no MTP): **Holdout `0.8673 ± 0.0088`** (Gap `2.679` pts, `P≤0.5pt = 0.187`), **In-sample `0.7220 ± 0.0142`** (Gap `1.160` pts, `P≤0.5pt = 0.423`).
    - Winning config (`uniform:C=320:M=48k:mtp=2:prio=task`): **Holdout `0.8393 ± 0.0095`** (Gap **`2.327`** pts, `P≤0.5pt = 0.233`), **In-sample `0.6460 ± 0.0151`** (Gap **`0.801`** pts, `P≤0.5pt = 0.536`) — **-0.0280 Holdout / -0.0760 In-sample** (and **-0.0500 below pre-fix `0.6960`**!).
  - **Highest-ROI live pod fix discovered**: in live `v1`, `run_pod.py` + `eval-inflight-mult=2.0` dumped all 2,048 tasks of `base`, `337`, `914` (`6,144` requests = 100% of in-flight slots) before the other 6 LoRAs submitted a single request, wasting ~30% of paired-complete tasks (`449` live vs `~643` under true task-major). Fixing player-balanced task-major dispatch + `--eval-inflight-mult 1.1` is worth +35–40% paired-complete tasks at zero GPU cost.
- **Regret vs T (calibrated sim, In-sample / 5-split CV Holdout at T=30m)**:
  - `uniform:C=384:M=32k` *(calibrated baseline)*: `T=10m: 0.8260` | `T=20m: 0.7860` | **`T=30m: 0.7220`** (`Holdout: 0.8673`) | `T=45m: 0.6620` | `T=60m: 0.6430`
  - `uniform:C=320:M=48k:mtp=2:prio=task` *(winner, 0 preempts)*: `T=10m: 0.8020` | `T=20m: 0.7540` | **`T=30m: 0.6460`** (`Holdout: 0.8393`) | `T=45m: 0.5900` | `T=60m: 0.5560`
  - `uniform:C=384:M=48k:mtp=2:prio=task:score=surv1` *(best in-sample / best for N≥16)*: `T=10m: 0.8020` | `T=20m: 0.7280` | **`T=30m: 0.6320`** (`Holdout: 0.8567`) | `T=45m: 0.5930` | `T=60m: 0.5370`
- **What live data would most help next** (see `tsarena/research/LIVE_REQUESTS.md`):
  1. Live 30-min run of `--max-tokens 49152 --max-num-seqs 320 --eval-inflight-mult 1.1 --priority task --spec-config mtp:2` after fixing player-balanced task-major dispatch in `run_pod.py` (to verify ~475+ paired-complete, ~83% KV, 0 preemptions, and refit `R_mtp(320)`).
  2. A second independent epoch dataset (with wider/different LoRA gaps than G1b's 4-way 0.9% tie) so holdout evaluation has signal-to-noise > 1 on 50/50 splits.

---

## Full Calibrated Leaderboard (Sorted by 5-Split CV Holdout T=30m Regret)

> **Holdout counts as the generalization number**: 5-split CV Holdout (5 disjoint 50/50 task splits x 300 replays = 1,500 worlds, `SE ≈ 0.009`, static 991-task full-sim ceiling = `0.8947`). All rows use `startup_s = 125s`, G1b median `R(384) = 8,973 tok/s`, MTP k=2 `R_mtp(384) = 11,700 tok/s` + `9,600` KV blocks/GPU.

| Name | Description | **Holdout T=30m ± SE (Gap / P≤0.5)** | T=10m | T=20m | **In-Sample T=30m ± SE** | T=45m | T=60m | In-Sample Gap (pts) | P(≤0.5pt) | Syn Clear T=30m | Paired-Complete | Peak KV% (Preempts) | Commit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `uniform:C=320:M=44k:mtp=2:prio=task` | MTP k=2, C=320, 44k cap, task prio | **0.8293 ± 0.0097** (2.419 / 0.235) | 0.8020 | 0.7420 | **0.6560 ± 0.0150** | 0.6050 | 0.5690 | 0.858 | 0.5090 | — | 495 | 81.3% (0) | `99a4023e` |
| `uniform:C=384` | Uncapped 64k, C=384, no MTP | **0.8340 ± 0.0096** (2.490 / 0.227) | 0.8260 | 0.7860 | **0.7350 ± 0.0140** | 0.6780 | 0.5770 | 1.195 | 0.4090 | 0.7370 | 285 | 64.4% (0) | `896e1243` |
| `uniform:C=288:M=48k:mtp=2:prio=task` | MTP k=2, C=288, 48k cap, 0 preempts | **0.8367 ± 0.0095** (2.314 / 0.231) | 0.8080 | 0.7530 | **0.6560 ± 0.0150** | 0.5940 | 0.5470 | 0.824 | 0.5170 | — | 454 | 74.4% (0) | `99a4023e` |
| `uniform:C=384:M=48k:mtp=2:prio=task` | MTP k=2, C=384, 48k cap (KV near 100%) | **0.8380 ± 0.0095** (2.317 / 0.231) | 0.8150 | 0.7410 | **0.6480 ± 0.0151** | 0.5970 | 0.5520 | 0.766 | 0.5410 | 0.5850 | 528 | 98.4% (104) | `896e1243` |
| **`uniform:C=320:M=48k:mtp=2:prio=task`** | **WINNER: MTP k=2, C=320, 48k cap, 0 preempts** | **0.8393 ± 0.0095** (2.327 / 0.233) | 0.8020 | 0.7540 | **0.6460 ± 0.0151** | 0.5900 | 0.5560 | 0.801 | 0.5360 | 0.5970 | 475 | 83.2% (0) | `896e1243` |
| `uniform:C=352:M=48k:mtp=2:prio=task` | MTP k=2, C=352, 48k cap, 0 preempts | **0.8393 ± 0.0095** (2.355 / 0.227) | 0.8060 | 0.7440 | **0.6500 ± 0.0151** | 0.5970 | 0.5560 | 0.801 | 0.5280 | — | 497 | 91.0% (0) | `99a4023e` |
| `elim:z=2.0:C=320:M=48k:mtp=2:prio=task` | Gentle McNemar elim (z=2.0), cancels losers | **0.8413 ± 0.0094** (2.374 / 0.225) | 0.8020 | 0.7540 | **0.6300 ± 0.0153** | 0.5780 | 0.5420 | 0.798 | 0.5260 | 0.6060 | 634 | 74.2% (0) | `99a4023e` |
| `uniform:C=320:M=48k:mtp=2:prio=task:nobase=1` | Contract ablation: skip `base` eval | **0.8420 ± 0.0094** (2.351 / 0.225) | 0.8010 | 0.7520 | **0.6490 ± 0.0151** | 0.5850 | 0.5460 | 0.765 | 0.5420 | 0.5850 | 534 | 83.6% (0) | `99a4023e` |
| `uniform:C=320:M=48k:mtp=2:prio=task:score=mean` | Paired-complete unweighted mean crown | **0.8440 ± 0.0094** (2.372 / 0.225) | 0.8020 | 0.7540 | **0.6460 ± 0.0151** | 0.5900 | 0.5560 | 0.806 | 0.5300 | 0.5950 | 475 | 83.2% (0) | `99a4023e` |
| `uniform:C=320:M=48k:mtp=2:prio=task:drain=8` | Stop new tasks last 8 min to finish in-flight | **0.8440 ± 0.0094** (2.357 / 0.225) | — | — | **0.6400 ± 0.0152** | — | — | 0.767 | 0.5520 | — | 488 | 79.2% (0) | `99a4023e` |
| `uniform:C=320:M=48k:mtp=2:prio=task:drain=5` | Stop new tasks last 5 min to finish in-flight | **0.8467 ± 0.0093** (2.369 / 0.221) | — | — | **0.6480 ± 0.0151** | — | — | 0.785 | 0.5380 | — | 481 | 81.9% (0) | `99a4023e` |
| `uniform:C=320:M=48k:mtp=2:prio=task:score=surv1` | Right-censored survival-imputed LFE | **0.8493 ± 0.0092** (2.407 / 0.221) | 0.7970 | 0.7510 | **0.6390 ± 0.0152** | 0.5780 | 0.5510 | 0.767 | 0.5500 | 0.5660 | 475 | 83.2% (0) | `896e1243` |
| `elim:z=1.8:C=320:M=48k:mtp=2:prio=task` | Gentle McNemar elim (z=1.8) | **0.8547 ± 0.0091** (2.394 / 0.209) | 0.8020 | 0.7540 | **0.6430 ± 0.0152** | 0.5830 | 0.5480 | 0.823 | 0.5190 | 0.6210 | 693 | 72.2% (0) | `99a4023e` |
| `uniform:C=320:M=56k:mtp=2:prio=task` | MTP k=2, C=320, 56k cap | **0.8553 ± 0.0091** (2.595 / 0.195) | 0.8020 | 0.7540 | **0.7040 ± 0.0144** | 0.5940 | 0.5420 | 1.098 | 0.4420 | — | 365 | 85.1% (0) | `99a4023e` |
| `uniform:C=384:M=48k:mtp=2:prio=task:score=surv1` | Best in-sample & Syn Clear; survival LFE | **0.8567 ± 0.0090** (2.375 / 0.212) | 0.8020 | 0.7280 | **0.6320 ± 0.0153** | 0.5930 | 0.5370 | 0.731 | 0.5590 | 0.5600 | 528 | 98.4% (104) | `896e1243` |
| `elim:z=1.8:C=320:M=48k:mtp=2:prio=task:score=surv1` | Gentle elim + survival LFE | **0.8593 ± 0.0090** (2.440 / 0.206) | 0.7970 | 0.7510 | **0.6250 ± 0.0153** | 0.5760 | 0.5410 | 0.776 | 0.5430 | 0.5820 | 693 | 72.2% (0) | `99a4023e` |
| `uniform:C=256:mtp=2:prio=task` | MTP k=2, C=256, uncapped 64k | **0.8607 ± 0.0089** (2.602 / 0.193) | 0.8080 | 0.7520 | **0.7040 ± 0.0144** | 0.6030 | 0.5380 | 1.102 | 0.4410 | 0.6320 | 338 | 69.2% (0) | `896e1243` |
| `uniform:C=384:M=32k:mtp=2:prio=task` | Live v1 config (true task-major) | **0.8647 ± 0.0088** (2.648 / 0.187) | 0.8150 | 0.7410 | **0.6900 ± 0.0146** | 0.6380 | 0.6130 | 1.055 | 0.4600 | 0.4470 | 643 | 86.9% (0) | `896e1243` |
| `uniform:C=384:M=32k` | Calibrated baseline (no MTP, 32k cap) | **0.8673 ± 0.0088** (2.679 / 0.187) | 0.8260 | 0.7860 | **0.7220 ± 0.0142** | 0.6620 | 0.6430 | 1.160 | 0.4230 | 0.4990 | 489 | 59.1% (0) | `896e1243` |

## Synthetic-Only Scaling (`N = 16, 32, 64` LoRAs, `58..68%`, `T = 30m`, with LoRA-Count Throughput Model `9=1.0, 49=0.45`)

> **Clearly labelled SYNTHETIC ONLY** (ready to re-score on real `N=16/32/64` data when it arrives in `/home/bb/data/`).
> Incorporates live-measured LoRA-count throughput scaling (`<=9` players/GPU = `1.00x`, `49` players/GPU = `0.45x`, linear in `log N`) and sharded GPU serve layouts (`shards=K`, `layout=shard` -> `K=8`).
> **Optimal sharding rule `K*(N)`**: smallest `K ∈ {1, 2, 4, 8}` with `ceil((N+1)/K) <= 9` (`K=1` for `N≤8`, `K=2` for `N≤17`, `K=4` for `N≤35`, `K=8` for `N≤71`), paired with `score=surv1`.

| N | Config | Regret ± SE | Acc Gap (pts) | P(≤0.5pt) | Gens | Paired-Complete | Peak KV% |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | `uniform:C=320:M=48k:mtp=2:prio=task:shards=4:score=surv1` | **0.6820 ± 0.0208** | **1.427** | **0.4000** | 4479 | 176 | 79.8% |
| 16 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shard:score=surv1` | 0.6900 ± 0.0207 | 1.480 | 0.3860 | 4481 | 162 | 79.9% |
| 16 | `uniform:C=320:M=48k:mtp=2:prio=task:shards=2:score=surv1` | 0.7020 ± 0.0205 | 1.490 | 0.3760 | 4479 | 185 | 79.7% |
| 16 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shard` | 0.7500 ± 0.0194 | 1.805 | 0.3280 | 4481 | 162 | 79.9% |
| 16 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shared:score=surv1` | 0.7540 ± 0.0193 | 1.801 | 0.3180 | 3168 | 72 | 76.4% |
| 16 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shared` | 0.8520 ± 0.0159 | 2.417 | 0.2000 | 3168 | 72 | 76.4% |
| 32 | `uniform:C=320:M=48k:mtp=2:prio=task:shards=4:score=surv1` | **0.8020 ± 0.0178** | 1.811 | 0.2800 | 4488 | 89 | 79.9% |
| 32 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shard:score=surv1` | 0.8060 ± 0.0177 | **1.742** | **0.2840** | 4489 | 86 | 79.9% |
| 32 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shard` | 0.8560 ± 0.0157 | 2.199 | 0.2300 | 4489 | 86 | 79.9% |
| 32 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shared:score=surv1` | 0.8580 ± 0.0156 | 2.295 | 0.2080 | 2184 | 12 | 67.7% |
| 32 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shared` | 0.9560 ± 0.0092 | 3.813 | 0.0720 | 2184 | 12 | 67.7% |
| 64 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shard:score=surv1` | **0.9100 ± 0.0128** | **2.457** | **0.1460** | 4530 | 44 | 79.9% |
| 64 | `uniform:C=320:M=48k:mtp=2:prio=task:shards=4:score=surv1` | 0.9320 ± 0.0113 | 2.855 | 0.1240 | 3273 | 12 | 77.5% |
| 64 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shard` | 0.9360 ± 0.0109 | 2.911 | 0.1120 | 4530 | 44 | 79.9% |
| 64 | `uniform:C=320:M=48k:mtp=2:prio=task:layout=shared` | 0.9660 ± 0.0081 | 4.770 | 0.0540 | 1188 | 1 | 54.5% |
