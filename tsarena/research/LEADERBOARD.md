# TS-Arena Regret Research Leaderboard (Measured N=16 & N=8, Live-Calibrated)

## N = 16 MEASURED REAL DATA Summary (Plateau Reached After 3 Consecutive <0.01 Regret / <0.1pp Gap Rounds)

- **Dataset (MEASURED)**: 1,020 clean 100%-paired tasks x 16 real batches (+ `base`), merging `/home/bb/data/tsarena-gt16/gt_n16_outcomes_slim.jsonl.gz` (8 new batches + `base`) with `/home/bb/data/tsarena-g1b/g1b_outcomes_slim.jsonl.gz` (8 original G1b batches) on their exact 1,024-task intersection. Full-data best: `673-5FKPUK3M-f2e2bb80` (`65.69%`); top 6 within `0.8 pp` (`673` 65.69%, `337` 65.59%, `908` 65.29%, `769` 65.20%, `984` 65.00%, `157` 64.90%).
- **Measured Prior Refit (Replacing Synthetic `58..68%`)**:
  - Exact two-way paired ANOVA on 1,020 tasks x 16 batches: `obs_sd = 1.576 pp`, paired within-task noise `sqrt(MS_err/K) = 1.301 pp` (`sigma_e = 41.55 pp`), `F = 1.468 (p = 0.107)` -> **method-of-moments `sigma_true = 0.890 pp`, 95% CI `[0.00, 2.07] pp`** (and `0.675 pp`, 95% CI `[0.00, 2.13] pp` on G1b-8's 1,982 tasks; conservative paired-vs-base in `gain_n16.json` = `0.0 pp`).
  - **How much of the earlier synthetic N=16 table (`sigma_true = 3.1 pp`) survives?** The **policy ranking survives 100%** (sharding + `score=surv1` beats `layout=shared` + `bt` by `-0.13 to -0.15` regret and `-0.65 to -0.90 pp` gap across all `sigma_true ∈ {0.7, 0.9, 1.5, 3.1} pp`), while **absolute regret jumps from `0.55` to `0.75–0.77`** under the measured near-tie spread (`0.7–0.9 pp`).
- **Primary Objective Decision at `N >= 16`**: **`P(crown = best)` is NO LONGER a sensible primary objective** in this near-tie regime. On real N=16, `M=48k` scored *higher* `P(crown = best)` (`0.233` vs `0.188`) than uncapped `M=64k` solely because `673` is slightly shorter (`26.9k` tok) than `908`/`984` (`27.7–28.2k` tok), while `M=48k` was *worse* on Empirical Gap (`0.832` vs `0.748 pp`), `P(≤0.5pp)` (`0.625` vs `0.655`), and 5-split CV Holdout (`4.436` vs `4.325 pp`). **Use Expected Accuracy Gap (pp) and `P(crowned within 0.5 pp of best)` as the primary objectives at `N >= 16`.**
- **Winning Policy at `N = 16`, `T = 30 min` (MEASURED REAL DATA)**:
  - **`uniform:C=320:mtp=2:prio=task:shards=2:score=surv1`** (uncapped 64k, 2 GPU shards = 9+8 players/shard, MTP k=2, right-censored survival-imputed LFE; `0` preemptions at `87.6%` peak KV).
  - **Empirical (vs 1,024-task best `673`, 800 task-bootstrap replays, 95% CIs)**:
    - Expected Acc Gap: **`0.748 ± 0.072 pp`** (vs `1.257 ± 0.099 pp` unsharded `layout=shared` -> **-0.509 pp**)
    - `P(within 0.5 pp of best)`: **`0.655 ± 0.033`** (vs `0.530 ± 0.035` -> **+12.5 pp**)
    - `P(crown = 1024-task best)`: **`0.188 ± 0.027`** (vs `0.146 ± 0.024`)
  - **World-Sampling Posterior (1,020 real tasks)**: Gap **`1.203 pp`** (vs `1.962 pp`), `P(≤0.5pp) = 0.412` (vs `0.273`), Regret `0.696` (vs `0.814`). *(Note: `elim:z=1.8:min=64` achieves slightly better in-sample WS regret `0.670` / `1.154 pp`, but loses to `uniform` on 5-split CV Holdout `4.471` vs `4.325 pp`.)*
  - **5-Split CV Holdout (510 sim / 510 gt, 1,500 replays)**: **#1 across all metrics** — Gap **`4.325 pp`** (vs `4.436` for `M=48k`, `4.654` for `layout=shared`, `5.026` for `M=32k`), `P(≤0.5pp) = 0.1093`, Regret `0.9233 ± 0.0069`.

### MEASURED Real N=16 Empirical Replay Leaderboard at T = 30 min (800 replays, 95% CIs)

| Policy (`C=320:mtp=2:prio=task` unless noted) | **EMP Gap (pp ± 95%CI)** | **EMP P(≤0.5pp ± 95%CI)** | EMP P(=best) | WS Gap (pp) | WS P(≤0.5pp) | WS Regret | 5-CV Holdout Gap | Gens | PC | Peak KV% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`uniform:shards=2:score=surv1` (uncapped 64k)** | **0.748 ± 0.072** | **0.655 ± 0.033** | 0.188 ± 0.027 | 1.203 | 0.412 | 0.696 | **4.325** | 4444 | 169 | 87.6% |
| `uniform:shards=2:score=surv1b` *(base-anchored)* | 0.748 ± 0.072 | 0.652 ± 0.033 | 0.188 ± 0.027 | 1.207 | 0.411 | 0.699 | — | 4444 | 169 | 87.6% |
| `uniform:M=56k:shards=2:score=surv1` | 0.748 ± 0.072 | 0.655 ± 0.033 | 0.188 ± 0.027 | 1.203 | 0.412 | 0.696 | — | 4444 | 169 | 87.6% |
| `uniform:shards=2:score=surv_tok` | 0.756 ± 0.073 | 0.649 ± 0.033 | 0.196 ± 0.027 | 1.214 | 0.409 | 0.699 | — | 4444 | 169 | 87.6% |
| `elim:z=2.0:min=64:shards=2:score=surv1` | 0.769 ± 0.073 | 0.661 ± 0.033 | 0.186 ± 0.027 | 1.172 | 0.420 | 0.685 | — | 4306 | 260 | 78.7% |
| `uniform:shards=2:score=lfe` | 0.783 ± 0.075 | 0.647 ± 0.033 | 0.191 ± 0.027 | 1.252 | 0.405 | 0.704 | — | 4444 | 169 | 87.6% |
| `elim:z=1.8:min=64:shards=2:score=surv1` | 0.795 ± 0.074 | 0.657 ± 0.033 | 0.195 ± 0.027 | **1.154** | **0.436** | **0.670** | 4.471 | 4263 | 302 | 76.6% |
| `uniform:shards=4:score=surv1` (uncapped 64k) | 0.795 ± 0.076 | 0.644 ± 0.033 | 0.196 ± 0.027 | 1.226 | 0.414 | 0.690 | — | 4448 | 157 | 87.8% |
| `uniform:M=48k:shards=2:score=surv1` | 0.832 ± 0.074 | 0.625 ± 0.034 | 0.233 ± 0.029 | 1.276 | 0.399 | 0.700 | 4.436 | 4924 | 236 | 85.4% |
| `uniform:M=48k:shards=4:score=surv1` | 0.843 ± 0.075 | 0.614 ± 0.034 | 0.259 ± 0.030 | 1.255 | 0.407 | 0.690 | — | 4927 | 219 | 85.5% |
| `uniform:M=48k:layout=shard:score=surv1` (`shards=8`) | 0.851 ± 0.078 | 0.619 ± 0.034 | 0.261 ± 0.030 | 1.296 | 0.405 | 0.703 | — | 4927 | 190 | 85.6% |
| `uniform:M=48k:shards=2` *(BT paired-complete)* | 0.882 ± 0.077 | 0.609 ± 0.034 | 0.234 ± 0.029 | 1.422 | 0.369 | 0.724 | — | 4924 | 236 | 85.4% |
| `uniform:M=48k:layout=shared:score=surv1` | 1.001 ± 0.088 | 0.591 ± 0.034 | 0.185 ± 0.027 | 1.539 | 0.349 | 0.748 | — | 3436 | 130 | 83.0% |
| `uniform:M=40k:shards=2:score=surv1` | 1.084 ± 0.094 | 0.566 ± 0.034 | 0.258 ± 0.030 | 1.549 | 0.362 | 0.734 | — | 5249 | 259 | 80.9% |
| `uniform:M=48k:layout=shared` *(unsharded BT baseline)* | 1.257 ± 0.099 | 0.530 ± 0.035 | 0.146 ± 0.024 | 1.962 | 0.273 | 0.814 | 4.654 | 3436 | 130 | 83.0% |
| `uniform:M=32k:shards=2:score=surv1` | 1.427 ± 0.106 | 0.490 ± 0.035 | 0.159 ± 0.025 | 1.952 | 0.286 | 0.794 | 5.026 | 5739 | 287 | 73.8% |

### MEASURED Real N=16 Empirical Gap (pp) vs T (min)

| Policy (`C=320:mtp=2:prio=task`) | T=10m | T=20m | **T=30m** | T=45m | T=60m |
|---|---:|---:|---:|---:|---:|
| **`uniform:shards=2:score=surv1` (uncapped 64k)** | 1.449 | 1.208 | **0.748** | 0.735 | 0.642 |
| `elim:z=2.0:min=64:shards=2:score=surv1` | 1.449 | 1.187 | **0.769** | 0.688 | 0.584 |
| `elim:z=1.8:min=64:shards=2:score=surv1` | 1.449 | 1.190 | **0.795** | 0.665 | 0.599 |
| `uniform:M=48k:shards=2:score=surv1` | 1.449 | 1.208 | **0.832** | 0.666 | 0.622 |
| `uniform:M=48k:shards=2` *(BT)* | 1.443 | 1.312 | **0.882** | 0.695 | 0.610 |
| `uniform:M=48k:layout=shared:score=surv1` | 1.621 | 1.343 | **1.001** | 0.766 | 0.670 |
| `uniform:M=48k:layout=shared` *(BT baseline)* | 1.502 | 1.373 | **1.257** | 0.744 | 0.681 |
| `uniform:M=32k:shards=2:score=surv1` | 1.449 | 1.519 | **1.427** | 1.308 | 1.289 |

### Refit `R_mtp_64k` (`tsarena-v3`), `K*(N)` Rule, Real-Data `K=1,020` Sanity Check & Jacob's 1–2 Box Budget Table

- **MEASURED `R_mtp_64k` (`tsarena-v3` / `gt_n16_eval_util`, uncapped 64k, `C=320`, `mtp:2`, 9 players/GPU, 3.2h)**:
  - Peak KV **`0.859 / 0.869`**, **0 preemptions** (sim predicted `0.876`, `0` preempts).
  - Throughput: **`11.40k` tok/s/GPU** (0–30m), **`10.81k`** (3.2h), median knots `n=258 -> 9,738`, `n=320 -> 11,027` (`ThroughputCurve.mtp_k2_64k_measured()`).
  - Live completed gens scaled to 1x 8xB300 box (`t0 = 81.2s`): **`5,208` @ 30m**, **`11,732` @ 60m**, **`22,848` @ 120m**, **`37,960` @ 200m**.
- **Optimal sharding rule `K*(N)`**: smallest `K ∈ {1, 2, 4, 8}` per box with `ceil((N/M_boxes + 1)/K) <= 9` (keeps every GPU at `1.00x` speed with minimum rounding imbalance).
  - **1 box (8 GPUs)**: `K*(16)=2`, `K*(32)=4`, `K*(64)=8`.
  - **2 boxes (16 GPUs, each box holds `N/2` LoRAs + `base` on the same task stream; only winning LoRA synced)**: `K*(16)=1`/box, `K*(32)=2`/box, `K*(64)=4`/box.
- **Sanity Check of `K_req ~ 1,920` Against the Real 1,020-Task Crown (`673`, 65.69%)**:
  - **MEASURED real 1,020-task Bayesian bootstrap (4,000 worlds)**: `E[gap] = 1.310 pp`, `P(≤0.5pp) = 0.348`, `P(best=673) = 0.238`.
  - **MODEL-BASED Empirical Bayes posterior** (shrinking the 16 real 1,020-task accuracies with measured `noise_sd = 1.301 pp`):
    - `sigma_true = 0.0 pp`: `E[gap] = 0.000 pp`, `P(≤0.5pp) = 1.000` (trivially).
    - `sigma_true = 0.7 pp` (`B = 0.22`): **`E[gap] = 0.776 pp`**, `P(≤0.5pp) = 0.383`, `P(best=673) = 0.161`.
    - `sigma_true = 0.9 pp` (`B = 0.32`): **`E[gap] = 0.886 pp`**, `P(≤0.5pp) = 0.366`, `P(best=673) = 0.177`.
  - **MODEL-BASED unconditional prior at `K = 1,020`**: `E[gap] = 0.657 pp` (`sigma_true=0.7`) / `0.689 pp` (`0.9`).
  - **Verdict**: Even the full 1,020-task crown still carries `0.66–0.89 pp` expected gap under the measured `sigma_true = 0.7–0.9 pp` posterior, confirming `K_req ~ 1,920` (~2x as many tasks) is completely consistent with the real data.

#### Jacob's Real Budget Table: 1 vs 2 Eval Boxes (8xB300 each, best sharded policy `C=320:64k:mtp=2:prio=task:K*(N):score=surv1`)
*(MODEL-BASED paired-Gaussian with MEASURED `sigma_e = 41.55 pp` and MEASURED `gt-n16` 64k throughput `5,208 / 11,732 / 22,848 / 37,960` gens/box; `sigma_true = 0.9 pp` measured MoM, with `0.7 pp` and `1.5 pp` sensitivity below.)*

**Measured MoM prior (`sigma_true = 0.9 pp`)**:

| Boxes | N | **T = 30m** (`gap / w05 / best`) | **T = 60m** (`gap / w05 / best`) | **T = 120m** (`gap / w05 / best`) | **T = 200m** (`gap / w05 / best`) |
|---:|---:|---:|---:|---:|---:|
| **1 box** | 16 | `1.039pp / 0.322 / 0.164` *(K=284)* | `0.828pp / 0.418 / 0.224` *(K=639)* | `0.627pp / 0.521 / 0.299` *(K=1244)* | **`0.475pp / 0.612 / 0.369`** *(K=2068)* |
| **1 box** | 32 | `1.399pp / 0.188 / 0.082` *(K=146)* | `1.171pp / 0.263 / 0.119` *(K=329)* | `0.972pp / 0.335 / 0.169` *(K=641)* | `0.781pp / 0.426 / 0.225` *(K=1065)* |
| **1 box** | 64 | `1.727pp / 0.108 / 0.038` *(K=74)* | `1.542pp / 0.145 / 0.056` *(K=167)* | `1.352pp / 0.188 / 0.077` *(K=325)* | `1.165pp / 0.249 / 0.109` *(K=541)* |
| **2 boxes** | 16 | `0.878pp / 0.390 / 0.206` *(K=536)* | `0.639pp / 0.512 / 0.291` *(K=1207)* | **`0.435pp / 0.641 / 0.393`** *(K=2351)* | **`0.309pp / 0.735 / 0.470`** *(K=3905)* |
| **2 boxes** | 32 | `1.237pp / 0.236 / 0.110` *(K=284)* | `0.967pp / 0.340 / 0.163` *(K=639)* | `0.733pp / 0.450 / 0.235` *(K=1244)* | `0.556pp / 0.550 / 0.304` *(K=2068)* |
| **2 boxes** | 64 | `1.581pp / 0.135 / 0.051` *(K=146)* | `1.340pp / 0.198 / 0.082` *(K=329)* | `1.088pp / 0.277 / 0.125` *(K=641)* | `0.892pp / 0.356 / 0.169` *(K=1065)* |

**Measured low prior (`sigma_true = 0.7 pp`)**:

| Boxes | N | **T = 30m** (`gap / w05 / best`) | **T = 60m** (`gap / w05 / best`) | **T = 120m** (`gap / w05 / best`) | **T = 200m** (`gap / w05 / best`) |
|---:|---:|---:|---:|---:|---:|
| **1 box** | 16 | `0.898pp / 0.330 / 0.140` | `0.751pp / 0.406 / 0.184` | `0.610pp / 0.505 / 0.237` | **`0.482pp / 0.588 / 0.304`** |
| **1 box** | 32 | `1.155pp / 0.210 / 0.071` | `1.026pp / 0.258 / 0.093` | `0.888pp / 0.320 / 0.129` | `0.747pp / 0.401 / 0.171` |
| **1 box** | 64 | `1.405pp / 0.117 / 0.032` | `1.296pp / 0.147 / 0.044` | `1.165pp / 0.194 / 0.063` | `1.043pp / 0.239 / 0.082` |
| **2 boxes** | 16 | `0.783pp / 0.391 / 0.174` | `0.613pp / 0.497 / 0.241` | **`0.456pp / 0.608 / 0.320`** | **`0.343pp / 0.705 / 0.388`** |
| **2 boxes** | 32 | `1.061pp / 0.244 / 0.087` | `0.883pp / 0.325 / 0.125` | `0.713pp / 0.420 / 0.176` | `0.566pp / 0.519 / 0.236` |
| **2 boxes** | 64 | `1.315pp / 0.141 / 0.039` | `1.164pp / 0.194 / 0.061` | `1.001pp / 0.258 / 0.090` | `0.856pp / 0.327 / 0.120` |

**Moderate-spread sensitivity (`sigma_true = 1.5 pp`)**:

| Boxes | N | **T = 30m** (`gap / w05 / best`) | **T = 60m** (`gap / w05 / best`) | **T = 120m** (`gap / w05 / best`) | **T = 200m** (`gap / w05 / best`) |
|---:|---:|---:|---:|---:|---:|
| **1 box** | 16 | `1.284pp / 0.361 / 0.245` | `0.862pp / 0.487 / 0.348` | `0.563pp / 0.611 / 0.452` | **`0.388pp / 0.705 / 0.529`** |
| **1 box** | 32 | `1.873pp / 0.210 / 0.128` | `1.400pp / 0.306 / 0.197` | `1.007pp / 0.420 / 0.284` | `0.742pp / 0.519 / 0.361` |
| **1 box** | 64 | `2.477pp / 0.110 / 0.061` | `2.035pp / 0.169 / 0.098` | `1.584pp / 0.251 / 0.155` | `1.249pp / 0.336 / 0.213` |
| **2 boxes** | 16 | `0.962pp / 0.452 / 0.318` | `0.576pp / 0.608 / 0.445` | **`0.349pp / 0.731 / 0.551`** | **`0.224pp / 0.815 / 0.633`** |
| **2 boxes** | 32 | `1.508pp / 0.281 / 0.179` | `1.032pp / 0.410 / 0.274` | `0.673pp / 0.548 / 0.381` | **`0.455pp / 0.658 / 0.469`** |
| **2 boxes** | 64 | `2.083pp / 0.163 / 0.094` | `1.601pp / 0.249 / 0.150` | `1.143pp / 0.361 / 0.229` | `0.838pp / 0.467 / 0.310` |

---

## N = 8 MEASURED Summary (Live-v1 Calibrated, Previous Phase)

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
