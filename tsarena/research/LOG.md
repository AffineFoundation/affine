# TS-Arena Regret Research Log

Goal: minimize regret = `P(crown != true best batch)` at fixed eval-only time budget `T = 30 min` on 1x 8xB300 node (`N = 8` LoRAs + `base`).
Secondary metrics: Expected Accuracy Gap (points = `100 * (best_acc - crowned_acc)`), `P(crowned within 0.5 pts of best)`.
Dataset: `/home/bb/data/tsarena-g1b/` (2048 tasks x 9 players; 1982 clean paired tasks after dropping 66 tasks with any `correct=None` error/timeout).

## 2026-12-16 — Setup & Three Required Fixes
- Branched `bb/tsarena-research` off `bb/tsarena-adaptive` (`c525e36a`), cherry-picked `cecd2f9e` (`spec_bench.py` + `--spec-config` passthrough) as `445e9d82`.
- **Fix 1** (`ad9dbfb6`): `tsarena/tsarena/pod/spec_bench.py` now calls `grader.grade_many([(task, text, False), ...])` via `grade_replies()` and maps `g.code == "E"` to `None` else `bool(g.reward)`. Added unit test in `tsarena/tests/test_spec.py`.
- **Fix 2** (`3cedda41`): Fixed `_KVGPUServer` peak KV tracking bug in `tsarena/tsarena/regret.py`. Root cause: `safe_blocks_per_seq = (free_b / n_running) * 0.85` had no upper cap, so at `C=128` `kv_step` was ~95.7k tokens and `_sync_kv_and_preempt()` never fired during a 30-min episode, leaving `peak_kv` stuck at prompt-only `1.8%`. Fixed by capping sync interval at `2.0` blocks/seq and calling `s.sync_kv(mark_t)` at snapshots. Added regression test in `tsarena/tests/test_regret.py` and `.jsonl.gz` support. `uniform:C=128` peak KV now reads `24.9%` (vs `46.1%` at C=256, `67.7%` at C=384, `81.8%` at C=512).
- **Fix 3** (`4651a2b9`): Added explicit `none_policy` (`drop_task` default vs `wrong`) to `OutcomePool.from_rows`, enforced non-`None` in `_PairedStatsMixin._paired_complete_keys`, added `--none-policy` CLI flag, and added `grade_jobs_with_timeout_retry` in `tsarena/tsarena/pod/run_pod.py` to retry grader timeouts once before recording an error. Added unit tests in `tsarena/tests/test_regret.py`.
- **Secondary metrics** (`a1a44097`): Stored `player_acc` on `SampledWorld` and added `expected_acc_gap_pts` and `p_within_05_pts` to `regret.py` outputs and markdown tables.

## 2026-12-16 — G1b EDA & Round 0 Re-Baseline (`replays=1000`, `gt_holdout=0.5`)
- **EDA findings on 1982 clean paired tasks**:
  - Batch accuracies: `681` (65.99%), `157` (65.89%), `337` (65.54%), `914` (65.09%), `140` (64.33%), `197` (64.13%), `475` (63.37%), `586` (63.02%); `base` (64.03%).
  - Solve count distribution: 3.6% all-0 (`0/8`), 19.0% all-1 (`8/8`), 77.4% split (`1..7/8`). All-1 tasks average 19.2k tokens; 1/8-solve tasks average 35.7k tokens.
  - Accuracy vs output_tokens: flat ~68–73% from 0 to 49k tokens, then plunges to **37.3%** in `(49k, 65.5k]` (16.6% of gens, 42.1% capped). Overall `corr(toks, correct) = -0.2133`; within-task on split tasks `-0.2062`.
  - Truncation bias of `M=32k`: at 32k cap, `586` (worst batch at 64k, 63.0%) jumps to 4th place (46.1%), beating `914`, `140`, `197`. This explains why `M=32k` wins at `T=30m` (more paired-complete tasks: 579 vs 350) but loses badly at `T=45m` (`0.657` vs `0.601`), `T=60m` (`0.630` vs `0.549`), and on holdout (`0.889` vs `0.874`).
  - **Key bottleneck discovered**: `uniform:C=384` completes `4483` gens by `T=30m` (~498 tasks/player) but only `350.1` are paired-complete — **~30% of completed generations are discarded** because 341 tasks are smeared in-flight simultaneously and per-seq decode rate is only 25.5 tok/s (`v_work = 45.9k` in 30m, so long answers never finish!).
- **Round 0 Baseline (re-run with Fixes 2+3, 1000 replays, seed=0)**:
  - Best baseline at `T=30m` (in-sample): `uniform:C=384:M=32k` -> **`0.6790 ± 0.0148`**, Acc Gap `1.060` pts, `P(<=0.5pt) = 0.4650` (holdout: `0.8890`, gap `2.652` pts).
  - Uncapped `uniform:C=384` -> `0.7230 ± 0.0142` at T=30m, `0.6010` at T=45m, `0.5490` at T=60m (holdout T=30m: `0.8740`, gap `2.384` pts).
  - `uniform:C=128` -> `0.7030 ± 0.0144` at T=30m, Peak KV `24.9%` (holdout T=30m: `0.8710`, gap `2.326` pts).
- **Next hypotheses (Round 1)**:
  1. **MTP k=2 throughput curve `R_mtp(n)`**: fit log-linear speedup from `spec_bench.md` (`1.705x` at C=16, `1.231x` at C=256, `1.162x` at C=384) over G1b `R(n)`.
  2. **Drain + Wave/Token-cap tuning**: test `M=40k, 44k, 48k` (where accuracy hasn't plunged yet, eliminating the 37%-accurate 50k–65k tail!) and `drain:X` (so in-flight tasks finish and aren't discarded!) with and without MTP k=2.
  3. **Use ALL completed generations (zero-waste scoring)**: compare `bt` vs `mean` vs **task-fixed-effects (LFE / Rasch IRT)** vs **right-censored survival imputation** (using in-flight token progress `L` to impute `E[correct | tokens > L]` so those 30% half-finished tasks contribute unbiased signal instead of being thrown away!).

## 2026-12-16 — Live v1 Calibration & Root-Cause Diagnosis (`d9656fd2`, `896e1243`)
- Inspected `/home/bb/data/tsarena-v1/` (`v1-mtp2-c384-m32k`: 7,036 graded, 6,144 censored, 449 paired-complete, KV ~0.82 mean / 0.88 max, 0 preemptions, ~11.7k tok/s/GPU).
- **Found 4 exact causes of the earlier 28–60% sim optimism**:
  1. **`ThroughputCurve.from_eval_util` max-of-bins bug**: when all quantile bins sat at `n=384`, it took `max` across bins (`14,735 tok/s` on v1, `9,778` on G1b) instead of pooling raw samples and taking median (`12,505` on v1, `8,973` on G1b). Fixed in `d9656fd2`.
  2. **Live `run_pod.py` player-major initial burst (HUGE live finding!)**: in BOTH `v1` and `g1b`, `dispatcher.add_player(p)` with `eval-inflight-mult=2.0` (`6,144` slots across 8 GPUs) dumped ALL 2,048 tasks of `base`, `337`, and `914` (`3 * 2048 = 6,144` requests) between `t=125.6s..146.3s` BEFORE the other 6 LoRAs got a single request submitted! Result: `base/337/914` finished `1,023–1,223` tasks each while the other 6 LoRAs only finished `~610` tasks each, costing **~30% of paired-complete tasks** (`449` actual vs `~640` under true task-major!).
  3. **Server boot overhead (`startup_s = 125s`)**: `timings.json` shows vLLM servers took 92–113s to start (`t_submit min = 125.6s` in v1, `129.3s` in G1b) inside `--eval-time-limit-s 1800`.
  4. **MTP k=2 KV block reduction**: live v1 hit `KV = 0.82` mean / `0.88` max at `C=384, M=32k` vs `0.60` predicted at `13,906` blocks -> MTP head + draft buffers reduce available KV blocks by `~31%` (`13,906 -> 9,600` blocks/GPU).
- **Calibrated `--validate-live` result on `v1`** (`896e1243`):
  - `T = 30.55m` (end of v1 run): **7,527 vs 7,045 graded (+6.8%)**, **410 vs 449 paired-complete (-8.7%)**, **82.4% vs ~82% peak KV**, **0 vs 0 preemptions** — all within ±10%!
- **Holdout analysis (why single-split `seed=0` looked flat at 0.87–0.90)**:
  - On 5 random 50/50 splits of G1b (991 sim vs 991 gt tasks), paired SE on 991 tasks (~1.4%) exceeds the 0.1–0.9% true gaps among the top 4 LoRAs, so even the static full-991-task sim oracle gets `0.8947` mean holdout regret (`0.942` on `seed=0`).
  - Switching to **5-split CV Holdout** (1,500 replays, `SE ≈ 0.009`) + **Synthetic Clear (60..68%)** cleanly separates real wins from noise:
    - `M=48k` beats `M=32k` on **BOTH** 5-split CV Holdout (`0.8380` vs `0.8647`, Holdout Gap `2.317` vs `2.648` pts, **-0.33 pts**) AND In-sample (`0.6460` vs `0.6900`, Gap `0.766` vs `1.055` pts) because `M=32k` has real truncation bias on LoRAs with differing verbosity.
    - `C=320:M=48k:mtp=2:prio=task` achieves **0 preemptions** (`83.2%` peak KV) with virtually identical holdout (`0.8393`, Gap `2.327`) and in-sample (`0.6460`) as `C=384` (which suffers 104–160 preemptions at `98.4%` KV).
    - `score=surv1` (right-censored survival-imputed weighted LFE) beats `bt` on **both** G1b in-sample (`0.6320` vs `0.6480`) and Synthetic Clear (`0.5600` vs `0.5850`), though on noisy 5-split G1b holdout it tracks closer to the `0.8947` static sim ceiling (`0.8493` vs `0.8393`).
- **Next hypotheses (Round 2 on calibrated sim)**:
  1. Test **Drain + MTP k=2** (`drain=4/6/8` on `C=320:M=48k:mtp=2:prio=task`) — does draining in the last 5–8 min finish all in-flight tasks without hurting holdout?
  2. Test **Gentle Confidence-Based Elimination** (`elim`: eliminate only players trailing leader by `> z` SE after `min_pc` paired tasks, cancelling their in-flight stragglers) vs `two-stage` on calibrated sim (both G1b CV holdout and Synthetic Clear!).
  3. Test **S > 1 (model-based IRT)** and **Adaptive Task Dropping** (skip remaining players on all-0/all-1 tasks? Wait: we only have 8 batches, if first 4 players all solve or all fail, how informative is the task? Let's test!).

## 2026-12-16 — Rounds 2–4 (Calibrated) & Plateau Reached (`99a4023e`)
- **Round 2 (Plateau Check 1)**: Implemented `ElimPolicy` (`elim:z=1.5/1.8/2.0`, McNemar z-elimination on paired-complete tasks with in-flight cancellation), `nobase=1` contract ablation, and `M=44k/56k`, `C=288/352` sweep on `C=320:M=48k:mtp=2:prio=task`.
  - `elim:z=2.0` boosted paired-complete on survivors (`475 -> 634`) and dropped peak KV (`83.2% -> 74.2%`), improving G1b in-sample (`0.646 -> 0.630`, `elim:z=1.8:surv1` `0.625`), but did **not** beat `uniform:C=320:M=48k:mtp=2:prio=task` on 5-split CV Holdout (`0.8413` vs `0.8393`) or Synthetic Clear (`0.6060` vs `0.5970`).
  - `nobase=1` gave only `+12%` paired-complete (`475 -> 534`) and `< 0.5 SE` change on both holdout (`0.8420` vs `0.8393`) and in-sample (`0.6490` vs `0.6460`), confirming keeping `base` in the arena contract is nearly free.
  - `M=44k/48k/56k` and `C=288/320/352` confirmed a broad, clean optimum at `M=48k, C=320` (`0` preemptions, `83.2%` KV; `M=56k` degraded sharply to `0.704` in-sample / `0.855` holdout).
- **Round 3 (Plateau Check 2)**: Tested `drain=5/8`, model-based 1PL IRT `S=1/2/4`, and synthetic scaling `N=16, 32`.
  - `drain=8` gained only +13 paired-complete (`475 -> 488`), `-0.006` in-sample (`<0.4 SE`), `+0.005` holdout (`0.8440` vs `0.8393`).
  - **Model-based IRT `S=1/2/4`**: `S=1` strictly dominated `S=2` and `S=4` in both tight (`0.720` vs `0.722/0.748`) and clearer (`0.628` vs `0.648/0.706`) regimes because repeating tasks increases `Var_task / K` at fixed budget.
  - **Synthetic `N=16, 32`**: `score=surv1` beat `bt` by `-0.036` (`N=16`) and `-0.034` (`N=32`, Acc Gap `-0.416` pts) because strict paired-complete collapses as `N` grows (`93` tasks at `N=32`).
- **Round 4 (Plateau Check 3)**: Tested `mean`, Bayes-optimal Dirichlet `pbest`, Fisher `info_w`, and difficulty `hard_w` on paired-complete tasks.
  - All within `< 0.5 SE` of `bt` (`0.8393`) on 5-split CV Holdout (`mean` `0.8407`, `pbest` `0.8413`, `info_w` `0.8480`, `hard_w` `0.8527`).
- **Plateau Rule Triggered**: 3 consecutive rounds of new levers each improved T=30 regret by `< 1 SE` (`< 0.01`). Final summary written to `tsarena/research/LEADERBOARD.md`.

## 2026-12-17 — N>=16 Preparation: LoRA-Count Throughput Model & Sharded GPU Layout (`583049d0`)
- Added `lora_throughput_factor(n_loras)` and `ThroughputCurve.with_lora_count(n_loras)` calibrated to live 8xB300 MTP k=2 (`C=320`) measurements: `<=9` LoRAs/GPU = `1.00x` (10.8–13.4k tok/s/GPU), `49` LoRAs/GPU = `0.45x` (5.5k tok/s/GPU), linear in `log(n_loras)` between 9 and 49 (floored at `0.25x`).
- Added sharded GPU serve layout (`shards=K` / `layout=shard` -> `K=8`, `layout=shared` -> `K=1`) to `AlgoConfig` and `simulate_trajectory` with per-shard backlogs and elimination purging. Added unit tests in `tsarena/tests/test_regret.py`.
- Re-scored **Synthetic ONLY** `N = 16, 32, 64` (`58..68%`, `T=30m`):
  - **N=16**: `layout=shared` (`0.8520`, gap `2.417`, `72` pc) -> **`shards=4:score=surv1` (`0.6820`, gap `1.427`, `176` pc)** (**-0.1700 regret, -0.99 pts gap**).
  - **N=32**: `layout=shared` (`0.9560`, gap `3.813`, `12` pc) -> **`shards=4:score=surv1` (`0.8020`, gap `1.811`, `89` pc)** / `layout=shard:score=surv1` (`0.8060`, gap `1.742`) (**-0.1540 regret, -2.07 pts gap**).
  - **N=64**: `layout=shared` (`0.9660`, gap `4.770`, `1` pc) -> **`layout=shard:score=surv1` (`0.9100`, gap `2.457`, `44` pc, `3.8x` gens)** (**-0.0560 regret, -2.31 pts gap**).
- Ready to refit `lora_throughput_factor` and re-run on real `N=16` (~02:00Z) and `N=32/64` (~05:15Z) data once it lands in `/home/bb/data/`.

## 2026-12-17 — Real N=16 Ground Truth Analysis, Prior Refit, Empirical Replay & Plateau (`eval_n16.py`)
- **Live v2 check confirmed** (`/home/bb/data/tsarena-v2/`): 2-GPU live run of `C=320, M=48k, mtp=2, inflight=1.1, priority=task` with fixed task-major dispatcher hit `11.77k tok/s/GPU`, `0.827` peak KV, `0` preemptions, and completely balanced `156–167` graded/player (confirming our simulator calibration!).
- **Real N=16 dataset** (`/home/bb/data/tsarena-gt16/` + `/home/bb/data/tsarena-g1b/`): all 1,024 tasks in `gt_n16_outcomes_slim.jsonl.gz` are a subset of G1b's 2,048 tasks -> **1,020 clean 100%-paired tasks x 16 batches (+ base)**. Full-data crown: `673` (`65.69%`), top 6 within `0.8 pp`.
- **Measured Prior Refit**:
  - Exact paired two-way ANOVA on 1,020 tasks x 16 batches: `obs_sd = 1.576 pp`, paired noise `sqrt(MS_err/K) = 1.301 pp` (`sigma_e = 41.55 pp`), `F = 1.468 (p = 0.107)` -> **`sigma_true = 0.890 pp`, 95% CI `[0.00, 2.07] pp`** (G1b-8 on 1,982 tasks: `sigma_true = 0.675 pp`, 95% CI `[0.00, 2.13] pp`; conservative paired-vs-base in `gain_n16.json`: `0.0 pp`).
  - Prior sensitivity (`sigma_true ∈ {0.7, 0.9, 1.5, 3.1} pp`): **100% of the policy ranking from the earlier synthetic N=16 table survives**, while absolute regret rises from `0.55` to `0.75–0.77` under the measured near-tie spread.
- **Empirical Replay Iterations on REAL N=16 (800 task-bootstrap replays + 5-split CV Holdout)**:
  - **Round 1** (layout & scoring at `M=48k`): `shards=2:score=surv1` (`EMP gap 0.832 pp`, `w05 0.625`, `WS gap 1.276 pp`) beat `shards=4` (`0.843`), `shards=8` (`0.851`), and `layout=shared` (`1.257 pp`, `w05 0.530`). Empirically validated `K*(16) = 2` (9+8 players/shard avoids 3-vs-2 straggler imbalance).
  - **Round 2** (token caps `32k/40k/48k/64k`, `lfe`, `surv_tok`, `nobase=1`, `elim:z=1.8`): **MAJOR FINDING — uncapped `M=64k` (`uniform:C=320:mtp=2:prio=task:shards=2:score=surv1`) beat `M=48k` (`0.748` vs `0.832 pp`), `M=40k` (`1.084 pp`), and `M=32k` (`1.427 pp`)** because `score=surv1` removes the paired-complete penalty of uncapped long answers while eliminating all truncation bias against verbose strong batches (`908`, `984`, `769`), staying at `87.6%` peak KV with `0` preemptions. On 5-split CV Holdout (1,500 replays), uncapped `shards=2:score=surv1` was **#1 across all metrics** (`4.325 pp` vs `4.436` for `M=48k`, `4.471` for `elim:z=1.8`, `4.654` for `layout=shared`, `5.026` for `M=32k`).
  - **Round 3 (Plateau Check 1)**: `C=256`, `shards=4` uncapped, `elim:z=2.0`, `elim:z=1.5` -> no improvement over `0.748 pp` EMP / `0.670` WS (`elim:z=2.0` got `0.769 pp` EMP, `0.661` w05).
  - **Round 4 (Plateau Check 2)**: `M=56k` (`0.748 pp`, identical), `drain=5` (`0.790 pp`), `elim:min=96` (`0.811 pp`), `elim:C=352` (`0.843 pp`) -> no improvement.
  - **Round 5 (Plateau Check 3)**: implemented base-anchored `score=surv1b` (`0.748 pp` EMP, `0.670` WS with `elim`) and `score=surv` (`0.769 pp`) -> `<0.01` regret and `<0.1 pp` gap improvement. **Plateau reached.**
- **Objective Decision**: `P(crown = best)` rewarded `M=48k`'s verbosity bias (`0.233` vs `0.188`) even though `M=48k` had worse Acc Gap, worse `P(≤0.5pp)`, and worse CV Holdout. At `N >= 16`, **Expected Acc Gap (pp) and `P(≤0.5pp)`** must replace `P(crown = best)` as primary objectives.
- **Cost Model**: under measured `sigma_true = 0.7–0.9 pp` and `sigma_e = 41.55 pp`, hitting `E[gap] <= 0.50 pp` at `T = 30m` requires **~8 nodes (`N=16`)**, **~19–21 nodes (`N=32`)**, **~47–51 nodes (`N=64`)** (or `3.7h / 9–10h / 22–24h` on 1 node).
- Standing by for `/home/bb/data/tsarena-gt64` (N=64 real ground truth).

## 2026-12-17 — Closed Live Request #2 (`tsarena-v3`), Refit `R_mtp_64k`, & Jacob's 1–2 Box Budget Table
- **Live check #2 answered by `gt-n16` (`/home/bb/data/tsarena-v3/`)**: uncapped `65536` + `C=320` + `inflight 1.1x` + `mtp:2` + `priority=task` (9 players/GPU, 3.2h) measured **peak KV `0.859 / 0.869`** (sim predicted `0.876`), **0 preemptions**, **`11.40k` tok/s/GPU** (0–30m) / **`10.81k`** (3.2h), and `5,208 / 11,732 / 22,848 / 37,960` completed gens per 8xB300 box at `T = 30 / 60 / 120 / 200` min (`t0 = 81.2s`). Added `ThroughputCurve.mtp_k2_64k_measured()` (`n=258 -> 9,738`, `n=320 -> 11,027`).
- **Real `K = 1,020`-task crown (`673`) sanity check**: under Empirical Bayes posterior with measured `noise_sd = 1.301 pp`, `673` itself still has `E[gap] = 0.776 pp` (`sigma_true=0.7`) / `0.886 pp` (`sigma_true=0.9`), and `1.310 pp` under Bayesian bootstrap (`0.000 pp` trivially if `sigma_true=0.0`). Confirms `K_req ~ 1,920` for `E[gap] <= 0.50 pp` is consistent with the real data.
- **Jacob's 1–2 eval-box budget (`T = 30, 60, 120, 200` min, `N = 16, 32, 64`)**: with 2 boxes (`N/2` LoRAs + `base` per box, optimal `K*(N)` keeping `<=9` players/GPU), **`N=16` hits `E[gap] <= 0.50 pp` at `T=120m` (`0.435–0.456 pp`)** (and on 1 box at `T=200m`, `0.475–0.482 pp`); **`N=32` on 2 boxes reaches `0.556–0.566 pp` at `T=200m`** (`0.455 pp` if `sigma_true=1.5 pp`); **`N=64` on 2 boxes reaches `0.856–0.892 pp` at `T=200m`**.
- Standing by for `/home/bb/data/tsarena-gt64`.

## 2026-12-17 — Real `N=64` & `N=32` Ground Truth (`tsarena-gt64`): Prior Refit, Policy Search to Plateau & 1–2 Box Tables (`eval_gt64.py`)
- **Telemetry re-check (`gt_n64_eval_util_slim.jsonl.gz`, 6 single-GPU shards `g2..g7`, 58.8k saturated samples)**: median `10,862 tok/s/GPU` (mean `10,914`, peak KV `0.901–0.968`, 0–30m `11.15–11.21k` on 5/6 shards). Pooled with `gt-n16` (`11,027`), updated `ThroughputCurve.mtp_k2_64k_measured()` (`n=320 -> 10,890`). 8-GPU box-equivalent completed gens: `23,100` @ 120m, `37,770` @ 200m.
- **Prior refit (MEASURED paired ANOVA on 1,019–1,021 clean shared tasks)**:
  - `N=16`: `sigma_true = 0.889 pp`, 95% CI `[0.000, 2.066] pp` (`sigma_e = 41.52 pp`).
  - `N=32`: `sigma_true = 0.955 pp`, 95% CI `[0.000, 1.706] pp` (`p=0.028`, `sigma_e = 41.40 pp`).
  - `N=64`: `sigma_true = 0.377 pp`, 95% CI `[0.000, 0.998] pp` (`p=0.303`, `sigma_e = 41.33 pp`).
  - With 4x more batches, the upper 95% CI halved (`2.07 -> 1.00 pp`) and MoM dropped (`0.89 -> 0.38 pp`); zero shard drift across `g2..g7`.
- **Policy search to plateau on REAL `N=32` (4 rounds) and REAL `N=64` (4 rounds)**:
  - **N=32** (`T=30m`, 1 box): sharding (`shards=4`) + `score=surv1` + `M=48k` cut EMP gap from `1.826` (`layout=shared` BT) to `1.223 pp` (`elim:z=2.0` reached `1.187 pp`, `shards=8` `1.165 pp`, plateaued `<0.04 pp` across Rounds 2–4).
  - **N=64** (`T=30m`, 1 box): sharding (`layout=shard`, `shards=8`) + `score=surv1` + `M=48k` cut EMP gap from `2.214` (`layout=shared` BT) to **`1.755 ± 0.096 pp`** (`w05 0.118 -> 0.203`, `3.3x` gens, `5.3x` pc; plateaued `<0.04 pp` across Rounds 2–4).
- **1-Box & 2-Box `T=120m / 200m` evaluation** (both MEASURED empirical replay and MODEL-BASED with new `sigma_true = 0.38 pp` prior):
  - Under `sigma_true = 0.38 pp`: 1-box `N=16` hits `0.464 pp` @ 120m; 2-box `N=32` hits `0.485 pp` @ 200m; 2-box `N=64` reaches `0.637 pp` @ 200m.
  - On MEASURED empirical replay (unbiased uncapped 64k): 2-box `N=16` hits `0.466 pp` @ 120m (`w05=0.708`), 2-box `N=32` reaches `0.615 pp` @ 200m (`0.385 pp` with `M=48k`), 2-box `N=64` reaches `0.877 pp` @ 200m (`0.770 pp` with `M=48k`).


