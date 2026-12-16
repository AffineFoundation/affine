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
