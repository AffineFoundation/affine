# TS-Arena Regret Research Leaderboard (Live-v1 Calibrated Simulator)

> **Calibration status**: Calibrated against `/home/bb/data/tsarena-v1/` (`v1-mtp2-c384-m32k`) and `/home/bb/data/tsarena-g1b/`:
> - `--validate-live` on `v1` (`C=384`, `prio=task`, `kv_blocks=9600`, `rate=11.7k tok/s/GPU`, `t0=125.6s`) reproduces: **7,527 vs 7,045 graded (+6.8%)**, **410 vs 449 paired-complete (-8.7%)**, **82.4% vs ~82% peak KV**, **0 vs 0 preemptions**.
> - All simulator runs below use `startup_s = 125s` (live vLLM boot overhead inside `--eval-time-limit-s 1800`), G1b steady-state median `R(384) = 8,973 tok/s`, MTP k=2 `R_mtp(384) = 11,700 tok/s` (`1.304x`) / `R_mtp(16) = 1.705x`, and MTP KV capacity `9,600` blocks/GPU (`0.69x` of `13,906`).
>
> **Holdout counts as the generalization check**: We report **5-split CV Holdout** (5 disjoint 50/50 task splits x 300 replays = 1,500 worlds, `SE ≈ 0.009`) alongside **In-sample** (`1,000` replays) and **Synthetic Clear (60..68%)** (`1,000` replays, zero finite-GT noise). Note: on G1b's 50/50 splits, finite 991-task GT noise (~1.4% SE) exceeds the 0.1–0.9% true gaps among the top 4 LoRAs, so even the static full-991-task sim oracle gets `0.8947` holdout regret; holdout Acc Gap and `P(<=0.5pt)` clearly expose truncation bias (`M=32k` = `2.679` pts vs `M=48k` = `2.317` pts).

Sorted by **5-split CV Holdout T=30m Regret** (and Holdout Acc Gap) — the generalization number that counts.

| Name | **Holdout T=30m ± SE (Gap / P≤0.5)** | In-Sample T=10m | T=20m | **T=30m ± SE** | T=45m | T=60m | In-Sample Gap (pts) | P(≤0.5pt) | Syn Clear T=30m | Paired-Complete | Peak KV% (Preempts) | Commit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `uniform:C=384:M=48k:mtp=2:prio=task` | **0.8380 ± 0.0095** (2.317 / 0.231) | 0.8150 | 0.7410 | **0.6480 ± 0.0151** | 0.5970 | 0.5520 | 0.766 | 0.5410 | 0.5850 | 528 | 98.4% (104) | `896e1243` |
| `uniform:C=320:M=48k:mtp=2:prio=task` | **0.8393 ± 0.0095** (2.327 / 0.233) | 0.8020 | 0.7540 | **0.6460 ± 0.0151** | 0.5900 | 0.5560 | 0.801 | 0.5360 | 0.5970 | 475 | 83.2% (0) | `896e1243` |
| `uniform:C=384` *(uncapped, no MTP)* | **0.8340 ± 0.0096** (2.490 / 0.227) | 0.8260 | 0.7860 | **0.7350 ± 0.0140** | 0.6780 | 0.5770 | 1.195 | 0.4090 | 0.7370 | 285 | 64.4% (0) | `896e1243` |
| `uniform:C=320:M=48k:mtp=2:prio=task:score=surv1` | **0.8493 ± 0.0092** (2.407 / 0.221) | 0.7970 | 0.7510 | **0.6390 ± 0.0152** | 0.5780 | 0.5510 | 0.767 | 0.5500 | 0.5660 | 475 | 83.2% (0) | `896e1243` |
| `uniform:C=384:M=48k:mtp=2:prio=task:score=surv1` | **0.8567 ± 0.0090** (2.375 / 0.212) | 0.8020 | 0.7280 | **0.6320 ± 0.0153** | 0.5930 | 0.5370 | 0.731 | 0.5590 | 0.5600 | 528 | 98.4% (104) | `896e1243` |
| `uniform:C=256:mtp=2:prio=task` | **0.8607 ± 0.0089** (2.602 / 0.193) | 0.8080 | 0.7520 | **0.7040 ± 0.0144** | 0.6030 | 0.5380 | 1.102 | 0.4410 | 0.6320 | 338 | 69.2% (0) | `896e1243` |
| `uniform:C=384:M=32k:mtp=2:prio=task` *(v1 task-major)* | **0.8647 ± 0.0088** (2.648 / 0.187) | 0.8150 | 0.7410 | **0.6900 ± 0.0146** | 0.6380 | 0.6130 | 1.055 | 0.4600 | 0.4470 | 643 | 86.9% (0) | `896e1243` |
| `uniform:C=384:M=32k` *(calibrated baseline)* | **0.8673 ± 0.0088** (2.679 / 0.187) | 0.8260 | 0.7860 | **0.7220 ± 0.0142** | 0.6620 | 0.6430 | 1.160 | 0.4230 | 0.4990 | 489 | 59.1% (0) | `896e1243` |
