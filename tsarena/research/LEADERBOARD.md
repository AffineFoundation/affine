# TS-Arena Regret Research Leaderboard

> Primary metric: **Regret at T = 30 min** (`P(crown != best_w)`, world-sampling CRN, `N = 8` LoRAs + `base`, 1982 clean paired G1b tasks, `replays = 1000`, `seed = 0`).
> Secondary metrics at T = 30 min: **Acc Gap (pts)** (`100 * E[best_acc - crowned_acc]`) and **P(<=0.5pt)**.
> Reference pre-Fix-3 baseline (`regret1.md`): `uniform:C=384:M=32k` = `0.6960 ± 0.0145` (full-data static crown = `0.6890`).
> Post-Fix-3 clean baseline: `uniform:C=384:M=32k` = `0.6790 ± 0.0148` (full-data static crown = `0.6570 ± 0.0150`).

Sorted by **T=30m Regret** (ascending, in-sample). Holdout (`gt_holdout=0.50`, 991 sim / 991 gt) reported alongside.

| Name | Description | T=10m | T=20m | **T=30m (±SE)** | T=45m | T=60m | Acc Gap (pts) | P(<=0.5pt) | Holdout T=30m (Gap) | Commit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `uniform:C=384:M=32k` | Baseline uniform, C=384, 32k cap, BT paired-complete | 0.7980 | 0.7430 | **0.6790 ± 0.0148** | 0.6570 | 0.6300 | 1.060 | 0.4650 | 0.8890 (2.652) | `a1a44097` |
| `uniform:C=128` | Baseline uniform, C=128, uncapped, BT paired-complete | 0.8180 | 0.7850 | **0.7030 ± 0.0144** | 0.6460 | 0.6170 | 1.067 | 0.4410 | 0.8710 (2.326) | `a1a44097` |
| `lucb:C=256:M=32k` | Baseline LUCB, C=256, 32k cap | 0.8260 | 0.7780 | **0.7080 ± 0.0144** | 0.6870 | 0.6590 | 1.161 | 0.4310 | 0.9000 (2.640) | `a1a44097` |
| `uniform:C=256:M=32k` | Baseline uniform, C=256, 32k cap | 0.8280 | 0.7780 | **0.7110 ± 0.0143** | 0.6860 | 0.6600 | 1.161 | 0.4290 | 0.8970 (2.636) | `a1a44097` |
| `uniform:C=512` | Baseline uniform, C=512, uncapped | 0.8180 | 0.7780 | **0.7210 ± 0.0142** | 0.6800 | 0.5640 | 1.145 | 0.4240 | 0.8830 (2.411) | `a1a44097` |
| `uniform:C=384` | Baseline uniform, C=384, uncapped | 0.7980 | 0.7430 | **0.7230 ± 0.0142** | 0.6010 | 0.5490 | 1.157 | 0.4170 | 0.8740 (2.384) | `a1a44097` |
| `uniform:C=256` | Baseline uniform, C=256, uncapped | 0.8280 | 0.7780 | **0.7470 ± 0.0137** | 0.6300 | 0.5850 | 1.301 | 0.3840 | 0.8790 (2.435) | `a1a44097` |
| `sh:eta=2:C=256` | Baseline successive halving eta=2, C=256 | 0.8140 | 0.7800 | **0.7600 ± 0.0135** | 0.7280 | 0.7190 | 1.269 | 0.3810 | 0.8910 (2.626) | `a1a44097` |
