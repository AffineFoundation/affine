# SN120 Run 2 calibration notes: delta_target and Channel 1 commit-burn curve

Private draft on branch `draft/channel1-trust-payout`. Nothing here was submitted on chain or published.
Reproduce: `python3 v2/ops/epoch/calibration/calibrate.py`.

## Data used

- **Qwen/Qwen4-35B-A3B:** Run 2 has not opened (public `epoch-status.json`: epoch 4, state `waiting`, pre-launch), and no Qwen4 epoch eval scores exist on the box. The only Qwen4 files found are serving/smoke checks (`/workspace/aff243-qwen4`), with no miner-vs-king deltas.
- **Proxy:** the three closed SN120 Run 1 epochs (Dec 14-15, 2026; previous base model), 28/31/35 complete scored batches. Deltas are score minus king score on the 4000-task draw. Anonymised extract: `calibration/run1_epoch_deltas.json`.
- Treat every number below as a prior for Qwen4; re-run this script on the first Qwen4 epochs before locking `delta_target`.

| epoch | scored | crown delta | mean of top 3 positive | median delta | sd of deltas | positive deltas | median paired se |
|---|---|---|---|---|---|---|---|
| 1 | 28 | +0.01167 | +0.01101 | +0.00009 | 0.00599 | 14 | 0.00660 |
| 2 | 31 | +0.01080 | +0.01012 | -0.00042 | 0.00617 | 11 | 0.00658 |
| 3 | 35 | +0.00617 | +0.00560 | -0.00030 | 0.00468 | 13 | 0.00657 |

Median paired standard error is about 0.0066. That is the key fact: a single epoch's delta is noise-dominated, and even the crown deltas (+0.006 to +0.012) are only about 1-1.8 se. The W = 8 window is what separates skill from luck: the standard error of an 8-epoch sum is about sqrt(8) x 0.0066 = 0.0186, so the sum resolves differences of roughly 0.02.

Participation: 75 distinct miners were scored across the 3 epochs, 19 in more than one. Repeat miners' deltas swing sign between epochs (for example +0.0070 then -0.0072), which is consistent with noise-level per-epoch deltas.

## delta_target sensitivity (W = 8)

`T_i = clip(sum(delta_{i,t} over last 8 epochs) / (8 * delta_target), 0, 1)`. Simulated miners, 4000 trials each, T after epoch 24:

| scenario | dt=0.002 | dt=0.005 | dt=0.01 | dt=0.015 | dt=0.02 |
|---|---|---|---|---|---|
| early steep: +0.010..+0.030 every epoch | T=1.00, full@1 | T=1.00, full@3 | T=1.00, full@4 | T=1.00, full@7 | T=1.00, full@8 |
| mid/late convergence: +0.002..+0.008 every epoch | T=1.00, full@4 | T=1.00, full@8 | T=0.50, never full | T=0.33, never full | T=0.25, never full |
| noise/lucky: +0.001..+0.003 for 2 epochs, then N(-0.001, 0.003) | T=0.00, never full | T=0.00, never full | T=0.00, never full | T=0.00, never full | T=0.00, never full |
| intermittent: +0.002..+0.008 every other epoch (missed = 0) | T=1.00, full@7 | T=0.50, never full | T=0.25, never full | T=0.17, never full | T=0.12, never full |
| one-shot: one +0.010..+0.030 batch, then absent | T=0.00, never full | T=0.00, never full | T=0.00, never full | T=0.00, never full | T=0.00, never full |

Single lucky crown payout share (T after one epoch, `delta/(8*dt)`):

| lucky delta | dt=0.002 | dt=0.005 | dt=0.01 | dt=0.015 | dt=0.02 |
|---|---|---|---|---|---|
| +0.003 | 0.188 | 0.075 | 0.037 | 0.025 | 0.019 |
| +0.006 | 0.375 | 0.150 | 0.075 | 0.050 | 0.037 |
| +0.012 | 0.750 | 0.300 | 0.150 | 0.100 | 0.075 |
| +0.020 | 1.000 | 0.500 | 0.250 | 0.167 | 0.125 |

Observed Run 1 replay: each real miner's T at epoch 3 under the trust formula (missed epochs = 0):

| delta_target | miners with T > 0 | max T | median T among T > 0 | epoch-3 crown winner T |
|---|---|---|---|---|
| 0.002 | 30 | 0.730 | 0.303 | 0.386 |
| 0.005 | 30 | 0.292 | 0.121 | 0.154 |
| 0.01 | 30 | 0.146 | 0.061 | 0.077 |
| 0.015 | 30 | 0.097 | 0.040 | 0.051 |
| 0.02 | 30 | 0.073 | 0.030 | 0.039 |

### Reading

- **dt = 0.002** is too low: a single lucky +0.003 epoch already gives T = 0.19, and noise miners reach high T quickly. Mid/late improvers saturate at 1.0 almost immediately, so trust stops distinguishing consistency.
- **dt = 0.005** lets an early steep improver reach full trust in about 3 epochs and a steady mid/late improver (+0.005/epoch) in about 8. A one-shot lucky +0.012 crown gets T = 0.30, and a +0.006 crown (epoch 3's) gets 0.15. Noise miners hover near 0.
- **dt = 0.01** (current default) makes mid/late convergence (+0.002..+0.008) unable to reach high trust: a steady +0.005/epoch miner tops out near T = 0.5, and +0.003/epoch near 0.3. Long-run convergence would leave most emission burned even for the best consistent miners.
- **dt = 0.015 / 0.02** burn even more during convergence; only early steep gains earn meaningfully.
- Missed epochs count 0, so a miner submitting every other epoch earns about half the trust of a steady submitter at the same per-batch delta; that is the intended decay.

**Recommendation: `delta_target = 0.005`** (down from the 0.01 placeholder). It keeps a fresh lucky winner at roughly 0.15-0.30 of its slot for one epoch, lets consistent improvers reach T near 1 within one W = 8 window during mid/late convergence, and still rewards early steep gains quickly. Because W = 8 sums are still noisy (sum se about 0.019), do not go below 0.005. Re-check against the first 3-5 Qwen4 epochs: if Qwen4 crown deltas are much larger than Run 1's ~0.01, scale delta_target up proportionally.

## Channel 1 commit-burn curve: anti-DDoS cost

Chain rule (subtensor `pallets/commitments` + `subtensor/src/subnets/registration.rs`): a commitment pays the current `burn`; afterwards `burn = clamp(burn * increase_mult, min_burn, max_burn)`. Before pricing, `burn = clamp(burn * 2^(-elapsed/half_life), min_burn, max_burn)` using blocks since the last update. Decay is multiplicative on the whole price, so recovery to `min_burn` takes `half_life * log2(price / min_burn)` idle blocks.

Attack model: N commitments in one block (no decay between them), starting from `min_burn` (quiet network) or from the equilibrium price of 8 commitments per 1000-block epoch. Cost is in TAO. "target/epoch" is the equilibrium commitments per 1000 blocks, `ln2/ln(mult) * 1000/half_life`. Retuned half-lives keep the ~8 per epoch target.

| curve | min | mult | half_life | target/epoch | eq. price | 8 from eq | 10 from min | 10 from eq | 20 from eq | 50 from eq | 100 from eq | recovery after 100 (blocks / epochs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (Teutonic mirror) | 0.001 | 1.09 | 1000 | 8.04 | 0.0011 | 0.012 | 0.015 | 0.017 | 0.056 | 0.89 | 66.95 | 12558 / 12.6 |
| higher floor 0.01 | 0.01 | 1.09 | 1000 | 8.04 | 0.0109 | 0.120 | 0.152 | 0.166 | 0.558 | 8.88 | 319.36 | 9966 / 10.0 |
| higher floor 0.05 | 0.05 | 1.09 | 1000 | 8.04 | 0.0545 | 0.601 | 0.760 | 0.828 | 2.788 | 44.42 | 505.58 | 7644 / 7.6 |
| mult 1.15, half-life retuned | 0.001 | 1.15 | 617 | 8.04 | 0.0011 | 0.016 | 0.020 | 0.023 | 0.118 | 8.30 | 417.60 | 8199 / 8.2 |
| mult 1.20, half-life retuned | 0.001 | 1.2 | 473 | 8.04 | 0.0012 | 0.020 | 0.026 | 0.031 | 0.224 | 54.60 | 554.60 | 6286 / 6.3 |
| floor 0.01 + mult 1.15 | 0.01 | 1.15 | 617 | 8.04 | 0.0115 | 0.158 | 0.203 | 0.233 | 1.178 | 82.17 | 582.17 | 6149 / 6.1 |
| floor 0.01 + mult 1.20 | 0.01 | 1.2 | 473 | 8.04 | 0.0120 | 0.198 | 0.260 | 0.312 | 2.240 | 180.97 | 680.97 | 4714 / 4.7 |
| floor 0.05 + mult 1.20 | 0.05 | 1.2 | 473 | 8.04 | 0.0600 | 0.990 | 1.298 | 1.558 | 11.201 | 269.04 | 769.04 | 3616 / 3.6 |
| Teutonic option A: SN3-equivalent smoothness | 0.001 | 1.09 | 1000 | 8.04 | 0.0011 | 0.012 | 0.015 | 0.017 | 0.056 | 0.89 | 66.95 | 12558 / 12.6 |
| Teutonic option B: faster anti-DDoS snap (burst from min) | 0.001 | 1.19 | 500 | 7.97 | saturates at max | 0.016 | 0.025 | 0.025 | 0.165 | 31.52 | 523.11 | 6644 / 6.6 |

Baseline (0.001, 10, 1.09, 1000): a 100-commit burst from equilibrium costs about 66.95 TAO in total, and 50 commits about 0.89 TAO. The price climbs toward the 10 TAO cap, so large floods get expensive, but small floods (10-20) stay cheap because the floor is 0.001 TAO.

### Reading

- Raising `min_burn` raises the cost of every commitment linearly at low volume, including honest miners in quiet epochs. It is the most direct guard against cheap small floods.
- Raising `increase_mult` makes the price climb faster per extra commitment, which punishes bursts harder, but it also makes honest epochs with more than ~8 submissions more expensive. Retuning `half_life` proportionally keeps the ~8 per epoch target.
- Every Channel 1 commitment costs eval capacity only if it is admitted to the cohort; commitments that fail verification (missing object, hash mismatch, duplicate) still paid the burn.

### Teutonic's SN120 curve options

Teutonic suggested two curves, both with `min_burn = 1_000_000` rao (0.001 TAO) and `max_burn = 10_000_000_000` rao (10 TAO), and presigned PUT `--expires-in 3600` refreshed every 300 s:

- Option A: `half_life = 1000`, `increase_mult = 1.09` (SN3-equivalent smoothness; identical to the baseline row).
- Option B: `half_life = 500`, `increase_mult = 1.19` (faster anti-DDoS snap, said to hit `max_burn` in ~40 spam commits, with 2x faster recovery).

| curve | target/epoch | commits from min to reach max_burn | 10 from eq | 20 from eq | 50 from eq | 100 from eq | recovery after 100 (blocks / epochs) |
|---|---|---|---|---|---|---|---|
| floor 0.01 + mult 1.15 | 8.04 | 50 | 0.233 | 1.178 | 82.17 | 582.17 | 6149 / 6.1 |
| Teutonic option A: SN3-equivalent smoothness | 8.04 | 107 | 0.017 | 0.056 | 0.89 | 66.95 | 12558 / 12.6 |
| Teutonic option B: faster anti-DDoS snap | 7.97 | 53 | 0.025 | 0.165 | 31.52 | 523.11 | 6644 / 6.6 |

Check of the '~40 spam commits' claim: from `min_burn`, option B reaches `max_burn` after 53 commitments (`ln(max/min)/ln(1.19)`), option A after 107. Option B's equilibrium target is 8.0 commitments per 1000 blocks, well below the ~8 per epoch design point, so with 8 evenly spaced honest submissions per epoch the steady price drifts up toward the 10 TAO cap instead of settling near the floor as under option A. Recovery after a 100-commit burst: 6644 blocks for B versus 12558 for A.

**Recommendation:** keep `max_burn = 10 TAO`. For anti-DDoS, prefer `min_burn = 0.01 TAO`, `increase_mult = 1.15`, `half_life = 617` blocks: 10 commits from equilibrium cost about 0.233 TAO, 20 about 1.18, 50 about 82.17, 100 about 582.17, versus 0.017 / 0.06 / 0.89 / 66.95 for the baseline, while an honest 8-commit epoch costs about 0.158 TAO total. If Jacob wants to mirror Teutonic exactly for launch, the baseline is workable against large floods but cheap to spam at 10-20 commits. Of Teutonic's two options, B (`half_life = 500`, `increase_mult = 1.19`) deters bursts better than A but still starts from the 0.001 TAO floor, so 10-20 commit floods stay cheap; and its steady price is not stable at 8 commitments per epoch: evenly spaced, 8 per epoch sits just above its ~7.97 equilibrium rate, so the price drifts up to the 10 TAO cap (its burst costs above are therefore measured from min_burn). No on-chain extrinsic was submitted from this draft; this is analysis only.
