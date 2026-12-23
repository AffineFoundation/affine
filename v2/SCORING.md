# Continuous miner scoring on SN120

[Affine Live](https://affine.io/live) · [Miner guide](https://affine.io/llms.txt) · [Estimator](sn120_v2/continuous_scoring.py) · [Tests](tests/test_continuous_scoring.py)

## How to read your score

The three miner charts open on the last hour and show the three highest current estimated gains. Select any UID to filter all three, or choose **All miners** for the full field. The time menu also offers six hours or full history. Incentive shares show the full history of recorded weights separately.

The symmetric log view uses asinh(value / 0.01) for gains and payouts in percentage points. This expands small differences near zero and keeps negative gains visible. Uncertainty stays linear. The scale changes only the display. Identical scores overlap, including payouts tied at zero.

The validator keeps history by hotkey. An estimate can change even when you have no new result, because the validator refits the network average and spread after every completed batch.

| Chart | Meaning |
| --- | --- |
| Estimated gain | Expected improvement over the king, in percentage points. Negative values are possible. |
| Uncertainty | Posterior standard deviation including uncertainty in the network mean and spread. Within-miner batch variance is held at its fitted value. |
| Payout score | Estimated gain floored at zero. No additional uncertainty deduction applies. |

Hover for the raw average across paired tasks, the number of pairs and the batch count. The charts replay this estimator in completion order. The incentive shares chart records historical weights, which can differ from the replay. Past settlements stay unchanged.

## Which results count

1. A worker compares the challenger and its starting king on the same tasks. Each pair contributes +1 when only the challenger is correct, −1 when only the king is correct, and 0 otherwise.
2. Every valid scored batch counts once, including ties, losses and comparisons that finish after another batch changes the king. Only a strict win against the still-current king can promote a model.
3. A hotkey stays active through 63 consecutive scores from other hotkeys. The 64th expires its record. A new score before expiry keeps its history and resets the counter. After expiry the next score starts a new record. Queued work, failures, duplicate retries and downtime do not advance the counter.
4. At the scheduled weight update, the highest positive payout score gets the training miner weight. Ties favor more active paired tasks, then the earlier last score. If no score is positive, the weight goes to burn. Actual rewards depend on the on-chain allocation.

## Calculation

The [implementation](sn120_v2/continuous_scoring.py) accepts fractions and squared fractions. Multiply gains and standard deviations by 100 for display in percentage points.

- For each batch of N pairs, compute the mean signed gain and the sample variance of the differences divided by N. Floor this variance of the mean at 1/N² to avoid treating a constant sample as infinitely precise.
- Fit shared batch-to-batch variance within hotkeys by restricted maximum likelihood (REML). With no repeats this component is zero. Combine each hotkey’s batch gains using inverse variance weights that include this component. Call the resulting gain **g** and the reciprocal sum of weights **v**.
- Average over plausible values of the between-hotkey standard deviation **s**. The model uses a half-normal prior with a scale of 2 percentage points (0.02 in gain units) and a flat prior for the common mean.

For each candidate spread, let **B = s²**, **m** be the network mean weighted by 1/(B + v), and **V** be the reciprocal sum of those weights. The conditional moments for each miner are

```text
share                = B / (B + v)
conditional gain     = m + share × (g − m)
conditional variance = share × v + (1 − share)² × V
```

The validator integrates over the common mean analytically and over spread by numerical quadrature. Each spread is weighted by its prior and marginal likelihood. The estimate is the posterior average of conditional gains. Uncertainty is the square root of the average conditional variance plus the variance of conditional gains, with both terms inside the square root.

**Payout score = max(0, estimated gain).** Apply the floor after averaging. A single active hotkey uses its own gain and sampling variance. All scores can still be zero when every estimated gain is nonpositive.

The prior scale is a policy choice. On the first 85 scored batches of the continuous run, scales of 1, 2 and 5 percentage points yielded zero, one and two positive estimates respectively. These results illustrate sensitivity on one snapshot. A positive estimate alone does not establish statistical significance.

## Verify locally

From the repository root, run the deterministic estimator tests with Python 3.

```sh
PYTHONPATH=v2 python3 v2/tests/test_continuous_scoring.py
```

The [live score feed](https://affine.io/public/telemetry/miner-series.json) identifies this model as `bayesian-spread-v2`. Each miner’s `points` rows contain Unix time, payout score, estimated gain, posterior standard deviation and batch count. The matching `evidence` rows contain paired task count and raw gain. All displayed gains and standard deviations in the feed use percentage points.
