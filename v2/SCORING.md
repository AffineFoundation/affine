# SN120 training payouts

[Affine Live](https://affine.io/live#miners) · [Miner guide](https://affine.io/llms.txt) · [Live data](https://affine.io/public/telemetry/miner-series.json)

The validator uses `decaying-sum-lcb-v10` for continuous training (mechanism 0). It replays the completed results of Epoch 8 in order. This replay changes score histories without rewriting earlier settlements. The [generator](https://affine.io/generator/generator-guide.md) has its own payout rule.

## Reading the table

| Column | Meaning |
| --- | --- |
| Observed average | Average gain across all paired tasks for a hotkey, without decay. |
| Decayed gain | Sum of the hotkey’s batch gains, with older gains discounted. |
| Standard error | Sampling uncertainty of the decayed sum. |
| Deduction | 1.5 times the standard error. |
| Payout score | Decayed gain less the deduction, floored at zero. |
| Projected weight | The eligible hotkey’s share of the positive score total. |
| On-chain share | Latest finalized incentive share. It can lag the hourly weight update. |
| Projected per day | Training rewards over 24 hours if the projected weight, emission rate and allocation stay the same. The block rate comes from the last completed epoch. |
| Earned this run | Training α credited to this hotkey at completed settlements during this run. Earlier rewards remain visible even at zero current weight. |

The daily training pool equals α issued per block × miner allocation × training mechanism share × blocks per day. Each miner’s projection uses its projected weight. The next on-chain distribution can differ. Run totals use finalized miner reward events and the hotkey registered to the UID at each settlement. Both groups use current quotes to convert α to TAO and USD. A dash means data is unavailable.

The validator tracks hotkeys. A new holder of a UID does not inherit the previous holder’s score. Select a UID in the table for its current calculation.

## Calculation

Each batch compares the challenger with its starting king on the same tasks. Each paired result is +1 if only the challenger is correct, −1 if only the king is correct, and 0 otherwise. Batch gain is the mean of those differences. Its sampling variance is their sample variance divided by the number of pairs.

Let N be the latest completed score sequence number across the network. For batch i with sequence number i, the weight is 2 raised to the power −(N − i)/32. Only completed scores advance this clock. Each scored batch counts once, including ties, losses and comparisons against a superseded king. A comparison against a superseded king cannot promote a model.

For each hotkey, using gains in percentage points and variances in squared percentage points,

```text
D     = sum(weight_i × gain_i)
SE    = sqrt(sum(weight_i² × variance_i))
score = max(0, D − 1.5 × SE)
```

The validator checks registration before allocating weights. Every registered hotkey other than UID 0 with a positive score receives its score divided by the sum of eligible positive scores. No rank limit or minimum allocation applies. If the total is zero, all training weight goes to UID 0 for burn.

## Worked example

A batch worth +2.0 percentage points (pp) with SE 0.8 pp now has weight 0.5 after 32 other results. A second batch worth +0.5 pp with SE 0.3 pp just finished. Decayed gain is 1.5 pp, and combined SE is √(0.4² + 0.3²) = 0.5 pp. The payout score is 1.5 − 1.5 × 0.5 = 0.75 pp. If the other eligible hotkeys have scores totaling 2.25 pp, this hotkey receives 25% of projected training weight.
