# SN120 training payouts

## Live rule: repeat-pair (`repeat_pair`)

The validator uses the **repeat-pair** rule (`weights_rule: repeat_pair`, implemented in `v2/sn120_v2/sync/repeat_scoring.py`) for synchronous-round training (mechanism 0). Training receives 90% of the subnet miner allocation and the [generator](https://affine.io/generator/generator-guide.md) (mechanism 1) receives 10%.

1. **Window**: Take the last **16 completed nonempty evaluation rounds** (counting each evaluated batch once, keeping ties and losses, keyed by full hotkey identity even if its UID changes). Empty rounds do not advance the clock.
2. **Population bar**: Compute `B = max(0, median(delta))` across all valid paired deltas in the 16-round window (ordinary middle-pair average for even counts). Recompute older results in the window against the current `B` each round. Deregistered hotkeys remain in `B` so deregistration cannot lower the bar.
3. **Result strength**: For each evaluated batch with age `a` in completed nonempty rounds (`0 <= a <= 15`), paired delta `delta`, and paired standard error `se`:
   - `g = max(0, delta - B)`
   - `q = (1 - a / 16) * g^2 / (g^2 + (0.5 * se)^2)`, with `q = 0` when `g = 0`.
4. **Confirmed cross-round pairs**: For each currently registered hotkey (rechecked against on-chain registrations at weight time, excluding burn UID 0), find disjoint pairs of its submissions from **distinct rounds** where each pair earns the lower `q`, and maximize the sum across pairs. With one batch per round, sort positive `q` descending and sum the 2nd, 4th, 6th, ... values. A single round cannot earn confirmed weight alone.
5. **Normalization and fallbacks**:
   - Normalize positive confirmed scores to 100% of the training pool (`mode: confirmed`).
   - If no registered hotkey has a scoring pair, distribute proportionally to eligible evaluated batch count in the window (`mode: per_batch`).
   - If no registered hotkey has any evaluated batch in the window, keep the previous eligible distribution restricted to currently registered hotkeys and renormalized (`mode: keep_previous`).
6. **Historical replay**: Public history and per-round projections are backfilled using strict historical prefixes (no lookahead). Already settled on-chain payouts are never retroactively adjusted.
7. **Unchanged rules**: Crowning (highest paired `delta > 0` each round), admission, paired evaluation (`M = 1,200` tasks from `sync_0020`), commitment fees, emission percentages (65% burn / 10% validator / 25% miner), and the 90/10 training/generator split are unchanged.
