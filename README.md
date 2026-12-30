> **SN120 trains in synchronous rounds.** Check [live intake](https://affine.io/public/epoch-status.json) and the [miner guide](https://affine.io/llms.txt) before submitting. Each submission has a training time limit of 1,200 seconds (20 minutes); stopping and cleanup after a timeout can add about 65 seconds. Each round compares trained batches with its starting king on matched math tasks. Only a strict win against the current head can promote a model.
>
> Use the [channel 1 miner CLI](https://github.com/AffineFoundation/affine/tree/live/code-epoch-20261214/v2/miner). Fees apply even when admission fails. [Miner allocation](https://affine.io/public/telemetry/miner-series.json) is independent of intake and may be zero.

# Affine (Bittensor Subnet 120)

## How miner scoring works

For each training hotkey, the validator sums batch gains against their starting kings. Each contribution halves every **32 completed evaluations across the network**. Losses count and there is no hard expiry.

The payout score is **max(0, decayed gain − 1.5 × standard error)**. All registered hotkeys with positive scores share training weight in proportion to their scores. If none qualify, training weight goes to UID 0 for burn. Crown decisions remain separate.

[Find your UID on Affine Live](https://affine.io/live#miners) · [Scoring rules and worked example](v2/SCORING.md)

## Repository layout

- **[`website/`](website/README.md)** — Static site source of truth for [https://affine.io](https://affine.io) (auto-deployed from `main`).
- **[`tsarena/`](tsarena/DESIGN.md)** — SN120 v2 TrueSkill Arena evaluation stack: eval server, [`sandbox_fleet`](tsarena/tsarena/sandbox_fleet/README.md), pluggable [`envs`](tsarena/tsarena/envs/VERIFIERS_BRIDGE.md) (`VerifiersBridgeAdapter`), [`telemetry`](tsarena/TELEMETRY.md), and CPU-only [`mock_subnet`](tsarena/MOCK_SUBNET.md).
- **[`v2/`](v2/REPLICATE.md)** — SN120 v2 validator, miner CLI (`v2/miner/affine_miner.py`), local replication, benchmark suite (`v2/bench/`), and [pool rotation](v2/POOL_ROTATION.md).
- **[`STANDING-RULES.md`](STANDING-RULES.md)** — Permanent operational standing rules (plain local disk only; never encrypted disk).

Credentials and generated artifacts stay outside Git. The website deploys from main. Validator changes follow a separate deployment process.
