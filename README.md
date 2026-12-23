> **SN120 uses continuous training.** Check [live intake](https://affine.io/public/epoch-status.json) and the [miner guide](https://affine.io/llms.txt) before submitting. Epoch 8 identifies the upload mailbox. Each free worker takes the next batch and compares it with its starting king on matched math tasks. Only a strict win against the current head can promote a model.
>
> Use the [channel 1 miner CLI](https://github.com/AffineFoundation/affine/tree/live/code-epoch-20261214/v2/miner). Fees apply even when admission fails. [Miner allocation](https://affine.io/public/telemetry/miner-series.json) is independent of intake and may be zero.

# Affine (Bittensor Subnet 120)

## How miner scoring works

The validator estimates each hotkey’s expected gain over its starting kings. A short or noisy record gets pulled toward the active network average. As the estimate becomes more precise, the miner’s results carry more weight. Every completed comparison can update all active estimates.

The validator shares training weight among all positive estimates and at least the five highest-ranked eligible miners when available. A hotkey’s history expires after **64 consecutive scored batches from other hotkeys**. Winning the crown and earning the highest payout score are separate decisions.

- [Find your UID on Affine Live](https://affine.io/live) to see estimated gain, uncertainty and payout score.
- [Read the scoring rules and worked example](v2/SCORING.md) or [inspect the estimator](v2/sn120_v2/continuous_scoring.py).

## Repository layout

- **[`website/`](website/README.md)** — Static site source of truth for [https://affine.io](https://affine.io) (auto-deployed from `main`).
- **[`tsarena/`](tsarena/DESIGN.md)** — SN120 v2 TrueSkill Arena evaluation stack: eval server, [`sandbox_fleet`](tsarena/tsarena/sandbox_fleet/README.md), pluggable [`envs`](tsarena/tsarena/envs/VERIFIERS_BRIDGE.md) (`VerifiersBridgeAdapter`), [`telemetry`](tsarena/TELEMETRY.md), and CPU-only [`mock_subnet`](tsarena/MOCK_SUBNET.md).
- **[`v2/`](v2/REPLICATE.md)** — SN120 v2 validator, miner CLI (`v2/miner/affine_miner.py`), local replication, benchmark suite (`v2/bench/`), and [pool rotation](v2/POOL_ROTATION.md).
- **[`STANDING-RULES.md`](STANDING-RULES.md)** — Permanent operational standing rules (plain local disk only; never encrypted disk).

Credentials and generated artifacts stay outside Git. The website deploys from main. Validator changes follow a separate deployment process.
