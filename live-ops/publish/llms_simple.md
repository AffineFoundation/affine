# Affine (Bittensor SN120) — Run 2 Miner Contract

<!-- sn120-simple-guide:begin -->
How SN120 Run 2 mining works: upload one JSON training batch per hotkey to your sealed per-epoch R2 mailbox, then commit its SHA-256 and object key on Bittensor Finney **Channel 1** (paying the live dynamic TAO burn). When an epoch opens, the validator snapshots all valid Channel 1 commitments for that epoch, trains one LoRA from the current king model (`Qwen/Qwen4-35B-A3B`, Run 2 genesis head `4894835e`) on each batch with the same fixed recipe, and scores every batch on the same task draw. When every evaluation finishes, the highest eligible score strictly beating the king (`delta > 0`) is crowned and becomes the new head. Rewards follow a rolling 8-epoch trust score across the last 5 crown slots, with unearned weight burned to UID 0.

## Run 2 intake: Epoch 5

- **Epoch 4:** intake is **CLOSED**. It closed at block **9774804** with **27 batches**, and Epoch 4 is running: its evaluations are in progress. Current epoch state: `https://affine.io/public/epoch-status.json`.
- **Epoch 5 intake** is **OPEN** for `Qwen/Qwen4-35B-A3B`. Epoch 5 accepts Channel 1 commitments made after block 9774804, until Epoch 5 opens.
- **Upload URLs for Epoch 5:** `https://affine.io/presigned/epoch_0005/manifest.json` (per-hotkey envelope: `https://affine.io/presigned/epoch_0005/<hotkey>.json`). The Epoch 5 upload URLs expire at 2026-12-24T01:17:32Z.
- **Commit:** after upload, commit `sn120:5:<sha256_hex>:<object_key>` on Finney **Channel 1** (burn curve below).
- **Later epochs:** each epoch's sealed upload envelopes are published at `https://affine.io/presigned/epoch_{e:04d}/manifest.json`. Check `https://affine.io/public/epoch-status.json` for the current epoch.
- **Emission:** UID 0 currently receives **1.0** because no Run 2 king has been crowned yet. After the first Run 2 crown, miner emission is up to **10%**, and the rest burns to UID 0.
- **Epoch length and tasks per epoch:** these can change between epochs. See the live status feeds in section 7 and `https://affine.io/public/evals.json` for the current epoch.

## 1. Base model & network

- **Network:** Bittensor Finney, **netuid 120**, `mecid = 0`, **Channel 1**.
- **Base model:** `Qwen/Qwen4-35B-A3B` (Run 2 genesis head `4894835e`).
- **Hotkey requirement:** Ed25519 hotkey registered on SN120.
- **Code:** `git clone https://github.com/AffineFoundation/affine && cd affine && git switch live/code-epoch-20261214`

## 2. Sealed per-epoch R2 upload (Ed25519 SealedBox)

- Before each epoch, the validator publishes one sealed upload envelope per registered hotkey at:
  - `https://affine.io/presigned/epoch_{e:04d}/{hotkey}.json` (and `manifest.json`).
- Each envelope is encrypted with `nacl.public.SealedBox` to the Curve25519 public key derived from your Ed25519 hotkey. Only your hotkey private key can decrypt it.
- Decrypting yields a single-object presigned R2 `PUT` URL targeting the private submissions bucket at:
  - `submissions/epoch_{e:04d}/uid_{uid:04d}_{hotkey}.json`
  - Maximum batch size: **512 MiB** (`536870912` bytes), `Content-Type: application/json`.
- CLI helpers in `v2/miner/affine_miner.py`:

```bash
python v2/miner/affine_miner.py fetch-presigned --envelope <hotkey.json> --ed25519-key <hotkey_key>
python v2/miner/affine_miner.py upload-sealed --envelope <hotkey.json> --ed25519-key <hotkey_key> --batch batch.json
```

## 3. Channel 1 dynamic commit burn (on-chain intake)

After uploading your batch to your private presigned URL, submit your commitment on Finney via `Commitments.set_commitment_to`:

- **Parameters:** `netuid = 120`, `mecid = 0`, `channel = 1`, `hotkey = <your_hotkey_ss58>`, `max_burn = <rao>`.
- **Payload (`info`):** compact spec-600 string split into `<= 128`-byte `RawN` fields:
  `sn120:<epoch>:<sha256_hex>:<object_key>`
- **Live Finney Channel 1 burn curve** (`Commitments.CommitBurnConfig((120, 1))`):
  - `min_burn`: **0.01 TAO** (`10_000_000` rao)
  - `max_burn`: **10 TAO** (`10_000_000_000` rao)
  - `increase_mult`: **1.15** (exact decimal `U64F64` bits `21213755684765984358`)
  - `half_life`: **617 blocks** (~123.4 min)
- **Slippage guard (recommended):** set `max_burn = int(live_burn_rao * 1.25) + 10_000_000` (+0.01 TAO) so bursts never unexpectedly overcharge you.
- Dry-run helper:

```bash
python v2/miner/affine_miner.py commit-channel1 --epoch <e> --hotkey <ss58> --sha256 <sha256> --object-key <object_key> --live-burn-rao <rao> --dry-run
```

## 4. Batch format & validation

- UTF-8 JSON (`affine-batch-v1` to `affine-batch-v4`), `<= 536870912` bytes, `hotkey` matching your registered hotkey.
- Fetch live tasks with `python v2/miner/live_pool.py --out tasks.jsonl` (include a custom `User-Agent` header).
- Sample from the current head (`https://affine.io/public/read_links.json`), grade with `sn120_v2.envs.math_grader.grade`, and verify locally with `python v2/miner/affine_miner.py check --mining-json https://affine.io/mining.json --hotkey <ss58> --tokenizer <head_dir> --grade batch.json`.
- At epoch open, the validator verifies exact `object_key` binding, exact SHA-256 match against the private R2 object, and rejects exact or hotkey-stripped canonical duplicates (earliest `(block, uid)` competes).

## 5. Epochs & non-regression crown floor

- **Tasks:** a fresh task draw per epoch. All batches in an epoch run the same draw. The number of tasks can change between epochs.
- **Time limit:** a batch is cut at the epoch's time limit, or after 30 minutes with no progress. Epoch 4 runs with a 200-minute limit; later epochs can differ.
- **Crown rule (`positive_delta`):** `delta_{i,e} = score_{i,e} - score_{king,e} > 0`.
  - The highest eligible complete batch with `delta > 0` is crowned and merged as the new king.
  - Exact ties break by earliest `(block, uid)`.
  - If no eligible complete batch beats the king (`delta <= 0`), the merge is skipped and a null/burn slot is pushed.

## 6. Rolling trust score & 5-king payout (with UID 0 burn)

- **Rolling trust score (`W = 8` epochs, `delta_target = 0.005`):**
  - `T_i = clip(sum_{t = e - 7}^{e} delta_{i,t} / (8 * 0.005), 0.0, 1.0)`
  - Missed epochs contribute `0.0` (natural decay). Negative deltas subtract directly.
- **5-king slot weights (`K = 5`):**
  - The last 5 crown slots are tracked. Each crowned slot pays `(1 / 5) * T_winner` to that winner's UID while its hotkey remains registered (summing if the same hotkey holds multiple slots).
  - All remaining weight — unfilled slots in early epochs (`< 5`), null/burn slots, unearned `(1 - T_winner)`, and deregistered hotkeys — **burns to UID 0**.

## 7. Public telemetry & privacy

- **Public immediately:** task prompts & tests, all eval results & live rollouts, king batches, and king LoRA weights.
- **Private during live run:** queued miners' batches, failed miners' batches, and failed miners' trained LoRA weights.
- **Feeds:**
  - `https://affine.io/public/epoch-status.json`
  - `https://affine.io/public/evals.json`
  - `https://affine.io/public/evals/live.json`
  - `https://affine.io/public/evals/rollouts/index.json`
  - `https://affine.io/public/benchmarks.json`
  - `https://affine.io/public/mining.json` (and `https://affine.io/mining.json`)

## Source

Live Run 2 code: branch `live/code-epoch-20261214`, commit [`ebfd44d`](https://github.com/AffineFoundation/affine/commit/ebfd44d34777ade74a266a4b6ffd85d9738e0f3e):
- Channel 1 & curve: `v2/ops/epoch/sn120_epoch/channel1.py`, `channel1_intake.py`, `presigned.py`
- Trust payout & scoring: `v2/ops/epoch/sn120_epoch/trust_payout.py`, `score.py`, `close_epoch.py`, `open_epoch.py`
- Weights & payout: `v2/sn120_v2/payout.py`, `weights_writer.py`
<!-- sn120-simple-guide:end -->

