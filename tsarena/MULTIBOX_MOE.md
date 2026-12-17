# 2x 8xB300 Multi-Box Eval & 35B MoE Sizing

## Arrival Rate & Commitment Rate-Limiting
- Expected arrivals via chain registration: **2–6 new batches/hour**.
- Above that, rate-limiting is enforced by **commitments**, not the chain registration rate:
  - One batch per registration per hotkey.
  - `K` batches per epoch of length `T` set from registration params.
- Only **byte-identical duplicate batches** are excluded (the earliest-queued copy competes).

## Sizing Defaults (`M = 2` boxes, 8xB300 each, Qwen3.6-35B-A3B)
With `1/M` LoRA sharding (`--box-index m --num-boxes 2`) and per-GPU expert LoRA cap `L_max = 8` (benchmarked: KV 63% at N=8, 70% at N=16, 89% at N=32 with 8k answers; 32k answers need KV headroom):

| Epoch `K` | LoRAs/box (`K/2`) | GPU groups / box | GPUs / group | Max LoRAs / GPU | Replication / LoRA |
|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 1 | 8 | 2 | 8 GPUs |
| 8 | 4 | 1 | 8 | 4 | 8 GPUs |
| 16 | 8 | 1 | 8 | 8 | 8 GPUs |
| 24 | 12 | 2 | 4 | 6 | 4 GPUs |
| 32 | 16 | 2 | 4 | 8 | 4 GPUs |

- For `K/2 <= L_max` (`K <= 16`): every GPU serves all box LoRAs.
- For `L_max < K/2 <= 16` (`17 <= K <= 32`): box LoRAs are split into 2 GPU groups of 4 GPUs each so every GPU serves `<= 8` LoRAs and every LoRA is replicated on 4 GPUs (`>= 2`).

## Crown & Failure Rules
- **Common completed set**: tasks completed by all eligible players on all included boxes. Paired means, seeded tie-break.
- **Always crown top**: no crown bar, no king comparison, no `base` in crown path, never `LoRA - own-box base`.
- **Speed drift alarm**: alarm if any included box completes `< 80%` of the fastest box's tasks.
- **Dead box**: graded outcomes stream to R2 every ~30 s. If a dead box's streamed outcomes keep the common set `>= min_common` (150), its players are scored on that common set; otherwise its players are pushed to the next epoch and crowning runs over live boxes only.
- **Write-once crown**: winner LoRA uploaded content-addressed (`loras/<sha256>`), then `epochs/<e>/crown.json` written with S3 `PutObject` `If-None-Match: *` (HTTP 412 -> read existing crown and proceed idempotently; split-brain raises).
- **Parallel apply & reconcile**: every box verifies `parent_base_hash` -> fetches LoRA -> verifies `adapter_sha256` (with retry) -> merges with `fixed-order-v1` -> verifies `expected_base_hash` -> swaps king -> reloads resident trainers. `reconcile()` quarantines any box off the canonical hash.
