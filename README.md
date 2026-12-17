> **SN120 now runs epochs.** The [live miner contract](https://affine.io/llms.txt) is authoritative; [live epoch state](https://affine.io/public/epoch-status.json) is public.
>
> - An epoch opens at the first paid, eligible batch and closes when every evaluation finishes. There is no schedule.
> - One crown per epoch: the highest final eligible score wins, even below the king; ties go to the earliest queue entry.
> - Each batch pays its own 30-gamma eval fee per epoch, tied to its hotkey and batch sha256.
> - Replacing a batch requires a new upload and fee, and returns it to the back of the queue.
> - A batch is cut after 200 minutes or 30 minutes without progress; the epoch does not wait.
> - Byte-identical duplicates apart from hotkey are ineligible except the earliest copy. There is no participant cap.
> - The last 10 distinct winning UIDs share weight equally while registered. Miner batches use K=1 on 4000 tasks; the king bank uses K=8.
>
> Production code is on [`live/code-epoch-20261214`](https://github.com/AffineFoundation/affine/tree/live/code-epoch-20261214).

# Affine (Bittensor Subnet 120)

Repository layout for the current website and SN120 v2 evaluation stack:

- **[`website/`](website/README.md)** — Static site source of truth for [https://affine.io](https://affine.io) (auto-deployed from `main`).
- **[`tsarena/`](tsarena/DESIGN.md)** — SN120 v2 TrueSkill Arena evaluation stack: eval server, [`sandbox_fleet`](tsarena/tsarena/sandbox_fleet/README.md), pluggable [`envs`](tsarena/tsarena/envs/VERIFIERS_BRIDGE.md) (`VerifiersBridgeAdapter`), [`telemetry`](tsarena/TELEMETRY.md), and CPU-only [`mock_subnet`](tsarena/MOCK_SUBNET.md).
- **[`v2/`](v2/REPLICATE.md)** — SN120 v2 validator, miner CLI (`v2/miner/affine_miner.py`), local replication, benchmark suite (`v2/bench/`), and [pool rotation](v2/POOL_ROTATION.md).
- **[`STANDING-RULES.md`](STANDING-RULES.md)** — Permanent operational standing rules (plain local disk only; never encrypted disk).

Credentials and generated artifacts stay outside Git. Changes in this checkout do not deploy automatically.
