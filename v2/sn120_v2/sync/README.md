# SN120 Shadow Synchronous Parallel Eval Server (`sn120_v2.sync`)

Shadow-only R&D implementation of synchronous evaluation rounds ("blocks") on a single 8xB300 node for Bittensor SN120 (Affine).

**Safety guarantees:**
- Additive package under `v2/sn120_v2/sync/`; does not modify any live worker, coordinator, or validator state.
- Reads historical job directories (`job.json`, `batch.json`, optional `irt.json`) copied into a shadow intake directory.
- Default promotion mode is `plan_only`: archives the winning LoRA and writes `promotion_plan.json` under `--work-dir` without touching `/root/liq/fleet/shared/cache`.

---

## Architecture

1. **Intake (`intake.py`)**: Scans an intake directory of job subdirectories, validates `job.json` + `batch.json`, keeps the **latest valid submission per hotkey**, excludes **byte-identical duplicate batches** across hotkeys (earliest commit wins, tie-break by hotkey), and caps at `N` candidates (default `N=7`).
2. **Round Seed & Paired Draw (`draw.py`)**:
   - `round_seed = sn120_v2.sampling.make_round_seed(round_id, head_version_id, entropy)`
   - In production, `entropy` is a finalized chain block hash observed strictly **after** intake closes. In shadow replay, `entropy` defaults to `shadow:<round_id>` unless `--entropy <block_hash>` is passed.
   - Rollout seed: `rollout_seed(round_seed, task_id, sample_idx) = sha256("<round_seed>|<task_id>|<sample>") >> 193`.
   - Every LoRA and the king (`null`) evaluate the **exact same `M` tasks**, prompt ordering, and seeds. From sync_0020 onward, production draws M = 1,200 paired tasks per round (default for --n-tasks and SyncConfig.n_tasks): 1,140 (95%) active/informative tasks and 60 (5%) retired-easy regression tasks.
3. **Parallel LoRA Training (`trainer.py`)**: Trains up to `N` rank-8 LoRAs on the same king head in parallel, one per GPU (`CUDA_VISIBLE_DEVICES=gpu_id`), mirroring `gpu_worker.train` and `gpu_worker.configure` (`fetch_head(job, work)` -> `LiquidRunner(job, work)` -> `runner.prepare(use_submitted_rewards=True)` -> `TrainRequest(...)` -> `runner.built.trainer.train(request).to_dict()` -> `runner.built.trainer.close()`), and verifies the produced adapter at `work/store/<prefix>` against `artifact["files"]` and `manifest_digest == artifact["lora_hash"]`. Use `--skip-train` when replaying pre-trained adapters for eval-only benchmarks.
   In production, each submission has a training time limit of 1,200 seconds (`train_timeout_s`).
   Stopping and cleanup after a timeout can add about 65 seconds.
4. **Warm vLLM Pool & `/tmp` Staging (`vllm_pool.py`)**:
   - Uses shadow port range `8300 + gpu` (non-overlapping with live `8100 + gpu`) and never terminates external processes.
   - Stages the base model and LoRA adapters to `/tmp/sn120_sync_stage/` (required because `/root` is `fuse.gocryptfs` and the `vllm/vllm-openai:qwen4` docker shim only sees `/tmp`).
   - Uses the exact live Qwen4-35B-A3B flags (nvfp4 KV cache, fp8 indexer KV, prefix caching, `--limit-mm-per-prompt '{"image":0,"video":0}'`, `--cudagraph-capture-sizes 1 2 4 ... 8192`, qwen4 reasoning/tool parsers, priority scheduling, no MTP) and forwards `CUDA_VISIBLE_DEVICES=<gpu>` to the docker shim.
   - Sets `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` when runtime LoRA updating is enabled (make sure the docker shim forwards `VLLM_ALLOW_RUNTIME_LORA_UPDATING` if you want warm hot-swapping across rounds). Cold starts pass `--lora-modules` directly, and if `/v1/load_lora_adapter` is unavailable on warm reuse, the pool automatically falls back to restarting only its own server with `--lora-modules`. Pass `--no-runtime-lora-updating` to disable runtime loading explicitly.
5. **Scheduler Layouts & Main-Thread Grading (`scheduler.py`, `grading.py`, `metrics.py`)**:
   - **Layout A (`static_per_gpu`)**: 1 model per GPU (GPU 0 = king, GPUs 1..7 = 7 LoRAs). Baseline for A/B comparison.
   - **Layout B (`shared_multilora`)**: Multi-LoRA serving (`--max-loras N`) on all 8 GPUs pulling from **one shared work-stealing queue** (`task_major` order maximizes prefix-cache hits across models and eliminates per-GPU straggler tails).
   - **Layout Hybrid (`hybrid`)**: Partitions 8 GPUs into `G` groups (default `G=2`, 4 GPUs/group), each loading half the LoRAs + king.
   - **Concurrency & Telemetry**: Supports pushing client concurrency past 384 (`--concurrency 512` or `--adaptive-concurrency --max-concurrency 640`), polling `/metrics` for KV cache usage, waiting requests, and preemptions.
   - **Main-Thread Grading**: Worker threads stream raw replies into a queue drained exclusively by the main thread so `sn120_v2.envs.math_grader` (`signal.alarm`) always executes safely on the main thread while overlapping with GPU decode.
6. **Scoring, Decay, Drought Burn & Persistence (`scoring.py`, `state.py`, `promotion.py`)**:
   - Paired gain `Delta_i = mean_j(score_ij - score_king_j)`, `SE_i = std(d_ij, ddof=1)/sqrt(M)` (`P=1`, `F/C/E=0`). Flags reports when `M < target_paired_tasks` (default `2000`, backtest critical noise threshold `SE <= ~1.10pp`).
   - Winner `i* = argmax_i Delta_i` (tie-break: earliest `commit_time`, then `hotkey`).
   - Convex credit `max(0, Delta_{i*} - z * SE_{i*})^p` (defaults `z=2.0`, `p=1.5`); winner-take-all; promote iff `credit > 0`.
   - Live training weights use the **repeat-pair** rule (`repeat_scoring.py`, `weights_rule: repeat_pair`): 16-round nonempty window, `B = max(0, median delta)`, `g = max(0, delta - B)`, `q = (1 - age/16) * g^2 / (g^2 + (0.5 * SE)^2)`, and maximum sum of cross-round pair minima per currently registered hotkey (`per_batch` fallback if no pairs score; `keep_previous` if no eligible results; registrations rechecked at weight time).
   - Persists rounds, candidates, completed rollouts, credits, and head lineage in SQLite (`sync_state.db`) so restarts resume mid-round without re-running completed rollouts.
   - Serving always uses the bf16 base checkpoint (`/root/liq/fleet/shared/cache/788e24b506cf6abb7dacb892b331fcb3c22b60294a32f721a2d356c70614b8ac`), refusing to serve the fp32 master (`3195f6ea...`).

---

## Deploying to the Shadow 8xB300 Pod

Copy the `feat/sync-eval-server` branch onto the shadow pod at `/root/liq/sync_shadow`:

```bash
# On the shadow 8xB300 pod (do NOT touch /root/liq/continuous_code or /root/liq/code/v2)
git clone --branch feat/sync-eval-server --single-branch <repo_url> /root/liq/sync_shadow
```

Set `PYTHONPATH` so the shadow code overlays `/root/liq/code/v2` (giving access to both `sn120_v2.sync` and the pod's `sn120_v2.liquid.runner` / `sn120_v2.catalog_view`):

```bash
export PYTHONPATH="/root/liq/sync_shadow/v2:/root/liq/code/v2"
export SN120_RESERVE_DIR="/root/liq/reserve-live"
```

Prepare a shadow intake directory by copying 7 historical job dirs (`job.json`, `batch.json`, `irt.json`):

```bash
mkdir -p /tmp/sync_shadow_intake
# cp -r /path/to/archived_jobs/job_* /tmp/sync_shadow_intake/
```

---

## Running a Single Shadow Round

```bash
/root/liq/venv/bin/python -m sn120_v2.sync run-round \
  --work-dir /tmp/sync_shadow_work \
  --intake-dir /tmp/sync_shadow_intake \
  --round-id shadow_r001 \
  --layout shared_multilora \
  --queue-order task_major \
  --n-gpus 8 \
  --max-candidates 7 \
  --n-tasks 1000 \
  --samples-per-task 1 \
  --concurrency 512 \
  --max-num-seqs 512 \
  --stage-dir /tmp/sn120_sync_stage \
  --vllm-python /root/liq/venv/bin/python \
  --code-v2-path /root/liq/code/v2
```

For a fixed wall-clock epoch budget (e.g. 90 minutes = `5400`s) with adaptive concurrency:

```bash
/root/liq/venv/bin/python -m sn120_v2.sync run-round \
  --work-dir /tmp/sync_shadow_work \
  --intake-dir /tmp/sync_shadow_intake \
  --round-id shadow_r002 \
  --layout shared_multilora \
  --queue-order interleaved \
  --n-tasks 2500 \
  --eval-budget-s 5400 \
  --concurrency 512 \
  --adaptive-concurrency \
  --max-concurrency 640 \
  --max-num-seqs 640 \
  --code-v2-path /root/liq/code/v2
```

---

## Running the A/B Benchmark Suite on 8xB300

Runs the default matrix (`layoutA_static_c384_k1`, `layoutB_shared_c384_k1`, `layoutB_shared_c512_k1`, `layoutB_shared_adaptive_k1`, `layoutHybrid_g2_c512_k1`, `layoutB_shared_c512_k2_halfM`) and writes `bench_<case>.json` + `bench_summary.json`:

```bash
/root/liq/venv/bin/python -m sn120_v2.sync bench \
  --work-dir /tmp/sync_shadow_bench_work \
  --intake-dir /tmp/sync_shadow_intake \
  --out-dir /tmp/sync_shadow_bench_out \
  --n-gpus 8 \
  --n-tasks 1000 \
  --skip-train \
  --code-v2-path /root/liq/code/v2
```

Inspect persisted state and offline variance analysis:

```bash
/root/liq/venv/bin/python -m sn120_v2.sync status --work-dir /tmp/sync_shadow_work
/root/liq/venv/bin/python -m sn120_v2.sync score --rollouts /tmp/sync_shadow_work/rounds/shadow_r001/rollouts.jsonl
```

---

## Running CPU-Only Unit Tests Locally

```bash
PYTHONPATH=v2 pytest v2/tests/test_sync_eval_server.py -v
```
