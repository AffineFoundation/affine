# SN120 TrueSkill arena

One dry run compares up to eight paid seats and an untouched reference on the same tasks. No incumbent competes. Every run starts with fresh ratings. The winning batch is the highest mean μ among batches with paired evidence. Higher μ−3σ then earlier queue position break ties. Base participates in ratings and stability but cannot win the crown. A run with no eligible winner stops before merge.

## Run from the repository root

Use Python 3.12, OpenSSH and rsync on the controller. Use a trusted, dedicated 8×B300 pod with uv, rsync, outbound HTTPS, sufficient open files for 2,048 concurrent connections and space for models, builds, caches and intermediate files. Only one arena may use the pod at a time. Use an existing SSH host key and an operator-provided freeze file. No credentials belong in the run or source.

```sh
python3.12 -B -m unittest discover -s tsarena/tests -v
python3.12 -B -m tsarena.sim --k 1024 --accuracies .60 .60 .61 .62 .63 .64 .65 .66 .67
SN120_RESERVE_DIR=/path/to/reserve python3.12 -B -m tsarena.epoch \
  --dry-run --seats-dir /path/to/staged --contract mining.json \
  --n 8 --k 1024 --pod root@HOST:PORT --ssh-opts '-i /path/to/key' \
  --freeze-file /path/to/freeze.txt --out runs/trial-01 --overlap full --usd-per-hour 0
```

The output directory must be new. The default freeze is `$TSARENA_FREEZE_FILE` or `freeze.txt`. Use `--skip-boot` only for a trusted previously verified pod with matching head IDs, models.json and boot.ok. The example price is a placeholder. The simulator uses independent Bernoulli answers, default seed 42. The optional PyPI cross-check uses the package's configurable normal backend with stdlib NormalDist for numerical precision.

The default source is this checkout's v2. Both origin/v2 at 8f89dbf2 and 56f0b750 lack liquid/runner.py, catalog_view and mixed_grader. Pass `--v2-dir /path/to/v2` pointing to a **trusted** liquid-enabled tree containing sn120_v2 to use those APIs. Both hosts use that package. Use a source matching the reserve schema and published recipe. Older 56f0b750 lacks the optional trainer settings. Unsupported settings cannot be enabled by a batch. Controller dependencies are stdlib and the pure Python portions of v2. The GPU environment should pin vLLM 0.32.0, torch 2.13.0, transformers 5.19.0, flash-linear-attention 0.6.0, flashinfer-python 0.7.0.post1, aiohttp and GradePool's exact math packages including math-verify 0.9.0 and sympy 1.14.0.

## Data flow and scheduling

```text
validator    staged seats → verify + freeze → draw → rsync
none         download → train all → start servers → load all → generate → grade
             → fetch results → rate + crown → merge → stability → report
full         base + venv ┬→ train 0..7 ─→ load each on all servers ─→ generate
                         └→ servers ready ─→ base generation ───────┤
                                              grade as replies arrive
             master download ────────────────────────────────────────┐
             fetch results → rate + crown ┬────────────────────────→ merge
                                         └→ stability ─────────────→ report
```

1. Seat directories contain seat.json with seat, integer uid, hotkey, integer position and batch_sha256, plus batch.json with the exact submitted bytes. The staging source attests payment and eligibility. Explicit false paid/eligible flags skip a seat. Sort by position, then path. Check SHA-256, remember the first canonical SHA-256 after removing only the top-level hotkey, run admission.check_batch and validate resolved recipes. The first digest reserves the copy even if admission subsequently rejects it. Stop at n accepted seats or refuse a short queue. Preserve checked bytes in batches/ and record selections and skip reasons in selection.json. Offline admission omits tokenizer-dependent limits, reasoning checks, grader verification, payment and chain lookups.
2. Use the local reserve named by SN120_RESERVE_DIR or v2's packaged reserve. LiveCatalog or its underlying read-only load_reserve supplies the admission catalog. Exclude archive-only base rows using pool_for_draw and sample uniformly without replacement via uniform_draw. This samples the eligible catalog independently of production round rotation. SWE requires external sealed rooms and is excluded. IF requires mixed_grader. Record exclusions. A private 32-byte random seed in private.seed determines the draw, common training seed and per-task rollout_seed at sample 0. Only derived seeds travel with tasks.json, which snapshots task_id, kind, problem and answer so reserve changes cannot alter grading.
3. The controller creates a private directory under /root/ts/runs on the pod. It rsyncs code, selected batches, contract, tasks and freeze. Detached nohup/setsid jobs use launch guards and atomic done files. Polling appends log deltas to pod.log and retries SSH transport loss. remote.txt records the remote directory. Polling is bounded. A controller crash requires manual inspection of that directory.
4. Run `bash tsarena/tsarena/pod/boot.sh FREEZE_FILE` on the pod for standalone bootstrap. It builds /root/ts/venv and downloads both sets concurrently from one https://affine.io/public/read_links.json snapshot. Verify the canonical file-set ID and every size and SHA-256 under /root/ts/models/ID. Check contract head IDs where supplied. Stacked heads without a folded base are unsupported. Full mode can proceed after base.ready and venv.ready in the job directory. Master transfer continues until /root/ts/boot.ok. The expected model is Qwen3_5ForConditionalGeneration, bf16 with a separate fp32 master. IDs are discovered afresh.
5. Training and eval GPU pools are decoupled via `--train-gpus` and `--eval-gpus` (each defaults to `0,1,2,3,4,5,6,7`), and epochs support `N > 8` batches (e.g. `N = 16`). `--train-gpus-per-lora` accepts a positive int or `'auto'` (default `1`): `'auto'` uses `1` when `N >= len(train_gpus)` and `len(train_gpus) // N` otherwise (`train_job` runs data-parallel replicas over `CUDA_VISIBLE_DEVICES`; same recipe, different gradient reduction order). The training scheduler orders seats longest-processing-time-first (LPT) by predicted `forward_tokens` (using `bench-batches` logic) and runs jobs back-to-back across the training GPU slots so makespan is balanced. In `--overlap full`, each LoRA is loaded onto all `--eval-gpus` servers and begins generating immediately upon training completion; VRAM fraction caps (`--mem-frac` / `TSARENA_TRAIN_FRAC`) apply only on GPUs shared by both pools (disjoint train/eval GPUs use full VRAM). Trainer compile caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`) persist across runs under `/root/ts/cache/train-gpu{i}`. With `--persistent-trainers`, each training GPU slot keeps one long-lived `train_wrap.py worker` process that caches the frozen head from `train_job.load_head`, skips repeat `warm_up` after the first job, and strips previous `LoraLinear` and `keep_one_graph` replay wrappers before each subsequent job so the resulting adapter is bit-identical to a fresh `train_job` process. Reuse admitted groups, frozen_stages, training_rows and staged_rows. v1–v3 use rows, v4 uses ordered stages of resolved recipe and rows, including SFT. job.json also carries base_dir, base_hash, dtype, recipe and seed. LoraTrainer itself expects a store and removes local artifacts, so the arena builds its input and launches `train_wrap.py` in a child with `build_train_env`. `train_wrap.py` optionally applies `TSARENA_TRAIN_FRAC`, monkeypatches v2 training entry points in memory (without modifying `v2/`) to append phase boundaries and ~20 s ticks to `progress.jsonl`, and calls `train_job.main` unchanged for bit-identical results. `--force-pack` (default off, recorded in `timings.json`) forces `pack=1` across arena training jobs. A timeout terminates the child process group. Failed jobs and load failures are recorded and removed without replacement. `train/SEAT` contains `log`, `progress.jsonl`, `report.json` and `lora/`. Only reports return.
6. Multi-LoRA (`--serve-layout multi`, default) is the main serving path: every GPU in `--eval-gpus` serves `base` plus all LoRAs with `--max-loras N+1` (all resident, overridable via `--max-loras`), `--max-lora-rank` defaulting to the max rank across seats rounded up to `16/32/64` (overridable via `--max-lora-rank`), `--enable-prefix-caching`, `--enable-chunked-prefill`, `--max-num-batched-tokens 16384`, contract `fp8` KV cache (`--kv-cache-dtype` override), and CUDA graphs enabled (`--enforce-eager` opt-in). Rather than static `i % n` task sharding, `eval_dispatch.EvalDispatcher` pulls `(task, player)` requests from a shared queue and keeps each eval GPU's in-flight count at `round(max_num_seqs * 1.25)` (`--eval-inflight-per-gpu` / `--eval-inflight-mult`) across all LoRAs so long stragglers never stall other GPUs. In `--overlap full`, newly trained LoRAs hot-load onto all eval servers and enter the shared queue immediately. Requests are supplied through the generic `eval_dispatch.RequestSource` protocol (`FullKRequestSource` default; adaptive schedulers such as `duel.py` plug in via `next_wave` / `on_result` with proactive low-water refill before the queue drains). A background `EvalUtilSampler` (`--util-sample-s 2.0`) writes per-GPU `nvidia-smi` (`sm_pct`, `mem_pct`, `power_w`) and vLLM `/metrics` (`num_requests_running`, `num_requests_waiting`, `kv_cache_usage`, `generation_tokens_total`) to `eval_util.jsonl`, and `timings.json` records per-GPU `mean_sm_pct`, `p10_sm_pct`, `idle_s` (`sm < 50%`), `tail_s`, and `tokens_s`. `--vllm-extra` and `--max-num-seqs` further tune vLLM servers; `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` live under persistent `/root/ts/cache/gpu{i}` across runs to skip recompile on warm nodes. Optional `--serve-layout single` (`--single-mode merged|lora`) is also available for comparison runs. chat_body and read_reply use contract sampling, dtype, KV dtype, context, output cap and thinking template. GradePool uses 16 processes by default, with mixed routing when present. Strict mode queues replies in RAM until all generation ends. Full mode and single layout stream batches to the grader. SIGTERM and SIGINT cancel the pod runner and trigger child cleanup. Disconnecting SSH intentionally leaves detached work running.
7. Full mode reserves `--mem-frac` (default 0.40) for vLLM. The trainer wrapper overrides train_job.torch_share before its own CUDA allocator setup. Default training share is 0.95 minus the server share. `--train-frac` can lower it. These allocator targets need B300 profiling, including non-Torch memory and startup peaks.
8. Merge uses gpu.merged.build_candidate_base with its default fixed-order kernel, fp32 master plus scaled adapter and one final cast. Standalone use on the pod is `python run_pod.py merge --code CODE --master MASTER --base BASE --lora LORA --out NEW_DIR`. Alternatively use `--merge-winner-from rating.json` beside train/. The merged model stays in result/next-base. Only merge.json with base_hash returns. This creates a candidate for a subsequent epoch. Dry runs never advance a head.

## Limits

All submitted train keys must pass Recipe.for_miner and its contract-specific bounds. Stage overrides must also be stage-settable. Missing values inherit the contract then top-level recipe. Unknown keys fail admission. The table gives arena ceilings with stock v2 intersections where relevant.

| Field | Accepted | Reason |
|---|---|---|
| rank, alpha | 8, 16, 32 or 64 and 0 < alpha ≤ min(128, 2×rank), stock alpha ≥ 8 | Bound adapter memory and scaling |
| target_modules | Nonempty subset of q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, in_proj_qkv, in_proj_z, out_proj | Match trainer projections. in_proj_z requires in_proj_qkv |
| lora_lr, adam_eps | 1e−6…5e−4 (stock LR max 1e−4), 1e−10…1e−4 | Bound optimizer extremes |
| steps, minibatches | Contract `steps` miner bound when present (fallback 1…2), 1…64 | Bound passes and update overhead |
| stages, batch bytes | 1…params.max_stages for v4, ≤ params.max_batch_bytes | Respect admission capacity |
| target_len, length_penalty | 1…40960, 0…1 | Bound shaping. Inactive inherited 65536 sentinel allowed with zero penalty |
| warmup_steps, lr_decay, min_lr_ratio | 0…10, constant/cosine/linear, 0…1 | v2 spells no decay constant |
| sft_weight, pack | 0…1, integer 0 or 1 | Control supervised loss and packing |
| global_norm_cap | (0,10] or contract uncapped default (≥ contract default), stock 0.01…6 | Bound total change while accepting contract defaults |
| group_size, sample_temperature | Contract bounds, stock 2…64 and 0.5…1.5 when supplied | Preserve group and sampling semantics |
| wall time | --train-cap-s defaults to 3600 per seat | Avoid a single straggler blocking the epoch |

Verify multi-LoRA loading and numerical behavior for in_proj_qkv, in_proj_z and out_proj on the actual pod before relying on them.

## Scoring and records

Each outcomes.jsonl row holds task_id, kind, gpu, player, correct (0, 1 or null), finish_reason, output_tokens, latency_s and error. A length finish loses credit. Errors including undecidable grades drop only affected pairs. Correct beats wrong and equal outcomes draw. Accuracy uses valid answers. The directional matrix counts W/D/L and dropped games.

Initialize μ=25, σ=25/3, β=σ/2, τ=0. Draw probability is the empirical valid-pair fraction clamped to [0.05,0.98]. The margin is √2 β Φ⁻¹((1+p)/2). Apply 1v1 truncated-normal moment updates in 20 reproducibly shuffled orders (seed 0), averaging μ and σ separately. rating.json holds the decision and matrix. Split tasks 200 times and bootstrap whole tasks 1,000 times (seed 1). Each resample recomputes the margin and uses one random game order for speed. Ties break randomly for diagnostics. Kendall τ and top-1 agreement include base. Bootstrap frequencies measure both sampling and order sensitivity. Shared answers make the games dependent, so small posterior σ alone cannot establish separation.

timings.json records wall and monotonic endpoints and durations. Compare monotonic clocks only on the same host. GPU throughput divides output tokens by first submission to last response, including waiting. Token totals, longest latency, failures and training timings accompany phase spans. Full-mode spans overlap. report.json and report.md use masked labels and estimate cost as elapsed epoch seconds × hourly price / 3600. All other files are private, including raw seat metadata, references and training reports.

## RUNBOOK

Run on the validator from `/home/const/sn120-liquid/tsarena` against an already-booted pod (existing `/root/liq/venv`, cached bf16/fp32 sets, and SWE refs; code and run artifacts go under `/root/ts` on the pod). If `rsync` is absent on the pod, staging and result fetch fall back automatically to `tar` over SSH.

Set `POD=root@HOST:PORT` before running.

### 1. Smoke run (`n=2`, `K=16`, `max_tokens=2048`)

Validates staging, reserve sync, training, vLLM servers, multi-LoRA loading, generation, grading, rating, and merge in a few minutes:

```sh
cd /home/const/sn120-liquid/tsarena
python3.12 -B -m tsarena.epoch \
  --dry-run --skip-boot --smoke \
  --seats-dir data/seats-e4 \
  --contract data/mining-2d2554d2.json \
  --v2-dir /home/const/sn120-liquid/current-code/v2 \
  --reserve-dir /home/const/sn120-liquid/reserve-live \
  --pod "$POD" \
  --ssh-opts '-o UserKnownHostsFile=/home/const/sn120-liquid/known_hosts_tsarena' \
  --pod-root /root/ts \
  --pod-venv /root/liq/venv \
  --pod-base /root/liq/fleet/shared/cache/8146d385086a5af9c5f87b10527d449dd455d37104dc60711f8d5db1112859cb \
  --pod-master /root/liq/fleet/shared/cache/991c647d6a52f6282547cf5a1348efcebf520e7394a06a52de51fa2d3ba3f185 \
  --swe-refs /root/liq/swe_grade_refs_v1.jsonl.gz \
  --overlap none \
  --out runs/smoke-01
```

### 2. Full dry run (`n=8`, `K=1024`, contract `max_tokens`)

```sh
cd /home/const/sn120-liquid/tsarena
python3.12 -B -m tsarena.epoch \
  --dry-run --skip-boot \
  --n 8 --k 1024 \
  --seats-dir data/seats-e4 \
  --contract data/mining-2d2554d2.json \
  --v2-dir /home/const/sn120-liquid/current-code/v2 \
  --reserve-dir /home/const/sn120-liquid/reserve-live \
  --pod "$POD" \
  --ssh-opts '-o UserKnownHostsFile=/home/const/sn120-liquid/known_hosts_tsarena' \
  --pod-root /root/ts \
  --pod-venv /root/liq/venv \
  --pod-base /root/liq/fleet/shared/cache/8146d385086a5af9c5f87b10527d449dd455d37104dc60711f8d5db1112859cb \
  --pod-master /root/liq/fleet/shared/cache/991c647d6a52f6282547cf5a1348efcebf520e7394a06a52de51fa2d3ba3f185 \
  --swe-refs /root/liq/swe_grade_refs_v1.jsonl.gz \
  --overlap full \
  --out runs/dryrun-e4-01
```

Pass `--tasks-limit N` (or `--k N`) to override task count on either command, and `--max-tokens M` to override the completion cap.

### Monitoring

- Progress log (timestamped per-GPU training with latest `progress.jsonl` phase/row/token/throughput/memory telemetry, server readiness, LoRA loads, per-player generation counts, grading counts, merge):
  ```sh
  tail -f runs/dryrun-e4-01/pod.log
  ```
- Heartbeat JSON (written atomically every 30 s on the pod under `<remote>/result/heartbeat.json`, where `<remote>` is recorded in `runs/<run>/remote.txt`, and pulled to `runs/<run>/heartbeat.json` on completion):
  ```sh
  ssh -p "$PORT" -o UserKnownHostsFile=/home/const/sn120-liquid/known_hosts_tsarena -o BatchMode=yes root@"$HOST" \
    "cat $(cat runs/dryrun-e4-01/remote.txt)/result/heartbeat.json"
  ```

### Benchmarking training

1. **Inspect staged batches (CPU only)** — tokenizes every seat with `train_job`'s encode path and prints version, rows, active rows, prompt+output tokens, longest row tokens, minibatches, steps and stages:
   ```sh
   /root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/run_pod.py bench-batches \
     --batches /root/ts/runs/<run>/batches \
     --contract /root/ts/runs/<run>/mining.json \
     --base /root/liq/fleet/shared/cache/<base_hash> \
     --code /root/ts/runs/<run>/code
   ```
2. **Benchmark one seat on 1 or more GPUs** — builds the same job via `make_job`, runs `train_wrap.py` with full phase telemetry, and writes `<out>/bench.json` (plus `progress.jsonl` and `report.json`). Use `--pack 1` to test packed micro-batches (same math within float tolerance), `--gpus 0,1,2,3` to test multi-GPU data-parallel replicas (same recipe, different gradient reduction order), and `--rows-limit N` for a quick partial timing probe:
   ```sh
   /root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/run_pod.py bench-train \
     --batch /root/ts/runs/<run>/batches/<seat> \
     --base /root/liq/fleet/shared/cache/<base_hash> \
     --contract /root/ts/runs/<run>/mining.json \
     --code /root/ts/runs/<run>/code \
     --gpus 0 \
     --pack 1 \
     --out /root/ts/bench/<seat>-pack1
   ```

3. **Verify persistent trainer bit-identity** — trains the same small job fresh and twice inside one persistent worker (cold + stripped/reused head) and checks that `adapter_model.safetensors` SHA-256 matches across all three runs:
   ```sh
   /root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/run_pod.py bench-train \
     --batch /root/ts/runs/<run>/batches/<seat> \
     --base /root/liq/fleet/shared/cache/<base_hash> \
     --contract /root/ts/runs/<run>/mining.json \
     --code /root/ts/runs/<run>/code \
     --gpus 0 \
     --rows-limit 4 \
     --verify-persistent \
     --out /root/ts/bench/verify-persistent
   ```

### Single-GPU fast training (`tsarena/tsarena/pod/fast/`)

All single-GPU training speed optimizations live as in-memory monkeypatches/wrappers under `tsarena/tsarena/pod/fast/` (leaving `v2/` untouched) and are applied by `train_wrap.py` behind explicit flags (all off by default for A/B testing):

1. **Length bucketing** (`--fast-bucket 2048|4096|step:N|geom|geom:2048:1.25|list:...`, `--fast-bucket-mask causal|explicit`): right-pads each sequence to a deterministic bucket length in `Replica.hidden` and `packing.hidden_batch` and slices back to `[:, :orig_len, :]` so padding tokens are excluded from `lm_head`, logprobs, loss, and gradients while Triton/FLA autotune tables and SDPA/cuDNN plans hit cached entries.
2. **Persistent shared NVMe compile/autotune caches & pre-warming** (`--fast-shared-cache`, `--fast-cache-dir /root/ts/cache/fast-shared`): shares `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` (with FX/autograd graph cache), `FLA_CACHE_DIR`, and a multi-process-safe disk-backed Triton/FLA `Autotuner` cache across trainer processes and epochs. Pre-warm all buckets once at node boot with `run_pod.py warm-train` (or `python -m tsarena.pod.fast.warm`).
3. **Elementwise fusions** (`--fast-fusion off|auto|liger|compile-blocks|compile-all`): applies Liger kernels when installed and supporting the model architecture (`qwen3_5`), otherwise falls back (`auto`) or explicitly applies regional `torch.compile(..., dynamic=False)` on MLP and RMSNorm blocks inside decoder layers (and optionally `token_scores` in `compile-all`), preserving `Replay` gradient checkpointing and `LoraLinear` paths.
4. **Full-attention backend selection** (`--fast-attn off|auto|flash_attention_2|flash_attention_3|sdpa_cudnn|sdpa_flash|sdpa_efficient|sdpa_math`): probes available backends and PyTorch's default SDPA choice, sets `attn_implementation` in `load_head`, and wraps `Replica.hidden`, `packing.hidden_batch`, and `Replay.backward` in `sdpa_kernel(...)` when forcing an SDPA backend.
5. **Persistent per-GPU trainer process** (`--persistent-trainers`): keeps one long-lived `train_wrap.py worker` per GPU slot across jobs, reusing the loaded frozen base head and resetting LoRA and Adam state between jobs.

Commands on the pod:

```sh
# Pre-warm all buckets once at node boot into shared local NVMe cache
/root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/run_pod.py warm-train \
  --base /root/liq/fleet/shared/cache/<base_hash> \
  --code /root/ts/runs/<run>/code \
  --gpu 0 --fast-bucket 2048 --min-len 2048 --max-len 45056 \
  --fast-cache-dir /root/ts/cache/fast-shared \
  --fast-fusion auto --fast-attn auto \
  --out /root/ts/bench/warm-2048.json

# Benchmark FIRST-pass (fresh process) score_old & train tok/s + LoRA parity vs baseline
/root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/run_pod.py bench-fast \
  --batch /root/ts/runs/<run>/batches/<seat> \
  --base /root/liq/fleet/shared/cache/<base_hash> \
  --contract /root/ts/runs/<run>/mining.json \
  --code /root/ts/runs/<run>/code \
  --gpus 0 --rows-limit 4 \
  --fast-bucket 2048 --fast-shared-cache --fast-fusion auto --fast-attn auto \
  --repeat --verify-parity \
  --out /root/ts/bench/fast-ab
```

#### Single-B300 A/B results (placeholder — fill after pod run on seat 197, Qwen3.5 hybrid, LoRA r16)

| Config | Flags | First-pass `score_old` (tok/s) | First-pass `train` (tok/s) | Repeat `score_old` (tok/s) | Repeat `train` (tok/s) | Peak VRAM (GiB) | Max \|Δ LoRA\| (2 rows) |
|---|---|---|---|---|---|---|---|
| Baseline (measured prior) | *(all off)* | 8.7k (full avg 13.6k) | 4.9k (full avg 6.4k) | 29.4k | 8.7k | TBD | 0 (ref) |
| + Bucketing (2048) | `--fast-bucket 2048` | TBD | TBD | TBD | TBD | TBD | TBD |
| + Bucketing (geom) | `--fast-bucket geom` | TBD | TBD | TBD | TBD | TBD | TBD |
| + Shared NVMe cache (cold) | `--fast-bucket 2048 --fast-shared-cache` | TBD | TBD | TBD | TBD | TBD | TBD |
| + Pre-warmed NVMe cache | `--fast-bucket 2048 --fast-shared-cache` *(after warm-train)* | TBD | TBD | TBD | TBD | TBD | TBD |
| + Fusion (`auto` / Liger / compile) | `+ --fast-fusion auto` | TBD | TBD | TBD | TBD | TBD | TBD |
| + Attention (`sdpa_cudnn` / FA) | `+ --fast-attn sdpa_cudnn` | TBD | TBD | TBD | TBD | TBD | TBD |
| + Persistent trainer | `+ --persistent-trainers` | TBD | TBD | TBD | TBD | TBD | TBD |

### Multi-GPU round-robin split imbalance (`group[i::n]`)

`v2` (`sn120_v2/gpu/train_job.py` and `staged.py`, left unmodified) sorts each minibatch descending by output token length (`-len(row["tokens"])`) and assigns rows to `n` data-parallel GPUs via stride round-robin `group[i::n]`. Because rows are sorted descending, GPU `0` always receives the longest row in every stride of `n` (`L[0], L[n], ...`) while GPU `n-1` always receives the shortest (`L[n-1], L[2n-1], ...`). For a minibatch of `m` rows with mean length `L_mean` and spread `L_max - L_min`:
- When `m >> n` (many rows per GPU, e.g. `minibatches=1..4` with 64–256 active rows on 2–4 GPUs), the worst-case token load ratio `max_gpu / mean_gpu` is bounded by `1 + (L_max - L_min) / ((m / n) * L_mean)`, typically ~1.03–1.15× (modest overhead).
- When `m ~ n` to `2n` (large `minibatches`, e.g. 16–64 minibatches on a 128-row batch with 4 GPUs → 2–8 rows per minibatch), GPU `0` holds the longest row while GPU `n-1` holds the shortest, producing `max_gpu / mean_gpu` of ~1.3–2.0× (and `max_gpu / min_gpu` up to 3–4×) per update, which limits multi-GPU scaling on high-minibatch seats.
- Note: real staged seat files under `/home/const` are not mounted in this dev container; run `bench-batches` and `tsarena.pod.run_pod.round_robin_imbalance(lengths, n_gpus)` on the pod/validator against the live `seats-e4` directory to measure exact per-seat ratios before choosing `--train-gpus-per-lora > 1` on high-minibatch batches.

## Boundary before live use

Without --dry-run the controller exits 2. It writes local run artifacts only under --out. The dry run spends pod time and reads public downloads. It makes no queue, ledger, crown, R2, website or chain updates. The private pod remains disposable. No automatic promotion, credential handling or production recovery is implemented.

Before live use, qualify memory, server startup, throughput, adapter parity, grading and fold hashes on the target node. Establish payment and complete admission checks, sampling policy, failure thresholds and reproducible adjudication. Add durable evidence, matching next fp32 master and bf16 lineage, verified publication, restart-safe queue/crown transitions and retention after durable confirmation. Require separate operator authorization for any live integration.
