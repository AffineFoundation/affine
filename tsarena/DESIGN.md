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
5. Batch compute size is measured in FLOPs / weighted tokens via `tsarena.budget.batch_flops(seat_dir, params)` (falling back to `train_cap.estimate_batch_tokens` when `budget.py` is absent). Training and eval GPU pools can be configured via `--train-gpus` and `--eval-gpus` (each defaults to `0..7`), and epochs support `N > 8` batches. `--train-schedule` selects among three schedulers:
   - `parallel-lpt`: one batch per GPU, longest-FLOPs-first; freed GPUs pull the next queued batch (`N > 8`), and once no batches remain immediately start their vLLM server and join the shared `EvalDispatcher` queue (no global barrier).
   - `serial-dp8`: each batch runs data-parallel across all `--train-gpus` one after another, longest-FLOPs-first.
   - `hybrid` (default): bin-packs by FLOPs, applying power-of-2 DP (`k ∈ {2, 4, 8}`) only to outlier batches whose FLOPs exceed `(total_flops / len(train_gpus)) * --dp-slack` (default `1.20`) when doing so reduces predicted makespan (accounting for `--dp-eff` default `0.85` per doubling and `--train-overhead-s` default `70` s), running the rest 1 per GPU; freed GPUs immediately transition to vLLM + eval once all training jobs are launched.
   `timings.json` records `train_plan` (per-seat `gpus`, `start`, `predicted`, `actual`, `flops`, `per_gpu_flops_s`, `achieved_single_gpu_flops`, `ideal_makespan_s = total_flops / (n_gpus * achieved_single_gpu_flops)`, and `makespan_vs_ideal`). Before starting any trainer or vLLM server on GPU `g`, `gpu_lock.GpuLockPool` takes an exclusive flock `/tmp/tsarena-gpu-<g>.lock` (held for the life of the process) and verifies no foreign `nvidia-smi --query-compute-apps` processes are running (waiting up to `--gpu-wait-s`, default `600` s). `--reuse-train DIR` reuses `DIR/train/<seat>/{lora,report.json}` when `status == "ok"`, skipping training. Trainer compile caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`) persist under `/root/ts/cache/train-gpu{i}`. With `--persistent-trainers`, each training GPU slot keeps one long-lived `train_wrap.py worker` process that caches the frozen head from `train_job.load_head`, skips repeat `warm_up`, and strips previous `LoraLinear` and `keep_one_graph` replay wrappers before each job for bit-identical adapters. `--force-pack` forces `pack=1` across arena training jobs. `train/SEAT` contains `log`, `progress.jsonl`, `report.json` and `lora/`. Only reports return.

   **Data-parallel (DP) equivalence**: In `v2` (`train_job.py` and `staged.py`), running a job across `k` GPUs via `CUDA_VISIBLE_DEVICES` produces the exact same optimizer updates as 1-GPU (up to floating-point addition order across shards): (a) `add_lora` seeds `torch.Generator().manual_seed(seed)` independently per replica, giving identical `lora_A` and zero `lora_B`; (b) `minibatches_of` shuffles `active` once on the main thread with `random.Random(seed)` / `stage_seed`, producing the exact same minibatch `group` regardless of `k`, before sharding `group[i::k]`; (c) every row divides its token-mean loss by `len(group)` (the total minibatch size, not the shard size), and replica gradients are summed into replica 0 (`mine.grad += theirs.grad.to(mine.device)`), yielding `(1/len(group)) * sum_{r in group} grad(L_r)`; (d) `clip_grad_norm_`, `set_lr`, and `Adam.step()` execute once on replica 0 and broadcast updated weights to all other replicas. Verify on real hardware with `run_pod.py bench-train ... --gpus 0,1 --rows-limit 4 --dp-check`.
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
| wall time | --train-cap-min defaults to 20 min on 1 B300 (pre-checked + hard kill) | Avoid a single straggler blocking the epoch |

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
3. **Profile training on 1 GPU** — profiles `score_old` and one `train_rows` call over `--rows` active rows with `torch.profiler` (CPU + CUDA, `record_shapes=False`), reporting TF32 settings, `config._attn_implementation`, FLA `chunk_gated_delta_rule` / `causal_conv1d` usage, tokens/s, per-component CUDA shares, top-40 ops (`profile.txt`), `summary.json`, and Chrome traces:
   ```sh
   /root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/profile_train.py \
     --batch /root/ts/runs/<run>/batches/<seat> \
     --base /root/liq/fleet/shared/cache/<base_hash> \
     --contract /root/ts/runs/<run>/mining.json \
     --code /root/ts/runs/<run>/code \
     --gpu 0 \
     --rows 4 \
     --out /root/ts/prof/<seat>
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

4. **Verify 1-GPU vs DP2 weight equivalence (`--dp-check`)** — trains one small real batch on 1 GPU and on 2 GPUs and reports `max |delta|` and `mean |delta|` of LoRA weights in `dp_check.json`:
   ```sh
   /root/liq/venv/bin/python -u /root/ts/code/tsarena/tsarena/pod/run_pod.py bench-train \
     --batch /root/ts/runs/<run>/batches/<seat> \
     --base /root/liq/fleet/shared/cache/<base_hash> \
     --contract /root/ts/runs/<run>/mining.json \
     --code /root/ts/runs/<run>/code \
     --gpus 0,1 \
     --rows-limit 4 \
     --dp-check \
     --out /root/ts/bench/dp-check
   ```
5. **Print 1×B300 training cap table** — shows max active tokens fitting in 10 / 15 / 20 / 30 min under measured `score_old` and `train` rates:
   ```sh
   python3.12 tsarena/tsarena/pod/run_pod.py cap-table \
     --est-score-tok-s 13600 --est-train-tok-s 6400 --train-overhead-s 70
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

## Adaptive sampling

The canonical crowning mechanism lives in `tsarena/tsarena/duel.py` (pure Python, stdlib only). `rating.py` retains TrueSkill only as an optional leaderboard field; `epoch.py` crowns via `duel.paired_advantage_winner`.

1. **Discordant pairs only.** Surviving models in a wave answer the exact same `(task_id, seed)` pairs. A both-right `(1, 1)` or both-wrong `(0, 0)` outcome is a draw and carries zero information; only discordant pairs `(1, 0)` and `(0, 1)` enter the likelihood, elimination bounds, and stopping rule.
2. **Posterior & TTTS allocation.** `bt_laplace` fits a regularized discordant-only Bradley-Terry MAP $\hat\theta$ via Newton-Raphson and computes the task-clustered Godambe sandwich covariance $\Sigma = H^{-1}(\lambda I + \sum_t g_t g_t^\top) H^{-1}$ so shared answers on the same task do not artificially shrink posterior variance. After `min_waves` warmup waves (default 2), each wave of `wave_size` tasks (default 64, sized to fill all 8 GPUs) uses Top-Two Thompson Sampling (TTTS) over surviving batch players to focus generation on the sampled leader, sampled challenger, empirical leader, LUCB most-threatening challenger, and any contender still close in top-2 posterior frequency. `base` remains a reference player only (never crowned, never the leader for elimination).
3. **LUCB elimination & anytime-valid GLR stop.** Against the empirical batch leader $L$, each surviving contender $c$ is scored by the exact Beta(1, 1) mixture sequential log-likelihood ratio over discordant counts $(w_{L,c}, w_{c,L})$:
   $$\Lambda_{L,c} = n \log 2 + \mathrm{lgamma}(w_{L,c}+1) + \mathrm{lgamma}(w_{c,L}+1) - \mathrm{lgamma}(n+2), \quad n = w_{L,c} + w_{c,L}.$$
   By Ville's inequality, $P_{H_0}(\exists n \ge 1 : \Lambda_{L,c} \ge \log((M-1)/\delta)) \le \delta/(M-1)$ for all $n \ge 1$. Contenders crossing this threshold (paired advantage confidently below 0; KL-LUCB upper bound $< 0.5$) are retired and their LoRAs can be unloaded. The epoch stops early (`glr_stop`) once `waves >= min_waves` and every surviving contender is separated at error $\delta$ (default 0.05), or at the max task budget $K$ (default 1024).
4. **Split-the-field task selection.** Candidate tasks unanswered by the wave's players are ranked by $4r(1-r)$ using solve rates estimated from prior metadata or non-wave players (keeping selection symmetric and unbiased between wave players), skipping tasks that look all-solve or none-solve.
5. **Large pools ($N > 8$).** When more than 8 batches enter an epoch, `DuelScheduler` starts with successive-halving wave(s) (all surviving batches + `base`, keeping the top $\max(8, \lceil N/2 \rceil)$ by discordant BT MAP) before entering the TTTS + LUCB + GLR duel phase.

### Simulation results (`K=1024`, `wave_size=64`, `delta=0.05`, `min_waves=2`, 500 epochs)

```sh
python3.12 -B -m tsarena.sim --suite --epochs 500 --k 1024 --workers 8 --seed 0
```

| Scenario | Accuracies (`base`, batches...) | Mean gens / Full | Saved | P(duel correct) | P(full correct) | Agree w/ full |
|---|---|---:|---:|---:|---:|---:|
| `close-9` (N=8) | `0.60`, `0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67` | 6574.2 / 9216 | 28.7% | 0.596 | 0.602 | 0.914 |
| `spread-9` (N=8) | `0.55`, `0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.66, 0.70` | 4860.2 / 9216 | 47.3% | 0.962 | 0.964 | 0.978 |
| `batch-16` (N=16) | `0.55`, `0.500, 0.512, ..., 0.680` | 6927.4 / 17408 | 60.2% | 0.584 | 0.610 | 0.816 |

### Replaying finished runs

```sh
python3.12 -B -m tsarena.replay runs/dryrun-e4-01/outcomes.jsonl --bootstrap 200 --splits 200
```

Reports generations and output-token-proportional GPU-minutes to crown vs full `players × K`, agreement with full-data argmax of paired advantage, 200 random-order bootstrap winner-flip rate, and 200 split-half stability.

### Wiring into `run_pod.py`

Two integration surfaces are provided in `tsarena.duel`:

- **Saturating work-queue adapter (`DuelRequestSource`)** — for `run_pod.py`'s shared work queue keeping each vLLM server's in-flight count at target `S`:
  1. Construct `src = DuelRequestSource(sched, task_seeds=..., wave_requests=S, on_retire=schedule_unload)`.
  2. Whenever in-flight drops below `S` and `not src.done()`, call `src.pull(S - in_flight)` to get `(task_id, seed, player)` tuples. `pull()` prefetches the next wave before stragglers drain, keeps wave size in requests constant (`~wave_requests`) as contenders shrink, and issues every task to all current survivors + `base` with the same seed.
  3. As each request finishes grading, call `src.record(outcome)` for incremental posterior updates; `on_retire(retired_players)` triggers `POST http://127.0.0.1:{8100 + g}/v1/unload_lora_adapter` with `{"lora_name": p}` on all 8 servers and prunes unsent queued requests for retired LoRAs.
  4. Simulate/replay saturating dispatch with `python3.12 -B -m tsarena.sim --suite --saturating --slots 128` or `python3.12 -B -m tsarena.replay outcomes.jsonl --saturating --slots 64` (achieves `idle_slot_fraction = 0.0000` until stop/budget exhaustion).
- **Wave-barrier helper (`run_duel_waves`)** — for synchronous wave-by-wave execution: `await run_duel_waves(sched, run_wave, on_retire=on_retire, on_wave=log_wave)`.

## Epoch Pipeline

Goal: eliminate every non-eval bottleneck around the fixed ~30 min multi-LoRA vLLM eval on 8×B300 so an epoch approaches `train + eval` with near-zero handoff dead time.

### Stage Overlap Graph

```text
Lane                Epoch E                                                      Epoch E+1
──────────────────  ───────────────────────────────────────────────────────────  ─────────────────────────
CPU / Network       [prestage+tokenize E+1 paid batches (during E eval)] ──────► ready at E+1 t=0 (0 s)
                    [R2 upload + crown journal E-1 (AsyncCrownPublisher)]        [R2 upload + journal E]

GPU 0..5 (short)    [train LoRAs (recompute=auto, fusion=auto, workers/gpu=K)]
                     └─► done early ─► [start/wake vLLM + eval finished LoRAs under --priority task]
GPU 6..7 (tail)     [train longest LoRA tail ─────────────────►]
                                                                └─► hot-load LoRA + join eval pool
All 8 GPUs (eval)   ◄────────── multi-LoRA vLLM eval (~30 min, task-priority) ──────────────► [crown E]
                                                                                                  │
Crown handoff       [vLLM POST /sleep?level=2 (frees VRAM)]                                       │
 (GPU 0 + all 8)     ├─► GPU 0: shard-parallel merge_lora_to_dir (fixed-order-v1, ~5–15 s)        │
                     ├─► persistent trainer: merge_resident(model, winner_lora) (< 1 s, no 18 GB reload)
                     ├─► vLLM: wake_up(weights) -> collective_rpc(reload_weights_from_dir) -> wake_up(kv)
                     └─► AsyncCrownPublisher.submit(artifact) (< 1 ms, R2 upload + journal in background)
                                                                                                  ▼
                                                                                 [Epoch E+1 train starts]
```

### Overlap Rules & Guarantees

1. **Prestage + tokenize next epoch during eval (CPU lane, 0 s critical path).** While GPUs run Epoch $E$ evaluation (~30 min), CPU workers pull paid batches for Epoch $E+1$, verify canonical SHA-256 / admission, and pre-tokenize rows (`train_job.encode`) into local NVMe staging. Epoch $E+1$ trainers start immediately without waiting 3–26 s/seat for load + tokenize.
2. **Train tail overlaps eval start under `--priority task`.** With `parallel-lpt` / `hybrid` scheduling and no global train→eval barrier, GPUs that finish shorter seats first immediately bring up (or wake) vLLM and begin evaluating `base` + finished LoRAs under `--priority task` so paired-complete tasks finish promptly while straggler GPUs finish training the longest 1–2 LoRAs.
3. **Faster single-GPU training (all opt-in flags, default OFF):**
   - `--recompute auto` (`tsarena/pod/fast/recompute.py`): skips `Replay` activation recompute whenever the bucket's estimated activation footprint fits in free VRAM (e.g., `T <= 32k` on B300 288 GiB, `T <= 16k` on B200 183 GiB), with automatic per-call CUDA OOM fallback to `Replay`. Eliminates ~1 full forward pass per training step.
   - `--fast-fusion auto` (`tsarena/pod/fast/fusion.py`): activates Liger RMSNorm/SwiGLU/RoPE when installed (`pip install --no-deps liger-kernel` so `torch` is never modified), or falls back automatically to built-in Triton fused SiLU\*Mul + regional `torch.compile` + small-chunk (`512`) fused `lm_head -> logprob` that never materialises full `[T, 248k]` logits for either `score_old` or `train`. Every executed kernel is counted in `fast_meta.json` under `fusion.kernels_ran`.
   - `--fast-varlen-pack` (`tsarena/pod/fast/varlen_pack.py`): concatenates short rows into `[1, sum(L_i)]` with per-doc `position_ids`, `cu_seqlens` (for FLA linear attention + FlashAttn2), and 4D block-diagonal causal mask, safely falling back if a hybrid model's linear-attention layer lacks `cu_seqlens` wiring.
   - `train-many --workers-per-gpu K` (`run_pod.py`): runs `K` LoRA trainers concurrently on one GPU for small batches (auto-splitting `TSARENA_TRAIN_FRAC`), with peak/per-GPU concurrency telemetry in `train-many.json`.
4. **GPU merge while vLLM sleeps + resident trainer update (`tsarena/pipeline/merge.py`).** At crown time, vLLM enters `POST /sleep?level=2` (releasing weight + KV VRAM). GPU 0 immediately runs shard-parallel `merge_lora_to_dir` (overlapped shard read, fp32 `W += scale * B @ A` -> bf16 cast with `fixed-order-v1` bit-identical to `sn120_v2.fold_kernel.replay_fold`, overlapped shard write + streaming SHA-256, preserving the exact `base_hash` manifest digest). Persistent trainers apply `merge_resident(model, winner_lora)` in-place (< 1 s) instead of reloading 18 GB from disk.
5. **Fast vLLM king swap (`tsarena/pipeline/handoff.py`).** Once the merged safetensors directory is on NVMe, `swap_king(..., method="auto")` runs `wake_up(tags=weights)` -> `collective_rpc("reload_weights_from_dir", [new_dir])` (`TsarenaWeightReloader`) -> `wake_up(tags=kv_cache)`, keeping compiled CUDA graphs and LoRA slots intact; if sleep/RPC is unavailable, it falls back automatically to `warm_restart` using persistent `VLLM_CACHE_ROOT` / `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`.
6. **Async R2 publish off the critical path (`AsyncCrownPublisher`).** Instead of blocking next-epoch start for ~877 s (487 s R2 uploads + journal), `AsyncCrownPublisher.submit(artifact)` atomically writes a local crash-recovery intent file and returns in < 1 ms while background workers upload shards to R2 with retries and append the crown journal.

### 1-GPU Benchmark Commands (e.g. 1× B200 / B300)

```sh
# 1. Shard-parallel GPU merge benchmark (prints per-phase JSON + base_hash)
python -m tsarena.pipeline.merge \
  --base /path/to/base --lora /path/to/lora --out /tmp/merged_king \
  --kernel fixed-order-v1 --device cuda:0 --overwrite

# 2. vLLM king handoff benchmark: cold vs warm vs sleep+reload (prints per-path seconds JSON)
python -m tsarena.pipeline.handoff \
  --base /path/to/base --new-base /tmp/merged_king \
  --gpu 0 --port 8120 --methods all --cache-dir /tmp/swap-cache

# 3. Single-GPU trainer speed A/B (recompute=auto + fusion=auto + geom buckets + shared cache)
python tsarena/tsarena/pod/run_pod.py bench-train \
  --base /path/to/base --contract /path/to/contract.json --seat /path/to/seat \
  --out /tmp/bench-fast --gpus 0 --fast-bucket geom --fast-shared-cache \
  --recompute auto --fast-fusion auto
```

## Boundary before live use

Without --dry-run the controller exits 2. It writes local run artifacts only under --out. The dry run spends pod time and reads public downloads. It makes no queue, ledger, crown, R2, website or chain updates. The private pod remains disposable. No automatic promotion, credential handling or production recovery is implemented.

Before live use, qualify memory, server startup, throughput, adapter parity, grading and fold hashes on the target node. Establish payment and complete admission checks, sampling policy, failure thresholds and reproducible adjudication. Add durable evidence, matching next fp32 master and bf16 lineage, verified publication, restart-safe queue/crown transitions and retention after durable confirmation. Require separate operator authorization for any live integration.
