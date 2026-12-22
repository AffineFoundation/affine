# SN120 Run 2 Epoch Speedup Design & Measurements (Epoch 5+)

**Date:** 2026-12-22 02:45 UTC (2026-12-21 20:45 local)
**Model:** `Qwen/Qwen4-35B-A3B` (math only, Run 2)
**Goal:** Cut SN120 epochs from ~3.8h (4,000 tasks, K=8, 200-min seat limit) to **1–2 hours open-to-close** (target ~75–90 min, hard close <= 115 min) starting with Epoch 5 tonight.

---

## 1. Live Epoch 4 Measurements (Real Bottlenecks)

### 1.1 Where the Time Goes
| Stage | Measured Epoch 4 (4,000 tasks, K=8) | Root Cause |
|---|---:|---|
| Eval pod cold onboarding | **14–34 min** (eval-279: 14m, eval-282: 25m, eval-281: 34m, eval-283: 30m) | Downloading ~110 GB Qwen4 base+master + pulling `vllm/vllm-openai:qwen4` + grader probe. Cannot fit inside a 15–20 min start window unless pods carry across epochs. |
| Per-seat CPU setup before GPU use | **17+ min at 0% GPU** (02:25Z -> 02:42Z) | Every seat independently reads & single-core sha256-hashes ~110 GB of base + fp32 master on encrypted `/root` (`/lium-cipher`, ~115 MB/s vs local `/tmp` overlay ~910 MB/s), then hits unauthenticated HF Hub (`Fetching 12 files`). |
| Live Epoch 4 training blocker discovered | **0% GPU after 17 min** (seat 364 crashed at 02:42Z) | `train_job.py:212 load_head()` raised `InfraError: this transformers version does not have the model class of the head` (`qwen4_moe`) in `/root/liq/venv`. *(Epoch 4 left untouched per limits; reported to launch worker.)* |
| King bank (`4894835e-e0004-s4000-k8`) | **~195 min (~3.25h)** projected on 8×B300 (15,057/32,000 at 02:35Z; 368 req/min early -> 133–183 req/min steady) | Two causes: (1) **Mean length rises** from 5.2k tok (early short completions) to **~20k tok steady-state** (p50 10.9k, p75 27.1k, p90 45.3k, p99 63.7k, max 65,536). (2) **Severe KV-cache preemption thrashing**: `bank_burst.py` sends `--cap 320`/GPU vs vLLM's ~177 full-length KV capacity -> **99.93% KV usage**, 37–65 waiting, **7,509 preemptions on GPU 0 alone**, repeated `engine suspect after 5 consecutive failures`. |
| King bank raw vs effective decode | **15,135 tok/s/GPU raw** vs **7,660 tok/s/GPU effective** | GPU 0 generated 82.47M tokens in 5,449s (MTP-3 acceptance **62.8%**, ~2.88 tok/step, 100% GPU util, 1,065 W), but all 8 GPUs wrote only 250.09M tokens to `out.jsonl` -> **>60% of GPU decode work wasted on KV preemption recomputation**. |
| Challenger generation (1×B300, 4,000 tasks) | **~130–175 min** projected (80M tokens/seat) | Even with zero preemptions at 12,000 tok/s/GPU, 4,000 × 20k = 80M tokens takes **111 min** of pure generation; at thrashing rate (7.7k tok/s) it takes **174 min**. Incompatible with a 1–2h epoch. |
| Grading (`math_grader.grade`) | **23.5 rows/s single-process** (~45s for 1,063 rows; **< 10s** on 16–32 cores) | Not a bottleneck when parallelized; a few complex sympy expressions take ~5–10s each. |

### 1.2 Answer-Length Distribution & Cap Test (Real Epoch 4 Qwen4 Data, 1,041 Graded Rows, 250 Tasks)
- Overall pass rate (first ~50% of bank): **75.60%**, mean **18,409 tokens**.
- Accuracy by token bucket:
  - `0–8k`: 40.8% of rows, 64.5% pass, 7.3% of tokens
  - `8–16k`: 17.0% of rows, 87.6% pass, 11.0% of tokens
  - `16–24k`: 11.5% of rows, 81.7% pass, 12.8% of tokens
  - `24–32k`: 9.7% of rows, 82.2% pass, 15.1% of tokens
  - `32–48k`: 12.4% of rows, **82.2% pass**, 27.4% of tokens
  - `48–65k`: 8.3% of rows, **82.6% pass**, 25.4% of tokens
  - `>=65535/cap`: 0.3% of rows, 0.0% pass, 1.0% of tokens
- **Cap verdict**: Lowering `max_output_tokens` from 65,536 to 32,768 saves only **16.5%** of tokens while destroying **17.00 pp** of pass rate (22.5% of all passes); 49,152 saves **3.6%** of tokens while losing **6.82 pp**. **Keep `max_output_tokens = 65536`** — capping biases scores heavily against long-reasoning math solutions.

---

## 2. Live Epoch 4 Path vs Prior Neon / tsarena Optimizations

| Optimization (from `/workspace/sn120-tsarena/`) | Live Epoch 4 Status | Notes & Qwen4 Applicability |
|---|---|---|
| Compiled `causal-conv1d` & `fla` kernels | **Not applicable / check** | Qwen3.5-9B used hybrid linear attention; Qwen4-35B-A3B is `qwen4_moe` (MLA + sparse indexer). Verify FlashInfer/Triton kernels on Qwen4 training env. |
| Batched training & old-policy scoring (`pack=1`) | **Missing** (`recipe.pack: 0`, row-by-row `score_old`) | Safe to enable packed micro-batches in trainer after Qwen4 `transformers` fix; saves ~10–15 min/seat on large batches. |
| 1 training job per GPU, longest-jobs-first (DP-LPT) | **Missing** (1 seat = 1 GPU, unsorted) | Currently 27 seats on 30 GPUs; largest batch sets epoch tail. LPT dispatch + DP split for huge batches saves tail latency. |
| Overlap training with eval (generate as soon as LoRA ready) | **Partial** (seats are independent processes, so fast seats start vLLM early, but each seat blocks on its own 17m setup + train + merge + boot) | Shared multi-LoRA servers allow instant eval overlap without per-seat vLLM cold boot. |
| Multi-LoRA hot-loading on shared servers (8–16 LoRAs/GPU) | **Missing** (`eval_merged: True`, 1 full merged 35B model per GPU) | High upside (eliminates per-seat 3.7m merge + 4–8m vLLM cold boot + lets >30 batches run on 16–30 GPUs), **but** requires Qwen4-35B-A3B merged-vs-LoRA logprob parity verification first (not yet measured on Qwen4). |
| Resident warm trainer & vLLM servers | **Missing** (cold process per seat; 6–8m vLLM boot) | Huge win (saves ~6–8 min/seat + avoids 14–34m pod onboarding when nodes carry across epochs). |
| Fast king swap by sleep+reload (21.8s vs 247.5s restart) | **Missing** (full server restart) | Saves ~3.8 min on king-ref when king changes; stage for post-Epoch 5. |
| MTP + quantized KV + tuned concurrency | **Partial** (MTP-3 + nvfp4 KV **USED**; concurrency **BROKEN** at `--cap 320`) | MTP-3 (62.8% accept) + nvfp4 KV are active and fast (15.1k raw tok/s/GPU), **but** `--cap 320` overflows KV cache (99.93%, 7,509 preemptions). **Fixing to `--cap 192` tonight recovers >60% wasted GPU decode.** |
| Local disk (`/tmp` overlay / `/dev/shm`) vs encrypted `/root` | **Missing** (everything runs on `/lium-cipher` `/root`, ~115 MB/s) | Moving verified cache & merge scratch to local NVMe `/tmp` (~910 MB/s) or `/dev/shm` (1.2 TB RAM!) cuts setup from **17 min -> <2 min** and merge from 466s -> ~225s. |
| Once-per-machine parallel sha256 verification | **Missing** (every seat re-hashes 110 GB single-core) | Same cryptographic integrity guarantee; cuts 17 min CPU idle to <1 min. |
| Adaptive wave sampling / early retirement (duel.py / TTTS / LUCB) | **Missing** (full fixed draw, `no_early_stop=True`) | **Rule-change caution**: early retirement biases per-epoch `delta` estimates and interacts with `trust_window=8` accumulation. Do **not** enable without explicit approval. |

---

## 3. Scoring Analysis & Statistical Tradeoff

### 3.1 How Multi-Round Scoring Works (`score.py` & `trust_payout.py`)
- **Crowning (`crown_bar = "positive_delta"`) is SINGLE-EPOCH**: `delta_{i,e} = score_{i,e} - score_{king,e} > 0`. Multi-round scoring does **NOT** protect the crown/merge decision — one noisy epoch with `delta > 0` crowns and merges that LoRA into the live king.
- **Payout (`trust_window = 8`, `delta_target = 0.005`, `kings_window = 5`, `max_miner_emission = 0.10`) is MULTI-ROUND**: `T_i = clip(sum_{t=e-7}^{e} delta_{i,t} / (8 * 0.005), 0.0, 1.0)`. Missed epochs contribute 0; negative deltas subtract. Each of the last 5 crown slots pays `(1/5) * T_winner * max_miner_emission`; remainder burns to UID 0.
- **Hardcoding check**: Neither `open_epoch.py`, `close_epoch.py`, `score.py`, nor `trust_payout.py` hardcodes `4000` or `K=8`. Only `epoch_config.json` (`n_tasks`, `ref_K`, `ref_prepare_cmd` `KB_K=8`, `seat_minutes`) and `start_window.json` (`start_window_minutes`, `epoch_close_grace_min`) control them.

### 3.2 Tradeoff Table (Real Epoch 4 Qwen4 `mean p_i(1-p_i) = 0.0739`)
*Data limit:* Estimated from 240 tasks (1,041 rows) in the first ~50% of Epoch 4's kingbank (slightly biased toward shorter/easier tasks). If full-bank `mean p_i(1-p_i)` rises to ~0.09–0.11, SE values scale by `1.10x–1.22x`.

| `n_tasks` | `K` | `SE_1ep` (pp) | `SE_8ep` (pp) | Power +0.5pp | Power +1.0pp | Power +1.5pp | Power +2.0pp | FCR (`delta>0`, M=27) | `E[noise delta]` (pp) | Est. Bank (8×B300, cap 192) | Est. Seat Gen (1×B300, cap 192) | Est. Total Epoch | Est. Cost (@$230/h) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 4 | 1.359 | 0.481 | 64.4% | 76.9% | 86.5% | 92.9% | 99.9% | +2.44 | ~9 min | ~14 min | ~45 min | ~$170 |
| 1,000 | 4 | 0.961 | 0.340 | 69.9% | 85.1% | 94.1% | 98.1% | 99.9% | +1.73 | ~17 min | ~28 min | ~60 min | ~$230 |
| **1,500** | **4** | **0.785** | **0.277** | **73.8%** | **89.9%** | **97.2%** | **99.5%** | **99.9%** | **+1.41** | **~25 min** | **~42 min** | **~75–90 min** | **~$320** |
| 1,500 | 8 | 0.744 | 0.263 | 74.9% | 91.0% | 97.8% | 99.6% | 100.0% | +1.40 | ~50 min | ~42 min | ~75–90 min | ~$320 |
| 2,000 | 4 | 0.680 | 0.240 | 76.9% | 92.9% | 98.6% | 99.8% | 99.9% | +1.22 | ~33 min | ~56 min | ~95–115 min | ~$400 |
| 4,000 (old) | 8 | 0.456 | 0.161 | 86.4% | 98.6% | 99.9% | 100.0% | 100.0% | +0.86 | ~195 min* | ~111–174 min | ~225 min | ~$870 |

**Old 4,000×8 bank time is at thrashing `--cap 320`; with `--cap 192` it would be ~130 min.*

### 3.3 Critical Finding on `crown_bar: "positive_delta"` (Proposed Fix — NOT Changed)
- Under `delta > 0` with `M = 27` null challengers, **False-Crown Rate is 99.9%–100.0% at EVERY `n_tasks`** (scale-invariant in `N`, because `max(27 N(0,1)) > N(0, 1/K)` happens 99.9% of the time).
- Shrinking `n_tasks` from 4,000 -> 1,500 does not change FCR (already ~100%), but raises the expected noisy winning delta from `+0.86 pp` to `+1.41 pp` (raising 1-epoch noisy `T_i` from 0.22 to 0.35 before subsequent epochs pull it back down).
- **Proposed fix for Jacob/parent approval**: Switch `crown_bar` to `bonferroni` (already built into `score.py`, `fwer=0.1` -> `z >= 2.68`, FCR <= 10%) or a modest z-floor (`z >= 1.5`, FCR ~15% at M=27 while keeping >75% power at +2.0 pp). Not applied here because Jacob only authorized task count and speed work.

---

## 4. Chosen Epoch 5 Numbers

| Parameter | Old (Epoch 4) | New (Epoch 5+) | Why |
|---|---:|---:|---|
| `n_tasks` | 4,000 | **1,500** | 2.67× faster generation (~42 min/seat), `SE_8ep = 0.277 pp` (< `delta_target = 0.50 pp`), 89.9% power at +1.0 pp. |
| `ref_K` & `KB_K` | 8 | **4** | Cuts king bank work in **half** (6,000 rows, ~25 min on 8×B300) for only +5.4% SE penalty. |
| `bank_burst --cap` | 320 | **192** | Eliminates 7,509 KV-cache preemptions/GPU; recovers >60% wasted decode throughput. |
| `seat_minutes` | 200 | **95** | Fits 15–20m train + 42–56m gen + overhead with margin; guarantees <=2h epoch. |
| `start_window_minutes` | 20 | **15** | Warm pods carry across epochs; 15 min gives buffer without wasting epoch budget. |
| `epoch_close_grace_min` | 5 | **5** | Unchanged. |
| **Hard close ceiling** | **225 min (3h 45m)** | **115 min (1h 55m)** | Strictly under 2 hours open-to-close; expected **~75–90 min**. |
| `draw` | `fresh_per_epoch` | `fresh_per_epoch` | Unchanged — random and unpredictable to miners. |

---

## 5. Ranked Speedups (Minutes Saved & Risk)

| Rank | Optimization | Minutes Saved / Epoch | Risk | Status |
|---:|---|---:|---|---|
| 1 | Reduce draw `4000×8` -> `1500×4` | **~85–130 min** | Low (SE 0.46 -> 0.79 pp; 8-ep SE 0.28 pp) | **Staged for Epoch 5** |
| 2 | Tune `bank_burst --cap 320 -> 192` (and challenger cap) | **~50–70 min** (recovers >60% wasted decode) | Very Low (same sampling params, zero preemptions) | **Staged for Epoch 5** |
| 3 | Carry warm eval pods across epochs (no cold rental at open) | **~14–34 min** | Low (already supported by `EPOCH_NEXT_READY`) | **Operational rule** |
| 4 | Once-per-machine parallel sha256 + local `/tmp` cache (off `/lium-cipher`) | **~15 min** (17m -> <2m) | Low (identical sha256 digest check) | **Proposed / next code PR** |
| 5 | Overlap king bank build with intake / pre-warm king-ref before open | **~5–10 min** (removes king-ref boot from critical path) | Low | **Proposed** |
| 6 | Multi-LoRA hot-loading on shared warm vLLM servers (8 LoRAs/GPU) | **~10–15 min** (drops per-seat merge + cold boot) | Medium (needs Qwen4 merged-vs-LoRA logprob parity check) | **Proposed (verify parity first)** |
| 7 | Packed micro-batch training (`pack=1`) + DP-LPT scheduling | **~5–15 min** on large batches | Low-Medium | **Proposed (after Qwen4 trainer env fix)** |
| 8 | Fast king swap via vLLM sleep+reload (21.8s vs 247.5s) | **~3.8 min** on king change | Low-Medium | **Proposed** |

---

## 6. Pipeline Overlap & Automatic Stall Detection Table

### What Currently Runs Sequentially vs Can Overlap
- **Pod onboarding -> Epoch open**: Carry warm pods across epochs instead of renting after open.
- **Per-seat setup (17m) -> Training -> Merge -> vLLM boot -> Generation**: Verify base/master once per machine before open; overlap grading with generation (already streams in `runner.py`, keep parallelized).
- **King bank generation -> Challenger evals**: Already concurrent; with `1500×4` + `--cap 192`, bank finishes in ~25 min while challengers are still generating (never on critical path).

### Stall Detection Contract (Every Pipeline Stage)
| Stage | Progress Signal | Max Quiet Time | Auto-Action on Breach |
|---|---|---:|---|
| Pod onboarding | `boot_done` file / SSH + GPU probe | **20 min** | Mark pod failed, replace node |
| Seat setup / cache verify | `runner.log` / `fetch` / `store` dir mtime | **5 min** (once fixed; 12 min current) | Alert + kill stuck seat |
| Training (`score_old` + update) | `train/*.log` step/loss line or GPU util > 20% | **5 min** at 0% GPU / **10 min** no log | Kill seat as `infra` / alert if all seats fail (catches env bugs like `qwen4_moe` in 5 min!) |
| Merge | `merged-candidates/` file growth | **8 min** | Kill seat as `infra` |
| vLLM server boot | `vllm-*.log` growth -> `/health 200` | **10 min** | Restart server once, then fail seat |
| Challenger generation | `live.json` `n_scored` / `outcomes` count | **10 min** (currently 30m in `seat_guard`) | `seat_guard` trims seat as `stalled` |
| King bank (`bank_burst`) | `epoch-NNNN.refs.json` `rows_done` increasing | **5 min** | Restart `bank_burst` / inspect KV preemptions |
| Grading (`kb_grade`) | `bank.json` written after `out.jsonl` complete | **5 min** | Retry once, alert if `KB_MAX_ERR` tripped |
| Epoch close & crown | `epoch-NNNN.json` `status == closed` + `crown-plan.json` | **5 min** after all seats terminal + refs validated | Alert + retry `close_epoch.py` |
