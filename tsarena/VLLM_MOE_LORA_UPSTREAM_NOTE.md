# vLLM 0.32.0 `TrtLlmBf16LoRAExperts` Startup Crash & Upstream Fix Note

## Symptom
When serving `Qwen/Qwen3.6-35B-A3B` (`Qwen3_5MoeForConditionalGeneration`) on Blackwell (B300 / SM100) with `--enable-lora` on `vllm==0.32.0`:
1. `select_unquantized_moe_backend()` in `vllm/model_executor/layers/fused_moe/oracle/unquantized.py:236-246` checks `if moe_config.is_lora_enabled:` **before** the `--moe-backend` oracle loop, ignoring `--moe-backend triton`.
2. `_trtllm_bf16_lora_supported(moe_config)` returns `True` on Blackwell because `moe_intermediate_size = 512` is divisible by 128.
3. During engine startup, `ModelRunner.profile_run()` / `dummy_run()` executes a forward pass with synthetic tokens to measure peak activation memory **without** entering a LoRA execution context (no LoRA requests are scheduled yet).
4. `TrtLlmBf16LoRAExperts` (`vllm/model_executor/layers/fused_moe/experts/trtllm_lora_moe.py:246`) hits:
   ```python
   AssertionError: LoRA context must be set
   ```

## Production Workaround (Default)
`tsarena/tsarena/pod/vllm_patches.py` (invoked automatically from `boot.sh` and `run_pod.py`):
- Verifies `vllm==0.32.0`.
- Idempotently patches `_trtllm_bf16_lora_supported()` in `unquantized.py` with an exact-match anchor so `FORCE_TRITON_MOE_LORA=1` returns `False`, falling through to the Triton MoE-LoRA backend.
- `run_pod.py` sets `FORCE_TRITON_MOE_LORA=1` automatically when the king is MoE and `--enable-lora` is enabled (and is a complete no-op for the 9B dense king).

## Is There a Clean Upstream Fix?
**Yes.** There are two clean upstream fixes in vLLM:

1. **Preferred (in `ModelRunner.profile_run` / `dummy_run`)**:
   When `self.lora_config is not None`, activate a dummy LoRA context (zero-delta / dummy adapter mapping) around the startup profile/dummy forward pass. This both satisfies `TrtLlmBf16LoRAExperts`'s invariant and makes peak activation profiling reflect the true LoRA-enabled MoE kernel memory footprint rather than the base-only kernel.
2. **Minimal kernel-side guard (in `trtllm_lora_moe.py:246`, verified boots on B300)**:
   When `self._lora_context is None` (which happens during profile/dummy runs before any LoRA request is scheduled), invoke `self.invoke_routed_moe(..., gemm1_lora_delta=None, ..., output=output)` and `return` — the exact same base-path fast-path already used when `_batch_has_no_lora` — rather than raising `AssertionError`.

## Optional Experimental Patch & Live B300 Benchmark (Triton vs TRT-LLM)
`tsarena/tsarena/pod/vllm_patches.py` includes `apply_experimental_trtllm_dummy_lora_patch()` behind the explicit opt-in CLI flag `--experimental-trtllm-dummy-lora` (base-path fix in commit `ba6dbba1`).

### Measured on Live 1x B300 SXM6
**Test setup (measured):** 1x B300 SXM6 AC power-limited to 1001/1100 W, `vllm==0.32.0`, `Qwen/Qwen3.6-35B-A3B`, 8 hot-loaded `r=16` `attn+experts` LoRAs (1.8 GB each), 320 concurrent real SN120 math tasks, `max_tokens=32768`, MTP `k=2`, `fp8` KV cache, 387 s steady-state window after 90 s warmup.

| Backend | Steady tok/s (measured) | KV used mean / max (measured) | Preemptions (measured) | MTP accept (measured) | Startup (measured) | KV capacity tokens (measured) | Hot-load / adapter (measured) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Triton** (`FORCE_TRITON_MOE_LORA=1`, `TritonExperts`) | **11,059.5** | 62.2% / 73.7% | 0 | 0.847 | 242 s (warm caches) | 8,752,742 | 8.8–11.0 s |
| **TRT-LLM** (`TrtLlmBf16LoRAExperts`, `ba6dbba1`, `--experimental-trtllm-dummy-lora`) | **11,293.0** | 63.0% / 75.0% | 0 | 0.846 | 302 s (warm JIT; first boot ~16 min) | 8,688,844 | 8.9–11.3 s |

### Interpretation & Recommendation
- **Measured difference:** `+2.1%` throughput for TRT-LLM over Triton across a single run each, with **no variance estimate** (unmeasured run-to-run noise) — treat as a **tie**.
- **Correctness / parity (not yet measured):** All 72 TRT-LLM completions finished with `stop` and 0 errors, but output correctness against Triton was **not** compared and **logprob parity (TRT-LLM vs Triton) is NOT done**.
- **Recommendation:** Keep **Triton (`FORCE_TRITON_MOE_LORA=1`) as the default**; keep the TRT-LLM patch opt-in/experimental (`--experimental-trtllm-dummy-lora`).
- **Larger optimization lever (estimated / unbenchmarked):** Neither backend currently has a tuned MoE kernel config for `E=256, N=512` on B300 (vLLM logs `Using default MoE config` at startup). Tuning that MoE config for B300 is the larger expected throughput lever than switching between default-config Triton and TRT-LLM.
