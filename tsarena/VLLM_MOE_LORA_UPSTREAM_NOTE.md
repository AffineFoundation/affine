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

## Optional Experimental Patch (Verified Boots on B300; Throughput vs Triton Pending)
`tsarena/tsarena/pod/vllm_patches.py` includes `apply_experimental_trtllm_dummy_lora_patch()` behind the explicit opt-in CLI flag `--experimental-trtllm-dummy-lora`.
- **Status:** Verified on a live B300 with `vllm==0.32.0` (engine passed the startup profile run, selected `TrtLlmBf16LoRAExperts`, and reached `Application startup complete`).
- **Disabled by default; throughput vs Triton pending.** Once benchmarked on a live B300, the FlashInfer TRT-LLM BF16 LoRA kernel is the primary upside lever on the measured 0.56x MoE vs 9B multi-LoRA decode throughput ratio.
