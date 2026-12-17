"""Idempotent launcher-side vLLM 0.32.0 MoE-LoRA patches.

Workaround for vLLM 0.32.0 Blackwell bug where ``--enable-lora`` on
``Qwen3_5MoeForConditionalGeneration`` routes to ``TrtLlmBf16LoRAExperts``,
whose profile/dummy run fails at startup with:
  ``AssertionError: LoRA context must be set`` (``trtllm_lora_moe.py:246``).

Calling ``apply_vllm_moe_lora_patch()`` (invoked from ``boot.sh`` and
``run_pod.py``):
  1. Verifies ``vllm==0.32.0`` (fails loudly on unexpected version unless
     ``allow_missing=True`` for CPU-only environments).
  2. Patches ``vllm/model_executor/layers/fused_moe/oracle/unquantized.py``
     using an exact-match anchor inside ``_trtllm_bf16_lora_supported()``
     (fails loudly if the anchor is missing; idempotent on repeated calls).
  3. ``moe_vllm_env(king_spec, enable_lora)`` sets ``FORCE_TRITON_MOE_LORA=1``
     automatically ONLY when the king is MoE and ``--enable-lora`` is active,
     and is a complete no-op for the 9B dense king.

Also provides an optional experimental patch
(``apply_experimental_trtllm_dummy_lora_patch``, behind
``--experimental-trtllm-dummy-lora``) for the root cause in
``trtllm_lora_moe.py``: when ``self._lora_context is None`` (startup
profile/dummy run), routes to ``self.invoke_routed_moe(..., gemm1_lora_delta=None,
..., output=output)`` (the same base fast-path used when ``_batch_has_no_lora``).
Verified to boot on a live B300 with ``vllm==0.32.0``; throughput vs Triton
benchmarking is pending — see ``tsarena/VLLM_MOE_LORA_UPSTREAM_NOTE.md``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import sys
from pathlib import Path
from typing import Any

TARGET_VLLM_VERSION = "0.32.0"

UNQUANTIZED_REL = Path("vllm/model_executor/layers/fused_moe/oracle/unquantized.py")
UNQUANTIZED_MARKER = "# TSARENA_FORCE_TRITON_MOE_LORA_PATCH"
UNQUANTIZED_ANCHOR = "    return moe_config.intermediate_size_per_partition % 128 == 0\n"
UNQUANTIZED_REPLACEMENT = (
    f"    {UNQUANTIZED_MARKER}\n"
    "    import os\n"
    '    if os.environ.get("FORCE_TRITON_MOE_LORA"):\n'
    "        return False\n"
    + UNQUANTIZED_ANCHOR
)

TRTLLM_LORA_MOE_REL = Path("vllm/model_executor/layers/fused_moe/experts/trtllm_lora_moe.py")
TRTLLM_DUMMY_MARKER = "# TSARENA_EXPERIMENTAL_TRTLLM_DUMMY_LORA_PATCH"
TRTLLM_DUMMY_ANCHOR = (
    "        lora_context = self._lora_context\n"
    '        assert lora_context is not None, "LoRA context must be set"\n'
)
TRTLLM_DUMMY_REPLACEMENT = (
    "        lora_context = self._lora_context\n"
    f"        {TRTLLM_DUMMY_MARKER}\n"
    "        if lora_context is None:\n"
    "            self.invoke_routed_moe(\n"
    "                hidden_states=hidden_states,\n"
    "                w1=w1,\n"
    "                w2=w2,\n"
    "                topk_ids_and_weights=(topk_ids, topk_weights),\n"
    "                gemm1_lora_delta=None,\n"
    "                global_num_experts=global_num_experts,\n"
    "                a1q_scale=a1q_scale,\n"
    "                output=output,\n"
    "            )\n"
    "            return\n"
)


def _find_vllm_site_packages() -> Path | None:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        return None
    # spec.origin is <site-packages>/vllm/__init__.py
    return Path(spec.origin).resolve().parent.parent


def _installed_vllm_version() -> str | None:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def apply_vllm_moe_lora_patch(
    *,
    site_packages: Path | None = None,
    vllm_version: str | None = None,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Idempotently apply the ``FORCE_TRITON_MOE_LORA`` guard to vLLM 0.32.0.

    Raises:
        RuntimeError: if vLLM is not installed (unless ``allow_missing=True``),
            version != ``0.32.0``, target file is missing, or exact anchor is missing.
    """
    ver = vllm_version if vllm_version is not None else _installed_vllm_version()
    root = Path(site_packages) if site_packages is not None else _find_vllm_site_packages()

    if ver is None or root is None:
        if allow_missing:
            return {"status": "skipped", "reason": "vllm not installed"}
        raise RuntimeError(f"vllm=={TARGET_VLLM_VERSION} is not installed")

    if ver != TARGET_VLLM_VERSION:
        raise RuntimeError(
            f"vllm version mismatch: found {ver!r}, expected {TARGET_VLLM_VERSION!r}; "
            "refusing to apply exact-anchor MoE-LoRA patch"
        )

    target = root / UNQUANTIZED_REL
    if not target.is_file():
        raise RuntimeError(f"expected vLLM oracle file missing: {target}")

    src = target.read_text(encoding="utf-8")
    if UNQUANTIZED_MARKER in src:
        return {"status": "already_patched", "path": str(target), "vllm_version": ver}

    count = src.count(UNQUANTIZED_ANCHOR)
    if count != 1:
        raise RuntimeError(
            f"exact anchor match failed in {target}: expected 1 occurrence of "
            f"{UNQUANTIZED_ANCHOR.strip()!r}, found {count}"
        )

    patched = src.replace(UNQUANTIZED_ANCHOR, UNQUANTIZED_REPLACEMENT, 1)
    target.write_text(patched, encoding="utf-8")
    return {"status": "patched", "path": str(target), "vllm_version": ver}


def apply_experimental_trtllm_dummy_lora_patch(
    *,
    site_packages: Path | None = None,
    vllm_version: str | None = None,
) -> dict[str, Any]:
    """OPTIONAL experimental patch for ``TrtLlmBf16LoRAExperts`` dummy/profile run.

    Behind an explicit opt-in flag (``--experimental-trtllm-dummy-lora``).
    When ``self._lora_context is None`` during startup profile/dummy run, invokes
    ``self.invoke_routed_moe(..., gemm1_lora_delta=None, ..., output=output)``
    (the same base-path fast-path used when ``_batch_has_no_lora``) so ``output``
    is properly populated instead of raising ``AssertionError``.
    Verified boots on live B300 with ``vllm==0.32.0``; throughput vs Triton pending.
    """
    ver = vllm_version if vllm_version is not None else _installed_vllm_version()
    root = Path(site_packages) if site_packages is not None else _find_vllm_site_packages()
    if ver != TARGET_VLLM_VERSION or root is None:
        raise RuntimeError(f"expected vllm=={TARGET_VLLM_VERSION}, got {ver!r}")
    target = root / TRTLLM_LORA_MOE_REL
    if not target.is_file():
        raise RuntimeError(f"expected file missing: {target}")
    src = target.read_text(encoding="utf-8")
    if TRTLLM_DUMMY_MARKER in src:
        return {"status": "already_patched", "path": str(target), "vllm_version": ver}
    count = src.count(TRTLLM_DUMMY_ANCHOR)
    if count != 1:
        raise RuntimeError(
            f"exact anchor match failed in {target}: expected 1 occurrence of 2-line "
            f"lora_context anchor, found {count}"
        )
    patched = src.replace(TRTLLM_DUMMY_ANCHOR, TRTLLM_DUMMY_REPLACEMENT, 1)
    target.write_text(patched, encoding="utf-8")
    return {"status": "patched", "path": str(target), "vllm_version": ver}


def moe_vllm_env(king_spec: Any, *, enable_lora: bool) -> dict[str, str]:
    """Return extra vLLM server env vars for ``king_spec`` (no-op for 9B dense)."""
    if (
        enable_lora
        and king_spec is not None
        and getattr(king_spec, "is_moe", False)
        and getattr(king_spec, "needs_triton_moe_lora_workaround", False)
    ):
        return {"FORCE_TRITON_MOE_LORA": "1"}
    return {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Apply idempotent vLLM 0.32.0 MoE-LoRA patches.")
    p.add_argument("--allow-missing", action="store_true", help="Exit 0 if vLLM is not installed.")
    p.add_argument(
        "--experimental-trtllm-dummy-lora",
        action="store_true",
        help="Also apply the optional unbenchmarked TrtLlmBf16LoRAExperts dummy-run patch.",
    )
    a = p.parse_args(argv)
    res = apply_vllm_moe_lora_patch(allow_missing=a.allow_missing)
    print(f"[vllm_patches] triton-moe-lora: {res}")
    if a.experimental_trtllm_dummy_lora:
        res2 = apply_experimental_trtllm_dummy_lora_patch()
        print(f"[vllm_patches] experimental-trtllm-dummy-lora: {res2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
