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

Also provides an optional, unbenchmarked experimental patch
(``apply_experimental_trtllm_dummy_lora_patch``, behind
``--experimental-trtllm-dummy-lora``) for the root cause in
``trtllm_lora_moe.py`` — see ``tsarena/VLLM_MOE_LORA_UPSTREAM_NOTE.md``.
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
TRTLLM_DUMMY_ANCHOR = 'assert lora_ctx is not None, "LoRA context must be set"'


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
    """OPTIONAL, UNBENCHMARKED patch for ``TrtLlmBf16LoRAExperts`` dummy/profile run.

    Behind an explicit opt-in flag (``--experimental-trtllm-dummy-lora``).
    Guards the ``LoRA context must be set`` assertion when ``lora_ctx is None``
    during engine startup profile/dummy run so the kernel falls back cleanly
    to base unquantized weights when no LoRA is active.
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
    if TRTLLM_DUMMY_ANCHOR not in src:
        raise RuntimeError(f"anchor {TRTLLM_DUMMY_ANCHOR!r} not found in {target}")
    replacement = (
        f"{TRTLLM_DUMMY_MARKER}\n"
        "        if lora_ctx is None:\n"
        "            return None  # profile/dummy run before any LoRA is active; caller falls back to base\n"
        f"        {TRTLLM_DUMMY_ANCHOR}"
    )
    patched = src.replace(TRTLLM_DUMMY_ANCHOR, replacement, 1)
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
