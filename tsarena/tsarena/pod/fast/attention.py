"""Full-attention backend probing and selection for single-GPU training.

Inspects which SDPA / FlashAttention backend PyTorch selects on the current GPU
and optionally forces ``flash_attention_2``, ``flash_attention_3``,
``sdpa_cudnn``, ``sdpa_flash``, ``sdpa_efficient``, or ``sdpa_math`` via
``--fast-attn`` / ``TSARENA_FAST_ATTN``.

Wraps ``load_head`` (to set ``attn_implementation``), ``Replica.hidden``,
``packing.hidden_batch``, and ``Replay.backward`` (so gradient-checkpointed
layer recomputation uses the exact same SDPA backend as the forward pass).
"""

from __future__ import annotations

import functools
import importlib.metadata
import importlib.util
import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only controller without torch
    torch = None  # type: ignore[assignment]

ATTN_ALIASES = {
    "": "off",
    "none": "off",
    "0": "off",
    "false": "off",
    "default": "off",
    "off": "off",
    "auto": "auto",
    "fa2": "flash_attention_2",
    "flash_attn": "flash_attention_2",
    "flash_attention_2": "flash_attention_2",
    "fa3": "flash_attention_3",
    "flash_attn_3": "flash_attention_3",
    "flash_attention_3": "flash_attention_3",
    "cudnn": "sdpa_cudnn",
    "sdpa_cudnn": "sdpa_cudnn",
    "flash": "sdpa_flash",
    "sdpa_flash": "sdpa_flash",
    "efficient": "sdpa_efficient",
    "sdpa_efficient": "sdpa_efficient",
    "math": "sdpa_math",
    "sdpa_math": "sdpa_math",
}

VALID_ATTN_BACKENDS = (
    "off",
    "auto",
    "flash_attention_2",
    "flash_attention_3",
    "sdpa_cudnn",
    "sdpa_flash",
    "sdpa_efficient",
    "sdpa_math",
)

_SDP_CHOICE_NAMES = {
    0: "math",
    1: "flash",
    2: "efficient",
    3: "cudnn",
    4: "overrideable",
}


def parse_attn_backend(backend: str | None) -> str:
    if backend is None:
        return "off"
    key = str(backend).strip().lower()
    if key not in ATTN_ALIASES:
        raise ValueError(f"invalid attention backend {backend!r}; expected one of {VALID_ATTN_BACKENDS}")
    return ATTN_ALIASES[key]


def _pkg_version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "installed"


def probe_attention_backends(head_dim: int = 128) -> dict[str, Any]:
    """Report available attention packages, SDPA flags, and PyTorch's default SDPA choice."""
    cuda_ok = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "cuda_available": cuda_ok,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "cuda_capability": list(torch.cuda.get_device_capability(0)) if cuda_ok else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_ok else None,
        "flash_attn_version": _pkg_version("flash_attn"),
        "flash_attn_3_available": (
            importlib.util.find_spec("flash_attn_interface") is not None
            or importlib.util.find_spec("flash_attn_3") is not None
        ),
        "sdpa_flags": {
            "flash": bool(torch.backends.cuda.flash_sdp_enabled()) if cuda_ok else False,
            "cudnn": bool(torch.backends.cuda.cudnn_sdp_enabled()) if cuda_ok else False,
            "mem_efficient": bool(torch.backends.cuda.mem_efficient_sdp_enabled()) if cuda_ok else False,
            "math": bool(torch.backends.cuda.math_sdp_enabled()) if cuda_ok else True,
        },
        "sdpa_default_choice": "math" if not cuda_ok else "unknown",
    }
    if cuda_ok:
        try:
            q = torch.empty((1, 4, 256, head_dim), dtype=torch.bfloat16, device="cuda")
            choice_fn = getattr(torch._C, "_fused_sdp_choice", None)
            if choice_fn is not None:
                choice_id = int(choice_fn(q, q, q, None, 0.0, True))
                info["sdpa_default_choice"] = _SDP_CHOICE_NAMES.get(choice_id, str(choice_id))
        except Exception as exc:
            info["sdpa_probe_error"] = str(exc)
    return info


def resolve_auto_backend(probe: dict[str, Any]) -> str:
    """Pick the fastest available backend for the probed hardware."""
    if not probe.get("cuda_available"):
        return "sdpa_math"
    if probe.get("flash_attn_3_available"):
        return "flash_attention_3"
    cap = probe.get("cuda_capability") or [0, 0]
    flags = probe.get("sdpa_flags") or {}
    # On Hopper/Blackwell (sm90/sm100, e.g. B300), cuDNN SDPA is typically fastest when FA3/4 isn't installed.
    if cap[0] >= 9 and flags.get("cudnn"):
        return "sdpa_cudnn"
    if probe.get("flash_attn_version"):
        return "flash_attention_2"
    if flags.get("cudnn"):
        return "sdpa_cudnn"
    if flags.get("flash"):
        return "sdpa_flash"
    return "sdpa_efficient"


def _sdp_backend_enum(backend: str):
    from torch.nn.attention import SDPBackend

    mapping = {
        "sdpa_cudnn": SDPBackend.CUDNN_ATTENTION,
        "sdpa_flash": SDPBackend.FLASH_ATTENTION,
        "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
        "sdpa_math": SDPBackend.MATH,
    }
    return mapping.get(backend)


def _sdpa_ctx(backend: str):
    enum_val = _sdp_backend_enum(backend)
    if enum_val is None:
        return nullcontext()
    from torch.nn.attention import sdpa_kernel

    return sdpa_kernel(enum_val)


@dataclass
class AttentionStatus:
    requested: str
    applied: str
    attn_implementation: str | None = None
    probe: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "applied": self.applied,
            "attn_implementation": self.attn_implementation,
            "probe": self.probe,
        }


def install_attention(
    train_job_mod: Any,
    packing_mod: Any | None = None,
    *,
    backend: str = "off",
) -> AttentionStatus:
    """Monkeypatch ``load_head``, ``Replica.hidden``, ``hidden_batch``, and ``Replay.backward``."""
    req = parse_attn_backend(backend)
    probe = probe_attention_backends()
    if req == "off":
        return AttentionStatus(requested="off", applied="default", attn_implementation=None, probe=probe)

    resolved = resolve_auto_backend(probe) if req == "auto" else req
    attn_impl = (
        resolved
        if resolved in ("flash_attention_2", "flash_attention_3")
        else "sdpa"
    )
    status = AttentionStatus(
        requested=req,
        applied=resolved,
        attn_implementation=attn_impl,
        probe=probe,
    )

    orig_load_head = getattr(train_job_mod, "load_head", None)
    if orig_load_head is not None:

        @functools.wraps(orig_load_head)
        def attn_load_head(base_dir: str, dtype: str):
            cfg_path = Path(base_dir) / "config.json"
            if cfg_path.exists():
                try:
                    import transformers

                    config = json.loads(cfg_path.read_text(encoding="utf-8"))
                    arch = str((config.get("architectures") or [""])[0])
                    cls = getattr(transformers, arch, None)
                    if cls is not None:
                        return cls.from_pretrained(
                            base_dir,
                            dtype=getattr(torch, dtype),
                            attn_implementation=attn_impl,
                            local_files_only=True,
                        )
                except Exception:
                    if req != "auto":
                        raise
            model = orig_load_head(base_dir, dtype)
            if hasattr(model, "config") and model.config is not None:
                model.config._attn_implementation = attn_impl
            return model

        train_job_mod.load_head = attn_load_head

    if _sdp_backend_enum(resolved) is not None:
        replica_cls = getattr(train_job_mod, "Replica", None)
        if replica_cls is not None and hasattr(replica_cls, "hidden"):
            orig_hidden = replica_cls.hidden

            @functools.wraps(orig_hidden)
            def sdpa_hidden(self, ids):
                with _sdpa_ctx(resolved):
                    return orig_hidden(self, ids)

            replica_cls.hidden = sdpa_hidden

        if packing_mod is not None and hasattr(packing_mod, "hidden_batch"):
            orig_hb = packing_mod.hidden_batch

            @functools.wraps(orig_hb)
            def sdpa_hidden_batch(replica, rows):
                with _sdpa_ctx(resolved):
                    return orig_hb(replica, rows)

            packing_mod.hidden_batch = sdpa_hidden_batch

        replay_cls = getattr(train_job_mod, "Replay", None)
        if replay_cls is not None and hasattr(replay_cls, "backward"):
            orig_bwd = replay_cls.backward

            @staticmethod
            @functools.wraps(orig_bwd)
            def sdpa_backward(ctx, grad):
                with _sdpa_ctx(resolved):
                    return orig_bwd(ctx, grad)

            replay_cls.backward = sdpa_backward

    return status
