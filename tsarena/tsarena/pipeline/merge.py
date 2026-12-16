"""Fast shard-parallel GPU LoRA merge + resident in-memory merge/unmerge.

Merges a PEFT LoRA (``adapter_model.safetensors`` + ``adapter_config.json``)
into a bf16/fp16/fp32 safetensors base directory with overlapped:
  1. shard read
  2. fp32 ``W += scale * (B @ A)`` -> cast back to base dtype (on GPU or CPU)
  3. shard write overlapped with streaming SHA-256 per shard
  4. parallel copy + SHA-256 of non-weight files

Honours ``r``, ``lora_alpha``, ``use_rslora``, and ``target_modules`` (including
Qwen3.5 linear-attention projections ``in_proj_qkv``, ``in_proj_z``, ``out_proj``).
Preserves the exact ``v2`` ``base_hash`` definition:
``sha256(canonical_json({rel_posix_name: sha256_hex}))``.

Kernels:
- ``fixed-order-v1`` (default): exact deterministic IEEE-754 FMA accumulation
  matching ``sn120_v2.fold_kernel.replay_fold`` bit-for-bit across CPU and GPU.
- ``matmul`` (alias ``torch-matmul-v1``): standard fp32 ``scale * (B @ A)``
  matching ``torch-matmul-v1`` and PEFT ``merge_and_unload``.

Also provides ``merge_resident(model, adapter)`` and ``unmerge_resident(model, handle)``
for persistent trainers keeping the frozen base on GPU between epochs without
reloading 18 GB from disk.

CLI: ``python -m tsarena.pipeline.merge --base DIR --lora DIR --out DIR [--device cuda:0]``
or ``run_pod.py bench-merge ...``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import load_file

FIXED_ORDER = "fixed-order-v1"
MATMUL = "matmul"
TORCH_MATMUL = "torch-matmul-v1"
VALID_KERNELS = (FIXED_ORDER, MATMUL, TORCH_MATMUL)

_META = {"format": "pt"}
_PREFIXES = ("base_model.model.", "base_model.")
_A_SUFFIXES = (".lora_A.weight", ".lora_A.default.weight")
_B_SUFFIXES = (".lora_B.weight", ".lora_B.default.weight")

_DTYPE_TO_STR = {
    torch.float32: "F32",
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
_BITS_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_DROPPED_TO_TOP, _MIDDLE, _SMALL = 35, -(1 << 63), 0x00FFFFFF
_GPU_CHUNK = 1 << 24
_CPU_GRAIN = 32768
_STREAM_CHUNK = 16 * 1024 * 1024


# ---- canonical hashing (matches sn120_v2.canonical.manifest_digest) ----


def canonical_manifest_digest(files: Mapping[str, str]) -> str:
    """Exact v2 ``base_hash``: SHA-256 of canonical JSON ``{file_name: sha256}``."""
    if not files:
        raise ValueError("manifest requires at least one file")
    payload = json.dumps(dict(files), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(_STREAM_CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ---- LoRA adapter loading ----


@dataclasses.dataclass(frozen=True)
class LoraAdapter:
    """Loaded PEFT LoRA adapter ready for disk or resident merge."""

    r: int
    lora_alpha: float
    use_rslora: bool
    scale: float
    target_modules: tuple[str, ...] | None
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]  # weight_name -> (A, B)


def _strip_prefix(key: str) -> str:
    for prefix in _PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _match_suffix(key: str, suffixes: tuple[str, ...]) -> str | None:
    for suf in suffixes:
        if key.endswith(suf):
            return key[: -len(suf)]
    return None


def _matches_target(weight_name: str, target_modules: Sequence[str] | None) -> bool:
    if not target_modules:
        return True
    # weight_name is e.g. "model.layers.0.linear_attn.in_proj_qkv.weight"
    stem = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
    leaf = stem.rsplit(".", 1)[-1]
    for target in target_modules:
        if leaf == target or stem == target or stem.endswith(f".{target}"):
            return True
    return False


def load_lora_adapter(
    lora_dir: str | Path,
    *,
    expected_rank: int | None = None,
    honour_target_modules: bool = True,
) -> LoraAdapter:
    """Read ``adapter_config.json`` and ``adapter_model.safetensors``."""
    root = Path(lora_dir)
    cfg = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    if r <= 0:
        raise ValueError(f"invalid LoRA rank r={r}")
    if expected_rank is not None and r != int(expected_rank):
        raise ValueError(f"LoRA rank {r} differs from expected {expected_rank}")
    lora_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = lora_alpha / math.sqrt(r) if use_rslora else lora_alpha / r

    raw_targets = cfg.get("target_modules")
    if isinstance(raw_targets, str):
        target_modules: tuple[str, ...] | None = (raw_targets,)
    elif isinstance(raw_targets, (list, tuple, set)):
        target_modules = tuple(str(t) for t in raw_targets)
    else:
        target_modules = None

    tensors = load_file(str(root / "adapter_model.safetensors"))
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for key in sorted(tensors):
        stem_a = _match_suffix(key, _A_SUFFIXES)
        if stem_a is not None:
            weight_name = _strip_prefix(stem_a) + ".weight"
            a_map[weight_name] = tensors[key]
            continue
        stem_b = _match_suffix(key, _B_SUFFIXES)
        if stem_b is not None:
            weight_name = _strip_prefix(stem_b) + ".weight"
            b_map[weight_name] = tensors[key]
            continue
        raise ValueError(f"unexpected LoRA tensor key: {key!r}")

    if set(a_map) != set(b_map):
        missing_b = sorted(set(a_map) - set(b_map))
        missing_a = sorted(set(b_map) - set(a_map))
        raise ValueError(f"unpaired LoRA matrices: missing_B={missing_b[:3]} missing_A={missing_a[:3]}")

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for wname in sorted(a_map):
        if honour_target_modules and not _matches_target(wname, target_modules):
            continue
        a, b = a_map[wname], b_map[wname]
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != r or b.shape[1] != r:
            raise ValueError(f"LoRA pair shape mismatch for {wname}: A={tuple(a.shape)} B={tuple(b.shape)} r={r}")
        pairs[wname] = (a, b)

    return LoraAdapter(
        r=r,
        lora_alpha=lora_alpha,
        use_rslora=use_rslora,
        scale=scale,
        target_modules=target_modules,
        pairs=pairs,
    )


# ---- fixed-order-v1 and matmul delta kernels ----


def _one_rounding(product: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    total = product + before
    part = total - product
    lost = (product - (total - part)) + (before - part)
    inexact = lost.abs() > 0
    bits = total.view(torch.int64)
    away = ((lost.view(torch.int64) ^ bits) < 0) & inexact
    bits -= away.to(torch.int64)
    bits |= inexact.to(torch.int64)
    return total.float()


def _fused_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    rows, columns, device = b.shape[0], a.shape[1], a.device
    acc = torch.zeros(rows, columns, dtype=torch.float32, device=device)
    before = torch.zeros(rows, columns, dtype=torch.float64, device=device)
    total = torch.empty_like(before)
    dropped = torch.empty(rows, columns, dtype=torch.int64, device=device)
    size = torch.empty(rows, columns, dtype=torch.int32, device=device)
    bits, acc_bits = total.view(torch.int64), acc.view(torch.int32)
    for k in range(a.shape[0]):
        torch.addcmul(before, b[:, k : k + 1], a[k : k + 1, :], out=total)
        torch.bitwise_left_shift(bits, _DROPPED_TO_TOP, out=dropped)
        acc.copy_(total)
        torch.sub(acc_bits, 1, out=size)
        size.bitwise_and_(0x7FFFFFFF)
        if int(dropped.min()) == _MIDDLE or int(size.min()) < _SMALL:
            doubt = (dropped == _MIDDLE) | (size < _SMALL)
            i, j = doubt.nonzero(as_tuple=True)
            acc[i, j] = _one_rounding(b[i, k] * a[k, j], before[i, j])
        before.copy_(acc)
    return acc


def compute_lora_delta(
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    *,
    kernel: str = FIXED_ORDER,
    device: str = "cpu",
) -> torch.Tensor:
    """Compute ``scale * (B @ A)`` in fp32 on ``device`` (returns tensor on ``device``)."""
    if kernel not in VALID_KERNELS:
        raise ValueError(f"unknown merge kernel {kernel!r}; expected one of {VALID_KERNELS}")
    if kernel in (MATMUL, TORCH_MATMUL):
        a_f = a.to(device=device, dtype=torch.float32)
        b_f = b.to(device=device, dtype=torch.float32)
        return scale * (b_f @ a_f)
    # fixed-order-v1: exact match to sn120_v2.fold_kernel.lora_update
    a_d = a.float().to(device=device, dtype=torch.float64)
    b_d = b.float().to(device=device, dtype=torch.float64)
    factor = torch.tensor(scale, dtype=torch.float32, device=device)
    on_cpu = a_d.device.type == "cpu"
    chunk = (torch.get_num_threads() * _CPU_GRAIN) if on_cpu else _GPU_CHUNK
    rows = max(1, chunk // a_d.shape[1])
    if rows >= b_d.shape[0]:
        return _fused_rows(a_d, b_d) * factor
    out = torch.empty(b_d.shape[0], a_d.shape[1], dtype=torch.float32, device=device)
    for start in range(0, b_d.shape[0], rows):
        out[start : start + rows] = _fused_rows(a_d, b_d[start : start + rows]) * factor
    return out


# ---- safetensors streaming writer with overlapped SHA-256 ----


def _tensor_raw_bytes(tensor: torch.Tensor) -> memoryview:
    t = tensor.detach().cpu().contiguous()
    view_dtype = _BITS_VIEW[t.element_size()]
    return memoryview(t.view(view_dtype).numpy()).cast("B")


def _build_safetensors_header(tensors: Mapping[str, torch.Tensor]) -> bytes:
    """Exact byte-identical header to ``safetensors.torch.save_file`` / ``fold_kernel.header_bytes``."""
    table: dict[str, Any] = {"__metadata__": _META}
    offset = 0
    for name in sorted(tensors):
        t = tensors[name]
        dtype_str = _DTYPE_TO_STR.get(t.dtype)
        if dtype_str is None:
            raise ValueError(f"unsupported safetensors dtype {t.dtype} for {name}")
        nbytes = t.numel() * t.element_size()
        table[name] = {"dtype": dtype_str, "shape": list(t.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(table, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def write_safetensors_and_sha256(tensors: Mapping[str, torch.Tensor], out_path: Path) -> tuple[str, int]:
    """Write ``tensors`` in safetensors format while streaming SHA-256 in a single pass."""
    header = _build_safetensors_header(tensors)
    h = hashlib.sha256()
    total_bytes = len(header)
    h.update(header)
    with out_path.open("wb") as f:
        f.write(header)
        for name in sorted(tensors):
            raw = _tensor_raw_bytes(tensors[name])
            total_bytes += len(raw)
            h.update(raw)
            f.write(raw)
    return h.hexdigest(), total_bytes


# ---- shard-parallel disk merge ----


@dataclasses.dataclass(frozen=True)
class MergeResult:
    out_dir: Path
    base_hash: str
    base_files: dict[str, str]
    kernel: str
    device: str
    merged_tensors: int
    unchanged_tensors: int
    shards: int
    total_bytes: int
    phases: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "base_hash": self.base_hash,
            "kernel": self.kernel,
            "device": self.device,
            "merged_tensors": self.merged_tensors,
            "unchanged_tensors": self.unchanged_tensors,
            "shards": self.shards,
            "total_bytes": self.total_bytes,
            "phases": dict(self.phases),
            "base_files": dict(self.base_files),
        }


def merge_lora_to_dir(
    base_dir: str | Path,
    lora_dir: str | Path,
    out_dir: str | Path,
    *,
    master_dir: str | Path | None = None,
    kernel: str = FIXED_ORDER,
    device: str = "auto",
    io_workers: int = 2,
    expected_rank: int | None = None,
    overwrite: bool = False,
) -> MergeResult:
    """Merge a PEFT LoRA into a safetensors base directory with shard-parallel GPU overlap.

    When ``master_dir`` is provided, reads fp32 weights from ``master_dir`` (matching
    ``sn120_v2.fold_kernel.replay_fold``) and casts once to the base shard dtype.
    When ``master_dir`` is None, upcasts each modified base tensor to fp32, adds
    ``scale * (B @ A)``, and casts back to the base tensor's original dtype.
    """
    t_total0 = time.perf_counter()
    base_path = Path(base_dir)
    lora_path = Path(lora_dir)
    out_path = Path(out_dir)
    master_path = Path(master_dir) if master_dir is not None else None

    if kernel not in VALID_KERNELS:
        raise ValueError(f"unknown merge kernel {kernel!r}; expected one of {VALID_KERNELS}")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_cuda = torch.device(device).type == "cuda"

    if out_path.exists():
        if not overwrite:
            raise FileExistsError(f"merge output directory already exists: {out_path}")
        shutil.rmtree(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_path.with_name(f".{out_path.name}.merging.{int(time.time() * 1000)}")
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Phase 1: Load LoRA adapter
        t0 = time.perf_counter()
        adapter = load_lora_adapter(lora_path, expected_rank=expected_rank)
        read_lora_s = time.perf_counter() - t0

        shards = sorted(base_path.glob("*.safetensors"))
        if not shards:
            raise ValueError(f"no .safetensors shards found in {base_path}")
        non_weight_files = sorted(f for f in base_path.iterdir() if f.is_file() and f.suffix != ".safetensors")

        # Phase 2: Copy & hash non-weight files concurrently in background
        t_nw0 = time.perf_counter()

        def _copy_and_hash(src: Path) -> tuple[str, str, int]:
            dst = stage_dir / src.name
            shutil.copy2(src, dst)
            return src.name, _file_sha256(dst), dst.stat().st_size

        # Phase 3: Overlapped shard pipeline: read(shard i+1) || gpu_merge(shard i) || write+sha256(shard i-1)
        read_shards_s = 0.0
        compute_s = 0.0
        write_hash_s = 0.0
        merged_tensors = 0
        unchanged_tensors = 0
        total_bytes = 0
        matched_loras: set[str] = set()
        base_files: dict[str, str] = {}

        def _load_shard(shard: Path) -> tuple[Path, dict[str, torch.Tensor], dict[str, torch.Tensor] | None, float]:
            ts = time.perf_counter()
            base_tensors = load_file(str(shard), device="cpu")
            master_tensors: dict[str, torch.Tensor] | None = None
            if master_path is not None:
                master_tensors = {}
                for part in sorted(master_path.glob(f"{shard.stem}.part*.safetensors")):
                    master_tensors.update(load_file(str(part), device="cpu"))
                if sorted(master_tensors) != sorted(base_tensors):
                    raise ValueError(f"{shard.name}: master parts do not match base shard tensors")
            return shard, base_tensors, master_tensors, time.perf_counter() - ts

        def _write_shard(shard_name: str, tensors: dict[str, torch.Tensor]) -> tuple[str, str, int, float]:
            tw = time.perf_counter()
            digest, nbytes = write_safetensors_and_sha256(tensors, stage_dir / shard_name)
            return shard_name, digest, nbytes, time.perf_counter() - tw

        workers = max(1, int(io_workers))
        with (
            ThreadPoolExecutor(max_workers=workers) as read_pool,
            ThreadPoolExecutor(max_workers=workers) as write_pool,
        ):
            nw_futures = [write_pool.submit(_copy_and_hash, f) for f in non_weight_files]
            read_futures = [read_pool.submit(_load_shard, s) for s in shards]
            write_futures = []

            for rfut in read_futures:
                shard, base_tensors, master_tensors, r_dt = rfut.result()
                read_shards_s += r_dt

                tc = time.perf_counter()
                out_tensors: dict[str, torch.Tensor] = {}
                with torch.no_grad():
                    for name in sorted(base_tensors):
                        base_w = base_tensors[name]
                        if name not in adapter.pairs:
                            if master_tensors is not None:
                                out_tensors[name] = master_tensors[name].to(base_w.dtype)
                            else:
                                out_tensors[name] = base_w
                            unchanged_tensors += 1
                            continue

                        a, b = adapter.pairs[name]
                        if (b.shape[0], a.shape[1]) != tuple(base_w.shape):
                            raise ValueError(
                                f"shape mismatch for {name}: base={tuple(base_w.shape)} "
                                f"delta=({b.shape[0]}, {a.shape[1]})"
                            )
                        delta = compute_lora_delta(a, b, adapter.scale, kernel=kernel, device=device)
                        src_w = master_tensors[name] if master_tensors is not None else base_w
                        w_fp32 = src_w.to(device=device, dtype=torch.float32)
                        merged_fp32 = w_fp32 + delta
                        if not bool(torch.isfinite(merged_fp32).all()):
                            raise ValueError(f"non-finite values after merging {name}")
                        out_tensors[name] = merged_fp32.to(base_w.dtype).cpu()
                        matched_loras.add(name)
                        merged_tensors += 1
                if use_cuda:
                    torch.cuda.synchronize(device)
                compute_s += time.perf_counter() - tc

                write_futures.append(write_pool.submit(_write_shard, shard.name, out_tensors))

            for wfut in write_futures:
                sname, digest, nbytes, w_dt = wfut.result()
                base_files[sname] = digest
                total_bytes += nbytes
                write_hash_s += w_dt

            for nwfut in nw_futures:
                fname, digest, nbytes = nwfut.result()
                base_files[fname] = digest
                total_bytes += nbytes
        copy_non_weights_s = time.perf_counter() - t_nw0

        unmatched = sorted(set(adapter.pairs) - matched_loras)
        if unmatched:
            raise ValueError(
                f"{len(unmatched)} LoRA tensors matched no weight in {base_path}, e.g. {unmatched[0]}"
            )

        base_hash = canonical_manifest_digest(base_files)
        stage_dir.rename(out_path)
        total_s = time.perf_counter() - t_total0
        throughput_gb_s = (total_bytes / (1024**3)) / total_s if total_s > 0 else 0.0

        return MergeResult(
            out_dir=out_path,
            base_hash=base_hash,
            base_files=base_files,
            kernel=kernel,
            device=device,
            merged_tensors=merged_tensors,
            unchanged_tensors=unchanged_tensors,
            shards=len(shards),
            total_bytes=total_bytes,
            phases={
                "read_lora_s": round(read_lora_s, 4),
                "read_shards_s": round(read_shards_s, 4),
                "compute_s": round(compute_s, 4),
                "write_hash_s": round(write_hash_s, 4),
                "copy_non_weights_s": round(copy_non_weights_s, 4),
                "total_s": round(total_s, 4),
                "throughput_gb_s": round(throughput_gb_s, 3),
            },
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


# ---- resident in-memory merge / unmerge for persistent trainers ----


@dataclasses.dataclass
class ResidentMergeHandle:
    """Undo handle returned by ``merge_resident`` so ``unmerge_resident`` is bit-identical."""

    merged_names: tuple[str, ...]
    saved_originals: dict[str, torch.Tensor]
    kernel: str
    elapsed_s: float
    unmerged: bool = False


def _resolve_model_weight(model: torch.nn.Module, weight_name: str) -> torch.nn.Parameter | None:
    """Find the underlying base ``weight`` parameter for a safetensors weight name."""
    params = dict(model.named_parameters())
    if weight_name in params:
        return params[weight_name]
    # Handle LoraLinear wrappers where <module>.weight moved to <module>.base.weight
    if weight_name.endswith(".weight"):
        base_wrapped = weight_name[:-7] + ".base.weight"
        if base_wrapped in params:
            return params[base_wrapped]
    return None


@torch.no_grad()
def merge_resident(
    model: torch.nn.Module,
    adapter: str | Path | LoraAdapter,
    *,
    kernel: str = FIXED_ORDER,
    save_originals: bool = True,
    originals_device: str = "cpu",
) -> ResidentMergeHandle:
    """Merge a LoRA adapter in-place into a GPU-resident model without reloading weights from disk.

    If ``save_originals=True`` (default), keeps exact original weight copies (on
    ``originals_device``, default ``"cpu"``) so ``unmerge_resident(model, handle)``
    restores bit-identical pre-merge weights even for bf16 models. Set
    ``save_originals=False`` when permanently advancing the resident king to the
    next epoch.
    """
    t0 = time.perf_counter()
    loaded = adapter if isinstance(adapter, LoraAdapter) else load_lora_adapter(adapter)
    saved: dict[str, torch.Tensor] = {}
    merged_names: list[str] = []

    for wname, (a, b) in loaded.pairs.items():
        param = _resolve_model_weight(model, wname)
        if param is None:
            raise ValueError(f"resident model has no parameter matching {wname!r}")
        if (b.shape[0], a.shape[1]) != tuple(param.shape):
            raise ValueError(f"shape mismatch for {wname}: param={tuple(param.shape)} delta=({b.shape[0]}, {a.shape[1]})")
        dev = str(param.device)
        if save_originals:
            saved[wname] = param.detach().to(device=originals_device).clone()
        delta = compute_lora_delta(a, b, loaded.scale, kernel=kernel, device=dev)
        merged_fp32 = param.detach().float() + delta
        if not bool(torch.isfinite(merged_fp32).all()):
            raise ValueError(f"non-finite values after resident merge of {wname}")
        param.copy_(merged_fp32.to(param.dtype))
        merged_names.append(wname)

    if any(p.is_cuda for p in model.parameters()):
        torch.cuda.synchronize()
    return ResidentMergeHandle(
        merged_names=tuple(merged_names),
        saved_originals=saved,
        kernel=kernel,
        elapsed_s=round(time.perf_counter() - t0, 4),
    )


@torch.no_grad()
def unmerge_resident(model: torch.nn.Module, handle: ResidentMergeHandle) -> float:
    """Restore exact pre-merge weights on a resident model from ``handle``."""
    if handle.unmerged:
        return 0.0
    if not handle.saved_originals:
        raise ValueError("cannot unmerge: merge_resident was called with save_originals=False")
    t0 = time.perf_counter()
    for wname in handle.merged_names:
        param = _resolve_model_weight(model, wname)
        if param is None:
            raise ValueError(f"resident model missing parameter {wname!r} during unmerge")
        param.copy_(handle.saved_originals[wname].to(device=param.device, dtype=param.dtype))
    if any(p.is_cuda for p in model.parameters()):
        torch.cuda.synchronize()
    handle.unmerged = True
    handle.saved_originals.clear()
    return round(time.perf_counter() - t0, 4)


# ---- CLI: bench-merge ----


def build_parser(prog: str = "python -m tsarena.pipeline.merge") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="Benchmark shard-parallel GPU LoRA merge.")
    p.add_argument("--base", type=Path, required=True, help="Base safetensors model directory.")
    p.add_argument("--lora", type=Path, required=True, help="PEFT LoRA directory (adapter_config.json + adapter_model.safetensors).")
    p.add_argument("--out", type=Path, required=True, help="Output directory for merged safetensors base.")
    p.add_argument("--master", type=Path, default=None, help="Optional fp32 master directory (matches v2 fold_kernel).")
    p.add_argument("--kernel", choices=list(VALID_KERNELS), default=FIXED_ORDER, help="Merge kernel (default: fixed-order-v1).")
    p.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda:0, ...")
    p.add_argument("--io-workers", type=int, default=2, help="Parallel reader/writer threads per stage.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite --out if it already exists.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON benchmark result.")
    return p


def main(argv: Sequence[str] | None = None, *, prog: str = "python -m tsarena.pipeline.merge") -> int:
    a = build_parser(prog=prog).parse_args(argv)
    res = merge_lora_to_dir(
        a.base,
        a.lora,
        a.out,
        master_dir=a.master,
        kernel=a.kernel,
        device=a.device,
        io_workers=a.io_workers,
        overwrite=a.overwrite,
    )
    payload = res.to_dict()
    if a.json_out is not None:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
