"""Validator-side LoRA checkpoint checks, outside the sandbox.

Every file under ``/out`` is written by miner code. It is read here without
following a symlink, parsed without pickle or code execution, checked
against the published miner bounds and the base model's own tensor shapes,
and re-encoded into the exact PEFT layout that the production trainer writes
(fp32 tensors, ``safetensors`` header ordering, canonical
``adapter_config.json``). Only the re-encoded files leave this module.
"""
from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..canonical import canonical_json
from ..params import Recipe

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_MODEL = "adapter_model.safetensors"
COMPLETE = "COMPLETE"
MAX_CONFIG_BYTES = 64 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024
DTYPES = {"F32": 4, "BF16": 2, "F16": 2}
# PEFT LoRA keys whose non-default value would change what the fold computes. Each must be absent or this value.
NEUTRAL_KEYS = {"use_dora": False, "use_rslora": False, "modules_to_save": None, "layers_to_transform": None,
                "layers_pattern": None, "rank_pattern": {}, "alpha_pattern": {}, "fan_in_fan_out": False,
                "bias": "none", "init_lora_weights": True, "megatron_config": None, "megatron_core": "megatron.core",
                "loftq_config": {}, "use_qalora": False, "layer_replication": None, "lora_bias": False,
                "exclude_modules": None, "trainable_token_indices": None, "eva_config": None, "corda_config": None,
                "target_parameters": None}
INFO_KEYS = {"peft_type", "task_type", "base_model_name_or_path", "r", "lora_alpha", "lora_dropout",
             "target_modules", "inference_mode", "revision", "auto_mapping", "peft_version", "qalora_group_size"}


class InvalidAdapter(ValueError):
    """A checkpoint that may not be scored. The text names a rule, never miner content."""


@dataclass(frozen=True)
class Checked:
    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    step_norm: float
    tensors: int
    source_dtype: str


def read_regular(path: Path, max_bytes: int) -> bytes:
    """Read one regular file without following a symlink, refusing devices, FIFOs and oversized files."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise InvalidAdapter(f"{path.name}: cannot open as a regular file ({type(exc).__name__})") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise InvalidAdapter(f"{path.name}: not a regular file")
        if info.st_size > max_bytes:
            raise InvalidAdapter(f"{path.name}: {info.st_size} bytes is above {max_bytes}")
        chunks, left = [], info.st_size
        while left > 0:
            chunk = os.read(fd, min(left, 1 << 24))
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        data = b"".join(chunks)
        if len(data) != info.st_size:
            raise InvalidAdapter(f"{path.name}: changed while it was read")
        return data
    finally:
        os.close(fd)


def is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def complete_checkpoints(out_dir: Path) -> list[tuple[int, Path]]:
    """``/out/ckpt/<n>/`` with a regular ``COMPLETE`` file, newest (largest n) first. ``.tmp-*`` and symlinks never count."""
    root = Path(out_dir) / "ckpt"
    if not is_real_dir(Path(out_dir)) or not is_real_dir(root):
        return []
    found = []
    try:
        names = os.listdir(root)
    except OSError:
        return []
    for name in names:
        if not name.isdigit() or len(name) > 12 or (len(name) > 1 and name[0] == "0"):
            continue
        path = root / name
        if not is_real_dir(path):
            continue
        try:
            if stat.S_ISREG(os.lstat(path / COMPLETE).st_mode):
                found.append((int(name), path))
        except OSError:
            continue
    return sorted(found, reverse=True)


# ---------------------------------------------------------------- safetensors

def parse_safetensors(data: bytes) -> tuple[dict[str, dict], int]:
    """Header of a safetensors file: {name: {dtype, shape, data_offsets}} and the data start. No code runs."""
    if len(data) < 8:
        raise InvalidAdapter("adapter_model.safetensors is too short")
    size = int.from_bytes(data[:8], "little")
    if not 2 <= size <= MAX_HEADER_BYTES or 8 + size > len(data):
        raise InvalidAdapter("adapter_model.safetensors has a bad header length")
    try:
        header = json.loads(data[8:8 + size].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise InvalidAdapter("adapter_model.safetensors header is not JSON") from None
    if not isinstance(header, dict):
        raise InvalidAdapter("adapter_model.safetensors header is not an object")
    header.pop("__metadata__", None)
    start, spans = 8 + size, []
    for name, info in header.items():
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise InvalidAdapter("adapter_model.safetensors has a malformed tensor entry")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if dtype not in DTYPES:
            raise InvalidAdapter(f"tensor dtype {str(dtype)[:8]} is not fp32, bf16 or fp16")
        if (not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2 or not all(type(n) is int for n in offsets)):
            raise InvalidAdapter("adapter_model.safetensors has a malformed shape or offset")
        count = math.prod(shape)
        if offsets[1] - offsets[0] != count * DTYPES[dtype] or offsets[0] < 0:
            raise InvalidAdapter("adapter_model.safetensors offsets do not match the shapes")
        spans.append(tuple(offsets))
    spans.sort()
    cursor = 0
    for low, high in spans:
        if low != cursor:
            raise InvalidAdapter("adapter_model.safetensors data has gaps or overlaps")
        cursor = high
    if start + cursor != len(data):
        raise InvalidAdapter("adapter_model.safetensors has bytes past its last tensor")
    return header, start


def header_shapes(path: Path) -> dict[str, list[int]]:
    """Tensor shapes of one trusted base-model shard, read from its header only."""
    with open(path, "rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        if not 2 <= size <= MAX_HEADER_BYTES:
            raise ValueError(f"{path.name} has a bad safetensors header")
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return {name: info["shape"] for name, info in header.items()}


def base_linear_shapes(model_dir: Path) -> dict[str, tuple[int, int]]:
    """{module path: (out, in)} of every 2-D ``<path>.weight`` of the base model's weight files."""
    shapes = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        for name, shape in header_shapes(shard).items():
            if name.endswith(".weight") and len(shape) == 2:
                shapes[name[: -len(".weight")]] = (int(shape[0]), int(shape[1]))
    return shapes


def to_float32(raw: bytes, dtype: str):
    import numpy as np
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4")
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32)


def encode_safetensors(tensors: Mapping[str, tuple[list[int], bytes]]) -> bytes:
    """All-fp32 tensors in the byte layout of ``safetensors.save_file``: names sorted, compact header, space padding to 8."""
    header, offset = {}, 0
    for name in sorted(tensors):
        shape, raw = tensors[name]
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + b"".join(tensors[name][1] for name in sorted(tensors))


# ---------------------------------------------------------------- checks

def check_config(config: Any, recipe: Recipe) -> tuple[int, float, tuple[str, ...]]:
    if not isinstance(config, dict):
        raise InvalidAdapter("adapter_config.json is not an object")
    unknown = set(config) - INFO_KEYS - set(NEUTRAL_KEYS)
    if unknown:
        raise InvalidAdapter(f"adapter_config.json has {len(unknown)} keys that the fold does not read")
    for key, neutral in NEUTRAL_KEYS.items():
        if key in config and config[key] != neutral and not (neutral in (None, {}) and config[key] in (None, {}, [])):
            raise InvalidAdapter(f"adapter_config.json sets {key}")
    if config.get("peft_type") != "LORA":
        raise InvalidAdapter("adapter_config.json peft_type must be LORA")
    if config.get("lora_dropout", 0.0) not in (0, 0.0):
        raise InvalidAdapter("lora_dropout must be 0")
    rank, alpha, modules = config.get("r"), config.get("lora_alpha"), config.get("target_modules")
    try:
        for key, value in (("rank", rank), ("alpha", alpha)):
            bound = recipe.bound(key)
            if bound is not None:
                bound.check(value)
        modules_bound = recipe.bound("target_modules")
        if isinstance(modules, str) or modules_bound is None:
            raise InvalidAdapter("target_modules must be a list of allowed module names")
        modules = modules_bound.check(modules)
    except InvalidAdapter:
        raise
    except Exception as exc:  # BatchRejected from the published bound
        raise InvalidAdapter(f"adapter_config.json is outside the miner bounds: {exc}") from None
    if type(rank) is not int or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise InvalidAdapter("adapter_config.json r / lora_alpha are not valid numbers")
    return rank, float(alpha), tuple(modules)


def check_and_convert(ckpt_dir: Path, recipe: Recipe, base_shapes: Mapping[str, tuple[int, int]],
                      dest: Path, *, base_hash: str = "", max_bytes: int = 8 * 1024 ** 3) -> Checked:
    """Validate one complete checkpoint and write the PEFT pair into ``dest``. Raises ``InvalidAdapter``."""
    import numpy as np
    ckpt_dir = Path(ckpt_dir)
    try:
        config = json.loads(read_regular(ckpt_dir / ADAPTER_CONFIG, MAX_CONFIG_BYTES))
    except (ValueError, UnicodeDecodeError) as exc:
        if isinstance(exc, InvalidAdapter):
            raise
        raise InvalidAdapter("adapter_config.json is not JSON") from None
    rank, alpha, modules = check_config(config, recipe)
    expected = {}
    for path, (out_features, in_features) in base_shapes.items():
        if path.rsplit(".", 1)[-1] in modules:
            expected[f"base_model.model.{path}.lora_A.weight"] = [rank, in_features]
            expected[f"base_model.model.{path}.lora_B.weight"] = [out_features, rank]
    if not expected:
        raise InvalidAdapter("the base model has none of the target modules")
    data = read_regular(ckpt_dir / ADAPTER_MODEL, max_bytes)
    header, start = parse_safetensors(data)
    if set(header) != set(expected):
        raise InvalidAdapter(f"tensor names differ from the base model's target modules ({len(header)} vs {len(expected)})")
    tensors, dtypes = {}, set()
    for name, info in header.items():
        if info["shape"] != expected[name]:
            raise InvalidAdapter("a LoRA tensor shape does not match the base model")
        low, high = info["data_offsets"]
        values = to_float32(data[start + low:start + high], info["dtype"])
        if not bool(np.isfinite(values).all()):
            raise InvalidAdapter("a LoRA tensor holds a value that is not finite")
        tensors[name] = values.reshape(info["shape"])
        dtypes.add(info["dtype"])
    scale = alpha / rank
    total = 0.0
    for name in tensors:
        if not name.endswith(".lora_A.weight"):
            continue
        a = tensors[name].astype(np.float64)
        b = tensors[name[: -len("lora_A.weight")] + "lora_B.weight"].astype(np.float64)
        total += float(((b.T @ b) * (a @ a.T)).sum())  # ||B A||_F^2, as train_job.save
    norm = scale * math.sqrt(max(0.0, total))
    ceiling = recipe.bound("global_norm_cap")
    cap = ceiling.high if ceiling is not None else recipe.global_norm_cap
    if not math.isfinite(norm) or (cap is not None and norm > cap * (1 + 1e-6)):
        raise InvalidAdapter("the adapter update norm is above the global_norm_cap ceiling")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    encoded = {name: (expected[name], np.ascontiguousarray(values, dtype="<f4").tobytes()) for name, values in tensors.items()}
    (dest / ADAPTER_MODEL).write_bytes(encode_safetensors(encoded))
    clean = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_hash, "r": rank,
             "lora_alpha": float(alpha),
             "lora_dropout": 0.0, "bias": "none",
             "target_modules": [name for name in recipe.bound("target_modules").choices if name in modules]
             if recipe.bound("target_modules") is not None else list(modules), "inference_mode": True}
    (dest / ADAPTER_CONFIG).write_bytes(canonical_json(clean))
    return Checked(rank, alpha, modules, norm, len(tensors), ",".join(sorted(dtypes)))
