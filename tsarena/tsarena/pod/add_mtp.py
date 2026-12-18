"""Fetch upstream Qwen3.5 MTP tensors via HTTP Range requests and overlay onto a base model.

The SN120 folded/merged base drops ``mtp.*`` tensors, even though ``config.json``
keeps ``text_config.mtp_num_hidden_layers = 1``. This tool reads the upstream
safetensors index, fetches only the 8-byte header length, JSON header, and exact
byte ranges of ``mtp.*`` tensors via HTTP Range requests (never downloading full
shards), verifies tensor shapes against the base config, writes
``OUT/mtp.safetensors``, symlinks every other file from ``BASE``, and writes an
updated ``OUT/model.safetensors.index.json``.

Usage:
    python -m tsarena.pod.add_mtp --base BASE_DIR --out OUT_DIR \\
      [--repo Qwen/Qwen3.5-9B] [--revision main]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_REPO = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_REVISION = "main"
MTP_FILENAME = "mtp.safetensors"
INDEX_FILENAME = "model.safetensors.index.json"

DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def dtype_nbytes(dtype: str) -> int:
    key = str(dtype).upper()
    if key not in DTYPE_SIZES:
        raise ValueError(f"unsupported safetensors dtype: {dtype!r}")
    return DTYPE_SIZES[key]


def expected_tensor_nbytes(dtype: str, shape: Sequence[int]) -> int:
    return math.prod(int(d) for d in shape) * dtype_nbytes(dtype)


def parse_safetensors_header_len(first_8_bytes: bytes) -> int:
    if len(first_8_bytes) != 8:
        raise ValueError(f"expected 8 bytes for safetensors header length, got {len(first_8_bytes)}")
    n = int(struct.unpack("<Q", first_8_bytes)[0])
    if n <= 0 or n > 256 * 1024 * 1024:
        raise ValueError(f"implausible safetensors header length: {n}")
    return n


def parse_safetensors_header(header_bytes: bytes) -> dict[str, Any]:
    doc = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("safetensors header JSON must be an object")
    return doc


def plan_shard_ranges(
    header: Mapping[str, Any],
    header_len: int,
    tensor_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Compute exact inclusive HTTP byte ranges ``[abs_start, abs_end]`` for tensors in a shard."""
    data_base = 8 + int(header_len)
    plan: list[dict[str, Any]] = []
    for name in sorted(tensor_names):
        if name not in header:
            raise KeyError(f"tensor {name!r} missing from safetensors shard header")
        meta = header[name]
        dtype = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        size = end - start
        exp = expected_tensor_nbytes(dtype, shape)
        if size != exp:
            raise ValueError(
                f"tensor {name!r} byte length {size} != expected {exp} for dtype={dtype} shape={shape}"
            )
        plan.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "rel_start": start,
                "rel_end": end,
                "abs_start": data_base + start,
                "abs_end": data_base + end - 1,
                "nbytes": size,
            }
        )
    return plan


def encode_safetensors(
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Serialize ``{name: (dtype, shape, raw_bytes)}`` into a valid safetensors byte buffer."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        dtype, shape, raw = tensors[name]
        shape_list = [int(d) for d in shape]
        exp = expected_tensor_nbytes(dtype, shape_list)
        if len(raw) != exp:
            raise ValueError(f"tensor {name!r}: raw len {len(raw)} != expected {exp}")
        header[name] = {
            "dtype": str(dtype),
            "shape": shape_list,
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def is_mtp_tensor(name: str) -> bool:
    return name.startswith("mtp.") or ".mtp." in name


def verify_mtp_shapes(
    tensor_metas: Mapping[str, tuple[str, Sequence[int]]],
    base_config: Mapping[str, Any],
) -> None:
    """Verify fetched ``mtp.*`` tensor shapes match the base model's ``config.json``."""
    if not tensor_metas:
        raise ValueError("no mtp.* tensors found")
    text_cfg = base_config.get("text_config") if isinstance(base_config.get("text_config"), Mapping) else base_config
    hidden = int(text_cfg["hidden_size"])
    inter = text_cfg.get("intermediate_size")
    inter = int(inter) if inter is not None else None
    n_heads = text_cfg.get("num_attention_heads")
    n_heads = int(n_heads) if n_heads is not None else None
    n_kv = text_cfg.get("num_key_value_heads")
    n_kv = int(n_kv) if n_kv is not None else None
    head_dim = text_cfg.get("head_dim")
    if head_dim is not None:
        head_dim = int(head_dim)
    elif n_heads:
        head_dim = hidden // n_heads

    saw_fc = False
    for name, (dtype, shape_seq) in sorted(tensor_metas.items()):
        _ = dtype_nbytes(dtype)
        shape = [int(d) for d in shape_seq]
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"invalid shape for {name}: {shape}")

        if name.endswith("mtp.fc.weight") or name == "mtp.fc.weight":
            saw_fc = True
            if shape != [hidden, 2 * hidden]:
                raise ValueError(f"{name}: expected [{hidden}, {2 * hidden}], got {shape}")
        elif any(
            name.endswith(suf)
            for suf in (
                ".pre_fc_norm_embedding.weight",
                ".pre_fc_norm_hidden.weight",
                ".norm.weight",
                ".input_layernorm.weight",
                ".post_attention_layernorm.weight",
            )
        ):
            if shape != [hidden]:
                raise ValueError(f"{name}: expected [{hidden}], got {shape}")
        elif name.endswith(".q_norm.weight") or name.endswith(".k_norm.weight"):
            if head_dim is not None and shape != [head_dim]:
                raise ValueError(f"{name}: expected [{head_dim}], got {shape}")
        elif name.endswith(".self_attn.q_proj.weight"):
            if len(shape) != 2 or shape[1] != hidden:
                raise ValueError(f"{name}: expected [*, {hidden}], got {shape}")
            if head_dim is not None and shape[0] % head_dim != 0:
                raise ValueError(f"{name}: out_features {shape[0]} not divisible by head_dim={head_dim}")
            if n_heads is not None and head_dim is not None:
                # Qwen3.5 full attention uses gated Q (2 * n_heads * head_dim) or standard (n_heads * head_dim).
                if shape[0] not in (n_heads * head_dim, 2 * n_heads * head_dim):
                    raise ValueError(
                        f"{name}: expected out_features in ({n_heads * head_dim}, {2 * n_heads * head_dim}), got {shape}"
                    )
        elif name.endswith(".self_attn.k_proj.weight") or name.endswith(".self_attn.v_proj.weight"):
            if len(shape) != 2 or shape[1] != hidden:
                raise ValueError(f"{name}: expected [*, {hidden}], got {shape}")
            if n_kv is not None and head_dim is not None and shape[0] != n_kv * head_dim:
                raise ValueError(f"{name}: expected [{n_kv * head_dim}, {hidden}], got {shape}")
        elif name.endswith(".self_attn.o_proj.weight"):
            if len(shape) != 2 or shape[0] != hidden:
                raise ValueError(f"{name}: expected [{hidden}, *], got {shape}")
            if n_heads is not None and head_dim is not None and shape[1] != n_heads * head_dim:
                raise ValueError(f"{name}: expected [{hidden}, {n_heads * head_dim}], got {shape}")
        elif name.endswith(".mlp.gate_proj.weight") or name.endswith(".mlp.up_proj.weight"):
            if inter is not None and shape != [inter, hidden]:
                raise ValueError(f"{name}: expected [{inter}, {hidden}], got {shape}")
        elif name.endswith(".mlp.down_proj.weight"):
            if inter is not None and shape != [hidden, inter]:
                raise ValueError(f"{name}: expected [{hidden}, {inter}], got {shape}")

    if not saw_fc:
        raise ValueError("expected mtp.fc.weight among fetched mtp.* tensors")


def http_get_bytes(url: str, *, byte_range: tuple[int, int] | None = None, timeout: float = 120.0) -> bytes:
    """Fetch a URL or exact inclusive byte range ``(start, end)`` using stdlib urllib."""
    headers = {"User-Agent": "tsarena-add-mtp/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    if byte_range is not None:
        start, end = int(byte_range[0]), int(byte_range[1])
        headers["Range"] = f"bytes={start}-{end}"
        expected_len = end - start + 1
    else:
        expected_len = None

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if byte_range is not None and status != 206:
            raise RuntimeError(
                f"expected HTTP 206 Partial Content for range {byte_range} on {url}, got HTTP {status}"
            )
        data = resp.read()
    if expected_len is not None and len(data) != expected_len:
        raise RuntimeError(f"range {byte_range} on {url} returned {len(data)} bytes, expected {expected_len}")
    return data


def _hf_resolve_url(repo: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def _read_local_safetensors_weight_map(path: Path, filename: str) -> tuple[dict[str, str], int]:
    with path.open("rb") as f:
        hlen = parse_safetensors_header_len(f.read(8))
        header = parse_safetensors_header(f.read(hlen))
    wmap: dict[str, str] = {}
    total_size = 0
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        wmap[name] = filename
        s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        total_size += e - s
    return wmap, total_size


def add_mtp_to_base(
    base_dir: Path,
    out_dir: Path,
    *,
    repo: str = DEFAULT_REPO,
    revision: str = DEFAULT_REVISION,
    fetch_fn: Callable[..., bytes] = http_get_bytes,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch ``mtp.*`` tensors via HTTP Range requests and build ``out_dir`` overlay."""
    base = Path(base_dir).resolve()
    out = Path(out_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"base dir does not exist: {base}")
    cfg_path = base / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"base config.json missing: {cfg_path}")
    base_config = json.loads(cfg_path.read_text(encoding="utf-8"))

    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"output directory already exists and is non-empty: {out}")

    # 1) Fetch upstream index.
    index_url = _hf_resolve_url(repo, revision, INDEX_FILENAME)
    upstream_index = json.loads(fetch_fn(index_url).decode("utf-8"))
    upstream_wmap = upstream_index.get("weight_map") or {}
    shards_to_tensors: dict[str, list[str]] = {}
    for name, shard in upstream_wmap.items():
        if is_mtp_tensor(name):
            shards_to_tensors.setdefault(str(shard), []).append(str(name))
    if not shards_to_tensors:
        raise RuntimeError(f"no mtp.* tensors found in {index_url}")

    # 2) For each needed shard, Range-fetch header len, header JSON, and exact tensor byte ranges.
    fetched: dict[str, tuple[str, list[int], bytes]] = {}
    total_range_bytes = 0
    for shard, names in sorted(shards_to_tensors.items()):
        shard_url = _hf_resolve_url(repo, revision, shard)
        hdr_len_bytes = fetch_fn(shard_url, byte_range=(0, 7))
        total_range_bytes += len(hdr_len_bytes)
        header_len = parse_safetensors_header_len(hdr_len_bytes)
        hdr_bytes = fetch_fn(shard_url, byte_range=(8, 8 + header_len - 1))
        total_range_bytes += len(hdr_bytes)
        header = parse_safetensors_header(hdr_bytes)
        for item in plan_shard_ranges(header, header_len, names):
            raw = fetch_fn(shard_url, byte_range=(item["abs_start"], item["abs_end"]))
            total_range_bytes += len(raw)
            fetched[item["name"]] = (item["dtype"], item["shape"], raw)

    # 3) Verify shapes against base config.json.
    verify_mtp_shapes({k: (v[0], v[1]) for k, v in fetched.items()}, base_config)

    # 4) Write OUT/mtp.safetensors and symlink all other files from BASE.
    out.mkdir(parents=True, exist_ok=True)
    mtp_bytes = encode_safetensors(
        fetched,
        metadata={"source_repo": repo, "source_revision": revision},
    )
    mtp_path = out / MTP_FILENAME
    tmp_mtp = out / f".{MTP_FILENAME}.tmp"
    tmp_mtp.write_bytes(mtp_bytes)
    os.replace(tmp_mtp, mtp_path)
    mtp_sha256 = hashlib.sha256(mtp_bytes).hexdigest()

    for entry in sorted(base.iterdir()):
        if entry.name in (INDEX_FILENAME, MTP_FILENAME):
            continue
        dst = out / entry.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(entry.resolve())

    # 5) Write OUT/model.safetensors.index.json = base index + mtp entries.
    base_index_path = base / INDEX_FILENAME
    if base_index_path.is_file():
        out_index = json.loads(base_index_path.read_text(encoding="utf-8"))
        out_wmap = dict(out_index.get("weight_map") or {})
        out_meta = dict(out_index.get("metadata") or {})
    else:
        single = base / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"neither {INDEX_FILENAME} nor model.safetensors found in {base}")
        out_wmap, base_size = _read_local_safetensors_weight_map(single, "model.safetensors")
        out_meta = {"total_size": base_size}
        out_index = {"metadata": out_meta, "weight_map": out_wmap}

    mtp_data_bytes = sum(len(v[2]) for v in fetched.values())
    for name in sorted(fetched.keys()):
        out_wmap[name] = MTP_FILENAME
    if "total_size" in out_meta and isinstance(out_meta["total_size"], int):
        out_meta["total_size"] = int(out_meta["total_size"]) + mtp_data_bytes
    out_index["metadata"] = out_meta
    out_index["weight_map"] = out_wmap

    idx_path = out / INDEX_FILENAME
    tmp_idx = out / f".{INDEX_FILENAME}.tmp"
    tmp_idx.write_text(json.dumps(out_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_idx, idx_path)

    return {
        "base": str(base),
        "out": str(out),
        "repo": repo,
        "revision": revision,
        "shards": sorted(shards_to_tensors.keys()),
        "num_tensors": len(fetched),
        "tensors": sorted(fetched.keys()),
        "mtp_file": str(mtp_path),
        "mtp_bytes": len(mtp_bytes),
        "mtp_data_bytes": mtp_data_bytes,
        "total_range_bytes": total_range_bytes,
        "sha256": mtp_sha256,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tsarena.pod.add_mtp")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = build_parser().parse_args(argv)
    res = add_mtp_to_base(a.base, a.out, repo=a.repo, revision=a.revision, force=a.force)
    print(f"mtp.safetensors sha256={res['sha256']} tensors={res['num_tensors']} bytes={res['mtp_bytes']}", flush=True)
    return res


if __name__ == "__main__":
    main()
