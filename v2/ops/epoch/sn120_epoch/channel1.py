"""SN120 Channel 1 dynamic commit-burn intake, snapshot verification & MULTI120 curve spec.

Mirrors Teutonic's SN3 Mechanism 1 Channel 1 design (`Commitments.set_commitment_to`,
`netuid=120`, `mecid=0`, `channel=1`) adapted for SN120's ~200-minute epochs:
- Compact spec-600 payload: `sn120:<epoch>:<sha256>:<object_key>` split into <= 128B RawN fields.
- Epoch snapshot filtering: `open_block <= block <= close_block`, ordered by `(block, uid)`.
- Private R2 object verification: exact `object_key` binding, exact SHA-256 match, and
  byte-identical / canonical duplicate rejection (earliest `(block, uid)` competes).
- Offline/dry-run MULTI120 commit-burn curve builder (NEVER submits on chain).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .presigned import submission_object_key

SN120_NETUID = 120
SN120_MECID = 0
SN120_CHANNEL = 1

PAYLOAD_PREFIX = "sn120:"
MAX_FIELD_BYTES = 128
MAX_FIELDS = 3
RAO_PER_TAO = 1_000_000_000

# Default MULTI120 Channel 1 curve targeting ~8 batches per ~200-min (1000-block) epoch
# with stronger anti-DDoS floor/ramp: ln(2)/ln(1.15) * (1000/617) = 8.04 batches/epoch.
DEFAULT_MIN_BURN_TAO = 0.01
DEFAULT_MAX_BURN_TAO = 10.0
DEFAULT_INCREASE_MULT = 1.15
DEFAULT_HALF_LIFE_BLOCKS = 617


@dataclass(frozen=True)
class BatchCommitmentPayload:
    epoch: int
    sha256: str  # 16..64 lowercase hex chars (full 64-char sha256 by default)
    object_key: str
    raw_text: str


@dataclass(frozen=True)
class CommitBurnInfo:
    netuid: int
    channel: int
    enabled: bool
    burn_rao: int
    min_burn_rao: int
    max_burn_rao: int
    half_life: int
    last_update_block: int

    @property
    def burn_tao(self) -> float:
        return self.burn_rao / RAO_PER_TAO

    @property
    def min_burn_tao(self) -> float:
        return self.min_burn_rao / RAO_PER_TAO

    @property
    def max_burn_tao(self) -> float:
        return self.max_burn_rao / RAO_PER_TAO


@dataclass(frozen=True)
class Channel1Commitment:
    uid: int
    hotkey: str
    epoch: int
    sha256: str
    object_key: str
    block: int
    channel: int = SN120_CHANNEL
    raw_payload: str = ""


@dataclass(frozen=True)
class VerifiedSubmission:
    queue_pos: int
    uid: int
    hotkey: str
    epoch: int
    block: int
    object_key: str
    sha256: str
    content_hash: str
    size_bytes: int


@dataclass(frozen=True)
class RejectedSubmission:
    uid: int
    hotkey: str
    epoch: int
    block: int
    object_key: str
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class SnapshotResult:
    epoch: int
    open_block: int
    close_block: int
    accepted: tuple[VerifiedSubmission, ...] = field(default_factory=tuple)
    rejected: tuple[RejectedSubmission, ...] = field(default_factory=tuple)


def encode_commitment_payload(
    epoch: int,
    sha256_hex: str,
    object_key: str,
    *,
    sha_prefix_len: int = 64,
) -> dict[str, list[list[dict[str, list[int]]]]]:
    """Encode an SN120 batch commitment into spec-600 `CommitmentInfo.fields`.

    Compact format: `sn120:<epoch>:<sha256>:<object_key>`, chunked across up to 3 RawN fields (<=128B each).
    """
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
    clean_sha = sha256_hex.strip().lower()
    if len(clean_sha) < 16 or len(clean_sha) > 64:
        raise ValueError(f"sha256_hex must be 16..64 hex chars, got length {len(clean_sha)}")
    int(clean_sha, 16)
    clean_key = object_key.strip()
    if not clean_key:
        raise ValueError("object_key must be non-empty")

    prefix = clean_sha[: max(16, min(len(clean_sha), sha_prefix_len))]
    text = f"{PAYLOAD_PREFIX}{epoch}:{prefix}:{clean_key}"
    raw = text.encode("utf-8")
    if len(raw) > MAX_FIELD_BYTES * MAX_FIELDS:
        raise ValueError(
            f"Commitment payload ({len(raw)} bytes) exceeds max {MAX_FIELD_BYTES * MAX_FIELDS} bytes"
        )

    fields: list[dict[str, list[int]]] = []
    for i in range(0, len(raw), MAX_FIELD_BYTES):
        chunk = raw[i : i + MAX_FIELD_BYTES]
        fields.append({f"Raw{len(chunk)}": list(chunk)})
    return {"fields": [fields]}


def _extract_field_bytes(field_obj: Any) -> bytes:
    if not isinstance(field_obj, Mapping):
        return b""
    for k, v in field_obj.items():
        if not str(k).startswith("Raw"):
            continue
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
        if isinstance(v, str):
            if v.startswith(("0x", "0X")):
                return bytes.fromhex(v[2:])
            return v.encode("utf-8")
        if isinstance(v, (list, tuple)):
            return bytes(int(x) & 0xFF for x in v)
    return b""


def decode_commitment_fields(fields: Any) -> Optional[BatchCommitmentPayload]:
    """Decode spec-600 `CommitmentInfo.fields` into BatchCommitmentPayload, or None if unrelated."""
    if not fields:
        return None
    flat: list[Any] = []
    for item in fields:
        if isinstance(item, (list, tuple)):
            flat.extend(item)
        else:
            flat.append(item)
    raw = b"".join(_extract_field_bytes(f) for f in flat)
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    if not text:
        return None

    # Support compact format: sn120:<epoch>:<sha256>:<object_key>
    if text.startswith(PAYLOAD_PREFIX):
        rest = text[len(PAYLOAD_PREFIX) :]
        parts = rest.split(":", 2)
        if len(parts) != 3:
            return None
        epoch_str, sha_str, key_str = parts
        try:
            epoch = int(epoch_str)
            clean_sha = sha_str.strip().lower()
            if epoch < 0 or len(clean_sha) < 16 or len(clean_sha) > 64:
                return None
            int(clean_sha, 16)
        except ValueError:
            return None
        clean_key = key_str.strip()
        if not clean_key:
            return None
        return BatchCommitmentPayload(epoch=epoch, sha256=clean_sha, object_key=clean_key, raw_text=text)

    # Also accept compact JSON payload {"epoch": ..., "sha256": ..., "object_key": ...}
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        epoch = obj.get("epoch")
        sha_str = obj.get("sha256")
        key_str = obj.get("object_key")
        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch < 0
            or not isinstance(sha_str, str)
            or not isinstance(key_str, str)
        ):
            return None
        clean_sha = sha_str.strip().lower()
        clean_key = key_str.strip()
        if len(clean_sha) < 16 or len(clean_sha) > 64 or not clean_key:
            return None
        try:
            int(clean_sha, 16)
        except ValueError:
            return None
        return BatchCommitmentPayload(epoch=epoch, sha256=clean_sha, object_key=clean_key, raw_text=text)

    return None


def filter_epoch_commitments(
    commitments: Sequence[Channel1Commitment],
    *,
    epoch: int,
    open_block: int,
    close_block: int,
    registered_hotkeys: Optional[Mapping[int, str]] = None,
    channel: int = SN120_CHANNEL,
) -> list[Channel1Commitment]:
    """Filter commitments to the epoch window `[open_block, close_block]`, keep latest per hotkey, sort by `(block, uid)`."""
    if close_block < open_block:
        raise ValueError(f"close_block ({close_block}) < open_block ({open_block})")

    latest_by_hotkey: dict[str, Channel1Commitment] = {}
    for c in commitments:
        if c.channel != channel:
            continue
        if c.epoch != epoch:
            continue
        if c.block < open_block or c.block > close_block:
            continue
        if registered_hotkeys is not None and registered_hotkeys.get(c.uid) != c.hotkey:
            continue
        prev = latest_by_hotkey.get(c.hotkey)
        if prev is None or (c.block, c.uid) >= (prev.block, prev.uid):
            latest_by_hotkey[c.hotkey] = c

    return sorted(latest_by_hotkey.values(), key=lambda c: (c.block, c.uid))


def default_canonical_content_hash(raw: bytes) -> str:
    """Hash batch bytes ignoring top-level `hotkey` if JSON, so hotkey-swapped byte-identical clones collide."""
    try:
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict) and "hotkey" in parsed:
            stripped = {k: v for k, v in parsed.items() if k != "hotkey"}
            canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
            return hashlib.sha256(canonical).hexdigest()
    except Exception:
        pass
    return hashlib.sha256(raw).hexdigest()


def verify_epoch_snapshot(
    commitments: Sequence[Channel1Commitment],
    *,
    epoch: int,
    open_block: int,
    close_block: int,
    fetch_object: Callable[[str], Optional[bytes]],
    registered_hotkeys: Optional[Mapping[int, str]] = None,
    canonical_content_hash: Callable[[bytes], str] = default_canonical_content_hash,
    channel: int = SN120_CHANNEL,
) -> SnapshotResult:
    """Verify Channel 1 commitments against private R2 objects and reject duplicates.

    Checks for each commitment in `(block, uid)` order:
    1. `object_key` matches `submissions/epoch_{e:04d}/uid_{uid:04d}_{hotkey}.json`.
    2. Private R2 object exists.
    3. Exact SHA-256 (or prefix) matches `commitment.sha256`.
    4. Neither raw SHA-256 nor canonical content hash matches an earlier accepted submission.
    """
    ordered = filter_epoch_commitments(
        commitments,
        epoch=epoch,
        open_block=open_block,
        close_block=close_block,
        registered_hotkeys=registered_hotkeys,
        channel=channel,
    )

    accepted: list[VerifiedSubmission] = []
    rejected: list[RejectedSubmission] = []
    seen_raw_sha: dict[str, tuple[int, str]] = {}
    seen_content_hash: dict[str, tuple[int, str]] = {}

    for c in ordered:
        expected_key = submission_object_key(epoch, c.uid, c.hotkey)
        if c.object_key != expected_key:
            rejected.append(
                RejectedSubmission(
                    uid=c.uid,
                    hotkey=c.hotkey,
                    epoch=epoch,
                    block=c.block,
                    object_key=c.object_key,
                    reason="wrong_object_key",
                    detail=f"expected {expected_key}",
                )
            )
            continue

        raw = fetch_object(c.object_key)
        if raw is None:
            rejected.append(
                RejectedSubmission(
                    uid=c.uid,
                    hotkey=c.hotkey,
                    epoch=epoch,
                    block=c.block,
                    object_key=c.object_key,
                    reason="missing_object",
                    detail="object not found in private submissions bucket",
                )
            )
            continue

        actual_sha = hashlib.sha256(raw).hexdigest()
        want_sha = c.sha256.strip().lower()
        if not actual_sha.startswith(want_sha):
            rejected.append(
                RejectedSubmission(
                    uid=c.uid,
                    hotkey=c.hotkey,
                    epoch=epoch,
                    block=c.block,
                    object_key=c.object_key,
                    reason="sha256_mismatch",
                    detail=f"actual={actual_sha[:16]}... committed={want_sha[:16]}...",
                )
            )
            continue

        content_hash = canonical_content_hash(raw)
        if actual_sha in seen_raw_sha or content_hash in seen_content_hash:
            orig = seen_raw_sha.get(actual_sha) or seen_content_hash[content_hash]
            rejected.append(
                RejectedSubmission(
                    uid=c.uid,
                    hotkey=c.hotkey,
                    epoch=epoch,
                    block=c.block,
                    object_key=c.object_key,
                    reason="duplicate_batch",
                    detail=f"duplicate of earlier uid={orig[0]} hotkey={orig[1]}",
                )
            )
            continue

        seen_raw_sha[actual_sha] = (c.uid, c.hotkey)
        seen_content_hash[content_hash] = (c.uid, c.hotkey)
        accepted.append(
            VerifiedSubmission(
                queue_pos=len(accepted),
                uid=c.uid,
                hotkey=c.hotkey,
                epoch=epoch,
                block=c.block,
                object_key=c.object_key,
                sha256=actual_sha,
                content_hash=content_hash,
                size_bytes=len(raw),
            )
        )

    return SnapshotResult(
        epoch=epoch,
        open_block=open_block,
        close_block=close_block,
        accepted=tuple(accepted),
        rejected=tuple(rejected),
    )


U64F64_ONE = 1 << 64


def u64f64_bits(value: float | str) -> int:
    """Encode a decimal multiplier as substrate `fixed::types::U64F64` raw bits.

    Uses exact decimal arithmetic truncated toward zero, matching `U64F64::from_num`
    (Finney SN3 Channel 1 stores 1.09 as 20106951040343411261; float rounding gives
    20106951040343412736, which is wrong).
    """
    from decimal import Decimal, ROUND_DOWN

    d = Decimal(str(value))
    return int((d * Decimal(U64F64_ONE)).to_integral_value(rounding=ROUND_DOWN))


SLIPPAGE_FACTOR = 1.25
SLIPPAGE_BUFFER_RAO = 10_000_000  # +0.01 TAO


def slippage_max_burn_rao(live_burn_rao: int, *, factor: float = SLIPPAGE_FACTOR, buffer_rao: int = SLIPPAGE_BUFFER_RAO) -> int:
    """Miner-side `max_burn` for `Commitments.set_commitment_to`: int(live_burn * 1.25) + 0.01 TAO.

    The call fails instead of paying more than `max_burn`, so a miner that signs after
    someone else bumped the price is protected, while small normal bumps still go through.
    """
    live = int(live_burn_rao)
    if live < 0:
        raise ValueError(f"live_burn_rao must be >= 0, got {live_burn_rao}")
    if factor < 1.0 or buffer_rao < 0:
        raise ValueError("factor must be >= 1.0 and buffer_rao >= 0")
    return int(live * factor) + int(buffer_rao)


def build_set_commitment_call_spec(
    *,
    hotkey_ss58: str,
    epoch: int,
    sha256_hex: str,
    object_key: str,
    max_burn_rao: int,
    netuid: int = SN120_NETUID,
    mecid: int = SN120_MECID,
    channel: int = SN120_CHANNEL,
) -> dict[str, Any]:
    """Build an offline/dry-run `Commitments.set_commitment_to` call specification."""
    if max_burn_rao < 0:
        raise ValueError(f"max_burn_rao must be >= 0, got {max_burn_rao}")
    info = encode_commitment_payload(epoch, sha256_hex, object_key)
    return {
        "dry_run": True,
        "pallet": "Commitments",
        "call": "set_commitment_to",
        "call_params": {
            "netuid": int(netuid),
            "mecid": int(mecid),
            "channel": int(channel),
            "hotkey": hotkey_ss58,
            "info": info,
            "max_burn": int(max_burn_rao),
        },
    }


ADMIN_UTILS_COMMIT_BURN_CALLS = (
    "sudo_set_commit_burn_max",
    "sudo_set_commit_burn_min",
    "sudo_set_commit_burn_half_life",
    "sudo_set_commit_burn_increase_mult",
    "sudo_set_commit_burn_enabled",
)


def build_multi120_commit_burn_curve_spec(
    *,
    netuid: int = SN120_NETUID,
    mecid: int = SN120_MECID,
    channel: int = SN120_CHANNEL,
    min_burn_tao: float = DEFAULT_MIN_BURN_TAO,
    max_burn_tao: float = DEFAULT_MAX_BURN_TAO,
    increase_mult: float = DEFAULT_INCREASE_MULT,
    half_life: int = DEFAULT_HALF_LIFE_BLOCKS,
    enabled: bool = True,
) -> dict[str, Any]:
    """Build an offline/dry-run MULTI120 Channel 1 commit-burn curve specification.

    DOES NOT submit anything on chain. On Finney the curve is set with five subnet-owner
    `AdminUtils` calls (there is no single `Commitments.set_commit_burn_config` call):
    max, min, half_life, increase_mult, enabled, each taking (netuid, mecid=0, channel=1, value).
    The max is set before the min because an unset config has max_burn = 0 and
    `sudo_set_commit_burn_min` rejects a floor above the current ceiling. `enabled` goes last
    so the channel never charges with half-configured parameters.

    Storage `Commitments.CommitBurnConfig` is keyed by (netuid, channel) only (no mecid);
    for mecid 0 the storage index is the netuid.
    Equilibrium batches per half-life = ln(2) / ln(increase_mult).
    """
    if min_burn_tao <= 0 or max_burn_tao < min_burn_tao:
        raise ValueError("Require 0 < min_burn_tao <= max_burn_tao")
    if not 1.0 < increase_mult <= 3.0:
        raise ValueError("increase_mult must be in (1.0, 3.0]")
    if not 1 <= int(half_life) <= 65535:
        raise ValueError("half_life must be a u16 in 1..=65535 blocks")

    min_burn_rao = round(min_burn_tao * RAO_PER_TAO)
    max_burn_rao = round(max_burn_tao * RAO_PER_TAO)
    target_batches_per_epoch = math.log(2.0) / math.log(increase_mult)
    base = {"netuid": int(netuid), "mecid": int(mecid), "channel": int(channel)}
    values: dict[str, Any] = {
        "sudo_set_commit_burn_max": int(max_burn_rao),
        "sudo_set_commit_burn_min": int(min_burn_rao),
        "sudo_set_commit_burn_half_life": int(half_life),
        "sudo_set_commit_burn_increase_mult": {"bits": u64f64_bits(increase_mult)},
        "sudo_set_commit_burn_enabled": bool(enabled),
    }
    calls = [
        {"order": i + 1, "pallet": "AdminUtils", "call": name, "call_params": {**base, "value" if name != "sudo_set_commit_burn_enabled" else "enabled": values[name]}}
        for i, name in enumerate(ADMIN_UTILS_COMMIT_BURN_CALLS)
    ]

    return {
        "dry_run": True,
        "multisig": "MULTI120",
        "pallet": "AdminUtils",
        "calls": calls,
        "readback": {
            "pallet": "Commitments",
            "storage": "CommitBurnConfig",
            "key": [int(netuid), int(channel)],
            "expected": {
                "enabled": bool(enabled),
                "min_burn": int(min_burn_rao),
                "max_burn": int(max_burn_rao),
                "half_life": int(half_life),
                "increase_mult": {"bits": u64f64_bits(increase_mult)},
            },
        },
        "summary": {
            "min_burn_tao": min_burn_tao,
            "max_burn_tao": max_burn_tao,
            "half_life_blocks": int(half_life),
            "increase_mult": float(increase_mult),
            "approx_half_life_minutes": round(half_life * 12.0 / 60.0, 1),
            "equilibrium_batches_per_half_life": round(target_batches_per_epoch, 2),
            "equilibrium_batches_per_epoch": round(target_batches_per_epoch * 1000 / int(half_life), 2),
        },
    }
