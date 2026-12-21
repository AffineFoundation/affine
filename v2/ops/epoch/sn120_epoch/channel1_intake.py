"""Channel 1 intake for epoch open: Finney ChannelCommitmentOf snapshot, private R2 verification,
and next-epoch SealedBox presigned mailbox publication.

Everything that touches the chain or R2 is injected, so tests (and dry runs) never need live
network access:

- `Channel1ChainReader`: `current_block()`, `metagraph()` (uid -> hotkey) and
  `channel_commitments(hotkeys, channel)` (raw `Commitments.ChannelCommitmentOf` rows).
  `FinneyChannel1Reader` is the read-only live adapter (lazy bittensor import; never submits).
- `fetch_object(object_key) -> bytes | None`: read from the private submissions bucket.
- presigned publishing: `presign_put(object_key, content_type)` and `put_public_json(key, obj)`.

Submission windows: epoch `e` accepts Channel 1 commitments whose payload names epoch `e` and
whose block lies in `(window_close(e-1), window_close(e)]`. `window_close(e)` is the chain block
read when epoch `e + 1` opens (recorded in `epochs/channel1-windows.json`), so the windows tile
the chain without gaps or overlap. Epoch 1 starts at `intake.epoch1_open_block`.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from . import channel1
from . import presigned
from . import state as st
from .cohort import epoch_seat
from .util import atomic_write_json, read_json, utcnow


class IntakeError(RuntimeError):
    """The Channel 1 snapshot could not be taken safely (chain/R2 unavailable, window unknown)."""


@dataclass(frozen=True)
class RawChannelCommitment:
    """One `Commitments.ChannelCommitmentOf(netuid, hotkey, channel)` storage row."""

    hotkey: str
    block: int
    fields: Any


class Channel1ChainReader(Protocol):
    def current_block(self) -> int: ...
    def metagraph(self) -> dict[int, str]: ...
    def channel_commitments(self, hotkeys: Sequence[str], channel: int) -> list[RawChannelCommitment]: ...


def windows_path(root: Path | str) -> Path:
    return st.epochs_dir(root) / "channel1-windows.json"


def load_windows(root: Path | str) -> dict[str, Any]:
    return read_json(windows_path(root), {}) or {}


def submission_window(root: Path | str, epoch_id: int, intake: Mapping[str, Any], snapshot_block: int) -> tuple[int, int]:
    """`(open_block, close_block)` for epoch `epoch_id`'s commitments; `open_block` is exclusive."""
    windows = load_windows(root)
    if epoch_id <= 1 or (not windows and intake.get("epoch1_open_block") is not None):
        first = intake.get("epoch1_open_block")
        if first is None:
            raise IntakeError("intake.epoch1_open_block is not set; the epoch 1 submission window is unknown")
        open_block = int(first) - 1
    else:
        prev = (windows.get(str(epoch_id)) or {}).get("open_block")
        if prev is None:
            raise IntakeError(f"no recorded window start for epoch {epoch_id} (epoch {epoch_id - 1} open did not record it)")
        open_block = int(prev)
    if snapshot_block <= open_block:
        raise IntakeError(f"snapshot block {snapshot_block} is not after window start {open_block}")
    return open_block, int(snapshot_block)


def record_next_window_start(root: Path | str, epoch_id: int, block: int) -> None:
    """Record that commitments for epoch `epoch_id + 1` start after `block` (idempotent)."""
    doc = load_windows(root)
    key = str(epoch_id + 1)
    if key not in doc:
        doc[key] = {"open_block": int(block), "recorded_by_epoch": int(epoch_id), "at": utcnow()}
        atomic_write_json(windows_path(root), doc)


def parse_rows(rows: Sequence[RawChannelCommitment], metagraph: Mapping[int, str], channel: int) -> list[channel1.Channel1Commitment]:
    uid_of = {hk: uid for uid, hk in metagraph.items()}
    out: list[channel1.Channel1Commitment] = []
    for row in rows:
        uid = uid_of.get(row.hotkey)
        if uid is None:
            continue  # deregistered hotkey: its commitment no longer counts
        parsed = channel1.decode_commitment_fields(row.fields)
        if parsed is None:
            continue
        out.append(channel1.Channel1Commitment(uid=int(uid), hotkey=row.hotkey, epoch=parsed.epoch, sha256=parsed.sha256,
                                               object_key=parsed.object_key, block=int(row.block), channel=int(channel),
                                               raw_payload=parsed.raw_text))
    return out


def snapshot_path(root: Path | str, epoch_id: int) -> Path:
    return st.epochs_dir(root) / f"epoch-{epoch_id:04d}.channel1-snapshot.json"


def cohort_from_snapshot(snapshot: channel1.SnapshotResult, epoch_id: int) -> tuple[list[dict], list[dict]]:
    cohort = []
    for sub in snapshot.accepted:
        cohort.append({
            "uid": sub.uid, "hotkey": sub.hotkey, "coldkey": None, "batch_sha256": sub.sha256,
            "credit": f"channel1:e{epoch_id:04d}:{sub.uid}:{sub.block}", "credited_rollouts": 1,
            "confirm_ts": sub.block, "source": "channel1", "carry_count": 0, "swapped_from": None,
            "status": "waiting", "seats_run": [], "queue_pos": sub.queue_pos + 1,
            "seat": epoch_seat(sub.uid, sub.hotkey, sub.sha256, epoch_id),
            "commit_block": sub.block, "object_key": sub.object_key,
        })
    exclusions = [{"uid": r.uid, "hotkey": r.hotkey, "reason": f"channel1_{r.reason}", "block": r.block}
                  for r in snapshot.rejected]
    return cohort, exclusions


def take_snapshot(root: Path | str, epoch_id: int, intake: Mapping[str, Any], reader: Channel1ChainReader,
                  fetch_object: Callable[[str], bytes | None], *, snapshot_block: int | None = None) -> dict[str, Any]:
    """Read, filter and verify epoch `epoch_id`'s Channel 1 commitments. Read-only."""
    if reader is None or fetch_object is None:
        raise IntakeError("channel1 intake needs a chain reader and a private submissions reader")
    try:
        block = int(snapshot_block if snapshot_block is not None else reader.current_block())
        metagraph = {int(uid): str(hk) for uid, hk in reader.metagraph().items()}
        rows = reader.channel_commitments(sorted(metagraph.values()), int(intake["channel"]))
    except IntakeError:
        raise
    except Exception as exc:  # noqa: BLE001 - any chain failure must stop the open, never guess
        raise IntakeError(f"chain read failed: {type(exc).__name__}: {exc}") from exc
    open_block, close_block = submission_window(root, epoch_id, intake, block)
    commits = parse_rows(rows, metagraph, int(intake["channel"]))

    def fetch(key: str) -> bytes | None:
        try:
            return fetch_object(key)
        except FileNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001
            raise IntakeError(f"private submissions read failed for {key}: {type(exc).__name__}") from exc

    # open_block is exclusive: a commitment in the block that closed the previous window belongs to it.
    snap = channel1.verify_epoch_snapshot(commits, epoch=epoch_id, open_block=open_block + 1, close_block=close_block,
                                          fetch_object=fetch, registered_hotkeys=metagraph,
                                          channel=int(intake["channel"]))
    cohort, exclusions = cohort_from_snapshot(snap, epoch_id)
    return {
        "schema": "sn120-channel1-snapshot-v1", "epoch": epoch_id, "netuid": int(intake["netuid"]),
        "channel": int(intake["channel"]), "open_block_exclusive": open_block, "close_block": close_block,
        "snapshot_block": block, "metagraph_hotkeys": len(metagraph), "channel_rows": len(rows),
        "accepted": [asdict(a) for a in snap.accepted], "rejected": [asdict(r) for r in snap.rejected],
        "cohort": cohort, "exclusions": exclusions,
    }


def frozen_snapshot(root: Path | str, epoch_id: int) -> dict[str, Any] | None:
    return read_json(snapshot_path(root, epoch_id), None)


def save_snapshot(root: Path | str, doc: Mapping[str, Any]) -> None:
    atomic_write_json(snapshot_path(root, int(doc["epoch"])), dict(doc))


def presigned_record_path(root: Path | str, epoch_id: int) -> Path:
    return st.epochs_dir(root) / f"epoch-{epoch_id:04d}.presigned-published.json"


def publish_next_presigned(root: Path | str, epoch_id: int, intake: Mapping[str, Any], reader: Channel1ChainReader,
                           presign_put: Callable[[str, str], str], put_public_json: Callable[[str, Mapping[str, Any]], None],
                           *, now: _dt.datetime | None = None) -> dict[str, Any]:
    """Publish sealed PUT URLs for epoch `epoch_id + 1` to every registered metagraph hotkey (once per epoch)."""
    target = epoch_id + 1
    done = read_json(presigned_record_path(root, target), None)
    if done:
        return done
    if presign_put is None or put_public_json is None:
        raise IntakeError("presigned publishing needs presign_put and put_public_json")
    try:
        metagraph = {int(uid): str(hk) for uid, hk in reader.metagraph().items()}
    except Exception as exc:  # noqa: BLE001
        raise IntakeError(f"chain read failed: {type(exc).__name__}: {exc}") from exc
    burn_uid = intake.get("burn_uid", 0)
    hotkeys = {uid: hk for uid, hk in metagraph.items() if uid != burn_uid}
    now = now or _dt.datetime.now(_dt.timezone.utc)
    expires = now + _dt.timedelta(seconds=int(intake["presigned_ttl_s"]))
    manifest = presigned.publish_epoch_presigned_urls(
        target, hotkeys, presign_put=presign_put, put_public_json=put_public_json, expires_at=expires,
        max_bytes=int(intake["max_batch_bytes"]), content_type=str(intake["content_type"]),
        bucket=intake.get("submissions_bucket"))
    record = {"epoch": target, "published_count": manifest["published_count"], "skipped_count": manifest["skipped_count"],
              "expires_at": manifest["expires_at"], "manifest_key": presigned.presigned_manifest_key(target), "at": utcnow()}
    atomic_write_json(presigned_record_path(root, target), record)
    return record


class FinneyChannel1Reader:
    """Read-only Finney adapter over the bittensor SDK substrate connection. It never signs or submits."""

    def __init__(self, substrate: Any, netuid: int = channel1.SN120_NETUID) -> None:
        self.substrate, self.netuid = substrate, int(netuid)

    @classmethod
    def connect(cls, network: str = "finney", netuid: int = channel1.SN120_NETUID) -> "FinneyChannel1Reader":
        import bittensor  # lazy: only the live validator needs the chain extra

        chain = bittensor.Subtensor(network)
        substrate = getattr(chain, "substrate", chain)
        return cls(substrate, netuid)

    def current_block(self) -> int:
        if hasattr(self.substrate, "get_block_number"):
            return int(self.substrate.get_block_number(None))
        return int(self.substrate.block)

    def metagraph(self) -> dict[int, str]:
        out: dict[int, str] = {}
        if hasattr(self.substrate, "get_block_number"):
            pairs = self.substrate.query_map("SubtensorModule", "Keys", [self.netuid], page_size=256)
        else:
            raw = self.substrate.query_map(("SubtensorModule", "Keys"), [self.netuid])
            pairs = raw.items() if isinstance(raw, dict) else raw
        for key, value in pairs:
            uid = int(getattr(key, "value", key))
            out[uid] = str(getattr(value, "value", value))
        return out

    def channel_commitments(self, hotkeys: Sequence[str], channel: int) -> list[RawChannelCommitment]:
        rows: list[RawChannelCommitment] = []
        ch = int(channel)
        if not hasattr(self.substrate, "get_block_number") and hasattr(self.substrate, "query_batch"):
            hks = list(hotkeys)
            for start in range(0, len(hks), 256):
                chunk = hks[start:start + 256]
                vals = self.substrate.query_batch(
                    ("Commitments", "ChannelCommitmentOf"),
                    [[self.netuid, hk, ch] for hk in chunk],
                )
                for hk, res in zip(chunk, vals):
                    val = getattr(res, "value", res)
                    if not val:
                        continue
                    rows.append(RawChannelCommitment(hotkey=hk, block=int(val.get("block", 0)),
                                                     fields=(val.get("info") or {}).get("fields") or []))
            return rows
        for hk in hotkeys:
            if hasattr(self.substrate, "get_block_number"):
                res = self.substrate.query("Commitments", "ChannelCommitmentOf", [self.netuid, hk, ch])
            else:
                res = self.substrate.query(("Commitments", "ChannelCommitmentOf"), [self.netuid, hk, ch])
            val = getattr(res, "value", res)
            if not val:
                continue
            rows.append(RawChannelCommitment(hotkey=hk, block=int(val.get("block", 0)),
                                             fields=(val.get("info") or {}).get("fields") or []))
        return rows


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def make_live_r2_hooks(intake: Mapping[str, Any]) -> tuple[
    Callable[[str], bytes | None],
    Callable[[str, str], str],
    Callable[[str, Mapping[str, Any]], None] | None,
]:
    """Build live boto3 S3 hooks for private submissions R2 and public presigned-URL R2."""
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    import json as _json

    priv_path = intake.get("private_r2_credentials")
    if not priv_path:
        raise IntakeError("intake.private_r2_credentials is not set")
    priv = read_json(priv_path)
    if not isinstance(priv, dict):
        raise IntakeError(f"could not read private_r2_credentials at {priv_path}")
    priv_bucket = str(intake.get("submissions_bucket") or priv.get("R2_BUCKET") or "")
    priv_endpoint = str(priv.get("R2_ENDPOINT") or "")
    if not priv_bucket or not priv_endpoint:
        raise IntakeError("private R2 credentials missing R2_BUCKET or R2_ENDPOINT")

    s3_cfg = Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"})
    priv_client = boto3.client(
        "s3",
        endpoint_url=priv_endpoint,
        aws_access_key_id=str(priv["R2_ACCESS_KEY_ID"]),
        aws_secret_access_key=str(priv["R2_SECRET_ACCESS_KEY"]),
        region_name="auto",
        config=s3_cfg,
    )
    ttl = int(intake.get("presigned_ttl_s", 172800))

    def fetch_submission(object_key: str) -> bytes | None:
        try:
            resp = priv_client.get_object(Bucket=priv_bucket, Key=object_key)
            return resp["Body"].read()
        except ClientError as exc:
            code = str((exc.response or {}).get("Error", {}).get("Code", ""))
            if code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise

    def presign_put(object_key: str, content_type: str) -> str:
        return priv_client.generate_presigned_url(
            "put_object",
            Params={"Bucket": priv_bucket, "Key": object_key, "ContentType": content_type},
            ExpiresIn=ttl,
        )

    put_public_json: Callable[[str, Mapping[str, Any]], None] | None = None
    pub_env_path = intake.get("public_r2_env")
    pub_bucket = intake.get("public_r2_bucket")
    if pub_env_path and pub_bucket:
        pub_env = _parse_env_file(Path(pub_env_path))
        pub_endpoint = str(intake.get("public_r2_endpoint") or pub_env.get("R2_ENDPOINT") or priv_endpoint)
        pub_client = boto3.client(
            "s3",
            endpoint_url=pub_endpoint,
            aws_access_key_id=str(pub_env.get("R2_ACCESS_KEY_ID") or pub_env.get("SN120_R2_ACCESS_KEY_ID") or ""),
            aws_secret_access_key=str(pub_env.get("R2_SECRET_ACCESS_KEY") or pub_env.get("SN120_R2_SECRET_ACCESS_KEY") or ""),
            region_name="auto",
            config=s3_cfg,
        )

        def _put_pub(key: str, obj: Mapping[str, Any]) -> None:
            body = _json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
            pub_client.put_object(
                Bucket=str(pub_bucket),
                Key=key,
                Body=body,
                ContentType="application/json",
                CacheControl="no-cache, max-age=60",
            )

        put_public_json = _put_pub

    return fetch_submission, presign_put, put_public_json


def wire_live_hooks(cfg: Mapping[str, Any], hooks: Any) -> Any:
    """Populate missing live Finney/R2 hooks when running open_epoch CLI in channel1 mode."""
    intake = cfg.get("intake") or {}
    if intake.get("mode") != "channel1":
        return hooks
    if hooks.channel1_reader is None:
        hooks.channel1_reader = FinneyChannel1Reader.connect(
            network=str(intake.get("network") or "finney"),
            netuid=int(intake.get("netuid", channel1.SN120_NETUID)),
        )
    need_r2 = (
        hooks.fetch_submission is None
        or (intake.get("publish_presigned") and (hooks.presign_put is None or hooks.put_public_json is None))
    )
    if need_r2 and intake.get("private_r2_credentials"):
        fetch_fn, presign_fn, pub_fn = make_live_r2_hooks(intake)
        if hooks.fetch_submission is None:
            hooks.fetch_submission = fetch_fn
        if hooks.presign_put is None:
            hooks.presign_put = presign_fn
        if hooks.put_public_json is None and pub_fn is not None:
            hooks.put_public_json = pub_fn
    return hooks
