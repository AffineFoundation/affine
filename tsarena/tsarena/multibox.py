"""Multi-box (M x 8xB300) epoch coordinator for SN120 tsarena: 1/M LoRA sharding.

Plugs into tsarena via two callables:
  merge_fn(base_dir, lora_dir, out_dir) -> base_hash
      (default: tsarena.pipeline.merge.merge_lora_to_dir(..., kernel="fixed-order-v1").base_hash)
  swap_fn(new_model_dir) -> None
      (tsarena.pipeline.handoff.swap_king(handle, new_model_dir))

Epoch flow:
  1. plan_epoch(): snapshot pool, deterministic task stream sha256(seed|task) with
     digest checked by each box, LPT-balanced seeded 1/M LoRA assignment.
  2. Each box m (--box-index m --num-boxes M) pulls, trains, and serves only its K/M
     shard, consumes the stream task-major in identical order, and streams graded
     outcomes to R2 every ~30 s.
  3. score_epoch(): common completed task set across all eligible players on all live
     boxes, paired means, seeded tie-break, ALWAYS crowns the top eligible batch
     (no crown bar, no king comparison, no base in crown path, never LoRA minus
     own-box base). Only byte-identical duplicate batches are excluded (earliest-queued
     copy competes). Alarm if any box completes < 80% of the fastest; dead box ->
     crown over live boxes only (or include dead box if its streamed outcomes reach
     min_common, else push its players to next epoch).
  4. publish_crown(): content-addressed LoRA upload (loras/<sha256 of dir>) +
     write-once epochs/<e>/crown.json via S3 PutObject with If-None-Match: *
     (HTTP 412 -> read existing crown and proceed; restarted coordinator never
     crowns twice).
  5. apply_crown() on every box in parallel: verify parent_base_hash -> fetch LoRA
     -> sha256 verify with retry -> fixed-order-v1 merge -> verify expected_base_hash
     -> swap king -> reload trainers. reconcile() quarantines any box off canonical hash.

Sizing defaults (2-6 new batches/hour via chain registration; rate-limited by
commitments: 1 batch per registration per hotkey, K batches per epoch of length T):
  - K in [4, 32] batches/epoch -> K/2 in [2, 16] LoRAs per box (M=2).
  - With L_max = 8 LoRAs/GPU for 35B MoE expert LoRAs:
    - K/2 <= 8 (K <= 16): every GPU serves all K/2 box LoRAs (8x replication).
    - K/2 in [9, 16] (K in [17, 32]): split into 2 GPU groups of 4 GPUs each,
      serving <= 8 LoRAs/GPU (4x replication per LoRA).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import random
import shutil
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

DEFAULT_OUTCOME_STREAM_INTERVAL_S = 30.0
DEFAULT_EPOCH_K_MIN = 4
DEFAULT_EPOCH_K_MAX = 32
DEFAULT_MIN_COMMON = 150
DEFAULT_DRIFT_ALARM = 0.8


# ----------------------------------------------------------------------------- hashing helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_digest(path: Path) -> str:
    """Same construction as tsarena's v2 base_hash: sha256(canonical_json({rel_posix: sha256}))."""
    files = {p.relative_to(path).as_posix(): sha256_file(p) for p in sorted(path.rglob("*")) if p.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _h(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


# ----------------------------------------------------------------------------- duplicate exclusion
def dedupe_batches(
    batches: Sequence[tuple[str, bytes | Path]],
) -> tuple[list[str], dict[str, str]]:
    """Exclude only byte-identical duplicate batches, keeping the earliest-queued copy.

    Args:
        batches: Ordered sequence of ``(batch_id, raw_bytes_or_file_path)`` in queue order
            (earliest queued first).

    Returns:
        ``(eligible_ids, duplicate_of)`` where ``duplicate_of`` maps each excluded
        duplicate ``batch_id`` to the earliest-queued ``batch_id`` it matched.
    """
    seen_sha: dict[str, str] = {}
    eligible: list[str] = []
    duplicates: dict[str, str] = {}
    for batch_id, payload in batches:
        if isinstance(payload, (str, Path)):
            p = Path(payload)
            digest = dir_digest(p) if p.is_dir() else sha256_file(p)
        else:
            digest = hashlib.sha256(bytes(payload)).hexdigest()
        if digest in seen_sha:
            duplicates[batch_id] = seen_sha[digest]
        else:
            seen_sha[digest] = batch_id
            eligible.append(batch_id)
    return eligible, duplicates


# ----------------------------------------------------------------------------- 1. planning
@dataclasses.dataclass(frozen=True)
class EpochPlan:
    epoch: int
    seed: str
    parent_base_hash: str
    boxes: tuple[str, ...]
    assignment: Mapping[str, tuple[str, ...]]   # box -> lora ids
    stream: tuple[str, ...]                     # task ids in issue order, identical on every box
    canary: str | None = None                   # optional A/A bring-up canary (NEVER crowned)

    @property
    def stream_digest(self) -> str:
        return hashlib.sha256("\n".join(self.stream).encode()).hexdigest()

    def box_of(self, lora: str) -> str:
        for b, ls in self.assignment.items():
            if lora in ls:
                return b
        raise KeyError(lora)

    def shard_for_index(self, box_index: int, num_boxes: int | None = None) -> tuple[str, tuple[str, ...]]:
        """Return ``(box_id, assigned_loras)`` for CLI ``--box-index m --num-boxes M``."""
        if num_boxes is not None and num_boxes != len(self.boxes):
            raise ValueError(f"plan has {len(self.boxes)} boxes, got --num-boxes={num_boxes}")
        if not 0 <= box_index < len(self.boxes):
            raise IndexError(f"box_index {box_index} out of range for {len(self.boxes)} boxes")
        b = self.boxes[box_index]
        return b, tuple(self.assignment.get(b, ()))

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        d["assignment"] = {k: list(v) for k, v in self.assignment.items()}
        d["stream_digest"] = self.stream_digest
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "EpochPlan":
        d = json.loads(raw)
        expected_digest = d.pop("stream_digest", None)
        plan = cls(
            epoch=int(d["epoch"]),
            seed=str(d["seed"]),
            parent_base_hash=str(d["parent_base_hash"]),
            boxes=tuple(d["boxes"]),
            assignment={k: tuple(v) for k, v in d["assignment"].items()},
            stream=tuple(d["stream"]),
            canary=d.get("canary"),
        )
        if expected_digest is not None and plan.stream_digest != expected_digest:
            raise ValueError(
                f"EpochPlan stream_digest mismatch: computed={plan.stream_digest[:12]} "
                f"declared={str(expected_digest)[:12]}"
            )
        return plan


def task_stream(seed: str, pool: Sequence[str], n: int) -> tuple[str, ...]:
    """Deterministic draw: order the pool by sha256(seed|task). Every box computes the same list."""
    return tuple(sorted(pool, key=lambda t: _h(seed, "task", t))[:n])


def verify_stream_digest(plan: EpochPlan, local_stream: Sequence[str]) -> str:
    """Box-side check: verify this box's task stream matches ``plan.stream_digest`` before issuing."""
    actual = hashlib.sha256("\n".join(local_stream).encode()).hexdigest()
    if actual != plan.stream_digest:
        raise ValueError(
            f"task stream digest mismatch on epoch {plan.epoch}: "
            f"local={actual[:12]} != plan={plan.stream_digest[:12]}"
        )
    return actual


def assign_shards(
    loras: Sequence[str],
    boxes: Sequence[str],
    seed: str,
    train_cost: Mapping[str, float] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Balanced 1/M split. Order is seeded (not score- or miner-controlled); with train_cost it is LPT
    (longest predicted training first onto the least-loaded box, ties broken by count then seed), so
    box training walls match. Sizes never differ by more than one LoRA."""
    if not boxes:
        raise ValueError("need at least one box")
    order = sorted(loras, key=lambda l: _h(seed, "assign", l))
    if train_cost:
        order = sorted(order, key=lambda l: -float(train_cost.get(l, 0.0)))
    cap = -(-len(loras) // len(boxes)) if loras else 0
    load = {b: 0.0 for b in boxes}
    out: dict[str, list[str]] = {b: [] for b in boxes}
    for l in order:
        cands = [b for b in boxes if len(out[b]) < cap]
        b = min(cands, key=lambda b: (load[b], len(out[b]), _h(seed, "box", b)))
        out[b].append(l)
        load[b] += float(train_cost.get(l, 1.0)) if train_cost else 1.0
    return {b: tuple(v) for b, v in out.items()}


def plan_epoch(
    epoch: int,
    seed: str,
    parent_base_hash: str,
    boxes: Sequence[str],
    loras: Sequence[str],
    pool: Sequence[str],
    n_tasks: int,
    train_cost: Mapping[str, float] | None = None,
    canary: str | None = None,
) -> EpochPlan:
    return EpochPlan(
        epoch,
        seed,
        parent_base_hash,
        tuple(boxes),
        assign_shards(loras, boxes, seed, train_cost),
        task_stream(seed, pool, n_tasks),
        canary,
    )


def default_box_names(num_boxes: int) -> tuple[str, ...]:
    if num_boxes < 1:
        raise ValueError(f"num_boxes must be >= 1, got {num_boxes}")
    return tuple(f"box{i}" for i in range(num_boxes))


# ----------------------------------------------------------------------------- 3. cross-box scoring
@dataclasses.dataclass
class Outcome:
    box: str
    player: str
    task: str
    correct: int


@dataclasses.dataclass
class CrownDecision:
    winner: str | None
    scores: dict[str, float]
    n_common: int
    per_box_completed: dict[str, int]
    live_boxes: list[str]
    pushed: list[str]            # players not scored this epoch (dead box / below floor) -> next epoch, fee carried
    alarms: list[str]


def score_epoch(
    plan: EpochPlan,
    outcomes: Iterable[Outcome],
    *,
    live_boxes: Sequence[str] | None = None,
    ineligible: Iterable[str] = (),
    min_common: int = DEFAULT_MIN_COMMON,
    drift_alarm: float = DEFAULT_DRIFT_ALARM,
    canary_z: float = 3.0,
) -> CrownDecision:
    """Crown on the common completed set: tasks for which every eligible player on every live box
    has a graded answer.

    Rules:
      - Paired means over the common completed task set; seeded tie-break.
      - ALWAYS crowns the top eligible batch (no crown bar, no king comparison, never crowns
        ``"base"``, never scores LoRA minus own-box base).
      - Box alarm if any included box completes < ``drift_alarm`` (80%) of the fastest box.
      - Dead box: if its streamed outcomes keep the common set >= ``min_common``, its players
        are scored; otherwise its players are pushed to next epoch and crowning runs over live
        boxes only.
    """
    bad = set(ineligible) | {"base"}
    if plan.canary:
        bad.add(plan.canary)
    live = list(live_boxes) if live_boxes is not None else list(plan.boxes)
    res: dict[tuple[str, str], dict[str, int]] = {}
    for o in outcomes:
        res.setdefault((o.box, o.player), {})[o.task] = int(o.correct)
    alarms: list[str] = []
    stream_pos = {t: i for i, t in enumerate(plan.stream)}

    def players_of(b: str) -> list[str]:
        return [l for l in plan.assignment.get(b, ()) if l not in bad]

    def completed(b: str) -> set[str]:
        ps = players_of(b) + ([plan.canary] if plan.canary else [])
        sets = [set(res.get((b, p), {})) for p in ps]
        return set.intersection(*sets) if sets else set()

    per_box = {b: completed(b) for b in plan.boxes}
    counts = {b: len(s) for b, s in per_box.items()}

    # Dead boxes: include their players only if the common set with them stays above min_common;
    # otherwise push their players and crown over live boxes only.
    included = [b for b in live if players_of(b)]
    pushed: list[str] = []
    for b in plan.boxes:
        if b in live or not players_of(b):
            continue
        trial = set.intersection(*(per_box[x] for x in included + [b])) if included else per_box[b]
        if len(trial) >= min_common:
            included.append(b)
            alarms.append(f"box {b} lost mid-epoch; its players scored on {len(trial)} common tasks")
        else:
            pushed += players_of(b)
            alarms.append(f"box {b} lost; {len(players_of(b))} players pushed to next epoch")

    common = set.intersection(*(per_box[b] for b in included)) if included else set()
    if included:
        top = max(counts[b] for b in included)
        for b in included:
            if top and counts[b] < drift_alarm * top:
                alarms.append(f"box {b} completed {counts[b]} vs {top}: slower than {drift_alarm:.0%} of fastest")
    if len(common) < min_common:
        alarms.append(f"only {len(common)} common tasks (< {min_common}); no crown")
        return CrownDecision(None, {}, len(common), counts, live, pushed, alarms)

    tasks = sorted(common, key=lambda t: stream_pos.get(t, 1 << 30))
    scores = {p: sum(res[(b, p)][t] for t in tasks) / len(tasks) for b in included for p in players_of(b)}
    if not scores:
        alarms.append("no eligible players to crown")
        return CrownDecision(None, {}, len(tasks), counts, live, pushed, alarms)

    if plan.canary and len(included) > 1:
        cs = {b: [res[(b, plan.canary)][t] for t in tasks] for b in included}
        ref = included[0]
        for b in included[1:]:
            d = [x - y for x, y in zip(cs[b], cs[ref])]
            m = sum(d) / len(d)
            var = sum((x - m) ** 2 for x in d) / max(1, len(d) - 1)
            se = (var / len(d)) ** 0.5 or 1e-9
            if abs(m) / se > canary_z:
                alarms.append(
                    f"canary {plan.canary}: box {b} - box {ref} = {m:+.4f} (z={m / se:+.1f}); possible box bias"
                )

    rnd = random.Random(_h(plan.seed, "tiebreak"))
    tb = {p: rnd.random() for p in sorted(scores)}
    winner = max(scores, key=lambda p: (scores[p], tb[p]))
    return CrownDecision(winner, scores, len(tasks), counts, live, pushed, alarms)


# ----------------------------------------------------------------------------- 4/5. stores & crown sync
class PreconditionFailedError(RuntimeError):
    """Raised internally on S3/R2 HTTP 412 PreconditionFailed (If-None-Match: *)."""


class Store(Protocol):
    def put_if_absent(self, key: str, src: Path) -> bool: ...
    def put_bytes(self, key: str, data: bytes, *, if_none_match: bool = False) -> bool: ...
    def get(self, key: str, dst: Path) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...


class LocalDirStore:
    """Filesystem stand-in for R2 (atomic os.link / rename for put_if_absent)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.root / key

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def put_bytes(self, key: str, data: bytes, *, if_none_match: bool = False) -> bool:
        dst = self._p(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}.{time.time_ns()}")
        try:
            tmp.write_bytes(data)
            if if_none_match:
                try:
                    os.link(tmp, dst)
                    return True
                except FileExistsError:
                    return False
            os.replace(tmp, dst)
            return True
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def get_bytes(self, key: str) -> bytes:
        p = self._p(key)
        if not p.exists():
            raise FileNotFoundError(key)
        return p.read_bytes()

    def put_if_absent(self, key: str, src: Path) -> bool:
        dst = self._p(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}.{time.time_ns()}")
        try:
            if Path(src).is_dir():
                shutil.copytree(src, tmp)
                if dst.exists():
                    return False
                try:
                    os.rename(tmp, dst)
                    return True
                except OSError:
                    return False
            shutil.copyfile(src, tmp)
            try:
                os.link(tmp, dst)
                return True
            except FileExistsError:
                return False
        finally:
            if tmp.exists():
                shutil.rmtree(tmp) if tmp.is_dir() else tmp.unlink()

    def get(self, key: str, dst: Path) -> None:
        src = self._p(key)
        if not src.exists():
            raise FileNotFoundError(key)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def _pack_dir_tar(src: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(src).as_posix())
    return buf.getvalue()


def _unpack_dir_tar(data: bytes, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tf:
        tf.extractall(dst, filter="data")


class InMemoryS3Store:
    """Thread-safe in-memory S3/R2 store honoring ``If-None-Match: *`` (HTTP 412 semantics)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._objects: dict[str, bytes] = {}
        self._is_dir_tar: set[str] = set()
        self.put_412_count: int = 0
        self.puts: list[tuple[str, bool]] = []

    def put_object(self, key: str, body: bytes, *, if_none_match: str | None = None) -> dict[str, Any]:
        """Low-level S3 PutObject honoring ``IfNoneMatch='*'`` (raises PreconditionFailedError on 412)."""
        with self._lock:
            if if_none_match == "*" and key in self._objects:
                self.put_412_count += 1
                raise PreconditionFailedError(f"412 PreconditionFailed: key already exists: {key}")
            self._objects[key] = bytes(body)
            self.puts.append((key, if_none_match == "*"))
            return {"StatusCode": 200, "Key": key}

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._objects

    def put_bytes(self, key: str, data: bytes, *, if_none_match: bool = False) -> bool:
        try:
            self.put_object(key, data, if_none_match="*" if if_none_match else None)
            return True
        except PreconditionFailedError:
            return False

    def get_bytes(self, key: str) -> bytes:
        with self._lock:
            if key not in self._objects:
                raise FileNotFoundError(key)
            return self._objects[key]

    def put_if_absent(self, key: str, src: Path) -> bool:
        p = Path(src)
        if p.is_dir():
            data = _pack_dir_tar(p)
            ok = self.put_bytes(key, data, if_none_match=True)
            if ok:
                with self._lock:
                    self._is_dir_tar.add(key)
            return ok
        return self.put_bytes(key, p.read_bytes(), if_none_match=True)

    def get(self, key: str, dst: Path) -> None:
        data = self.get_bytes(key)
        with self._lock:
            is_tar = key in self._is_dir_tar
        if is_tar:
            _unpack_dir_tar(data, Path(dst))
        else:
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(data)

    def corrupt(self, key: str, new_data: bytes) -> None:
        """Test helper: overwrite stored bytes to simulate transit/storage corruption."""
        with self._lock:
            self._objects[key] = new_data


class S3R2Store:
    """Production Cloudflare R2 / S3 store using PutObject with ``IfNoneMatch='*'``."""

    def __init__(self, client: Any, bucket: str, prefix: str = ""):
        self.client = client
        self.bucket = bucket
        self.prefix = prefix.strip("/")

    def _k(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:
            return False

    def put_bytes(self, key: str, data: bytes, *, if_none_match: bool = False) -> bool:
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": self._k(key), "Body": data}
        if if_none_match:
            kwargs["IfNoneMatch"] = "*"
        try:
            self.client.put_object(**kwargs)
            return True
        except Exception as exc:
            resp = getattr(exc, "response", None) or {}
            code = str((resp.get("Error") or {}).get("Code", ""))
            status = int((resp.get("ResponseMetadata") or {}).get("HTTPStatusCode", 0) or 0)
            if if_none_match and (status == 412 or code in ("PreconditionFailed", "412")):
                return False
            raise

    def get_bytes(self, key: str) -> bytes:
        resp = self.client.get_object(Bucket=self.bucket, Key=self._k(key))
        return resp["Body"].read()

    def put_if_absent(self, key: str, src: Path) -> bool:
        p = Path(src)
        if p.is_dir():
            return self.put_bytes(key + ".tar", _pack_dir_tar(p), if_none_match=True)
        return self.put_bytes(key, p.read_bytes(), if_none_match=True)

    def get(self, key: str, dst: Path) -> None:
        try:
            data = self.get_bytes(key + ".tar")
            _unpack_dir_tar(data, Path(dst))
            return
        except Exception:
            pass
        data = self.get_bytes(key)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(data)


# ----------------------------------------------------------------------------- outcome streaming (~30s)
class OutcomeStreamer:
    """Streams graded outcomes from one box to R2 every ``interval_s`` (~30 s)."""

    def __init__(
        self,
        store: Store,
        epoch: int,
        box: str,
        *,
        interval_s: float = DEFAULT_OUTCOME_STREAM_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.store = store
        self.epoch = int(epoch)
        self.box = str(box)
        self.interval_s = float(interval_s)
        self.clock = clock
        self._outcomes: list[Outcome] = []
        self._flushed_count = 0
        self._last_flush = self.clock()
        self.flush_count = 0

    @property
    def key(self) -> str:
        return f"epochs/{self.epoch:06d}/outcomes/{self.box}.jsonl"

    def append(self, outcome: Outcome) -> bool:
        self._outcomes.append(outcome)
        if self.clock() - self._last_flush >= self.interval_s:
            return self.flush()
        return False

    def flush(self, *, force: bool = False) -> bool:
        if not force and len(self._outcomes) == self._flushed_count:
            return False
        lines = [
            json.dumps(dataclasses.asdict(o), separators=(",", ":"), sort_keys=True)
            for o in self._outcomes
        ]
        payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        self.store.put_bytes(self.key, payload, if_none_match=False)
        self._flushed_count = len(self._outcomes)
        self._last_flush = self.clock()
        self.flush_count += 1
        return True


def load_box_outcomes(store: Store, epoch: int, boxes: Sequence[str]) -> list[Outcome]:
    """Read streamed outcome logs for ``boxes`` from ``store``."""
    out: list[Outcome] = []
    for box in boxes:
        key = f"epochs/{int(epoch):06d}/outcomes/{box}.jsonl"
        if not store.exists(key):
            continue
        raw = store.get_bytes(key).decode("utf-8")
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                continue
            d = json.loads(s)
            out.append(Outcome(box=d["box"], player=d["player"], task=d["task"], correct=int(d["correct"])))
    return out


# ----------------------------------------------------------------------------- crown publish / apply / reconcile
@dataclasses.dataclass(frozen=True)
class CrownRecord:
    epoch: int
    winner: str
    adapter_sha256: str          # dir_digest of the LoRA directory (adapter_model.safetensors + adapter_config.json)
    parent_base_hash: str
    expected_base_hash: str | None   # filled by reference merge (first box, or CPU replay of fixed-order-v1)
    kernel: str = "fixed-order-v1"

    def key(self) -> str:
        return f"epochs/{self.epoch:06d}/crown.json"


def publish_crown(
    store: Store,
    epoch: int,
    winner: str,
    lora_dir: Path,
    parent_base_hash: str,
    expected_base_hash: str | None = None,
) -> CrownRecord:
    """Content-addressed LoRA upload + write-once crown record (If-None-Match: *).

    Idempotent: if ``epochs/<e>/crown.json`` already exists (HTTP 412), reads the
    existing crown and returns it if identical; raises RuntimeError on split-brain
    (a different winner/adapter for the same epoch).
    """
    digest = dir_digest(Path(lora_dir))
    store.put_if_absent(f"loras/{digest}", Path(lora_dir))
    rec = CrownRecord(epoch, winner, digest, parent_base_hash, expected_base_hash)
    payload = json.dumps(dataclasses.asdict(rec), sort_keys=True).encode("utf-8")
    if not store.put_bytes(rec.key(), payload, if_none_match=True):
        existing = load_crown(store, epoch)
        if dataclasses.replace(existing, expected_base_hash=rec.expected_base_hash) != rec and existing != rec:
            raise RuntimeError(f"epoch {epoch} already crowned {existing.winner} ({existing.adapter_sha256[:12]})")
        return existing
    return rec


def load_crown(store: Store, epoch: int) -> CrownRecord:
    raw = store.get_bytes(f"epochs/{epoch:06d}/crown.json")
    return CrownRecord(**json.loads(raw.decode("utf-8")))


@dataclasses.dataclass
class BoxReport:
    box: str
    ok: bool
    base_hash: str | None
    stage: str                   # fetched | verify_failed | merged | hash_mismatch | swapped | error
    seconds: dict[str, float]
    error: str | None = None


def default_merge_fn(base_dir: Path, lora_dir: Path, out_dir: Path) -> str:
    """Default production merge callable using ``tsarena.pipeline.merge.merge_lora_to_dir``."""
    from tsarena.pipeline.merge import FIXED_ORDER, merge_lora_to_dir

    return merge_lora_to_dir(base_dir, lora_dir, out_dir, kernel=FIXED_ORDER, overwrite=True).base_hash


def apply_crown(
    box: str,
    store: Store,
    rec: CrownRecord,
    current_base_dir: Path,
    current_base_hash: str,
    work: Path,
    merge_fn: Callable[[Path, Path, Path], str],
    swap_fn: Callable[[Path], None],
    *,
    reload_trainers_fn: Callable[[Path], None] | None = None,
    retries: int = 2,
) -> BoxReport:
    """Run on every box. Never swaps onto a base whose hash differs from ``rec.expected_base_hash``."""
    t: dict[str, float] = {}
    if current_base_hash != rec.parent_base_hash:
        return BoxReport(box, False, current_base_hash, "error", t, "box is not on the parent king")
    lora = work / f"lora-{rec.adapter_sha256[:16]}"
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        shutil.rmtree(lora, ignore_errors=True)
        try:
            store.get(f"loras/{rec.adapter_sha256}", lora)
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                return BoxReport(box, False, None, "error", t, f"fetch: {e}")
            continue
        t["fetch"] = time.perf_counter() - t0
        if lora.is_dir() and dir_digest(lora) == rec.adapter_sha256:
            break
        if attempt == retries:
            return BoxReport(box, False, None, "verify_failed", t, "adapter sha256 mismatch after retries")
    out = work / f"king-{rec.epoch:06d}"
    t0 = time.perf_counter()
    try:
        bh = merge_fn(current_base_dir, lora, out)
    except Exception as e:  # noqa: BLE001
        return BoxReport(box, False, None, "error", t, f"merge: {e}")
    t["merge"] = time.perf_counter() - t0
    if rec.expected_base_hash is not None and bh != rec.expected_base_hash:
        return BoxReport(box, False, bh, "hash_mismatch", t, f"{bh[:12]} != {rec.expected_base_hash[:12]}")
    t0 = time.perf_counter()
    try:
        swap_fn(out)
        if reload_trainers_fn is not None:
            reload_trainers_fn(out)
    except Exception as e:  # noqa: BLE001
        return BoxReport(box, False, bh, "error", t, f"swap: {e}")
    t["swap"] = time.perf_counter() - t0
    return BoxReport(box, True, bh, "swapped", t)


def apply_crown_parallel(
    store: Store,
    rec: CrownRecord,
    box_contexts: Sequence[dict[str, Any]],
    *,
    retries: int = 2,
) -> list[BoxReport]:
    """Apply a crown record across all boxes in parallel."""
    if not box_contexts:
        return []
    with ThreadPoolExecutor(max_workers=len(box_contexts)) as pool:
        futs = [
            pool.submit(
                apply_crown,
                ctx["box"],
                store,
                rec,
                ctx["current_base_dir"],
                ctx["current_base_hash"],
                ctx["work"],
                ctx["merge_fn"],
                ctx["swap_fn"],
                reload_trainers_fn=ctx.get("reload_trainers_fn"),
                retries=retries,
            )
            for ctx in box_contexts
        ]
        return [f.result() for f in futs]


@dataclasses.dataclass
class Reconcile:
    canonical_base_hash: str | None
    healthy: list[str]
    quarantined: list[str]
    actions: list[str]


def reconcile(rec: CrownRecord, reports: Sequence[BoxReport]) -> Reconcile:
    """Canonical hash = ``rec.expected_base_hash`` if set (reference/CPU replay), else strict majority.
    Boxes off the canonical hash are quarantined."""
    hashes = [r.base_hash for r in reports if r.base_hash]
    canon = rec.expected_base_hash
    actions: list[str] = []
    if canon is None and hashes:
        top = max(set(hashes), key=hashes.count)
        if hashes.count(top) * 2 > len(reports):
            canon = top
        else:
            actions.append("no majority base_hash: halt epoch start, recompute fixed-order-v1 on CPU as tie-breaker")
    healthy = [r.box for r in reports if r.ok and canon is not None and r.base_hash == canon]
    quarantined = [r.box for r in reports if r.box not in healthy]
    for r in reports:
        if r.box in quarantined:
            actions.append(
                f"{r.box}: {r.stage} ({r.error}) -> re-fetch+re-merge, else pull merged king from a healthy box; "
                f"its next-epoch LoRAs are reassigned to healthy boxes"
            )
    return Reconcile(canon, healthy, quarantined, actions)
