"""Head-scoped trusted king evidence for the liquid network coordinator.

This composes :mod:`sn120_v2.liquid.pooled`: its exact identity checks,
three-SE exclusion, paired estimator inputs and SPEC 2.4 crown correction stay
authoritative. Call ``confirm_head`` only after the coordinator's confirmed
head transition. This module never opens a journal, chain, network or prod
state. Evidence contains only measurements, synthetic/task identifiers and
serving identities; paths are injected by the coordinator.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ..canonical import is_sha256, sha256_hex
from ..errors import ConfigError
from .pooled import (
    PoolIdentity,
    PoolSample,
    PoolSnapshot,
    TrustedKingPool,
    eligibility_reason,
)

OUTLIER_SIGMA = 3.0


@dataclasses.dataclass(frozen=True)
class HeadPoolPaths:
    """Injected, head-keyed locations; old-head paths never alias new ones."""

    directory: Path
    snapshot: Path

    @classmethod
    def under(cls, root: str | Path, head_hash: str) -> "HeadPoolPaths":
        if not is_sha256(head_hash):
            raise ConfigError("liquid network pool needs an exact head hash")
        directory = Path(root) / "king_pool" / head_hash
        return cls(directory, directory / "snapshot.json")


@dataclasses.dataclass(frozen=True)
class KingEvidence:
    """An authenticated, head-current and runner-complete scoring view."""

    head_hash: str
    task_ids: tuple[str, ...]
    rows: tuple[PoolSample, ...]
    snapshot: PoolSnapshot
    snapshot_sha256: str
    excluded_pods: tuple[str, ...]


def require_own_king(
    rows: Iterable[PoolSample],
    task_ids: Sequence[str],
    runner_ids: Sequence[str],
) -> tuple[PoolSample, ...]:
    """Require one local own-king row per runner and scored task.

    Peers cannot satisfy another runner's obligation. Once coverage is proved,
    all supplied rows on scored tasks remain available for pooled king means.
    The caller separately authenticates their complete head/environment identity.
    """
    tasks, runners = tuple(task_ids), tuple(runner_ids)
    if not tasks or len(set(tasks)) != len(tasks) or any(not task for task in tasks):
        raise ConfigError("king evidence needs unique, nonempty scored task ids")
    if not runners or len(set(runners)) != len(runners) or any(not runner for runner in runners):
        raise ConfigError("king evidence needs unique, nonempty runner ids")
    task_set, runner_set = set(tasks), set(runners)
    selected = tuple(row for row in rows if row.task_id in task_set)
    covered = {(row.runner_id, row.task_id) for row in selected
               if row.runner_id in runner_set and row.source == "local"}
    missing = [(runner, task) for runner in runners for task in tasks if (runner, task) not in covered]
    if missing:
        raise ConfigError(f"king evidence is missing {len(missing)} own-king runner/task samples")
    return selected


class NetworkKingPool:
    """Pure, mutable trusted evidence for one confirmed head.

    ``TrustedKingPool`` owns row admission, merge/deduplication, three-SE pod
    quarantine and immutable-snapshot serialization. Published shards and the
    current snapshot live below the exact head hash. No old-head state is
    consulted after a transition.
    """

    def __init__(
        self,
        root: str | Path,
        identity: PoolIdentity,
        *,
        paths: HeadPoolPaths | None = None,
        outlier_sigma: float = OUTLIER_SIGMA,
        crown_weight_cap: float = 0.5,
    ) -> None:
        if not math.isfinite(outlier_sigma) or outlier_sigma != OUTLIER_SIGMA:
            raise ConfigError("liquid network king evidence requires three-SE exclusion")
        if not math.isfinite(crown_weight_cap) or not 0 < crown_weight_cap <= 1:
            raise ConfigError("crown pool weight cap must be in (0,1]")
        expected = HeadPoolPaths.under(root, identity.head_hash)
        self.paths = paths or expected
        if self.paths != expected:
            raise ConfigError("injected liquid pool paths must be keyed by the exact head hash")
        self.root, self.identity = Path(root), identity
        self.crown_weight_cap = crown_weight_cap
        self.store = TrustedKingPool(self.root, identity, outlier_sigma=outlier_sigma)
        if not self.paths.snapshot.exists():
            self._write_snapshot(PoolSnapshot(identity.head_hash, ()))

    @property
    def head_hash(self) -> str:
        return self.identity.head_hash

    def publish(self, rows: Sequence[PoolSample], *, pod_id: str, runner_id: str) -> PoolSnapshot:
        """Append runner-bound local measurements and publish a filtered view."""
        if any(row.source != "local" for row in rows):
            raise ConfigError("runner publications must be local own-king measurements")
        snapshot, _ = self.store.publish(rows, pod_id=pod_id, runner_id=runner_id)
        return snapshot

    def reseed(
        self,
        crown: Sequence[PoolSample],
        confirmation: Sequence[PoolSample],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> PoolSnapshot:
        """Install SPEC 2.4 corrected seed rows; reject nonempty head pools.

        This operation is for a fresh head, not an in-place rewrite of active
        evidence. A confirmed head change supplies the fresh head-keyed store.
        """
        if any(path.stat().st_size for path in self.paths.directory.glob("*.jsonl")):
            raise ConfigError("reseed requires a fresh, empty head pool")
        self.store.seed(crown, confirmation)
        # An empty publish cannot add rows; it invokes the production trusted
        # merge, exclusion logic and snapshot writer for the admitted seed.
        snapshot, _ = self.store.publish((), pod_id="seed", runner_id="seed")
        if metadata:
            snapshot = dataclasses.replace(snapshot, metadata={**snapshot.metadata, **metadata})
            self._write_snapshot(snapshot)
        return snapshot

    def confirm_head(
        self,
        identity: PoolIdentity,
        *,
        crown: Sequence[PoolSample] = (),
        confirmation: Sequence[PoolSample] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> "NetworkKingPool":
        """Return an empty/correctly reseeded pool for a changed confirmed head.

        Old-head rows, exclusions and seed metadata are not carried forward.
        The coordinator separately chooses old-head audit retention/removal.
        """
        if identity.head_hash == self.head_hash:
            raise ConfigError("confirmed head change must name a different head")
        replacement = NetworkKingPool(self.root, identity, outlier_sigma=OUTLIER_SIGMA,
                                      crown_weight_cap=self.crown_weight_cap)
        replacement.reseed(crown, confirmation, metadata=metadata)
        return replacement

    def _write_snapshot(self, snapshot: PoolSnapshot) -> None:
        from .pooled import write_snapshot
        self.paths.directory.mkdir(parents=True, exist_ok=True)
        write_snapshot(snapshot, self.paths.snapshot)

    def load(self) -> tuple[PoolSnapshot, str]:
        """Authenticate and load the current immutable snapshot and its digest."""
        from .pooled import read_snapshot
        raw = self.paths.snapshot.read_bytes()
        expected_path = self.paths.snapshot.with_suffix(self.paths.snapshot.suffix + ".sha256")
        if not expected_path.exists() or expected_path.read_text(encoding="ascii").strip() != sha256_hex(raw):
            raise ConfigError("liquid king snapshot authentication failed")
        snapshot = read_snapshot(self.paths.snapshot, sha256_hex(raw))
        if snapshot.head_hash != self.head_hash:
            raise ConfigError("liquid king snapshot belongs to an old head")
        if any(eligibility_reason(row, self.identity) or row.pod_id in snapshot.excluded_pods
               for row in snapshot.rows):
            raise ConfigError("liquid king snapshot contains ineligible or excluded evidence")
        return snapshot, sha256_hex(raw)

    def evidence(self, task_ids: Sequence[str], runner_ids: Sequence[str]) -> KingEvidence:
        """Build a scoring view, refusing stale, incomplete or excluded evidence."""
        snapshot, snapshot_sha256 = self.load()
        selected = require_own_king(snapshot.rows, task_ids, runner_ids)
        return KingEvidence(self.head_hash, tuple(task_ids), selected, snapshot, snapshot_sha256,
                            tuple(snapshot.excluded_pods))
