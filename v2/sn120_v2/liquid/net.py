"""Journal-owning liquid coordinator. Production cutover is operator-controlled.

External work is injected (runner/fold/provider interfaces); tests are entirely
offline. The production hourly weights writer remains the only chain writer.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import hmac
import json
import os
import secrets
import shlex
import socket
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .. import layout
from ..canonical import canonical_json, is_sha256, sha256_hex
from ..cli import load_stack
from ..errors import ConfigError, ContractError, FencedError
from ..journal import JOURNAL_FILE, Journal, Mirror
from ..params import Params
from ..state import (CONFIRMATION_OPENED, CONFIRMATION_REQUEUED,
                     CONFIRMATION_RESOLVED, HEAD_APPLIED, SALT_REVEALED,
                     SEAT_HEARTBEAT, SEAT_LEASED, SEAT_OPENED, SEAT_REQUEUED, SEAT_SETTLED, State, replay)
from ..types import HeadManifest, King
from ..weights_writer import read_view
from .orchestrator import Orchestrator, _signer_from_env


def liquid_round_id(state: State) -> str:
    """A canonical payout-compatible crown ID; never a synthetic null round."""
    number = max([state.round_seq, *(int(king.round_id[1:]) for king in state.kings
                                    if len(king.round_id) == 7 and king.round_id.startswith("r")
                                    and king.round_id[1:].isdecimal())] or [0])
    candidate = f"r{number + 1:06d}"
    if len(candidate) != 7:
        raise ConfigError("liquid crown round id exceeds the production rNNNNNN format")
    return candidate


from .artifacts import CandidatePublisher, PreparedCandidate
from .pooled import schedule_seed


TRAIN_CAPACITY_REASON = "training_capacity: one-GPU training exhausted the production budget"


def train_seed(head_hash: str, salt: str, batch_sha256: str) -> str:
    if not is_sha256(head_hash) or not is_sha256(batch_sha256) or len(salt) != 64:
        raise ConfigError("liquid train seed needs a head, batch and 32-byte salt")
    try:
        bytes.fromhex(salt)
    except ValueError:
        raise ConfigError("liquid salt is not hexadecimal") from None
    return sha256_hex(f"liquid-train|{head_hash}|{salt}|{batch_sha256}".encode())


def liquid_schedule_seed(head_hash: str, salt: str) -> str:
    if len(salt) != 64:
        raise ConfigError("liquid schedule needs a 32-byte salt")
    try:
        bytes.fromhex(salt)
    except ValueError:
        raise ConfigError("liquid salt is not hexadecimal") from None
    return schedule_seed(head_hash, mode="secret", salt=salt)


class CoordinatorLock:
    """One process owns the journal for its lifetime; journal fencing remains on."""

    def __init__(self, directory: Path, *, heartbeat: Callable[[], None] | None = None):
        self.path = directory / "liquid-coordinator.lock"
        self.leader_path = directory / "liquid-leader.json"
        self.heartbeat = heartbeat
        self.handle = None
        self.owner = f"{socket.gethostname()}:{os.getpid()}"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.close()
            self.handle = None
            raise FencedError("another liquid coordinator holds the journal lock") from None
        if self.leader_path.exists():
            try:
                leader = json.loads(self.leader_path.read_text(encoding="utf-8"))
                pid = int(leader["pid"])
                if leader.get("owner") != self.owner and pid > 0:
                    os.kill(pid, 0)
            except ProcessLookupError:
                pass
            except (ValueError, TypeError, KeyError, OSError):
                raise FencedError("the liquid leader record is unreadable; refusing to compete")
            else:
                self.__exit__(None, None, None)
                raise FencedError("another live liquid leader owns the journal")
        self._write_leader()
        return self

    def _write_leader(self):
        temporary = self.leader_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"owner": self.owner, "pid": os.getpid(), "at": int(time.time())}, sort_keys=True) + "\n")
        os.replace(temporary, self.leader_path)
        if self.heartbeat is not None:
            self.heartbeat()

    def __exit__(self, *exc):
        if self.handle is not None:
            try:
                if self.leader_path.exists():
                    leader = json.loads(self.leader_path.read_text(encoding="utf-8"))
                    if leader.get("owner") == self.owner:
                        self.leader_path.unlink()
            finally:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
                self.handle.close()
                self.handle = None


class NetworkCoordinator:
    """Synchronous seat transitions, all committed through the production journal."""

    def __init__(self, journal: Journal, *, random_bytes: Callable[[int], bytes] = secrets.token_bytes,
                 clock: Callable[[], float] = time.time, artifacts: CandidatePublisher | None = None,
                 pool_identity: Callable[[State], Any] | None = None, pool_root: Path | None = None,
                 audit: Orchestrator | None = None, king_pool_target: int = 8):
        self.journal = journal
        if king_pool_target < 1:
            raise ConfigError("liquid king pool target must be positive")
        self.king_pool_target = king_pool_target
        self.audit = audit
        self.random_bytes = random_bytes
        self.clock = clock
        self.artifacts = artifacts
        self.pool_identity = pool_identity
        self.pool_root = pool_root or journal.path.parent
        self.pool = None
        self.directory = journal.path.parent
        self._salts: dict[str, str] = {}
        self._salt_path = self.directory / "liquid-active-salt.json"
        self._next_salt_path = self.directory / "liquid-next-salt.json"
        self._intent_path = self.directory / "liquid-publication.json"
        self._intent_key = "private/liquid/publication.json"
        self.state = replay(journal.records)
        self._load_salt()
        self._recover_publication()
        self._refresh_pool()

    def _refresh_pool(self):
        if self.pool_identity is None:
            self.pool = None
            return
        from .netpool import HeadPoolPaths, NetworkKingPool
        identity = self.pool_identity(self.state)
        paths = HeadPoolPaths.under(self.pool_root, self.state.head.version_id)
        # Switch to a genuinely empty head pool before attempting reseeding;
        # retrying a crash after seed writes must reuse that same pool.
        if self.pool is not None and self.pool.head_hash != identity.head_hash:
            self.pool = None
        if self.pool is None:
            self.pool = NetworkKingPool(self.pool_root, identity, paths=paths)

    def publish_king_samples(self, rows, *, pod_id: str, runner_id: str):
        if self.pool is None:
            raise ConfigError("liquid king evidence needs an exact head pool identity")
        return self.pool.publish(tuple(rows), pod_id=pod_id, runner_id=runner_id)

    def king_evidence(self, task_ids: Sequence[str], runner_ids: Sequence[str]):
        if self.pool is None:
            raise ConfigError("liquid king evidence needs an exact head pool identity")
        return self.pool.evidence(task_ids, runner_ids, target=self.king_pool_target)

    def pool_seed_records(self, seat_id: str):
        if self.pool is None:
            raise ConfigError("liquid pool reseeding needs an exact head pool identity")
        seat = self.state.liquid_seats.get(seat_id)
        if seat is None or seat["status"] != "crowned":
            raise ConfigError("liquid pool reseeding needs the current crowned seat")
        epoch = self.state.liquid_pool_epochs[-1]
        from .pooled import PoolSample
        rows = []
        for source, samples in (("crown", seat["outcome"].get("king_samples", ())),
                                ("confirmation", seat.get("confirmation_king_samples", ()))):
            for row in samples:
                sample = PoolSample.from_dict(row)
                if sample.source != source:
                    raise ConfigError("liquid crown seed source does not match its seat stage")
                rows.append(sample)
        crown = tuple(row for row in rows if row.source == "crown")
        confirmation = tuple(row for row in rows if row.source == "confirmation")
        self.pool.reseed(crown, confirmation, metadata={"pool_epoch": epoch, "reseed_required": False})
        return self.pool.load()

    @property
    def at(self) -> int:
        return int(self.clock())

    def _append(self, kind: str, data: Mapping[str, Any]):
        record = self.journal.append(kind, dict(data), self.at)
        # Reload the canonical reducer rather than maintaining a second shadow state.
        self.state = replay(self.journal.records)
        return record

    @staticmethod
    def _secret(raw: Mapping[str, Any]) -> tuple[str, str]:
        head, salt = raw["head_version_id"], raw["salt"]
        if not is_sha256(head) or len(salt) != 64:
            raise ConfigError("a liquid salt record is invalid")
        bytes.fromhex(salt)
        return head, salt

    def _cached_secret(self, path: Path) -> tuple[str, str] | None:
        if not path.exists():
            return None
        try:
            return self._secret(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ConfigError(f"the liquid salt cache {path.name} is unreadable") from exc

    def _load_salt(self):
        current = self.state.head.version_id
        active = self._cached_secret(self._salt_path)
        if active is not None:
            # Keep the old salt available when HEAD_APPLIED committed but the
            # atomic local promotion had not happened yet.
            self._salts[active[0]] = active[1]
        key = f"private/liquid/next-salt/{current}.json"
        cached = self._next_salt_path.read_bytes() if self._next_salt_path.exists() else None
        try:
            durable = self.artifacts.store.get(key) if self.artifacts is not None else None
        except KeyError:
            durable = None
        if cached is not None and durable is not None and cached != durable:
            raise ConfigError("liquid next-salt records disagree")
        raw = durable if durable is not None else cached
        if raw is not None:
            try:
                transition = json.loads(raw)
                head, salt = self._secret(transition)
                old, old_salt = transition["previous_head_version_id"], transition["previous_salt"]
                if head != current or not is_sha256(old) or len(old_salt) != 64:
                    raise ConfigError("liquid salt transition names another head")
                bytes.fromhex(old_salt)
            except (ValueError, TypeError, KeyError) as exc:
                raise ConfigError("the liquid salt transition is invalid") from exc
            self._salts.update({head: salt, old: old_salt})
            return
        if active is not None and active[0] == current:
            return
        if active is not None:
            raise ConfigError("the active liquid salt does not match the journal head")
        # Existing production heads have no historical active salt. The first
        # coordinator generates it once; crowns stage their next salt privately.
        self._new_salt(current)

    def _write_secret(self, path: Path, head: str, salt: str) -> None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"head_version_id": head, "salt": salt}, sort_keys=True) + "\n")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)

    def _new_salt(self, head: str, salt: str | None = None):
        salt = self.random_bytes(32).hex() if salt is None else salt
        self._write_secret(self._salt_path, head, salt)
        self._salts[head] = salt

    def _stage_next_salt(self, head: str) -> str:
        old = self.state.head.version_id
        if old not in self._salts:
            raise ConfigError("a liquid crown cannot stage its next salt without the old secret")
        salt = self.random_bytes(32).hex()
        key = f"private/liquid/next-salt/{head}.json"
        raw = {"head_version_id": head, "salt": salt,
               "previous_head_version_id": old, "previous_salt": self._salts[old]}
        if self.artifacts is None:
            raise ConfigError("a liquid crown needs durable coordinator-only salt storage")
        self.artifacts.store.put(key, canonical_json(raw) + b"\n")
        if self.artifacts.store.get(key) != canonical_json(raw) + b"\n":
            raise ConfigError("the durable liquid next-salt record did not verify")
        temporary = self._next_salt_path.with_suffix(".tmp")
        temporary.write_bytes(canonical_json(raw) + b"\n")
        os.chmod(temporary, 0o600)
        os.replace(temporary, self._next_salt_path)
        self._salts[head] = salt
        return salt

    def salt(self) -> str:
        return self._salts[self.state.head.version_id]

    def schedule(self, task_ids: Sequence[str]) -> tuple[str, ...]:
        from .pooled import reorder_draw
        from ..types import Draw
        draw = Draw("liquid", liquid_schedule_seed(self.state.head.version_id, self.salt()), tuple(task_ids), (1.0,) * len(task_ids))
        # Use the exact production snapshot permutation helper's seeded ordering.
        import random
        order = list(task_ids)
        random.Random(int(draw.round_seed, 16)).shuffle(order)
        return tuple(order)

    def prepare_batch(self, seat_id: str) -> None:
        """Persist the admitted private batch before dispatch or AV folding."""
        seat = self.state.liquid_seats.get(seat_id)
        if seat is None:
            raise ConfigError("liquid batch staging needs an admitted seat")
        if self.artifacts is None:
            return
        raw = self.artifacts.store.get(seat["batch_uri"])
        if sha256_hex(raw) != seat["batch_sha256"]:
            raise InfraError("admitted liquid frozen batch does not match its journal digest")
        private = layout.liquid_seat_batch(seat_id)
        self.artifacts.store.put(private, raw)
        if sha256_hex(self.artifacts.store.get(private)) != seat["batch_sha256"]:
            raise InfraError("private liquid batch did not read back with its admitted digest")

    def open_seat(self, queue_entry, *, block_hash: str, expected_duration_s: float = 3600.0,
                  changes=None, duplicate_reason: str = "") -> str:
        reg, batch = queue_entry.reg, queue_entry.batch
        if batch is None:
            raise ConfigError("a liquid seat needs a production-admitted frozen batch")
        seat_id = f"s{self.state.last_seq + 1:08d}-{reg.uid}-{reg.registration_block}"
        round_seed = liquid_schedule_seed(self.state.head.version_id, self.salt())
        def pairs(rows):
            return [list(key) for key in rows or ()]
        def drops(rows):
            return [[list(key), reason] for key, reason in rows or ()]
        self._append(SEAT_OPENED, {"seat_id": seat_id, "head_version_id": self.state.head.version_id,
            "uid": reg.uid, "hotkey": reg.hotkey, "registration_block": reg.registration_block,
            "batch_sha256": batch.batch_sha256, "block_hash": block_hash, "opened_at": self.at, "round_seed": round_seed,
            "batch_format": batch.format, "n_prompts": batch.n_prompts, "n_rollouts": batch.n_rollouts,
            "batch_uri": layout.liquid_seat_batch(seat_id),
            "train_seed": train_seed(self.state.head.version_id, self.salt(), batch.batch_sha256),
            "demoted": pairs(getattr(changes, "demoted", ())),
            "restored": pairs(getattr(changes, "restored", ())),
            "cleanup_drops": drops(getattr(changes, "cleanup_drops", ())),
            "turn_drops": drops(getattr(changes, "turn_drops", ())),
            "duplicate_reason": duplicate_reason})
        return seat_id

    def lease_next(self, worker_id: str, *, expected_duration_s: float = 3600.0,
                   prepared: PreparedCandidate | None = None) -> dict[str, Any] | None:
        candidates = [row for row in self.state.liquid_seats.values() if row["status"] == "candidate"]
        candidates.sort(key=lambda row: (-float(row["outcome"]["z"]), row["seat_id"]))
        if candidates and self.state.liquid_confirmation is None:
            seat = candidates[0]
            previous_node = seat.get("worker_id", "").split(":", 1)[0]
            current_node = worker_id.split(":", 1)[0]
            if current_node == previous_node:
                # A different node is mandatory, not merely preferred. Pod
                # tier never changes identity, artifact or evidence checks.
                raise ConfigError("liquid confirmation requires a different node than its trainer")
            confirmation_id = f"c-{seat['seat_id']}"
            if prepared is None:
                if self.artifacts is None:
                    raise ConfigError("a liquid confirmation needs its verified folded candidate")
                prepared = self.artifacts.load(seat["seat_id"])
            if prepared is None:
                raise ConfigError("a liquid confirmation needs its verified folded candidate")
            if self.artifacts is not None:
                prepared = self.artifacts.recover(prepared)
            self._validate_prepared(seat, prepared)
            self._append(CONFIRMATION_OPENED, {"confirmation_id": confirmation_id, "seat_id": seat["seat_id"],
                "worker_id": worker_id, "different_node_required": True,
                "expected_duration_s": expected_duration_s, "prepared_digest": prepared.digest()})
            return dict(self.state.liquid_confirmation, role="confirmation", task_start=2000, task_stop=4000,
                    merged_weights_sha256=seat["outcome"]["merged_weights_sha256"])
        waiting = [row for row in self.state.liquid_seats.values() if row["status"] == "queued"]
        waiting.sort(key=lambda row: (row["registration_block"], row["uid"], row["seat_id"]))
        if not waiting:
            return None
        seat = waiting[0]
        lease_id = f"l-{seat['seat_id']}-{int(seat.get('lease_seq', 0)) + 1}"
        self._append(SEAT_LEASED, {"seat_id": seat["seat_id"], "lease_id": lease_id, "worker_id": worker_id,
                                   "expected_duration_s": expected_duration_s, "role": "gate"})
        return dict(self.state.liquid_seats[seat["seat_id"]], role="gate", task_start=0, task_stop=2000)

    def heartbeat(self, worker_id: str, lease_id: str, *, challenger_frontier: int = 0,
                  progress: Mapping[str, Any] | None = None) -> bool:
        """Extend only the named active lease, using a journal record as authority."""
        if progress is not None:
            if "challenger_frontier" in progress:
                if challenger_frontier:
                    raise ConfigError("liquid heartbeat frontier has two different values")
                challenger_frontier = progress["challenger_frontier"]
        if type(challenger_frontier) is not int or challenger_frontier < 0:
            raise ConfigError("liquid heartbeat frontier must be a nonnegative integer")
        confirmation = self.state.liquid_confirmation
        if (confirmation is not None and confirmation["worker_id"] == worker_id
                and confirmation["confirmation_id"] == lease_id):
            if challenger_frontier:
                raise ConfigError("confirmation heartbeats do not report a gate frontier")
            self._append(SEAT_HEARTBEAT, {"lease_id": lease_id, "worker_id": worker_id, "role": "confirmation"})
            return True
        seat = next((row for row in self.state.liquid_seats.values()
                     if row["status"] == "leased" and row.get("worker_id") == worker_id
                     and row.get("lease_id") == lease_id), None)
        if seat is None:
            return False
        if challenger_frontier > int(seat.get("task_stop", 2000)) - int(seat.get("task_start", 0)):
            raise ConfigError("liquid heartbeat frontier exceeds the immutable lease draw")
        self._append(SEAT_HEARTBEAT, {"lease_id": lease_id, "worker_id": worker_id, "role": "gate",
                                      "seat_id": seat["seat_id"], "challenger_frontier": challenger_frontier,
                                      "task_stop": seat.get("task_stop", 2000)})
        return True

    def fail_seat(self, seat_id: str, *, lease_id: str, reason: str) -> bool:
        """Infrastructure failure touches one seat, never every active lease."""
        seat = self.state.liquid_seats.get(seat_id)
        if seat is None or seat["status"] != "leased" or seat.get("lease_id") != lease_id:
            return False
        self.settle_gate(seat_id, lease_id=lease_id, outcome="infrastructure", n=0, reason=reason)
        if seat["infra_attempts"] + 1 < self.state.params.max_infra_attempts:
            self._append(SEAT_REQUEUED, {"seat_id": seat_id, "reason": reason,
                                         "head_version_id": self.state.head.version_id,
                                         "round_seed": seat["round_seed"], "train_seed": seat["train_seed"],
                                         "training_gpus": 2 if reason == TRAIN_CAPACITY_REASON else 1})
        return True

    def settle_gate(self, seat_id: str, *, lease_id: str, outcome: str, n: int, z: float = 0.0,
                    se: float = 0.0, reason: str = "", lora_hash: str = "", merged_weights_sha256: str = "",
                    prepared: PreparedCandidate | None = None, king_samples=()):
        seat = self.state.liquid_seats.get(seat_id)
        if seat is None or seat.get("lease_id") != lease_id or seat["status"] != "leased":
            return False
        if outcome == "candidate" and self.artifacts is not None:
            prepared = prepared or self.artifacts.load(seat_id)
            if prepared is None:
                raise ContractError("a liquid candidate must be folded on AV before its seat settles")
            self._validate_prepared(dict(seat, outcome={"lora_hash": lora_hash, "merged_weights_sha256": merged_weights_sha256}), prepared)
        if outcome == "candidate" and self.state.liquid_confirmation is not None:
            raise ContractError("a second liquid confirmation cannot open; settle the candidate later")
        self._append(SEAT_SETTLED, {"seat_id": seat_id, "outcome": outcome, "n": n, "z": z, "se": se,
            "reason": reason, "lora_hash": lora_hash, "merged_weights_sha256": merged_weights_sha256,
            "king_samples": [row.to_dict() for row in king_samples]})
        return True

    def resolve_confirmation(self, confirmation_id: str, *, passed: bool, z: float, n: int,
                             reason: str = "", prepared: PreparedCandidate | None = None,
                             gate_z: float | None = None, king_samples=()):
        active = self.state.liquid_confirmation
        if active is None or active["confirmation_id"] != confirmation_id:
            return False
        seat = self.state.liquid_seats[active["seat_id"]]
        if self.artifacts is None:
            raise ConfigError("a liquid confirmation needs its verified artifact adapter")
        if prepared is None:
            prepared = self.artifacts.load(seat["seat_id"])
        if prepared is None:
            raise ConfigError("a liquid confirmation needs its verified folded candidate")
        prepared = self.artifacts.recover(prepared)
        self._validate_prepared(seat, prepared)
        if prepared.digest() != active["prepared_digest"]:
            raise ContractError("liquid confirmation does not match its verified folded candidate")
        # Every validation precedes publication. On a pass, persist the exact
        # result intent first so a crash before HEAD_APPLIED is recoverable.
        if passed:
            intent = {"confirmation_id": confirmation_id, "head_version_id": active["head_version_id"],
                      "prepared_digest": prepared.digest(), "z": z, "n": n,
                      "king_samples": [row.to_dict() for row in king_samples]}
            raw = canonical_json(intent) + b"\n"
            # R2 is authoritative; the mode-0600 local file is a disposable
            # recovery cache. Neither record is delivered to a pod.
            self.artifacts.store.put(self._intent_key, raw)
            if self.artifacts.store.get(self._intent_key) != raw:
                raise ConfigError("the durable liquid publication intent did not verify")
            temporary = self.directory / "liquid-publication.tmp"
            temporary.write_bytes(raw)
            os.chmod(temporary, 0o600)
            os.replace(temporary, self._intent_path)
            self._commit_publication(intent, prepared, gate_z=gate_z, king_samples=king_samples)
            return True
        manifest = self.artifacts.resolve(prepared, passed=False)
        if passed and manifest is None:
            raise ContractError("a passing liquid confirmation did not publish its folded head")
        self._append(CONFIRMATION_RESOLVED, {"liquid_confirmation_id": confirmation_id, "passed": False,
                                             "z": z, "n": n, "reason": reason})
        return True

    def _commit_publication(self, intent: Mapping[str, Any], prepared: PreparedCandidate,
                            *, gate_z: float | None = None, king_samples=()) -> None:
        """Idempotently finish every step after a fixed passing result.

        Public object operations and private finalization are idempotent. The
        journal is authoritative about which records still need committing; a
        staged next salt lets recovery cross HEAD_APPLIED before local salt
        promotion without inventing a different schedule.
        """
        seat = self.state.liquid_seats[prepared.seat_id]
        confirmation_id = str(intent["confirmation_id"])
        resolved = next((row for row in reversed(self.state.liquid_confirmations)
                         if row["confirmation_id"] == confirmation_id), None)
        if resolved is None:
            manifest = self.artifacts.resolve(prepared, passed=True)
            self._append(CONFIRMATION_RESOLVED, {"liquid_confirmation_id": confirmation_id, "passed": True,
                "z": float(intent["z"]), "n": int(intent["n"]), "reason": "publication_recovery",
                "king_samples": [row.to_dict() for row in king_samples]})
            seat = self.state.liquid_seats[prepared.seat_id]
        elif resolved["passed"]:
            manifest = prepared.manifest
        else:
            # A later attempt may use the same public confirmation ID after an
            # infrastructure requeue. Its durable result supersedes the stale
            # intent; never publish the superseded candidate while checking.
            try:
                current = HeadManifest.from_json(self.artifacts.store.get(layout.CURRENT))
            except KeyError:
                current = None
            if current == prepared.manifest:
                raise ConfigError("a liquid crown was published after its confirmation was superseded")
            self.artifacts.store.delete(self._intent_key)
            self._intent_path.unlink(missing_ok=True)
            return
        if manifest != prepared.manifest:
            raise ContractError("liquid publication recovery changed the folded head")
        if seat["status"] != "crowned":
            new_salt = self._stage_next_salt(manifest.head.version_id)
            king = King(seat["uid"], seat["hotkey"], liquid_round_id(self.state), manifest.head.version_id, self.at,
                        seat["outcome"]["z"] if gate_z is None else gate_z)
            self._append(HEAD_APPLIED, {"liquid_seat_id": seat["seat_id"],
                "manifest": prepared.stacked_manifest.to_dict(), "folded_manifest": manifest.to_dict(),
                "round_seed": liquid_schedule_seed(manifest.head.version_id, new_salt),
                "schedule_seed": liquid_schedule_seed(manifest.head.version_id, new_salt),
                "king": king.to_dict(), "batch_sha256": seat["batch_sha256"],
                "lora_hash": seat["outcome"]["lora_hash"], "king_samples": [row.to_dict() for row in king_samples]})
        if self.state.head.version_id != manifest.head.version_id:
            raise ContractError("a liquid publication intent does not match the journal head")
        old = str(intent["head_version_id"])
        if not any(row["head_version_id"] == old for row in self.state.liquid_salts):
            if self.state.head.version_id not in self._salts:
                self._load_salt()
            if old not in self._salts:
                raise ConfigError("liquid salt recovery lacks the old head's secret")
            revealed = self._salts[old]
            self._new_salt(self.state.head.version_id, self._salts[self.state.head.version_id])
            self._append(SALT_REVEALED, {"head_version_id": old, "salt": revealed})
        self._next_salt_path.unlink(missing_ok=True)
        self.artifacts.store.delete(f"private/liquid/next-salt/{self.state.head.version_id}.json")
        self._rebind_head_seats()
        self.artifacts.finalize(prepared)
        self.artifacts.store.delete(self._intent_key)
        self._intent_path.unlink(missing_ok=True)

    def _load_intent(self) -> dict[str, Any] | None:
        cached = self._intent_path.read_bytes() if self._intent_path.exists() else None
        try:
            durable = self.artifacts.store.get(self._intent_key) if self.artifacts is not None else None
        except KeyError:
            durable = None
        if cached is not None and durable is not None and cached != durable:
            raise ConfigError("liquid publication intent records disagree")
        raw = durable if durable is not None else cached
        if raw is None:
            return None
        try:
            intent = json.loads(raw)
        except ValueError as exc:
            raise ConfigError("the liquid publication intent is unreadable") from exc
        if not isinstance(intent, dict):
            raise ConfigError("the liquid publication intent is invalid")
        return intent

    def _recover_publication(self) -> None:
        """Recover a fixed pass from durable intent, including partial commits."""
        if self.artifacts is None:
            return
        intent = self._load_intent()
        active = self.state.liquid_confirmation
        if intent is None:
            if active is not None:
                prepared = self.artifacts.load(active["seat_id"])
                if prepared is not None:
                    try:
                        current = HeadManifest.from_json(self.artifacts.store.get(layout.CURRENT))
                    except KeyError:
                        return
                    if current == prepared.manifest:
                        raise ConfigError("a published liquid crown lacks its result intent; manual reconciliation required")
            return
        confirmation_id = str(intent.get("confirmation_id", ""))
        if active is not None:
            if (confirmation_id != active["confirmation_id"]
                    or intent.get("head_version_id") != active["head_version_id"]
                    or intent.get("prepared_digest") != active["prepared_digest"]):
                raise ConfigError("the liquid publication intent does not match the active confirmation")
            seat = self.state.liquid_seats[active["seat_id"]]
        else:
            resolved = next((row for row in reversed(self.state.liquid_confirmations)
                             if row["confirmation_id"] == confirmation_id), None)
            if resolved is None or not resolved["passed"]:
                raise ConfigError("the liquid publication intent has no active or passed confirmation")
            seat = self.state.liquid_seats[resolved["seat_id"]]
            if intent.get("prepared_digest") != resolved["prepared_digest"]:
                if resolved["passed"]:
                    raise ConfigError("the liquid publication intent does not match its resolved candidate")
                self.artifacts.store.delete(self._intent_key)
                self._intent_path.unlink(missing_ok=True)
                return
        prepared = self.artifacts.load(seat["seat_id"])
        if prepared is None:
            if seat["status"] == "crowned" and any(
                    row["head_version_id"] == intent.get("head_version_id") for row in self.state.liquid_salts):
                self.artifacts.store.delete(self._intent_key)
                self._intent_path.unlink(missing_ok=True)
                return
            if active is not None and seat["status"] == "candidate":
                # An expired attempt's fixed result was superseded before its
                # journal commit. Its staged artifacts were never public.
                self.artifacts.store.delete(self._intent_key)
                self._intent_path.unlink(missing_ok=True)
                return
            raise ConfigError("the liquid publication intent lacks its prepared candidate")
        if active is not None and prepared.digest() != active["prepared_digest"]:
            try:
                current = HeadManifest.from_json(self.artifacts.store.get(layout.CURRENT))
            except KeyError:
                current = None
            if current == prepared.manifest:
                raise ConfigError("a superseded liquid candidate has already become public")
            self.artifacts.store.delete(self._intent_key)
            self._intent_path.unlink(missing_ok=True)
            return
        self._validate_prepared(seat, prepared, parent_head=str(intent.get("head_version_id", "")))
        if prepared.digest() != intent.get("prepared_digest"):
            raise ConfigError("the liquid publication intent names another prepared candidate")
        self._commit_publication(intent, prepared)

    def _rebind_head_seats(self) -> None:
        for seat in list(self.state.liquid_seats.values()):
            if seat["status"] != "queued":
                continue
            seed = liquid_schedule_seed(self.state.head.version_id, self.salt())
            if seat["round_seed"] == seed:
                continue
            if self.artifacts is not None and self.artifacts.pending(seat["seat_id"]):
                self.artifacts.discard(seat["seat_id"])
            self._append(SEAT_REQUEUED, {"seat_id": seat["seat_id"], "reason": "confirmed_new_head",
                "head_version_id": self.state.head.version_id, "round_seed": seed,
                "train_seed": train_seed(self.state.head.version_id, self.salt(), seat["batch_sha256"])})

    @staticmethod
    def _validate_prepared(seat: Mapping[str, Any], prepared: PreparedCandidate,
                           *, parent_head: str | None = None) -> None:
        prepared.check()
        parent_head = seat["head_version_id"] if parent_head is None else parent_head
        if (prepared.seat_id != seat["seat_id"] or prepared.batch_sha256 != seat["batch_sha256"]
                or prepared.batch_key != seat["batch_uri"]
                or prepared.stacked_manifest.head.parent_version_id != parent_head
                or prepared.artifact.head_version_id != parent_head
                or prepared.artifact.lora_hash != seat["outcome"]["lora_hash"]
                or prepared.merged_weights_sha256 != seat["outcome"]["merged_weights_sha256"]):
            raise ContractError("the verified liquid candidate does not match its candidate seat")
        ref = prepared.stacked_manifest.head.loras[-1]
        if ((ref.miner_uid, ref.miner_hotkey, ref.batch_sha256)
                != (seat["uid"], seat["hotkey"], seat["batch_sha256"])):
            raise ContractError("the verified liquid candidate does not match its miner registration")

    def requeue_expired(self, now: int) -> list[str]:
        requeued = []
        # A fixed passing result can never expire into a loss. Finish its
        # publication/head commit before considering any lease expiry.
        self._recover_publication()
        active = self.state.liquid_confirmation
        if active is not None and now > active.get("heartbeat_at", active["opened_at"]) + active["expected_duration_s"]:
            self._append(CONFIRMATION_REQUEUED, {"confirmation_id": active["confirmation_id"], "reason": "lease_expired"})
            requeued.append(active["seat_id"])
        for seat in list(self.state.liquid_seats.values()):
            if seat["status"] == "leased" and now > seat.get("heartbeat_at", seat["leased_at"]) + seat["expected_duration_s"]:
                lease_id = seat["lease_id"]
                self.settle_gate(seat["seat_id"], lease_id=lease_id, outcome="infrastructure", n=0,
                                 reason="lease_expired")
                if seat["infra_attempts"] + 1 < self.state.params.max_infra_attempts:
                    self._append(SEAT_REQUEUED, {"seat_id": seat["seat_id"], "reason": "lease_expired",
                                                 "head_version_id": self.state.head.version_id,
                                                 "round_seed": seat["round_seed"], "train_seed": seat["train_seed"]})
                    requeued.append(seat["seat_id"])
        return requeued

    def private_batch_key(self, seat_id: str) -> str:
        if seat_id not in self.state.liquid_seats:
            raise ConfigError("unknown liquid seat")
        return layout.liquid_seat_batch(seat_id)


def cutover_check(state: State) -> dict[str, Any]:
    """Read a copied production journal; no store, chain or writer is opened."""
    if state.genesis is None or state.params is None or not state.heads:
        raise ConfigError("cutover journal lacks genesis, current params or head")
    if state.round is not None:
        raise ConfigError("cutover requires the last production round to be settled and closed")
    if state.pending_king is not None:
        raise ConfigError("cutover requires the pending production crown to be resolved")
    if not state.kings:
        raise ConfigError("cutover requires at least one production king")
    return {"ok": True, "last_round": state.rounds[-1].round_id if state.rounds else "genesis",
            "last_round_settled": state.round is None, "head_version_id": state.head.version_id,
            "kings": len(state.kings), "params_hash": state.params.params_hash,
            "null_rounds": len(state.null_rounds)}


def weights_dry_run(state_dir: Path, *, client: Any = None, reader: Any = None,
                    params: Params | None = None, wallet_hotkey: str = "") -> dict[str, Any]:
    """The production writer's report, with all chain access explicitly injected."""
    view = read_view(state_dir)
    if client is None and reader is None:
        return {"dry_run": True, "source": view.source, "kings": [king.to_dict() for king in view.kings],
                "null_rounds": list(view.null_rounds), "validator_hotkey": view.validator_hotkey,
                "params_hash": view.params.params_hash if view.params is not None else None}
    if client is None or reader is None:
        raise ConfigError("liquid weights dry-run needs both an injected chain client and reader")
    from ..weights_writer import dry_run as writer_dry_run
    return {"dry_run": True} | writer_dry_run(lambda: view, client, reader, params or view.params or Params(), wallet_hotkey)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m sn120_v2.liquid.net", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("run", "cutover-check", "weights-dry-run"):
        command = commands.add_parser(name)
        command.add_argument("--state-dir", required=True)
        if name == "run":
            command.add_argument("--stack", required=True)
            command.add_argument("--once", action="store_true", help="one full offline-capable poll, then exit")
            command.add_argument("--poll-s", type=float, default=30.0)
            command.add_argument("--max-nodes", type=int, default=1)
            command.add_argument("--dry-fleet", action="store_true")
            command.add_argument("--node-list", help="pod_id<TAB>ssh target file; required with --dry-fleet")
            command.add_argument("--known-hosts", default=os.environ.get("SN120_LIQUID_KNOWN_HOSTS", ""))
            command.add_argument("--source", required=True, help="v2 source directory pushed to registered nodes")
            command.add_argument("--freeze", required=True, help="operator-supplied exact production dependency freeze")
            command.add_argument("--reserve", required=True, help="prepared production reserve catalog directory")
            command.add_argument("--vllm-version", required=True)
            command.add_argument("--king-pool-target", type=int, default=8)
            command.add_argument("--king-bank-dir", default="",
                                 help="optional AV /root/liq/kingbank directory, containing <head8>.json")
            command.add_argument("--box-enabled", action="store_true",
                                 help="opt in only after independent qualification; default stays pooled")
            command.add_argument("--box-workers", nargs="*", default=(),
                                 help="explicit golden-orbit-6e:0..7 workers; never other challenger GPUs")
            command.add_argument("--box-qualification", default="",
                                 help="operator measurement JSON: rollouts_per_s, scorer_wall_s, independent_coverage")
            command.add_argument("--generator-root", default="",
                                 help="co-located central box reads local generator DONE/progress markers")
            command.add_argument("--lease-ttl-s", type=int, default=3600)
            command.add_argument("--fleet-ttl-s", type=int, default=28800)
            command.add_argument("--execute-fleet", action="store_true", help="permit exact-ID Lium rentals/releases")
        if name == "weights-dry-run":
            command.add_argument("--network", help="chain node for the read-only production writer report")
            command.add_argument("--wallet", help="optional NAME/HOTKEY for read-only setter preflight")
            command.add_argument("--wallet-path", default="")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    directory = Path(args.state_dir)
    path = directory / JOURNAL_FILE
    if args.command == "cutover-check":
        from ..journal import read_journal
        print(json.dumps(cutover_check(replay(read_journal(path))), sort_keys=True))
        return 0
    if args.command == "weights-dry-run":
        kwargs = {}
        if args.network:
            from ..chain import Reader, SubtensorClient
            params = read_view(directory).params or Params()
            client = SubtensorClient.connect(params.netuid, args.network, args.wallet or "", args.wallet_path)
            kwargs = {"client": client, "reader": Reader(client, params.netuid), "params": params,
                      "wallet_hotkey": client.signer() if args.wallet else ""}
        print(json.dumps(weights_dry_run(directory, **kwargs), sort_keys=True))
        return 0
    from ..controller import StackContext
    from ..gpu.plan import install_digest
    from .netops import FleetConfig, FleetManager
    from .netruntime import JournalWorkers, NetworkRuntime, NodeBootstrap, load_dry_nodes
    from .kingbox import BoxScorerActivity
    from .pooled import PoolIdentity, sampling_params_digest
    from .smoke import SshChannel
    if args.poll_s <= 0 or args.max_nodes < 1 or args.max_nodes > 16 or args.king_pool_target < 1:
        raise ConfigError("liquid run needs a positive poll interval, 1..16 max nodes and a positive king pool target")
    if args.dry_fleet and not args.node_list:
        raise ConfigError("--dry-fleet requires --node-list")
    if not args.dry_fleet and args.node_list:
        raise ConfigError("--node-list is only accepted with --dry-fleet")
    if not args.dry_fleet and not args.execute_fleet:
        raise ConfigError("rental mode requires --execute-fleet; use --dry-fleet --node-list for existing nodes")
    if not args.known_hosts:
        raise ConfigError("--known-hosts or SN120_LIQUID_KNOWN_HOSTS is required")
    context = StackContext(directory, Params(), "liquid-run")
    stack = load_stack(args.stack, context)
    if stack.folder is None or stack.publisher is None or stack.entropy is None:
        raise ConfigError("liquid production stack needs fold, publisher and block-hash adapters")
    with CoordinatorLock(directory):
        journal = Journal(path, f"liquid:{socket.gethostname()}:{os.getpid()}", int(time.time()),
                          Mirror(stack.store) if stack.mirror else None)
        channels = {}
        workers = []
        known_hosts = Path(args.known_hosts)
        if args.dry_fleet:
            for row in load_dry_nodes(args.node_list):
                channels[row["pod_id"]] = SshChannel(shlex.split(row["ssh"]), known_hosts)
                workers.extend(f"{row['pod_id']}:{gpu}" for gpu in range(8))
        provider = None if args.dry_fleet else CliProvider()
        fleet = None if args.dry_fleet else FleetManager(
            directory, config=FleetConfig(enabled=True, max_nodes=args.max_nodes, lease_ttl_s=args.fleet_ttl_s),
            provider=provider)
        # The channel is bound before CandidatePublisher so gate result
        # artifact pulls use the same authenticated SSH path as leases.
        holder = {"workers": None}
        def pull(seat_id: str, name: str) -> bytes:
            if holder["workers"] is None:
                raise ConfigError("liquid artifact pull is not bound to a registered worker")
            return holder["workers"].pull_candidate(seat_id, name)
        artifacts = CandidatePublisher(stack.store, stack.folder, pull, head=stack.head)
        audit = Orchestrator(directory / "liquid-audit.json", signer=_signer_from_env())
        def pool_identity(state):
            return PoolIdentity(state.head.version_id, sampling_params_digest(state.params),
                                args.vllm_version, install_digest(), state.head.base_hash)
        network = NetworkCoordinator(journal, artifacts=artifacts, pool_identity=pool_identity,
                                     pool_root=directory, audit=audit, king_pool_target=args.king_pool_target)
        if not args.box_enabled and (args.box_workers or args.box_qualification or args.generator_root):
            raise ConfigError("king-box options require explicit --box-enabled")
        qualification = None
        if args.box_qualification:
            raw = Path(args.box_qualification).read_bytes()
            if len(raw) > 4096:
                raise ConfigError("king-box qualification is a small operator measurement document")
            qualification = json.loads(raw)
            if not isinstance(qualification, dict):
                raise ConfigError("king-box qualification must be a JSON object")
        if args.box_enabled:
            if not args.generator_root or len(set(args.box_workers)) != 8:
                raise ConfigError("king-box activation needs its generator root and eight distinct box workers")
            if {worker.rsplit(":", 1)[0] for worker in args.box_workers} != {"golden-orbit-6e"}:
                raise ConfigError("central king-box workers must be golden-orbit-6e:0..7")
        scorer_active = (BoxScorerActivity(Path(args.generator_root)) if args.box_enabled
                         else lambda: False)
        workers_adapter = JournalWorkers(network, stack, workers=workers, channels=channels,
                                         remote_root="/var/lib/sn120/liquid", lease_ttl_s=args.lease_ttl_s,
                                         vllm_version=args.vllm_version, box_enabled=args.box_enabled,
                                         box_workers=args.box_workers, box_qualification=qualification,
                                         scorer_active=scorer_active,
                                         king_bank_dir=Path(args.king_bank_dir) if args.king_bank_dir else None)
        holder["workers"] = workers_adapter
        runtime = NetworkRuntime(stack, network, fleet=fleet, workers=workers_adapter, poll_s=args.poll_s)
        # Only channels created from an explicit dry list or the exact rental
        # response are registered. Pod discovery is deliberately absent.
        from .netruntime import rental_ssh
        def prepare(pod_id, channel, bootstrap=True):
            bootstrapper = NodeBootstrap(channel, pod_id=pod_id, source=Path(args.source), freeze=Path(args.freeze),
                                         reserve=Path(args.reserve),
                                         current_bank=workers_adapter._current_bank_path() if args.king_bank_dir else None)
            bootstrapper.ensure(bootstrap=bootstrap)
            if pod_id == "golden-orbit-6e" and args.box_enabled:
                if scorer_active():
                    raise ConfigError("king-box reconfiguration waits for the local scorer to finish")
                for gpu in range(8):
                    bootstrapper.worker(gpu, king_box_port=9100 + gpu,
                                        generator_root=args.generator_root)
        runtime.bootstrap = {"known_hosts": known_hosts, "bootstrap": prepare}
        workers_adapter.bootstrap = prepare
        runtime.run(once=args.once, fleet_execute=args.execute_fleet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
