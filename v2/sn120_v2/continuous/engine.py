"""Shared deterministic decisions for the controller, replay and task simulator."""
from __future__ import annotations

import dataclasses
import math
import time
from collections import Counter
from typing import Callable

from ..canonical import digest
from ..params import Params
from ..types import PASS
from .config import ContinuousConfig
from .guards import GuardPolicy
from .stats import fixed_z_futile, make_test


@dataclasses.dataclass(frozen=True)
class Batch:
    batch_id: str
    hotkey: str
    uid: int
    queue_pos: int
    lora_hash: str
    effect: float = 0.0
    train_s: float = 0.0
    batch_sha256: str = ""
    frozen: object = dataclasses.field(default=None, compare=False)
    trained_artifact: object = dataclasses.field(default=None, compare=False)
    # Pool task ids of this batch's own training prompts: draws on them are voided for this seat only.
    excluded_tasks: frozenset = dataclasses.field(default=frozenset(), compare=False)


@dataclasses.dataclass
class Seat:
    batch: Batch
    gpu: int
    join: int
    generation: int
    head_version: str
    cursor: int
    model_id: str
    model_version: str
    status: str = "ready"
    recite_share: float = 0.0
    kl: dict | None = None
    gates: dict = dataclasses.field(default_factory=dict)
    test: object = None
    futility_test: object = None
    codes: list[str] = dataclasses.field(default_factory=list)
    king_codes: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    anchors: list[bool] = dataclasses.field(default_factory=list)
    excluded: int = 0  # draws voided for this seat because the task is one of its own training prompts

    def identity(self) -> dict:
        return {"batch_id": self.batch.batch_id, "hotkey": self.batch.hotkey, "uid": self.batch.uid,
                "queue_pos": self.batch.queue_pos, "lora_hash": self.batch.lora_hash,
                "model_version": self.model_version, "gpu": self.gpu}


class GPUState:
    """One exclusive role per GPU; crown preserves two king copies at all times."""
    def __init__(self, gpus: list[int], king_gpus: int, initial_model: str):
        if len(gpus) < king_gpus + 1:
            raise ValueError("continuous evaluation needs at least one king GPU and one seat")
        self.roles = {gpu: ("free", "") for gpu in gpus}
        for gpu in gpus[:king_gpus]:
            self.roles[gpu] = ("king", initial_model)
        self.king_gpus = gpus[:king_gpus]

    @property
    def free(self) -> list[int]:
        return [gpu for gpu, (role, _) in self.roles.items() if role == "free"]

    def assign(self, gpu: int, role: str, model: str) -> None:
        if self.roles[gpu][0] != "free":
            raise ValueError(f"GPU {gpu} is already allocated")
        self.roles[gpu] = (role, model)

    def release(self, gpu: int) -> None:
        self.roles[gpu] = ("free", "")

    def crown(self, winner_gpu: int, new_model: str, release: Callable[[int], None], reload: Callable[[int], None]) -> int:
        if self.roles[winner_gpu][0] != "seat":
            raise ValueError("only a seated GPU can become king")
        old_kings = list(self.king_gpus)
        if len(old_kings) == 1:
            reloaded = self.free[0]
            self.assign(reloaded, "king", new_model)
            reload(reloaded, new_model)
            self.roles[reloaded] = ("king", new_model)
            self.roles[winner_gpu] = ("king", new_model)
            self.king_gpus = [winner_gpu, reloaded]
            return []
        reloaded = old_kings[-1]
        freed = old_kings[:-1]
        # winner -> copy 0; one old king -> copy 1; all other old kings are freed.
        self.roles[winner_gpu] = ("king", new_model)
        reload(reloaded, new_model)
        self.roles[reloaded] = ("king", new_model)
        for gpu in freed:
            release(gpu)
            self.roles[gpu] = ("free", "")
        self.king_gpus = [winner_gpu, reloaded]
        assert len([gpu for gpu, (role, model) in self.roles.items() if role == "king"]) == 2
        assert len(set(self.king_gpus)) == 2
        return freed



class DecisionEngine:
    """The only implementation of paired updates, guards, crown and removal."""
    def __init__(self, config: ContinuousConfig, gpus: list[int], *, initial_model: str = "king",
                 initial_version: str = "genesis", params: Params | None = None, backend=None,
                 emit: Callable[[str, dict], None] | None = None, clock: Callable[[], int] = lambda: int(time.time())):
        self.config = config
        self.gpus = GPUState(gpus, config.king_gpus, initial_model)
        self.king_model, self.head_version = initial_model, initial_version
        self.generation = 0
        self.seats: dict[str, Seat] = {}
        self.removed = Counter()
        self.gated_out = 0
        self.queued = 0
        self.kings = []
        self.pending_king: dict[int, list[dict]] = {}
        self.params = params or Params()
        self.guard_policy = GuardPolicy(self.params, min_draws=config.min_draws_crown)
        self.backend = backend
        self.emit = emit or (lambda kind, data: None)
        self.clock = clock
        self.draw = -1

    def _journal(self, kind: str, data: dict) -> None:
        self.emit(kind, {"config_hash": self.config.config_hash, **data})

    def add_seat(self, batch: Batch, gpu: int, *, cursor: int, recite_share: float = 0.0, lora_hash: str = "", kl=None, gates=None) -> Seat:
        if gpu not in self.gpus.free:
            raise ValueError("seat needs a free GPU")
        self.gpus.assign(gpu, "seat", batch.batch_id)
        seat = Seat(batch, gpu, cursor + 1, self.generation, self.head_version, cursor + 1,
                    lora_hash or batch.lora_hash, f"{lora_hash or batch.lora_hash}:{batch.queue_pos}:{batch.hotkey}",
                    recite_share=recite_share, kl=kl, gates=gates or {})
        seat.test = make_test(self.config.cs_method, **self.config.stats_kwargs())
        self.seats[batch.batch_id] = seat
        self.queued = max(0, self.queued - 1)
        return seat

    def record_king(self, row: dict) -> None:
        self.pending_king.setdefault(row["draw"], []).append(row)

    def pair_for(self, seat: Seat, draw: int) -> tuple[dict, dict] | None:
        if seat.generation != self.generation or draw < seat.join:
            return None
        king = self.pending_king.get(draw, [])
        rows = [row for row in king if row["model_version"] == self.head_version and row.get("generation") == self.generation]
        return (rows[0], rows[1]) if len(rows) == 2 else None

    def eligible(self, seat):
        if self.backend is not None and hasattr(self.backend, "prepare_crown") and seat.kl is None:
            gate = self.backend.prepare_crown(seat.batch.batch_id)
            seat.kl = gate.get("kl")
            seat.gates = gate
            if not gate["ok"]:
                return False, gate["reasons"], {}
        return self.guard_policy.evaluate(seat.codes, seat.king_codes, seat.anchors,
                                          recite_share=seat.recite_share, kl=seat.kl)

    def update(self, seat: Seat, row: dict, king0: dict, king1: dict) -> dict:
        if not (row["draw"] == king0["draw"] == king1["draw"] and row["task_id"] == king0["task_id"] == king1["task_id"]):
            raise ValueError("paired rows must name the same draw and task")
        if len({row["rollout_seed"], king0["rollout_seed"], king1["rollout_seed"]} & {row["rollout_seed"], king0["rollout_seed"]}) != 1:
            raise ValueError("seat and first king copy must share the rollout seed")
        p = row["pass"]
        k = (king0["pass"] + king1["pass"]) / 2
        d = p - k
        seat.test.update(d)
        if seat.futility_test is None:
            seat.futility_test = make_test(self.config.cs_method, **self.config.stats_kwargs(alpha=self.config.alpha_futility))
        seat.futility_test.update(d)
        seat.codes.append(row["code"])
        seat.king_codes.append((king0["code"], king1["code"]))
        seat.anchors.append(bool(row["anchor"]))
        seat.cursor = row["draw"] + 1
        if self.backend is not None and hasattr(self.backend, "outcome_gate"):
            seat.kl = self.backend.outcome_gate(seat.batch.batch_id, seat.codes, seat.king_codes)
        facts = seat.test.snapshot()
        if seat.test.n >= self.config.task_cap:
            return self.remove(seat, "task_cap", facts)
        if seat.test.n % self.config.decision_every:
            return {"kind": "paired", "seat": seat.batch.batch_id, **facts}
        if self.config.futility_rule == "cs_upper":
            if seat.futility_test.upper < self.config.crown_threshold + self.config.futility_margin:
                return self.remove(seat, "futility", facts | {"UB_futility": seat.futility_test.upper})
        elif fixed_z_futile(seat.test.mean, seat.test.se, seat.test.n, theta=self.config.crown_threshold,
                            margin=self.config.futility_margin, z=self.config.futility_z,
                            min_draws=self.config.futility_min_draws):
            return self.remove(seat, "futility", facts)
        if seat.test.n >= self.config.min_draws_crown and seat.test.signal:
            ok, reasons, guards = self.eligible(seat)
            if not ok:
                return self.remove(seat, "guard", facts | {"guard_reasons": reasons} | guards)
        return {"kind": "paired", "seat": seat.batch.batch_id, **facts}

    def signals(self) -> list[Seat]:
        out = []
        for seat in self.seats.values():
            if seat.test.n < self.config.min_draws_crown or seat.test.n % self.config.decision_every or not seat.test.signal:
                continue
            ok, _, _ = self.eligible(seat)
            if ok:
                out.append(seat)
        return sorted(out, key=lambda seat: (-seat.test.mean, seat.batch.queue_pos, seat.batch.batch_id))

    def remove(self, seat: Seat, reason: str, facts: dict) -> dict:
        if self.backend is not None and hasattr(self.backend, "release"):
            self.backend.release(seat.gpu)  # stop the seat's server before its GPU is reused
        self.gpus.release(seat.gpu)
        self.removed[reason] += 1
        data = seat.identity() | {"reason": reason, "draw_range": [seat.join, seat.cursor], **facts}
        if seat.excluded:
            data["excluded_draws"] = seat.excluded
        self._journal("seat_removed", data)
        del self.seats[seat.batch.batch_id]
        return {"kind": "seat_removed", **data}

    def crown(self, seat: Seat) -> dict:
        facts = seat.test.snapshot()
        identity = seat.identity()
        new_model = seat.batch.batch_id
        promoted = self.backend.promote(seat) if self.backend is not None and hasattr(self.backend, "promote") else seat.model_version
        if self.backend is not None:
            self.gpus.crown(seat.gpu, new_model, self.backend.release, self.backend.reload)
        else:
            self.gpus.crown(seat.gpu, new_model, lambda gpu: None, lambda gpu, model: None)
        self.king_model, self.head_version = new_model, promoted
        del self.seats[seat.batch.batch_id]
        self.generation += 1
        self.kings.append({"seat": identity, "at": self.clock(), "n": facts["n"], "LB": facts["LB"]})
        self._journal("crown_continuous", identity | {"head_version": promoted, "generation": self.generation, **facts})
        resets = []
        for remaining in self.seats.values():
            remaining.generation = self.generation
            remaining.join = max(remaining.cursor, self.draw + 1)
            remaining.test = make_test(self.config.cs_method, **self.config.stats_kwargs())
            remaining.futility_test = make_test(self.config.cs_method, **self.config.stats_kwargs(alpha=self.config.alpha_futility))
            remaining.codes.clear()
            remaining.king_codes.clear()
            remaining.anchors.clear()
            resets.append(remaining.identity())
        self._journal("king_reset", {"generation": self.generation, "head_version": promoted, "from_draw": self.draw + 1,
                                      "repair_on_reset": self.config.repair_on_reset, "seats": resets})
        if self.backend is not None and hasattr(self.backend, "reset_generation"):
            self.backend.reset_generation()
        return {"kind": "crown_continuous", **identity, **facts}

    def public_summary(self) -> dict:
        return {"kings": self.kings, "seated": len(self.seats), "queued": self.queued,
                "removed": dict(self.removed), "gated_out": self.gated_out}
