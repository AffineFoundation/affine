"""Simulated 2x 8xB300 eval cluster with 1/M LoRA sharding, sticky routing, and sleep_reload."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ..envs.base import PolicyResponse
from .chaos import FaultInjector
from .clock import SimClock
from .submissions import SyntheticLoRABundle


@dataclass
class MockEngine:
    box_id: str
    gpu_id: int
    loaded_loras: set[str] = field(default_factory=set)
    restarting_until: float = -1.0
    requests_served: int = 0
    restarts: int = 0
    current_king_id: str = "base"

    @property
    def engine_id(self) -> str:
        return f"{self.box_id}:gpu-{self.gpu_id}"


class MockEvalCluster:
    """2x 8xB300 mock eval cluster implementing ``PolicyClientProtocol``.

    Features:
      - ``num_boxes=2``, ``gpus_per_box=8``, ``max_loras_per_gpu=8`` (1/M LoRA sharding).
      - Sticky per-rollout engine routing (all turns of one ``rollout_id`` stay on the same engine).
      - Configurable latency/throughput model.
      - Simulated vLLM engine crash + restart with automatic in-flight turn retry on same box.
      - ``sleep_reload`` king swap (~21.8 s default).
    """

    def __init__(
        self,
        *,
        num_boxes: int = 2,
        gpus_per_box: int = 8,
        max_loras_per_gpu: int = 8,
        tokens_per_s: float = 160.0,
        base_prefill_s: float = 0.08,
        engine_restart_s: float = 12.0,
        sleep_reload_s: float = 21.8,
        seed: int = 0,
        clock: SimClock | None = None,
        fault_injector: FaultInjector | None = None,
    ) -> None:
        self.num_boxes = max(1, num_boxes)
        self.gpus_per_box = max(1, gpus_per_box)
        self.max_loras_per_gpu = max(1, max_loras_per_gpu)
        self.tokens_per_s = tokens_per_s
        self.base_prefill_s = base_prefill_s
        self.engine_restart_s = engine_restart_s
        self.sleep_reload_s = sleep_reload_s
        self.seed = seed
        self.clock = clock or SimClock()
        self.fault_injector = fault_injector
        self.cancel_outcome: Callable[[], str] | None = None
        self.on_infra_wait: Callable[[str, float], None] | None = None

        self.engines: dict[str, MockEngine] = {}
        for b in range(self.num_boxes):
            box_id = f"box-{b}"
            for g in range(self.gpus_per_box):
                eng = MockEngine(box_id=box_id, gpu_id=g)
                self.engines[eng.engine_id] = eng

        self._bundles: dict[str, SyntheticLoRABundle] = {}
        self._seat_box: dict[str, str] = {}
        self._seat_engines: dict[str, list[str]] = {}
        self._sticky_route: dict[str, str] = {}  # rollout_id -> engine_id
        self._seat_task_counts: dict[str, int] = {}
        self._rr_cursor: dict[str, int] = {}

        self.current_king_id: str = "base"
        self.king_swaps: int = 0
        self.engine_restarts_total: int = 0
        self.total_requests: int = 0
        self.total_tokens: int = 0

    def load_epoch_seats(self, bundles: Sequence[SyntheticLoRABundle]) -> dict[str, list[str]]:
        """Shard LoRAs 1/M across boxes and across GPU groups obeying ``max_loras_per_gpu``."""
        self._bundles = {b.bundle_id: b for b in bundles}
        self._seat_box.clear()
        self._seat_engines.clear()
        self._sticky_route.clear()
        self._seat_task_counts.clear()
        self._rr_cursor.clear()

        for eng in self.engines.values():
            eng.loaded_loras.clear()

        box_shards: dict[str, list[str]] = {f"box-{b}": [] for b in range(self.num_boxes)}
        for idx, bundle in enumerate(bundles):
            box_id = f"box-{idx % self.num_boxes}"
            box_shards[box_id].append(bundle.bundle_id)
            self._seat_box[bundle.bundle_id] = box_id

        for box_id, seat_ids in box_shards.items():
            if not seat_ids:
                continue
            box_engs = [f"{box_id}:gpu-{g}" for g in range(self.gpus_per_box)]
            if len(seat_ids) <= self.max_loras_per_gpu:
                # Every GPU on the box serves all box LoRAs (8x replication on 8xB300)
                for sid in seat_ids:
                    self._seat_engines[sid] = list(box_engs)
                    for eid in box_engs:
                        self.engines[eid].loaded_loras.add(sid)
            else:
                # Split into groups so each GPU serves <= max_loras_per_gpu
                n_groups = max(2, (len(seat_ids) + self.max_loras_per_gpu - 1) // self.max_loras_per_gpu)
                n_groups = min(n_groups, self.gpus_per_box)
                group_size = max(1, self.gpus_per_box // n_groups)
                for s_idx, sid in enumerate(seat_ids):
                    g_idx = s_idx % n_groups
                    start = g_idx * group_size
                    end = self.gpus_per_box if g_idx == n_groups - 1 else min(self.gpus_per_box, start + group_size)
                    assigned = box_engs[start:end]
                    self._seat_engines[sid] = list(assigned)
                    for eid in assigned:
                        self.engines[eid].loaded_loras.add(sid)

        return box_shards

    def route_for_rollout(self, seat_id: str, rollout_id: str) -> MockEngine:
        """Sticky engine routing: all turns of ``rollout_id`` map to the same engine."""
        if rollout_id in self._sticky_route:
            return self.engines[self._sticky_route[rollout_id]]
        candidates = self._seat_engines.get(seat_id)
        if not candidates:
            # Fallback to box-0:gpu-0 if called outside load_epoch_seats
            eid = "box-0:gpu-0"
        else:
            cur = self._rr_cursor.get(seat_id, 0)
            eid = candidates[cur % len(candidates)]
            self._rr_cursor[seat_id] = cur + 1
        self._sticky_route[rollout_id] = eid
        return self.engines[eid]

    def trigger_engine_restart(self, engine_id: str) -> None:
        eng = self.engines[engine_id]
        eng.restarting_until = max(eng.restarting_until, self.clock.now + self.engine_restart_s)
        eng.restarts += 1
        self.engine_restarts_total += 1

    async def sleep_reload_king(self, new_king_id: str) -> float:
        """Simulate vLLM ``sleep_reload`` king weight swap across all boxes (~21.8 s)."""
        await self.clock.sleep(self.sleep_reload_s)
        self.current_king_id = new_king_id
        self.king_swaps += 1
        for eng in self.engines.values():
            eng.current_king_id = new_king_id
        return self.sleep_reload_s

    def _deterministic_rng(self, seat_id: str, rollout_id: str, turn: int) -> random.Random:
        h = hashlib.sha256(f"{self.seed}|{seat_id}|{rollout_id}|{turn}".encode("utf-8")).digest()
        return random.Random(int.from_bytes(h[:8], "big"))

    def _synthesize_output(
        self,
        *,
        seat_id: str,
        family: str,
        turn: int,
        rollout_id: str,
        metadata: Mapping[str, Any],
    ) -> tuple[str, float]:
        bundle = self._bundles.get(seat_id)
        rng = self._deterministic_rng(seat_id, rollout_id, turn)
        if bundle is not None:
            q_mean = bundle.profile.quality_for(family)
            noise = rng.gauss(0.0, bundle.profile.noise_std) if bundle.profile.noise_std > 0 else 0.0
            sampled_q = max(0.0, min(1.0, q_mean + noise))
        else:
            sampled_q = 0.5

        difficulty = float(metadata.get("difficulty", 0.5))
        # Calibrate pass probability monotonically with quality so stronger profiles reliably win.
        pass_prob = max(0.02, min(0.98, sampled_q + 0.15 * (0.5 - difficulty)))
        succeeds = rng.random() < pass_prob

        if family in ("swe", "terminal", "primerl", "web_browse"):
            max_turns = int(metadata.get("max_turns", 3))
            expected = str(metadata.get("expected") or "PASS")
            if turn + 1 < max_turns:
                return f"CMD:inspect_{family}_step_{turn}", sampled_q
            if succeeds:
                return f"CMD:apply_fix {expected} DONE", sampled_q
            return f"CMD:apply_fix FAIL_WRONG DONE", sampled_q

        if family == "long_context_qa":
            expected = str(metadata.get("expected") or "NEEDLE_42")
            if succeeds:
                return f"Based on the context, the answer is: {expected}", sampled_q
            return "Based on the context, the answer is: UNKNOWN_SPAN", sampled_q

        if family in ("llm_judge", "translation", "safety"):
            return f"QUALITY={sampled_q:.4f} {family} response for {metadata.get('task_id', '')}", sampled_q

        if family == "sql_data":
            expected = metadata.get("expected")
            if succeeds:
                return json.dumps(expected, sort_keys=True), sampled_q
            return json.dumps({"rows": [], "query": "SELECT 0"}, sort_keys=True), sampled_q

        if family == "math":
            expected = str(metadata.get("expected") or "1")
            if succeeds:
                return f"Step-by-step solution gives $\\boxed{{{expected}}}$.", sampled_q
            return "Step-by-step solution gives $\\boxed{999999}$.", sampled_q

        if family == "code":
            expected = str(metadata.get("expected") or "x")
            if succeeds:
                return f"```python\ndef solve(x):\n    return {expected}\n```", sampled_q
            return "```python\ndef solve(x):\n    return -99999\n```", sampled_q

        if family == "ifeval":
            constraints = metadata.get("constraints") or {}
            if succeeds:
                kws = list(constraints.get("required_keywords") or ["summary"])
                min_w = int(constraints.get("min_words", 5))
                words = list(kws)
                while len(words) < min_w:
                    words.append(f"token{len(words)}")
                text = " ".join(words)
                if constraints.get("all_caps"):
                    text = text.upper()
                return text, sampled_q
            return "wrong, output, with, commas", sampled_q

        if family == "llm_judge":
            return f"QUALITY={sampled_q:.4f} reasoned answer for {metadata.get('task_id', '')}", sampled_q

        if family == "structured_output":
            schema = metadata.get("schema") or {}
            if succeeds:
                obj: dict[str, Any] = {}
                for k, t in (schema.get("fields") or {}).items():
                    if t in ("int", "integer"):
                        obj[k] = 42
                    elif t in ("float", "number"):
                        obj[k] = 3.14
                    elif t in ("bool", "boolean"):
                        obj[k] = True
                    elif t in ("list", "array"):
                        obj[k] = ["a"]
                    else:
                        obj[k] = "val"
                for k, vals in (schema.get("enums") or {}).items():
                    if vals:
                        obj[k] = vals[0]
                return json.dumps(obj, sort_keys=True), sampled_q
            return "{broken json", sampled_q

        if family == "tool_use":
            expected_tool = metadata.get("expected_tool") or {"tool": "search", "args": {}}
            if succeeds:
                return json.dumps(expected_tool, sort_keys=True), sampled_q
            return json.dumps({"tool": "wrong_tool", "args": {}}, sort_keys=True), sampled_q

        expected = str(metadata.get("expected") or "OK")
        return expected if succeeds else "WRONG_ANSWER", sampled_q

    async def generate(
        self,
        seat_id: str,
        prompt: str,
        *,
        rollout_id: str,
        family: str,
        turn: int = 0,
        max_tokens: int = 1024,
        metadata: Mapping[str, Any] | None = None,
    ) -> PolicyResponse:
        meta = metadata or {}
        eng = self.route_for_rollout(seat_id, rollout_id)

        # Simulate stalling LoRA profile (hangs long enough for stall-trimmer to fire)
        bundle = self._bundles.get(seat_id)
        if bundle is not None and bundle.profile.stalls_after_tasks is not None:
            if turn == 0:
                self._seat_task_counts[seat_id] = self._seat_task_counts.get(seat_id, 0) + 1
            if self._seat_task_counts.get(seat_id, 0) > bundle.profile.stalls_after_tasks:
                # Sleep for 120 simulated minutes (exceeds 30-min stall threshold)
                await self.clock.sleep(120.0 * 60.0)

        # Check engine restart fault injection & wait for restart on the SAME engine
        restart_fid: str | None = None
        if self.fault_injector is not None:
            restart_fid = self.fault_injector.maybe_inject("vllm_engine_restart", seat_id=seat_id)
            if restart_fid is not None:
                self.trigger_engine_restart(eng.engine_id)

        if eng.restarting_until > self.clock.now:
            wait_s = eng.restarting_until - self.clock.now
            if self.on_infra_wait is not None:
                self.on_infra_wait(seat_id, wait_s)
            try:
                await self.clock.sleep(wait_s)
            except asyncio.CancelledError:
                if restart_fid is not None and self.fault_injector is not None:
                    outcome = self.cancel_outcome() if self.cancel_outcome is not None else "trimmed"
                    self.fault_injector.resolve(restart_fid, outcome, seat_id=seat_id)
                raise
            if self.on_infra_wait is not None:
                self.on_infra_wait(seat_id, 0.0)
            if restart_fid is not None and self.fault_injector is not None:
                self.fault_injector.resolve(restart_fid, "recovered", seat_id=seat_id)
        elif restart_fid is not None and self.fault_injector is not None:
            self.fault_injector.resolve(restart_fid, "recovered", seat_id=seat_id)

        tokens = min(max_tokens, 128 if family in ("math", "ifeval", "structured_output", "tool_use") else 256)
        lat_mult = bundle.profile.latency_multiplier if bundle is not None else 1.0
        # Keep non-stalling latency fast in sim time while respecting profile multiplier
        effective_mult = 1.0 if (bundle is not None and bundle.profile.stalls_after_tasks is not None) else lat_mult
        latency_s = (self.base_prefill_s + tokens / max(1.0, self.tokens_per_s)) * effective_mult
        await self.clock.sleep(latency_s)

        text, sampled_q = self._synthesize_output(
            seat_id=seat_id,
            family=family,
            turn=turn,
            rollout_id=rollout_id,
            metadata=meta,
        )
        eng.requests_served += 1
        self.total_requests += 1
        self.total_tokens += tokens

        return PolicyResponse(
            text=text,
            tokens=tokens,
            latency_s=latency_s,
            engine_id=eng.engine_id,
            metadata={"hidden_quality": sampled_q, "box_id": eng.box_id, "gpu_id": eng.gpu_id},
        )

    def status(self) -> dict[str, Any]:
        return {
            "num_boxes": self.num_boxes,
            "gpus_per_box": self.gpus_per_box,
            "max_loras_per_gpu": self.max_loras_per_gpu,
            "current_king_id": self.current_king_id,
            "king_swaps": self.king_swaps,
            "engine_restarts_total": self.engine_restarts_total,
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "sticky_routes_count": len(self._sticky_route),
        }
