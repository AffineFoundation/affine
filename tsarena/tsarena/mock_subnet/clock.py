"""Deterministic virtual simulation clock for fast, flake-free asyncio runs."""

from __future__ import annotations

import asyncio
import heapq
import random
from typing import Any, Awaitable, TypeVar

_T = TypeVar("_T")


class SchedulerPerturber:
    """Seeded asyncio interleaving perturber for concurrency fuzz testing.

    Injects deterministic ``asyncio.sleep(0)`` yields (and optional tiny virtual-time
    jitter) at await boundaries across fleet, cluster, judge, and orchestrator.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        max_yields: int = 3,
        max_jitter_s: float = 0.0,
        clock: "SimClock | None" = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.max_yields = max(0, int(max_yields))
        self.max_jitter_s = max(0.0, float(max_jitter_s))
        self.clock = clock
        self.perturb_calls: int = 0

    async def perturb(self, point_name: str = "") -> None:
        self.perturb_calls += 1
        n = self.rng.randint(0, self.max_yields) if self.max_yields > 0 else 0
        for _ in range(n):
            await asyncio.sleep(0)
        if self.max_jitter_s > 0.0 and self.clock is not None:
            dt = self.rng.uniform(0.0, self.max_jitter_s)
            if dt > 0.0:
                await self.clock.sleep(dt)


class SimClock:
    """Discrete-event virtual clock over standard ``asyncio``.

    Tasks call ``await clock.sleep(dt)`` or ``await clock.wait_for(coro, timeout)``.
    Whenever no other ready callbacks remain in the event loop, the background
    pump advances ``self.now`` directly to the earliest scheduled wake time and
    resolves all due timers in deterministic ``(wake_time, seq)`` order.
    """

    def __init__(self, start_s: float = 0.0) -> None:
        self.now: float = float(start_s)
        self._seq: int = 0
        self._heap: list[tuple[float, int, asyncio.Future[None]]] = []
        self._pump_task: asyncio.Task[None] | None = None
        self._closed: bool = False

    def _ensure_pump(self) -> None:
        if self._closed:
            return
        loop = asyncio.get_running_loop()
        if self._pump_task is None or self._pump_task.done():
            self._pump_task = loop.create_task(self._pump())

    async def _pump(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._closed:
            # Drop cancelled futures at heap head
            while self._heap and self._heap[0][2].cancelled():
                heapq.heappop(self._heap)
            if not self._heap:
                return
            # Yield until all other ready callbacks in the loop have run
            ready = getattr(loop, "_ready", None)
            if ready is not None:
                while len(ready) > 0:
                    await asyncio.sleep(0)
            else:
                await asyncio.sleep(0)
                await asyncio.sleep(0)

            while self._heap and self._heap[0][2].cancelled():
                heapq.heappop(self._heap)
            if not self._heap:
                return

            next_time = self._heap[0][0]
            if next_time > self.now:
                self.now = next_time

            # Wake all timers due at <= self.now in deterministic sequence order
            while self._heap and self._heap[0][0] <= self.now:
                _, _, fut = heapq.heappop(self._heap)
                if not fut.done():
                    fut.set_result(None)

            # Yield so newly woken tasks can execute before next time jump
            await asyncio.sleep(0)

    async def sleep(self, delay_s: float) -> None:
        """Sleep for ``delay_s`` simulated seconds."""
        if delay_s <= 0.0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._heap, (self.now + float(delay_s), self._seq, fut))
        self._ensure_pump()
        await fut

    async def wait_for(self, awaitable: Awaitable[_T], timeout: float) -> _T:
        """Await ``awaitable`` with a simulated-time timeout."""
        task = asyncio.ensure_future(awaitable)
        if timeout <= 0.0:
            await asyncio.sleep(0)
            if task.done():
                return task.result()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            raise asyncio.TimeoutError()

        timer = asyncio.create_task(self.sleep(timeout))
        try:
            done, pending = await asyncio.wait(
                {task, timer},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            for t in (task, timer):
                if not t.done():
                    t.cancel()
            await asyncio.gather(task, timer, return_exceptions=True)
            raise

        if task in done:
            timer.cancel()
            try:
                await timer
            except (asyncio.CancelledError, Exception):
                pass
            return task.result()

        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        raise asyncio.TimeoutError()

    def advance(self, delta_s: float) -> float:
        """Synchronously advance virtual time (for unit tests)."""
        if delta_s > 0:
            self.now += float(delta_s)
        return self.now

    def close(self) -> None:
        self._closed = True
        if self._pump_task is not None and not self._pump_task.done():
            self._pump_task.cancel()
        while self._heap:
            _, _, fut = heapq.heappop(self._heap)
            if not fut.done():
                fut.cancel()
