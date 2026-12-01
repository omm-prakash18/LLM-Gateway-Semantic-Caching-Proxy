"""Adaptive concurrency limiting (AIMD) per upstream target.

A fixed "max 100 in flight" is either too low (wasted capacity) or too high (queues explode when
the upstream slows down). AIMD finds the limit at runtime, like TCP congestion control:
- additive increase: each success raises the limit by 1/limit (~ +1 per "round" of requests)
- multiplicative decrease: an overload signal (429, 5xx, timeout) halves it

Priority: batch traffic may only use ``batch_share`` of the limit, keeping headroom for
interactive traffic, and it may wait longer for a slot. When no slot frees up in time the
caller treats the target as unavailable and spills over to the next one in the fallback chain.

``release`` is synchronous on purpose: it runs in ``finally`` blocks during client disconnects,
where awaiting (e.g. a lock) could be cancelled and leak the slot forever.
"""

from __future__ import annotations

import asyncio
from collections import deque

from gateway.auth.tenants import Priority


class AdaptiveConcurrencyLimiter:
    def __init__(
        self,
        *,
        initial: float = 128,
        min_limit: float = 4,
        max_limit: float = 1024,
        decrease_factor: float = 0.5,
        batch_share: float = 0.8,
    ) -> None:
        self.limit = float(initial)
        self.min_limit = min_limit
        self.max_limit = max_limit
        self.decrease_factor = decrease_factor
        self.batch_share = batch_share
        self.in_flight = 0
        self._waiters: deque[tuple[Priority, asyncio.Future[None]]] = deque()

    def _has_room(self, priority: Priority) -> bool:
        cap = self.limit * (self.batch_share if priority == "batch" else 1.0)
        return self.in_flight < cap

    async def acquire(self, priority: Priority, timeout_s: float) -> bool:
        # Waiters can't be starved by this fast path: release() hands a freed slot to eligible
        # waiters synchronously (in _wake) before any new arrival gets to run.
        if self._has_room(priority):
            self.in_flight += 1
            return True
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (priority, fut)
        self._waiters.append(entry)
        try:
            await asyncio.wait_for(fut, timeout_s)
            return True  # the slot was reserved for us in _wake()
        except TimeoutError:
            if entry in self._waiters:
                self._waiters.remove(entry)
            return False

    def release(self, outcome: str) -> None:
        """``outcome``: "success", "overload" or "ignore"."""
        self.in_flight = max(0, self.in_flight - 1)
        if outcome == "success":
            self.limit = min(self.max_limit, self.limit + 1 / self.limit)
        elif outcome == "overload":
            self.limit = max(self.min_limit, self.limit * self.decrease_factor)
        self._wake()

    def _wake(self) -> None:
        for _ in range(len(self._waiters)):
            priority, fut = self._waiters.popleft()
            if fut.done():  # timed out / cancelled
                continue
            if self._has_room(priority):
                self.in_flight += 1
                fut.set_result(None)
            else:
                self._waiters.append((priority, fut))
