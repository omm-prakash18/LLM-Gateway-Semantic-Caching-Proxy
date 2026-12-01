"""Retry timing and the retry budget.

Full-jitter backoff (sleep = random(0, min(cap, base * 2^attempt))) spreads retries out so pods
don't retry in lock-step. The retry budget caps retries at a fraction of recent traffic: during a
real outage, unlimited retries would multiply load on an already-failing provider.
"""

from __future__ import annotations

import random
import time
from collections import deque
from collections.abc import Callable


def full_jitter_backoff(
    attempt: int, *, base_s: float = 0.05, cap_s: float = 1.0, rng: Callable[[], float] = random.random
) -> float:
    return rng() * min(cap_s, base_s * 2**attempt)


class RetryBudget:
    def __init__(
        self,
        ratio: float = 0.1,
        *,
        min_retries_per_window: int = 10,
        window_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ratio = ratio
        self.min_retries = min_retries_per_window
        self.window_s = window_s
        self.clock = clock
        self._requests: deque[float] = deque()
        self._retries: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        for q in (self._requests, self._retries):
            while q and q[0] < cutoff:
                q.popleft()

    def record_request(self) -> None:
        now = self.clock()
        self._prune(now)
        self._requests.append(now)

    def try_spend(self) -> bool:
        now = self.clock()
        self._prune(now)
        allowed = max(self.min_retries, int(len(self._requests) * self.ratio))
        if len(self._retries) >= allowed:
            return False
        self._retries.append(now)
        return True
