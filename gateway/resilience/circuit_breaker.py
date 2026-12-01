"""Circuit breaker per (provider, model).

CLOSED    normal; failures are counted in a rolling window
OPEN      the target is skipped instantly (no wasted timeouts) until a cool-down passes
HALF_OPEN a few probe requests are let through; enough successes close it, any failure re-opens
          it with a doubled cool-down (exponential backoff with jitter, capped)

Only *retryable* upstream failures (429, 5xx, timeouts, connection errors) count. A 400 caused by
the client's own request says nothing about the provider's health.
"""

from __future__ import annotations

import enum
import logging
import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

log = logging.getLogger(__name__)


class BreakerState(enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BreakerConfig:
    window_s: float = 30.0
    min_requests: int = 20
    failure_rate: float = 0.5
    consecutive_failures: int = 5
    base_cooldown_s: float = 5.0
    max_cooldown_s: float = 300.0
    jitter: float = 0.2  # +/- 20 %
    half_open_probes: int = 3  # successes needed to close; also max concurrent probes


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        config: BreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        on_open: Callable[[CircuitBreaker, float], None] | None = None,
    ) -> None:
        self.name = name
        self.cfg = config or BreakerConfig()
        self.clock = clock
        self.rng = rng
        self.on_open = on_open
        self.state = BreakerState.CLOSED
        self.open_until = 0.0
        self.level = 0  # how many times in a row it has opened -> cool-down exponent
        self._events: deque[tuple[float, bool]] = deque()
        self._consecutive = 0
        self._probes_in_flight = 0
        self._probe_successes = 0

    # -- decisions ----------------------------------------------------------------------------
    def allow_request(self) -> bool:
        now = self.clock()
        if self.state is BreakerState.OPEN:
            if now < self.open_until:
                return False
            self._to_half_open()
        if self.state is BreakerState.HALF_OPEN:
            if self._probes_in_flight >= self.cfg.half_open_probes:
                return False
            self._probes_in_flight += 1
        return True

    # -- outcomes -----------------------------------------------------------------------------
    def record_success(self) -> None:
        if self.state is BreakerState.HALF_OPEN:
            self._probes_in_flight = max(0, self._probes_in_flight - 1)
            self._probe_successes += 1
            if self._probe_successes >= self.cfg.half_open_probes:
                self._close()
            return
        self._consecutive = 0
        self._record(True)

    def record_failure(self) -> None:
        if self.state is BreakerState.HALF_OPEN:
            self._probes_in_flight = max(0, self._probes_in_flight - 1)
            self._open()
            return
        if self.state is BreakerState.OPEN:
            return
        self._consecutive += 1
        self._record(False)
        total, failures = self._counts()
        if self._consecutive >= self.cfg.consecutive_failures or (
            total >= self.cfg.min_requests and failures / total >= self.cfg.failure_rate
        ):
            self._open()

    def record_neutral(self) -> None:
        """Request ended without telling us anything about health (client error, disconnect)."""
        if self.state is BreakerState.HALF_OPEN:
            self._probes_in_flight = max(0, self._probes_in_flight - 1)

    def force_open(self, cooldown_s: float) -> None:
        """Apply an OPEN decision made by another gateway pod."""
        if self.state is BreakerState.CLOSED:
            self.state = BreakerState.OPEN
            self.open_until = self.clock() + cooldown_s
            log.warning("circuit %s opened by peer for %.1fs", self.name, cooldown_s)

    # -- internals ----------------------------------------------------------------------------
    def _record(self, ok: bool) -> None:
        now = self.clock()
        self._events.append((now, ok))
        cutoff = now - self.cfg.window_s
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def _counts(self) -> tuple[int, int]:
        return len(self._events), sum(1 for _, ok in self._events if not ok)

    def _open(self) -> None:
        self.level += 1
        cooldown = min(self.cfg.max_cooldown_s, self.cfg.base_cooldown_s * 2 ** (self.level - 1))
        cooldown *= 1 + self.cfg.jitter * (2 * self.rng() - 1)
        self.state = BreakerState.OPEN
        self.open_until = self.clock() + cooldown
        self._events.clear()
        self._consecutive = 0
        log.warning("circuit %s OPEN for %.1fs (level %d)", self.name, cooldown, self.level)
        if self.on_open:
            self.on_open(self, cooldown)

    def _to_half_open(self) -> None:
        self.state = BreakerState.HALF_OPEN
        self._probes_in_flight = 0
        self._probe_successes = 0

    def _close(self) -> None:
        self.state = BreakerState.CLOSED
        self.level = 0
        self._events.clear()
        self._consecutive = 0
        log.info("circuit %s CLOSED", self.name)


class BreakerRegistry:
    def __init__(
        self,
        config: BreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.config = config or BreakerConfig()
        self.clock = clock
        self.rng = rng
        self.breakers: dict[str, CircuitBreaker] = {}
        self.on_open: Callable[[CircuitBreaker, float], None] | None = None

    def get(self, name: str) -> CircuitBreaker:
        b = self.breakers.get(name)
        if b is None:
            b = self.breakers[name] = CircuitBreaker(
                name, self.config, clock=self.clock, rng=self.rng, on_open=self._opened
            )
        return b

    def _opened(self, breaker: CircuitBreaker, cooldown: float) -> None:
        if self.on_open:
            self.on_open(breaker, cooldown)

    def snapshot(self) -> dict[str, str]:
        return {name: b.state.value for name, b in self.breakers.items()}
