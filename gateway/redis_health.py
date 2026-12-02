"""Shared Redis health tracking for components with a local fallback (rate limiter, exact cache).

- A failed call falls back locally for that request only.
- After ``failures_to_degrade`` consecutive failures the component is DEGRADED: it stops calling
  Redis entirely, so user requests never wait on a dead or hanging Redis.
- Recovery is detected by a background PING every ``probe_interval_s``, never by a user request.
  (Probing with live traffic made one request per pod wait for a timeout every few seconds for as
  long as the outage lasted.)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

log = logging.getLogger(__name__)


class RedisHealth:
    def __init__(
        self,
        name: str,
        ping: Callable[[], Awaitable[object]],
        *,
        failures_to_degrade: int = 3,
        probe_interval_s: float = 2.0,
        probe_timeout_s: float = 1.0,
    ) -> None:
        self.name = name
        self.ping = ping
        self.failures_to_degrade = failures_to_degrade
        self.probe_interval_s = probe_interval_s
        self.probe_timeout_s = probe_timeout_s
        self.degraded = False
        self._failures = 0
        self._probe: asyncio.Task[None] | None = None

    def ok(self) -> None:
        self._failures = 0

    def failed(self, exc: BaseException) -> None:
        self._failures += 1
        if self.degraded or self._failures < self.failures_to_degrade:
            return
        self.degraded = True
        log.warning("%s: Redis unavailable (%s); using the local fallback until it answers again",
                    self.name, exc)
        try:
            self._probe = asyncio.get_running_loop().create_task(self._probe_until_healthy())
        except RuntimeError:  # no running loop (sync tests): stay degraded until reset
            self._probe = None

    async def _probe_until_healthy(self) -> None:
        while self.degraded:
            await asyncio.sleep(self.probe_interval_s)
            try:
                await asyncio.wait_for(self.ping(), self.probe_timeout_s)
            except Exception:
                continue
            self.degraded = False
            self._failures = 0
            log.info("%s: Redis is answering again; back to shared state", self.name)

    async def aclose(self) -> None:
        if self._probe is not None:
            self._probe.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._probe
