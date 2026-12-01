"""Share circuit-breaker OPEN decisions between gateway pods via Redis pub/sub.

Without this, each of N pods must independently discover that a provider is down, sending
N x (consecutive_failures) doomed requests. With it, the first pod to trip broadcasts and the
others skip the provider within ~100 ms. Each pod still keeps its own local breaker, so the system
keeps working (just slower to converge) if Redis is unavailable.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid

import orjson
from redis.asyncio import Redis

from gateway.resilience.circuit_breaker import BreakerRegistry, CircuitBreaker

log = logging.getLogger(__name__)

CHANNEL = "gw:breaker-events"


class BreakerSync:
    def __init__(self, redis: Redis, breakers: BreakerRegistry, *, pod_id: str | None = None) -> None:
        self.redis = redis
        self.breakers = breakers
        self.pod_id = pod_id or uuid.uuid4().hex[:12]
        self._task: asyncio.Task[None] | None = None
        self._pending: set[asyncio.Task[object]] = set()
        breakers.on_open = self.publish

    def publish(self, breaker: CircuitBreaker, cooldown_s: float) -> None:
        # Only locally-detected trips reach here (force_open from a peer doesn't re-publish).
        msg =orjson.dumps({"pod": self.pod_id, "name": breaker.name, "cooldown_s": cooldown_s})
        try:
            task = asyncio.get_running_loop().create_task(self.redis.publish(CHANNEL, msg))
        except RuntimeError:
            return  # no running loop (e.g. sync unit test)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    def handle(self, raw: bytes | str) -> None:
        try:
            msg = orjson.loads(raw)
        except orjson.JSONDecodeError:
            return
        if msg.get("pod") == self.pod_id:
            return
        self.breakers.get(msg["name"]).force_open(float(msg["cooldown_s"]))

    async def _listen(self) -> None:
        while True:
            try:
                pubsub = self.redis.pubsub()
                await pubsub.subscribe(CHANNEL)
                async for message in pubsub.listen():
                    if message.get("type") == "message":
                        self.handle(message["data"])
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # Redis down: retry later, local breakers still work
                log.warning("breaker sync disconnected: %s", exc)
                await asyncio.sleep(5)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._listen())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
