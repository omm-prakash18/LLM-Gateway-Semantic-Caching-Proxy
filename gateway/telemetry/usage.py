"""Usage events: one record per request, written asynchronously off the hot path.

The gateway never writes to Postgres on a request. It appends events to an in-process buffer that a
background task flushes to a Redis Stream in pipelined batches (one round trip per ~500 events).
The metering worker (workers/metering.py) consumes the stream into Postgres.

If Redis is down, events stay buffered (bounded); when the buffer is full the oldest are dropped
and counted, rather than letting memory grow or slowing down requests.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import orjson
from redis.asyncio import Redis

log = logging.getLogger(__name__)

STREAM = "usage-events"


@dataclass
class UsageEvent:
    request_id: str
    ts: float
    tenant_id: str
    requested_model: str
    served_by: str  # "provider/model" or "cache"
    route_tier: str | None
    cache_status: str  # header value, e.g. "hit-semantic", "miss", "bypass"
    status: str  # "ok", "client_disconnect", "upstream_error", or an HTTP status code
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    counterfactual_cost_usd: float = 0.0
    overhead_ms: float = 0.0
    total_ms: float = 0.0
    attempts: int = 0
    # Idempotency key for the metering pipeline. request_id can't be used: clients may reuse
    # their own trace IDs, which would silently drop events.
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> bytes:
        return orjson.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: bytes | str) -> UsageEvent:
        return cls(**orjson.loads(raw))


class UsageSink(Protocol):
    def emit(self, event: UsageEvent) -> None: ...
    async def flush(self) -> None: ...
    async def aclose(self) -> None: ...


class NullSink:
    """Discards events (no Redis configured). Metrics are still recorded."""

    def emit(self, event: UsageEvent) -> None:
        return None

    async def flush(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class MemorySink:
    """Keeps events in a list (tests, local simulations)."""

    def __init__(self) -> None:
        self.events: list[UsageEvent] = []

    def emit(self, event: UsageEvent) -> None:
        self.events.append(event)

    async def flush(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class RedisStreamSink:
    def __init__(
        self,
        redis: Redis,
        *,
        stream: str = STREAM,
        max_buffer: int = 50_000,
        batch_size: int = 500,
        flush_interval_s: float = 0.05,
        stream_maxlen: int = 1_000_000,
    ) -> None:
        self.redis = redis
        self.stream = stream
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s
        self.stream_maxlen = stream_maxlen
        self._buf: deque[bytes] = deque(maxlen=max_buffer)
        self._task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self.dropped = 0
        self.written = 0

    def emit(self, event: UsageEvent) -> None:
        if len(self._buf) == self._buf.maxlen:
            self.dropped += 1  # deque drops the oldest on append
        self._buf.append(event.to_json())
        if self._task is None:
            self._start()
        if len(self._buf) >= self.batch_size:
            self._wake.set()

    def _start(self) -> None:
        try:
            self._task = asyncio.get_running_loop().create_task(self._run())
        except RuntimeError:
            self._task = None  # no loop yet; started on the next emit inside a loop

    async def _run(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), self.flush_interval_s)
            self._wake.clear()
            try:
                await self.flush()
            except Exception as exc:  # keep buffering; retry next tick
                log.warning("usage sink flush failed (%d buffered): %s", len(self._buf), exc)
                await asyncio.sleep(1.0)

    async def flush(self) -> None:
        while self._buf:
            batch = [self._buf.popleft() for _ in range(min(self.batch_size, len(self._buf)))]
            try:
                async with self.redis.pipeline(transaction=False) as pipe:
                    for raw in batch:
                        pipe.xadd(self.stream, {"e": raw}, maxlen=self.stream_maxlen, approximate=True)
                    await pipe.execute()
            except Exception:
                self._buf.extendleft(reversed(batch))  # put back, oldest first
                raise
            self.written += len(batch)

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        with contextlib.suppress(Exception):
            await self.flush()
