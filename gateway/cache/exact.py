"""Exact-match cache: in-process L1 LRU in front of a shared Redis L2.

L1 answers repeat queries without even a Redis round trip (~microseconds). Its short TTL bounds
how stale a pod can be after a purge, since L1 lives in each pod separately.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)


class ExactCache:
    def __init__(
        self,
        redis: Redis | None,
        *,
        l1_size: int = 10_000,
        l1_ttl_s: float = 60.0,
        prefix: str = "ex:",
        degraded_for_s: float = 5.0,
        failures_to_degrade: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.redis = redis
        self.l1_size = l1_size
        self.l1_ttl_s = l1_ttl_s
        self.prefix = prefix
        self.degraded_for_s = degraded_for_s
        self.failures_to_degrade = failures_to_degrade
        self._failures = 0
        self.clock = clock
        self._l1: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        # L2 fallback when there is no Redis, or while Redis is unreachable.
        self._mem_l2: dict[str, tuple[float, bytes]] = {}
        self._degraded_until = 0.0

    def _redis(self) -> Redis | None:
        if self.redis is None or self.clock() < self._degraded_until:
            return None
        return self.redis

    def _degrade(self, exc: Exception) -> None:
        """Count a failure; only consecutive failures switch the cache to process memory."""
        self._failures += 1
        if self._failures < self.failures_to_degrade:
            return
        if self.clock() >= self._degraded_until:
            log.warning("exact cache: Redis unavailable (%s); using process memory", exc)
        self._degraded_until = self.clock() + self.degraded_for_s

    def _l1_get(self, key: str) -> bytes | None:
        hit = self._l1.get(key)
        if hit is None:
            return None
        if hit[0] <= self.clock():
            del self._l1[key]
            return None
        self._l1.move_to_end(key)
        return hit[1]

    def _l1_put(self, key: str, value: bytes) -> None:
        self._l1[key] = (self.clock() + self.l1_ttl_s, value)
        self._l1.move_to_end(key)
        while len(self._l1) > self.l1_size:
            self._l1.popitem(last=False)

    async def get(self, tenant: str, key: str) -> tuple[bytes, str] | None:
        """Return (payload, layer) where layer is "l1" or "l2"."""
        full = f"{self.prefix}{tenant}:{key}"
        if (value := self._l1_get(full)) is not None:
            return value, "l1"
        value = None
        redis = self._redis()
        served_by_redis = False
        if redis is not None:
            try:
                value = await redis.get(full)
                served_by_redis = True
                self._failures = 0
            except (RedisError, OSError) as exc:
                self._degrade(exc)
        if not served_by_redis:
            entry = self._mem_l2.get(full)
            value = entry[1] if entry and entry[0] > self.clock() else None
        if value is None:
            return None
        self._l1_put(full, value)
        return value, "l2"

    async def set(self, tenant: str, key: str, value: bytes, ttl_s: int) -> None:
        full = f"{self.prefix}{tenant}:{key}"
        self._l1_put(full, value)
        redis = self._redis()
        if redis is not None:
            try:
                await redis.set(full, value, ex=ttl_s)
                self._failures = 0
                return
            except (RedisError, OSError) as exc:
                self._degrade(exc)
        self._mem_l2[full] = (self.clock() + ttl_s, value)

    def purge_local(self, tenant: str) -> None:
        """Drop this pod's copies (L1 and in-memory L2) for a tenant."""
        prefix = f"{self.prefix}{tenant}:"
        for store in (self._l1, self._mem_l2):
            for k in [k for k in store if k.startswith(prefix)]:
                del store[k]

    async def purge(self, tenant: str) -> int:
        prefix = f"{self.prefix}{tenant}:"
        for k in [k for k in self._l1 if k.startswith(prefix)]:
            del self._l1[k]
        count = 0
        if self.redis is not None:
            async for key in self.redis.scan_iter(match=prefix + "*", count=1000):
                count += await self.redis.delete(key)
        else:
            for k in [k for k in self._mem_l2 if k.startswith(prefix)]:
                del self._mem_l2[k]
                count += 1
        return count
