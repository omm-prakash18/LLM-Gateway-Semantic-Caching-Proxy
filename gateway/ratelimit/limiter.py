"""Per-tenant token-bucket rate limiting.

Three implementations behind one interface:
- ``RedisRateLimiter``    shared, exact limits across all gateway pods (the normal path)
- ``LocalRateLimiter``    same algorithm in process memory; each pod enforces limit / pod_count
- ``FailoverRateLimiter`` uses Redis, and falls back to local buckets when Redis is unreachable,
                          instead of either failing every request (fail-closed) or removing all
                          limits (fail-open).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.auth.tenants import Tenant
from gateway.errors import GatewayError
from gateway.ratelimit import scripts

log = logging.getLogger(__name__)


class RateLimitExceeded(GatewayError):
    status_code = 429
    error_type = "rate_limit_error"


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    retry_after_s: float
    remaining_requests: int
    remaining_tokens: int
    source: str = "redis"  # "redis" | "local"

    def headers(self, tenant: Tenant) -> dict[str, str]:
        """OpenAI-style rate-limit headers so existing client SDK back-off logic just works."""
        return {
            "x-ratelimit-limit-requests": str(tenant.limits.rpm),
            "x-ratelimit-limit-tokens": str(tenant.limits.tpm),
            "x-ratelimit-remaining-requests": str(max(0, self.remaining_requests)),
            "x-ratelimit-remaining-tokens": str(max(0, self.remaining_tokens)),
        }


class RateLimiter(Protocol):
    async def acquire(self, tenant: Tenant, est_tokens: int) -> Decision: ...
    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None: ...


def _rates(tenant: Tenant, divisor: int = 1) -> tuple[float, float, float, float]:
    lim = tenant.limits
    return (
        lim.rpm / divisor / 60_000,  # request tokens per ms
        max(1.0, lim.request_capacity / divisor),
        lim.tpm / divisor / 60_000,
        max(1.0, lim.token_capacity / divisor),
    )


class RedisRateLimiter:
    def __init__(
        self, redis: Redis, *, prefix: str = "rl", clock: Callable[[], float] = time.time
    ) -> None:
        self.redis = redis
        self.prefix = prefix
        self.clock = clock
        self._take = redis.register_script(scripts.TAKE)
        self._adjust = redis.register_script(scripts.ADJUST)

    def _keys(self, tenant: Tenant) -> tuple[str, str]:
        tag = "{" + tenant.id + "}"
        return f"{self.prefix}:{tag}:rpm", f"{self.prefix}:{tag}:tpm"

    async def acquire(self, tenant: Tenant, est_tokens: int) -> Decision:
        r_rate, r_cap, t_rate, t_cap = _rates(tenant)
        now_ms = int(self.clock() * 1000)
        allowed, wait_ms, rem_r, rem_t = await self._take(
            keys=self._keys(tenant), args=[now_ms, r_rate, r_cap, t_rate, t_cap, max(0, est_tokens)]
        )
        return Decision(bool(allowed), int(wait_ms) / 1000, int(rem_r), int(rem_t), "redis")

    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None:
        delta = est_tokens - actual_tokens
        if delta == 0:
            return
        _, _, t_rate, t_cap = _rates(tenant)
        await self._adjust(
            keys=[self._keys(tenant)[1]], args=[int(self.clock() * 1000), t_rate, t_cap, delta]
        )


class _Bucket:
    __slots__ = ("tokens", "ts")

    def __init__(self, tokens: float, ts: float) -> None:
        self.tokens = tokens
        self.ts = ts

    def refill(self, now_ms: float, rate: float, cap: float) -> None:
        if now_ms > self.ts:
            self.tokens = min(cap, self.tokens + (now_ms - self.ts) * rate)
        self.ts = now_ms


class LocalRateLimiter:
    """In-process token buckets. ``divisor`` = number of gateway pods sharing the quota."""

    def __init__(self, *, divisor: int = 1, clock: Callable[[], float] = time.time) -> None:
        self.divisor = max(1, divisor)
        self.clock = clock
        self._buckets: dict[tuple[str, str], _Bucket] = {}

    def _bucket(self, tenant_id: str, kind: str, cap: float, now_ms: float) -> _Bucket:
        b = self._buckets.get((tenant_id, kind))
        if b is None:
            b = self._buckets[(tenant_id, kind)] = _Bucket(cap, now_ms)
        return b

    async def acquire(self, tenant: Tenant, est_tokens: int) -> Decision:
        r_rate, r_cap, t_rate, t_cap = _rates(tenant, self.divisor)
        now_ms = self.clock() * 1000
        rb = self._bucket(tenant.id, "rpm", r_cap, now_ms)
        tb = self._bucket(tenant.id, "tpm", t_cap, now_ms)
        rb.refill(now_ms, r_rate, r_cap)
        tb.refill(now_ms, t_rate, t_cap)
        cost = min(max(0, est_tokens), t_cap)
        wait = 0.0
        if rb.tokens < 1:
            wait = max(wait, (1 - rb.tokens) / r_rate)
        if tb.tokens < cost:
            wait = max(wait, (cost - tb.tokens) / t_rate)
        allowed = wait == 0
        if allowed:
            rb.tokens -= 1
            tb.tokens -= cost
        return Decision(allowed, math.ceil(wait) / 1000, int(rb.tokens), int(tb.tokens), "local")

    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None:
        _, _, t_rate, t_cap = _rates(tenant, self.divisor)
        b = self._buckets.get((tenant.id, "tpm"))
        if b is None:
            return
        b.refill(self.clock() * 1000, t_rate, t_cap)
        b.tokens = max(-t_cap, min(t_cap, b.tokens + (est_tokens - actual_tokens)))


class FailoverRateLimiter:
    """Redis first. A failed Redis call falls back to local buckets for that request; after
    ``failures_to_degrade`` consecutive failures the limiter stays on local buckets for
    ``degraded_for_s`` seconds (so a dead Redis doesn't add a timeout to every request).

    Requiring several consecutive failures matters: under heavy load a single slow reply is
    common, and treating it as an outage would switch every tenant to per-pod limits for
    seconds at a time, which breaks the shared-limit guarantee exactly when it matters.
    """

    def __init__(
        self,
        primary: RedisRateLimiter,
        fallback: LocalRateLimiter,
        *,
        degraded_for_s: float = 5.0,
        failures_to_degrade: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.degraded_for_s = degraded_for_s
        self.failures_to_degrade = failures_to_degrade
        self.clock = clock
        self._degraded_until = 0.0
        self._failures = 0

    @property
    def degraded(self) -> bool:
        return self.clock() < self._degraded_until

    def _trip(self, exc: Exception) -> None:
        self._failures += 1
        if self._failures < self.failures_to_degrade:
            return
        if not self.degraded:
            log.warning("rate limiter: Redis unavailable (%s); using local buckets", exc)
        self._degraded_until = self.clock() + self.degraded_for_s

    async def acquire(self, tenant: Tenant, est_tokens: int) -> Decision:
        if not self.degraded:
            try:
                decision = await self.primary.acquire(tenant, est_tokens)
                self._failures = 0
                return decision
            except (RedisError, OSError) as exc:
                self._trip(exc)
        return await self.fallback.acquire(tenant, est_tokens)

    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None:
        if not self.degraded:
            try:
                await self.primary.reconcile(tenant, est_tokens, actual_tokens)
                self._failures = 0
                return
            except (RedisError, OSError) as exc:
                self._trip(exc)
        await self.fallback.reconcile(tenant, est_tokens, actual_tokens)
