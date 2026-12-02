"""Per-tenant token-bucket rate limiting.

Three implementations behind one interface:
- ``RedisRateLimiter``    shared, exact limits across all gateway pods (the normal path)
- ``LocalRateLimiter``    same algorithm in process memory; each pod enforces limit / pod_count
- ``FailoverRateLimiter`` uses Redis, and falls back to local buckets when Redis is unreachable,
                          instead of either failing every request (fail-closed) or removing all
                          limits (fail-open).
"""

from __future__ import annotations

import asyncio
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

    async def acquire(self, tenant: Tenant, est_tokens: int, requests: int = 1) -> Decision:
        r_rate, r_cap, t_rate, t_cap = _rates(tenant)
        now_ms = int(self.clock() * 1000)
        allowed, wait_ms, rem_r, rem_t = await self._take(
            keys=self._keys(tenant),
            args=[now_ms, r_rate, r_cap, t_rate, t_cap, max(0, est_tokens), requests],
        )
        return Decision(bool(allowed), int(wait_ms) / 1000, int(rem_r), int(rem_t), "redis")

    async def give_back(self, tenant: Tenant, requests: int, tokens: int) -> None:
        """Return unused lease capacity to the shared buckets."""
        r_rate, r_cap, t_rate, t_cap = _rates(tenant)
        now_ms = int(self.clock() * 1000)
        rpm_key, tpm_key = self._keys(tenant)
        if requests > 0:
            await self._adjust(keys=[rpm_key], args=[now_ms, r_rate, r_cap, requests])
        if tokens > 0:
            await self._adjust(keys=[tpm_key], args=[now_ms, t_rate, t_cap, tokens])

    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None:
        delta = est_tokens - actual_tokens
        if delta == 0:
            return
        _, _, t_rate, t_cap = _rates(tenant)
        await self._adjust(
            keys=[self._keys(tenant)[1]], args=[int(self.clock() * 1000), t_rate, t_cap, delta]
        )


class Lease:
    __slots__ = ("requests", "tokens", "expires", "remaining_requests", "remaining_tokens")

    def __init__(self, requests: int, tokens: int, expires: float, decision: Decision) -> None:
        self.requests = requests
        self.tokens = tokens
        self.expires = expires
        self.remaining_requests = decision.remaining_requests
        self.remaining_tokens = decision.remaining_tokens


class LeasingRateLimiter:
    """Per-pod leases for high-traffic tenants: one Redis call per lease instead of per request.

    For tenants at or above ``min_rpm``, a pod takes ``lease_fraction`` of the tenant's capacity
    (requests and tokens) from the shared Redis buckets in one atomic call and serves requests from
    it locally until it runs out or ``lease_ttl_s`` passes. Unused capacity is handed back. The
    global limit still holds exactly, because leases are taken OUT of the shared bucket; the cost
    is that capacity parked in one pod's lease is briefly unavailable to other pods.

    Smaller tenants keep an exact Redis check per request, where precision matters most.
    """

    def __init__(
        self,
        inner: RedisRateLimiter,
        *,
        min_rpm: int = 6_000,
        lease_fraction: float = 0.05,
        lease_ttl_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.inner = inner
        self.min_rpm = min_rpm
        self.lease_fraction = lease_fraction
        self.lease_ttl_s = lease_ttl_s
        self.clock = clock
        self._leases: dict[str, Lease] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self.redis_calls = 0

    async def acquire(self, tenant: Tenant, est_tokens: int) -> Decision:
        if tenant.limits.rpm < self.min_rpm:
            self.redis_calls += 1
            return await self.inner.acquire(tenant, est_tokens)
        if (decision := self._take_local(tenant.id, est_tokens)) is not None:
            return decision
        lock = self._locks.setdefault(tenant.id, asyncio.Lock())
        async with lock:  # one refresh per tenant at a time; others wait and reuse it
            if (decision := self._take_local(tenant.id, est_tokens)) is not None:
                return decision
            await self._release(tenant)
            lim = tenant.limits
            lease_requests = max(2, int(lim.request_capacity * self.lease_fraction))
            lease_tokens = max(est_tokens, int(lim.token_capacity * self.lease_fraction))
            self.redis_calls += 1
            decision = await self.inner.acquire(tenant, lease_tokens, requests=lease_requests)
            if not decision.allowed:
                # Near the limit a whole lease doesn't fit: fall back to an exact single check.
                self.redis_calls += 1
                return await self.inner.acquire(tenant, est_tokens)
            self._leases[tenant.id] = Lease(
                lease_requests - 1, lease_tokens - est_tokens, self.clock() + self.lease_ttl_s, decision
            )
            return decision

    def _take_local(self, tenant_id: str, est_tokens: int) -> Decision | None:
        lease = self._leases.get(tenant_id)
        if lease is None or lease.expires <= self.clock() or lease.requests < 1 or lease.tokens < est_tokens:
            return None
        lease.requests -= 1
        lease.tokens -= est_tokens
        return Decision(True, 0.0, lease.remaining_requests + lease.requests,
                        lease.remaining_tokens + lease.tokens, "lease")

    async def _release(self, tenant: Tenant) -> None:
        lease = self._leases.pop(tenant.id, None)
        if lease is not None and (lease.requests > 0 or lease.tokens > 0):
            self.redis_calls += 1
            await self.inner.give_back(tenant, lease.requests, lease.tokens)

    async def reconcile(self, tenant: Tenant, est_tokens: int, actual_tokens: int) -> None:
        await self.inner.reconcile(tenant, est_tokens, actual_tokens)

    async def release_all(self, tenants: dict[str, Tenant]) -> None:
        for tenant_id in list(self._leases):
            if tenant_id in tenants:
                await self._release(tenants[tenant_id])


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
