from __future__ import annotations

import asyncio

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.auth.tenants import RateLimitPolicy, Tenant
from gateway.ratelimit.limiter import FailoverRateLimiter, LocalRateLimiter, RedisRateLimiter
from tests.conftest import FakeClock

TENANT = Tenant("t1", limits=RateLimitPolicy(rpm=3, tpm=3000))


@pytest.fixture
def clock():
    return FakeClock(start=1_700_000_000.0)


@pytest.fixture(params=["redis", "local"])
def limiter(request, clock):
    if request.param == "redis":
        return RedisRateLimiter(fakeredis.FakeAsyncRedis(), clock=clock)
    return LocalRateLimiter(clock=clock)


async def test_bucket_allows_capacity_then_rejects_with_retry_after(limiter, clock):
    results = [await limiter.acquire(TENANT, 10) for _ in range(4)]
    assert [d.allowed for d in results] == [True, True, True, False]
    # 3 requests/min refill = one request every 20 s
    assert results[-1].retry_after_s == pytest.approx(20, abs=0.01)
    assert results[2].remaining_requests == 0


async def test_bucket_refills_over_time(limiter, clock):
    for _ in range(3):
        await limiter.acquire(TENANT, 10)
    assert not (await limiter.acquire(TENANT, 10)).allowed
    clock.advance(20)
    assert (await limiter.acquire(TENANT, 10)).allowed


async def test_token_rejection_does_not_consume_a_request_slot(limiter):
    big = await limiter.acquire(TENANT, 2900)
    assert big.allowed
    too_big = await limiter.acquire(TENANT, 500)  # only ~100 tokens left
    assert not too_big.allowed
    assert too_big.remaining_requests == 2  # request bucket untouched by the rejection


async def test_reconcile_refunds_over_estimate(limiter):
    await limiter.acquire(TENANT, 2900)
    assert not (await limiter.acquire(TENANT, 500)).allowed
    await limiter.reconcile(TENANT, est_tokens=2900, actual_tokens=100)
    assert (await limiter.acquire(TENANT, 500)).allowed


async def test_tenants_are_isolated(limiter):
    other = Tenant("t2", limits=TENANT.limits)
    for _ in range(3):
        await limiter.acquire(TENANT, 1)
    assert not (await limiter.acquire(TENANT, 1)).allowed
    assert (await limiter.acquire(other, 1)).allowed


async def test_two_pods_sharing_redis_never_exceed_the_limit(clock):
    """Two gateway pods (two limiter instances) racing against one Redis."""
    server = fakeredis.FakeServer()
    pod_a = RedisRateLimiter(fakeredis.FakeAsyncRedis(server=server), clock=clock)
    pod_b = RedisRateLimiter(fakeredis.FakeAsyncRedis(server=server), clock=clock)
    tenant = Tenant("shared", limits=RateLimitPolicy(rpm=10, tpm=1_000_000))

    decisions = await asyncio.gather(
        *(pod.acquire(tenant, 1) for _ in range(25) for pod in (pod_a, pod_b))
    )
    assert sum(d.allowed for d in decisions) == 10


async def test_local_limiter_splits_quota_across_pods(clock):
    local = LocalRateLimiter(divisor=3, clock=clock)
    tenant = Tenant("t", limits=RateLimitPolicy(rpm=9, tpm=1_000_000))
    allowed = [(await local.acquire(tenant, 1)).allowed for _ in range(5)]
    assert allowed == [True, True, True, False, False]


class BrokenRedisLimiter(RedisRateLimiter):
    def __init__(self):
        self.calls = 0

    async def acquire(self, tenant, est_tokens):
        self.calls += 1
        raise RedisConnectionError("redis is down")

    async def reconcile(self, tenant, est_tokens, actual_tokens):
        raise RedisConnectionError("redis is down")


async def test_failover_uses_local_buckets_when_redis_is_down(clock):
    broken = BrokenRedisLimiter()
    mono = FakeClock(0)
    limiter = FailoverRateLimiter(broken, LocalRateLimiter(clock=clock), degraded_for_s=5, clock=mono)

    first = await limiter.acquire(TENANT, 1)
    assert first.allowed and first.source == "local"  # a failed call still gets an answer
    for _ in range(4):
        await limiter.acquire(TENANT, 1)
    assert broken.calls == 3  # degraded after 3 consecutive failures; Redis then skipped
    mono.advance(6)
    await limiter.acquire(TENANT, 1)
    assert broken.calls == 4  # after the degraded window, Redis is tried again


class FlakyRedisLimiter(RedisRateLimiter):
    """Fails once, then works: a single slow reply under load."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    async def acquire(self, tenant, est_tokens):
        self.calls += 1
        if self.calls == 1:
            raise RedisConnectionError("Timeout reading from redis")
        return await self.inner.acquire(tenant, est_tokens)


async def test_single_transient_failure_does_not_switch_to_local_limits(clock):
    flaky = FlakyRedisLimiter(RedisRateLimiter(fakeredis.FakeAsyncRedis(), clock=clock))
    limiter = FailoverRateLimiter(flaky, LocalRateLimiter(clock=clock))
    await limiter.acquire(TENANT, 1)
    second = await limiter.acquire(TENANT, 1)
    assert not limiter.degraded and second.source == "redis"
