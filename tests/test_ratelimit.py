from __future__ import annotations

import asyncio

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.auth.tenants import RateLimitPolicy, Tenant
from gateway.ratelimit.limiter import Decision, FailoverRateLimiter, LocalRateLimiter, RedisRateLimiter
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
        self.down = True
        self.inner = LocalRateLimiter()

    async def acquire(self, tenant, est_tokens, requests=1):
        self.calls += 1
        if self.down:
            raise RedisConnectionError("redis is down")
        decision = await self.inner.acquire(tenant, est_tokens)
        return Decision(decision.allowed, decision.retry_after_s, decision.remaining_requests,
                        decision.remaining_tokens, "redis")

    async def reconcile(self, tenant, est_tokens, actual_tokens):
        raise RedisConnectionError("redis is down")

    async def ping(self):
        if self.down:
            raise RedisConnectionError("redis is down")
        return True


async def test_failover_uses_local_buckets_when_redis_is_down(clock):
    broken = BrokenRedisLimiter()
    limiter = FailoverRateLimiter(broken, LocalRateLimiter(clock=clock), probe_interval_s=0.01)

    first = await limiter.acquire(TENANT, 1)
    assert first.allowed and first.source == "local"  # a failed call still gets an answer
    for _ in range(4):
        await limiter.acquire(TENANT, 1)
    assert broken.calls == 3 and limiter.degraded  # degraded after 3 consecutive failures
    await asyncio.sleep(0.05)
    await limiter.acquire(TENANT, 1)
    assert broken.calls == 3  # still down: user requests never probe a dead Redis

    broken.down = False  # Redis comes back; the background PING notices
    await asyncio.sleep(0.05)
    assert not limiter.degraded
    assert (await limiter.acquire(TENANT, 1)).source == "redis"
    await limiter.aclose()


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


# ------------------------------------------------------------------------------ per-pod leases

from gateway.ratelimit.limiter import LeasingRateLimiter  # noqa: E402

HOT = Tenant("hot", limits=RateLimitPolicy(rpm=12_000, tpm=12_000_000))  # 200 req/s


async def test_hot_tenant_uses_one_redis_call_per_lease(clock):
    leasing = LeasingRateLimiter(RedisRateLimiter(fakeredis.FakeAsyncRedis(), clock=clock), min_rpm=6_000)
    decisions = [await leasing.acquire(HOT, 100) for _ in range(500)]
    assert all(d.allowed for d in decisions)
    # lease = 5% of 12,000 = 600 requests: 500 requests fit in a single Redis call
    assert leasing.redis_calls == 1
    assert {d.source for d in decisions} == {"redis", "lease"}


async def test_small_tenants_stay_exact(clock):
    leasing = LeasingRateLimiter(RedisRateLimiter(fakeredis.FakeAsyncRedis(), clock=clock), min_rpm=6_000)
    results = [(await leasing.acquire(TENANT, 10)).allowed for _ in range(4)]
    assert results == [True, True, True, False]
    assert leasing.redis_calls == 4


async def test_leases_never_let_two_pods_exceed_the_global_limit(clock):
    server = fakeredis.FakeServer()
    tenant = Tenant("hot2", limits=RateLimitPolicy(rpm=6_000, tpm=100_000_000))  # capacity 6,000
    pods = [LeasingRateLimiter(RedisRateLimiter(fakeredis.FakeAsyncRedis(server=server), clock=clock),
                               min_rpm=1_000) for _ in range(2)]
    allowed = 0
    for i in range(8_000):  # clock is frozen: no refill, so at most 6,000 can ever be allowed
        allowed += (await pods[i % 2].acquire(tenant, 1)).allowed
    assert 6_000 - 2 * 300 <= allowed <= 6_000  # at most one lease (5%) per pod left stranded


async def test_unused_lease_capacity_is_returned(clock):
    mono = FakeClock(0)
    redis_limiter = RedisRateLimiter(fakeredis.FakeAsyncRedis(), clock=clock)
    leasing = LeasingRateLimiter(redis_limiter, min_rpm=6_000, lease_ttl_s=1.0, clock=mono)
    await leasing.acquire(HOT, 100)  # takes a 600-request lease, uses 1
    mono.advance(2)  # lease expired with 599 unused
    await leasing.acquire(HOT, 100)  # refresh: gives the 599 back, takes a new lease
    exact = await redis_limiter.acquire(HOT, 0)
    # 12,000 - 1 (first lease, 599 of 600 returned) - 600 (current lease) - 1 (this check) = 11,398
    assert exact.remaining_requests == 11_398
