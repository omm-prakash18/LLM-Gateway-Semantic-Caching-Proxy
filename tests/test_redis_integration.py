"""Integration tests against a real Redis Stack (Lua + RediSearch). Skipped when none is reachable.

Start one with:  docker compose -f deploy/docker-compose.yml up -d redis
"""

from __future__ import annotations

import os
import uuid

import numpy as np
import pytest
from redis.asyncio import Redis

from gateway.cache.vector_store import RedisVectorStore

URL = os.getenv("REDIS_STACK_URL", "redis://127.0.0.1:6379/0")


@pytest.fixture
async def redis():
    client = Redis.from_url(URL, socket_connect_timeout=0.3)
    try:
        modules = await client.module_list()
    except Exception:
        await client.aclose()
        pytest.skip(f"no Redis at {URL}")
    if not any(m[b"name"] in (b"search", b"ft") for m in modules):
        await client.aclose()
        pytest.skip("Redis has no search module (need Redis Stack)")
    yield client
    await client.aclose()


def unit(*xs: float, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


async def test_hnsw_search_is_scoped_by_tenant_and_namespace(redis):
    index = f"idx:test:{uuid.uuid4().hex[:8]}"
    prefix = f"sctest:{uuid.uuid4().hex[:8]}:"
    store = RedisVectorStore(redis, dim=8, index=index, prefix=prefix)
    await store.ensure_index()
    await store.ensure_index()  # idempotent
    try:
        await store.add("t-1", "ns1", unit(1, 0), b'{"a":1}', ttl_s=60)
        await store.add("t-1", "ns1", unit(0, 1), b'{"b":2}', ttl_s=60)
        await store.add("t-2", "ns1", unit(1, 0.01), b'{"other":3}', ttl_s=60)

        hit = await store.search("t-1", "ns1", unit(1, 0.1))
        assert hit is not None and hit.payload == b'{"a":1}'
        assert hit.score == pytest.approx(float(unit(1, 0) @ unit(1, 0.1)), abs=1e-4)
        assert await store.search("t-1", "ns-other", unit(1, 0)) is None
        assert (await store.search("t-2", "ns1", unit(1, 0))).payload == b'{"other":3}'
        assert await store.purge("t-1") == 2
        assert await store.search("t-1", "ns1", unit(1, 0)) is None
    finally:
        await redis.ft(index).dropindex(delete_documents=True)


async def test_rate_limit_scripts_on_real_redis(redis):
    import asyncio

    from gateway.auth.tenants import RateLimitPolicy, Tenant
    from gateway.ratelimit.limiter import RedisRateLimiter

    tenant = Tenant(f"it-{uuid.uuid4().hex[:8]}", limits=RateLimitPolicy(rpm=10, tpm=10_000))
    pod_a = RedisRateLimiter(redis, prefix="rltest")
    pod_b = RedisRateLimiter(Redis.from_url(URL), prefix="rltest")
    try:
        decisions = await asyncio.gather(
            *(pod.acquire(tenant, 100) for _ in range(15) for pod in (pod_a, pod_b))
        )
        assert sum(d.allowed for d in decisions) == 10
        denied = next(d for d in decisions if not d.allowed)
        assert 0 < denied.retry_after_s <= 6.01  # 10 rpm -> one every 6 s
        await pod_a.reconcile(tenant, est_tokens=100, actual_tokens=40)
    finally:
        await redis.delete(*[k async for k in redis.scan_iter(match="rltest:*")])
        await pod_b.redis.aclose()
