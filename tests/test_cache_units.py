from __future__ import annotations

import asyncio

import numpy as np
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.auth.tenants import Tenant
from gateway.cache.embeddings import BatchingEmbedder, HashingEmbedder, MicroBatcher
from gateway.cache.exact import ExactCache
from gateway.cache.keys import CachePolicy, build_key, not_cacheable_reason
from gateway.cache.vector_store import InMemoryVectorStore, escape_tag
from gateway.schemas import ChatCompletionRequest
from tests.conftest import FakeClock

T = Tenant("t1")


def req(*messages, **kw) -> ChatCompletionRequest:
    msgs = [{"role": r, "content": c} for r, c in messages] or [{"role": "user", "content": "hi"}]
    return ChatCompletionRequest.model_validate({"model": "m/x", "messages": msgs, **kw})


# ----------------------------------------------------------------------------- keys & policy


def test_whitespace_differences_share_an_exact_key():
    a = build_key(req(("user", "What is  the capital\nof France? ")))
    b = build_key(req(("user", "What is the capital of France?")))
    assert a.exact == b.exact and a.query == "What is the capital of France?"


@pytest.mark.parametrize(
    "other",
    [
        req(("system", "be terse"), ("user", "q")),
        req(("user", "earlier"), ("assistant", "answer"), ("user", "q")),
        req(("user", "q"), model="m/other"),
        req(("user", "q"), tools=[{"type": "function", "function": {"name": "f"}}]),
        req(("user", "q"), temperature=0.3),
    ],
)
def test_context_changes_change_the_namespace(other):
    assert build_key(other).namespace != build_key(req(("user", "q"))).namespace


@pytest.mark.parametrize(
    ("request_", "tenant", "reason"),
    [
        (req(("user", "q"), temperature=0.9), T, "temperature"),
        (req(("user", "q"), n=2), T, "n_gt_1"),
        (req(("user", "q"), ("assistant", "a")), T, "last_message_not_user"),
        (req(("user", "   ")), T, "no_text"),
        (req(("user", "q")), Tenant("t2", cache_enabled=False), "tenant_disabled"),
        (req(("user", "q"), temperature=0.2), T, None),
        (req(("user", "q")), T, None),
    ],
)
def test_cacheability(request_, tenant, reason):
    assert not_cacheable_reason(request_, tenant, CachePolicy()) == reason


# ----------------------------------------------------------------------------- embeddings


async def test_hashing_embedder_is_normalized_deterministic_and_lexical():
    emb = HashingEmbedder(384)
    v = await emb.embed(["What is the capital of France?", "what is the capital of france", "Write a poem about rain"])
    assert v.shape == (3, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.allclose(v[0], (await emb.embed(["What is the capital of France?"]))[0])
    assert v[0] @ v[1] > 0.9 > v[0] @ v[2]


async def test_microbatcher_coalesces_concurrent_calls():
    calls: list[int] = []

    async def fn(items):
        calls.append(len(items))
        return [i * 2 for i in items]

    batcher = MicroBatcher(fn, max_batch=10)
    results = await asyncio.gather(*(batcher.submit(i) for i in range(25)))
    assert results == [i * 2 for i in range(25)]
    assert calls == [10, 10, 5]  # 25 requests -> 3 backend calls


async def test_microbatcher_propagates_errors_to_every_caller():
    async def fn(items):
        raise RuntimeError("model crashed")

    batcher = MicroBatcher(fn, max_batch=8)
    results = await asyncio.gather(*(batcher.submit(i) for i in range(3)), return_exceptions=True)
    assert all(isinstance(r, RuntimeError) for r in results)


async def test_batching_embedder_single_text_api():
    emb = BatchingEmbedder(HashingEmbedder(64))
    vecs = await asyncio.gather(*(emb.embed_one(t) for t in ["a b", "c d", "a b"]))
    assert np.allclose(vecs[0], vecs[2]) and emb.batcher.batches_run == 1


# ----------------------------------------------------------------------------- vector store


def unit(*xs: float) -> np.ndarray:
    v = np.zeros(4, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


async def test_memory_store_returns_best_match_within_partition_only():
    store = InMemoryVectorStore()
    await store.add("t1", "ns", unit(1, 0), b"A", ttl_s=60)
    await store.add("t1", "ns", unit(0, 1), b"B", ttl_s=60)
    await store.add("t2", "ns", unit(1, 0.01), b"OTHER-TENANT", ttl_s=60)

    hit = await store.search("t1", "ns", unit(1, 0.1))
    assert hit.payload == b"A" and hit.score > 0.99
    assert await store.search("t1", "other-ns", unit(1, 0)) is None
    assert (await store.search("t2", "ns", unit(1, 0))).payload == b"OTHER-TENANT"


async def test_memory_store_ttl_and_eviction():
    clock = FakeClock()
    store = InMemoryVectorStore(max_per_partition=2, clock=clock)
    await store.add("t", "ns", unit(1, 0), b"old", ttl_s=10)
    await store.add("t", "ns", unit(0, 1), b"mid", ttl_s=100)
    await store.add("t", "ns", unit(0, 0, 1), b"new", ttl_s=100)  # evicts "old"
    assert (await store.search("t", "ns", unit(1, 0))).payload != b"old"
    clock.advance(200)
    assert await store.search("t", "ns", unit(0, 1)) is None
    assert await store.purge("t") == 0


def test_tag_escaping():
    assert escape_tag("t-1.a") == "t\\-1\\.a"


# ----------------------------------------------------------------------------- exact cache


class DownRedis:
    def __init__(self):
        self.calls = 0

    async def get(self, key):
        self.calls += 1
        raise RedisConnectionError("down")

    async def set(self, *a, **kw):
        self.calls += 1
        raise RedisConnectionError("down")

    async def ping(self):
        raise RedisConnectionError("down")


async def test_exact_cache_survives_redis_outage():
    redis = DownRedis()
    clock = FakeClock()
    cache = ExactCache(redis, l1_size=1, failures_to_degrade=1, clock=clock)  # tiny L1 -> L2 used
    await cache.set("t", "k1", b"v1", ttl_s=60)
    await cache.set("t", "k2", b"v2", ttl_s=60)  # evicts k1 from L1
    assert await cache.get("t", "k1") == (b"v1", "l2")  # served from the in-memory L2 fallback
    assert redis.calls == 1  # degraded: Redis is not retried on every call


# ----------------------------------------------------------------------------- deadlines


async def test_slow_search_times_out_without_being_cancelled():
    """Cancelling a Redis command mid-flight forces a reconnect; the deadline must not cancel."""
    from gateway.cache.semantic_cache import within_deadline

    finished = asyncio.Event()

    async def slow_search():
        await asyncio.sleep(0.05)
        finished.set()
        return "late result"

    with pytest.raises(TimeoutError):
        await within_deadline(slow_search(), 0.001)
    await asyncio.wait_for(finished.wait(), 1)  # the command ran to completion in the background


async def test_fast_search_returns_its_result():
    from gateway.cache.semantic_cache import within_deadline

    async def fast():
        return 42

    assert await within_deadline(fast(), 1) == 42
