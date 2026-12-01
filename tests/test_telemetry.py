from __future__ import annotations

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.schemas import Usage
from gateway.telemetry.pricing import Price, PriceBook
from gateway.telemetry.usage import MemorySink, RedisStreamSink, UsageEvent
from tests.conftest import SMALL_KEY

CHAT = "/v1/chat/completions"
OPUS = Price(4.0, 20.0)


@pytest.fixture
def sink(app) -> MemorySink:
    memory = MemorySink()
    app.state.gateway.telemetry.sink = memory
    app.state.gateway.telemetry.prices = PriceBook(
        {"mock/*": OPUS, "mockb/*": OPUS, "mock/small-8b": Price(0.05, 0.10), "anthropic/claude-opus-5-5": OPUS},
        baseline="anthropic/claude-opus-5-5",
    )
    return memory


def body(text="What is the capital of France?", model="mock/echo", **kw):
    return {"model": model, "messages": [{"role": "user", "content": text}], **kw}


async def post(client, app, payload, **kw):
    r = await client.post(CHAT, json=payload, **kw)
    await app.state.gateway.service.drain()
    return r


def test_pricebook_exact_wildcard_and_unknown():
    book = PriceBook({"a/x": Price(1, 2), "b/*": Price(3, 4)}, baseline="a/x")
    u = Usage(prompt_tokens=1_000_000, completion_tokens=500_000)
    assert book.cost("a/x", u) == pytest.approx(2.0)
    assert book.cost("b/anything", u) == pytest.approx(5.0)
    assert book.cost("c/unknown", u) == 0.0
    assert book.baseline_cost(u) == pytest.approx(2.0)


async def test_miss_then_hit_cost_accounting(client, app, sink):
    first = await post(client, app, body())
    second = await post(client, app, body())
    assert second.headers["x-gateway-cache"] == "hit-exact"
    miss, hit = sink.events

    assert miss.status == "ok" and miss.served_by == "mock/echo" and miss.cache_status == "miss"
    assert miss.prompt_tokens > 0 and miss.cost_usd > 0
    assert miss.cost_usd == pytest.approx(miss.counterfactual_cost_usd)  # same price as baseline
    assert miss.request_id == first.headers["x-request-id"]
    assert 0 <= miss.overhead_ms < miss.total_ms

    assert hit.served_by == "cache" and hit.cost_usd == 0.0
    # counterfactual of a hit = what the ORIGINAL answer would cost on the baseline model
    assert hit.counterfactual_cost_usd == pytest.approx(miss.counterfactual_cost_usd)


async def test_routed_request_is_cheaper_than_counterfactual(client, app, sink):
    await post(client, app, body(model="auto"), headers={"cache-control": "no-store"})
    (event,) = sink.events
    assert event.served_by == "mock/small-8b" and event.route_tier == "small"
    assert event.cost_usd < event.counterfactual_cost_usd / 20


async def test_rejections_and_upstream_errors_are_recorded(client, app, sink, mock_adapter):
    small = {"authorization": f"Bearer {SMALL_KEY}"}
    for _ in range(3):
        await post(client, app, body(text="unique-1"), headers=small)
    assert [e.status for e in sink.events][-1] == "429"

    mock_adapter.fail_status = 400
    await post(client, app, body(text="unique-2"))
    assert sink.events[-1].status == "400" and sink.events[-1].served_by == "none"


async def test_request_id_is_echoed(client, app, sink):
    r = await post(client, app, body(), headers={"x-request-id": "trace-abc_123"})
    assert r.headers["x-request-id"] == "trace-abc_123"
    assert sink.events[-1].request_id == "trace-abc_123"
    bad = await post(client, app, body(), headers={"x-request-id": "bad id with spaces"})
    assert bad.headers["x-request-id"] != "bad id with spaces"


async def test_metrics_endpoint(client, app, sink):
    await post(client, app, body())
    await post(client, app, body())
    text = (await client.get("/metrics")).text
    assert 'gateway_requests_total{cache_status="miss",route_tier="none",served_by="mock/echo",status="ok",tenant="t_test"} 1.0' in text
    assert 'cache_status="hit-exact"' in text
    assert "gateway_overhead_seconds_bucket" in text
    assert 'cost_usd_total{path="counterfactual",tenant="t_test"}' in text


async def test_breaker_state_is_exported(client, app, sink, mock_adapter):
    mock_adapter.fail_status = 503
    for i in range(6):
        await post(client, app, body(text=f"q{i}", model="mock/primary"))
    text = (await client.get("/metrics")).text
    assert 'circuit_breaker_state{target="mock/primary"} 2.0' in text


def event(i: int) -> UsageEvent:
    return UsageEvent(f"r{i}", 0.0, "t", "m", "p/m", None, "miss", "ok")


async def test_redis_stream_sink_batches_into_the_stream():
    redis = fakeredis.FakeAsyncRedis()
    sink = RedisStreamSink(redis, stream="test-usage")
    for i in range(3):
        sink.emit(event(i))
    await sink.flush()
    entries = await redis.xrange("test-usage")
    assert [UsageEvent.from_json(e[1][b"e"]).request_id for e in entries] == ["r0", "r1", "r2"]
    await sink.aclose()


class DownRedis:
    def pipeline(self, transaction=False):
        raise RedisConnectionError("down")


async def test_redis_stream_sink_buffers_when_redis_is_down_and_bounds_memory():
    sink = RedisStreamSink(DownRedis(), max_buffer=5)  # type: ignore[arg-type]
    for i in range(8):
        sink.emit(event(i))
    with pytest.raises(RedisConnectionError):
        await sink.flush()
    assert len(sink._buf) == 5 and sink.dropped == 3  # oldest dropped, newest kept
    await sink.aclose()
