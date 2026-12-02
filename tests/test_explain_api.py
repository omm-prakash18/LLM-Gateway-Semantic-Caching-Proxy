"""POST /v1/explain: cache + routing decisions without calling a provider."""

from __future__ import annotations

from tests.conftest import SMALL_KEY

EXPLAIN = "/v1/explain"
CHAT = "/v1/chat/completions"
SIMPLE = "What is the capital of France?"
COMPLEX = (
    "Design a distributed rate limiter that handles 1M requests per second across regions. "
    "Explain the data model, failure modes and the trade-offs, then compare it with a "
    "token bucket in Redis and recommend one."
)


def body(text: str, model: str = "auto", **kw) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": text}], **kw}


async def test_explain_routes_without_calling_a_provider(client, mock_adapter, backup_adapter):
    r = await client.post(EXPLAIN, json=body(SIMPLE))
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "gateway.explanation"
    assert data["cache"]["status"] == "miss"
    assert data["cache"]["threshold"] == 0.94
    assert data["route"]["tier"] == "small"
    assert 0 <= data["route"]["score"] < 0.35
    assert data["chain"][0] == "mock/small-8b"  # vllm isn't configured, so it is skipped
    assert data["headers"]["x-gateway-target"] == "mock/small-8b"
    assert data["headers"]["x-gateway-route"].startswith("tier=small;score=")
    # what the panel draws: thresholds and the targets each tier really has here
    assert data["routing"]["small_threshold"] == 0.35
    assert data["routing"]["tiers"] == {
        "small": ["mock/small-8b"], "medium": ["mockb/medium"], "frontier": ["mockb/frontier"],
    }
    assert mock_adapter.calls == 0 and backup_adapter.calls == 0
    assert r.headers["cache-control"] == "no-store"
    assert "x-ratelimit-remaining-requests" in r.headers


async def test_explain_matches_the_real_routing_decision(client):
    explained = (await client.post(EXPLAIN, json=body(COMPLEX))).json()
    real = await client.post(CHAT, json=body(COMPLEX))
    assert explained["route"]["tier"] == "frontier"
    assert explained["headers"]["x-gateway-route"] == real.headers["x-gateway-route"]
    assert explained["headers"]["x-gateway-target"] == real.headers["x-gateway-target"]


async def test_explain_shows_a_cache_hit_after_a_real_answer(app, client):
    assert (await client.post(CHAT, json=body(SIMPLE))).status_code == 200
    await app.state.gateway.service.drain()  # let the background cache write finish

    data = (await client.post(EXPLAIN, json=body(SIMPLE))).json()
    assert data["cache"]["status"] == "hit"
    assert data["cache"]["layer"] == "exact"
    assert data["route"] is None and data["chain"] == []
    assert data["headers"]["x-gateway-cache"] == "hit-exact"
    assert "x-gateway-target" not in data["headers"]


async def test_explain_never_writes_to_the_cache(app, client):
    for _ in range(2):
        await client.post(EXPLAIN, json=body(SIMPLE))
        await app.state.gateway.service.drain()
    data = (await client.post(EXPLAIN, json=body(SIMPLE))).json()
    assert data["cache"]["status"] == "miss"


async def test_explain_with_explicit_model_returns_the_fallback_chain(client):
    data = (await client.post(EXPLAIN, json=body(SIMPLE, model="mock/primary"))).json()
    assert data["route"] is None
    assert data["chain"] == ["mock/primary", "mockb/backup"]


async def test_explain_respects_cache_bypass(client):
    r = await client.post(EXPLAIN, json=body(SIMPLE), headers={"x-gateway-cache": "off"})
    assert r.json()["cache"]["status"] == "bypass"


async def test_explain_needs_a_key(client):
    r = await client.post(EXPLAIN, json=body(SIMPLE), headers={"authorization": ""})
    assert r.status_code == 401


async def test_explain_counts_against_requests_per_minute(client):
    small = {"authorization": f"Bearer {SMALL_KEY}"}  # rpm=2
    codes = [(await client.post(EXPLAIN, json=body(SIMPLE), headers=small)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


async def test_explain_gives_back_the_reserved_tokens(app, client):
    first = await client.post(EXPLAIN, json=body(SIMPLE))
    await app.state.gateway.service.drain()
    second = await client.post(EXPLAIN, json=body(SIMPLE))
    tokens = lambda r: int(r.headers["x-ratelimit-remaining-tokens"])  # noqa: E731
    assert tokens(second) >= tokens(first)  # the first call's estimate was refunded
