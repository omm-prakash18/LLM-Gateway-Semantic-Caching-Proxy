from __future__ import annotations

import httpx
import orjson
from openai import AsyncOpenAI

from gateway.providers.mock import MockAdapter
from tests.conftest import TEST_KEY, parse_sse_body

CHAT = "/v1/chat/completions"


def body(**overrides):
    payload = {"model": "mock/echo", "messages": [{"role": "user", "content": "hello world"}]}
    payload.update(overrides)
    return payload


async def test_non_streaming_completion(client):
    r = await client.post(CHAT, json=body())
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"] == "[mock/echo] You said: hello world"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["completion_tokens"] > 0


async def test_streaming_completion_ends_with_done(client):
    r = await client.post(CHAT, json=body(stream=True))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    frames = parse_sse_body(r.text)
    assert frames[-1] == "[DONE]"
    chunks = [orjson.loads(f) for f in frames[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == "[mock/echo] You said: hello world"
    # usage chunk is only forwarded when the client asks for it
    assert not any("usage" in c for c in chunks)


async def test_streaming_usage_chunk_when_requested(client):
    r = await client.post(CHAT, json=body(stream=True, stream_options={"include_usage": True}))
    chunks = [orjson.loads(f) for f in parse_sse_body(r.text)[:-1]]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] > 0


async def test_unknown_provider_is_404(client):
    r = await client.post(CHAT, json=body(model="nope/model"))
    assert r.status_code == 404
    assert r.json()["error"]["type"] == "invalid_request_error"


async def test_validation_error_is_400_openai_style(client):
    r = await client.post(CHAT, json={"model": "mock/echo", "messages": []})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


async def test_upstream_failure_before_first_token_returns_error_status(client, mock_adapter: MockAdapter):
    mock_adapter.fail_status = 429
    mock_adapter.retry_after = 3
    r = await client.post(CHAT, json=body(stream=True))
    assert r.status_code == 429
    assert r.headers["retry-after"] == "3"
    assert r.json()["error"]["code"] == "upstream_429"


async def test_models_and_health(client):
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    assert (await client.get("/readyz")).status_code == 200
    ids = sorted(m["id"] for m in (await client.get("/v1/models")).json()["data"])
    assert ids == ["auto", "auto:frontier", "auto:medium", "auto:small", "mock/echo", "mockb/backup"]


async def test_official_openai_sdk_works_against_gateway(app):
    """Drop-in compatibility: only base_url (and the gateway key) change."""
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway/v1")
    sdk = AsyncOpenAI(api_key=TEST_KEY, base_url="http://gateway/v1", http_client=http)

    resp = await sdk.chat.completions.create(
        model="mock/echo", messages=[{"role": "user", "content": "hi"}]
    )
    assert resp.choices[0].message.content == "[mock/echo] You said: hi"

    stream = await sdk.chat.completions.create(
        model="mock/echo", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    parts = [c.choices[0].delta.content or "" async for c in stream if c.choices]
    assert "".join(parts) == "[mock/echo] You said: hi"
    await http.aclose()
