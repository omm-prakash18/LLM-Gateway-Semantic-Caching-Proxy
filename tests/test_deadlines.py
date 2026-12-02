"""x-request-timeout: the client's budget caps every wait inside the gateway."""

from __future__ import annotations

import time

import pytest

from gateway.providers.mock import MockAdapter
from tests.conftest import parse_sse_body

CHAT = "/v1/chat/completions"
NO_CACHE = {"cache-control": "no-store"}


def body(model="mock/echo", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "one two three four five"}], **kw}


async def timed(client, payload, timeout_s, **headers):
    t0 = time.perf_counter()
    r = await client.post(CHAT, json=payload, headers={**NO_CACHE, "x-request-timeout": str(timeout_s), **headers})
    return r, time.perf_counter() - t0


async def test_slow_provider_gets_a_fast_504_and_breaker_stays_closed(client, app, mock_adapter: MockAdapter):
    mock_adapter.ttft_ms = 2000
    r, elapsed = await timed(client, body(), 0.15)
    assert r.status_code == 504
    assert r.json()["error"]["type"] == "timeout"
    assert elapsed < 0.6  # the gateway stopped waiting instead of sitting out the 2 s provider
    assert app.state.gateway.breakers.snapshot().get("mock/echo", "closed") == "closed"


async def test_generous_deadline_does_not_interfere(client, mock_adapter: MockAdapter):
    mock_adapter.ttft_ms = 20
    r, _ = await timed(client, body(), 5)
    assert r.status_code == 200


async def test_stream_past_the_deadline_is_cut_off_with_an_error_event(client, mock_adapter: MockAdapter):
    mock_adapter.token_delay_ms = 60  # ~6 words -> ~0.4 s of streaming
    r, elapsed = await timed(client, body(stream=True), 0.2)
    assert r.status_code == 200  # headers were already sent when the deadline passed
    frames = parse_sse_body(r.text)
    assert '"type":"timeout"' in frames[-1] and "[DONE]" not in frames
    assert elapsed < 0.5


async def test_non_streaming_past_the_deadline_returns_504(client, mock_adapter: MockAdapter):
    mock_adapter.token_delay_ms = 60
    r, _ = await timed(client, body(), 0.2)
    assert r.status_code == 504


async def test_slow_primary_uses_up_the_budget_instead_of_a_late_fallback(
    client, mock_adapter: MockAdapter, backup_adapter: MockAdapter
):
    mock_adapter.ttft_ms = 2000
    r, elapsed = await timed(client, body(model="mock/primary"), 0.2)
    assert r.status_code == 504 and elapsed < 0.6
    assert "mock/primary:deadline" in r.headers["x-gateway-attempts"]
    assert backup_adapter.calls == 0


async def test_fast_failure_still_falls_back_within_the_deadline(client, mock_adapter, backup_adapter):
    mock_adapter.fail_status = 503
    r, _ = await timed(client, body(model="mock/primary"), 2)
    assert r.status_code == 200 and r.headers["x-gateway-target"] == "mockb/backup"


@pytest.mark.parametrize("value", ["abc", "0", "-1", "99999"])
async def test_invalid_timeout_header_is_rejected(client, value):
    r = await client.post(CHAT, json=body(), headers={"x-request-timeout": value})
    assert r.status_code == 400
