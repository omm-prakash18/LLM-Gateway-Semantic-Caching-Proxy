"""End-to-end Part 2 behavior through the HTTP API."""

from __future__ import annotations

import orjson
import pytest

from gateway.providers.mock import MockAdapter
from tests.conftest import DISABLED_KEY, SMALL_KEY, TEST_KEY, parse_sse_body

CHAT = "/v1/chat/completions"


def body(model: str = "mock/echo", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hello"}], **kw}


def auth(key: str) -> dict:
    return {"authorization": f"Bearer {key}"}


NO_CACHE = {"cache-control": "no-store"}  # these tests exercise the upstream path


# ------------------------------------------------------------------------------- auth


@pytest.mark.parametrize(
    ("headers", "status", "etype"),
    [
        ({"authorization": ""}, 401, "authentication_error"),
        ({"authorization": "Bearer sk-wrong"}, 401, "authentication_error"),
        (auth(DISABLED_KEY), 403, "permission_error"),
    ],
)
async def test_auth_failures(client, headers, status, etype):
    r = await client.post(CHAT, json=body(), headers=headers)
    assert r.status_code == status
    assert r.json()["error"]["type"] == etype


async def test_x_api_key_header_is_accepted(client):
    r = await client.post(CHAT, json=body(), headers={"authorization": "", "x-api-key": TEST_KEY})
    assert r.status_code == 200


# ------------------------------------------------------------------------------- rate limits


async def test_rate_limit_429_with_headers_and_other_tenants_unaffected(client):
    small = auth(SMALL_KEY)
    assert (await client.post(CHAT, json=body(), headers=small)).status_code == 200
    ok = await client.post(CHAT, json=body(), headers=small)
    assert ok.headers["x-ratelimit-remaining-requests"] == "0"

    limited = await client.post(CHAT, json=body(), headers=small)
    assert limited.status_code == 429
    assert limited.json()["error"]["type"] == "rate_limit_error"
    assert int(limited.headers["retry-after"]) == 30  # rpm=2 -> one request per 30 s
    assert limited.headers["x-ratelimit-limit-requests"] == "2"

    # a different tenant is not affected by t_small's exhaustion
    assert (await client.post(CHAT, json=body())).status_code == 200


# ------------------------------------------------------------------------------- failover


async def test_provider_outage_fails_over_with_zero_client_errors(
    client, mock_adapter: MockAdapter, backup_adapter: MockAdapter, breaker_clock
):
    mock_adapter.fail_status = 503  # primary is down

    statuses, targets = [], []
    for _ in range(30):
        r = await client.post(CHAT, json=body("mock/primary"), headers=NO_CACHE)
        statuses.append(r.status_code)
        targets.append(r.headers.get("x-gateway-target"))

    assert set(statuses) == {200}, "clients must never see the outage"
    assert set(targets) == {"mockb/backup"}
    # breaker opened after 5 consecutive failures; after that the primary is skipped instantly
    assert mock_adapter.calls == 5
    assert backup_adapter.calls == 30

    # primary recovers; after the cool-down, probes succeed and traffic returns to it
    mock_adapter.fail_status = None
    breaker_clock.advance(6)
    targets = [
        (await client.post(CHAT, json=body("mock/primary"), headers=NO_CACHE)).headers["x-gateway-target"] for _ in range(5)
    ]
    assert targets == ["mock/primary"] * 5
    breakers = client._transport.app.state.gateway.breakers.snapshot()  # type: ignore[attr-defined]
    assert breakers["mock/primary"] == "closed"


async def test_fallback_happens_before_first_token_for_streams(client, mock_adapter: MockAdapter):
    mock_adapter.fail_status = 502
    r = await client.post(CHAT, json=body("mock/primary", stream=True))
    assert r.status_code == 200
    assert r.headers["x-gateway-target"] == "mockb/backup"
    assert "mock/primary:error_502" in r.headers["x-gateway-attempts"]
    chunks = [orjson.loads(f) for f in parse_sse_body(r.text)[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == "[mockb/backup] You said: hello"


async def test_client_errors_are_not_retried_or_failed_over(client, mock_adapter: MockAdapter, backup_adapter):
    mock_adapter.fail_status = 400
    r = await client.post(CHAT, json=body("mock/primary"), headers=NO_CACHE)
    assert r.status_code == 400
    assert backup_adapter.calls == 0
    assert mock_adapter.calls == 1


async def test_all_targets_down_returns_last_upstream_error(client, mock_adapter, backup_adapter):
    mock_adapter.fail_status = 503
    backup_adapter.fail_status = 503
    r = await client.post(CHAT, json=body("mock/primary"), headers=NO_CACHE)
    assert r.status_code == 503
    assert mock_adapter.calls + backup_adapter.calls == 3  # max_attempts


async def test_failed_request_refunds_reserved_tokens(client, app, mock_adapter, backup_adapter):
    mock_adapter.fail_status = 503
    backup_adapter.fail_status = 503
    await client.post(CHAT, json=body("mock/primary"), headers=NO_CACHE)
    await app.state.gateway.service.aclose()  # wait for background reconciliation
    tenant = app.state.gateway.authenticator.authenticate(TEST_KEY)
    decision = await app.state.gateway.limiter.acquire(tenant, 0)
    assert decision.remaining_tokens >= tenant.limits.tpm - 1
