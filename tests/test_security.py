from __future__ import annotations

import httpx
import pytest

from control_plane.app import create_admin_app
from gateway.security import FailedAuthThrottle, SecurityMiddleware, client_ip

CHAT = "/v1/chat/completions"


def body(**overrides):
    payload = {"model": "mock/echo", "messages": [{"role": "user", "content": "hello"}]}
    payload.update(overrides)
    return payload


async def test_api_responses_carry_security_headers(client):
    r = await client.post(CHAT, json=body())
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["cache-control"] == "no-store"


async def test_streams_keep_their_own_cache_control(client):
    r = await client.post(CHAT, json=body(stream=True))
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache"
    assert "data: [DONE]" in r.text


async def test_oversized_body_is_rejected_before_parsing(client, app):
    limit = 1024
    guarded = SecurityMiddleware(app, max_body_bytes=limit)
    transport = httpx.ASGITransport(app=guarded)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw",
                                 headers=dict(client.headers)) as c:
        r = await c.post(CHAT, json=body(messages=[{"role": "user", "content": "x" * 5000}]))
        assert r.status_code == 413
        assert r.json()["error"]["type"] == "invalid_request_error"

        async def chunks():  # no Content-Length: the streamed byte count is enforced too
            for _ in range(10):
                yield b"x" * 500

        r = await c.post(CHAT, content=chunks(), headers={"content-type": "application/json"})
        assert r.status_code == 413

        assert (await c.post(CHAT, json=body())).status_code == 200


async def test_bad_content_length_is_400(app):
    guarded = SecurityMiddleware(app, max_body_bytes=1024)
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": CHAT, "headers": [(b"content-length", b"abc")]}
    await guarded(scope, receive, send)
    assert sent[0]["status"] == 400


def test_client_ip_ignores_spoofed_forwarded_for_entries():
    assert client_ip({"x-forwarded-for": "6.6.6.6, 10.0.0.5"}, "172.17.0.2") == "10.0.0.5"
    assert client_ip({"cf-connecting-ip": "1.2.3.4", "x-forwarded-for": "9.9.9.9"}, None) == "1.2.3.4"
    assert client_ip({}, "127.0.0.1") == "127.0.0.1"


def test_failed_auth_throttle_locks_out_then_recovers():
    now = [0.0]
    t = FailedAuthThrottle(max_failures=3, window_s=60, lockout_s=30, clock=lambda: now[0])
    for _ in range(2):
        t.failure("a")
    assert t.retry_after("a") == 0
    t.failure("a")
    assert t.retry_after("a") == 30
    assert t.retry_after("b") == 0  # other clients unaffected
    now[0] = 31
    assert t.retry_after("a") == 0
    t.failure("a")
    t.success("a")
    assert t.retry_after("a") == 0


@pytest.fixture
async def admin_client():
    # No lifespan: the database is never touched by these auth/validation checks.
    app = create_admin_app(admin_token="s3cret", pool=object(), redis=None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://admin") as c:
        yield c, app


async def test_admin_token_brute_force_is_locked_out(admin_client):
    c, app = admin_client
    app.state.auth_throttle = FailedAuthThrottle(max_failures=3, window_s=60, lockout_s=60)
    for _ in range(3):
        r = await c.get("/admin/tenants", headers={"authorization": "Bearer guess"})
        assert r.status_code == 401
    r = await c.get("/admin/tenants", headers={"authorization": "Bearer guess"})
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) > 0
    # Even the right token is not checked while locked out: guesses made now are worthless.
    r = await c.get("/admin/tenants", headers={"authorization": "Bearer s3cret"})
    assert r.status_code == 429


async def test_admin_missing_token_is_explained(admin_client):
    c, _ = admin_client
    r = await c.get("/admin/tenants")
    assert r.status_code == 401
    assert "missing admin token" in r.json()["detail"]


@pytest.mark.parametrize("tenant_id", ["*", "a*", "a[b]", "x" * 65])
async def test_admin_rejects_glob_tenant_ids(admin_client, tenant_id):
    c, _ = admin_client
    r = await c.post(f"/admin/tenants/{tenant_id}/cache/purge",
                     headers={"authorization": "Bearer s3cret"})
    assert r.status_code == 422


@pytest.mark.parametrize("hours", [0, -5, 10**9])
async def test_admin_usage_hours_are_bounded(admin_client, hours):
    c, _ = admin_client
    r = await c.get("/admin/usage", params={"hours": hours}, headers={"authorization": "Bearer s3cret"})
    assert r.status_code == 422
