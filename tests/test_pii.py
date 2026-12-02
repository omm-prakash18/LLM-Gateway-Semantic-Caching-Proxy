from __future__ import annotations

import pytest

from gateway.auth.tenants import Tenant
from gateway.privacy.pii import find_pii, redact_request, redact_text
from gateway.providers.mock import MockAdapter
from gateway.schemas import ChatCompletionRequest

CHAT = "/v1/chat/completions"


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("write to jane.doe@acme.com", ["EMAIL"]),
        ("call +1 415-555-0132 now", ["PHONE"]),
        ("card 4111 1111 1111 1111", ["CARD"]),
        ("SSN 123-45-6789", ["SSN"]),
        ("IBAN DE89 3704 0044 0532 0130 00", ["IBAN"]),
        ("server 10.0.0.12 is down", ["IP"]),
        ("order 1234567890123456 shipped", []),  # 16 digits but fails the card checksum
        ("meeting 2026-12-02 at 10:30 in room 4", []),
    ],
)
def test_detectors(text, kinds):
    assert [k for k, _, _ in find_pii(text)] == kinds


def test_redaction_keeps_the_rest_of_the_text():
    text, kinds = redact_text("Email jane@acme.com about card 4111-1111-1111-1111, thanks")
    assert text == "Email [EMAIL] about card [CARD], thanks"
    assert kinds == {"EMAIL": 1, "CARD": 1}


def test_redact_request_covers_every_message_and_text_part():
    req = ChatCompletionRequest(model="m/x", messages=[
        {"role": "system", "content": "Support for jane@acme.com"},
        {"role": "user", "content": [{"type": "text", "text": "my phone is +44 20 7946 0958"},
                                     {"type": "image_url", "image_url": {"url": "https://x/y.png"}}]},
    ])
    clean, kinds = redact_request(req)
    assert clean.messages[0].content == "Support for [EMAIL]"
    assert clean.messages[1].content[0]["text"] == "my phone is [PHONE]"
    assert clean.messages[1].content[1]["type"] == "image_url"
    assert req.messages[0].content == "Support for jane@acme.com"  # original untouched


def body(text):
    return {"model": "mock/echo", "messages": [{"role": "user", "content": text}]}


async def test_default_mode_answers_but_never_caches_pii(client, app, mock_adapter: MockAdapter):
    q = "My email is jane@acme.com, what is my plan?"
    for _ in range(2):
        r = await client.post(CHAT, json=body(q))
        await app.state.gateway.service.drain()
    assert r.status_code == 200
    assert r.headers["x-gateway-cache"] == "skip:pii"
    assert r.headers["x-gateway-pii"] == "not_cached:EMAIL=1"
    assert mock_adapter.calls == 2  # nothing was cached
    redis = app.state.gateway.redis
    assert not [k async for k in redis.scan_iter(match="ex:*")]


async def test_redact_mode_strips_pii_before_the_provider_sees_it(client, app, config_store, mock_adapter):
    config_store.add_tenant(Tenant("t_redact", pii_mode="redact"), "sk-redact")
    r = await client.post(CHAT, json=body("Refund card 4111 1111 1111 1111 for jane@acme.com"),
                          headers={"authorization": "Bearer sk-redact"})
    answer = r.json()["choices"][0]["message"]["content"]
    assert "4111" not in answer and "jane@" not in answer  # the mock echoes what it received
    assert "[CARD]" in answer and "[EMAIL]" in answer
    assert r.headers["x-gateway-pii"] == "redacted:CARD=1,EMAIL=1"


async def test_off_mode_does_nothing(client, config_store):
    config_store.add_tenant(Tenant("t_off_pii", pii_mode="off"), "sk-offpii")
    r = await client.post(CHAT, json=body("jane@acme.com"), headers={"authorization": "Bearer sk-offpii"})
    assert "x-gateway-pii" not in r.headers
    assert "jane@acme.com" in r.json()["choices"][0]["message"]["content"]


async def test_pii_counts_are_exported_without_values(client, app):
    await client.post(CHAT, json=body("ping 10.0.0.12 and jane@acme.com"))
    metrics = (await client.get("/metrics")).text
    assert 'pii_detections_total{action="not_cached",kind="EMAIL"} 1.0' in metrics
    assert "jane" not in metrics
