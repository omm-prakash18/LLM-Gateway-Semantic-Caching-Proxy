from __future__ import annotations

from collections import Counter

import httpx
import orjson
import pytest
import respx

from gateway.errors import ProviderError
from gateway.providers.openai_compat import OpenAICompatibleAdapter
from gateway.providers.vllm_pool import VLLMPoolAdapter
from gateway.schemas import ChatCompletionRequest

URLS = [f"http://vllm-{i}:8000/v1" for i in range(3)]


def sse_ok(name: str) -> httpx.Response:
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": name,
             "choices": [{"index": 0, "delta": {"content": name}, "finish_reason": "stop"}]}
    return httpx.Response(200, content=b"data: " + orjson.dumps(chunk) + b"\n\ndata: [DONE]\n\n")


def pool() -> VLLMPoolAdapter:
    adapters = [OpenAICompatibleAdapter("vllm", httpx.AsyncClient(base_url=u + "/")) for u in URLS]
    return VLLMPoolAdapter(adapters, URLS, min_slack_tokens=100)


def req(system: str, user: str = "hi") -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="vllm/m", messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]
    )


@pytest.fixture
def replicas():
    with respx.mock(assert_all_called=False) as mock:
        routes = [mock.post(f"{u}/chat/completions").mock(return_value=sse_ok(f"r{i}")) for i, u in enumerate(URLS)]
        yield routes


async def served_by(p: VLLMPoolAdapter, r: ChatCompletionRequest) -> str:
    return (await p.complete(r, "m", timeout=5)).choices[0].message.content


async def test_same_prefix_sticks_to_one_replica(replicas):
    p = pool()
    homes = {await served_by(p, req("You are a support bot for ACME.", f"question {i}")) for i in range(10)}
    assert len(homes) == 1  # different questions, same system prompt -> same replica (prefix cache reuse)


async def test_different_prefixes_spread_across_replicas(replicas):
    p = pool()
    homes = Counter([await served_by(p, req(f"system prompt for app {i}")) for i in range(60)])
    assert len(homes) == 3 and min(homes.values()) >= 8


async def test_busy_home_replica_spills_to_another(replicas):
    p = pool()
    r = req("You are a support bot for ACME.")
    home = p.pick(r)
    home.outstanding_tokens = 50_000  # its GPU queue is far deeper than the others'
    assert p.pick(r) is not home


async def test_failed_replica_is_skipped_and_request_retried(replicas):
    p = pool()
    r = req("You are a support bot for ACME.")
    home = p.pick(r)
    replicas[URLS.index(home.url)].mock(return_value=httpx.Response(503))
    answer = await served_by(p, r)
    assert answer != f"r{URLS.index(home.url)}"
    assert not home.healthy(__import__("time").monotonic())  # cooled down, not retried next time
    assert p.pick(r) is not home


async def test_all_replicas_down_raises_retryable_error(replicas):
    p = pool()
    for route in replicas:
        route.mock(return_value=httpx.Response(503))
    with pytest.raises(ProviderError) as info:
        await served_by(p, req("x"))
    assert info.value.retryable


async def test_outstanding_tokens_return_to_zero(replicas):
    p = pool()
    await served_by(p, req("abc"))
    assert all(r.outstanding_tokens == 0 for r in p.replicas)


@respx.mock
async def test_queue_depth_is_read_from_vllm_metrics():
    p = pool()
    for i, u in enumerate(URLS):
        respx.get(u.removesuffix("/v1") + "/metrics").mock(return_value=httpx.Response(
            200, text=f'vllm:num_requests_waiting{{model_name="m"}} {i * 4}.0\n'))
    async with httpx.AsyncClient() as client:
        await p.poll_once(client)
    assert [r.queued for r in p.replicas] == [0.0, 4.0, 8.0]
