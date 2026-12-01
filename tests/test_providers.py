from __future__ import annotations

import httpx
import orjson
import pytest
import respx

from gateway.errors import ProviderError
from gateway.providers.anthropic import ANTHROPIC_VERSION, AnthropicAdapter, to_anthropic_payload
from gateway.providers.openai_compat import OpenAICompatibleAdapter
from gateway.schemas import ChatCompletionRequest
from gateway.streaming.sse import collect


def sse(*events: tuple[str | None, dict | str]) -> bytes:
    out = []
    for name, data in events:
        if name:
            out.append(f"event: {name}")
        out.append("data: " + (data if isinstance(data, str) else orjson.dumps(data).decode()))
        out.append("")
    return ("\n".join(out) + "\n").encode()


def req(**kw) -> ChatCompletionRequest:
    base = {"model": "x/y", "messages": [{"role": "user", "content": "hi"}]}
    base.update(kw)
    return ChatCompletionRequest.model_validate(base)


# ---------------------------------------------------------------- OpenAI-compatible


@respx.mock
async def test_openai_adapter_rewrites_model_and_requests_usage():
    route = respx.post("https://api.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            content=sse(
                (None, {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-x",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]}),
                (None, {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-x",
                        "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]}),
                (None, {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-x",
                        "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}),
                (None, "[DONE]"),
            ),
            headers={"content-type": "text/event-stream"},
        )
    )
    adapter = OpenAICompatibleAdapter("openai", httpx.AsyncClient(base_url="https://api.test/v1/"), api_key="k")
    resp = await adapter.complete(req(model="openai/gpt-x", temperature=0.2), "gpt-x", timeout=5)

    sent = orjson.loads(route.calls[0].request.content)
    assert sent["model"] == "gpt-x"
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert sent["temperature"] == 0.2
    assert route.calls[0].request.headers["authorization"] == "Bearer k"
    assert resp.choices[0].message.content == "Hello"
    assert resp.usage.total_tokens == 5


@respx.mock
async def test_openai_adapter_maps_429_with_retry_after():
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=httpx.Response(429, text="slow down", headers={"retry-after": "7"})
    )
    adapter = OpenAICompatibleAdapter("openai", httpx.AsyncClient(base_url="https://api.test/v1/"))
    with pytest.raises(ProviderError) as info:
        await adapter.complete(req(), "gpt-x", timeout=5)
    assert info.value.status_code == 429
    assert info.value.retry_after == 7
    assert info.value.retryable


@respx.mock
async def test_upstream_auth_failure_becomes_502():
    respx.post("https://api.test/v1/chat/completions").mock(return_value=httpx.Response(401))
    adapter = OpenAICompatibleAdapter("openai", httpx.AsyncClient(base_url="https://api.test/v1/"))
    with pytest.raises(ProviderError) as info:
        await adapter.complete(req(), "gpt-x", timeout=5)
    assert info.value.status_code == 502
    assert not info.value.retryable


@respx.mock
async def test_connect_error_is_retryable_502():
    respx.post("https://api.test/v1/chat/completions").mock(side_effect=httpx.ConnectError("boom"))
    adapter = OpenAICompatibleAdapter("openai", httpx.AsyncClient(base_url="https://api.test/v1/"))
    with pytest.raises(ProviderError) as info:
        await adapter.complete(req(), "gpt-x", timeout=5)
    assert info.value.upstream_status == 502 and info.value.retryable


# ---------------------------------------------------------------- Anthropic


def test_anthropic_payload_translation():
    r = req(
        messages=[
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "weather in Paris and Rome?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}},
                {"id": "t2", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Rome"}'}},
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "t2", "content": "rain"},
        ],
        temperature=0.7,
        top_p=0.9,
        stop="END",
        tools=[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
        tool_choice="required",
    )
    p = to_anthropic_payload(r, "claude-sonnet-5-5", default_max_tokens=1000)
    assert p["system"] == "be brief"
    assert p["max_tokens"] == 1000
    assert "temperature" not in p and "top_p" not in p
    assert p["stop_sequences"] == ["END"]
    assert p["tools"] == [{"name": "weather", "description": "", "input_schema": {"type": "object"}}]
    assert p["tool_choice"] == {"type": "auto"}
    assert [m["role"] for m in p["messages"]] == ["user", "assistant", "user"]
    assert p["messages"][1]["content"][0] == {
        "type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris"}
    }
    # both tool results grouped into a single user turn
    assert [b["tool_use_id"] for b in p["messages"][2]["content"]] == ["t1", "t2"]


@respx.mock
async def test_anthropic_stream_is_normalized_to_openai_chunks():
    route = respx.post("https://api.anthropic.test/v1/messages").mock(
        return_value=httpx.Response(
            200,
            content=sse(
                ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": 5}}}),
                ("ping", {"type": "ping"}),
                ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
                ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Checking"}}),
                ("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'}}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}}),
                ("message_stop", {"type": "message_stop"}),
            ),
        )
    )
    adapter = AnthropicAdapter(httpx.AsyncClient(base_url="https://api.anthropic.test/v1/"), api_key="ak")
    chunks = [c async for c in adapter.stream(req(), "claude-sonnet-5-5", timeout=5)]

    headers = route.calls[0].request.headers
    assert headers["x-api-key"] == "ak"
    assert headers["anthropic-version"] == ANTHROPIC_VERSION

    assert chunks[0].choices[0].delta.role == "assistant"
    assert all("hmm" not in (c.choices[0].delta.content or "") for c in chunks if c.choices)

    async def replay():
        for c in chunks:
            yield c

    resp = await collect(replay())
    msg = resp.choices[0].message
    assert msg.content == "Checking"
    assert msg.tool_calls[0].id == "toolu_1"
    assert msg.tool_calls[0].function.name == "weather"
    assert orjson.loads(msg.tool_calls[0].function.arguments) == {"city": "Paris"}
    assert resp.choices[0].finish_reason == "tool_calls"
    assert resp.usage.prompt_tokens == 15 and resp.usage.completion_tokens == 20


@respx.mock
async def test_anthropic_overloaded_error_event_is_retryable():
    respx.post("https://api.anthropic.test/v1/messages").mock(
        return_value=httpx.Response(
            200,
            content=sse(
                ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 1}}}),
                ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
            ),
        )
    )
    adapter = AnthropicAdapter(httpx.AsyncClient(base_url="https://api.anthropic.test/v1/"), api_key="ak")
    with pytest.raises(ProviderError) as info:
        await adapter.complete(req(), "claude-sonnet-5-5", timeout=5)
    assert info.value.upstream_status == 529
    assert info.value.status_code == 503
    assert info.value.retryable
