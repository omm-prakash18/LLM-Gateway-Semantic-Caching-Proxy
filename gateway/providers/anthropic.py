"""Adapter for the Anthropic Messages API (raw HTTP).

Why raw HTTP instead of the SDK: the gateway needs one connection-pool / timeout / streaming
model across every provider and must re-frame each SSE event itself, so it talks HTTP directly.

Request translation (OpenAI -> Anthropic)
- system / developer messages        -> top-level ``system``
- assistant ``tool_calls``           -> ``tool_use`` content blocks
- ``tool`` role messages             -> ``tool_result`` blocks inside a user turn
- ``tools[].function.parameters``    -> ``tools[].input_schema``
- ``stop``                           -> ``stop_sequences``
- ``temperature`` / ``top_p``        -> dropped: current Claude models reject sampling params
- forced ``tool_choice``             -> ``auto`` (forced tool choice is rejected by current models)

Stream translation (Anthropic events -> OpenAI chunks)
- message_start                       -> role chunk (+ input token count)
- content_block_start (tool_use)      -> tool_calls delta with id + name
- content_block_delta text_delta      -> delta.content
- content_block_delta input_json_delta-> tool_calls delta arguments
- thinking blocks                     -> not forwarded
- message_delta                       -> finish_reason (+ output token count)
- message_stop                        -> usage chunk
- error                               -> ProviderError
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import orjson
from opentelemetry.propagate import inject

from gateway.errors import ProviderError
from gateway.providers.base import (
    ProviderAdapter,
    new_completion_id,
    now,
    provider_error_from_response,
    transport_error,
)
from gateway.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChunkChoice,
    Delta,
    FunctionCall,
    ToolCall,
    Usage,
)
from gateway.streaming.sse import iter_sse_events
from gateway.tokens import content_text

ANTHROPIC_VERSION = "2026-10-21"

STOP_REASON_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

# Anthropic "overloaded" is 529; error event types mapped to HTTP-ish statuses for retry logic.
ERROR_TYPE_STATUS = {
    "overloaded_error": 529,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
}


def _user_content(content: str | list[dict[str, Any]] | None) -> str | list[dict[str, Any]]:
    if content is None or isinstance(content, str):
        return content or ""
    blocks: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            blocks.append({"type": "text", "text": part.get("text", "")})
        elif kind == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            if url.startswith("data:"):
                header, _, data = url.partition(",")
                media_type = header[5:].split(";")[0] or "image/png"
                blocks.append(
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
                )
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
    return blocks


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tool in tools:
        if tool.get("type") != "function":
            continue
        fn = tool.get("function", {})
        out.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


def _convert_tool_choice(choice: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if choice is None:
        return None
    if choice == "none":
        return {"type": "none"}
    return {"type": "auto"}


def to_anthropic_payload(req: ChatCompletionRequest, model: str, default_max_tokens: int) -> dict[str, Any]:
    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []

    for m in req.messages:
        if m.role in ("system", "developer"):
            system_parts.append(content_text(m.content))
        elif m.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id,
                "content": content_text(m.content),
            }
            prev = messages[-1] if messages else None
            if (
                prev
                and prev["role"] == "user"
                and isinstance(prev["content"], list)
                and all(b.get("type") == "tool_result" for b in prev["content"])
            ):
                prev["content"].append(block)  # parallel tool results go in ONE user turn
            else:
                messages.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = content_text(m.content)
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in m.tool_calls or []:
                fn = tc.function or FunctionCall()
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": fn.name,
                        "input": orjson.loads(fn.arguments or "{}"),
                    }
                )
            messages.append({"role": "assistant", "content": blocks})
        else:
            messages.append({"role": "user", "content": _user_content(m.content)})

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": req.output_token_limit() or default_max_tokens,
        "messages": messages,
        "stream": True,
    }
    if system_parts:
        payload["system"] = "\n\n".join(p for p in system_parts if p)
    if req.stop:
        payload["stop_sequences"] = [req.stop] if isinstance(req.stop, str) else req.stop
    if req.tools:
        payload["tools"] = _convert_tools(req.tools)
        tool_choice = _convert_tool_choice(req.tool_choice)
        if tool_choice:
            payload["tool_choice"] = tool_choice
    return payload


class AnthropicAdapter(ProviderAdapter):
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        models: list[str] | None = None,
        default_max_tokens: int = 16000,
        name: str = "anthropic",
    ) -> None:
        self.name = name
        self.models = list(models or [])
        self._client = client
        self._default_max_tokens = default_max_tokens
        self._headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
            "accept": "text/event-stream",
        }

    async def stream(
        self, req: ChatCompletionRequest, model: str, *, timeout: float
    ) -> AsyncIterator[ChatCompletionChunk]:
        payload = orjson.dumps(to_anthropic_payload(req, model, self._default_max_tokens))
        headers = dict(self._headers)
        inject(headers)  # traceparent: providers that trace (e.g. vLLM) continue the same trace
        try:
            async with self._client.stream(
                "POST", "messages", content=payload, headers=headers, timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    raise await provider_error_from_response(self.name, resp)
                async for chunk in self._translate(iter_sse_events(resp.aiter_lines()), model):
                    yield chunk
        except httpx.HTTPError as exc:
            raise transport_error(self.name, exc) from exc

    async def _translate(
        self, events: AsyncIterator[tuple[str | None, str]], model: str
    ) -> AsyncIterator[ChatCompletionChunk]:
        completion_id = new_completion_id()
        created = now()
        prompt_tokens = 0
        completion_tokens = 0
        tool_index_by_block: dict[int, int] = {}

        def chunk(delta: Delta | None = None, finish: str | None = None) -> ChatCompletionChunk:
            return ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=model,
                choices=[ChunkChoice(index=0, delta=delta or Delta(), finish_reason=finish)],
            )

        async for _event, data in events:
            ev = orjson.loads(data)
            kind = ev.get("type")

            if kind == "message_start":
                usage = ev.get("message", {}).get("usage", {})
                prompt_tokens = (
                    usage.get("input_tokens", 0)
                    + usage.get("cache_creation_input_tokens", 0)
                    + usage.get("cache_read_input_tokens", 0)
                )
                yield chunk(Delta(role="assistant", content=""))

            elif kind == "content_block_start":
                block = ev.get("content_block", {})
                if block.get("type") == "tool_use":
                    tool_idx = len(tool_index_by_block)
                    tool_index_by_block[ev["index"]] = tool_idx
                    yield chunk(
                        Delta(
                            tool_calls=[
                                ToolCall(
                                    index=tool_idx,
                                    id=block.get("id"),
                                    type="function",
                                    function=FunctionCall(name=block.get("name"), arguments=""),
                                )
                            ]
                        )
                    )

            elif kind == "content_block_delta":
                delta = ev.get("delta", {})
                dtype = delta.get("type")
                if dtype == "text_delta":
                    yield chunk(Delta(content=delta.get("text", "")))
                elif dtype == "input_json_delta":
                    tool_idx = tool_index_by_block.get(ev["index"], 0)
                    yield chunk(
                        Delta(
                            tool_calls=[
                                ToolCall(
                                    index=tool_idx,
                                    function=FunctionCall(arguments=delta.get("partial_json", "")),
                                )
                            ]
                        )
                    )
                # thinking_delta / signature_delta are intentionally not forwarded

            elif kind == "message_delta":
                completion_tokens = ev.get("usage", {}).get("output_tokens", completion_tokens)
                stop = ev.get("delta", {}).get("stop_reason")
                if stop:
                    yield chunk(finish=STOP_REASON_MAP.get(stop, "stop"))

            elif kind == "message_stop":
                yield ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=model,
                    choices=[],
                    usage=Usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                    ),
                )
                return

            elif kind == "error":
                err = ev.get("error", {})
                raise ProviderError(
                    self.name,
                    err.get("message", "stream error"),
                    upstream_status=ERROR_TYPE_STATUS.get(err.get("type", ""), 500),
                )
            # "ping" and unknown future event types are ignored

    async def aclose(self) -> None:
        await self._client.aclose()
