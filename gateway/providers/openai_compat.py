"""Adapter for OpenAI and any OpenAI-compatible server (vLLM, TGI, Ollama, ...).

The upstream already speaks our wire format, so "normalization" here is mostly: rewrite the
model name, always request usage in the stream, and translate HTTP/transport errors.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import orjson
from opentelemetry.propagate import inject

from gateway.providers.base import (
    ProviderAdapter,
    provider_error_from_response,
    transport_error,
)
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest
from gateway.streaming.sse import iter_sse_events

_GATEWAY_ONLY_FIELDS = {"model", "stream", "stream_options"}


class OpenAICompatibleAdapter(ProviderAdapter):
    def __init__(
        self,
        name: str,
        client: httpx.AsyncClient,
        *,
        api_key: str | None = None,
        models: list[str] | None = None,
    ) -> None:
        self.name = name
        self.models = list(models or [])
        self._client = client
        self._headers = {"content-type": "application/json", "accept": "text/event-stream"}
        if api_key:
            self._headers["authorization"] = f"Bearer {api_key}"

    def build_payload(self, req: ChatCompletionRequest, model: str) -> dict:
        body = req.model_dump(exclude_none=True, exclude=_GATEWAY_ONLY_FIELDS)
        body["model"] = model
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        return body

    async def stream(
        self, req: ChatCompletionRequest, model: str, *, timeout: float
    ) -> AsyncIterator[ChatCompletionChunk]:
        payload = orjson.dumps(self.build_payload(req, model))
        headers = dict(self._headers)
        inject(headers)  # traceparent: providers that trace (e.g. vLLM) continue the same trace
        try:
            async with self._client.stream(
                "POST", "chat/completions", content=payload, headers=headers, timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    raise await provider_error_from_response(self.name, resp)
                async for _event, data in iter_sse_events(resp.aiter_lines()):
                    if data == "[DONE]":
                        break
                    yield ChatCompletionChunk.model_validate_json(data)
        except httpx.HTTPError as exc:
            raise transport_error(self.name, exc) from exc

    async def aclose(self) -> None:
        await self._client.aclose()
