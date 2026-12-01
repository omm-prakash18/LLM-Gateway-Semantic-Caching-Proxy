"""Request pipeline for chat completions.

The HTTP layer stays thin; this service owns the order of stages. Later parts add stages here:
auth & rate limiting (Part 2), cache lookup (Part 3), routing + fallback (Part 4), and
metering (Part 5).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from gateway.config import Settings
from gateway.providers.registry import ProviderRegistry
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse


@dataclass
class StreamResult:
    """The first chunk is fetched *before* HTTP headers are sent, so an upstream failure can
    still become a proper error status (or, later, a transparent fallback)."""

    first: ChatCompletionChunk | None
    rest: AsyncIterator[ChatCompletionChunk]


class ChatService:
    def __init__(self, settings: Settings, registry: ProviderRegistry) -> None:
        self.settings = settings
        self.registry = registry

    async def complete(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        target = self.registry.resolve(req.model)
        adapter = self.registry.get(target.provider)
        return await adapter.complete(req, target.model, timeout=self.settings.upstream_timeout_s)

    async def stream(self, req: ChatCompletionRequest) -> StreamResult:
        target = self.registry.resolve(req.model)
        adapter = self.registry.get(target.provider)
        chunks = adapter.stream(req, target.model, timeout=self.settings.upstream_timeout_s)
        first = await anext(chunks, None)
        return StreamResult(first=first, rest=chunks)
