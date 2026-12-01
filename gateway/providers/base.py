"""Provider adapter contract.

Every adapter *streams* from its upstream, even for non-streaming client requests. That keeps one
code path per provider, always yields token usage, and lets the gateway start forwarding bytes
before the full answer exists. ``complete()`` is just "collect the stream".
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from gateway.errors import ProviderError
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse
from gateway.streaming.sse import collect


@dataclass(frozen=True, slots=True)
class Target:
    """A concrete (provider, model) pair the gateway can send a request to."""

    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class ProviderAdapter(ABC):
    name: str
    models: list[str]

    @abstractmethod
    def stream(
        self, req: ChatCompletionRequest, model: str, *, timeout: float
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Yield normalized OpenAI-format chunks. Raise ``ProviderError`` on upstream failure."""

    async def complete(
        self, req: ChatCompletionRequest, model: str, *, timeout: float
    ) -> ChatCompletionResponse:
        return await collect(self.stream(req, model, timeout=timeout))

    async def aclose(self) -> None:  # pragma: no cover - overridden by HTTP adapters
        return None


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def now() -> int:
    return int(time.time())


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # HTTP-date form; rare for LLM APIs, ignore


async def provider_error_from_response(provider: str, resp: httpx.Response) -> ProviderError:
    await resp.aread()
    message = resp.text[:500] or resp.reason_phrase
    return ProviderError(
        provider,
        message,
        upstream_status=resp.status_code,
        retry_after=parse_retry_after(resp.headers.get("retry-after")),
    )


def build_http_client(
    base_url: str, *, timeout: float, connect_timeout: float, max_connections: int
) -> httpx.AsyncClient:
    """One pooled client per provider: HTTP/2 where the upstream supports it, keep-alive, and
    a connection cap that matches what we're willing to send that provider concurrently."""
    return httpx.AsyncClient(
        base_url=base_url,
        http2=base_url.startswith("https://"),
        timeout=httpx.Timeout(timeout, connect=connect_timeout),
        limits=httpx.Limits(
            max_connections=max_connections, max_keepalive_connections=max_connections // 2
        ),
    )


def transport_error(provider: str, exc: httpx.HTTPError) -> ProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError(provider, f"timeout: {exc.__class__.__name__}", upstream_status=504)
    return ProviderError(provider, f"connection error: {exc.__class__.__name__}", upstream_status=502)
