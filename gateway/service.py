"""Request pipeline for chat completions.

Stages, in order:
  1. rate limit       (Part 2)  token buckets per tenant; reject early with 429
  2. build chain      (Part 2)  requested target + configured fallbacks
     [cache lookup    (Part 3)]
     [routing         (Part 4)]
  3. resilient call   (Part 2)  breakers, retries, AIMD admission, fallback
  4. settle           (Part 2)  correct the token estimate with real usage after the stream
     [metering        (Part 5)]
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from typing import Any

from gateway.auth.tenants import ConfigStore, Tenant
from gateway.config import Settings
from gateway.errors import ModelNotFoundError
from gateway.providers.base import Target
from gateway.providers.registry import ProviderRegistry
from gateway.ratelimit.limiter import Decision, RateLimiter, RateLimitExceeded
from gateway.resilience.fallback import Attempt, ResilientCaller
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse
from gateway.streaming.sse import StreamCollector
from gateway.tokens import estimate_prompt_tokens

log = logging.getLogger(__name__)


@dataclass
class StreamResult:
    """The first chunk is fetched *before* HTTP headers are sent, so an upstream failure can
    still become a proper error status or a transparent fallback."""

    first: ChatCompletionChunk | None
    rest: AsyncIterator[ChatCompletionChunk]
    target: Target | None = None
    rate_limit: Decision | None = None
    attempts: list[Attempt] = field(default_factory=list)

    def headers(self, tenant: Tenant) -> dict[str, str]:
        h = self.rate_limit.headers(tenant) if self.rate_limit else {}
        if self.target:
            h["x-gateway-target"] = str(self.target)
        if len(self.attempts) > 1:
            h["x-gateway-attempts"] = ",".join(f"{a.target}:{a.outcome}" for a in self.attempts)
        return h


class ChatService:
    def __init__(
        self,
        settings: Settings,
        registry: ProviderRegistry,
        config_store: ConfigStore,
        limiter: RateLimiter,
        caller: ResilientCaller,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.config_store = config_store
        self.limiter = limiter
        self.caller = caller
        self._background: set[asyncio.Task[Any]] = set()

    # -- public API -----------------------------------------------------------------------------
    async def stream(self, req: ChatCompletionRequest, tenant: Tenant) -> StreamResult:
        decision, est_tokens = await self._admit(req, tenant)
        chain = self.chain_for(req)
        try:
            call = await self.caller.stream(chain, req, priority=tenant.priority)
        except BaseException:
            # Nothing was generated: give the reserved tokens back (the request slot stays used).
            self._spawn(self.limiter.reconcile(tenant, est_tokens, 0))
            raise
        rest = self._settle(call.first, call.rest, tenant, est_tokens)
        return StreamResult(call.first, rest, call.target, decision, call.attempts)

    async def complete(
        self, req: ChatCompletionRequest, tenant: Tenant
    ) -> tuple[ChatCompletionResponse, StreamResult]:
        result = await self.stream(req, tenant)
        collector = StreamCollector()
        if result.first is not None:
            collector.add(result.first)
        async for chunk in result.rest:
            collector.add(chunk)
        return collector.to_response(), result

    def chain_for(self, req: ChatCompletionRequest) -> list[Target]:
        primary = self.registry.resolve(req.model)
        chain = [primary]
        for name in self.config_store.fallbacks(str(primary)):
            try:
                target = self.registry.resolve(name)
            except ModelNotFoundError:
                continue  # fallback provider not configured in this deployment
            if target not in chain:
                chain.append(target)
        return chain

    async def aclose(self) -> None:
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)

    # -- stages ---------------------------------------------------------------------------------
    async def _admit(self, req: ChatCompletionRequest, tenant: Tenant) -> tuple[Decision, int]:
        est = estimate_prompt_tokens(req) + (
            req.output_token_limit() or self.settings.completion_tokens_estimate
        )
        decision = await self.limiter.acquire(tenant, est)
        if not decision.allowed:
            raise RateLimitExceeded(
                f"rate limit exceeded for tenant '{tenant.id}'",
                retry_after=max(decision.retry_after_s, 0.001),
                headers=decision.headers(tenant),
            )
        return decision, est

    async def _settle(
        self,
        first: ChatCompletionChunk | None,
        rest: AsyncIterator[ChatCompletionChunk],
        tenant: Tenant,
        est_tokens: int,
    ) -> AsyncIterator[ChatCompletionChunk]:
        usage = first.usage if first else None
        try:
            async for chunk in rest:
                if chunk.usage is not None:
                    usage = chunk.usage
                yield chunk
        finally:
            # If the client disconnected before usage arrived, keep the estimate charged.
            actual = usage.total_tokens if usage else est_tokens
            self._spawn(self.limiter.reconcile(tenant, est_tokens, actual))

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Fire-and-forget work that must not delay the response (but must not be lost)."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.warning("background task failed: %r", task.exception())
