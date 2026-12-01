"""Request pipeline for chat completions.

Stages, in order:
  1. rate limit       (Part 2)  token buckets per tenant; reject early with 429
  2. cache lookup     (Part 3)  exact, then semantic; a hit is replayed and costs no tokens
  3. route / chain    (Part 4)  model="auto": complexity score -> tier -> chain (reuses the cache
                                embedding); explicit model: requested target + fallbacks (Part 2)
  4. resilient call   (Part 2)  breakers, retries, AIMD admission, fallback
  5. settle           (Part 2/3) correct the token estimate with real usage; store in cache
     [metering        (Part 5)]
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from typing import Any

from gateway.auth.tenants import ConfigStore, Tenant
from gateway.cache.replay import aiter_chunks, response_to_chunks
from gateway.cache.semantic_cache import CacheLookup, SemanticCache
from gateway.config import Settings
from gateway.errors import InvalidRequestError, ModelNotFoundError
from gateway.providers.base import Target
from gateway.providers.registry import ProviderRegistry
from gateway.ratelimit.limiter import Decision, RateLimiter, RateLimitExceeded
from gateway.resilience.fallback import Attempt, ResilientCaller
from gateway.router.router import RouteDecision, SemanticRouter, is_routed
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
    cache: CacheLookup | None = None
    route: RouteDecision | None = None

    def headers(self, tenant: Tenant) -> dict[str, str]:
        h = self.rate_limit.headers(tenant) if self.rate_limit else {}
        if self.target:
            h["x-gateway-target"] = str(self.target)
        if self.route is not None:
            h["x-gateway-route"] = self.route.header()
        if len(self.attempts) > 1:
            h["x-gateway-attempts"] = ",".join(f"{a.target}:{a.outcome}" for a in self.attempts)
        if self.cache is not None:
            h["x-gateway-cache"] = self.cache.header()
            if self.cache.similarity is not None:
                h["x-gateway-cache-similarity"] = f"{self.cache.similarity:.4f}"
            h["x-gateway-cache-lookup-ms"] = f"{self.cache.elapsed_ms:.2f}"
        return h


class ChatService:
    def __init__(
        self,
        settings: Settings,
        registry: ProviderRegistry,
        config_store: ConfigStore,
        limiter: RateLimiter,
        caller: ResilientCaller,
        cache: SemanticCache | None = None,
        router: SemanticRouter | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.config_store = config_store
        self.limiter = limiter
        self.caller = caller
        self.cache = cache
        self.router = router
        self._background: set[asyncio.Task[Any]] = set()

    # -- public API -----------------------------------------------------------------------------
    async def stream(
        self, req: ChatCompletionRequest, tenant: Tenant, *, bypass_cache: bool = False
    ) -> StreamResult:
        decision, est_tokens = await self._admit(req, tenant)

        lookup = None
        if self.cache is not None:
            lookup = await self.cache.lookup(tenant, req, bypass=bypass_cache)
            if lookup.hit and lookup.response is not None:
                self._spawn(self.limiter.reconcile(tenant, est_tokens, 0))  # served for free
                self._spawn(self.cache.promote(tenant, lookup))
                chunks = response_to_chunks(lookup.response)
                return StreamResult(chunks[0], aiter_chunks(chunks[1:]), None, decision, [], lookup)

        route = None
        try:
            if is_routed(req.model):
                if self.router is None:
                    raise InvalidRequestError("model routing ('auto') is disabled on this gateway")
                route = await self.router.route(tenant, req, lookup.embedding if lookup else None)
                chain = route.chain
            else:
                chain = self.chain_for(req)
            call = await self.caller.stream(chain, req, priority=tenant.priority)
        except BaseException:
            # Nothing was generated: give the reserved tokens back (the request slot stays used).
            self._spawn(self.limiter.reconcile(tenant, est_tokens, 0))
            raise
        rest = self._settle(call.first, call.rest, tenant, est_tokens, lookup)
        return StreamResult(call.first, rest, call.target, decision, call.attempts, lookup, route)

    async def complete(
        self, req: ChatCompletionRequest, tenant: Tenant, *, bypass_cache: bool = False
    ) -> tuple[ChatCompletionResponse, StreamResult]:
        result = await self.stream(req, tenant, bypass_cache=bypass_cache)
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

    async def drain(self) -> None:
        """Wait for background work (token reconciliation, cache writes) to finish."""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    async def aclose(self) -> None:
        await self.drain()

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
        lookup: CacheLookup | None,
    ) -> AsyncIterator[ChatCompletionChunk]:
        collector = StreamCollector()
        if first is not None:
            collector.add(first)
        completed = False
        try:
            async for chunk in rest:
                collector.add(chunk)
                yield chunk
            completed = True
        finally:
            # If the client disconnected before usage arrived, keep the estimate charged.
            usage = collector.usage
            actual = usage.total_tokens if usage else est_tokens
            self._spawn(self.limiter.reconcile(tenant, est_tokens, actual))
            # Only complete answers are cached (not ones cut short by a disconnect or error).
            if completed and self.cache is not None and lookup is not None and lookup.status == "miss":
                self._spawn(self.cache.store(tenant, lookup, collector.to_response()))

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Fire-and-forget work that must not delay the response (but must not be lost)."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.warning("background task failed: %r", task.exception())
