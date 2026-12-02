"""Request pipeline for chat completions.

Stages, in order:
  1. rate limit       (Part 2)  token buckets per tenant; reject early with 429
  2. cache lookup     (Part 3)  exact, then semantic; a hit is replayed and costs no tokens
  3. route / chain    (Part 4)  model="auto": complexity score -> tier -> chain (reuses the cache
                                embedding); explicit model: requested target + fallbacks (Part 2)
  4. resilient call   (Part 2)  breakers, retries, AIMD admission, fallback
  5. settle           (Part 2/3/5) correct the token estimate with real usage, store the answer
                                in the cache, record metrics + one usage event (cost and
                                counterfactual cost)
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from gateway.auth.tenants import ConfigStore, Tenant
from gateway.cache.replay import aiter_chunks, response_to_chunks
from gateway.cache.semantic_cache import CacheLookup, SemanticCache
from gateway.cache.shadow import ShadowEvaluator
from gateway.config import Settings
from gateway.errors import GatewayError, InvalidRequestError, ModelNotFoundError
from gateway.privacy.pii import redact_request, scan_request
from gateway.providers.base import Target
from gateway.providers.registry import ProviderRegistry
from gateway.ratelimit.limiter import Decision, RateLimiter, RateLimitExceeded
from gateway.resilience.fallback import Attempt, ResilientCaller
from gateway.router.router import RouteDecision, SemanticRouter, is_routed
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Usage
from gateway.streaming.sse import StreamCollector
from gateway.telemetry.recorder import RequestContext, Telemetry
from gateway.telemetry.tracing import trace_id_hex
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
    request_id: str | None = None
    overhead_ms: float | None = None
    trace_id: str | None = None
    pii: str | None = None

    def headers(self, tenant: Tenant) -> dict[str, str]:
        h = self.rate_limit.headers(tenant) if self.rate_limit else {}
        if self.request_id:
            h["x-request-id"] = self.request_id
        if self.trace_id is not None:
            h["x-trace-id"] = self.trace_id
        if self.pii:
            h["x-gateway-pii"] = self.pii
        if self.overhead_ms is not None:
            h["x-gateway-overhead-ms"] = f"{self.overhead_ms:.2f}"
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


@dataclass
class Explanation:
    """What a chat request would do, worked out without calling a provider (POST /v1/explain).

    It runs the same rate-limit, PII, cache-lookup and routing stages as a real request, but stores
    nothing in the cache and charges no tokens (the request still counts against the RPM limit).
    """

    model: str
    rate_limit: Decision
    cache: CacheLookup | None
    threshold: float | None
    route: RouteDecision | None
    chain: list[Target]
    routing: dict | None
    pii: str | None = None

    def gateway_headers(self) -> dict[str, str]:
        """The x-gateway-* headers a real request would carry (target = first in the chain)."""
        h: dict[str, str] = {}
        if self.cache is not None:
            h["x-gateway-cache"] = self.cache.header()
            if self.cache.similarity is not None:
                h["x-gateway-cache-similarity"] = f"{self.cache.similarity:.4f}"
        if self.route is not None:
            h["x-gateway-route"] = self.route.header()
        if self.chain:  # empty on a cache hit: no provider would be called
            h["x-gateway-target"] = str(self.chain[0])
        if self.pii:
            h["x-gateway-pii"] = self.pii
        return h

    def to_body(self) -> dict:
        cache = None
        if self.cache is not None:
            cache = {
                "status": self.cache.status,
                "layer": self.cache.layer,
                "reason": self.cache.reason,
                "similarity": self.cache.similarity,
                "threshold": self.threshold,
                "lookup_ms": round(self.cache.elapsed_ms, 3),
            }
        route = None
        if self.route is not None:
            route = {
                "tier": self.route.tier,
                "score": self.route.score,
                "source": self.route.source,
                "reasons": self.route.reasons,
            }
        return {
            "object": "gateway.explanation",
            "model": self.model,
            "cache": cache,
            "route": route,
            "chain": [str(t) for t in self.chain],
            "routing": self.routing,
            "headers": self.gateway_headers(),
        }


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
        telemetry: Telemetry | None = None,
        tracer: trace.Tracer | None = None,
        shadow: ShadowEvaluator | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.config_store = config_store
        self.limiter = limiter
        self.caller = caller
        self.cache = cache
        self.router = router
        self.telemetry = telemetry
        self.tracer = tracer or trace.NoOpTracer()
        self.shadow = shadow
        self._background: set[asyncio.Task[Any]] = set()

    # -- public API -----------------------------------------------------------------------------
    async def stream(
        self,
        req: ChatCompletionRequest,
        tenant: Tenant,
        *,
        bypass_cache: bool = False,
        request_id: str | None = None,
        deadline: float | None = None,
        trace_parent: otel_context.Context | None = None,
    ) -> StreamResult:
        ctx = RequestContext(request_id or uuid.uuid4().hex, tenant, req)
        ctx.span = self.tracer.start_span(
            "gateway.chat",
            context=trace_parent,
            kind=trace.SpanKind.SERVER,
            attributes={
                "gateway.request_id": ctx.request_id,
                "gateway.tenant": tenant.id,
                "gen_ai.request.model": req.model,
                "gateway.stream": req.stream,
            },
        )
        parent = trace.set_span_in_context(ctx.span)
        try:
            with self.tracer.start_as_current_span("rate_limit", context=parent) as span:
                decision, est_tokens = await self._admit(req, tenant)
                span.set_attribute("ratelimit.remaining_requests", decision.remaining_requests)
        except GatewayError as exc:
            self._finish(ctx, None, str(exc.status_code))
            raise

        req, pii_header, keep_out_of_cache = self._apply_pii_policy(req, tenant)
        ctx.req = req

        if self.cache is not None and keep_out_of_cache:
            ctx.lookup = CacheLookup("skip", "pii")
        elif self.cache is not None:
            with self.tracer.start_as_current_span("cache.lookup", context=parent) as span:
                ctx.lookup = await self.cache.lookup(tenant, req, bypass=bypass_cache)
                span.set_attribute("cache.status", ctx.lookup.header())
                if ctx.lookup.similarity is not None:
                    span.set_attribute("cache.similarity", ctx.lookup.similarity)
            if ctx.lookup.hit and ctx.lookup.response is not None:
                self._spawn(self.limiter.reconcile(tenant, est_tokens, 0))  # served for free
                self._spawn(self.cache.promote(tenant, ctx.lookup))
                if self.shadow is not None and self.shadow.wants(ctx.lookup):
                    self._spawn(self.shadow.check(tenant, req, ctx.lookup))
                chunks = response_to_chunks(ctx.lookup.response)
                ctx.first_ready = time.perf_counter()
                rest = self._finish_after(aiter_chunks(chunks[1:]), ctx)
                return StreamResult(
                    chunks[0], rest, None, decision, [], ctx.lookup, None, ctx.request_id,
                    ctx.overhead_s * 1000, trace_id_hex(ctx.span), pii_header,
                )

        try:
            if is_routed(req.model):
                if self.router is None:
                    raise InvalidRequestError("model routing ('auto') is disabled on this gateway")
                embedding = ctx.lookup.embedding if ctx.lookup else None
                with self.tracer.start_as_current_span("route", context=parent) as span:
                    ctx.route = await self.router.route(tenant, req, embedding)
                    span.set_attribute("route.tier", ctx.route.tier)
                    span.set_attribute("route.source", ctx.route.source)
                    if ctx.route.score is not None:
                        span.set_attribute("route.score", ctx.route.score)
                chain = ctx.route.chain
            else:
                chain = self.chain_for(req)
            # Current span during the call, so adapters forward it (traceparent) to providers.
            with self.tracer.start_as_current_span("upstream", context=parent) as span:
                call = await self.caller.stream(chain, req, priority=tenant.priority, deadline=deadline)
                span.set_attribute("upstream.target", str(call.target))
                for a in call.attempts:
                    span.add_event("attempt", {"target": a.target, "outcome": a.outcome,
                                               "elapsed_ms": round(a.elapsed_s * 1000, 3)})
        except BaseException as exc:
            # Nothing was generated: give the reserved tokens back (the request slot stays used).
            self._spawn(self.limiter.reconcile(tenant, est_tokens, 0))
            status = str(exc.status_code) if isinstance(exc, GatewayError) else "error"
            self._finish(ctx, None, status)
            raise
        ctx.target, ctx.attempts, ctx.upstream_wait_s = call.target, call.attempts, call.upstream_wait_s
        ctx.first_ready = time.perf_counter()
        rest = self._settle(call.first, call.rest, tenant, est_tokens, ctx)
        return StreamResult(
            call.first, rest, call.target, decision, call.attempts, ctx.lookup, ctx.route, ctx.request_id,
            ctx.overhead_s * 1000, trace_id_hex(ctx.span), pii_header,
        )

    async def complete(
        self,
        req: ChatCompletionRequest,
        tenant: Tenant,
        *,
        bypass_cache: bool = False,
        request_id: str | None = None,
        deadline: float | None = None,
        trace_parent: otel_context.Context | None = None,
    ) -> tuple[ChatCompletionResponse, StreamResult]:
        result = await self.stream(
            req, tenant, bypass_cache=bypass_cache, request_id=request_id, deadline=deadline,
            trace_parent=trace_parent,
        )
        collector = StreamCollector()
        if result.first is not None:
            collector.add(result.first)
        async for chunk in result.rest:
            collector.add(chunk)
        return collector.to_response(), result

    async def explain(
        self, req: ChatCompletionRequest, tenant: Tenant, *, bypass_cache: bool = False
    ) -> Explanation:
        """Dry run of ``stream``: the cache and router decisions, without calling a provider."""
        decision, est_tokens = await self._admit(req, tenant)
        try:
            req, pii_header, keep_out_of_cache = self._apply_pii_policy(req, tenant, record=False)
            lookup: CacheLookup | None = None
            if self.cache is not None:
                lookup = (
                    CacheLookup("skip", "pii")
                    if keep_out_of_cache
                    else await self.cache.lookup(tenant, req, bypass=bypass_cache)
                )
            route: RouteDecision | None = None
            chain: list[Target] = []
            if lookup is None or not lookup.hit:
                if is_routed(req.model):
                    if self.router is None:
                        raise InvalidRequestError("model routing ('auto') is disabled on this gateway")
                    route = await self.router.route(tenant, req, lookup.embedding if lookup else None)
                    chain = route.chain
                else:
                    chain = self.chain_for(req)
        finally:
            self._spawn(self.limiter.reconcile(tenant, est_tokens, 0))  # a dry run uses no tokens
        return Explanation(
            model=req.model,
            rate_limit=decision,
            cache=lookup,
            threshold=self.cache.threshold(tenant) if self.cache is not None else None,
            route=route,
            chain=chain,
            routing=self.router.describe() if self.router is not None else None,
            pii=pii_header,
        )

    def _apply_pii_policy(
        self, req: ChatCompletionRequest, tenant: Tenant, *, record: bool = True
    ) -> tuple[ChatCompletionRequest, str | None, bool]:
        """Returns (request to use, x-gateway-pii header, keep out of cache)."""
        mode = tenant.pii_mode or self.settings.pii_mode
        if mode == "off":
            return req, None, False
        if mode == "redact":
            req, kinds = redact_request(req)
            action = "redacted"
        else:
            kinds = scan_request(req)
            action = "not_cached"
        if not kinds:
            return req, None, False
        if record and self.telemetry is not None:
            for kind, n in kinds.items():
                self.telemetry.metrics.pii.labels(kind, action).inc(n)
        header = f"{action}:" + ",".join(f"{k}={n}" for k, n in sorted(kinds.items()))
        # Redacted requests hold no PII any more, so they may be cached normally.
        return req, header, mode == "no_cache"

    async def shadow_fetch(
        self, tenant: Tenant, req: ChatCompletionRequest, lookup: CacheLookup
    ) -> ChatCompletionResponse:
        """Fresh answer for a cache spot-check: same routing, batch priority, no tenant quota."""
        fresh = req.model_copy(update={"stream": False})
        if is_routed(req.model) and self.router is not None:
            chain = (await self.router.route(tenant, fresh, lookup.embedding)).chain
        else:
            chain = self.chain_for(fresh)
        call = await self.caller.stream(chain, fresh, priority="batch")
        collector = StreamCollector()
        if call.first is not None:
            collector.add(call.first)
        async for chunk in call.rest:
            collector.add(chunk)
        return collector.to_response()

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
        # Only wait on tasks still running. Finished tasks can linger in the set until their
        # done-callback runs, and gather() over already-finished tasks never yields to the event
        # loop, so `while self._background: await gather(...)` would spin forever and freeze it.
        while pending := [t for t in self._background if not t.done()]:
            await asyncio.gather(*pending, return_exceptions=True)

    async def aclose(self, timeout_s: float = 10.0) -> None:
        """Shutdown: give background work a bounded time to finish, never hang."""
        try:
            await asyncio.wait_for(self.drain(), timeout_s)
        except TimeoutError:
            log.warning("shutdown: abandoning %d background tasks: %s", len(self._background),
                        [t.get_coro().__qualname__ for t in self._background])  # type: ignore[union-attr]
            for task in self._background:
                task.cancel()

    # -- stages ---------------------------------------------------------------------------------
    async def _admit(self, req: ChatCompletionRequest, tenant: Tenant) -> tuple[Decision, int]:
        est = estimate_prompt_tokens(req) + (
            req.output_token_limit() or self.settings.completion_tokens_estimate
        )
        decision = await self.limiter.acquire(tenant, est)
        if not decision.allowed:
            if self.telemetry is not None:
                self.telemetry.rate_limited(tenant)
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
        ctx: RequestContext,
    ) -> AsyncIterator[ChatCompletionChunk]:
        collector = StreamCollector()
        if first is not None:
            collector.add(first)
        status = "client_disconnect"
        try:
            async for chunk in rest:
                collector.add(chunk)
                yield chunk
            status = "ok"
        except GatewayError:
            status = "upstream_error"  # failed mid-stream, after the first token
            raise
        finally:
            # If the client disconnected before usage arrived, keep the estimate charged.
            usage = collector.usage
            actual = usage.total_tokens if usage else est_tokens
            self._spawn(self.limiter.reconcile(tenant, est_tokens, actual))
            # Only complete answers are cached (not ones cut short by a disconnect or error).
            lookup = ctx.lookup
            if status == "ok" and self.cache is not None and lookup is not None and lookup.status == "miss":
                self._spawn(self.cache.store(tenant, lookup, collector.to_response()))
            self._finish(ctx, usage, status)

    async def _finish_after(
        self, rest: AsyncIterator[ChatCompletionChunk], ctx: RequestContext
    ) -> AsyncIterator[ChatCompletionChunk]:
        status = "client_disconnect"
        try:
            async for chunk in rest:
                yield chunk
            status = "ok"
        finally:
            self._finish(ctx, None, status)

    def _finish(self, ctx: RequestContext, usage: Usage | None, status: str) -> None:
        span = ctx.span
        span.set_attribute("gateway.status", status)
        span.set_attribute("gateway.cache_status", ctx.cache_status)
        if ctx.target is not None:
            span.set_attribute("gateway.served_by", str(ctx.target))
        if usage is not None:
            span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)
        if status not in ("ok", "client_disconnect"):
            span.set_status(Status(StatusCode.ERROR, status))
        span.end()
        if self.telemetry is None:
            return
        try:
            self.telemetry.finish(ctx, usage, status)
        except Exception as exc:  # telemetry must never break a request
            log.warning("telemetry failed: %s", exc)

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Fire-and-forget work that must not delay the response (but must not be lost)."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.warning("background task failed: %r", task.exception())
