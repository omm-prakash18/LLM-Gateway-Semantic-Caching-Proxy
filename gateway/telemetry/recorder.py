"""Turns a finished request into metrics + a usage event (one call, end of request)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from opentelemetry import trace

from gateway.auth.tenants import Tenant
from gateway.cache.semantic_cache import CacheLookup
from gateway.providers.base import Target
from gateway.resilience.fallback import Attempt
from gateway.router.router import RouteDecision
from gateway.schemas import ChatCompletionRequest, Usage
from gateway.telemetry.metrics import Metrics
from gateway.telemetry.pricing import PriceBook
from gateway.telemetry.usage import UsageEvent, UsageSink


@dataclass
class RequestContext:
    request_id: str
    tenant: Tenant
    req: ChatCompletionRequest
    started: float = field(default_factory=time.perf_counter)
    lookup: CacheLookup | None = None
    route: RouteDecision | None = None
    target: Target | None = None
    attempts: list[Attempt] = field(default_factory=list)
    upstream_wait_s: float = 0.0
    first_ready: float | None = None  # perf_counter when the first chunk was ready to send
    span: trace.Span = field(default_factory=lambda: trace.INVALID_SPAN)  # root span of the request

    @property
    def cache_status(self) -> str:
        return self.lookup.header() if self.lookup else "disabled"

    @property
    def overhead_s(self) -> float:
        """Time to first byte minus time spent on upstream calls / backoff."""
        if self.first_ready is None:
            return time.perf_counter() - self.started - self.upstream_wait_s
        return max(0.0, self.first_ready - self.started - self.upstream_wait_s)


class Telemetry:
    def __init__(self, metrics: Metrics, prices: PriceBook, sink: UsageSink) -> None:
        self.metrics = metrics
        self.prices = prices
        self.sink = sink

    def rate_limited(self, tenant: Tenant) -> None:
        self.metrics.ratelimited.labels(self.metrics.tenant_label(tenant.id)).inc()

    def finish(self, ctx: RequestContext, usage: Usage | None, status: str) -> UsageEvent:
        m = self.metrics
        tenant = m.tenant_label(ctx.tenant.id)
        total_s = time.perf_counter() - ctx.started
        served_by = str(ctx.target) if ctx.target else ("cache" if ctx.lookup and ctx.lookup.hit else "none")
        cache_status = ctx.cache_status
        tier = ctx.route.tier if ctx.route else None

        # cost: a cache hit is free; its counterfactual uses the ORIGINAL answer's token counts
        if ctx.lookup is not None and ctx.lookup.hit and ctx.lookup.response is not None:
            counterfactual_usage = ctx.lookup.response.usage
            cost = 0.0
        else:
            counterfactual_usage = usage
            cost = self.prices.cost(served_by, usage) if ctx.target else 0.0
        counterfactual = self.prices.baseline_cost(counterfactual_usage)

        m.requests.labels(tenant, tier or "none", served_by, status, cache_status).inc()
        m.duration.labels("true" if ctx.req.stream else "false").observe(total_s)
        if status in ("ok", "client_disconnect"):
            m.overhead.labels(cache_status.split(":")[0]).observe(ctx.overhead_s)
        for a in ctx.attempts:
            if a.outcome == "ok":
                m.upstream_ttft.labels(a.target).observe(a.elapsed_s)
            else:
                m.upstream_errors.labels(a.target, a.outcome).inc()
        if ctx.lookup is not None:
            m.cache_lookup.labels(cache_status.split(":")[0]).observe(ctx.lookup.elapsed_ms / 1000)
            if ctx.lookup.similarity is not None and ctx.lookup.layer != "exact":
                m.cache_similarity.observe(ctx.lookup.similarity)
        if usage is not None:
            m.tokens.labels(tenant, "input").inc(usage.prompt_tokens)
            m.tokens.labels(tenant, "output").inc(usage.completion_tokens)
        m.cost.labels(tenant, "actual").inc(cost)
        m.cost.labels(tenant, "counterfactual").inc(counterfactual)

        event = UsageEvent(
            request_id=ctx.request_id,
            ts=time.time(),
            tenant_id=ctx.tenant.id,
            requested_model=ctx.req.model,
            served_by=served_by,
            route_tier=tier,
            cache_status=cache_status,
            status=status,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            cost_usd=round(cost, 8),
            counterfactual_cost_usd=round(counterfactual, 8),
            overhead_ms=round(ctx.overhead_s * 1000, 3),
            total_ms=round(total_s * 1000, 3),
            attempts=len([a for a in ctx.attempts if a.outcome == "ok" or a.outcome.startswith("error")]),
        )
        self.sink.emit(event)
        return event
