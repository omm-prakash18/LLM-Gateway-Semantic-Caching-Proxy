"""Prometheus metrics.

Each app instance owns its own ``CollectorRegistry`` (no global state), which keeps tests isolated
and allows several gateways in one process.

Cardinality control: the ``tenant`` label is capped at ``max_tenants`` distinct values; everything
beyond that is reported as ``other``. Unbounded label values are the classic way to take down a
Prometheus server.
"""

from __future__ import annotations

from collections.abc import Callable

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

LATENCY_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.0075, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1)
UPSTREAM_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60)
BREAKER_VALUE = {"closed": 0, "half_open": 1, "open": 2}


class _BreakerCollector(Collector):
    def __init__(self, snapshot: Callable[[], dict[str, str]]) -> None:
        self.snapshot = snapshot

    def collect(self):
        g = GaugeMetricFamily(
            "circuit_breaker_state", "0=closed 1=half_open 2=open", labels=["target"]
        )
        for target, state in self.snapshot().items():
            g.add_metric([target], BREAKER_VALUE.get(state, -1))
        yield g


class Metrics:
    def __init__(self, *, max_tenants: int = 100) -> None:
        self.registry = CollectorRegistry()
        self.max_tenants = max_tenants
        self._tenants: set[str] = set()
        r = self.registry
        self.requests = Counter(
            "gateway_requests_total", "Chat completion requests",
            ["tenant", "route_tier", "served_by", "status", "cache_status"], registry=r,
        )
        self.overhead = Histogram(
            "gateway_overhead_seconds", "Latency added by the gateway (excludes upstream time)",
            ["cache_status"], buckets=LATENCY_BUCKETS, registry=r,
        )
        self.duration = Histogram(
            "gateway_request_duration_seconds", "Total request time incl. streaming",
            ["stream"], buckets=UPSTREAM_BUCKETS, registry=r,
        )
        self.upstream_ttft = Histogram(
            "upstream_ttft_seconds", "Upstream time to first chunk", ["target"],
            buckets=UPSTREAM_BUCKETS, registry=r,
        )
        self.upstream_errors = Counter(
            "upstream_errors_total", "Failed upstream attempts", ["target", "outcome"], registry=r
        )
        self.cache_similarity = Histogram(
            "cache_similarity_score", "Best semantic match similarity",
            buckets=(0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0), registry=r,
        )
        self.cache_lookup = Histogram(
            "cache_lookup_seconds", "Cache lookup time", ["result"], buckets=LATENCY_BUCKETS, registry=r
        )
        self.tokens = Counter("tokens_total", "Tokens processed", ["tenant", "direction"], registry=r)
        self.cost = Counter("cost_usd_total", "Spend in USD", ["tenant", "path"], registry=r)
        self.ratelimited = Counter(
            "ratelimit_rejections_total", "429s from rate limiting", ["tenant"], registry=r
        )
        self.cache_spot_checks = Counter(
            "cache_spot_checks_total", "Semantic hits re-checked against the model", ["tenant", "result"],
            registry=r,
        )
        self.cache_threshold = Gauge(
            "cache_similarity_threshold", "Effective similarity threshold (raised by spot-checks)",
            ["tenant"], registry=r,
        )
        self.router_canary = Counter(
            "router_canary_decisions_total", "Stable vs candidate router tier on the same request",
            ["stable_tier", "candidate_tier"], registry=r,
        )
        self.pii = Counter(
            "pii_detections_total", "PII found in requests (values are never logged)", ["kind", "action"],
            registry=r,
        )
        # Read at scrape time from the usage sink (see main.build_state).
        self.usage_dropped = Gauge(
            "usage_events_dropped", "Usage events dropped because Redis was unavailable", registry=r
        )

    def tenant_label(self, tenant_id: str) -> str:
        if tenant_id in self._tenants:
            return tenant_id
        if len(self._tenants) < self.max_tenants:
            self._tenants.add(tenant_id)
            return tenant_id
        return "other"

    def watch_breakers(self, snapshot: Callable[[], dict[str, str]]) -> None:
        self.registry.register(_BreakerCollector(snapshot))
