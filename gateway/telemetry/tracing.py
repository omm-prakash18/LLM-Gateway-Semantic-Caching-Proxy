"""OpenTelemetry tracing.

Every chat request gets a root span ``gateway.chat`` with child spans for each stage:
``rate_limit``, ``cache.lookup``, ``route`` and ``upstream`` (time to first token, one event per
attempt). An incoming W3C ``traceparent`` header makes the gateway's spans part of the caller's
trace, and the context is forwarded to providers so a traced vLLM continues the same trace.

Export: set ``GW_OTEL_ENDPOINT`` (OTLP/HTTP, e.g. http://jaeger:4318/v1/traces). Without it spans
are not recorded (near-zero cost) but every request still gets a trace id for log correlation.
The provider is per app instance, not global, so tests and multiple apps stay isolated.
"""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ParentBased, TraceIdRatioBased

from gateway.config import Settings


def build_tracing(settings: Settings) -> tuple[trace.Tracer, TracerProvider]:
    sampler = (
        ParentBased(TraceIdRatioBased(settings.otel_sample_ratio)) if settings.otel_endpoint else ALWAYS_OFF
    )
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name}), sampler=sampler
    )
    if settings.otel_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint)))
    return provider.get_tracer("llm-gateway"), provider


def trace_id_hex(span: trace.Span) -> str:
    return format(span.get_span_context().trace_id, "032x")
