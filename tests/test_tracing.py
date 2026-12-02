from __future__ import annotations

import httpx
import pytest
import respx
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from gateway.providers.openai_compat import OpenAICompatibleAdapter
from gateway.schemas import ChatCompletionRequest

CHAT = "/v1/chat/completions"


@pytest.fixture
def spans(app) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app.state.gateway.service.tracer = provider.get_tracer("test")
    return exporter


def body(model="auto", text="What is the capital of France?"):
    return {"model": model, "messages": [{"role": "user", "content": text}]}


async def test_request_produces_a_span_tree(client, app, spans):
    r = await client.post(CHAT, json=body(), headers={"cache-control": "no-store"})
    await app.state.gateway.service.drain()
    by_name = {s.name: s for s in spans.get_finished_spans()}
    root = by_name["gateway.chat"]
    for child in ("rate_limit", "cache.lookup", "route", "upstream"):
        assert by_name[child].parent.span_id == root.context.span_id, child
    assert root.attributes["gateway.tenant"] == "t_test"
    assert root.attributes["gateway.served_by"] == "mock/small-8b"
    assert root.attributes["gen_ai.usage.output_tokens"] > 0
    assert by_name["route"].attributes["route.tier"] == "small"
    assert by_name["upstream"].events[0].attributes["outcome"] == "ok"
    assert r.headers["x-trace-id"] == format(root.context.trace_id, "032x")


async def test_gateway_joins_the_callers_trace(client, app, spans):
    caller_trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    headers = {"traceparent": f"00-{caller_trace}-00f067aa0ba902b7-01", "cache-control": "no-store"}
    r = await client.post(CHAT, json=body(model="mock/echo"), headers=headers)
    await app.state.gateway.service.drain()
    root = next(s for s in spans.get_finished_spans() if s.name == "gateway.chat")
    assert format(root.context.trace_id, "032x") == caller_trace
    assert r.headers["x-trace-id"] == caller_trace


async def test_failed_request_marks_the_span_as_error(client, app, spans, mock_adapter):
    mock_adapter.fail_status = 400
    await client.post(CHAT, json=body(model="mock/echo"), headers={"cache-control": "no-store"})
    root = next(s for s in spans.get_finished_spans() if s.name == "gateway.chat")
    assert root.status.status_code == trace.StatusCode.ERROR
    assert root.attributes["gateway.status"] == "400"


@respx.mock
async def test_trace_context_is_forwarded_to_providers():
    route = respx.post("https://api.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=b"data: [DONE]\n\n")
    )
    provider = TracerProvider()
    tracer = provider.get_tracer("test")
    adapter = OpenAICompatibleAdapter("vllm", httpx.AsyncClient(base_url="https://api.test/v1/"))
    req = ChatCompletionRequest(model="vllm/x", messages=[{"role": "user", "content": "hi"}])
    with tracer.start_as_current_span("upstream") as span:
        await adapter.complete(req, "x", timeout=5)
    sent = route.calls[0].request.headers["traceparent"]
    carrier = TraceContextTextMapPropagator().extract({"traceparent": sent})
    assert trace.get_current_span(carrier).get_span_context().trace_id == span.get_span_context().trace_id


async def test_tracing_off_still_returns_a_trace_id(client):
    r = await client.post(CHAT, json=body(model="mock/echo"), headers={"cache-control": "no-store"})
    assert len(r.headers["x-trace-id"]) == 32
