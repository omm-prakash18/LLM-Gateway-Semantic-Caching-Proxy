from __future__ import annotations

import re
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from opentelemetry.propagate import extract

from gateway.auth.keys import extract_api_key
from gateway.auth.tenants import ANONYMOUS, Tenant
from gateway.errors import InvalidRequestError
from gateway.schemas import ChatCompletionRequest
from gateway.streaming.sse import sse_stream

router = APIRouter()

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # stop nginx-style proxies from buffering the stream
}


def current_tenant(request: Request) -> Tenant:
    state = request.app.state.gateway
    if not state.settings.auth_required:
        return ANONYMOUS
    return state.authenticator.authenticate(extract_api_key(request.headers))


_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def request_id_for(request: Request) -> str:
    """Reuse a well-formed incoming x-request-id (end-to-end tracing), else generate one."""
    incoming = request.headers.get("x-request-id", "")
    rid = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
    request.state.request_id = rid
    return rid


def deadline_for(request: Request, max_timeout_s: float) -> float | None:
    """x-request-timeout (seconds) -> absolute monotonic deadline for the whole request."""
    raw = request.headers.get("x-request-timeout")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        raise InvalidRequestError("x-request-timeout must be a number of seconds") from None
    if not 0 < seconds <= 3600:
        raise InvalidRequestError("x-request-timeout must be between 0 and 3600 seconds")
    return time.monotonic() + min(seconds, max_timeout_s)


def wants_cache_bypass(request: Request) -> bool:
    """Clients opt out per request with Cache-Control: no-store / no-cache, or x-gateway-cache: off."""
    cc = request.headers.get("cache-control", "").lower()
    if "no-store" in cc or "no-cache" in cc:
        return True
    return request.headers.get("x-gateway-cache", "").lower() in ("off", "bypass", "false")


@router.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest, request: Request, tenant: Annotated[Tenant, Depends(current_tenant)]
) -> Response:
    state = request.app.state.gateway
    service = state.service
    bypass = wants_cache_bypass(request)
    rid = request_id_for(request)
    deadline = deadline_for(request, state.settings.upstream_timeout_s)
    parent = extract(request.headers)  # join the caller's trace (W3C traceparent)

    if not body.stream:
        response, result = await service.complete(
            body, tenant, bypass_cache=bypass, request_id=rid, deadline=deadline, trace_parent=parent
        )
        return Response(
            response.model_dump_json(exclude_none=True),
            media_type="application/json",
            headers=result.headers(tenant),
        )

    result = await service.stream(
        body, tenant, bypass_cache=bypass, request_id=rid, deadline=deadline, trace_parent=parent
    )
    return StreamingResponse(
        sse_stream(
            result.first,
            result.rest,
            include_usage=body.wants_usage_chunk(),
            ping_interval=state.settings.sse_ping_interval_s,
            buffer_size=state.settings.sse_buffer_chunks,
        ),
        media_type="text/event-stream",
        headers={**SSE_HEADERS, **result.headers(tenant)},
    )
