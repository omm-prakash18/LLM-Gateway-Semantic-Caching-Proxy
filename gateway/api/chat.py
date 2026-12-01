from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from gateway.auth.keys import extract_api_key
from gateway.auth.tenants import ANONYMOUS, Tenant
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

    if not body.stream:
        response, result = await service.complete(body, tenant, bypass_cache=bypass)
        return Response(
            response.model_dump_json(exclude_none=True),
            media_type="application/json",
            headers=result.headers(tenant),
        )

    result = await service.stream(body, tenant, bypass_cache=bypass)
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
