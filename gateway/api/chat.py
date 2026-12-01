from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from gateway.schemas import ChatCompletionRequest
from gateway.streaming.sse import sse_stream

router = APIRouter()

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # stop nginx-style proxies from buffering the stream
}


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request) -> Response:
    state = request.app.state.gateway
    service = state.service

    if not body.stream:
        result = await service.complete(body)
        return Response(result.model_dump_json(exclude_none=True), media_type="application/json")

    started = await service.stream(body)
    return StreamingResponse(
        sse_stream(
            started.first,
            started.rest,
            include_usage=body.wants_usage_chunk(),
            ping_interval=state.settings.sse_ping_interval_s,
            buffer_size=state.settings.sse_buffer_chunks,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
