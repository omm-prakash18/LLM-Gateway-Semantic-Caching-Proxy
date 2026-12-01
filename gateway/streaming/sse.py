"""Server-Sent Events: parsing upstream streams and producing the gateway's own stream.

Design notes
- Upstream bytes are parsed into (event, data) pairs following the SSE spec (multi-line data,
  comments, optional space after the colon), so each provider adapter only maps *events*.
- Our output is always the OpenAI chunk format, terminated by ``data: [DONE]``.
- A background "pump" task reads upstream into a bounded queue. The bounded queue gives
  backpressure (a slow client pauses the upstream read instead of growing memory), and lets
  us send ``: ping`` keep-alive comments when the model is silent for a while (e.g. long
  thinking), so proxies and load balancers don't kill idle connections.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator

import orjson

from gateway.errors import GatewayError
from gateway.schemas import (
    ChatCompletionChunk,
    ChatCompletionResponse,
    Choice,
    FunctionCall,
    ResponseMessage,
    ToolCall,
    Usage,
)

DONE_FRAME = b"data: [DONE]\n\n"
PING_FRAME = b": ping\n\n"


async def iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str | None, str]]:
    """Yield ``(event_name, data)`` for each SSE event in a stream of text lines."""
    event: str | None = None
    data: list[str] = []
    async for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = None, []
            continue
        if line.startswith(":"):
            continue  # comment / keep-alive
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def encode_chunk(chunk: ChatCompletionChunk) -> bytes:
    return b"data: " + chunk.model_dump_json(exclude_none=True).encode() + b"\n\n"


def encode_error(exc: BaseException) -> bytes:
    if isinstance(exc, GatewayError):
        body = exc.to_body()
    else:
        body = {"error": {"message": "internal gateway error", "type": "server_error", "code": None}}
    return b"data: " + orjson.dumps(body) + b"\n\n"


_END = object()


async def sse_stream(
    first: ChatCompletionChunk | None,
    rest: AsyncIterator[ChatCompletionChunk],
    *,
    include_usage: bool,
    ping_interval: float,
    buffer_size: int = 64,
) -> AsyncIterator[bytes]:
    """Turn normalized chunks into SSE frames for the client."""
    queue: asyncio.Queue[object] = asyncio.Queue(maxsize=buffer_size)

    async def pump() -> None:
        try:
            async for chunk in rest:
                await queue.put(chunk)
            await queue.put(_END)
        except Exception as exc:  # surfaced to the client as an error frame
            await queue.put(exc)

    def wanted(chunk: ChatCompletionChunk) -> bool:
        return include_usage or not chunk.is_usage_only()

    task = asyncio.create_task(pump())
    try:
        if first is not None and wanted(first):
            yield encode_chunk(first)
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=ping_interval)
            except TimeoutError:
                yield PING_FRAME
                continue
            if item is _END:
                yield DONE_FRAME
                return
            if isinstance(item, BaseException):
                # After the first token we can't transparently retry (the client already has
                # partial output), so we end the stream with an explicit error event.
                yield encode_error(item)
                return
            assert isinstance(item, ChatCompletionChunk)
            if wanted(item):
                yield encode_chunk(item)
    finally:
        # Runs on normal completion *and* on client disconnect: stop reading upstream so the
        # provider stops generating tokens we'd pay for but nobody reads.
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        aclose = getattr(rest, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


class StreamCollector:
    """Accumulates streamed chunks into a full ``ChatCompletionResponse``.

    Used for non-streaming requests (adapters always stream upstream) and later for writing
    streamed answers into the cache and recording usage.
    """

    def __init__(self) -> None:
        self.id: str | None = None
        self.model: str | None = None
        self.created: int | None = None
        self.text: list[str] = []
        self.tool_calls: dict[int, ToolCall] = {}
        self.finish_reason: str | None = None
        self.usage: Usage | None = None

    def add(self, chunk: ChatCompletionChunk) -> None:
        self.id = self.id or chunk.id
        self.model = self.model or chunk.model
        self.created = self.created or chunk.created
        if chunk.usage is not None:
            self.usage = chunk.usage
        for choice in chunk.choices:
            if choice.index != 0:
                continue
            delta = choice.delta
            if delta.content:
                self.text.append(delta.content)
            for tc in delta.tool_calls or []:
                idx = tc.index or 0
                current = self.tool_calls.get(idx)
                if current is None:
                    current = ToolCall(
                        id=tc.id, type="function", function=FunctionCall(name=None, arguments="")
                    )
                    self.tool_calls[idx] = current
                if tc.id:
                    current.id = tc.id
                if tc.function is not None:
                    assert current.function is not None
                    if tc.function.name:
                        current.function.name = tc.function.name
                    if tc.function.arguments:
                        previous = current.function.arguments or ""
                        current.function.arguments = previous + tc.function.arguments
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason

    @property
    def content(self) -> str:
        return "".join(self.text)

    def to_response(self) -> ChatCompletionResponse:
        tool_calls = [self.tool_calls[i] for i in sorted(self.tool_calls)] or None
        return ChatCompletionResponse(
            id=self.id or "chatcmpl-unknown",
            created=self.created or int(time.time()),
            model=self.model or "unknown",
            choices=[
                Choice(
                    index=0,
                    message=ResponseMessage(content=self.content or None, tool_calls=tool_calls),
                    finish_reason=self.finish_reason or "stop",
                )
            ],
            usage=self.usage,
        )


async def collect(chunks: AsyncIterator[ChatCompletionChunk]) -> ChatCompletionResponse:
    collector = StreamCollector()
    async for chunk in chunks:
        collector.add(chunk)
    return collector.to_response()
