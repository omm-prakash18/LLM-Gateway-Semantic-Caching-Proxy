from __future__ import annotations

import asyncio

from gateway.errors import ProviderError
from gateway.schemas import ChatCompletionChunk, ChunkChoice, Delta
from gateway.streaming.sse import DONE_FRAME, PING_FRAME, iter_sse_events, sse_stream


async def lines(*items: str):
    for item in items:
        yield item


async def test_parser_handles_events_comments_and_multiline_data():
    events = [
        e
        async for e in iter_sse_events(
            lines(": keep-alive", "event: a", "data: one", "data: two", "", "data:no-space", "")
        )
    ]
    assert events == [("a", "one\ntwo"), (None, "no-space")]


def chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(id="c", created=0, model="m", choices=[ChunkChoice(delta=Delta(content=text))])


async def test_ping_is_sent_while_upstream_is_silent():
    async def slow():
        await asyncio.sleep(0.12)
        yield chunk("late")

    frames = [f async for f in sse_stream(None, slow(), include_usage=False, ping_interval=0.05)]
    assert frames.count(PING_FRAME) >= 1
    assert frames[-1] == DONE_FRAME


async def test_mid_stream_failure_emits_error_frame_and_no_done():
    async def broken():
        yield chunk("a")
        raise ProviderError("p", "died", upstream_status=502)

    frames = [f async for f in sse_stream(chunk("first"), broken(), include_usage=False, ping_interval=5)]
    assert b'"upstream_502"' in frames[-1]
    assert DONE_FRAME not in frames


async def test_upstream_is_closed_when_client_goes_away():
    closed = asyncio.Event()

    async def endless():
        try:
            while True:
                await asyncio.sleep(0)
                yield chunk("x")
        finally:
            closed.set()

    gen = sse_stream(None, endless(), include_usage=False, ping_interval=5)
    await anext(gen)
    await gen.aclose()  # what Starlette does on client disconnect
    await asyncio.wait_for(closed.wait(), 1)
