"""Turn a cached ``ChatCompletionResponse`` back into stream chunks.

Streaming clients get the same wire format whether the answer came from a model or the cache.
Usage is reported as zero tokens: a cache hit costs nothing upstream.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from gateway.providers.base import new_completion_id, now
from gateway.schemas import ChatCompletionChunk, ChatCompletionResponse, ChunkChoice, Delta, Usage


def response_to_chunks(resp: ChatCompletionResponse) -> list[ChatCompletionChunk]:
    cid, created = new_completion_id(), now()
    choice = resp.choices[0]

    def chunk(delta: Delta, finish: str | None = None) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=cid,
            created=created,
            model=resp.model,
            choices=[ChunkChoice(delta=delta, finish_reason=finish)],
        )

    return [
        chunk(Delta(role="assistant", content="")),
        chunk(Delta(content=choice.message.content or "")),
        chunk(Delta(), finish=choice.finish_reason or "stop"),
        ChatCompletionChunk(id=cid, created=created, model=resp.model, choices=[], usage=Usage()),
    ]


async def aiter_chunks(chunks: list[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    for c in chunks:
        yield c
