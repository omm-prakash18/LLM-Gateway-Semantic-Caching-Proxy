"""A fake provider for local development, tests, chaos experiments and load tests.

It needs no API key and costs nothing, and it can simulate the failure modes the gateway must
survive: slow first token, slow streaming, HTTP errors (429/5xx) and random failures.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator

from gateway.errors import ProviderError
from gateway.providers.base import ProviderAdapter, new_completion_id, now
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest, ChunkChoice, Delta, Usage
from gateway.tokens import content_text, estimate_prompt_tokens


class MockAdapter(ProviderAdapter):
    def __init__(
        self,
        name: str = "mock",
        *,
        models: list[str] | None = None,
        ttft_ms: float = 0.0,
        token_delay_ms: float = 0.0,
        fail_status: int | None = None,
        fail_rate: float = 0.0,
        retry_after: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.name = name
        self.models = list(models or ["echo"])
        self.ttft_ms = ttft_ms
        self.token_delay_ms = token_delay_ms
        self.fail_status = fail_status
        self.fail_rate = fail_rate
        self.retry_after = retry_after
        self.calls = 0
        self._rng = random.Random(seed)

    def reply_text(self, req: ChatCompletionRequest, model: str) -> str:
        last_user = next((m for m in reversed(req.messages) if m.role == "user"), None)
        said = content_text(last_user.content) if last_user else ""
        return f"[{self.name}/{model}] You said: {said}"

    async def stream(
        self, req: ChatCompletionRequest, model: str, *, timeout: float
    ) -> AsyncIterator[ChatCompletionChunk]:
        self.calls += 1
        if self.fail_status is not None or (self.fail_rate and self._rng.random() < self.fail_rate):
            raise ProviderError(
                self.name,
                "simulated failure",
                upstream_status=self.fail_status or 503,
                retry_after=self.retry_after,
            )
        if self.ttft_ms:
            if self.ttft_ms / 1000 > timeout:  # behave like an HTTP client read timeout
                await asyncio.sleep(timeout)
                raise ProviderError(self.name, "read timeout", upstream_status=504)
            await asyncio.sleep(self.ttft_ms / 1000)

        cid, created = new_completion_id(), now()

        def chunk(delta: Delta, finish: str | None = None) -> ChatCompletionChunk:
            return ChatCompletionChunk(
                id=cid, created=created, model=model,
                choices=[ChunkChoice(delta=delta, finish_reason=finish)],
            )

        yield chunk(Delta(role="assistant", content=""))
        words = self.reply_text(req, model).split(" ")
        finish = "stop"
        limit = req.output_token_limit()
        if limit and len(words) > limit:
            words, finish = words[:limit], "length"
        for i, word in enumerate(words):
            if self.token_delay_ms:
                await asyncio.sleep(self.token_delay_ms / 1000)
            yield chunk(Delta(content=word if i == 0 else " " + word))
        yield chunk(Delta(), finish=finish)

        prompt_tokens = estimate_prompt_tokens(req)
        yield ChatCompletionChunk(
            id=cid, created=created, model=model, choices=[],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=len(words),
                total_tokens=prompt_tokens + len(words),
            ),
        )
