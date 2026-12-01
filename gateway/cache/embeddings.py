"""Query embeddings for the semantic cache (and, in Part 4, the router).

Compute-scaling choices
- The gateway never runs a neural model on its event loop. In production it calls a separate
  embedding service (Hugging Face TEI, the bundled ``inference/embedding`` server, vLLM or OpenAI)
  through the OpenAI-compatible ``/v1/embeddings`` API.
- ``MicroBatcher`` coalesces concurrent requests: at 2,500 RPS, queries that arrive while a batch
  is in flight go out together as ONE HTTP call / ONE GPU forward pass. Throughput per GPU goes up
  by an order of magnitude with ~zero added latency at low load.
- ``HashingEmbedder`` is a dependency-free fallback for development and tests. It captures word and
  character-trigram overlap, not meaning, so it only matches near-identical phrasing.
"""

from __future__ import annotations

import asyncio
import re
import zlib
from collections.abc import Awaitable, Callable
from typing import Protocol

import httpx
import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)


def l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalized vectors."""
        ...


class HashingEmbedder:
    """Signed feature hashing of words + character trigrams (no model, no network)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = _WORD.findall(text.lower())
        feats = [f"w:{w}" for w in words]
        for w in words:
            padded = f"^{w}$"
            feats.extend(f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2))
        return feats

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = zlib.crc32(feat.encode())
                out[row, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return l2_normalize(out)

    async def embed(self, texts: list[str]) -> np.ndarray:
        return self.embed_sync(texts)


class OpenAICompatibleEmbedder:
    """Client for any ``/v1/embeddings`` endpoint (TEI, vLLM, OpenAI, the bundled server)."""

    def __init__(
        self, client: httpx.AsyncClient, *, model: str, dim: int, api_key: str | None = None
    ) -> None:
        self.client = client
        self.model = model
        self.dim = dim
        self.headers = {"authorization": f"Bearer {api_key}"} if api_key else {}

    async def embed(self, texts: list[str]) -> np.ndarray:
        resp = await self.client.post(
            "embeddings", json={"model": self.model, "input": texts}, headers=self.headers
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return l2_normalize(np.asarray([d["embedding"] for d in data], dtype=np.float32))

    async def aclose(self) -> None:
        await self.client.aclose()


class MicroBatcher[T, R]:
    """Coalesce concurrent single-item calls into batch calls.

    Default mode is *adaptive* ("batch while busy"): with a free slot, pending items are flushed
    on the next event-loop tick, which gathers everything submitted in the same tick at ~0 added
    latency. When ``max_concurrent`` batches are already running, new items wait and go out
    together as soon as one finishes, so batches grow exactly when load is high.

    ``max_wait_s > 0`` switches to classic fixed-delay batching (wait up to N ms to fill a batch),
    which suits GPU servers that prefer full batches. Note: on Windows the asyncio timer
    resolution is ~15 ms, so small fixed delays are not honored there.
    """

    def __init__(
        self,
        fn: Callable[[list[T]], Awaitable[list[R]]],
        *,
        max_batch: int = 64,
        max_wait_s: float = 0.0,
        max_concurrent: int = 4,
    ) -> None:
        self.fn = fn
        self.max_batch = max_batch
        self.max_wait_s = max_wait_s
        self.max_concurrent = max_concurrent
        self._pending: list[tuple[T, asyncio.Future[R]]] = []
        self._scheduled: asyncio.Handle | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._in_flight = 0
        self.batches_run = 0

    async def submit(self, item: T) -> R:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[R] = loop.create_future()
        self._pending.append((item, fut))
        if len(self._pending) >= self.max_batch and self._in_flight < self.max_concurrent:
            self._flush()
        elif self._scheduled is None and self._in_flight < self.max_concurrent:
            self._scheduled = (
                loop.call_later(self.max_wait_s, self._flush)
                if self.max_wait_s > 0
                else loop.call_soon(self._flush)
            )
        return await fut

    def _flush(self) -> None:
        if self._scheduled is not None:
            self._scheduled.cancel()
            self._scheduled = None
        loop = asyncio.get_running_loop()
        while self._pending and self._in_flight < self.max_concurrent:
            batch, self._pending = self._pending[: self.max_batch], self._pending[self.max_batch :]
            self._in_flight += 1
            task = loop.create_task(self._run(batch))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _run(self, batch: list[tuple[T, asyncio.Future[R]]]) -> None:
        try:
            live = [(item, fut) for item, fut in batch if not fut.done()]  # skip timed-out callers
            if not live:
                return
            self.batches_run += 1
            try:
                results = await self.fn([item for item, _ in live])
            except Exception as exc:
                for _, fut in live:
                    if not fut.done():
                        fut.set_exception(exc)
                return
            for (_, fut), result in zip(live, results, strict=True):
                if not fut.done():
                    fut.set_result(result)
        finally:
            self._in_flight -= 1
            if self._pending:
                self._flush()  # items that queued up while we were busy go out now, together


class BatchingEmbedder:
    """Single-text API on top of any batch ``Embedder``."""

    def __init__(self, inner: Embedder, *, max_batch: int = 64, max_wait_s: float = 0.0) -> None:
        self.inner = inner
        self.dim = inner.dim

        async def run(texts: list[str]) -> list[np.ndarray]:
            return list(await inner.embed(texts))

        self.batcher: MicroBatcher[str, np.ndarray] = MicroBatcher(
            run, max_batch=max_batch, max_wait_s=max_wait_s
        )

    async def embed_one(self, text: str) -> np.ndarray:
        return await self.batcher.submit(text)

    async def aclose(self) -> None:
        aclose = getattr(self.inner, "aclose", None)
        if aclose is not None:
            await aclose()
