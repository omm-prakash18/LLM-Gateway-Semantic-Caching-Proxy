"""Standalone embedding service (the "AI compute plane" from ARCHITECTURE.md).

Exposes the OpenAI-compatible ``POST /v1/embeddings`` so the gateway (or anything else) can use it
interchangeably with Hugging Face TEI, vLLM or OpenAI.

Why a separate service: model inference is CPU/GPU-bound. Inside the gateway it would block the
event loop that is juggling thousands of I/O-bound streams. Here it runs in a worker thread, behind
a micro-batcher, and scales on its own signal (queue time / GPU utilization) on its own hardware.

Backends (env ``EMB_BACKEND``):
  fastembed  ONNX Runtime, e.g. BAAI/bge-small-en-v1.5 (install with ``uv sync --extra embeddings``)
  hashing    dependency-free lexical fallback (development)

Run:  uv run uvicorn inference.embedding.server:app --port 8081
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from gateway.cache.embeddings import HashingEmbedder, MicroBatcher, l2_normalize


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None


class Backend:
    name: str
    model: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:  # runs in a worker thread
        raise NotImplementedError


class HashingBackend(Backend):
    def __init__(self, dim: int) -> None:
        self.name, self.model, self.dim = "hashing", "hashing", dim
        self._impl = HashingEmbedder(dim)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._impl.embed_sync(texts)


class FastEmbedBackend(Backend):
    def __init__(self, model: str, threads: int | None) -> None:
        from fastembed import TextEmbedding  # optional dependency

        self.name, self.model = "fastembed", model
        self._impl = TextEmbedding(model_name=model, threads=threads)
        self.dim = len(next(iter(self._impl.embed(["warm-up"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = list(self._impl.embed(texts, batch_size=len(texts)))
        return l2_normalize(np.asarray(vecs, dtype=np.float32))


def load_backend() -> Backend:
    kind = os.getenv("EMB_BACKEND", "hashing")
    if kind == "fastembed":
        threads = int(os.environ["EMB_THREADS"]) if "EMB_THREADS" in os.environ else None
        return FastEmbedBackend(os.getenv("EMB_MODEL", "BAAI/bge-small-en-v1.5"), threads)
    return HashingBackend(int(os.getenv("EMB_DIM", "384")))


class Service:
    def __init__(self, backend: Backend, *, max_batch: int, max_wait_s: float) -> None:
        self.backend = backend
        self.batches = 0
        self.items = 0

        async def run(texts: list[str]) -> list[np.ndarray]:
            self.batches += 1
            self.items += len(texts)
            # One forward pass per batch, off the event loop.
            return list(await asyncio.to_thread(backend.embed, texts))

        # One batch at a time per process: a CPU/GPU model is already parallel inside a batch.
        self.batcher: MicroBatcher[str, np.ndarray] = MicroBatcher(
            run, max_batch=max_batch, max_wait_s=max_wait_s, max_concurrent=1
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.svc = Service(
        load_backend(),
        max_batch=int(os.getenv("EMB_MAX_BATCH", "64")),
        max_wait_s=float(os.getenv("EMB_MAX_WAIT_MS", "0")) / 1000,
    )
    yield


app = FastAPI(title="Embedding service", lifespan=lifespan)


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingRequest) -> dict[str, Any]:
    svc: Service = app.state.svc
    texts = [req.input] if isinstance(req.input, str) else req.input
    started = time.perf_counter()
    vecs = await asyncio.gather(*(svc.batcher.submit(t) for t in texts))
    tokens = sum(len(t) // 4 for t in texts)
    return {
        "object": "list",
        "model": svc.backend.model,
        "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)],
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    svc: Service = app.state.svc
    avg = svc.items / svc.batches if svc.batches else 0
    return {"status": "ok", "backend": svc.backend.name, "model": svc.backend.model, "dim": svc.backend.dim,
            "batches": svc.batches, "avg_batch_size": round(avg, 2)}
