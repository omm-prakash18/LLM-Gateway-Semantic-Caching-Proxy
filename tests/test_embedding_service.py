from __future__ import annotations

import asyncio

import httpx
import numpy as np
import pytest

from gateway.cache.embeddings import HashingEmbedder, OpenAICompatibleEmbedder
from inference.embedding import server


@pytest.fixture
def svc():
    service = server.Service(server.HashingBackend(64), max_batch=64, max_wait_s=0)
    server.app.state.svc = service
    return service


@pytest.fixture
async def http(svc):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app), base_url="http://emb/v1/"
    ) as c:
        yield c


async def test_openai_compatible_response(http):
    r = await http.post("embeddings", json={"input": ["hello", "world"], "model": "x"})
    data = r.json()
    assert r.status_code == 200 and data["object"] == "list"
    assert [d["index"] for d in data["data"]] == [0, 1]
    assert len(data["data"][0]["embedding"]) == 64


async def test_concurrent_requests_are_batched(http, svc):
    await asyncio.gather(*(http.post("embeddings", json={"input": f"text {i}"}) for i in range(40)))
    assert svc.items == 40
    assert svc.batches < 40  # coalesced into fewer forward passes
    health = (await http.get("http://emb/healthz")).json()  # outside the /v1/ base path
    assert health["avg_batch_size"] > 1


async def test_gateway_client_talks_to_the_service(http):
    client = OpenAICompatibleEmbedder(http, model="x", dim=64)
    vecs = await client.embed(["the capital of France", "a poem about rain"])
    expected = HashingEmbedder(64).embed_sync(["the capital of France", "a poem about rain"])
    assert np.allclose(vecs, expected, atol=1e-5)
