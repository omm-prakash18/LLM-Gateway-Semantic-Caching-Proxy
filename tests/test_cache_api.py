"""Semantic cache behavior through the HTTP API."""

from __future__ import annotations

import asyncio

import numpy as np
import orjson
import pytest

from gateway.cache.embeddings import BatchingEmbedder
from gateway.providers.mock import MockAdapter
from tests.conftest import BATCH_KEY, parse_sse_body

CHAT = "/v1/chat/completions"
DIM = 8

BASE = "What is the capital of France?"
PARAPHRASE = "Which city is France's capital?"  # cosine 0.96 to BASE -> hit
NEAR_MISS = "What is the capital of Germany?"  # cosine 0.90 to BASE -> miss


def _vec(cos: float, axis: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[0], v[axis] = cos, np.sqrt(1 - cos**2)
    return v


class FakeEmbedder:
    """Deterministic vectors with known cosine similarities to BASE."""

    dim = DIM

    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.table = {BASE: _vec(1.0, 1), PARAPHRASE: _vec(0.96, 2), NEAR_MISS: _vec(0.90, 3)}

    async def embed(self, texts):
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return np.vstack([self.table.get(t, _vec(0.0, 4)) for t in texts])


@pytest.fixture
def fake_embedder(app):
    emb = FakeEmbedder()
    app.state.gateway.cache.embedder = BatchingEmbedder(emb, max_wait_s=0)
    return emb


def body(text: str, **kw):
    return {"model": "mock/echo", "messages": [{"role": "user", "content": text}], **kw}


async def ask(client, app, text, **kw):
    headers = kw.pop("headers", None)
    r = await client.post(CHAT, json=body(text, **kw), headers=headers)
    await app.state.gateway.service.drain()  # let the background cache write finish
    return r


async def test_exact_repeat_is_served_from_cache(client, app, fake_embedder, mock_adapter: MockAdapter):
    first = await ask(client, app, BASE)
    assert first.headers["x-gateway-cache"] == "miss"
    second = await ask(client, app, BASE)
    assert second.headers["x-gateway-cache"] == "hit-exact"
    assert second.json()["choices"][0]["message"]["content"] == first.json()["choices"][0]["message"]["content"]
    assert second.json()["usage"]["total_tokens"] == 0  # nothing billed upstream
    assert "x-gateway-target" not in second.headers
    assert mock_adapter.calls == 1


async def test_paraphrase_above_threshold_is_a_semantic_hit(client, app, fake_embedder, mock_adapter):
    await ask(client, app, BASE)
    r = await ask(client, app, PARAPHRASE)
    assert r.headers["x-gateway-cache"] == "hit-semantic"
    assert float(r.headers["x-gateway-cache-similarity"]) == pytest.approx(0.96, abs=1e-3)
    assert "France" in r.json()["choices"][0]["message"]["content"]
    assert mock_adapter.calls == 1
    # the semantic hit was promoted to the exact layer
    assert (await ask(client, app, PARAPHRASE)).headers["x-gateway-cache"] == "hit-exact"


async def test_similar_but_different_question_below_threshold_misses(client, app, fake_embedder, mock_adapter):
    await ask(client, app, BASE)
    r = await ask(client, app, NEAR_MISS)
    assert r.headers["x-gateway-cache"] == "miss"
    assert float(r.headers["x-gateway-cache-similarity"]) == pytest.approx(0.90, abs=1e-3)
    assert "Germany" in r.json()["choices"][0]["message"]["content"]
    assert mock_adapter.calls == 2


async def test_cache_is_isolated_per_tenant(client, app, fake_embedder, mock_adapter):
    await ask(client, app, BASE)
    r = await ask(client, app, BASE, headers={"authorization": f"Bearer {BATCH_KEY}"})
    assert r.headers["x-gateway-cache"] == "miss"
    assert mock_adapter.calls == 2


async def test_different_system_prompt_never_shares_answers(client, app, fake_embedder, mock_adapter):
    await ask(client, app, BASE)
    r = await client.post(
        CHAT,
        json={"model": "mock/echo", "messages": [{"role": "system", "content": "Answer in French"},
                                                 {"role": "user", "content": BASE}]},
    )
    assert r.headers["x-gateway-cache"] == "miss"


async def test_streaming_client_gets_cached_answer_as_sse(client, app, fake_embedder):
    expected = (await ask(client, app, BASE)).json()["choices"][0]["message"]["content"]
    r = await client.post(CHAT, json=body(PARAPHRASE, stream=True))
    assert r.headers["x-gateway-cache"] == "hit-semantic"
    frames = parse_sse_body(r.text)
    assert frames[-1] == "[DONE]"
    chunks = [orjson.loads(f) for f in frames[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == expected


@pytest.mark.parametrize("headers", [{"cache-control": "no-store"}, {"x-gateway-cache": "off"}])
async def test_client_can_bypass_the_cache(client, app, fake_embedder, mock_adapter, headers):
    await ask(client, app, BASE)
    r = await ask(client, app, BASE, headers=headers)
    assert r.headers["x-gateway-cache"] == "bypass"
    assert mock_adapter.calls == 2


async def test_creative_requests_are_not_cached(client, app, fake_embedder, mock_adapter):
    await ask(client, app, BASE, temperature=0.9)
    r = await ask(client, app, BASE, temperature=0.9)
    assert r.headers["x-gateway-cache"] == "skip:temperature"
    assert mock_adapter.calls == 2


async def test_truncated_answers_are_not_cached(client, app, fake_embedder, mock_adapter):
    first = await ask(client, app, BASE, max_tokens=2)
    assert first.json()["choices"][0]["finish_reason"] == "length"
    assert (await ask(client, app, BASE, max_tokens=2)).headers["x-gateway-cache"] == "miss"


async def test_slow_embedding_fails_open_and_vector_is_still_stored(client, app, mock_adapter):
    app.state.gateway.cache.embedder = BatchingEmbedder(FakeEmbedder(delay_s=0.5), max_wait_s=0)
    r = await ask(client, app, BASE)
    assert r.status_code == 200
    assert r.headers["x-gateway-cache"] == "miss:embed_timeout"
    # The background store computed the embedding without a deadline, so the cache is warm:
    app.state.gateway.cache.embedder = BatchingEmbedder(FakeEmbedder(), max_wait_s=0)
    assert (await ask(client, app, PARAPHRASE)).headers["x-gateway-cache"] == "hit-semantic"
