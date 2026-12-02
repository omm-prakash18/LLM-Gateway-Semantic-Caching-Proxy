from __future__ import annotations

import numpy as np
import pytest

from gateway.auth.tenants import Tenant
from gateway.cache.embeddings import BatchingEmbedder, HashingEmbedder
from gateway.cache.shadow import ShadowConfig, ShadowEvaluator
from gateway.providers.mock import MockAdapter
from gateway.providers.registry import ProviderRegistry
from gateway.router.classifier import LogisticModel
from gateway.router.features import FEATURE_NAMES
from gateway.router.router import RoutingConfig, SemanticRouter
from gateway.schemas import ChatCompletionRequest

CHAT = "/v1/chat/completions"
DIM = 8
BASE = "What is the capital of France?"
# three different paraphrases, each at cosine 0.96 to BASE (above the 0.94 threshold)
PARAPHRASES = ["Which city is France's capital?", "France's capital city is?", "Name the capital of France"]


def _vec(cos: float, axis: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[0], v[axis] = cos, np.sqrt(1 - cos**2)
    return v


class QuestionEmbedder:
    dim = DIM

    def __init__(self):
        self.table = {BASE: _vec(1.0, 1), **{p: _vec(0.96, 2 + i) for i, p in enumerate(PARAPHRASES)},
                      "Capital of France, please": _vec(0.96, 6)}

    async def embed(self, texts):
        return np.vstack([self.table.get(t, _vec(0.0, 7)) for t in texts])


@pytest.fixture
def shadow(app):
    state = app.state.gateway
    state.cache.embedder = BatchingEmbedder(QuestionEmbedder())
    evaluator = ShadowEvaluator(
        state.cache, state.service.shadow_fetch, HashingEmbedder(384),  # compares the ANSWERS
        ShadowConfig(sample_rate=1.0, min_samples=3, step=0.04, agreement=0.95), rng=lambda: 0.0,
        on_result=state.service.shadow.on_result,  # keep the app's metrics wiring
    )
    state.service.shadow = evaluator
    return evaluator


async def ask(client, app, text):
    r = await client.post(CHAT, json={"model": "mock/echo", "messages": [{"role": "user", "content": text}]})
    await app.state.gateway.service.drain()
    return r


async def test_wrong_cached_answers_raise_the_tenants_threshold(client, app, shadow, mock_adapter: MockAdapter):
    await ask(client, app, BASE)  # the model answers "...You said: What is the capital of France?"
    for p in PARAPHRASES:
        r = await ask(client, app, p)
        assert r.headers["x-gateway-cache"] == "hit-semantic"
    # The mock echoes the question, so each fresh answer differs from the cached one: 3 disagreements.
    tenant = app.state.gateway.authenticator.authenticate("sk-test")
    assert app.state.gateway.cache.threshold(tenant) == pytest.approx(0.98)
    # A new near-match (0.96 < 0.98) is no longer served from the cache.
    r = await ask(client, app, "Capital of France, please")
    assert r.headers["x-gateway-cache"] == "miss"
    metrics = (await client.get("/metrics")).text
    assert 'cache_spot_checks_total{result="disagree",tenant="t_test"} 3.0' in metrics


async def test_spot_checks_never_delay_or_charge_the_client(client, app, shadow, mock_adapter):
    await ask(client, app, BASE)
    calls_before = mock_adapter.calls
    r = await ask(client, app, PARAPHRASES[0])
    assert r.status_code == 200 and r.json()["usage"]["total_tokens"] == 0  # client got the free cached answer
    assert mock_adapter.calls == calls_before + 1  # one background spot-check call


async def test_agreeing_answers_leave_the_threshold_alone():
    class Cache:
        threshold_overrides: dict = {}

        def threshold(self, tenant):
            return 0.94

    async def fetch(*_):
        return None

    ev = ShadowEvaluator(Cache(), fetch, HashingEmbedder(64), ShadowConfig(min_samples=2))
    for _ in range(5):
        ev._record(Tenant("t"), True)
    assert ev.false_rate("t") == 0.0 and Cache.threshold_overrides == {}


# ------------------------------------------------------------------------- router canary


def always_frontier(embedder_id: str) -> LogisticModel:
    d = 384 + len(FEATURE_NAMES)
    return LogisticModel(np.zeros(d, np.float32), 10.0, np.zeros(d, np.float32), np.ones(d, np.float32),
                         "candidate-test", embedder_id)


def router(canary_percent: float) -> SemanticRouter:
    from gateway.router.router import load_models

    full, feats = load_models("gateway/router/models", "hashing:384")
    return SemanticRouter(
        ProviderRegistry({"mock": MockAdapter()}),
        RoutingConfig(tiers={"small": ["mock/s"], "medium": ["mock/m"], "frontier": ["mock/f"]}),
        model=full, features_model=feats, embedder=BatchingEmbedder(HashingEmbedder(384)),
        embedder_id="hashing:384", embed_timeout_s=1,
        candidate=always_frontier("hashing:384"), canary_percent=canary_percent,
    )


def simple_req() -> ChatCompletionRequest:
    return ChatCompletionRequest(model="auto", messages=[{"role": "user", "content": "Define latency."}])


async def test_canary_traffic_is_routed_by_the_candidate():
    decision = await router(100).route(Tenant("t"), simple_req())
    assert (decision.tier, decision.source) == ("frontier", "canary")


async def test_without_canary_the_candidate_only_shadows():
    r = router(0)
    seen = []
    r.on_canary = lambda stable, cand: seen.append((stable, cand))
    decision = await r.route(Tenant("t"), simple_req())
    assert (decision.tier, decision.source) == ("small", "model")
    assert seen == [("small", "frontier")]  # disagreement recorded for review before promotion


async def test_candidate_for_another_embedder_is_ignored():
    r = SemanticRouter(ProviderRegistry({}), RoutingConfig(), embedder_id="hashing:384",
                       candidate=always_frontier("openai:other:768"), canary_percent=100)
    assert r.candidate is None
