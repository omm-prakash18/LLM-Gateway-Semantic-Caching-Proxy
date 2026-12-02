from __future__ import annotations

import numpy as np
import pytest

from gateway.auth.tenants import Tenant
from gateway.cache.embeddings import BatchingEmbedder, HashingEmbedder
from gateway.errors import InvalidRequestError
from gateway.providers.mock import MockAdapter
from gateway.providers.registry import ProviderRegistry
from gateway.router.classifier import LogisticModel, train_logistic
from gateway.router.features import FEATURE_NAMES, extract_features, heuristic_score
from gateway.router.router import RoutingConfig, SemanticRouter, load_models
from gateway.schemas import ChatCompletionRequest
from tests.conftest import SMALL_KEY

SIMPLE = "What is the capital of France?"
COMPLEX = (
    "Design a distributed rate limiter that handles 1M requests per second across regions. "
    "Explain the data model, failure modes and the trade-offs, then compare it with a "
    "token bucket in Redis and recommend one."
)
CHAT = "/v1/chat/completions"


def req(text: str, model: str = "auto", **kw) -> ChatCompletionRequest:
    return ChatCompletionRequest(model=model, messages=[{"role": "user", "content": text}], **kw)


# ---------------------------------------------------------------------------- features & model


def test_features_capture_complexity_signals():
    f_simple = dict(zip(FEATURE_NAMES, extract_features(req(SIMPLE)), strict=True))
    f_complex = dict(zip(FEATURE_NAMES, extract_features(req(COMPLEX)), strict=True))
    assert f_complex["reasoning_words"] > f_simple["reasoning_words"]
    assert f_simple["simple_words"] > 0
    assert f_complex["log_last_chars"] > f_simple["log_last_chars"]
    code = dict(zip(FEATURE_NAMES, extract_features(req("Fix:\n```python\ndef f(): return 1\n```")), strict=True))
    assert code["has_code_block"] == 1.0


def test_heuristic_orders_simple_below_complex():
    assert heuristic_score(extract_features(req(SIMPLE))) < 0.35
    assert heuristic_score(extract_features(req(COMPLEX))) > 0.70


def test_logistic_training_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1, 0.3, (50, 3)), rng.normal(1, 0.3, (50, 3))])
    y = np.array([0] * 50 + [1] * 50)
    model = train_logistic(X, y, version="t", embedder=None)
    assert ((model.score_batch(X) >= 0.5) == y).mean() == 1.0
    model.save(tmp_path / "m.npz")
    loaded = LogisticModel.load(tmp_path / "m.npz")
    assert loaded.score(X[0]) == pytest.approx(model.score(X[0]), abs=1e-6)
    assert loaded.embedder is None and loaded.version == "t"


# ---------------------------------------------------------------------------- router


@pytest.fixture
def router_registry():
    return ProviderRegistry({"mock": MockAdapter(), "mockb": MockAdapter("mockb")})


@pytest.fixture
def routing_config():
    return RoutingConfig(
        tiers={"small": ["vllm/x", "mock/small-8b"], "medium": ["mockb/medium"], "frontier": ["mockb/frontier"]},
        max_context={"small": 50, "medium": 100_000},
    )


def make_router(registry, config, embedder_id="hashing:384"):
    full, feats = load_models("gateway/router/models", embedder_id)
    return SemanticRouter(
        registry, config, model=full, features_model=feats,
        embedder=BatchingEmbedder(HashingEmbedder(384)), embedder_id=embedder_id, embed_timeout_s=1,
    )


async def test_trained_model_routes_simple_small_and_complex_frontier(router_registry, routing_config):
    router = make_router(router_registry, routing_config)
    simple = await router.route(Tenant("t"), req(SIMPLE))
    complex_ = await router.route(Tenant("t"), req(COMPLEX))
    assert (simple.tier, simple.source) == ("small", "model")
    assert complex_.tier == "frontier"
    assert [str(t) for t in simple.chain] == ["mock/small-8b", "mockb/medium", "mockb/frontier"]
    assert [str(t) for t in complex_.chain] == ["mockb/frontier"]  # never falls back downward


async def test_embedder_mismatch_falls_back_to_features_model(router_registry, routing_config):
    router = make_router(router_registry, routing_config, embedder_id="openai:other-model:768")
    decision = await router.route(Tenant("t"), req(SIMPLE))
    assert decision.source == "features_model" and decision.tier == "small"


async def test_forced_tier_min_tier_and_context_guard(router_registry, routing_config):
    router = make_router(router_registry, routing_config)
    forced = await router.route(Tenant("t"), req(SIMPLE, model="auto:medium"))
    assert (forced.tier, forced.source, forced.score) == ("medium", "forced", None)

    premium = await router.route(Tenant("t", min_tier="medium"), req(SIMPLE))
    assert premium.tier == "medium" and "tenant_min_tier" in premium.reasons

    long_simple = await router.route(Tenant("t"), req("What is the capital of France? " * 20))
    assert long_simple.tier == "medium" and "context_length" in long_simple.reasons

    with pytest.raises(InvalidRequestError):
        await router.route(Tenant("t"), req(SIMPLE, model="auto:huge"))


# ---------------------------------------------------------------------------- through the API


async def test_auto_routes_through_the_api(client):
    simple = await client.post(CHAT, json=req(SIMPLE).model_dump(exclude_none=True))
    assert simple.headers["x-gateway-target"] == "mock/small-8b"
    assert simple.headers["x-gateway-route"].startswith("tier=small;score=")

    complex_ = await client.post(CHAT, json=req(COMPLEX).model_dump(exclude_none=True))
    assert complex_.headers["x-gateway-target"] == "mockb/frontier"
    assert "tier=frontier" in complex_.headers["x-gateway-route"]


async def test_small_tier_outage_falls_back_up_not_down(client, mock_adapter):
    mock_adapter.fail_status = 503  # the whole small tier is down
    r = await client.post(CHAT, json=req(SIMPLE).model_dump(exclude_none=True), headers={"cache-control": "no-store"})
    assert r.status_code == 200
    assert r.headers["x-gateway-target"] == "mockb/medium"


async def test_tenant_min_tier_via_api(client, config_store):
    config_store.add_tenant(Tenant("t_premium", min_tier="frontier"), "sk-premium")
    r = await client.post(
        CHAT, json=req(SIMPLE).model_dump(exclude_none=True), headers={"authorization": "Bearer sk-premium"}
    )
    assert r.headers["x-gateway-target"] == "mockb/frontier"


async def test_routing_disabled_rejects_auto(app, client):
    app.state.gateway.service.router = None
    r = await client.post(CHAT, json=req(SIMPLE).model_dump(exclude_none=True), headers={"authorization": f"Bearer {SMALL_KEY}"})
    assert r.status_code == 400


def test_each_embedder_gets_its_own_full_model():
    local, _ = load_models("gateway/router/models", "hashing:384")
    docker, _ = load_models("gateway/router/models", "openai:hashing:384")
    unknown, feats = load_models("gateway/router/models", "openai:some-other-model:768")
    assert local.embedder == "hashing:384"
    assert docker.embedder == "openai:hashing:384"
    assert unknown is None and feats is not None  # never a model trained on different vectors
