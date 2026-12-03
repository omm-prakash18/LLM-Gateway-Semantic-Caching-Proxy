"""Application factory: builds every component once and wires them together.

Run locally:  uv run uvicorn gateway.main:app --port 8080
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.sdk.trace import TracerProvider
from redis.asyncio import BlockingConnectionPool, Redis
from starlette.types import Scope

from gateway.api import chat, explain, meta
from gateway.auth.keys import Authenticator
from gateway.auth.pg_store import PostgresConfigStore
from gateway.auth.tenants import ConfigStore, StaticConfigStore
from gateway.cache.embeddings import BatchingEmbedder, Embedder, HashingEmbedder, OpenAICompatibleEmbedder
from gateway.cache.exact import ExactCache
from gateway.cache.keys import CachePolicy
from gateway.cache.semantic_cache import CacheConfig, SemanticCache
from gateway.cache.shadow import ShadowConfig, ShadowEvaluator
from gateway.cache.vector_store import InMemoryVectorStore, RedisVectorStore, VectorStore
from gateway.config import Settings, get_settings
from gateway.errors import GatewayError
from gateway.providers.registry import ProviderRegistry
from gateway.providers.vllm_pool import VLLMPoolAdapter
from gateway.ratelimit.limiter import (
    FailoverRateLimiter,
    LeasingRateLimiter,
    LocalRateLimiter,
    RateLimiter,
    RedisRateLimiter,
)
from gateway.resilience.circuit_breaker import BreakerConfig, BreakerRegistry
from gateway.resilience.fallback import ResilienceConfig, ResilientCaller
from gateway.resilience.retry import RetryBudget
from gateway.resilience.sync import BreakerSync
from gateway.router.router import RoutingConfig, SemanticRouter, load_candidate, load_models
from gateway.security import SecurityMiddleware
from gateway.service import ChatService
from gateway.telemetry.metrics import Metrics
from gateway.telemetry.pricing import PriceBook
from gateway.telemetry.recorder import Telemetry
from gateway.telemetry.tracing import build_tracing
from gateway.telemetry.usage import NullSink, RedisStreamSink

log = logging.getLogger(__name__)

UI_DIR = Path(__file__).parent / "ui"
# The page loads only its own files (plus Google Fonts) and talks only to this gateway.
UI_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)


class UIStaticFiles(StaticFiles):
    """Static files for the web UI, with security headers on every response."""

    async def get_response(self, path: str, scope: Scope):
        response = await super().get_response(path, scope)
        response.headers.setdefault("Content-Security-Policy", UI_CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        # Asset names aren't content-hashed, so make browsers revalidate (cheap: ETag -> 304)
        # instead of guessing a cache lifetime and showing an old page after a deploy.
        response.headers.setdefault("Cache-Control", "no-cache")
        return response


@dataclass
class GatewayState:
    settings: Settings
    registry: ProviderRegistry
    config_store: ConfigStore
    authenticator: Authenticator
    limiter: RateLimiter
    breakers: BreakerRegistry
    service: ChatService
    redis: Redis | None = None
    breaker_sync: BreakerSync | None = None
    cache: SemanticCache | None = None
    router: SemanticRouter | None = None
    cache_redis: Redis | None = None
    telemetry: Telemetry | None = None
    tracer_provider: TracerProvider | None = None


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "openai":
        if not settings.embedding_base_url:
            raise ValueError("GW_EMBEDDING_BASE_URL is required for embedding_backend=openai")
        client = httpx.AsyncClient(
            base_url=settings.embedding_base_url.rstrip("/") + "/",
            timeout=httpx.Timeout(1.0, connect=0.5),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        key = settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else None
        return OpenAICompatibleEmbedder(
            client, model=settings.embedding_model, dim=settings.embedding_dim, api_key=key
        )
    return HashingEmbedder(settings.embedding_dim)


def build_cache(settings: Settings, redis: Redis | None) -> SemanticCache | None:
    if not settings.cache_enabled:
        return None
    exact = ExactCache(redis, l1_size=settings.cache_l1_size)
    vectors: VectorStore | None = None
    embedder: BatchingEmbedder | None = None
    if settings.vector_store != "off":
        embedder = BatchingEmbedder(
            build_embedder(settings),
            max_batch=settings.embedding_batch_size,
            max_wait_s=settings.embedding_batch_wait_ms / 1000,
        )
        use_redis = settings.vector_store == "redis" or (settings.vector_store == "auto" and redis)
        vectors = (
            RedisVectorStore(redis, dim=settings.embedding_dim)
            if use_redis and redis is not None
            else InMemoryVectorStore()
        )
    return SemanticCache(
        exact,
        vectors,
        embedder,
        CacheConfig(
            similarity_threshold=settings.cache_similarity_threshold,
            ttl_s=settings.cache_ttl_s,
            embed_timeout_s=settings.cache_embed_timeout_ms / 1000,
            search_timeout_s=settings.cache_search_timeout_ms / 1000,
            policy=CachePolicy(max_temperature=settings.cache_max_temperature),
        ),
    )


async def init_cache(cache: SemanticCache | None) -> None:
    """Create the Redis vector index; fall back to in-memory vectors if Redis can't provide one."""
    if cache is None or not isinstance(cache.vectors, RedisVectorStore):
        return
    try:
        await cache.vectors.ensure_index()
    except Exception as exc:
        log.warning("Redis vector search unavailable (%s); using in-memory vector store", exc)
        cache.vectors = InMemoryVectorStore()


def _shared_limiter(settings: Settings, redis: Redis) -> RedisRateLimiter | LeasingRateLimiter:
    exact = RedisRateLimiter(redis)
    if settings.ratelimit_lease_min_rpm <= 0:
        return exact
    return LeasingRateLimiter(exact, min_rpm=settings.ratelimit_lease_min_rpm)


def build_router(
    settings: Settings,
    registry: ProviderRegistry,
    config_store: ConfigStore,
    cache: SemanticCache | None,
) -> SemanticRouter | None:
    if not settings.router_enabled:
        return None
    config = RoutingConfig.from_dict(config_store.routing())
    full, features = load_models(settings.router_model_dir, settings.embedder_id)
    candidate = load_candidate(settings.router_model_dir, settings.embedder_id)
    return SemanticRouter(
        registry,
        config,
        model=full,
        features_model=features,
        embedder=cache.embedder if cache is not None else None,
        embedder_id=settings.embedder_id,
        embed_timeout_s=settings.cache_embed_timeout_ms / 1000,
        candidate=candidate,
        canary_percent=settings.router_canary_percent,
    )


def build_state(
    settings: Settings,
    *,
    registry: ProviderRegistry | None = None,
    config_store: ConfigStore | None = None,
    redis: Redis | None = None,
) -> GatewayState:
    registry = registry or ProviderRegistry.from_settings(settings)

    built_redis = redis is None and bool(settings.redis_url)  # injected clients (tests) are reused
    if built_redis:
        redis = Redis(
            connection_pool=BlockingConnectionPool.from_url(
                settings.redis_url,
                max_connections=settings.redis_max_connections,
                timeout=settings.redis_pool_wait_s,
                socket_timeout=settings.redis_socket_timeout_s,
                socket_connect_timeout=settings.redis_connect_timeout_s,
            )
        )

    if config_store is None:
        if settings.database_url:
            # Pub/sub needs a connection without the short hot-path socket timeout.
            sub = Redis.from_url(settings.redis_url) if settings.redis_url else None
            config_store = PostgresConfigStore(
                settings.database_url, sub, reload_interval_s=settings.config_reload_interval_s
            )
        else:
            seed = Path(settings.seed_config_path)
            config_store = StaticConfigStore.from_toml(seed) if seed.exists() else StaticConfigStore()

    local = LocalRateLimiter(divisor=settings.gateway_pods)
    limiter: RateLimiter = (
        FailoverRateLimiter(_shared_limiter(settings, redis), local) if redis is not None else local
    )

    breakers = BreakerRegistry(
        BreakerConfig(
            consecutive_failures=settings.breaker_consecutive_failures,
            failure_rate=settings.breaker_failure_rate,
            min_requests=settings.breaker_min_requests,
            base_cooldown_s=settings.breaker_base_cooldown_s,
            max_cooldown_s=settings.breaker_max_cooldown_s,
        )
    )
    caller = ResilientCaller(
        registry,
        breakers,
        RetryBudget(settings.retry_budget_ratio),
        ResilienceConfig(
            max_attempts=settings.max_attempts,
            interactive_queue_wait_s=settings.interactive_queue_wait_s,
            batch_queue_wait_s=settings.batch_queue_wait_s,
        ),
        timeout_s=settings.upstream_timeout_s,
    )
    cache_redis = redis
    if built_redis:
        cache_redis = Redis(
            connection_pool=BlockingConnectionPool.from_url(
                settings.redis_cache_url or settings.redis_url,
                max_connections=settings.redis_max_connections,
                timeout=settings.redis_pool_wait_s,
                socket_timeout=settings.redis_cache_socket_timeout_s,
                socket_connect_timeout=settings.redis_connect_timeout_s,
            )
        )
    cache = build_cache(settings, cache_redis)
    router = build_router(settings, registry, config_store, cache)
    metrics = Metrics(max_tenants=settings.metrics_max_tenants)
    metrics.watch_breakers(breakers.snapshot)
    telemetry = Telemetry(
        metrics,
        PriceBook.from_toml(settings.pricing_path),
        RedisStreamSink(redis, stream=settings.usage_stream) if redis is not None else NullSink(),
    )
    metrics.usage_dropped.set_function(lambda: float(getattr(telemetry.sink, "dropped", 0)))
    tracer, tracer_provider = build_tracing(settings)
    service = ChatService(
        settings, registry, config_store, limiter, caller, cache, router, telemetry, tracer
    )
    authenticator = Authenticator(config_store, ttl_s=settings.auth_cache_ttl_s)

    if router is not None and router.candidate is not None:
        router.on_canary = lambda stable, cand: metrics.router_canary.labels(stable, cand).inc()

    if cache is not None and cache.embedder is not None and settings.cache_shadow_rate > 0:
        def on_spot_check(tenant_id: str, agree: bool, similarity: float) -> None:
            label = metrics.tenant_label(tenant_id)
            metrics.cache_spot_checks.labels(label, "agree" if agree else "disagree").inc()
            override = cache.threshold_overrides.get(tenant_id)
            if override is not None:
                metrics.cache_threshold.labels(label).set(override)

        service.shadow = ShadowEvaluator(
            cache,
            service.shadow_fetch,
            cache.embedder.inner,
            ShadowConfig(
                sample_rate=settings.cache_shadow_rate,
                agreement=settings.cache_shadow_agreement,
                max_false_rate=settings.cache_shadow_max_false_rate,
                min_samples=settings.cache_shadow_min_samples,
            ),
            on_result=on_spot_check,
        )

    if isinstance(config_store, PostgresConfigStore):
        store = config_store

        def on_reload() -> None:
            authenticator.invalidate()  # revoked keys / disabled tenants take effect now
            if router is not None:
                router.update_config(store.routing())

        store.on_reload.append(on_reload)
        if cache is not None:
            store.on_purge.append(cache.purge_local)

    return GatewayState(
        settings=settings,
        registry=registry,
        config_store=config_store,
        authenticator=authenticator,
        limiter=limiter,
        breakers=breakers,
        service=service,
        redis=redis,
        cache_redis=cache_redis if cache_redis is not redis else None,
        breaker_sync=BreakerSync(redis, breakers) if redis is not None else None,
        cache=cache,
        router=router,
        telemetry=telemetry,
        tracer_provider=tracer_provider,
    )


def create_app(
    settings: Settings | None = None,
    registry: ProviderRegistry | None = None,
    *,
    config_store: ConfigStore | None = None,
    redis: Redis | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    state = build_state(settings, registry=registry, config_store=config_store, redis=redis)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if isinstance(state.config_store, PostgresConfigStore):
            await state.config_store.start()
        await init_cache(state.cache)
        vllm = state.registry.adapters.get("vllm")
        if isinstance(vllm, VLLMPoolAdapter) and settings.vllm_metrics_poll_s > 0:
            vllm.start_polling(settings.vllm_metrics_poll_s)
        if state.breaker_sync:
            state.breaker_sync.start()
        yield
        if state.breaker_sync:
            await state.breaker_sync.stop()
        await state.service.aclose()
        if hasattr(state.limiter, "aclose"):
            await state.limiter.aclose()
        if state.cache is not None:
            await state.cache.exact.aclose()
        if state.telemetry is not None:
            await state.telemetry.sink.aclose()
        await state.registry.aclose()
        if state.cache is not None and state.cache.embedder is not None:
            await state.cache.embedder.aclose()
        if isinstance(state.config_store, PostgresConfigStore):
            await state.config_store.stop()
            if state.config_store.redis is not None:
                await state.config_store.redis.aclose()
        if state.tracer_provider is not None:
            state.tracer_provider.shutdown()  # flush buffered spans
        if state.cache_redis is not None:
            await state.cache_redis.aclose()
        if state.redis is not None:
            await state.redis.aclose()

    app = FastAPI(title="LLM Gateway", version="0.5.0", lifespan=lifespan)
    # State is built eagerly (not in lifespan) so tests and embedded use work without a server.
    app.state.gateway = state
    app.add_middleware(SecurityMiddleware, max_body_bytes=settings.max_request_bytes)

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
        headers = dict(exc.headers)
        if request_id := getattr(request.state, "request_id", None):
            headers["x-request-id"] = request_id
        if exc.retry_after:
            headers["Retry-After"] = str(int(exc.retry_after + 0.999))
        return JSONResponse(exc.to_body(), status_code=exc.status_code, headers=headers or None)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        # OpenAI returns 400 (not FastAPI's default 422) for malformed requests.
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        msg = first.get("msg", "invalid request")
        message = f"{loc}: {msg}" if loc else msg
        return JSONResponse(
            {"error": {"message": message, "type": "invalid_request_error", "code": None}},
            status_code=400,
        )

    app.include_router(meta.router)
    app.include_router(chat.router)
    app.include_router(explain.router)

    if settings.ui_enabled and UI_DIR.is_dir():
        app.mount("/ui", UIStaticFiles(directory=UI_DIR, html=True), name="ui")

        @app.get("/", include_in_schema=False)
        async def root() -> RedirectResponse:
            return RedirectResponse("/ui/")

    return app


app = create_app()
