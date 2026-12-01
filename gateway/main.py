"""Application factory: builds every component once and wires them together.

Run locally:  uv run uvicorn gateway.main:app --port 8080
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from gateway.api import chat, meta
from gateway.auth.keys import Authenticator
from gateway.auth.tenants import ConfigStore, StaticConfigStore
from gateway.config import Settings, get_settings
from gateway.errors import GatewayError
from gateway.providers.registry import ProviderRegistry
from gateway.ratelimit.limiter import FailoverRateLimiter, LocalRateLimiter, RateLimiter, RedisRateLimiter
from gateway.resilience.circuit_breaker import BreakerConfig, BreakerRegistry
from gateway.resilience.fallback import ResilienceConfig, ResilientCaller
from gateway.resilience.retry import RetryBudget
from gateway.resilience.sync import BreakerSync
from gateway.service import ChatService

log = logging.getLogger(__name__)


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


def build_state(
    settings: Settings,
    *,
    registry: ProviderRegistry | None = None,
    config_store: ConfigStore | None = None,
    redis: Redis | None = None,
) -> GatewayState:
    registry = registry or ProviderRegistry.from_settings(settings)

    if config_store is None:
        seed = Path(settings.seed_config_path)
        config_store = StaticConfigStore.from_toml(seed) if seed.exists() else StaticConfigStore()

    if redis is None and settings.redis_url:
        redis = Redis.from_url(
            settings.redis_url,
            socket_timeout=settings.redis_socket_timeout_s,
            socket_connect_timeout=settings.redis_connect_timeout_s,
        )

    local = LocalRateLimiter(divisor=settings.gateway_pods)
    limiter: RateLimiter = (
        FailoverRateLimiter(RedisRateLimiter(redis), local) if redis is not None else local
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
    service = ChatService(settings, registry, config_store, limiter, caller)
    return GatewayState(
        settings=settings,
        registry=registry,
        config_store=config_store,
        authenticator=Authenticator(config_store, ttl_s=settings.auth_cache_ttl_s),
        limiter=limiter,
        breakers=breakers,
        service=service,
        redis=redis,
        breaker_sync=BreakerSync(redis, breakers) if redis is not None else None,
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
        if state.breaker_sync:
            state.breaker_sync.start()
        yield
        if state.breaker_sync:
            await state.breaker_sync.stop()
        await state.service.aclose()
        await state.registry.aclose()
        if state.redis is not None:
            await state.redis.aclose()

    app = FastAPI(title="LLM Gateway", version="0.2.0", lifespan=lifespan)
    # State is built eagerly (not in lifespan) so tests and embedded use work without a server.
    app.state.gateway = state

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(_: Request, exc: GatewayError) -> JSONResponse:
        headers = dict(exc.headers)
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
    return app


app = create_app()
