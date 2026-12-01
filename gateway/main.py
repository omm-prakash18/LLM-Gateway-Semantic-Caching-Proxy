"""Application factory.

Run locally:  uv run uvicorn gateway.main:app --port 8080
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from gateway.api import chat, meta
from gateway.config import Settings, get_settings
from gateway.errors import GatewayError
from gateway.providers.registry import ProviderRegistry
from gateway.service import ChatService


@dataclass
class GatewayState:
    settings: Settings
    registry: ProviderRegistry
    service: ChatService


def create_app(settings: Settings | None = None, registry: ProviderRegistry | None = None) -> FastAPI:
    settings = settings or get_settings()
    registry = registry or ProviderRegistry.from_settings(settings)
    state = GatewayState(settings=settings, registry=registry, service=ChatService(settings, registry))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await registry.aclose()

    app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)
    # State is built eagerly (not in lifespan) so tests and embedded use work without a server.
    app.state.gateway = state

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(_: Request, exc: GatewayError) -> JSONResponse:
        headers = {"Retry-After": str(int(exc.retry_after + 0.999))} if exc.retry_after else None
        return JSONResponse(exc.to_body(), status_code=exc.status_code, headers=headers)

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
