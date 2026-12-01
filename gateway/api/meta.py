"""Health and model-listing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict:
    """Liveness: the process is up and the event loop responds."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """Readiness: at least one provider is configured, so traffic can be served."""
    registry = request.app.state.gateway.registry
    if not registry.adapters:
        return JSONResponse({"status": "no providers configured"}, status_code=503)
    return JSONResponse({"status": "ready", "providers": sorted(registry.adapters)})


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    """Prometheus scrape endpoint."""
    telemetry = request.app.state.gateway.telemetry
    body = generate_latest(telemetry.metrics.registry) if telemetry else b""
    return Response(body, media_type=CONTENT_TYPE_LATEST)


@router.get("/v1/models")
async def list_models(request: Request) -> dict:
    state = request.app.state.gateway
    models = [
        {"id": str(t), "object": "model", "created": 0, "owned_by": t.provider}
        for t in state.registry.list_models()
    ]
    if state.router is not None:  # routed pseudo-models
        models += [
            {"id": m, "object": "model", "created": 0, "owned_by": "gateway-router"}
            for m in ("auto", "auto:small", "auto:medium", "auto:frontier")
        ]
    return {"object": "list", "data": models}
