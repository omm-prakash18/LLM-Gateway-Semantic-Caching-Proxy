"""POST /v1/explain: what a chat request would do, without calling a model.

Takes the same body as /v1/chat/completions and answers with the cache lookup, the routing
decision (for model="auto") and the ordered target chain. Nothing is stored in the cache and no
tokens are charged, but the call counts against the tenant's requests-per-minute limit.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.api.chat import current_tenant, request_id_for, wants_cache_bypass
from gateway.auth.tenants import Tenant
from gateway.schemas import ChatCompletionRequest

router = APIRouter()


@router.post("/v1/explain")
async def explain(
    body: ChatCompletionRequest, request: Request, tenant: Annotated[Tenant, Depends(current_tenant)]
) -> JSONResponse:
    state = request.app.state.gateway
    rid = request_id_for(request)
    result = await state.service.explain(body, tenant, bypass_cache=wants_cache_bypass(request))
    headers = {**result.rate_limit.headers(tenant), "x-request-id": rid, "cache-control": "no-store"}
    return JSONResponse(result.to_body(), headers=headers)
