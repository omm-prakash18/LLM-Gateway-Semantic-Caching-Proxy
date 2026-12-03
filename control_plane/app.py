"""Admin API (control plane): tenants, API keys, routing config, cache purge, usage reports.

Every write publishes on ``gw:config-updates`` so all gateway pods reload within milliseconds;
they also reload periodically, so a lost message only delays a change, never loses it.

Run:  uv run uvicorn control_plane.app:create_admin_app --factory --port 8090
Env:  CP_DATABASE_URL (or GW_DATABASE_URL), CP_REDIS_URL (or GW_REDIS_URL), CP_ADMIN_TOKEN
"""

from __future__ import annotations

import hmac
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import asyncpg
import orjson
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from control_plane.db import create_pool, migrate
from control_plane.seed import import_seed
from gateway.auth.pg_store import CHANNEL
from gateway.auth.tenants import hash_api_key
from gateway.security import FailedAuthThrottle, SecurityMiddleware, client_ip

Tier = Literal["small", "medium", "frontier"]
PiiMode = Literal["off", "no_cache", "redact"]


TENANT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
# Path parameters are validated too: tenant ids end up in Redis SCAN patterns (cache purge), where
# "*" or "[" would otherwise match other tenants' keys.
TenantId = Annotated[str, Path(pattern=TENANT_ID_PATTERN)]


class TenantIn(BaseModel):
    id: str = Field(pattern=TENANT_ID_PATTERN)
    name: str = ""
    priority: Literal["interactive", "batch"] = "interactive"
    enabled: bool = True
    rpm: int = Field(600, gt=0)
    tpm: int = Field(1_000_000, gt=0)
    burst_requests: int | None = Field(None, gt=0)
    burst_tokens: int | None = Field(None, gt=0)
    cache_enabled: bool = True
    cache_threshold: float | None = Field(None, ge=0, le=1)
    min_tier: Tier | None = None
    pii_mode: PiiMode | None = None


class TenantPatch(BaseModel):
    name: str | None = None
    priority: Literal["interactive", "batch"] | None = None
    enabled: bool | None = None
    rpm: int | None = Field(None, gt=0)
    tpm: int | None = Field(None, gt=0)
    burst_requests: int | None = Field(None, gt=0)
    burst_tokens: int | None = Field(None, gt=0)
    cache_enabled: bool | None = None
    cache_threshold: float | None = Field(None, ge=0, le=1)
    min_tier: Tier | None = None
    pii_mode: PiiMode | None = None


TENANT_FIELDS = list(TenantIn.model_fields)


async def notify_raw(redis: Redis | None, message: dict[str, Any]) -> None:
    if redis is not None:
        await redis.publish(CHANNEL, orjson.dumps(message))


def require_admin(request: Request) -> None:
    throttle: FailedAuthThrottle = request.app.state.auth_throttle
    client = client_ip(request.headers, request.client.host if request.client else None)
    if wait := throttle.retry_after(client):
        raise HTTPException(
            429, "too many failed admin logins; try again later",
            headers={"Retry-After": str(int(wait) + 1)},
        )
    auth = request.headers.get("authorization", "")
    supplied = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
    expected: str = request.app.state.admin_token
    if not supplied:
        throttle.failure(client)
        raise HTTPException(401, "missing admin token (use 'Authorization: Bearer <token>')")
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        throttle.failure(client)
        raise HTTPException(401, "invalid admin token")
    throttle.success(client)


# Module level on purpose: with postponed annotations FastAPI resolves type hints from module
# globals, so a dependency alias defined inside the factory would be invisible to it.
Admin = Annotated[None, Depends(require_admin)]


def create_admin_app(
    dsn: str | None = None,
    redis_url: str | None = None,
    admin_token: str | None = None,
    *,
    pool: asyncpg.Pool | None = None,
    redis: Redis | None = None,
) -> FastAPI:
    dsn = dsn or os.getenv("CP_DATABASE_URL") or os.getenv("GW_DATABASE_URL")
    redis_url = redis_url or os.getenv("CP_REDIS_URL") or os.getenv("GW_REDIS_URL")
    # Cache entries may live on a separate Redis ("Redis B"); purges must go there.
    cache_redis_url = os.getenv("CP_REDIS_CACHE_URL") or os.getenv("GW_REDIS_CACHE_URL")
    token = admin_token or os.getenv("CP_ADMIN_TOKEN")
    seed_path = os.getenv("CP_SEED_PATH")  # e.g. config/seed.toml: import missing dev tenants/keys
    if not token:
        raise RuntimeError("CP_ADMIN_TOKEN must be set (the admin API is never left open)")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_pool, owns_redis = pool is None, redis is None
        app.state.pool = pool or await create_pool(dsn or "")
        app.state.redis = redis or (Redis.from_url(redis_url) if redis_url else None)
        app.state.cache_redis = Redis.from_url(cache_redis_url) if cache_redis_url else app.state.redis
        await migrate(app.state.pool)
        if seed_path:
            added = await import_seed(app.state.pool, seed_path)
            if any(added.values()):
                await notify_raw(app.state.redis, {"type": "reload"})
        yield
        if owns_pool:
            await app.state.pool.close()
        if app.state.cache_redis is not None and app.state.cache_redis is not app.state.redis:
            await app.state.cache_redis.aclose()
        if owns_redis and app.state.redis is not None:
            await app.state.redis.aclose()

    app = FastAPI(title="LLM Gateway — Admin API", lifespan=lifespan)
    app.state.admin_token = token
    app.state.auth_throttle = FailedAuthThrottle(max_failures=20, window_s=60, lockout_s=60)
    app.add_middleware(SecurityMiddleware, max_body_bytes=1024 * 1024)

    async def notify(request: Request, message: dict[str, Any]) -> None:
        r: Redis | None = request.app.state.redis
        if r is not None:
            await r.publish(CHANNEL, orjson.dumps(message))

    def pg(request: Request) -> asyncpg.Pool:
        return request.app.state.pool

    # ------------------------------------------------------------------ tenants
    @app.post("/admin/tenants", status_code=201)
    async def create_tenant(body: TenantIn, request: Request, _: Admin) -> dict:
        cols = ", ".join(TENANT_FIELDS)
        params = ", ".join(f"${i + 1}" for i in range(len(TENANT_FIELDS)))
        try:
            row = await pg(request).fetchrow(
                f"INSERT INTO tenants ({cols}) VALUES ({params}) RETURNING *",
                *[getattr(body, f) for f in TENANT_FIELDS],
            )
        except asyncpg.UniqueViolationError:
            raise HTTPException(409, f"tenant '{body.id}' already exists") from None
        await notify(request, {"type": "reload"})
        return dict(row)

    @app.get("/admin/tenants")
    async def list_tenants(request: Request, _: Admin) -> list[dict]:
        return [dict(r) for r in await pg(request).fetch("SELECT * FROM tenants ORDER BY id")]

    @app.get("/admin/tenants/{tenant_id}")
    async def get_tenant(tenant_id: TenantId, request: Request, _: Admin) -> dict:
        row = await pg(request).fetchrow("SELECT * FROM tenants WHERE id = $1", tenant_id)
        if row is None:
            raise HTTPException(404, "tenant not found")
        return dict(row)

    @app.patch("/admin/tenants/{tenant_id}")
    async def update_tenant(tenant_id: TenantId, body: TenantPatch, request: Request, _: Admin) -> dict:
        changes = body.model_dump(exclude_unset=True)
        if not changes:
            raise HTTPException(400, "no fields to update")
        sets = ", ".join(f"{k} = ${i + 2}" for i, k in enumerate(changes))
        row = await pg(request).fetchrow(
            f"UPDATE tenants SET {sets}, updated_at = now() WHERE id = $1 RETURNING *",
            tenant_id, *changes.values(),
        )
        if row is None:
            raise HTTPException(404, "tenant not found")
        await notify(request, {"type": "reload"})
        return dict(row)

    # ------------------------------------------------------------------ API keys
    @app.post("/admin/tenants/{tenant_id}/keys", status_code=201)
    async def create_key(tenant_id: TenantId, request: Request, _: Admin) -> dict:
        raw = "sk-gw-" + secrets.token_urlsafe(32)
        key_id = uuid.uuid4()
        try:
            await pg(request).execute(
                "INSERT INTO api_keys (id, tenant_id, key_hash, key_prefix) VALUES ($1, $2, $3, $4)",
                key_id, tenant_id, hash_api_key(raw), raw[:12],
            )
        except asyncpg.ForeignKeyViolationError:
            raise HTTPException(404, "tenant not found") from None
        await notify(request, {"type": "reload"})
        # The plaintext key is returned exactly once and never stored.
        return {"id": str(key_id), "key": raw, "prefix": raw[:12]}

    @app.get("/admin/tenants/{tenant_id}/keys")
    async def list_keys(tenant_id: TenantId, request: Request, _: Admin) -> list[dict]:
        rows = await pg(request).fetch(
            "SELECT id, key_prefix, created_at, revoked_at FROM api_keys WHERE tenant_id = $1 "
            "ORDER BY created_at", tenant_id,
        )
        return [{**dict(r), "id": str(r["id"])} for r in rows]

    @app.delete("/admin/keys/{key_id}")
    async def revoke_key(key_id: uuid.UUID, request: Request, _: Admin) -> dict:
        done = await pg(request).execute(
            "UPDATE api_keys SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL", key_id
        )
        if done.endswith(" 0"):
            raise HTTPException(404, "key not found or already revoked")
        await notify(request, {"type": "reload"})
        return {"revoked": str(key_id)}

    # ------------------------------------------------------------------ gateway config
    @app.put("/admin/config/{name}")
    async def put_config(name: Literal["routing", "fallbacks"], body: dict[str, Any], request: Request,
                         _: Admin) -> dict:
        await pg(request).execute(
            "INSERT INTO gateway_config (key, value) VALUES ($1, $2) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            name, orjson.dumps(body).decode(),
        )
        await notify(request, {"type": "reload"})
        return {name: body}

    @app.get("/admin/config/{name}")
    async def get_config(name: Literal["routing", "fallbacks"], request: Request, _: Admin) -> dict:
        value = await pg(request).fetchval("SELECT value FROM gateway_config WHERE key = $1", name)
        return {name: orjson.loads(value) if value else {}}

    # ------------------------------------------------------------------ cache
    @app.post("/admin/tenants/{tenant_id}/cache/purge")
    async def purge_cache(tenant_id: TenantId, request: Request, _: Admin) -> dict:
        r: Redis | None = request.app.state.cache_redis
        if r is None:
            raise HTTPException(503, "Redis is not configured")
        deleted = 0
        for pattern in (f"ex:{tenant_id}:*", f"sc:{tenant_id}:*"):
            async for key in r.scan_iter(match=pattern, count=1000):
                deleted += await r.delete(key)
        await notify(request, {"type": "purge", "tenant_id": tenant_id})  # pods drop local copies
        return {"tenant_id": tenant_id, "deleted_keys": deleted}

    # ------------------------------------------------------------------ usage
    @app.get("/admin/usage")
    async def usage(
        request: Request,
        _: Admin,
        tenant_id: Annotated[str | None, Query(pattern=TENANT_ID_PATTERN)] = None,
        hours: Annotated[int, Query(ge=1, le=24 * 366)] = 24,
    ) -> dict:
        rows = await pg(request).fetch(
            """
            SELECT served_by, sum(requests)::bigint AS requests, sum(cache_hits)::bigint AS cache_hits,
                   sum(errors)::bigint AS errors, sum(prompt_tokens)::bigint AS prompt_tokens,
                   sum(completion_tokens)::bigint AS completion_tokens,
                   sum(cost_usd)::float8 AS cost_usd,
                   sum(counterfactual_cost_usd)::float8 AS counterfactual_cost_usd
            FROM usage_hourly
            WHERE ($1::text IS NULL OR tenant_id = $1)
              AND hour >= date_trunc('hour', now()) - make_interval(hours => $2)
            GROUP BY served_by ORDER BY requests DESC
            """,
            tenant_id, hours,
        )
        by_target = [dict(r) for r in rows]
        cost = sum(r["cost_usd"] for r in by_target)
        counterfactual = sum(r["counterfactual_cost_usd"] for r in by_target)
        requests = sum(r["requests"] for r in by_target)
        hits = sum(r["cache_hits"] for r in by_target)
        return {
            "tenant_id": tenant_id,
            "hours": hours,
            "requests": requests,
            "cache_hit_rate": round(hits / requests, 4) if requests else 0.0,
            "cost_usd": round(cost, 6),
            "counterfactual_cost_usd": round(counterfactual, 6),
            "savings_pct": round(100 * (1 - cost / counterfactual), 2) if counterfactual else 0.0,
            "by_target": by_target,
        }

    @app.get("/healthz")
    async def healthz(request: Request) -> dict:
        await pg(request).fetchval("SELECT 1")
        return {"status": "ok"}

    return app
