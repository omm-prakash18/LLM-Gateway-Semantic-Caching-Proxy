"""Control plane + metering against real Postgres and Redis. Skipped when they aren't reachable.

Start them with:  docker compose -f deploy/docker-compose.yml up -d redis postgres
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import asyncpg
import httpx
import pytest
from redis.asyncio import Redis

from control_plane.app import create_admin_app
from control_plane.db import migrate
from gateway.config import Settings
from gateway.main import create_app
from gateway.providers.mock import MockAdapter
from gateway.providers.registry import ProviderRegistry
from gateway.telemetry.pricing import Price, PriceBook
from workers.metering import MeteringWorker

PG_ADMIN = os.getenv("PG_ADMIN_URL", "postgresql://gateway:gateway@127.0.0.1:5432/postgres")
REDIS_URL = os.getenv("REDIS_STACK_URL", "redis://127.0.0.1:6379/0")
TOKEN = "test-admin-token"
CHAT = "/v1/chat/completions"


@pytest.fixture
async def pg_dsn():
    try:
        admin = await asyncpg.connect(PG_ADMIN, timeout=2)
    except Exception:
        pytest.skip(f"no Postgres at {PG_ADMIN}")
    name = f"test_{uuid.uuid4().hex[:10]}"
    await admin.execute(f"CREATE DATABASE {name}")
    try:
        yield PG_ADMIN.rsplit("/", 1)[0] + f"/{name}"
    finally:
        await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
        await admin.close()


@pytest.fixture
async def redis():
    client = Redis.from_url(REDIS_URL, socket_connect_timeout=0.3)
    try:
        await client.ping()
    except Exception:
        pytest.skip(f"no Redis at {REDIS_URL}")
    yield client
    await client.aclose()


@pytest.fixture
async def pool(pg_dsn):
    p = await asyncpg.create_pool(pg_dsn, min_size=1, max_size=4)
    yield p
    await p.close()


@pytest.fixture
async def admin(pool, redis):
    app = create_admin_app(admin_token=TOKEN, pool=pool, redis=redis)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://admin",
            headers={"authorization": f"Bearer {TOKEN}"},
        ) as c:
            yield c


@pytest.fixture
async def gateway(pg_dsn, admin):  # admin first: it runs the migrations
    stream = f"usage-test-{uuid.uuid4().hex[:8]}"
    settings = Settings(
        _env_file=None, database_url=pg_dsn, redis_url=REDIS_URL, vector_store="memory",
        usage_stream=stream, config_reload_interval_s=3600,  # prove pub/sub, not polling, did it
    )
    app = create_app(settings, ProviderRegistry({"mock": MockAdapter()}))
    app.state.gateway.telemetry.prices = PriceBook(
        {"mock/small-8b": Price(0.05, 0.1), "mock/*": Price(4, 20)}, baseline="mock/frontier"
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            c.app = app  # type: ignore[attr-defined]
            c.stream_name = stream  # type: ignore[attr-defined]
            yield c


async def wait_for_status(gw, key: str, expected: int, timeout: float = 2.0) -> float:
    started = time.perf_counter()
    while True:
        r = await gw.post(
            CHAT, json={"model": "mock/echo", "messages": [{"role": "user", "content": "hi"}]},
            headers={"authorization": f"Bearer {key}", "cache-control": "no-store"},
        )
        if r.status_code == expected:
            return time.perf_counter() - started
        if time.perf_counter() - started > timeout:
            raise AssertionError(f"expected {expected}, still {r.status_code}: {r.text}")
        await asyncio.sleep(0.02)


async def test_migrations_are_idempotent(pool):
    assert await migrate(pool) == ["001_init", "002_pii_mode", "003_bigint_limits"]
    assert await migrate(pool) == []


async def test_admin_requires_token(admin):
    r = await admin.get("/admin/tenants", headers={"authorization": "Bearer wrong"})
    assert r.status_code == 401


async def test_tenant_and_key_changes_reach_the_gateway_within_a_second(admin, gateway):
    r = await admin.post("/admin/tenants", json={"id": "acme", "rpm": 100, "tpm": 100000})
    assert r.status_code == 201
    assert (await admin.post("/admin/tenants", json={"id": "acme"})).status_code == 409

    created = (await admin.post("/admin/tenants/acme/keys")).json()
    assert created["key"].startswith("sk-gw-") and created["prefix"] == created["key"][:12]
    assert await wait_for_status(gateway, created["key"], 200) < 1.0

    # disabling the tenant and revoking the key also apply live
    await admin.patch("/admin/tenants/acme", json={"enabled": False})
    assert await wait_for_status(gateway, created["key"], 403) < 1.0
    await admin.patch("/admin/tenants/acme", json={"enabled": True})
    await wait_for_status(gateway, created["key"], 200)
    await admin.delete(f"/admin/keys/{created['id']}")
    assert await wait_for_status(gateway, created["key"], 401) < 1.0
    keys = (await admin.get("/admin/tenants/acme/keys")).json()
    assert keys[0]["revoked_at"] is not None and "key" not in keys[0]


async def test_routing_config_hot_reload(admin, gateway):
    await admin.post("/admin/tenants", json={"id": "router-co"})
    key = (await admin.post("/admin/tenants/router-co/keys")).json()["key"]
    await admin.put("/admin/config/routing", json={"tiers": {"small": ["mock/small-8b"], "frontier": ["mock/frontier"]}})
    await wait_for_status(gateway, key, 200)
    for _ in range(50):
        r = await gateway.post(
            CHAT, json={"model": "auto", "messages": [{"role": "user", "content": "What is the capital of Peru?"}]},
            headers={"authorization": f"Bearer {key}", "cache-control": "no-store"},
        )
        if r.status_code == 200:
            break
        await asyncio.sleep(0.02)
    assert r.headers["x-gateway-target"] == "mock/small-8b"


async def test_metering_pipeline_is_idempotent_and_reports_savings(admin, gateway, redis, pool):
    await admin.post("/admin/tenants", json={"id": "meter-co"})
    await admin.put("/admin/config/routing", json={"tiers": {"small": ["mock/small-8b"], "frontier": ["mock/frontier"]}})
    key = (await admin.post("/admin/tenants/meter-co/keys")).json()["key"]
    await wait_for_status(gateway, key, 200)
    headers = {"authorization": f"Bearer {key}"}
    q = {"model": "auto", "messages": [{"role": "user", "content": "Define latency."}]}
    for _ in range(3):  # 1 miss routed to the 8B tier + 2 exact cache hits
        await gateway.post(CHAT, json=q, headers=headers)
        await gateway.app.state.gateway.service.drain()
    await gateway.app.state.gateway.telemetry.sink.flush()

    worker = MeteringWorker(redis, pool, stream=gateway.stream_name, block_ms=10)
    await worker.ensure_group()
    handled = await worker.run_once()
    assert handled >= 4  # wait_for_status request + 3 above

    # Redelivery (e.g. a crash before XACK) must not double count.
    entries = await redis.xrange(gateway.stream_name)
    for _, fields in entries:
        await redis.xadd(gateway.stream_name, fields)
    await worker.run_once()
    assert await pool.fetchval("SELECT count(*) FROM usage_events WHERE tenant_id = 'meter-co'") == handled

    usage = (await admin.get("/admin/usage", params={"tenant_id": "meter-co"})).json()
    assert usage["requests"] == handled
    statuses = [r["cache_status"] for r in await pool.fetch("SELECT cache_status FROM usage_events ORDER BY ts")]
    assert usage["cache_hit_rate"] > 0, statuses
    assert usage["savings_pct"] > 40
    await redis.delete(gateway.stream_name)


async def test_cache_purge_deletes_tenant_entries(admin, redis):
    await redis.set("ex:purge-co:abc", b"x")
    await redis.set("ex:other-co:abc", b"y")
    r = await admin.post("/admin/tenants/purge-co/cache/purge")
    assert r.json()["deleted_keys"] == 1
    assert await redis.get("ex:other-co:abc") == b"y"
    await redis.delete("ex:other-co:abc")


async def test_seed_import_is_idempotent_and_never_overwrites(pool):
    from control_plane.seed import import_seed

    await migrate(pool)
    first = await import_seed(pool, "config/seed.toml")
    assert first["tenants"] >= 3 and first["keys"] >= 3
    await pool.execute("UPDATE tenants SET rpm = 42 WHERE id = 't_demo'")
    second = await import_seed(pool, "config/seed.toml")
    assert second == {"tenants": 0, "keys": 0, "config": 0}
    assert await pool.fetchval("SELECT rpm FROM tenants WHERE id = 't_demo'") == 42
