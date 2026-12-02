"""Postgres-backed ConfigStore for the gateway.

The request path only ever reads an in-memory snapshot (dict lookups), exactly like the TOML store.
The snapshot is refreshed:
- immediately when the admin API publishes on ``gw:config-updates`` (Redis pub/sub), and
- every ``reload_interval_s`` as a safety net for missed messages or a Redis outage.

If Postgres is down, the last good snapshot keeps serving traffic.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import asyncpg
import orjson
from redis.asyncio import Redis

from gateway.auth.tenants import RateLimitPolicy, Tenant

log = logging.getLogger(__name__)

CHANNEL = "gw:config-updates"


def tenant_from_row(row: asyncpg.Record) -> Tenant:
    return Tenant(
        id=row["id"],
        name=row["name"],
        priority=row["priority"],
        enabled=row["enabled"],
        cache_enabled=row["cache_enabled"],
        cache_threshold=row["cache_threshold"],
        min_tier=row["min_tier"],
        pii_mode=row["pii_mode"],
        limits=RateLimitPolicy(
            rpm=row["rpm"], tpm=row["tpm"],
            burst_requests=row["burst_requests"], burst_tokens=row["burst_tokens"],
        ),
    )


class PostgresConfigStore:
    def __init__(
        self,
        dsn: str | None,
        redis: Redis | None = None,
        *,
        pool: asyncpg.Pool | None = None,
        reload_interval_s: float = 60.0,
    ) -> None:
        self.dsn = dsn
        self.redis = redis
        self.pool = pool
        self._owns_pool = pool is None
        self.reload_interval_s = reload_interval_s
        self._tenants: dict[str, Tenant] = {}
        self._keys: dict[str, str] = {}
        self._fallbacks: dict[str, list[str]] = {}
        self._routing: dict[str, Any] = {}
        self.version = 0
        self.on_reload: list[Callable[[], None]] = []
        self.on_purge: list[Callable[[str], Awaitable[None] | None]] = []
        self._tasks: list[asyncio.Task[None]] = []

    # -- ConfigStore (sync, in-memory) ---------------------------------------------------------
    def tenant_by_key_hash(self, key_hash: str) -> Tenant | None:
        tenant_id = self._keys.get(key_hash)
        return self._tenants.get(tenant_id) if tenant_id else None

    def fallbacks(self, model: str) -> list[str]:
        return list(self._fallbacks.get(model, []))

    def routing(self) -> dict[str, Any]:
        return dict(self._routing)

    # -- loading ---------------------------------------------------------------------------------
    async def load(self) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            tenant_rows = await conn.fetch("SELECT * FROM tenants")
            key_rows = await conn.fetch("SELECT key_hash, tenant_id FROM api_keys WHERE revoked_at IS NULL")
            cfg_rows = await conn.fetch("SELECT key, value FROM gateway_config")
        cfg = {r["key"]: orjson.loads(r["value"]) for r in cfg_rows}
        # Build everything first, then swap references: readers never see a half-built snapshot.
        self._tenants = {r["id"]: tenant_from_row(r) for r in tenant_rows}
        self._keys = {r["key_hash"]: r["tenant_id"] for r in key_rows}
        self._fallbacks = {k: list(v) for k, v in cfg.get("fallbacks", {}).items()}
        self._routing = cfg.get("routing", {})
        self.version += 1
        for callback in self.on_reload:
            callback()

    async def _safe_load(self) -> None:
        try:
            await self.load()
        except Exception as exc:
            log.warning("config reload failed, keeping previous snapshot: %s", exc)

    async def _periodic(self) -> None:
        while True:
            await asyncio.sleep(self.reload_interval_s)
            await self._safe_load()

    async def handle(self, raw: bytes | str) -> None:
        msg = orjson.loads(raw)
        if msg.get("type") == "reload":
            await self._safe_load()
        elif msg.get("type") == "purge" and msg.get("tenant_id"):
            for callback in self.on_purge:
                result = callback(msg["tenant_id"])
                if inspect.isawaitable(result):
                    await result

    async def _subscribe(self):
        assert self.redis is not None
        pubsub = self.redis.pubsub()
        await pubsub.subscribe(CHANNEL)
        return pubsub

    async def _listen(self, pubsub) -> None:
        while True:
            try:
                if pubsub is None:
                    pubsub = await self._subscribe()
                    await self._safe_load()  # catch up on anything missed while disconnected
                async for message in pubsub.listen():
                    if message.get("type") == "message":
                        await self.handle(message["data"])
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("config listener disconnected: %s", exc)
                pubsub = None
                await asyncio.sleep(5)

    async def start(self) -> None:
        if self.pool is None:
            assert self.dsn, "dsn or pool required"
            self.pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=4, command_timeout=10)
        # Subscribe BEFORE the initial load, so no change can slip in between the two.
        pubsub = None
        if self.redis is not None:
            try:
                pubsub = await self._subscribe()
            except Exception as exc:
                log.warning("config pub/sub unavailable (%s); relying on periodic reload", exc)
        await self.load()  # fail fast at startup if the control plane is unreachable
        loop = asyncio.get_running_loop()
        self._tasks.append(loop.create_task(self._periodic()))
        if self.redis is not None:
            self._tasks.append(loop.create_task(self._listen(pubsub)))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        if self._owns_pool and self.pool is not None:
            await self.pool.close()
