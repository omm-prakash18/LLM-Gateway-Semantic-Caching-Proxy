"""Import config/seed.toml into Postgres at admin-API startup (idempotent, never overwrites).

Without this, a gateway running against Postgres knows none of the dev tenants/keys from the seed
file, so `sk-gw-dev-demo` works locally but not in Docker. Seed tenants, keys, routing and fallbacks
are inserted only when missing; anything changed through the admin API stays as it is.
"""

from __future__ import annotations

import asyncio
import tomllib
import uuid
from pathlib import Path

import asyncpg
import orjson

from gateway.auth.tenants import hash_api_key


async def import_seed(pool: asyncpg.Pool, path: str | Path) -> dict[str, int]:
    text = await asyncio.to_thread(Path(path).read_text, encoding="utf-8")
    data = tomllib.loads(text)
    added = {"tenants": 0, "keys": 0, "config": 0}
    async with pool.acquire() as conn, conn.transaction():
        for t in data.get("tenants", []):
            status = await conn.execute(
                """
                INSERT INTO tenants (id, name, priority, enabled, rpm, tpm, burst_requests, burst_tokens,
                                     cache_enabled, cache_threshold, min_tier, pii_mode)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                ON CONFLICT (id) DO NOTHING
                """,
                t["id"], t.get("name", ""), t.get("priority", "interactive"), t.get("enabled", True),
                t.get("rpm", 600), t.get("tpm", 1_000_000), t.get("burst_requests"), t.get("burst_tokens"),
                t.get("cache_enabled", True), t.get("cache_threshold"), t.get("min_tier"), t.get("pii_mode"),
            )
            added["tenants"] += status.endswith(" 1")
            plain, hashed = t.get("api_keys", []), list(t.get("api_key_hashes", []))
            hashes = [hash_api_key(k) for k in plain] + hashed
            prefixes = [k[:12] for k in plain] + ["(hash only)"] * len(hashed)
            for key_hash, prefix in zip(hashes, prefixes, strict=True):
                status = await conn.execute(
                    "INSERT INTO api_keys (id, tenant_id, key_hash, key_prefix) VALUES ($1, $2, $3, $4) "
                    "ON CONFLICT (key_hash) DO NOTHING",
                    uuid.uuid4(), t["id"], key_hash, prefix,
                )
                added["keys"] += status.endswith(" 1")
        for name in ("routing", "fallbacks"):
            if name in data:
                status = await conn.execute(
                    "INSERT INTO gateway_config (key, value) VALUES ($1, $2) ON CONFLICT (key) DO NOTHING",
                    name, orjson.dumps(data[name]).decode(),
                )
                added["config"] += status.endswith(" 1")
    return added
