"""Tenants, their limits, and where that configuration comes from.

``ConfigStore`` is the seam between the data plane and the control plane. For now it is backed by
a TOML seed file (``StaticConfigStore``); Part 5 replaces it with a Postgres-backed store that
pushes updates over Redis pub/sub, without changing any caller.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

Priority = Literal["interactive", "batch"]


def hash_api_key(raw_key: str) -> str:
    """Keys are stored and compared only as SHA-256 hex digests, never in plaintext."""
    return hashlib.sha256(raw_key.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class RateLimitPolicy:
    rpm: int = 600  # requests per minute
    tpm: int = 1_000_000  # tokens per minute (prompt + completion)
    burst_requests: int | None = None  # bucket capacity; defaults to one minute of quota
    burst_tokens: int | None = None

    @property
    def request_capacity(self) -> int:
        return self.burst_requests or self.rpm

    @property
    def token_capacity(self) -> int:
        return self.burst_tokens or self.tpm


@dataclass(frozen=True, slots=True)
class Tenant:
    id: str
    name: str = ""
    limits: RateLimitPolicy = field(default_factory=RateLimitPolicy)
    priority: Priority = "interactive"
    enabled: bool = True
    cache_enabled: bool = True
    cache_threshold: float | None = None  # per-tenant override of the similarity threshold
    min_tier: Literal["small", "medium", "frontier"] | None = None  # router never goes below this
    pii_mode: Literal["off", "no_cache", "redact"] | None = None  # None = gateway default


ANONYMOUS = Tenant(
    id="anonymous",
    name="Anonymous (auth disabled)",
    limits=RateLimitPolicy(rpm=1_000_000, tpm=1_000_000_000),
)


class ConfigStore(Protocol):
    def tenant_by_key_hash(self, key_hash: str) -> Tenant | None: ...
    def fallbacks(self, model: str) -> list[str]: ...
    def routing(self) -> dict[str, Any]: ...


class StaticConfigStore:
    def __init__(
        self,
        tenants: dict[str, Tenant] | None = None,
        key_hashes: dict[str, str] | None = None,
        fallbacks: dict[str, list[str]] | None = None,
        routing: dict[str, Any] | None = None,
    ) -> None:
        self.tenants = tenants or {}
        self.key_hashes = key_hashes or {}  # key hash -> tenant id
        self._fallbacks = fallbacks or {}
        self._routing = routing or {}

    def routing(self) -> dict[str, Any]:
        return dict(self._routing)

    def tenant_by_key_hash(self, key_hash: str) -> Tenant | None:
        tenant_id = self.key_hashes.get(key_hash)
        return self.tenants.get(tenant_id) if tenant_id else None

    def fallbacks(self, model: str) -> list[str]:
        return list(self._fallbacks.get(model, []))

    def add_tenant(self, tenant: Tenant, *raw_keys: str) -> None:
        self.tenants[tenant.id] = tenant
        for key in raw_keys:
            self.key_hashes[hash_api_key(key)] = tenant.id

    @classmethod
    def from_toml(cls, path: str | Path) -> StaticConfigStore:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(
            fallbacks={k: list(v) for k, v in data.get("fallbacks", {}).items()},
            routing=data.get("routing", {}),
        )
        for t in data.get("tenants", []):
            tenant = Tenant(
                id=t["id"],
                name=t.get("name", ""),
                priority=t.get("priority", "interactive"),
                enabled=t.get("enabled", True),
                cache_enabled=t.get("cache_enabled", True),
                cache_threshold=t.get("cache_threshold"),
                min_tier=t.get("min_tier"),
                pii_mode=t.get("pii_mode"),
                limits=RateLimitPolicy(
                    rpm=t.get("rpm", 600),
                    tpm=t.get("tpm", 1_000_000),
                    burst_requests=t.get("burst_requests"),
                    burst_tokens=t.get("burst_tokens"),
                ),
            )
            store.add_tenant(tenant, *t.get("api_keys", []))
            for key_hash in t.get("api_key_hashes", []):
                store.key_hashes[key_hash] = tenant.id
        return store
