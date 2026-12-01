"""API-key authentication with a small in-process TTL cache.

The cache matters once the config store is remote (Postgres in Part 5): auth must not add a
network round trip to every request. A 60 s TTL bounds how long a revoked key keeps working.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Mapping

from gateway.auth.tenants import ConfigStore, Tenant, hash_api_key
from gateway.errors import GatewayError


class AuthenticationError(GatewayError):
    status_code = 401
    error_type = "authentication_error"


class PermissionDeniedError(GatewayError):
    status_code = 403
    error_type = "permission_error"


def extract_api_key(headers: Mapping[str, str]) -> str | None:
    auth = headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return headers.get("x-api-key") or None


class Authenticator:
    def __init__(
        self,
        store: ConfigStore,
        *,
        ttl_s: float = 60.0,
        max_entries: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.clock = clock
        self._cache: OrderedDict[str, tuple[float, Tenant | None]] = OrderedDict()

    def authenticate(self, raw_key: str | None) -> Tenant:
        if not raw_key:
            raise AuthenticationError("missing API key (use 'Authorization: Bearer <key>')")
        key_hash = hash_api_key(raw_key)
        tenant = self._lookup(key_hash)
        if tenant is None:
            raise AuthenticationError("invalid API key")
        if not tenant.enabled:
            raise PermissionDeniedError(f"tenant '{tenant.id}' is disabled")
        return tenant

    def _lookup(self, key_hash: str) -> Tenant | None:
        now = self.clock()
        hit = self._cache.get(key_hash)
        if hit and hit[0] > now:
            self._cache.move_to_end(key_hash)
            return hit[1]
        tenant = self.store.tenant_by_key_hash(key_hash)
        # Negative results are cached too, so a flood of bad keys can't hammer the store.
        self._cache[key_hash] = (now + self.ttl_s, tenant)
        self._cache.move_to_end(key_hash)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return tenant

    def invalidate(self) -> None:
        self._cache.clear()
