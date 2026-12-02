"""Two-layer response cache: exact match first, then semantic (vector) match.

Lookup cost, cheapest first:
  1. policy check                 (in-process)                     ~µs
  2. exact key  -> L1 / Redis     (one GET)                         ~0.3 ms
  3. embed the query              (batched embedding service)       ~2-5 ms, hard timeout
  4. KNN search, tenant+namespace (Redis HNSW)                      ~1 ms

The cache is an optimization, never a dependency: every failure or timeout is a miss.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

import numpy as np

from gateway.auth.tenants import Tenant
from gateway.cache.embeddings import BatchingEmbedder
from gateway.cache.exact import ExactCache
from gateway.cache.keys import CacheKey, CachePolicy, build_key, not_cacheable_reason
from gateway.cache.vector_store import InMemoryVectorStore, VectorStore
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse

log = logging.getLogger(__name__)


async def within_deadline(coro, timeout_s: float):
    """Wait at most ``timeout_s`` for a Redis call, WITHOUT cancelling it on timeout.

    Cancelling a command mid-flight forces redis-py to drop that connection (a late reply would
    corrupt the next command), so under load every slow search turned into a full reconnect
    (DNS + TCP + handshake), which made Redis slower still. Instead the request stops waiting
    and treats it as a miss, while the command finishes in the background and its connection
    goes back to the pool.
    """
    task = asyncio.ensure_future(coro)
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout_s)
    except TimeoutError:
        task.add_done_callback(_consume_result)
        raise


def _consume_result(task: asyncio.Future) -> None:
    if not task.cancelled():
        task.exception()  # mark any late error as retrieved (no "never retrieved" warning)


@dataclass(frozen=True)
class CacheConfig:
    similarity_threshold: float = 0.94
    ttl_s: int = 86_400
    embed_timeout_s: float = 0.010
    search_timeout_s: float = 0.005
    policy: CachePolicy = field(default_factory=CachePolicy)


@dataclass
class CacheLookup:
    status: str  # "hit" | "miss" | "bypass" | "skip"
    reason: str | None = None
    key: CacheKey | None = None
    embedding: np.ndarray | None = None
    response: ChatCompletionResponse | None = None
    layer: str | None = None  # "exact" | "semantic"
    similarity: float | None = None
    elapsed_ms: float = 0.0

    @property
    def hit(self) -> bool:
        return self.status == "hit"

    def header(self) -> str:
        if self.status == "hit":
            return f"hit-{self.layer}"
        if self.reason:
            return f"{self.status}:{self.reason}"
        return self.status


class SemanticCache:
    def __init__(
        self,
        exact: ExactCache,
        vectors: VectorStore | None,
        embedder: BatchingEmbedder | None,
        config: CacheConfig | None = None,
    ) -> None:
        self.exact = exact
        self.vectors = vectors
        self.embedder = embedder
        self.cfg = config or CacheConfig()
        self.threshold_overrides: dict[str, float] = {}

    def threshold(self, tenant: Tenant) -> float:
        """Configured threshold, raised per tenant by spot-checks that found wrong cached answers."""
        base = tenant.cache_threshold or self.cfg.similarity_threshold
        return max(base, self.threshold_overrides.get(tenant.id, 0.0))

    async def lookup(
        self, tenant: Tenant, req: ChatCompletionRequest, *, bypass: bool = False
    ) -> CacheLookup:
        started = time.perf_counter()
        result = await self._lookup(tenant, req, bypass)
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        return result

    async def _lookup(self, tenant: Tenant, req: ChatCompletionRequest, bypass: bool) -> CacheLookup:
        if bypass:
            return CacheLookup("bypass")
        reason = not_cacheable_reason(req, tenant, self.cfg.policy)
        if reason:
            return CacheLookup("skip", reason)
        key = build_key(req)

        try:
            found = await self.exact.get(tenant.id, key.exact)
            if found is not None:
                return CacheLookup(
                    "hit", key=key, layer="exact", similarity=1.0,
                    response=ChatCompletionResponse.model_validate_json(found[0]),
                )
        except Exception as exc:
            log.warning("exact cache lookup failed: %s", exc)

        if self.vectors is None or self.embedder is None:
            return CacheLookup("miss", key=key)

        try:
            vec = await asyncio.wait_for(self.embedder.embed_one(key.query), self.cfg.embed_timeout_s)
        except TimeoutError:
            return CacheLookup("miss", "embed_timeout", key=key)
        except Exception as exc:
            log.warning("embedding failed: %s", exc)
            return CacheLookup("miss", "embed_error", key=key)

        try:
            hit = await within_deadline(
                self.vectors.search(tenant.id, key.namespace, vec), self.cfg.search_timeout_s
            )
        except TimeoutError:
            return CacheLookup("miss", "search_timeout", key=key, embedding=vec)
        except Exception as exc:
            log.warning("vector search failed: %s", exc)
            return CacheLookup("miss", "search_error", key=key, embedding=vec)

        if hit is not None and hit.score >= self.threshold(tenant):
            return CacheLookup(
                "hit", key=key, embedding=vec, layer="semantic", similarity=hit.score,
                response=ChatCompletionResponse.model_validate_json(hit.payload),
            )
        return CacheLookup(
            "miss", key=key, embedding=vec, similarity=hit.score if hit is not None else None
        )

    async def store(self, tenant: Tenant, lookup: CacheLookup, response: ChatCompletionResponse) -> bool:
        """Called after a successful upstream response (in the background, off the hot path)."""
        if lookup.status != "miss" or lookup.key is None or not response.choices:
            return False
        choice = response.choices[0]
        if choice.finish_reason != "stop" or choice.message.tool_calls or not choice.message.content:
            return False  # never cache truncated answers or tool calls
        payload = response.model_dump_json(exclude_none=True).encode()
        key = lookup.key
        await self.exact.set(tenant.id, key.exact, payload, self.cfg.ttl_s)
        if self.vectors is not None and self.embedder is not None:
            vec = lookup.embedding
            if vec is None:  # lookup skipped embedding (timeout): compute now, no deadline
                vec = await self.embedder.embed_one(key.query)
            await self.vectors.add(tenant.id, key.namespace, vec, payload, self.cfg.ttl_s)
        return True

    async def promote(self, tenant: Tenant, lookup: CacheLookup) -> None:
        """After a semantic hit, also store it under the exact key so a repeat is cheaper."""
        if lookup.layer == "semantic" and lookup.key and lookup.response:
            payload = lookup.response.model_dump_json(exclude_none=True).encode()
            await self.exact.set(tenant.id, lookup.key.exact, payload, self.cfg.ttl_s)

    async def purge_local(self, tenant_id: str) -> None:
        """Called on every pod when the admin API purges a tenant (Redis is purged centrally)."""
        self.exact.purge_local(tenant_id)
        if isinstance(self.vectors, InMemoryVectorStore):
            await self.vectors.purge(tenant_id)

    async def purge(self, tenant: Tenant) -> int:
        count = await self.exact.purge(tenant.id)
        if self.vectors is not None:
            count += await self.vectors.purge(tenant.id)
        return count
