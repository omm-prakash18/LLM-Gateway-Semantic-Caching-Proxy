"""Vector stores for the semantic cache.

``RedisVectorStore``     Redis Stack / RediSearch HNSW index (production). One index; every query
                         is filtered by tenant AND namespace TAGs, so tenants can never see each
                         other's entries. Entries expire with the hash key's TTL.
``InMemoryVectorStore``  exact brute-force search with numpy (dev, tests, single small pods).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from redis.asyncio import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VectorHit:
    id: str
    score: float  # cosine similarity, 1.0 = identical direction
    payload: bytes


class VectorStore(Protocol):
    async def search(self, tenant: str, namespace: str, vec: np.ndarray) -> VectorHit | None: ...
    async def add(self, tenant: str, namespace: str, vec: np.ndarray, payload: bytes, ttl_s: int) -> str: ...
    async def purge(self, tenant: str) -> int: ...


# ------------------------------------------------------------------------------------ memory


@dataclass
class _Partition:
    ids: list[str] = field(default_factory=list)
    vecs: list[np.ndarray] = field(default_factory=list)
    payloads: list[bytes] = field(default_factory=list)
    expires: list[float] = field(default_factory=list)
    _matrix: np.ndarray | None = None

    def matrix(self) -> np.ndarray:
        if self._matrix is None or len(self._matrix) != len(self.vecs):
            self._matrix = np.vstack(self.vecs)
        return self._matrix

    def drop(self, idx: int) -> None:
        for lst in (self.ids, self.vecs, self.payloads, self.expires):
            del lst[idx]
        self._matrix = None


class InMemoryVectorStore:
    def __init__(self, *, max_per_partition: int = 10_000, clock: Callable[[], float] = time.time) -> None:
        self.max_per_partition = max_per_partition
        self.clock = clock
        self._parts: dict[tuple[str, str], _Partition] = {}

    async def search(self, tenant: str, namespace: str, vec: np.ndarray) -> VectorHit | None:
        part = self._parts.get((tenant, namespace))
        if part is None or not part.vecs:
            return None
        now = self.clock()
        for i in reversed(range(len(part.expires))):
            if part.expires[i] <= now:
                part.drop(i)
        if not part.vecs:
            return None
        scores = part.matrix() @ vec.astype(np.float32)
        best = int(np.argmax(scores))
        return VectorHit(part.ids[best], float(scores[best]), part.payloads[best])

    async def add(self, tenant: str, namespace: str, vec: np.ndarray, payload: bytes, ttl_s: int) -> str:
        part = self._parts.setdefault((tenant, namespace), _Partition())
        if len(part.ids) >= self.max_per_partition:
            part.drop(0)  # FIFO eviction
        entry_id = uuid.uuid4().hex
        part.ids.append(entry_id)
        part.vecs.append(vec.astype(np.float32))
        part.payloads.append(payload)
        part.expires.append(self.clock() + ttl_s)
        part._matrix = None
        return entry_id

    async def purge(self, tenant: str) -> int:
        keys = [k for k in self._parts if k[0] == tenant]
        count = sum(len(self._parts[k].ids) for k in keys)
        for k in keys:
            del self._parts[k]
        return count


# ------------------------------------------------------------------------------------ redis

_TAG_SPECIAL = set(",.<>{}[]\"':;!@#$%^&*()-+=~| /\\")


def escape_tag(value: str) -> str:
    return "".join(f"\\{c}" if c in _TAG_SPECIAL else c for c in value)


class RedisVectorStore:
    def __init__(
        self,
        redis: Redis,
        *,
        dim: int,
        index: str = "idx:semcache",
        prefix: str = "sc:",
        hnsw_m: int = 16,
        ef_construction: int = 200,
        ef_runtime: int = 64,
    ) -> None:
        self.redis = redis
        self.dim = dim
        self.index = index
        self.prefix = prefix
        self.hnsw_m = hnsw_m
        self.ef_construction = ef_construction
        self.ef_runtime = ef_runtime

    async def ensure_index(self) -> None:
        """Create the HNSW index if missing. Raises if the server has no search module."""
        ft = self.redis.ft(self.index)
        try:
            await ft.info()
            return
        except ResponseError as exc:
            if "unknown command" in str(exc).lower():
                raise
        await ft.create_index(
            [
                TagField("tenant"),
                TagField("ns"),
                VectorField(
                    "vec",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.dim,
                        "DISTANCE_METRIC": "COSINE",
                        "M": self.hnsw_m,
                        "EF_CONSTRUCTION": self.ef_construction,
                    },
                ),
            ],
            definition=IndexDefinition(prefix=[self.prefix], index_type=IndexType.HASH),
        )
        log.info("created vector index %s (dim=%d)", self.index, self.dim)

    async def search(self, tenant: str, namespace: str, vec: np.ndarray) -> VectorHit | None:
        q = (
            Query(
                f"(@tenant:{{{escape_tag(tenant)}}} @ns:{{{escape_tag(namespace)}}})"
                f"=>[KNN 1 @vec $q EF_RUNTIME {self.ef_runtime} AS dist]"
            )
            .return_fields("dist", "resp")
            .dialect(2)
        )
        res = await self.redis.ft(self.index).search(
            q, query_params={"q": vec.astype(np.float32).tobytes()}
        )
        if not res.docs:
            return None
        doc = res.docs[0]
        payload = doc.resp if isinstance(doc.resp, bytes) else str(doc.resp).encode()
        return VectorHit(doc.id, 1.0 - float(doc.dist), payload)

    async def add(self, tenant: str, namespace: str, vec: np.ndarray, payload: bytes, ttl_s: int) -> str:
        key = f"{self.prefix}{tenant}:{uuid.uuid4().hex}"
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.hset(
                key,
                mapping={"tenant": tenant, "ns": namespace, "vec": vec.astype(np.float32).tobytes(),
                         "resp": payload},
            )
            pipe.expire(key, ttl_s)
            await pipe.execute()
        return key

    async def purge(self, tenant: str) -> int:
        count = 0
        async for key in self.redis.scan_iter(match=f"{self.prefix}{tenant}:*", count=1000):
            count += await self.redis.delete(key)
        return count
