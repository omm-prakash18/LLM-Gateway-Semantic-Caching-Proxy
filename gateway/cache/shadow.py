"""Spot-checks of semantic cache hits ("shadow evaluation").

A semantic hit serves an answer that was generated for a DIFFERENT (if similar) question. Most of
the time that's right; sometimes "similar" questions need different answers. This module measures
how often, per tenant, and corrects for it:

1. A sample of semantic hits (``sample_rate``) is re-asked to the real model in the background,
   at batch priority and outside the tenant's quota (it's the gateway's own quality check).
2. The cached answer and the fresh answer are compared by embedding similarity.
3. If, over the last ``window`` checks (at least ``min_samples``), more than ``max_false_rate``
   disagree, the tenant's similarity threshold is raised by ``step`` (up to ``max_threshold``),
   so the near-misses that produced wrong answers stop being served.

The client never waits for any of this; it already has its cached answer.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from gateway.auth.tenants import Tenant
from gateway.cache.embeddings import Embedder
from gateway.cache.semantic_cache import CacheLookup, SemanticCache
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShadowConfig:
    sample_rate: float = 0.01
    agreement: float = 0.85  # answer similarity at or above this counts as "same answer"
    max_false_rate: float = 0.05
    min_samples: int = 20
    window: int = 200
    step: float = 0.01
    max_threshold: float = 0.99
    max_concurrent: int = 4


class ShadowEvaluator:
    def __init__(
        self,
        cache: SemanticCache,
        fetch: Callable[[Tenant, ChatCompletionRequest, CacheLookup], Awaitable[ChatCompletionResponse]],
        embedder: Embedder,
        config: ShadowConfig | None = None,
        *,
        on_result: Callable[[str, bool, float], None] | None = None,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.cache = cache
        self.fetch = fetch
        self.embedder = embedder
        self.cfg = config or ShadowConfig()
        self.on_result = on_result
        self.rng = rng
        self._sem = asyncio.Semaphore(self.cfg.max_concurrent)
        self._history: dict[str, deque[bool]] = {}

    def wants(self, lookup: CacheLookup) -> bool:
        return (
            lookup.hit
            and lookup.layer == "semantic"
            and self.rng() < self.cfg.sample_rate
            and not self._sem.locked()  # never queue up checks; skip when busy
        )

    async def check(self, tenant: Tenant, req: ChatCompletionRequest, lookup: CacheLookup) -> bool | None:
        assert lookup.response is not None
        async with self._sem:
            try:
                fresh = await self.fetch(tenant, req, lookup)
            except Exception as exc:  # a failed spot-check is just a missing sample
                log.info("cache spot-check failed: %s", exc)
                return None
        cached_text = lookup.response.choices[0].message.content or ""
        fresh_text = fresh.choices[0].message.content or "" if fresh.choices else ""
        vecs = await self.embedder.embed([cached_text, fresh_text])
        similarity = float(np.dot(vecs[0], vecs[1]))
        agree = similarity >= self.cfg.agreement
        self._record(tenant, agree)
        if self.on_result is not None:
            self.on_result(tenant.id, agree, similarity)
        return agree

    def _record(self, tenant: Tenant, agree: bool) -> None:
        history = self._history.setdefault(tenant.id, deque(maxlen=self.cfg.window))
        history.append(agree)
        if len(history) < self.cfg.min_samples:
            return
        false_rate = history.count(False) / len(history)
        if false_rate <= self.cfg.max_false_rate:
            return
        current = self.cache.threshold(tenant)
        raised = min(self.cfg.max_threshold, round(current + self.cfg.step, 4))
        if raised > current:
            self.cache.threshold_overrides[tenant.id] = raised
            log.warning(
                "tenant %s: %.0f%% of spot-checked cache hits disagreed; similarity threshold %.2f -> %.2f",
                tenant.id, false_rate * 100, current, raised,
            )
        history.clear()  # judge the new threshold on fresh evidence

    def false_rate(self, tenant_id: str) -> float | None:
        history = self._history.get(tenant_id)
        return history.count(False) / len(history) if history else None
