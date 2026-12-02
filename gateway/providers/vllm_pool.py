"""Load balancing across vLLM replicas: prefix affinity with bounded load.

Round robin is a poor fit for LLM servers:
- vLLM caches the KV state of prompt prefixes (system prompt, shared few-shot examples). A request
  sent to the replica that already holds its prefix skips that prefill work. Round robin spreads
  every prefix over every replica, so each replica recomputes it.
- Requests differ by 100x in cost. Balancing request COUNT ignores that; balancing queued TOKENS
  does not.

Selection (consistent hashing with bounded load):
1. Hash the prompt prefix (system prompt + start of the conversation) and rank replicas with
   rendezvous hashing. The top-ranked replica is the prefix's "home": stable across requests and
   pods, and only ~1/N prefixes move when a replica is added or removed.
2. Take the highest-ranked healthy replica whose load is within ``load_slack`` of the least-loaded
   one. Load = tokens this pod has in flight there + queue length reported by vLLM's /metrics.
   A hot prefix therefore spills to the next replica instead of overloading its home.
3. A replica that fails before the first token is taken out for ``unhealthy_s`` and the request
   is retried once on the next replica.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from gateway.errors import ProviderError
from gateway.providers.base import ProviderAdapter
from gateway.providers.openai_compat import OpenAICompatibleAdapter
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest
from gateway.tokens import content_text, estimate_prompt_tokens

log = logging.getLogger(__name__)

WAITING_RE = re.compile(r"^vllm:num_requests_waiting\{[^}]*\}\s+([0-9.eE+-]+)", re.M)


@dataclass
class Replica:
    url: str
    adapter: OpenAICompatibleAdapter
    outstanding_tokens: int = 0
    queued: float = 0.0  # vllm:num_requests_waiting from the last poll
    unhealthy_until: float = 0.0

    def healthy(self, now: float) -> bool:
        return now >= self.unhealthy_until


def prefix_key(req: ChatCompletionRequest, chars: int = 512) -> str:
    """System prompt + start of the conversation: what vLLM's prefix cache can reuse."""
    text = "".join(f"{m.role}:{content_text(m.content)}\n" for m in req.messages[:-1] or req.messages)
    return text[:chars]


def rendezvous_rank(key: str, replicas: list[Replica]) -> list[Replica]:
    def weight(r: Replica) -> int:
        return int.from_bytes(hashlib.blake2b(f"{key}|{r.url}".encode(), digest_size=8).digest(), "big")

    return sorted(replicas, key=weight, reverse=True)


class VLLMPoolAdapter(ProviderAdapter):
    def __init__(
        self,
        replicas: list[OpenAICompatibleAdapter],
        urls: list[str],
        *,
        name: str = "vllm",
        models: list[str] | None = None,
        load_slack: float = 0.25,
        min_slack_tokens: int = 2048,
        tokens_per_queued_request: int = 512,
        unhealthy_s: float = 10.0,
        completion_estimate: int = 512,
    ) -> None:
        self.name = name
        self.models = list(models or [])
        self.replicas = [Replica(u, a) for u, a in zip(urls, replicas, strict=True)]
        self.load_slack = load_slack
        self.min_slack_tokens = min_slack_tokens
        self.tokens_per_queued_request = tokens_per_queued_request
        self.unhealthy_s = unhealthy_s
        self.completion_estimate = completion_estimate
        self._poller: asyncio.Task[None] | None = None

    def load(self, r: Replica) -> float:
        return r.outstanding_tokens + r.queued * self.tokens_per_queued_request

    def pick(self, req: ChatCompletionRequest, exclude: set[str] | None = None) -> Replica | None:
        now = time.monotonic()
        candidates = [r for r in self.replicas if r.healthy(now) and r.url not in (exclude or set())]
        if not candidates:
            return None
        least = min(self.load(r) for r in candidates)
        bound = max(least * (1 + self.load_slack), least + self.min_slack_tokens)
        for r in rendezvous_rank(prefix_key(req), candidates):
            if self.load(r) <= bound:
                return r
        return candidates[0]  # unreachable in practice: the least-loaded replica is always in bound

    async def stream(
        self, req: ChatCompletionRequest, model: str, *, timeout: float
    ) -> AsyncIterator[ChatCompletionChunk]:
        cost = estimate_prompt_tokens(req) + (req.output_token_limit() or self.completion_estimate)
        tried: set[str] = set()
        last_error: ProviderError | None = None
        for _ in range(2):  # the chosen replica, then one other
            replica = self.pick(req, tried)
            if replica is None:
                break
            tried.add(replica.url)
            replica.outstanding_tokens += cost
            started_output = False
            try:
                async for chunk in replica.adapter.stream(req, model, timeout=timeout):
                    started_output = True
                    yield chunk
                return
            except ProviderError as exc:
                if started_output or not exc.retryable:
                    raise
                replica.unhealthy_until = time.monotonic() + self.unhealthy_s
                log.warning("vLLM replica %s failed (%s); trying another", replica.url, exc.upstream_status)
                last_error = exc
            finally:
                replica.outstanding_tokens -= cost
        raise last_error or ProviderError(self.name, "no healthy vLLM replica", upstream_status=503)

    # -- optional queue-depth polling from vLLM's Prometheus endpoint ----------------------------
    async def poll_once(self, client: httpx.AsyncClient) -> None:
        async def one(r: Replica) -> None:
            try:
                base = r.url.rstrip("/").removesuffix("/v1")
                resp = await client.get(f"{base}/metrics", timeout=1.0)
                r.queued = sum(float(v) for v in WAITING_RE.findall(resp.text))
            except Exception:
                r.queued = 0.0  # unknown: fall back to this pod's own view

        await asyncio.gather(*(one(r) for r in self.replicas))

    def start_polling(self, interval_s: float) -> None:
        async def run() -> None:
            async with httpx.AsyncClient() as client:
                while True:
                    await self.poll_once(client)
                    await asyncio.sleep(interval_s)

        self._poller = asyncio.get_running_loop().create_task(run())

    async def aclose(self) -> None:
        if self._poller is not None:
            self._poller.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poller
        await asyncio.gather(*(r.adapter.aclose() for r in self.replicas), return_exceptions=True)
