"""Executes a request against an ordered chain of targets with retries and fallback.

For each attempt:
1. skip targets whose circuit is open (instant, no timeout wasted),
2. get a concurrency slot (AIMD); if none frees up in time, spill to the next target,
3. call the adapter and wait for the FIRST chunk,
4. on a retryable error: record it, back off (full jitter, honoring Retry-After up to a cap),
   spend from the retry budget, and try the next target.

Fallback is only possible before the first chunk is returned: after that the client already has
partial output and a silent switch would duplicate or mix answers.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from gateway.auth.tenants import Priority
from gateway.errors import DeadlineExceeded, GatewayError, ProviderError
from gateway.providers.base import Target
from gateway.providers.registry import ProviderRegistry
from gateway.resilience.admission import AdaptiveConcurrencyLimiter
from gateway.resilience.circuit_breaker import BreakerRegistry, CircuitBreaker
from gateway.resilience.retry import RetryBudget, full_jitter_backoff
from gateway.schemas import ChatCompletionChunk, ChatCompletionRequest

log = logging.getLogger(__name__)

OVERLOAD_STATUSES = frozenset({429, 503, 504, 529})


def _attempts_header(attempts: list[Attempt]) -> dict[str, str]:
    if not attempts:
        return {}
    return {"x-gateway-attempts": ",".join(f"{a.target}:{a.outcome}" for a in attempts)}


class AllTargetsUnavailable(GatewayError):
    status_code = 503
    error_type = "service_unavailable"


@dataclass
class ResilienceConfig:
    max_attempts: int = 3
    backoff_base_s: float = 0.05
    backoff_cap_s: float = 1.0
    max_retry_after_wait_s: float = 2.0
    interactive_queue_wait_s: float = 2.0
    batch_queue_wait_s: float = 30.0
    initial_concurrency: float = 128
    max_concurrency: float = 1024


@dataclass
class Attempt:
    target: str
    outcome: str  # "ok" | "skipped_open" | "no_capacity" | "error_<status>"
    elapsed_s: float = 0.0  # time spent waiting on the upstream for this attempt


@dataclass
class CallResult:
    target: Target
    first: ChatCompletionChunk | None
    rest: AsyncIterator[ChatCompletionChunk]
    attempts: list[Attempt] = field(default_factory=list)
    # Upstream time + retry backoff before the first chunk: NOT gateway processing overhead.
    upstream_wait_s: float = 0.0


class ResilientCaller:
    def __init__(
        self,
        registry: ProviderRegistry,
        breakers: BreakerRegistry,
        budget: RetryBudget,
        config: ResilienceConfig | None = None,
        *,
        timeout_s: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.registry = registry
        self.breakers = breakers
        self.budget = budget
        self.cfg = config or ResilienceConfig()
        self.timeout_s = timeout_s
        self.sleep = sleep
        self.limiters: dict[str, AdaptiveConcurrencyLimiter] = {}

    def limiter(self, name: str) -> AdaptiveConcurrencyLimiter:
        lim = self.limiters.get(name)
        if lim is None:
            lim = self.limiters[name] = AdaptiveConcurrencyLimiter(
                initial=self.cfg.initial_concurrency, max_limit=self.cfg.max_concurrency
            )
        return lim

    async def stream(
        self,
        chain: list[Target],
        req: ChatCompletionRequest,
        *,
        priority: Priority = "interactive",
        deadline: float | None = None,
    ) -> CallResult:
        """``deadline`` is an absolute time.monotonic() value from the client's x-request-timeout.
        Every wait (backoff, queue, upstream) is capped by the time left, and no attempt starts
        after it has passed."""
        if not chain:
            raise AllTargetsUnavailable("no targets to try")

        def remaining() -> float:
            return deadline - time.monotonic() if deadline is not None else float("inf")

        self.budget.record_request()
        attempts: list[Attempt] = []
        last_error: ProviderError | None = None
        tries = 0
        waited = 0.0
        queue_wait = (
            self.cfg.batch_queue_wait_s if priority == "batch" else self.cfg.interactive_queue_wait_s
        )

        # Walk the chain, wrapping around for retries, but never more than len*max_attempts steps
        # (so a chain where every circuit is open terminates quickly).
        for step in range(len(chain) * self.cfg.max_attempts):
            if tries >= self.cfg.max_attempts or remaining() <= 0:
                break
            target = chain[step % len(chain)]
            name = str(target)
            breaker = self.breakers.get(name)
            if not breaker.allow_request():
                attempts.append(Attempt(name, "skipped_open"))
                continue

            if tries > 0:
                if not self.budget.try_spend():
                    breaker.record_neutral()
                    attempts.append(Attempt(name, "retry_budget_exhausted"))
                    break
                delay = full_jitter_backoff(
                    tries, base_s=self.cfg.backoff_base_s, cap_s=self.cfg.backoff_cap_s
                )
                if last_error and last_error.retry_after:
                    delay = max(delay, min(last_error.retry_after, self.cfg.max_retry_after_wait_s))
                if delay >= remaining():  # no time left to back off and still try again
                    breaker.record_neutral()
                    break
                await self.sleep(delay)
                waited += delay

            limiter = self.limiter(name)
            # Only wait for a slot when this is the last option; otherwise spill over quickly.
            wait = queue_wait if len(chain) == 1 else min(queue_wait, 0.05)
            wait = max(0.0, min(wait, remaining()))
            if not await limiter.acquire(priority, wait):
                breaker.record_neutral()
                attempts.append(Attempt(name, "no_capacity"))
                continue

            tries += 1
            adapter = self.registry.get(target.provider)
            budget = min(self.timeout_s, remaining())
            chunks = adapter.stream(req, target.model, timeout=budget)
            started = time.perf_counter()
            try:
                if deadline is None:
                    first = await anext(chunks, None)
                else:
                    first = await asyncio.wait_for(anext(chunks, None), budget)
            except TimeoutError:
                # The client's budget ran out; that says nothing about the provider's health.
                breaker.record_neutral()
                limiter.release("ignore")
                attempts.append(Attempt(name, "deadline", time.perf_counter() - started))
                raise DeadlineExceeded(
                    f"x-request-timeout exceeded waiting for {name}", headers=_attempts_header(attempts)
                ) from None
            except ProviderError as exc:
                elapsed = time.perf_counter() - started
                waited += elapsed
                self._fail(breaker, limiter, exc)
                attempts.append(Attempt(name, f"error_{exc.upstream_status}", elapsed))
                if not exc.retryable:
                    raise
                last_error = exc
                log.info("attempt on %s failed (%s); trying next", name, exc.upstream_status)
                continue
            except BaseException:
                breaker.record_neutral()
                limiter.release("ignore")
                raise

            elapsed = time.perf_counter() - started
            attempts.append(Attempt(name, "ok", elapsed))
            return CallResult(
                target, first, self._watch(chunks, breaker, limiter, deadline), attempts, waited + elapsed
            )

        if deadline is not None and remaining() <= 0:
            raise DeadlineExceeded(
                "x-request-timeout exceeded before any provider answered",
                headers=_attempts_header(attempts),
            )
        if last_error is not None:
            raise last_error
        raise AllTargetsUnavailable(
            "all providers are unavailable: " + ", ".join(f"{a.target}={a.outcome}" for a in attempts),
            retry_after=1,
        )

    def _fail(
        self, breaker: CircuitBreaker, limiter: AdaptiveConcurrencyLimiter, exc: ProviderError
    ) -> None:
        if exc.retryable:
            breaker.record_failure()
        else:
            breaker.record_neutral()
        limiter.release("overload" if exc.upstream_status in OVERLOAD_STATUSES else "ignore")

    async def _watch(
        self,
        chunks: AsyncIterator[ChatCompletionChunk],
        breaker: CircuitBreaker,
        limiter: AdaptiveConcurrencyLimiter,
        deadline: float | None = None,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Pass chunks through; record the final outcome and free the concurrency slot.
        With a deadline, a stream still running when it passes is cut off with a 504."""
        outcome = "ignore"
        try:
            if deadline is None:
                async for chunk in chunks:
                    yield chunk
            else:
                while True:
                    left = deadline - time.monotonic()
                    try:
                        chunk = await asyncio.wait_for(anext(chunks), max(left, 0.0))
                    except StopAsyncIteration:
                        break
                    except TimeoutError:
                        raise DeadlineExceeded("x-request-timeout exceeded mid-stream") from None
                    yield chunk
            breaker.record_success()
            outcome = "success"
        except ProviderError as exc:
            self._fail(breaker, limiter, exc)
            outcome = ""
            raise
        finally:
            if outcome == "ignore":
                breaker.record_neutral()  # client disconnected mid-stream
            if outcome != "":
                limiter.release(outcome)
            with contextlib.suppress(Exception):
                await chunks.aclose()  # type: ignore[attr-defined]
