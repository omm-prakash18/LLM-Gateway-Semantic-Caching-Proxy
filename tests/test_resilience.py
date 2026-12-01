from __future__ import annotations

import asyncio

import orjson

from gateway.resilience.admission import AdaptiveConcurrencyLimiter
from gateway.resilience.circuit_breaker import BreakerConfig, BreakerRegistry, BreakerState, CircuitBreaker
from gateway.resilience.retry import RetryBudget, full_jitter_backoff
from gateway.resilience.sync import BreakerSync
from tests.conftest import FakeClock

CFG = BreakerConfig(consecutive_failures=3, base_cooldown_s=10, max_cooldown_s=40, half_open_probes=2)


def breaker(clock: FakeClock) -> CircuitBreaker:
    return CircuitBreaker("p/m", CFG, clock=clock, rng=lambda: 0.5)  # rng 0.5 -> zero jitter


def test_breaker_lifecycle_open_half_open_closed():
    clock = FakeClock()
    b = breaker(clock)
    for _ in range(3):
        assert b.allow_request()
        b.record_failure()
    assert b.state is BreakerState.OPEN
    assert not b.allow_request()

    clock.advance(10)
    assert b.allow_request() and b.state is BreakerState.HALF_OPEN
    assert b.allow_request()
    assert not b.allow_request()  # only 2 probes in flight
    b.record_success()
    b.record_success()
    assert b.state is BreakerState.CLOSED


def test_breaker_cooldown_doubles_and_is_capped():
    clock = FakeClock()
    b = breaker(clock)
    for _ in range(3):
        b.record_failure()
    cooldowns = []
    for _ in range(4):
        cooldowns.append(round(b.open_until - clock.now))
        clock.advance(b.open_until - clock.now)
        assert b.allow_request()
        b.record_failure()  # probe fails -> re-open
    assert cooldowns == [10, 20, 40, 40]


def test_breaker_opens_on_failure_rate():
    clock = FakeClock()
    b = CircuitBreaker("x", BreakerConfig(consecutive_failures=100, min_requests=10, failure_rate=0.5),
                       clock=clock, rng=lambda: 0.5)
    for i in range(10):
        b.record_failure() if i % 2 else b.record_success()
    assert b.state is BreakerState.OPEN


def test_breaker_window_forgets_old_failures():
    clock = FakeClock()
    b = CircuitBreaker("x", BreakerConfig(consecutive_failures=100, min_requests=4, window_s=30),
                       clock=clock, rng=lambda: 0.5)
    b.record_failure()
    b.record_failure()
    clock.advance(31)
    b.record_success()
    b.record_success()
    assert b.state is BreakerState.CLOSED


def test_full_jitter_backoff_bounds():
    assert full_jitter_backoff(3, base_s=0.1, cap_s=1.0, rng=lambda: 1.0) == 0.8
    assert full_jitter_backoff(10, base_s=0.1, cap_s=1.0, rng=lambda: 1.0) == 1.0
    assert full_jitter_backoff(3, rng=lambda: 0.0) == 0.0


def test_retry_budget_caps_retries_to_fraction_of_traffic():
    clock = FakeClock()
    budget = RetryBudget(0.1, min_retries_per_window=2, window_s=10, clock=clock)
    for _ in range(50):
        budget.record_request()
    spent = sum(budget.try_spend() for _ in range(20))
    assert spent == 5  # 10 % of 50
    clock.advance(11)
    assert budget.try_spend()  # window rolled over


async def test_aimd_limiter_increases_and_halves():
    lim = AdaptiveConcurrencyLimiter(initial=10, min_limit=2)
    assert await lim.acquire("interactive", 0)
    lim.release("success")
    assert lim.limit == 10.1
    assert await lim.acquire("interactive", 0)
    lim.release("overload")
    assert lim.limit == 5.05


async def test_aimd_limiter_queues_then_times_out_and_reserves_batch_headroom():
    lim = AdaptiveConcurrencyLimiter(initial=5, batch_share=0.6)
    assert all([await lim.acquire("batch", 0.01) for _ in range(3)])
    assert not await lim.acquire("batch", 0.01)  # batch capped at 60 % of 5
    assert await lim.acquire("interactive", 0.01)
    assert await lim.acquire("interactive", 0.01)
    assert not await lim.acquire("interactive", 0.01)  # full

    waiter = asyncio.create_task(lim.acquire("interactive", 1))
    await asyncio.sleep(0)
    lim.release("ignore")
    assert await waiter  # slot handed to the waiter
    assert lim.in_flight == 5


class FakePublisher:
    def __init__(self):
        self.sent = []

    async def publish(self, channel, msg):
        self.sent.append((channel, msg))


async def test_breaker_sync_broadcasts_and_applies_peer_trips():
    clock = FakeClock()
    pod_a = BreakerRegistry(CFG, clock=clock, rng=lambda: 0.5)
    pod_b = BreakerRegistry(CFG, clock=clock, rng=lambda: 0.5)
    redis = FakePublisher()
    sync_a = BreakerSync(redis, pod_a, pod_id="a")
    sync_b = BreakerSync(redis, pod_b, pod_id="b")

    for _ in range(3):
        pod_a.get("openai/x").record_failure()
    await asyncio.sleep(0)  # let the publish task run
    assert len(redis.sent) == 1
    payload = redis.sent[0][1]

    sync_a.handle(payload)  # own message ignored
    sync_b.handle(payload)
    assert pod_b.get("openai/x").state is BreakerState.OPEN
    assert not pod_b.get("openai/x").allow_request()
    assert orjson.loads(payload)["cooldown_s"] == 10
