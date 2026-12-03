from __future__ import annotations

import fakeredis
import httpx
import pytest

from gateway.auth.tenants import RateLimitPolicy, StaticConfigStore, Tenant
from gateway.config import Settings
from gateway.main import create_app
from gateway.providers.mock import MockAdapter
from gateway.providers.registry import ProviderRegistry

TEST_KEY = "sk-test"
SMALL_KEY = "sk-small"
DISABLED_KEY = "sk-off"
BATCH_KEY = "sk-batch"


class FakeClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        enable_mock_provider=True,
        auth_required=True,
        redis_url=None,
        sse_ping_interval_s=15,
        vector_store="memory",  # fakeredis has no RediSearch
        cache_search_timeout_ms=500,  # production default (5 ms) is too tight for slower test machines
        cache_embed_timeout_ms=200,  # generous: Windows timer resolution is ~15 ms
        ratelimit_lease_min_rpm=0,  # exact per-request limits here; leasing has its own tests
    )


@pytest.fixture
def config_store() -> StaticConfigStore:
    store = StaticConfigStore(
        fallbacks={"mock/primary": ["mockb/backup"]},
        routing={
            "small_threshold": 0.35,
            "frontier_threshold": 0.70,
            # small tier on one provider, larger tiers on another, so tier outages can be simulated
            "tiers": {
                "small": ["vllm/not-configured-here", "mock/small-8b"],
                "medium": ["mockb/medium"],
                "frontier": ["mockb/frontier"],
            },
            "max_context": {"small": 2000, "medium": 100000},
        },
    )
    store.add_tenant(Tenant("t_test", limits=RateLimitPolicy(rpm=100_000, tpm=100_000_000)), TEST_KEY)
    store.add_tenant(Tenant("t_small", limits=RateLimitPolicy(rpm=2, tpm=100_000)), SMALL_KEY)
    store.add_tenant(Tenant("t_off", enabled=False), DISABLED_KEY)
    store.add_tenant(
        Tenant("t_batch", priority="batch", limits=RateLimitPolicy(rpm=100_000, tpm=100_000_000)),
        BATCH_KEY,
    )
    return store


@pytest.fixture
def mock_adapter() -> MockAdapter:
    return MockAdapter()


@pytest.fixture
def backup_adapter() -> MockAdapter:
    return MockAdapter("mockb", models=["backup"])


@pytest.fixture
def registry(mock_adapter: MockAdapter, backup_adapter: MockAdapter) -> ProviderRegistry:
    return ProviderRegistry({"mock": mock_adapter, "mockb": backup_adapter})


@pytest.fixture
def redis_server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def redis(redis_server):
    return fakeredis.FakeAsyncRedis(server=redis_server)


@pytest.fixture
def breaker_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def app(settings, registry, config_store, redis, breaker_clock):
    application = create_app(settings, registry, config_store=config_store, redis=redis)
    state = application.state.gateway

    async def no_sleep(_: float) -> None:
        return None

    state.service.caller.sleep = no_sleep  # keep retry backoff out of test wall-clock time
    state.breakers.clock = breaker_clock
    state.breakers.rng = lambda: 0.5  # no jitter -> deterministic cool-downs
    return application


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://gateway", headers={"authorization": f"Bearer {TEST_KEY}"}
    ) as c:
        yield c


def parse_sse_body(text: str) -> list[str]:
    """Return the data payloads of an SSE body, in order."""
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]
