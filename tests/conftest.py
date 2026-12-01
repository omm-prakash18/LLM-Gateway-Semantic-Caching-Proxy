from __future__ import annotations

import httpx
import pytest

from gateway.config import Settings
from gateway.main import create_app
from gateway.providers.mock import MockAdapter
from gateway.providers.registry import ProviderRegistry


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, enable_mock_provider=True, sse_ping_interval_s=15)


@pytest.fixture
def mock_adapter() -> MockAdapter:
    return MockAdapter()


@pytest.fixture
def registry(mock_adapter: MockAdapter) -> ProviderRegistry:
    return ProviderRegistry({"mock": mock_adapter})


@pytest.fixture
def app(settings: Settings, registry: ProviderRegistry):
    return create_app(settings, registry)


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as c:
        yield c


def parse_sse_body(text: str) -> list[str]:
    """Return the data payloads of an SSE body, in order."""
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]
