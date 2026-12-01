"""Runtime configuration, read from environment variables prefixed with ``GW_`` (or a .env file)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GW_", env_file=".env", extra="ignore")

    # --- providers -------------------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_models: list[str] = []

    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_models: list[str] = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
    anthropic_default_max_tokens: int = 16000

    vllm_base_url: str | None = None  # e.g. http://vllm-8b:8000/v1
    vllm_api_key: SecretStr | None = None
    vllm_models: list[str] = []

    enable_mock_provider: bool = True
    mock_token_delay_ms: float = 0.0
    mock_ttft_ms: float = 0.0

    # Provider used when a request's model has no "provider/" prefix.
    default_provider: str | None = None

    # --- upstream HTTP ---------------------------------------------------------------------
    upstream_timeout_s: float = 60.0
    upstream_connect_timeout_s: float = 3.0
    upstream_max_connections: int = 500

    # --- streaming -------------------------------------------------------------------------
    sse_ping_interval_s: float = 15.0
    sse_buffer_chunks: int = 64


@lru_cache
def get_settings() -> Settings:
    return Settings()
