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

    # --- auth & tenants --------------------------------------------------------------------
    auth_required: bool = True
    seed_config_path: str = "config/seed.toml"
    auth_cache_ttl_s: float = 60.0

    # --- redis -----------------------------------------------------------------------------
    redis_url: str | None = "redis://localhost:6379/0"
    redis_socket_timeout_s: float = 0.1
    redis_connect_timeout_s: float = 0.2

    # --- rate limiting ---------------------------------------------------------------------
    # Used only when Redis is down: each pod then enforces limit / gateway_pods locally.
    gateway_pods: int = 1
    # Completion tokens assumed for admission when the request sets no max_tokens;
    # corrected after the response using real usage.
    completion_tokens_estimate: int = 512

    # --- resilience ------------------------------------------------------------------------
    max_attempts: int = 3
    retry_budget_ratio: float = 0.1
    breaker_consecutive_failures: int = 5
    breaker_failure_rate: float = 0.5
    breaker_min_requests: int = 20
    breaker_base_cooldown_s: float = 5.0
    breaker_max_cooldown_s: float = 300.0
    interactive_queue_wait_s: float = 2.0
    batch_queue_wait_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
