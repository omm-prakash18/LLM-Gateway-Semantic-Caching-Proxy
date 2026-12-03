"""Runtime configuration, read from environment variables prefixed with ``GW_`` (or a .env file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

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

    # One URL, or several comma-separated replicas (load balanced with prefix affinity), e.g.
    # http://vllm-0:8000/v1,http://vllm-1:8000/v1
    vllm_base_url: str | None = None
    vllm_metrics_poll_s: float = 0.0  # >0: poll each replica's /metrics for queue length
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
    # Largest accepted request body; bigger ones get 413 before they are read into memory.
    max_request_bytes: int = 10 * 1024 * 1024

    # --- web UI ------------------------------------------------------------------------------
    # Serves the Switchyard page at /ui/ (and redirects / to it). Its router panel calls
    # POST /v1/explain with the visitor's gateway key; turn it off where no browser UI is wanted.
    ui_enabled: bool = True

    # --- redis -----------------------------------------------------------------------------
    redis_url: str | None = "redis://localhost:6379/0"
    # Too tight a timeout misreads a busy gateway (slow event loop) as a Redis outage and flips
    # tenants to local limits; refused connections still fail over immediately.
    redis_socket_timeout_s: float = 0.5
    redis_connect_timeout_s: float = 1.0  # refused connections still fail immediately
    # Each request does several Redis ops; size the pool for peak concurrency. When it's
    # exhausted, requests wait up to redis_pool_wait_s for a free connection instead of failing.
    redis_max_connections: int = 512
    redis_pool_wait_s: float = 0.05
    # Cache data (exact entries + HNSW vectors) can live on a separate Redis ("Redis B" in
    # ARCHITECTURE.md) so heavy vector searches never slow down rate-limit calls. When unset,
    # the main Redis is used, still through a separate connection pool. The cache tolerates
    # slower replies: its latency budget is enforced per call, not by the socket timeout.
    redis_cache_url: str | None = None
    redis_cache_socket_timeout_s: float = 1.0

    # --- rate limiting ---------------------------------------------------------------------
    # Used only when Redis is down: each pod then enforces limit / gateway_pods locally.
    gateway_pods: int = 1
    # Completion tokens assumed for admission when the request sets no max_tokens;
    # corrected after the response using real usage.
    completion_tokens_estimate: int = 512
    # Tenants at or above this many requests/min get per-pod leases (one Redis call per lease of
    # 5% of their capacity instead of one per request). 0 disables leasing.
    ratelimit_lease_min_rpm: int = 6_000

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

    # --- semantic cache --------------------------------------------------------------------
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.94
    cache_ttl_s: int = 86_400
    cache_max_temperature: float = 0.3
    cache_embed_timeout_ms: float = 10.0
    cache_search_timeout_ms: float = 5.0
    cache_l1_size: int = 10_000
    # "auto": Redis Stack vector index if available, else process memory
    vector_store: Literal["auto", "redis", "memory", "off"] = "auto"

    # Spot-checks: re-ask a sample of semantic hits to the real model; raise a tenant's
    # threshold when too many cached answers disagree with the fresh ones.
    cache_shadow_rate: float = 0.01
    cache_shadow_agreement: float = 0.85
    cache_shadow_max_false_rate: float = 0.05
    cache_shadow_min_samples: int = 20

    # PII: "no_cache" keeps requests containing PII out of the cache and embeddings;
    # "redact" replaces PII with placeholders before anything leaves the gateway. Per-tenant
    # override: Tenant.pii_mode.
    pii_mode: Literal["off", "no_cache", "redact"] = "no_cache"

    # --- embeddings ------------------------------------------------------------------------
    # "hashing": built-in, dependency-free, lexical only (dev/tests).
    # "openai": any OpenAI-compatible /v1/embeddings server (TEI, bundled server, vLLM, OpenAI).
    embedding_backend: Literal["hashing", "openai"] = "hashing"
    embedding_base_url: str | None = None  # e.g. http://embeddings:8081/v1
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_api_key: SecretStr | None = None
    embedding_dim: int = 384
    embedding_batch_size: int = 64
    embedding_batch_wait_ms: float = 0.0  # 0 = adaptive "batch while busy"

    # --- control plane ---------------------------------------------------------------------
    # When set, tenants/keys/routing come from Postgres (admin API) instead of seed_config_path.
    database_url: str | None = None
    config_reload_interval_s: float = 60.0

    # --- telemetry -------------------------------------------------------------------------
    otel_endpoint: str | None = None  # OTLP/HTTP traces endpoint, e.g. http://jaeger:4318/v1/traces
    otel_service_name: str = "llm-gateway"
    otel_sample_ratio: float = 1.0
    pricing_path: str = "config/pricing.toml"
    usage_stream: str = "usage-events"
    metrics_max_tenants: int = 100

    # --- semantic router -------------------------------------------------------------------
    router_enabled: bool = True
    router_model_dir: str = "gateway/router/models"
    router_canary_percent: float = 0.0  # share of traffic routed by router-candidate--*.npz

    @property
    def embedder_id(self) -> str:
        """Identifies the embedding space; router models record which one they were trained on."""
        if self.embedding_backend == "openai":
            return f"openai:{self.embedding_model}:{self.embedding_dim}"
        return f"hashing:{self.embedding_dim}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
