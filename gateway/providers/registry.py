"""Maps model names in requests to (adapter, upstream model).

Clients address models as ``provider/model``, e.g. ``anthropic/claude-sonnet-5-5`` or
``vllm/meta-llama/Llama-3.1-8B-Instruct`` (only the first ``/`` separates the provider).
A bare model name goes to ``default_provider`` if one is configured.
"""

from __future__ import annotations

import asyncio

from gateway.config import Settings
from gateway.errors import ModelNotFoundError
from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import ProviderAdapter, Target, build_http_client
from gateway.providers.mock import MockAdapter
from gateway.providers.openai_compat import OpenAICompatibleAdapter
from gateway.providers.vllm_pool import VLLMPoolAdapter


class ProviderRegistry:
    def __init__(self, adapters: dict[str, ProviderAdapter], default_provider: str | None = None) -> None:
        self.adapters = adapters
        self.default_provider = default_provider

    def get(self, provider: str) -> ProviderAdapter:
        try:
            return self.adapters[provider]
        except KeyError:
            raise ModelNotFoundError(f"provider '{provider}' is not configured") from None

    def resolve(self, model: str) -> Target:
        provider, sep, name = model.partition("/")
        if sep and provider in self.adapters and name:
            return Target(provider, name)
        if self.default_provider:
            return Target(self.default_provider, model)
        raise ModelNotFoundError(
            f"model '{model}' must be prefixed with a configured provider: "
            f"{', '.join(sorted(self.adapters))}"
        )

    def list_models(self) -> list[Target]:
        return [Target(name, m) for name, a in self.adapters.items() for m in a.models]

    async def aclose(self) -> None:
        await asyncio.gather(*(a.aclose() for a in self.adapters.values()), return_exceptions=True)

    @classmethod
    def from_settings(cls, s: Settings) -> ProviderRegistry:
        def client(base_url: str):
            return build_http_client(
                base_url.rstrip("/") + "/",
                timeout=s.upstream_timeout_s,
                connect_timeout=s.upstream_connect_timeout_s,
                max_connections=s.upstream_max_connections,
            )

        adapters: dict[str, ProviderAdapter] = {}
        if s.openai_api_key:
            adapters["openai"] = OpenAICompatibleAdapter(
                "openai", client(s.openai_base_url),
                api_key=s.openai_api_key.get_secret_value(), models=s.openai_models,
            )
        if s.anthropic_api_key:
            adapters["anthropic"] = AnthropicAdapter(
                client(s.anthropic_base_url),
                api_key=s.anthropic_api_key.get_secret_value(),
                models=s.anthropic_models,
                default_max_tokens=s.anthropic_default_max_tokens,
            )
        if s.vllm_base_url:
            urls = [u.strip() for u in s.vllm_base_url.split(",") if u.strip()]
            key = s.vllm_api_key.get_secret_value() if s.vllm_api_key else None
            if len(urls) == 1:
                adapters["vllm"] = OpenAICompatibleAdapter(
                    "vllm", client(urls[0]), api_key=key, models=s.vllm_models
                )
            else:
                adapters["vllm"] = VLLMPoolAdapter(
                    [OpenAICompatibleAdapter("vllm", client(u), api_key=key) for u in urls],
                    urls,
                    models=s.vllm_models,
                    completion_estimate=s.completion_tokens_estimate,
                )
        if s.enable_mock_provider:
            adapters["mock"] = MockAdapter(
                ttft_ms=s.mock_ttft_ms, token_delay_ms=s.mock_token_delay_ms
            )
        return cls(adapters, s.default_provider)
