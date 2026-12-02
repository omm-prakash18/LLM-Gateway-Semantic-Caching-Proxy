"""Semantic router: picks the cheapest tier that can handle a prompt.

model="auto"            route by complexity score
model="auto:<tier>"     force a tier (small | medium | frontier)
model="provider/model"  no routing; the client chose (Part 2 fallbacks apply)

Score sources, best first:
  1. full model: embedding (reused from the cache lookup) + features
  2. features-only model (no embedding, or embedder mismatch)
  3. heuristic rules (no model file)

Guards: per-tenant minimum tier, and a context-length guard that moves a request up to a tier
whose models can hold the prompt.

Fallback goes UP only: if every small-tier target fails, the request is retried on medium and then
frontier models, never silently downgraded to a weaker model.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gateway.auth.tenants import Tenant
from gateway.cache.embeddings import BatchingEmbedder
from gateway.cache.keys import normalize
from gateway.errors import InvalidRequestError, ModelNotFoundError
from gateway.providers.base import Target
from gateway.providers.registry import ProviderRegistry
from gateway.router.classifier import LogisticModel
from gateway.router.features import extract_features, heuristic_score
from gateway.schemas import ChatCompletionRequest
from gateway.tokens import content_text, estimate_prompt_tokens

log = logging.getLogger(__name__)

TIERS = ("small", "medium", "frontier")
AUTO = "auto"


@dataclass
class RoutingConfig:
    small_threshold: float = 0.35
    frontier_threshold: float = 0.70
    tiers: dict[str, list[str]] = field(default_factory=dict)  # tier -> ["provider/model", ...]
    max_context: dict[str, int] = field(default_factory=dict)  # tier -> max prompt tokens

    @classmethod
    def from_dict(cls, raw: dict) -> RoutingConfig:
        return cls(
            small_threshold=float(raw.get("small_threshold", 0.35)),
            frontier_threshold=float(raw.get("frontier_threshold", 0.70)),
            tiers={k: list(v) for k, v in raw.get("tiers", {}).items()},
            max_context={k: int(v) for k, v in raw.get("max_context", {}).items()},
        )


@dataclass
class RouteDecision:
    tier: str
    score: float | None
    source: str  # "model" | "features_model" | "heuristic" | "forced" | ...
    chain: list[Target]
    reasons: list[str] = field(default_factory=list)

    def header(self) -> str:
        score = f";score={self.score:.3f}" if self.score is not None else ""
        why = f";why={'+'.join(self.reasons)}" if self.reasons else ""
        return f"tier={self.tier}{score};src={self.source}{why}"


def is_routed(model: str) -> bool:
    return model == AUTO or model.startswith(AUTO + ":")


class SemanticRouter:
    def __init__(
        self,
        registry: ProviderRegistry,
        config: RoutingConfig,
        *,
        model: LogisticModel | None = None,
        features_model: LogisticModel | None = None,
        embedder: BatchingEmbedder | None = None,
        embedder_id: str | None = None,
        embed_timeout_s: float = 0.010,
        candidate: LogisticModel | None = None,
        canary_percent: float = 0.0,
    ) -> None:
        self.registry = registry
        self.cfg = config
        self.model = model
        self.features_model = features_model
        self.embedder = embedder
        self.embedder_id = embedder_id
        self.embed_timeout_s = embed_timeout_s
        if model is not None and model.embedder != embedder_id:
            log.warning(
                "router model %s was trained on embedder %s but runtime uses %s; using features only",
                model.version, model.embedder, embedder_id,
            )
            self.model = None
        # A candidate model is scored on every request (shadow); ``canary_percent`` of traffic is
        # routed by it. Promote it by renaming its file to the full model once metrics look good.
        self.candidate = candidate if candidate is not None and candidate.embedder == embedder_id else None
        self.canary_percent = canary_percent
        self.on_canary: Callable[[str, str], None] | None = None

    # -- scoring ------------------------------------------------------------------------------
    async def score(
        self, req: ChatCompletionRequest, embedding: np.ndarray | None
    ) -> tuple[float, str]:
        feats = extract_features(req)
        needs_embedding = self.model is not None or self.candidate is not None
        if needs_embedding and embedding is None and self.embedder is not None:
            text = normalize(content_text(req.messages[-1].content))
            try:
                embedding = await asyncio.wait_for(self.embedder.embed_one(text), self.embed_timeout_s)
            except Exception:
                embedding = None
        stable = self._stable_score(feats, embedding)
        if self.candidate is not None and embedding is not None:
            candidate_score = self.candidate.score(np.concatenate([embedding, feats]))
            if self.on_canary is not None:
                self.on_canary(self.tier_for(stable[0]), self.tier_for(candidate_score))
            if self._in_canary(req):
                return candidate_score, "canary"
        return stable

    def _stable_score(self, feats: np.ndarray, embedding: np.ndarray | None) -> tuple[float, str]:
        if self.model is not None and embedding is not None:
            return self.model.score(np.concatenate([embedding, feats])), "model"
        if self.features_model is not None:
            return self.features_model.score(feats), "features_model"
        return heuristic_score(feats), "heuristic"

    def _in_canary(self, req: ChatCompletionRequest) -> bool:
        """Deterministic per prompt, so the same question always gets the same model."""
        if self.canary_percent <= 0:
            return False
        digest = hashlib.blake2b(content_text(req.messages[-1].content).encode(), digest_size=4).digest()
        return int.from_bytes(digest, "big") % 10_000 < self.canary_percent * 100

    def update_config(self, raw: dict) -> None:
        """Hot-swap tiers/thresholds after a control-plane change (no restart)."""
        self.cfg = RoutingConfig.from_dict(raw)

    def tier_for(self, score: float) -> str:
        if score < self.cfg.small_threshold:
            return "small"
        if score < self.cfg.frontier_threshold:
            return "medium"
        return "frontier"

    # -- routing ------------------------------------------------------------------------------
    async def route(
        self, tenant: Tenant, req: ChatCompletionRequest, embedding: np.ndarray | None = None
    ) -> RouteDecision:
        reasons: list[str] = []
        if req.model == AUTO:
            score, source = await self.score(req, embedding)
            tier = self.tier_for(score)
        else:
            tier = req.model.split(":", 1)[1]
            if tier not in TIERS:
                raise InvalidRequestError(f"unknown tier '{tier}'; use one of {', '.join(TIERS)}")
            score, source = None, "forced"

        if tenant.min_tier and TIERS.index(tier) < TIERS.index(tenant.min_tier):
            tier = tenant.min_tier
            reasons.append("tenant_min_tier")

        prompt_tokens = estimate_prompt_tokens(req)
        while tier != "frontier" and prompt_tokens > self.cfg.max_context.get(tier, 10**9):
            tier = TIERS[TIERS.index(tier) + 1]
            reasons.append("context_length")

        chain = self._chain_from(tier)
        if not chain:
            raise ModelNotFoundError(f"no configured targets for tier '{tier}' or above")
        return RouteDecision(tier, score, source, chain, reasons)

    def _chain_from(self, tier: str) -> list[Target]:
        chain: list[Target] = []
        for t in TIERS[TIERS.index(tier):]:
            for target in self._tier_targets(t):
                if target not in chain:
                    chain.append(target)
        return chain

    def _tier_targets(self, tier: str) -> list[Target]:
        """The tier's configured targets whose provider this deployment actually has."""
        targets: list[Target] = []
        for name in self.cfg.tiers.get(tier, []):
            try:
                target = self.registry.resolve(name)
            except ModelNotFoundError:
                continue  # provider not configured in this deployment
            if target.provider in self.registry.adapters:
                targets.append(target)
        return targets

    def describe(self) -> dict:
        """Thresholds and per-tier targets as this pod sees them (for /v1/explain)."""
        return {
            "small_threshold": self.cfg.small_threshold,
            "frontier_threshold": self.cfg.frontier_threshold,
            "tiers": {t: [str(x) for x in self._tier_targets(t)] for t in TIERS},
        }


def model_slug(embedder_id: str) -> str:
    """File-name-safe embedder id: "openai:BAAI/bge-small:384" -> "openai_BAAI_bge-small_384"."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", embedder_id).strip("_")


def full_model_path(directory: str | Path, embedder_id: str) -> Path:
    return Path(directory) / f"router-full--{model_slug(embedder_id)}.npz"


def candidate_model_path(directory: str | Path, embedder_id: str) -> Path:
    return Path(directory) / f"router-candidate--{model_slug(embedder_id)}.npz"


def load_candidate(directory: str | Path, embedder_id: str | None) -> LogisticModel | None:
    if embedder_id is None:
        return None
    path = candidate_model_path(directory, embedder_id)
    return LogisticModel.load(path) if path.exists() else None


def load_models(
    directory: str | Path, embedder_id: str | None
) -> tuple[LogisticModel | None, LogisticModel | None]:
    """Load the full model trained on ``embedder_id`` (one file per embedder) and the shared
    features-only model. A full model for a different embedder is never returned."""
    d = Path(directory)
    feats_path = d / "router-features.npz"
    feats = LogisticModel.load(feats_path) if feats_path.exists() else None
    full = None
    if embedder_id is not None:
        path = full_model_path(d, embedder_id)
        if path.exists():
            candidate = LogisticModel.load(path)
            full = candidate if candidate.embedder == embedder_id else None
        if full is None:
            log.info("no router model for embedder %s in %s; using the features model", embedder_id, d)
    return full, feats
