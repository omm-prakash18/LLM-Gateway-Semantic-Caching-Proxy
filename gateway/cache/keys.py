"""Cache policy: what may be cached, and what must match before an answer can be reused.

Namespace (must match EXACTLY): requested model, system prompt, every earlier turn of the
conversation, tools, tool_choice, response_format, stop sequences and a temperature bucket.
Query (matched by SIMILARITY): only the final user message.

Why only the final message is fuzzy-matched: an answer is only valid for the context it was
generated in. Two users asking "and what about Rome?" after different conversations must never
share an answer, while "What's the capital of France?" vs "what is France's capital" in the same
(empty) context may.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import orjson

from gateway.auth.tenants import Tenant
from gateway.schemas import ChatCompletionRequest
from gateway.tokens import content_text

_WS = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class CachePolicy:
    max_temperature: float = 0.3


@dataclass(frozen=True, slots=True)
class CacheKey:
    namespace: str  # hex digest of the exact-match context
    query: str  # normalized final user message (what gets embedded)
    exact: str  # hex digest of namespace + query


def not_cacheable_reason(req: ChatCompletionRequest, tenant: Tenant, policy: CachePolicy) -> str | None:
    if not tenant.cache_enabled:
        return "tenant_disabled"
    # Missing temperature is treated as deterministic enough to cache; clients that want fresh
    # creative output either set a temperature or send Cache-Control: no-store.
    if req.temperature is not None and req.temperature > policy.max_temperature:
        return "temperature"
    extra = req.model_extra or {}
    if (extra.get("n") or 1) > 1:
        return "n_gt_1"
    last = req.messages[-1]
    if last.role != "user":
        return "last_message_not_user"  # e.g. a tool result in an agent loop
    if not content_text(last.content).strip():
        return "no_text"
    if isinstance(last.content, list) and any(p.get("type") != "text" for p in last.content):
        return "multimodal"
    return None


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _digest(obj: Any) -> str:
    return hashlib.sha256(orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)).hexdigest()


def build_key(req: ChatCompletionRequest) -> CacheKey:
    context = {
        "model": req.model,
        "history": [m.model_dump(exclude_none=True) for m in req.messages[:-1]],
        "tools": req.tools,
        "tool_choice": req.tool_choice,
        "response_format": req.response_format,
        "stop": req.stop,
        "temperature_bucket": round(req.temperature or 0.0, 1),
    }
    namespace = _digest(context)[:32]
    query = normalize(content_text(req.messages[-1].content))
    exact = hashlib.sha256(f"{namespace}\x00{query}".encode()).hexdigest()
    return CacheKey(namespace=namespace, query=query, exact=exact)
