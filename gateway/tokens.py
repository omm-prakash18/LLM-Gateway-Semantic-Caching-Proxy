"""Cheap token estimation used for admission control (rate limits, routing guards).

Exact counts come back from the provider in ``usage``; on the hot path we only need a fast,
slightly pessimistic estimate, so we avoid running a tokenizer (CPU-heavy on long prompts).
"""

from __future__ import annotations

from typing import Any

from gateway.schemas import ChatCompletionRequest

CHARS_PER_TOKEN = 4
PER_MESSAGE_OVERHEAD = 4


def content_text(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def estimate_prompt_tokens(req: ChatCompletionRequest) -> int:
    chars = sum(len(content_text(m.content)) for m in req.messages)
    return chars // CHARS_PER_TOKEN + PER_MESSAGE_OVERHEAD * len(req.messages)


def estimate_text_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)
