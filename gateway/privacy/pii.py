"""PII detection and redaction.

Regex detectors for common structured identifiers. Card numbers are confirmed with the Luhn
checksum, so ordinary long numbers (order ids, timestamps) are not flagged. This is a pragmatic
first line of defense for structured PII; free-text names and addresses need an NER model, which
can be added behind the same ``find_pii`` interface.

Modes (per tenant, default from GW_PII_MODE):
  off       no detection
  no_cache  requests with PII are answered but never embedded or cached (nothing lands in Redis)
  redact    PII is replaced with placeholders such as [EMAIL] before the request goes anywhere:
            providers, cache, logs
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from gateway.schemas import ChatCompletionRequest, ChatMessage

PiiMode = Literal["off", "no_cache", "redact"]

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("PHONE", re.compile(
        r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?"  # optional country code
        r"(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])"  # area code
        r"\d{3,4}[\s.-]\d{3,4}(?![\w-])"
    )),
    ("IP", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
]


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_pii(text: str) -> list[tuple[str, int, int]]:
    """Return (kind, start, end) for each PII match, earliest first, without overlaps."""
    found: list[tuple[str, int, int]] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span()
            if any(start < e and end > s for s, e in taken):
                continue
            if kind == "CARD":
                digits = re.sub(r"\D", "", m.group())
                if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                    continue
            found.append((kind, start, end))
            taken.append((start, end))
    return sorted(found, key=lambda f: f[1])


def redact_text(text: str) -> tuple[str, Counter[str]]:
    kinds: Counter[str] = Counter()
    out, last = [], 0
    for kind, start, end in find_pii(text):
        out.append(text[last:start])
        out.append(f"[{kind}]")
        kinds[kind] += 1
        last = end
    out.append(text[last:])
    return "".join(out), kinds


def _redact_content(content: str | list[dict[str, Any]] | None) -> tuple[Any, Counter[str]]:
    if content is None:
        return None, Counter()
    if isinstance(content, str):
        return redact_text(content)
    total: Counter[str] = Counter()
    parts = []
    for part in content:
        if part.get("type") == "text":
            text, kinds = redact_text(part.get("text", ""))
            total += kinds
            parts.append({**part, "text": text})
        else:
            parts.append(part)
    return parts, total


def scan_request(req: ChatCompletionRequest) -> Counter[str]:
    kinds: Counter[str] = Counter()
    for m in req.messages:
        texts = [m.content] if isinstance(m.content, str) else [
            p.get("text", "") for p in (m.content or []) if p.get("type") == "text"
        ]
        for text in texts:
            kinds.update(kind for kind, _, _ in find_pii(text or ""))
    return kinds


def redact_request(req: ChatCompletionRequest) -> tuple[ChatCompletionRequest, Counter[str]]:
    total: Counter[str] = Counter()
    messages: list[ChatMessage] = []
    for m in req.messages:
        content, kinds = _redact_content(m.content)
        total += kinds
        messages.append(m.model_copy(update={"content": content}))
    if not total:
        return req, total
    return req.model_copy(update={"messages": messages}), total
