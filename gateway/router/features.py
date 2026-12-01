"""Cheap, hand-crafted prompt features for the complexity classifier.

All features are computed from the request text with regexes and counts: microseconds per request,
no model calls. They capture signals an embedding of the last message alone can miss (conversation
length, code blocks, tools, explicit "step by step" style instructions).
"""

from __future__ import annotations

import math
import re

import numpy as np

from gateway.schemas import ChatCompletionRequest
from gateway.tokens import content_text

REASONING_WORDS = re.compile(
    r"\b(why|explain|prove|derive|analy[sz]e|compare|contrast|design|architect|optimi[sz]e|debug|"
    r"refactor|implement|trade-?offs?|evaluate|critique|plan|strategy|step[- ]by[- ]step|reason|"
    r"algorithm|complexity|proof|theorem|calculate|estimate|investigate|diagnose|recommend)\b",
    re.I,
)
SIMPLE_WORDS = re.compile(
    r"\b(translate|define|definition|what is|who is|who was|capital|convert|spell|synonym|antonym|"
    r"classify|extract|yes or no|true or false|positive or negative|sentiment|fix the grammar|"
    r"rephrase|summari[sz]e this sentence|how do you say|meaning of|abbreviation)\b",
    re.I,
)
CODE_HINTS = re.compile(r"(```|\bdef |\bclass |\bfunction\b|\bimport |SELECT |=>|\breturn\b|[{};]\s*$)", re.M)
MATH_HINTS = re.compile(r"(\d+\s*[-+*/^=]\s*\d+|\b(integral|derivative|matrix|probability|equation)\b)", re.I)
SENTENCE_END = re.compile(r"[.!?](\s|$)")
LIST_ITEM = re.compile(r"^\s*(\d+[.)]|[-*•])\s+", re.M)

FEATURE_NAMES = [
    "log_last_chars",
    "log_total_chars",
    "turns",
    "has_code_block",
    "code_hints",
    "math_hints",
    "reasoning_words",
    "simple_words",
    "questions",
    "has_tools",
    "log_system_chars",
    "constraints",
]


def extract_features(req: ChatCompletionRequest) -> np.ndarray:
    last = content_text(req.messages[-1].content)
    total = sum(len(content_text(m.content)) for m in req.messages)
    system = sum(len(content_text(m.content)) for m in req.messages if m.role in ("system", "developer"))
    turns = sum(1 for m in req.messages if m.role in ("user", "assistant"))
    return np.array(
        [
            math.log1p(len(last)),
            math.log1p(total),
            min(turns, 20) / 4,
            1.0 if "```" in last else 0.0,
            min(len(CODE_HINTS.findall(last)), 20) / 4,
            min(len(MATH_HINTS.findall(last)), 10) / 2,
            min(len(REASONING_WORDS.findall(last)), 10) / 2,
            min(len(SIMPLE_WORDS.findall(last)), 5),
            min(last.count("?"), 5),
            1.0 if req.tools else 0.0,
            math.log1p(system),
            min(len(SENTENCE_END.findall(last)) + len(LIST_ITEM.findall(last)), 30) / 5,
        ],
        dtype=np.float32,
    )


def heuristic_score(features: np.ndarray) -> float:
    """Rule-of-thumb complexity in [0, 1], used when no trained model is available."""
    f = dict(zip(FEATURE_NAMES, features.tolist(), strict=True))
    z = (
        -3.0
        + 0.45 * f["log_last_chars"]
        + 1.2 * f["has_code_block"]
        + 0.5 * f["code_hints"]
        + 0.6 * f["math_hints"]
        + 1.4 * f["reasoning_words"]
        - 1.5 * f["simple_words"]
        + 0.8 * f["has_tools"]
        + 0.4 * f["constraints"]
        + 0.3 * f["turns"]
    )
    return 1.0 / (1.0 + math.exp(-z))
