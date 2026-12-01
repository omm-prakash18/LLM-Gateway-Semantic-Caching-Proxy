"""Token pricing, used to compute actual and counterfactual cost per request."""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path

from gateway.schemas import Usage

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, usage: Usage | None) -> float:
        if usage is None:
            return 0.0
        tokens_in, tokens_out = usage.prompt_tokens, usage.completion_tokens
        return (tokens_in * self.input_per_mtok + tokens_out * self.output_per_mtok) / 1e6


FREE = Price(0.0, 0.0)


class PriceBook:
    def __init__(self, prices: dict[str, Price] | None = None, baseline: str | None = None) -> None:
        self.prices = prices or {}
        self.baseline = baseline
        self._warned: set[str] = set()

    def price(self, target: str) -> Price:
        if target in self.prices:
            return self.prices[target]
        provider = target.split("/", 1)[0]
        wildcard = self.prices.get(f"{provider}/*")
        if wildcard is not None:
            return wildcard
        if target not in self._warned:
            self._warned.add(target)
            log.warning("no price for %s; counting its cost as 0", target)
        return FREE

    def cost(self, target: str, usage: Usage | None) -> float:
        return self.price(target).cost(usage)

    def baseline_cost(self, usage: Usage | None) -> float:
        return self.cost(self.baseline, usage) if self.baseline else 0.0

    @classmethod
    def from_toml(cls, path: str | Path) -> PriceBook:
        p = Path(path)
        if not p.exists():
            log.warning("pricing file %s not found; costs will be 0", p)
            return cls()
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        prices = {
            name: Price(float(v.get("input", 0)), float(v.get("output", 0)))
            for name, v in data.get("models", {}).items()
        }
        return cls(prices, data.get("baseline"))
