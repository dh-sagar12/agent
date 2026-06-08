from __future__ import annotations

from dataclasses import dataclass, field

# USD per 1 token (input, output). Source: OpenAI public pricing.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15 / 1_000_000, 0.60 / 1_000_000),
    "gpt-4o": (2.50 / 1_000_000, 10.00 / 1_000_000),
    "gpt-4.1-mini": (0.40 / 1_000_000, 1.60 / 1_000_000),
}

# Fallback used for unknown models so cost tracking never silently reads as $0.
DEFAULT_PRICING: tuple[float, float] = (0.15 / 1_000_000, 0.60 / 1_000_000)


class BudgetExceeded(Exception):
    def __init__(self, reason: str, calls: int, cost_usd: float) -> None:
        self.reason = reason
        self.calls = calls
        self.cost_usd = cost_usd
        super().__init__(reason)


@dataclass
class BudgetEnforcer:
    """Tracks LLM call count and monetary cost against hard limits."""

    max_calls: int = 10
    max_cost_usd: float = 0.20
    model: str = "gpt-4o-mini"

    calls: int = field(default=0, init=False)
    cost_usd: float = field(default=0.0, init=False)

    def check(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"LLM call budget exhausted ({self.calls}/{self.max_calls} calls used)",
                self.calls,
                self.cost_usd,
            )
        if self.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(
                f"Cost budget exhausted (${self.cost_usd:.4f}/${self.max_cost_usd:.2f} spent)",
                self.calls,
                self.cost_usd,
            )

    def price_of(self, input_tokens: int, output_tokens: int) -> float:
        in_rate, out_rate = MODEL_PRICING.get(self.model, DEFAULT_PRICING)
        return input_tokens * in_rate + output_tokens * out_rate

    def record_call(self, input_tokens: int, output_tokens: int) -> float:
        self.calls += 1
        cost = self.price_of(input_tokens, output_tokens)
        self.cost_usd += cost
        return cost

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls)

    @property
    def remaining_cost(self) -> float:
        return max(0.0, self.max_cost_usd - self.cost_usd)

    def status_line(self) -> str:
        return (
            f"budget: calls {self.calls}/{self.max_calls}, "
            f"cost ${self.cost_usd:.4f}/${self.max_cost_usd:g}"
        )
