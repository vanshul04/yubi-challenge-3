"""Core data structures for the Adversarial Market-Making Agent."""

from __future__ import annotations

import math
from dataclasses import dataclass

_VALID_TRADE_SIDES = (-1, 0, 1)


def _require_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


@dataclass(frozen=True, slots=True)
class OrderBookSnapshot:
    """Immutable top-of-book and last-trade market snapshot."""

    timestamp_ms: int
    best_bid: float
    best_ask: float
    bid_size: float
    ask_size: float
    last_trade_price: float
    last_trade_size: float
    last_trade_side: int

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ms, bool) or not isinstance(self.timestamp_ms, int):
            raise ValueError(f"timestamp_ms must be an int, got {self.timestamp_ms!r}")
        if self.timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be non-negative, got {self.timestamp_ms}")

        _require_finite("best_bid", self.best_bid)
        _require_finite("best_ask", self.best_ask)
        _require_finite("bid_size", self.bid_size)
        _require_finite("ask_size", self.ask_size)
        _require_finite("last_trade_price", self.last_trade_price)
        _require_finite("last_trade_size", self.last_trade_size)

        if self.best_bid < 0.0 or self.best_ask < 0.0 or self.last_trade_price < 0.0:
            raise ValueError(
                "Prices must be non-negative: "
                f"best_bid={self.best_bid}, best_ask={self.best_ask}, "
                f"last_trade_price={self.last_trade_price}"
            )
        if self.bid_size < 0.0 or self.ask_size < 0.0 or self.last_trade_size < 0.0:
            raise ValueError(
                "Sizes must be non-negative: "
                f"bid_size={self.bid_size}, ask_size={self.ask_size}, "
                f"last_trade_size={self.last_trade_size}"
            )
        if self.best_bid > self.best_ask:
            raise ValueError(
                f"Crossed market: best_bid ({self.best_bid}) > best_ask ({self.best_ask})"
            )
        if isinstance(self.last_trade_side, bool) or self.last_trade_side not in _VALID_TRADE_SIDES:
            raise ValueError(
                f"last_trade_side must be one of {_VALID_TRADE_SIDES}, got {self.last_trade_side!r}"
            )

    @property
    def mid_price(self) -> float:
        """Simple arithmetic mid-price of the best bid and best ask."""
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def market_spread(self) -> float:
        """Top-of-book bid-ask spread."""
        return self.best_ask - self.best_bid

    @property
    def microprice(self) -> float:
        """Volume-weighted mid-price using opposite-side top-of-book sizes."""
        total_size = self.bid_size + self.ask_size
        if total_size == 0.0:
            return self.mid_price
        return (self.best_bid * self.ask_size + self.best_ask * self.bid_size) / total_size


@dataclass(frozen=True, slots=True)
class QuoteAction:
    """Immutable two-sided quote decision returned by the market-making agent."""

    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float
    halted: bool = False
    halt_reason: str | None = None

    def __post_init__(self) -> None:
        _require_finite("bid_price", self.bid_price)
        _require_finite("ask_price", self.ask_price)
        _require_finite("bid_size", self.bid_size)
        _require_finite("ask_size", self.ask_size)

        if self.bid_price < 0.0 or self.ask_price < 0.0:
            raise ValueError(
                f"Quote prices must be non-negative: bid_price={self.bid_price}, ask_price={self.ask_price}"
            )
        if self.bid_size < 0.0 or self.ask_size < 0.0:
            raise ValueError(
                f"Quote sizes must be non-negative: bid_size={self.bid_size}, ask_size={self.ask_size}"
            )
        if (
            not self.halted
            and self.bid_size > 0.0
            and self.ask_size > 0.0
            and self.bid_price > self.ask_price
        ):
            raise ValueError(
                f"Crossed quote: bid_price ({self.bid_price}) > ask_price ({self.ask_price})"
            )


@dataclass(slots=True)
class AgentMetrics:
    """Mutable state tracker for agent PnL, inventory, fills, and risk invariants."""

    cash: float = 0.0
    inventory: float = 0.0
    max_inventory_seen: float = 0.0
    peak_pnl: float = 0.0
    max_drawdown: float = 0.0
    total_volume: float = 0.0
    fills_count: int = 0
    adverse_fills_count: int = 0
    invariant_violations: int = 0

    def mark_to_market(self, mid_price: float) -> float:
        """Compute current mark-to-market equity at the given reference mid-price."""
        return self.cash + self.inventory * mid_price
