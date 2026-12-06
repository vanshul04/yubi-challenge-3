"""Naive fixed-spread symmetric market-making baseline."""

from __future__ import annotations

import math

from src.types import OrderBookSnapshot, QuoteAction


def _round_bid_to_tick(price: float, tick_size: float) -> float:
    ticks = math.floor(price / tick_size + 1e-9)
    return round(max(tick_size, ticks * tick_size), 6)


def _round_ask_to_tick(price: float, tick_size: float) -> float:
    ticks = math.ceil(price / tick_size - 1e-9)
    return round(max(tick_size, ticks * tick_size), 6)


class NaiveSymmetricMarketMaker:
    """Standard fixed-spread symmetric quoter with basic inventory clipping."""

    __slots__ = ("half_spread", "base_size", "tick_size", "max_inventory")

    def __init__(
        self,
        half_spread: float = 0.06,
        base_size: float = 10.0,
        tick_size: float = 0.01,
        max_inventory: float = 100.0,
    ) -> None:
        if not math.isfinite(half_spread) or half_spread <= 0.0:
            raise ValueError(f"half_spread must be > 0, got {half_spread!r}")
        if not math.isfinite(base_size) or base_size <= 0.0:
            raise ValueError(f"base_size must be > 0, got {base_size!r}")
        if not math.isfinite(tick_size) or tick_size <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {tick_size!r}")
        if not math.isfinite(max_inventory) or max_inventory <= 0.0:
            raise ValueError(f"max_inventory must be > 0, got {max_inventory!r}")

        self.half_spread = half_spread
        self.base_size = base_size
        self.tick_size = tick_size
        self.max_inventory = max_inventory

    def quote(
        self,
        snap: OrderBookSnapshot,
        inventory: float,
        time_remaining_frac: float = 0.5,
    ) -> QuoteAction:
        """Quote fixed symmetric spread around mid_price with hard inventory clipping."""
        del time_remaining_frac
        mid = snap.mid_price
        bid_price = _round_bid_to_tick(mid - self.half_spread, self.tick_size)
        ask_price = _round_ask_to_tick(mid + self.half_spread, self.tick_size)
        min_ask = round(bid_price + self.tick_size, 6)
        if ask_price < min_ask:
            ask_price = min_ask

        bid_size = round(min(self.base_size, max(0.0, self.max_inventory - inventory)), 6)
        ask_size = round(min(self.base_size, max(0.0, self.max_inventory + inventory)), 6)

        return QuoteAction(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=bid_size,
            ask_size=ask_size,
        )

    def get_safe_quote(
        self,
        snap: OrderBookSnapshot,
        inventory: float,
        current_drawdown: float,
        time_remaining_frac: float = 0.5,
    ) -> QuoteAction:
        """Unified simulator interface (no drawdown kill-switch or toxicity defense)."""
        del current_drawdown
        return self.quote(snap, inventory, time_remaining_frac=time_remaining_frac)
