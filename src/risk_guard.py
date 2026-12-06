"""Deterministic execution firewall enforcing hard risk and quote invariants."""

from __future__ import annotations

import math

from src.strategy import AdaptiveMarketMaker
from src.types import OrderBookSnapshot, QuoteAction


class InvariantRiskGuard:
    """Wraps AdaptiveMarketMaker to guarantee hard safety invariants on every quote."""

    __slots__ = ("strategy", "max_inventory", "max_drawdown", "tick_size")

    def __init__(
        self,
        strategy: AdaptiveMarketMaker,
        max_inventory: float = 100.0,
        max_drawdown: float = 1000.0,
        tick_size: float | None = None,
    ) -> None:
        if not math.isfinite(max_inventory) or max_inventory <= 0.0:
            raise ValueError(f"max_inventory must be > 0, got {max_inventory!r}")
        if not math.isfinite(max_drawdown) or max_drawdown <= 0.0:
            raise ValueError(f"max_drawdown must be > 0, got {max_drawdown!r}")

        resolved_tick = strategy.tick_size if tick_size is None else tick_size
        if not math.isfinite(resolved_tick) or resolved_tick <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {resolved_tick!r}")

        self.strategy = strategy
        self.max_inventory = max_inventory
        self.max_drawdown = max_drawdown
        self.tick_size = resolved_tick

    def _defensive_zero_quote(self, snap: OrderBookSnapshot) -> QuoteAction:
        mid = snap.mid_price
        bid_price = round(
            max(self.tick_size, math.floor(mid / self.tick_size + 1e-9) * self.tick_size),
            6,
        )
        ask_price = round(
            max(self.tick_size, math.ceil(mid / self.tick_size - 1e-9) * self.tick_size),
            6,
        )
        min_ask = round(bid_price + self.tick_size, 6)
        if ask_price < min_ask:
            ask_price = min_ask
        return QuoteAction(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=0.0,
            ask_size=0.0,
        )

    def get_safe_quote(
        self,
        snap: OrderBookSnapshot,
        inventory: float,
        current_drawdown: float,
        time_remaining_frac: float = 0.5,
    ) -> QuoteAction:
        """Compute a quote guarded by drawdown, tick-validity, inventory, and NaN invariants."""
        # 1. Drawdown Kill-Switch
        if not math.isfinite(current_drawdown) or current_drawdown >= self.max_drawdown:
            halt_bid = snap.best_bid
            halt_ask = (
                round(snap.best_ask + self.tick_size, 6)
                if snap.best_bid == snap.best_ask
                else snap.best_ask
            )
            return QuoteAction(
                bid_price=halt_bid,
                ask_price=halt_ask,
                bid_size=0.0,
                ask_size=0.0,
                halted=True,
                halt_reason="MAX_DRAWDOWN_BREACH",
            )

        # 4. Exception / NaN Fallback around strategy computation
        if not math.isfinite(inventory):
            return self._defensive_zero_quote(snap)

        try:
            action = self.strategy.quote(snap, inventory, time_remaining_frac)
        except Exception:
            return self._defensive_zero_quote(snap)

        if not (
            math.isfinite(action.bid_price)
            and math.isfinite(action.ask_price)
            and math.isfinite(action.bid_size)
            and math.isfinite(action.ask_size)
        ):
            return self._defensive_zero_quote(snap)

        # 2. Positive Non-Crossed Quotes
        bid_price = round(max(self.tick_size, action.bid_price), 6)
        min_ask = round(bid_price + self.tick_size, 6)
        ask_price = round(max(action.ask_price, min_ask), 6)

        # 3. Hard Inventory Envelope
        max_bid_size = max(0.0, self.max_inventory - inventory)
        max_ask_size = max(0.0, self.max_inventory + inventory)
        bid_size = min(max(0.0, action.bid_size), max_bid_size)
        ask_size = min(max(0.0, action.ask_size), max_ask_size)

        return QuoteAction(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=bid_size,
            ask_size=ask_size,
            halted=action.halted,
            halt_reason=action.halt_reason,
        )
