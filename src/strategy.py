"""Asymmetric Avellaneda-Stoikov market-making quoting engine."""

from __future__ import annotations

import math

from src.toxicity import MicrostructureSignals, ToxicFlowEstimator
from src.types import OrderBookSnapshot, QuoteAction


def _round_bid_to_tick(price: float, tick_size: float) -> float:
    ticks = math.floor(price / tick_size + 1e-9)
    return round(max(tick_size, ticks * tick_size), 6)


def _round_ask_to_tick(price: float, tick_size: float) -> float:
    ticks = math.ceil(price / tick_size - 1e-9)
    return round(max(tick_size, ticks * tick_size), 6)


class AdaptiveMarketMaker:
    """Microprice-anchored Avellaneda-Stoikov quoter with asymmetric toxicity defense."""

    __slots__ = (
        "gamma",
        "kappa",
        "base_size",
        "tick_size",
        "horizon_steps",
        "toxic_mult",
        "jump_z_threshold",
        "jump_mult",
        "max_jump_penalty",
        "opposite_tighten",
        "min_opposite_mult",
        "min_size_factor",
        "estimator",
        "last_signals",
    )

    def __init__(
        self,
        gamma: float = 0.1,
        kappa: float = 22.0,
        base_size: float = 10.0,
        tick_size: float = 0.01,
        horizon_steps: float = 100.0,
        toxic_mult: float = 7.5,
        jump_z_threshold: float = 3.0,
        jump_mult: float = 0.5,
        max_jump_penalty: float = 10.0,
        opposite_tighten: float = 0.10,
        min_opposite_mult: float = 0.85,
        min_size_factor: float = 0.1,
        estimator: ToxicFlowEstimator | None = None,
    ) -> None:
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {gamma!r}")
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ValueError(f"kappa must be > 0, got {kappa!r}")
        if not math.isfinite(base_size) or base_size <= 0.0:
            raise ValueError(f"base_size must be > 0, got {base_size!r}")
        if not math.isfinite(tick_size) or tick_size <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {tick_size!r}")
        if not math.isfinite(horizon_steps) or horizon_steps <= 0.0:
            raise ValueError(f"horizon_steps must be > 0, got {horizon_steps!r}")
        if not math.isfinite(toxic_mult) or toxic_mult < 0.0:
            raise ValueError(f"toxic_mult must be >= 0, got {toxic_mult!r}")
        if not math.isfinite(jump_z_threshold) or jump_z_threshold < 0.0:
            raise ValueError(f"jump_z_threshold must be >= 0, got {jump_z_threshold!r}")
        if not math.isfinite(jump_mult) or jump_mult < 0.0:
            raise ValueError(f"jump_mult must be >= 0, got {jump_mult!r}")
        if not math.isfinite(max_jump_penalty) or max_jump_penalty < 0.0:
            raise ValueError(f"max_jump_penalty must be >= 0, got {max_jump_penalty!r}")
        if not math.isfinite(opposite_tighten) or not (0.0 <= opposite_tighten <= 1.0):
            raise ValueError(f"opposite_tighten must be in [0, 1], got {opposite_tighten!r}")
        if not math.isfinite(min_opposite_mult) or not (0.0 < min_opposite_mult <= 1.0):
            raise ValueError(f"min_opposite_mult must be in (0, 1], got {min_opposite_mult!r}")
        if not math.isfinite(min_size_factor) or not (0.0 <= min_size_factor <= 1.0):
            raise ValueError(f"min_size_factor must be in [0, 1], got {min_size_factor!r}")

        self.gamma = gamma
        self.kappa = kappa
        self.base_size = base_size
        self.tick_size = tick_size
        self.horizon_steps = horizon_steps
        self.toxic_mult = toxic_mult
        self.jump_z_threshold = jump_z_threshold
        self.jump_mult = jump_mult
        self.max_jump_penalty = max_jump_penalty
        self.opposite_tighten = opposite_tighten
        self.min_opposite_mult = min_opposite_mult
        self.min_size_factor = min_size_factor
        self.estimator = estimator if estimator is not None else ToxicFlowEstimator()
        self.last_signals: MicrostructureSignals | None = None

    def quote(
        self,
        snap: OrderBookSnapshot,
        inventory: float,
        time_remaining_frac: float = 0.5,
    ) -> QuoteAction:
        """Compute asymmetric bid/ask quotes for the current order book snapshot."""
        if not math.isfinite(inventory):
            raise ValueError(f"inventory must be finite, got {inventory!r}")
        if not math.isfinite(time_remaining_frac):
            raise ValueError(f"time_remaining_frac must be finite, got {time_remaining_frac!r}")

        signals = self.estimator.update(snap)
        self.last_signals = signals

        tau = max(0.0, time_remaining_frac) * self.horizon_steps
        sigma_sq = signals.sigma * signals.sigma

        # Avellaneda-Stoikov reservation price & optimal base half-spread anchored at microprice.
        reservation_price = snap.microprice - inventory * self.gamma * sigma_sq * tau
        delta_base = 0.5 * (
            self.gamma * sigma_sq * tau
            + (2.0 / self.gamma) * math.log1p(self.gamma / self.kappa)
        )

        # Composite directional toxicity pressure: realized flow (VPIN) + leading book thinning (OBI).
        # Positive obi (bid_size > ask_size, thin asks) aligns with positive signed_vpin (buyer sweeps).
        directional_pressure = max(-1.0, min(1.0, 0.7 * signals.signed_vpin + 0.3 * signals.obi))
        pressure_sq = directional_pressure * directional_pressure
        abs_pressure = abs(directional_pressure)
        jump_excess = max(0.0, signals.jump_zscore - self.jump_z_threshold)
        jump_penalty = min(self.max_jump_penalty, self.jump_mult * jump_excess)

        if directional_pressure > 0.0:
            # Upward sweep pressure lifting asks: widen & throttle ask, keep bid slightly tighter.
            ask_mult = 1.0 + self.toxic_mult * pressure_sq + jump_penalty
            bid_mult = max(self.min_opposite_mult, 1.0 - self.opposite_tighten * abs_pressure)
            ask_throttle = max(
                self.min_size_factor,
                1.0 - abs_pressure - 0.1 * jump_penalty,
            )
            bid_size = self.base_size
            ask_size = self.base_size * ask_throttle
        elif directional_pressure < 0.0:
            # Downward sweep pressure hitting bids: widen & throttle bid, keep ask slightly tighter.
            bid_mult = 1.0 + self.toxic_mult * pressure_sq + jump_penalty
            ask_mult = max(self.min_opposite_mult, 1.0 - self.opposite_tighten * abs_pressure)
            bid_throttle = max(
                self.min_size_factor,
                1.0 - abs_pressure - 0.1 * jump_penalty,
            )
            bid_size = self.base_size * bid_throttle
            ask_size = self.base_size
        else:
            # Neutral flow: apply jump defense symmetrically if a flash move occurs.
            bid_mult = 1.0 + jump_penalty
            ask_mult = 1.0 + jump_penalty
            neutral_throttle = (
                max(self.min_size_factor, 1.0 - 0.1 * jump_penalty)
                if jump_penalty > 0.0
                else 1.0
            )
            bid_size = self.base_size * neutral_throttle
            ask_size = self.base_size * neutral_throttle

        bid_half_spread = delta_base * bid_mult
        ask_half_spread = delta_base * ask_mult

        raw_bid = max(self.tick_size, reservation_price - bid_half_spread)
        raw_ask = max(round(raw_bid + self.tick_size, 6), reservation_price + ask_half_spread)

        bid_price = _round_bid_to_tick(raw_bid, self.tick_size)
        ask_price = _round_ask_to_tick(raw_ask, self.tick_size)
        min_ask = round(bid_price + self.tick_size, 6)
        if ask_price < min_ask:
            ask_price = min_ask

        return QuoteAction(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=round(bid_size, 6),
            ask_size=round(ask_size, 6),
        )
