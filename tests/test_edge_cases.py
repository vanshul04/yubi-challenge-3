"""Deterministic unit and edge-case tests for types, toxicity, strategy, and risk guard."""

from __future__ import annotations

import math

import pytest

from src.risk_guard import InvariantRiskGuard
from src.strategy import AdaptiveMarketMaker
from src.toxicity import ToxicFlowEstimator
from src.types import OrderBookSnapshot, QuoteAction


def test_zero_liquidity_and_locked_book() -> None:
    """Zero book depth and locked best_bid == best_ask must never raise or cross quotes."""
    snap = OrderBookSnapshot(
        timestamp_ms=1000,
        best_bid=100.0,
        best_ask=100.0,
        bid_size=0.0,
        ask_size=0.0,
        last_trade_price=100.0,
        last_trade_size=0.0,
        last_trade_side=0,
    )
    assert snap.market_spread == 0.0
    assert snap.mid_price == 100.0
    assert snap.microprice == 100.0

    est = ToxicFlowEstimator()
    signals = est.update(snap)
    assert signals.obi == 0.0
    assert signals.vpin == 0.0
    assert signals.signed_vpin == 0.0

    guard = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=100.0, max_drawdown=1000.0)
    quote = guard.get_safe_quote(snap, inventory=0.0, current_drawdown=0.0)
    assert quote.bid_price >= guard.tick_size
    assert quote.ask_price >= round(quote.bid_price + guard.tick_size, 6)

    halted = guard.get_safe_quote(snap, inventory=0.0, current_drawdown=1000.0)
    assert halted.halted is True
    assert halted.halt_reason == "MAX_DRAWDOWN_BREACH"
    assert halted.bid_price == 100.0
    assert halted.ask_price == 100.01
    assert halted.bid_size == 0.0 and halted.ask_size == 0.0


def test_flash_crash_six_sigma_jump_reaction() -> None:
    """A sudden 6+ sigma downward jump triggers instant jump_zscore and asymmetric bid defense."""
    est = ToxicFlowEstimator(window_size=12, ewma_alpha=0.06)
    mm = AdaptiveMarketMaker(estimator=est)

    # Warm up EWMA volatility with calm +/- 0.02 oscillations
    for i in range(40):
        d = 0.02 if i % 2 == 0 else -0.02
        snap = OrderBookSnapshot(
            timestamp_ms=i * 100,
            best_bid=99.94 + d,
            best_ask=100.06 + d,
            bid_size=50.0,
            ask_size=50.0,
            last_trade_price=100.0 + d,
            last_trade_size=5.0,
            last_trade_side=1 if i % 2 == 0 else -1,
        )
        mm.quote(snap, inventory=0.0)

    calm_sigma = mm.last_signals.sigma
    shock_drop = 6.5 * calm_sigma

    crash_snap = OrderBookSnapshot(
        timestamp_ms=5000,
        best_bid=round(99.94 - shock_drop, 4),
        best_ask=round(100.06 - shock_drop, 4),
        bid_size=3.0,
        ask_size=75.0,
        last_trade_price=round(99.94 - shock_drop, 4),
        last_trade_size=35.0,
        last_trade_side=-1,
    )
    quote = mm.quote(crash_snap, inventory=0.0)
    sig = mm.last_signals

    assert sig is not None
    assert sig.jump_zscore >= 5.0
    assert sig.obi < 0.0
    assert sig.signed_vpin < 0.0
    assert (crash_snap.microprice - quote.bid_price) > (quote.ask_price - crash_snap.microprice)
    assert quote.bid_size < quote.ask_size


def test_boundary_inventory_saturation() -> None:
    """At +/- max_inventory, the saturating side is strictly clamped to 0.0."""
    max_inv = 100.0
    guard = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=max_inv, max_drawdown=1000.0)
    snap = OrderBookSnapshot(
        timestamp_ms=1000,
        best_bid=99.95,
        best_ask=100.05,
        bid_size=50.0,
        ask_size=50.0,
        last_trade_price=100.0,
        last_trade_size=5.0,
        last_trade_side=0,
    )

    long_sat = guard.get_safe_quote(snap, inventory=+max_inv, current_drawdown=0.0)
    assert long_sat.bid_size == 0.0
    assert long_sat.ask_size > 0.0

    short_sat = guard.get_safe_quote(snap, inventory=-max_inv, current_drawdown=0.0)
    assert short_sat.ask_size == 0.0
    assert short_sat.bid_size > 0.0


def test_nan_inf_and_exception_fallback() -> None:
    """Corrupted inputs, NaNs, or strategy exceptions trigger zero-size defensive fallback."""

    class _ExplodingStrategy(AdaptiveMarketMaker):
        def quote(self, snap: OrderBookSnapshot, inventory: float, time_remaining_frac: float = 0.5) -> QuoteAction:
            raise RuntimeError("upstream failure")

    class _NaNStrategy(AdaptiveMarketMaker):
        def quote(self, snap: OrderBookSnapshot, inventory: float, time_remaining_frac: float = 0.5) -> QuoteAction:
            class _BadAction:
                bid_price = float("nan")
                ask_price = 100.05
                bid_size = 5.0
                ask_size = 5.0
                halted = False
                halt_reason = None

            return _BadAction()  # type: ignore[return-value]

    snap = OrderBookSnapshot(
        timestamp_ms=1000,
        best_bid=99.95,
        best_ask=100.05,
        bid_size=50.0,
        ask_size=50.0,
        last_trade_price=100.0,
        last_trade_size=5.0,
        last_trade_side=0,
    )

    guard_exc = InvariantRiskGuard(_ExplodingStrategy(), max_inventory=100.0, max_drawdown=1000.0)
    fallback_exc = guard_exc.get_safe_quote(snap, inventory=0.0, current_drawdown=0.0)
    assert fallback_exc.bid_size == 0.0 and fallback_exc.ask_size == 0.0
    assert guard_exc.tick_size <= fallback_exc.bid_price < fallback_exc.ask_price

    guard_nan_out = InvariantRiskGuard(_NaNStrategy(), max_inventory=100.0, max_drawdown=1000.0)
    fallback_nan_out = guard_nan_out.get_safe_quote(snap, inventory=0.0, current_drawdown=0.0)
    assert fallback_nan_out.bid_size == 0.0 and fallback_nan_out.ask_size == 0.0
    assert math.isfinite(fallback_nan_out.bid_price) and math.isfinite(fallback_nan_out.ask_price)
    assert guard_nan_out.tick_size <= fallback_nan_out.bid_price < fallback_nan_out.ask_price

    guard_normal = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=100.0, max_drawdown=1000.0)
    for bad_inv in (float("nan"), float("inf"), float("-inf")):
        fb = guard_normal.get_safe_quote(snap, inventory=bad_inv, current_drawdown=0.0)
        assert fb.bid_size == 0.0 and fb.ask_size == 0.0
        assert math.isfinite(fb.bid_price) and math.isfinite(fb.ask_price)
        assert guard_normal.tick_size <= fb.bid_price < fb.ask_price

    # OrderBookSnapshot input validation guards
    with pytest.raises(ValueError):
        OrderBookSnapshot(1, 101.0, 100.0, 10.0, 10.0, 100.0, 1.0, 0)
    with pytest.raises(ValueError):
        OrderBookSnapshot(1, -1.0, 100.0, 10.0, 10.0, 100.0, 1.0, 0)
    with pytest.raises(ValueError):
        OrderBookSnapshot(1, 99.0, 100.0, 10.0, 10.0, 100.0, 1.0, 2)


def test_ring_buffer_constancy_over_50k_updates() -> None:
    """Ring buffers stay strictly bounded to window_size after 50,000 updates."""
    window_size = 16
    est = ToxicFlowEstimator(window_size=window_size)
    for i in range(50_000):
        snap = OrderBookSnapshot(
            timestamp_ms=i * 100,
            best_bid=99.95,
            best_ask=100.05,
            bid_size=40.0,
            ask_size=40.0,
            last_trade_price=100.0,
            last_trade_size=5.0,
            last_trade_side=1 if i % 2 == 0 else -1,
        )
        sig = est.update(snap)

    assert len(est._signed_flows) <= window_size
    assert len(est._abs_flows) <= window_size
    assert len(est._signed_flows) == window_size
    assert 0.0 <= sig.vpin <= 1.0
    assert -1.0 <= sig.signed_vpin <= 1.0
