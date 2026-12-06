"""Property-based invariant tests using Hypothesis (200+ examples per property)."""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from src.risk_guard import InvariantRiskGuard
from src.simulator import AdversarialMarketSimulator
from src.strategy import AdaptiveMarketMaker
from src.types import OrderBookSnapshot

_SNAPSHOT_STRATEGY = st.builds(
    lambda ts, bid, spread, bsz, asz, ltp, lts, side: OrderBookSnapshot(
        timestamp_ms=ts,
        best_bid=bid,
        best_ask=bid + spread,
        bid_size=bsz,
        ask_size=asz,
        last_trade_price=ltp,
        last_trade_size=lts,
        last_trade_side=side,
    ),
    ts=st.integers(min_value=0, max_value=10_000_000_000),
    bid=st.floats(min_value=0.05, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    spread=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    bsz=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    asz=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    ltp=st.floats(min_value=0.05, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    lts=st.floats(min_value=0.0, max_value=1_000.0, allow_nan=False, allow_infinity=False),
    side=st.sampled_from((-1, 0, 1)),
)


@given(
    snap=_SNAPSHOT_STRATEGY,
    inventory=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    drawdown=st.floats(min_value=0.0, max_value=999.99, allow_nan=False, allow_infinity=False),
    tau=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200)
def test_strict_non_crossed_positive_quotes(
    snap: OrderBookSnapshot,
    inventory: float,
    drawdown: float,
    tau: float,
) -> None:
    """Invariant: tick_size <= bid_price < ask_price across arbitrary states."""
    guard = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=100.0, max_drawdown=1000.0)
    action = guard.get_safe_quote(snap, inventory=inventory, current_drawdown=drawdown, time_remaining_frac=tau)

    assert math.isfinite(action.bid_price)
    assert math.isfinite(action.ask_price)
    assert action.bid_price >= guard.tick_size
    assert action.bid_price < action.ask_price
    assert action.ask_price >= round(action.bid_price + guard.tick_size, 6)


@given(
    snap=_SNAPSHOT_STRATEGY,
    inventory=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    drawdown=st.floats(min_value=0.0, max_value=999.99, allow_nan=False, allow_infinity=False),
    tau=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200)
def test_hard_inventory_envelope(
    snap: OrderBookSnapshot,
    inventory: float,
    drawdown: float,
    tau: float,
) -> None:
    """Invariant: even a 100% fill on either side never breaches [-max_inventory, +max_inventory]."""
    max_inv = 100.0
    guard = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=max_inv, max_drawdown=1000.0)
    action = guard.get_safe_quote(snap, inventory=inventory, current_drawdown=drawdown, time_remaining_frac=tau)

    assert action.bid_size >= 0.0
    assert action.ask_size >= 0.0
    assert inventory + action.bid_size <= max_inv + 1e-9
    assert inventory - action.ask_size >= -max_inv - 1e-9


@given(
    snap=_SNAPSHOT_STRATEGY,
    inventory=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    excess_dd=st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    tau=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=200)
def test_drawdown_kill_switch_always_halts(
    snap: OrderBookSnapshot,
    inventory: float,
    excess_dd: float,
    tau: float,
) -> None:
    """Invariant: current_drawdown >= max_drawdown always triggers a zero-size halt."""
    max_dd = 1000.0
    guard = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=100.0, max_drawdown=max_dd)
    action = guard.get_safe_quote(
        snap,
        inventory=inventory,
        current_drawdown=max_dd + excess_dd,
        time_remaining_frac=tau,
    )

    assert action.halted is True
    assert action.halt_reason == "MAX_DRAWDOWN_BREACH"
    assert action.bid_size == 0.0
    assert action.ask_size == 0.0
    assert action.bid_price < action.ask_price


@given(seed=st.integers(min_value=1, max_value=1_000_000))
@settings(max_examples=200, deadline=None)
def test_end_to_end_multi_regime_simulation_invariance(seed: int) -> None:
    """Invariant: full multi-regime simulation produces zero invariant violations."""
    sim = AdversarialMarketSimulator(num_steps=200, max_inventory=100.0)
    guard = InvariantRiskGuard(AdaptiveMarketMaker(), max_inventory=100.0, max_drawdown=1000.0)
    result = sim.run(guard, seed=seed)

    assert result.invariant_violations == 0
    assert result.max_inventory_seen <= sim.max_inventory + 1e-6
    assert math.isfinite(result.final_pnl)
    assert math.isfinite(result.sharpe_ratio)
