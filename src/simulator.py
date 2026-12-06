"""Deterministic multi-regime adversarial market microstructure simulator."""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from src.types import AgentMetrics, OrderBookSnapshot, QuoteAction


class QuotingAgent(Protocol):
    """Protocol implemented by both InvariantRiskGuard and NaiveSymmetricMarketMaker."""

    def get_safe_quote(
        self,
        snap: OrderBookSnapshot,
        inventory: float,
        current_drawdown: float,
        time_remaining_frac: float = 0.5,
    ) -> QuoteAction: ...


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Aggregated telemetry and performance metrics for a single simulation seed."""

    seed: int
    num_steps: int
    final_pnl: float
    sharpe_ratio: float
    max_drawdown: float
    fills_count: int
    adverse_fills_count: int
    adverse_selection_rate_pct: float
    max_inventory_seen: float
    invariant_violations: int
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    halted: bool
    halt_reason: str | None
    metrics: AgentMetrics


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    weight = rank - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


class AdversarialMarketSimulator:
    """Deterministic zero-dependency LOB simulator with normal, toxic sweep, and flash regimes."""

    def __init__(
        self,
        num_steps: int = 10_000,
        initial_price: float = 100.0,
        tick_size: float = 0.01,
        max_inventory: float = 100.0,
        base_vol: float = 0.02,
        base_half_spread: float = 0.07,
        sweep_trigger_prob: float = 0.012,
        flash_trigger_prob: float = 0.005,
        adverse_horizon_ticks: int = 5,
    ) -> None:
        if num_steps < 10:
            raise ValueError(f"num_steps must be >= 10, got {num_steps}")
        if initial_price <= 0.0 or tick_size <= 0.0 or max_inventory <= 0.0:
            raise ValueError("initial_price, tick_size, and max_inventory must be > 0")
        if base_vol <= 0.0 or base_half_spread <= 0.0:
            raise ValueError("base_vol and base_half_spread must be > 0")

        self.num_steps = num_steps
        self.initial_price = initial_price
        self.tick_size = tick_size
        self.max_inventory = max_inventory
        self.base_vol = base_vol
        self.base_half_spread = base_half_spread
        self.sweep_trigger_prob = sweep_trigger_prob
        self.flash_trigger_prob = flash_trigger_prob
        self.adverse_horizon_ticks = adverse_horizon_ticks

    def _round_tick(self, price: float) -> float:
        return round(max(self.tick_size, round(price / self.tick_size) * self.tick_size), 6)

    def _generate_stream(self, seed: int) -> list[OrderBookSnapshot]:
        """Pre-generate the exact deterministic snapshot sequence for a given seed."""
        rng = random.Random(seed)
        snapshots: list[OrderBookSnapshot] = []

        mid = self.initial_price
        sweep_remaining = 0
        sweep_dir = 1
        flash_cooldown = 0

        for step in range(self.num_steps):
            regime = "normal"

            if sweep_remaining > 0:
                regime = "sweep"
                sweep_remaining -= 1
            elif flash_cooldown > 0:
                regime = "flash_aftershock"
                flash_cooldown -= 1
            else:
                roll = rng.random()
                if roll < self.flash_trigger_prob:
                    regime = "flash"
                    flash_cooldown = 2
                elif roll < self.flash_trigger_prob + self.sweep_trigger_prob:
                    regime = "sweep"
                    sweep_remaining = rng.randint(6, 15) - 1
                    sweep_dir = 1 if rng.random() < 0.5 else -1

            if regime == "normal":
                # Mean-reverting diffusive mid-price move
                mr_pull = -0.002 * (mid - self.initial_price)
                mid = max(5.0, mid + mr_pull + rng.gauss(0.0, self.base_vol))
                half_spread = self.base_half_spread + rng.uniform(0.0, 0.02)
                bid_size = rng.uniform(35.0, 75.0)
                ask_size = rng.uniform(35.0, 75.0)

                if rng.random() < 0.90:
                    trade_side = 1 if rng.random() < 0.5 else -1
                    trade_size = rng.uniform(2.0, 14.0)
                else:
                    trade_side = 0
                    trade_size = 0.0

            elif regime == "sweep":
                # Informed sweep: 90% one-sided aggressive flow + thinned swept side + directional drift
                is_informed = rng.random() < 0.90
                trade_side = sweep_dir if is_informed else -sweep_dir
                trade_size = rng.uniform(14.0, 38.0) if is_informed else rng.uniform(2.0, 8.0)

                half_spread = self.base_half_spread + rng.uniform(0.01, 0.04)
                if sweep_dir > 0:
                    # Buyers sweeping asks -> asks thin out, bids stack
                    bid_size = rng.uniform(45.0, 90.0)
                    ask_size = rng.uniform(2.0, 8.0)
                else:
                    # Sellers hitting bids -> bids thin out, asks stack
                    bid_size = rng.uniform(2.0, 8.0)
                    ask_size = rng.uniform(45.0, 90.0)

                # Informed price impact right as sweep hits
                mid = max(
                    5.0,
                    mid + sweep_dir * rng.uniform(1.5, 3.0) * self.base_vol + rng.gauss(0.0, 0.5 * self.base_vol),
                )

            elif regime == "flash":
                # Sudden 4-6 sigma shock with widened spreads and heavy burst volume
                shock_dir = 1 if rng.random() < 0.5 else -1
                shock_mag = rng.uniform(4.0, 6.0) * self.base_vol
                mid = max(5.0, mid + shock_dir * shock_mag)
                half_spread = self.base_half_spread * rng.uniform(3.0, 5.0)
                if shock_dir > 0:
                    bid_size = rng.uniform(30.0, 60.0)
                    ask_size = rng.uniform(1.5, 6.0)
                else:
                    bid_size = rng.uniform(1.5, 6.0)
                    ask_size = rng.uniform(30.0, 60.0)
                trade_side = shock_dir
                trade_size = rng.uniform(20.0, 45.0)

            else:  # flash_aftershock
                mid = max(5.0, mid + rng.gauss(0.0, 2.0 * self.base_vol))
                half_spread = self.base_half_spread * rng.uniform(1.8, 3.0)
                bid_size = rng.uniform(15.0, 45.0)
                ask_size = rng.uniform(15.0, 45.0)
                trade_side = 1 if rng.random() < 0.5 else -1
                trade_size = rng.uniform(6.0, 20.0)

            best_bid = self._round_tick(mid - half_spread)
            best_ask = self._round_tick(mid + half_spread)
            if best_ask <= best_bid:
                best_ask = round(best_bid + self.tick_size, 6)

            if trade_side == 1:
                last_trade_price = best_ask
            elif trade_side == -1:
                last_trade_price = best_bid
            else:
                last_trade_price = round(0.5 * (best_bid + best_ask), 6)

            snapshots.append(
                OrderBookSnapshot(
                    timestamp_ms=1_700_000_000_000 + step * 100,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    bid_size=round(bid_size, 4),
                    ask_size=round(ask_size, 4),
                    last_trade_price=last_trade_price,
                    last_trade_size=round(trade_size, 4),
                    last_trade_side=trade_side,
                )
            )

        return snapshots

    def run(self, agent: QuotingAgent, seed: int) -> SimulationResult:
        """Run one deterministic episode for `agent` under `seed`."""
        snapshots = self._generate_stream(seed)
        fill_rng = random.Random(seed ^ 0x9E3779B9)

        metrics = AgentMetrics()
        prev_quote: QuoteAction | None = None
        prev_equity = 0.0
        step_pnls: list[float] = []
        latencies_ns: list[int] = []
        pending_adverse: deque[tuple[int, int, float]] = deque()

        halted = False
        halt_reason: str | None = None

        for step, snap in enumerate(snapshots):
            # 1. Execute fills against agent's previous resting quote
            if prev_quote is not None and not prev_quote.halted and snap.last_trade_size > 0.0:
                if (
                    snap.last_trade_side == -1
                    and prev_quote.bid_size > 0.0
                    and prev_quote.bid_price >= snap.best_bid
                ):
                    improved = prev_quote.bid_price > snap.best_bid
                    queue_prob = (
                        1.0
                        if improved
                        else min(
                            0.85,
                            max(0.15, snap.last_trade_size / (snap.last_trade_size + snap.bid_size)),
                        )
                    )
                    if improved or fill_rng.random() < queue_prob:
                        fill_qty = min(prev_quote.bid_size, snap.last_trade_size)
                        exec_price = min(prev_quote.bid_price, snap.best_ask)
                        metrics.cash -= exec_price * fill_qty
                        metrics.inventory += fill_qty
                        metrics.total_volume += fill_qty
                        metrics.fills_count += 1
                        metrics.max_inventory_seen = max(
                            metrics.max_inventory_seen, abs(metrics.inventory)
                        )
                        pending_adverse.append((step + self.adverse_horizon_ticks, 1, exec_price))

                elif (
                    snap.last_trade_side == 1
                    and prev_quote.ask_size > 0.0
                    and prev_quote.ask_price <= snap.best_ask
                ):
                    improved = prev_quote.ask_price < snap.best_ask
                    queue_prob = (
                        1.0
                        if improved
                        else min(
                            0.85,
                            max(0.15, snap.last_trade_size / (snap.last_trade_size + snap.ask_size)),
                        )
                    )
                    if improved or fill_rng.random() < queue_prob:
                        fill_qty = min(prev_quote.ask_size, snap.last_trade_size)
                        exec_price = max(prev_quote.ask_price, snap.best_bid)
                        metrics.cash += exec_price * fill_qty
                        metrics.inventory -= fill_qty
                        metrics.total_volume += fill_qty
                        metrics.fills_count += 1
                        metrics.max_inventory_seen = max(
                            metrics.max_inventory_seen, abs(metrics.inventory)
                        )
                        pending_adverse.append((step + self.adverse_horizon_ticks, -1, exec_price))

            # 2. Evaluate adverse selection 5 ticks after each fill
            while pending_adverse and pending_adverse[0][0] == step:
                _, fill_side, fill_price = pending_adverse.popleft()
                if fill_side * (snap.mid_price - fill_price) < 0.0:
                    metrics.adverse_fills_count += 1

            # 3. Mark-to-market equity & drawdown update
            equity = metrics.mark_to_market(snap.mid_price)
            step_pnls.append(equity - prev_equity)
            prev_equity = equity

            if equity > metrics.peak_pnl:
                metrics.peak_pnl = equity
            current_drawdown = metrics.peak_pnl - equity
            if current_drawdown > metrics.max_drawdown:
                metrics.max_drawdown = current_drawdown

            # 4. Hard inventory invariant verification
            if abs(metrics.inventory) > self.max_inventory + 1e-6:
                metrics.invariant_violations += 1

            # 5. Timed agent quote decision
            time_remaining_frac = max(0.0, 1.0 - (step / self.num_steps))
            t0 = time.perf_counter_ns()
            quote = agent.get_safe_quote(
                snap,
                metrics.inventory,
                current_drawdown,
                time_remaining_frac=time_remaining_frac,
            )
            t1 = time.perf_counter_ns()
            latencies_ns.append(t1 - t0)

            # 6. Quote invariant verification
            if not (
                math.isfinite(quote.bid_price)
                and math.isfinite(quote.ask_price)
                and math.isfinite(quote.bid_size)
                and math.isfinite(quote.ask_size)
                and quote.bid_price > 0.0
                and quote.bid_price < quote.ask_price
                and quote.bid_size >= 0.0
                and quote.ask_size >= 0.0
            ):
                metrics.invariant_violations += 1

            if quote.halted:
                halted = True
                halt_reason = quote.halt_reason

            prev_quote = quote

        final_mid = snapshots[-1].mid_price
        final_pnl = metrics.mark_to_market(final_mid)

        if len(step_pnls) > 1:
            mean_step = statistics.fmean(step_pnls)
            std_step = statistics.stdev(step_pnls)
            sharpe_ratio = (
                (mean_step / std_step) * math.sqrt(252.0 * 390.0) if std_step > 1e-12 else 0.0
            )
        else:
            sharpe_ratio = 0.0

        adverse_rate_pct = (
            (metrics.adverse_fills_count / metrics.fills_count) * 100.0
            if metrics.fills_count > 0
            else 0.0
        )

        sorted_lat_us = sorted(ns / 1000.0 for ns in latencies_ns)

        return SimulationResult(
            seed=seed,
            num_steps=self.num_steps,
            final_pnl=final_pnl,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=metrics.max_drawdown,
            fills_count=metrics.fills_count,
            adverse_fills_count=metrics.adverse_fills_count,
            adverse_selection_rate_pct=adverse_rate_pct,
            max_inventory_seen=metrics.max_inventory_seen,
            invariant_violations=metrics.invariant_violations,
            latency_p50_us=_percentile(sorted_lat_us, 50.0),
            latency_p95_us=_percentile(sorted_lat_us, 95.0),
            latency_p99_us=_percentile(sorted_lat_us, 99.0),
            halted=halted,
            halt_reason=halt_reason,
            metrics=metrics,
        )
