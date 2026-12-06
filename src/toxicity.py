"""O(1) microstructure toxicity and volatility estimation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from src.types import OrderBookSnapshot


@dataclass(frozen=True, slots=True)
class MicrostructureSignals:
    """Immutable microstructure telemetry computed per market tick."""

    sigma: float
    obi: float
    vpin: float
    signed_vpin: float
    jump_zscore: float


class ToxicFlowEstimator:
    """Streaming O(1) estimator for EWMA volatility, OBI, VPIN, and jump z-score."""

    __slots__ = (
        "_window_size",
        "_ewma_alpha",
        "_min_sigma",
        "_signed_flows",
        "_abs_flows",
        "_signed_flow_sum",
        "_abs_flow_sum",
        "_prev_mid",
        "_ewma_var",
    )

    def __init__(
        self,
        window_size: int = 12,
        ewma_alpha: float = 0.06,
        min_sigma: float = 1e-5,
    ) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError(f"window_size must be an int >= 1, got {window_size!r}")
        if not math.isfinite(ewma_alpha) or not (0.0 < ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha!r}")
        if not math.isfinite(min_sigma) or min_sigma <= 0.0:
            raise ValueError(f"min_sigma must be > 0, got {min_sigma!r}")

        self._window_size = window_size
        self._ewma_alpha = ewma_alpha
        self._min_sigma = min_sigma

        self._signed_flows: deque[float] = deque(maxlen=window_size)
        self._abs_flows: deque[float] = deque(maxlen=window_size)
        self._signed_flow_sum: float = 0.0
        self._abs_flow_sum: float = 0.0

        self._prev_mid: float | None = None
        self._ewma_var: float = min_sigma * min_sigma

    @property
    def window_size(self) -> int:
        return self._window_size

    def update(self, snap: OrderBookSnapshot) -> MicrostructureSignals:
        """Update running buffers and EWMA variance in strict O(1) time."""
        mid = snap.mid_price

        # Compute jump z-score BEFORE updating EWMA variance so flash moves are detected immediately.
        if self._prev_mid is None:
            price_return = 0.0
            jump_zscore = 0.0
        else:
            price_return = mid - self._prev_mid
            prev_std = max(math.sqrt(self._ewma_var), self._min_sigma)
            jump_zscore = abs(price_return) / prev_std
            self._ewma_var = (
                (1.0 - self._ewma_alpha) * self._ewma_var
                + self._ewma_alpha * (price_return * price_return)
            )
        self._prev_mid = mid

        sigma = max(math.sqrt(self._ewma_var), self._min_sigma)

        total_depth = snap.bid_size + snap.ask_size
        if total_depth > 0.0:
            obi = max(-1.0, min(1.0, (snap.bid_size - snap.ask_size) / total_depth))
        else:
            obi = 0.0

        abs_flow = snap.last_trade_size if snap.last_trade_side != 0 else 0.0
        signed_flow = snap.last_trade_side * abs_flow

        if len(self._signed_flows) == self._window_size:
            self._signed_flow_sum -= self._signed_flows[0]
            self._abs_flow_sum -= self._abs_flows[0]

        self._signed_flows.append(signed_flow)
        self._abs_flows.append(abs_flow)
        self._signed_flow_sum += signed_flow
        self._abs_flow_sum += abs_flow

        if self._abs_flow_sum < 0.0:
            self._abs_flow_sum = 0.0

        if self._abs_flow_sum > 1e-12:
            signed_vpin = max(-1.0, min(1.0, self._signed_flow_sum / self._abs_flow_sum))
            vpin = abs(signed_vpin)
        else:
            signed_vpin = 0.0
            vpin = 0.0

        return MicrostructureSignals(
            sigma=sigma,
            obi=obi,
            vpin=vpin,
            signed_vpin=signed_vpin,
            jump_zscore=jump_zscore,
        )
