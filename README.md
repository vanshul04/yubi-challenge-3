# Adversarial Market-Making Agent

**Yubi Engineering Campus Challenge — Problem 3**

An $O(1)$, microprice-anchored Avellaneda-Stoikov market-making agent equipped with leading order-book-imbalance (OBI) + VPIN toxicity defense and a deterministic execution invariant firewall.

## Architecture Overview

| Module | Responsibility |
| --- | --- |
| [src/types.py](src/types.py) | Strict, slotted dataclasses (`OrderBookSnapshot`, `QuoteAction`, `AgentMetrics`) with `__post_init__` validation and computed `mid_price`, `market_spread`, and `microprice`. |
| [src/toxicity.py](src/toxicity.py) | `ToxicFlowEstimator` computing EWMA volatility ($\sigma_t$), OBI, signed/unsigned VPIN, and instantaneous `jump_zscore` in strict $O(1)$ time via `collections.deque` ring buffers. |
| [src/strategy.py](src/strategy.py) | `AdaptiveMarketMaker` anchoring quotes on `microprice` with Avellaneda-Stoikov skew and asymmetric quadratic widening + size throttling via composite `directional_pressure` (`0.7 * signed_vpin + 0.3 * obi`). |
| [src/risk_guard.py](src/risk_guard.py) | `InvariantRiskGuard` deterministic firewall wrapping the strategy before any quote reaches the market. |
| [src/baseline.py](src/baseline.py) | `NaiveSymmetricMarketMaker` fixed-spread baseline for head-to-head benchmarking. |
| [src/simulator.py](src/simulator.py) | `AdversarialMarketSimulator` deterministic multi-regime LOB simulator (Normal, Toxic Sweep, Flash Crash) with 5-tick adverse-selection tracking and nanosecond latency profiling. |
| [src/main.py](src/main.py) | 5-seed × 10,000-tick (50,000 ticks) tournament runner outputting ASCII comparison tables and `BENCHMARK_JSON`. |

## Hard Execution Invariants

`InvariantRiskGuard` enforces four deterministic guarantees on every tick:
1. **Drawdown Kill-Switch**: `current_drawdown >= max_drawdown` forces `halted=True`, `halt_reason="MAX_DRAWDOWN_BREACH"`, and zero quote sizes (safely separating locked `best_bid == best_ask`).
2. **Positive Non-Crossed Quotes**: `tick_size <= bid_price` and `ask_price >= round(bid_price + tick_size, 6)`.
3. **Hard Inventory Envelope**: `bid_size <= max(0.0, max_inventory - inventory)` and `ask_size <= max(0.0, max_inventory + inventory)`.
4. **Exception / NaN Fallback**: Non-finite inputs/outputs or upstream exceptions fall back to zero-size defensive quotes around `snap.mid_price`.

## One-Command Execution

### Local
```bash
pip install -e ".[dev]"
make run
# or directly:
pytest -v && python -m src.main
```

### Docker
```bash
make docker-run
# or directly:
docker build -t adversarial-market-maker . && docker run --rm adversarial-market-maker
```
