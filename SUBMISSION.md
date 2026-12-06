# Submission — Problem 3: Adversarial Market-Making Agent

- **Candidate:** Vanshul Lalwani  
- **Institution:** VIT BHOPAL UNIVERSITY
- **Repository:** [Github Link](https://github.com/vanshul04/yubi-challenge-3)
- **Commit Hash:** 

---

## 1. Problem Definition

Electronic market makers earn the bid-ask spread by providing continuous two-sided liquidity, but face severe adverse selection when informed flow sweeps one side of the order book ahead of price jumps or flash volatility spikes. A naive symmetric quoter gets picked off repeatedly on the toxic side, accumulates directional inventory, and suffers catastrophic drawdowns. The objective is to engineer a deterministic, low-latency market-making agent that maximizes risk-adjusted PnL while enforcing hard execution invariants across hostile microstructure regimes.

## 2. Solution Approach with Use Case

We implement an adaptive Avellaneda-Stoikov market maker anchored on volume-weighted `microprice`, augmented with real-time $O(1)$ microstructure toxicity estimation and a deterministic risk firewall (`InvariantRiskGuard`). **Use Case:** Automated liquidity provision on an adversarial electronic limit order book experiencing calm diffusive flow, sudden directional institutional sweeps, and $4\sigma$–$6\sigma$ flash crashes, where exceeding inventory limits or drawing down capital violates risk mandates.

## 3. User Interface Design

The system exposes a zero-config CLI and container interface (`pytest -v && python -m src.main`, `make run`, `make docker-run`). Execution outputs:
1. A per-seed breakdown table across 5 deterministic seeds × 10,000 ticks (50,000 total ticks).
2. An aggregate head-to-head comparison table (`NaiveSymmetricMarketMaker` vs. `InvariantRiskGuard(AdaptiveMarketMaker)`).
3. A single-line `BENCHMARK_JSON: {...}` payload for automated grading harnesses.

## 4. System Architecture & Technical Approach

- **`src/types.py`:** `frozen=True, slots=True` dataclasses (`OrderBookSnapshot`, `QuoteAction`) with strict `__post_init__` validation and mutable `AgentMetrics`.
- **`src/toxicity.py` (`ToxicFlowEstimator`):** Fixed-length `collections.deque` ring buffers (`maxlen=12`) and incremental sums computing EWMA price-unit volatility ($\sigma_t \ge 10^{-5}$), Order Book Imbalance (`obi`), `signed_vpin`, and pre-update `jump_zscore` in strict $O(1)$ time.
- **`src/strategy.py` (`AdaptiveMarketMaker`):** Computes reservation price $r = \text{microprice} - q\gamma\sigma^2\tau$ and base half-spread $\delta_{\text{base}}$ ($\gamma=0.1, \kappa=22.0$). Combines VPIN and OBI into `directional_pressure = 0.7 * signed_vpin + 0.3 * obi` to widen the threatened side quadratically (`toxic_mult=7.5`) plus `jump_penalty` while throttling size, and applies directional tick rounding.
- **`src/risk_guard.py` (`InvariantRiskGuard`):** Execution firewall wrapping strategy quoting.
- **`src/simulator.py` & `src/baseline.py`:** Zero-dependency `random.Random(seed)` simulator with Normal, Toxic Sweep, and Flash Crash regimes, 5-tick mark-to-market adverse-fill attribution, and `time.perf_counter_ns()` latency profiling.

## 5. Invariants, Concurrency & Edge Conditions

`InvariantRiskGuard` enforces four hard invariants on every tick:
1. **Drawdown Kill-Switch:** `current_drawdown >= max_drawdown` forces `halted=True`, `halt_reason="MAX_DRAWDOWN_BREACH"`, and zero quote sizes (separating locked `best_bid == best_ask`).
2. **Positive Non-Crossed Quotes:** Guarantees `tick_size <= bid_price` and `ask_price >= round(bid_price + tick_size, 6)`.
3. **Hard Inventory Envelope:** Clamps `bid_size <= max(0.0, max_inventory - inventory)` and `ask_size <= max(0.0, max_inventory + inventory)`.
4. **Exception/NaN Fallback:** Strategy exceptions or non-finite values emit zero-size defensive quotes around `mid_price`.

All 9 automated tests (`tests/test_invariants.py` with 200 Hypothesis examples per property and `tests/test_edge_cases.py`) pass.

## 6. Empirical Benchmarks & Performance Metrics

Results from `pytest -v && python -m src.main` (5 seeds: `42, 101, 2026, 777, 9999`; 50,000 ticks):

| Metric | NaiveBaseline | Adaptive+Guard |
| --- | ---: | ---: |
| Total Net PnL | 4351.89 | **4808.83** |
| Mean Episode PnL | 870.38 | **961.77** |
| Mean Annualized Sharpe | 16.01 | **79.24** |
| Worst Max Drawdown | 337.65 | **32.05** |
| Total Fills | 32401 | 26785 |
| Adverse Selection Rate | 23.47% | 27.01% |
| Max \|Inventory\| Observed | 100.00 | **86.18** |
| Invariant Violations | 0 | **0** |
| Latency p50 / p95 / p99 ($\mu$s) | 5.82 / 7.04 / 9.80 | **15.94 / 20.64 / 41.10** |

`Adaptive+Guard` increased Total Net PnL by 10.5%, lifted Sharpe 4.95×, and cut Worst Max Drawdown by 90.5% with 0 invariant violations.

## 7. Trade-Off Analysis & Scalability Limits

- **Fill Volume vs. Tail Protection:** Aggressive `directional_pressure` widening reduced total fills (26,785 vs. 32,401) and slightly raised per-fill adverse rate due to tighter calm-regime quoting (`kappa=22.0`), while cutting total adverse fills (7,235 vs. 7,605) and slashing worst drawdown 10.5×.
- **Latency & Scale:** Pure-Python $O(1)$ deques achieve ~15.9 $\mu$s median latency (~62,000 ticks/sec single-threaded). Ultra-low-latency (<1 $\mu$s) deployment would port the hot path to Cython/Rust and support multi-level L2 book depth beyond top-of-book.

## 8. AI Assistance Audit Log

- **Tools Used:** AI coding assistant used for scaffolding, test generation, and iterative calibration of Avellaneda-Stoikov parameters.
- **Human Verification:** All formulas, $O(1)$ ring-buffer bounds, directional pressure signs, Hypothesis invariants, edge-case unit tests, and benchmark outputs were independently reviewed and verified by executing `pytest -v && python -m src.main`.
