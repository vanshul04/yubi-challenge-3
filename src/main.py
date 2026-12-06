"""Head-to-head multi-seed adversarial market-making benchmark runner."""

from __future__ import annotations

import json
import statistics
from typing import Any

from src.baseline import NaiveSymmetricMarketMaker
from src.risk_guard import InvariantRiskGuard
from src.simulator import AdversarialMarketSimulator, SimulationResult
from src.strategy import AdaptiveMarketMaker

TOURNAMENT_SEEDS: tuple[int, ...] = (42, 101, 2026, 777, 9999)
NUM_STEPS_PER_SEED: int = 10_000


def _result_to_dict(res: SimulationResult) -> dict[str, Any]:
    return {
        "seed": res.seed,
        "num_steps": res.num_steps,
        "final_pnl": round(res.final_pnl, 4),
        "sharpe_ratio": round(res.sharpe_ratio, 4),
        "max_drawdown": round(res.max_drawdown, 4),
        "fills_count": res.fills_count,
        "adverse_fills_count": res.adverse_fills_count,
        "adverse_selection_rate_pct": round(res.adverse_selection_rate_pct, 2),
        "max_inventory_seen": round(res.max_inventory_seen, 4),
        "invariant_violations": res.invariant_violations,
        "latency_p50_us": round(res.latency_p50_us, 3),
        "latency_p95_us": round(res.latency_p95_us, 3),
        "latency_p99_us": round(res.latency_p99_us, 3),
        "halted": res.halted,
        "halt_reason": res.halt_reason,
    }


def _aggregate_results(results: list[SimulationResult]) -> dict[str, Any]:
    total_fills = sum(r.fills_count for r in results)
    total_adverse = sum(r.adverse_fills_count for r in results)
    return {
        "total_pnl": round(sum(r.final_pnl for r in results), 4),
        "mean_pnl": round(statistics.fmean(r.final_pnl for r in results), 4),
        "mean_sharpe": round(statistics.fmean(r.sharpe_ratio for r in results), 4),
        "worst_max_drawdown": round(max(r.max_drawdown for r in results), 4),
        "total_fills": total_fills,
        "total_adverse_fills": total_adverse,
        "adverse_selection_rate_pct": round(
            (total_adverse / total_fills) * 100.0 if total_fills > 0 else 0.0, 2
        ),
        "max_inventory_seen": round(max(r.max_inventory_seen for r in results), 4),
        "invariant_violations": sum(r.invariant_violations for r in results),
        "latency_p50_us": round(statistics.fmean(r.latency_p50_us for r in results), 3),
        "latency_p95_us": round(statistics.fmean(r.latency_p95_us for r in results), 3),
        "latency_p99_us": round(max(r.latency_p99_us for r in results), 3),
    }


def run_benchmark(
    seeds: tuple[int, ...] = TOURNAMENT_SEEDS,
    num_steps: int = NUM_STEPS_PER_SEED,
) -> dict[str, Any]:
    """Run the multi-seed head-to-head tournament and return structured results."""
    sim = AdversarialMarketSimulator(num_steps=num_steps)

    baseline_results: list[SimulationResult] = []
    adaptive_results: list[SimulationResult] = []

    for seed in seeds:
        baseline_agent = NaiveSymmetricMarketMaker()
        adaptive_agent = InvariantRiskGuard(AdaptiveMarketMaker())

        baseline_results.append(sim.run(baseline_agent, seed=seed))
        adaptive_results.append(sim.run(adaptive_agent, seed=seed))

    return {
        "config": {
            "seeds": list(seeds),
            "num_steps_per_seed": num_steps,
            "total_ticks": len(seeds) * num_steps,
        },
        "baseline": {
            "agent": "NaiveSymmetricMarketMaker",
            "aggregate": _aggregate_results(baseline_results),
            "per_seed": [_result_to_dict(r) for r in baseline_results],
        },
        "adaptive": {
            "agent": "InvariantRiskGuard(AdaptiveMarketMaker)",
            "aggregate": _aggregate_results(adaptive_results),
            "per_seed": [_result_to_dict(r) for r in adaptive_results],
        },
    }


def _print_report(payload: dict[str, Any]) -> None:
    cfg = payload["config"]
    b_agg = payload["baseline"]["aggregate"]
    a_agg = payload["adaptive"]["aggregate"]

    print("=" * 98)
    print(
        f"ADVERSARIAL MARKET-MAKING TOURNAMENT | "
        f"{len(cfg['seeds'])} Seeds x {cfg['num_steps_per_seed']:,} Ticks = {cfg['total_ticks']:,} Ticks"
    )
    print("=" * 98)

    # Per-seed breakdown
    header = (
        f"{'Seed':>6} | {'Agent':<16} | {'Net PnL':>10} | {'Sharpe':>7} | "
        f"{'MaxDD':>9} | {'Fills':>6} | {'Adv%':>6} | {'Max|Inv|':>8} | {'Viol':>4} | {'p99(us)':>8}"
    )
    print(header)
    print("-" * 98)
    for b_row, a_row in zip(payload["baseline"]["per_seed"], payload["adaptive"]["per_seed"]):
        for label, row in (("NaiveBaseline", b_row), ("Adaptive+Guard", a_row)):
            print(
                f"{row['seed']:>6} | {label:<16} | {row['final_pnl']:>10.2f} | "
                f"{row['sharpe_ratio']:>7.2f} | {row['max_drawdown']:>9.2f} | "
                f"{row['fills_count']:>6} | {row['adverse_selection_rate_pct']:>5.2f}% | "
                f"{row['max_inventory_seen']:>8.2f} | {row['invariant_violations']:>4} | "
                f"{row['latency_p99_us']:>8.2f}"
            )
        print("-" * 98)

    # Aggregate head-to-head table
    print("\nAGGREGATE HEAD-TO-HEAD SUMMARY")
    print("=" * 78)
    print(f"{'Metric':<34} | {'NaiveBaseline':>18} | {'Adaptive+Guard':>18}")
    print("-" * 78)
    rows = [
        ("Total Net PnL", f"{b_agg['total_pnl']:.2f}", f"{a_agg['total_pnl']:.2f}"),
        ("Mean Episode PnL", f"{b_agg['mean_pnl']:.2f}", f"{a_agg['mean_pnl']:.2f}"),
        ("Mean Annualized Sharpe", f"{b_agg['mean_sharpe']:.2f}", f"{a_agg['mean_sharpe']:.2f}"),
        ("Worst Max Drawdown", f"{b_agg['worst_max_drawdown']:.2f}", f"{a_agg['worst_max_drawdown']:.2f}"),
        ("Total Fills", f"{b_agg['total_fills']}", f"{a_agg['total_fills']}"),
        (
            "Adverse Selection Rate (%)",
            f"{b_agg['adverse_selection_rate_pct']:.2f}%",
            f"{a_agg['adverse_selection_rate_pct']:.2f}%",
        ),
        ("Max |Inventory| Observed", f"{b_agg['max_inventory_seen']:.2f}", f"{a_agg['max_inventory_seen']:.2f}"),
        ("Invariant Violations", f"{b_agg['invariant_violations']}", f"{a_agg['invariant_violations']}"),
        ("Latency p50 (us)", f"{b_agg['latency_p50_us']:.2f}", f"{a_agg['latency_p50_us']:.2f}"),
        ("Latency p95 (us)", f"{b_agg['latency_p95_us']:.2f}", f"{a_agg['latency_p95_us']:.2f}"),
        ("Latency p99 (us)", f"{b_agg['latency_p99_us']:.2f}", f"{a_agg['latency_p99_us']:.2f}"),
    ]
    for name, b_val, a_val in rows:
        print(f"{name:<34} | {b_val:>18} | {a_val:>18}")
    print("=" * 78)
    print(f"\nBENCHMARK_JSON: {json.dumps(payload, separators=(',', ':'))}")


def main() -> None:
    payload = run_benchmark()
    _print_report(payload)


if __name__ == "__main__":
    main()
