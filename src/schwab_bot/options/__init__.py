"""Defined-risk, zero-leverage XSP index options overlay, VIX term-structure filter, and Turn-of-Month lab."""

from schwab_bot.options.xsp_overlay import (
    XspSpreadConfig,
    XspTradeRecord,
    OptionsPortfolioMetrics,
    black_scholes_put_price,
    black_scholes_put_delta,
    fetch_or_load_vix_series,
    run_turn_of_month_backtest,
    run_xsp_overlay_backtest,
    run_combined_mission_gate_suite,
)

__all__ = [
    "OptionsPortfolioMetrics",
    "XspSpreadConfig",
    "XspTradeRecord",
    "black_scholes_put_delta",
    "black_scholes_put_price",
    "fetch_or_load_vix_series",
    "run_combined_mission_gate_suite",
    "run_turn_of_month_backtest",
    "run_xsp_overlay_backtest",
]
