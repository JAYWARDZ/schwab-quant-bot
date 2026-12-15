"""Defined-risk, zero-leverage options overlays, Daily Macro Trend (#3a), and Cash-Secured Wheel (#4)."""

from schwab_bot.options.macro_wheel import (
    DEFAULT_MACRO_TREND_UNIVERSE,
    CashSecuredWheelConfig,
    DailyMacroTrendConfig,
    MacroTrendSnapshot,
    black_scholes_call_price,
    compute_macro_trend_weights,
    load_or_fetch_macro_daily_bars,
    run_cash_secured_wheel_backtest,
    run_daily_macro_trend_backtest,
    run_macro_wheel_suite,
)
from schwab_bot.options.xsp_overlay import (
    OptionsPortfolioMetrics,
    XspSpreadConfig,
    XspTradeRecord,
    black_scholes_put_delta,
    black_scholes_put_price,
    fetch_or_load_vix_series,
    run_combined_mission_gate_suite,
    run_turn_of_month_backtest,
    run_xsp_overlay_backtest,
)

__all__ = [
    "CashSecuredWheelConfig",
    "DEFAULT_MACRO_TREND_UNIVERSE",
    "DailyMacroTrendConfig",
    "MacroTrendSnapshot",
    "OptionsPortfolioMetrics",
    "XspSpreadConfig",
    "XspTradeRecord",
    "black_scholes_call_price",
    "black_scholes_put_delta",
    "black_scholes_put_price",
    "compute_macro_trend_weights",
    "fetch_or_load_vix_series",
    "load_or_fetch_macro_daily_bars",
    "run_cash_secured_wheel_backtest",
    "run_combined_mission_gate_suite",
    "run_daily_macro_trend_backtest",
    "run_macro_wheel_suite",
    "run_turn_of_month_backtest",
    "run_xsp_overlay_backtest",
]
