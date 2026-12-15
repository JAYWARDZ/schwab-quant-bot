"""Unit tests for Method #3a (Daily Macro Trend) and Method #4 (1-Leg Cash-Secured ETF Wheel)."""

from __future__ import annotations

from datetime import date, timedelta

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.options import (
    CashSecuredWheelConfig,
    DailyMacroTrendConfig,
    compute_macro_trend_weights,
    run_cash_secured_wheel_backtest,
    run_daily_macro_trend_backtest,
)


def _synth_series(n_days: int, start_px: float, daily_mult: float) -> list[DailyBar]:
    out: list[DailyBar] = []
    cur = date(2024, 1, 2)
    px = start_px
    while len(out) < n_days:
        if cur.weekday() < 5:
            px *= daily_mult
            out.append(DailyBar(trade_date=cur, open=px, high=px * 1.003, low=px * 0.997, close=px, volume=1e6))
        cur += timedelta(days=1)
    return out


def test_macro_trend_weights_respect_zero_leverage_and_single_asset_cap():
    up = [100.0 * (1.001**i) for i in range(220)]
    down = [100.0 * (0.999**i) for i in range(220)]
    w = compute_macro_trend_weights(
        {"SPY": up, "GLD": up, "TLT": down, "DBC": down},
        DailyMacroTrendConfig(universe=("SPY", "GLD", "TLT", "DBC"), max_single_weight=0.30, gross_exposure_cap=1.0),
    )
    assert "SPY" in w and "GLD" in w
    assert "TLT" not in w and "DBC" not in w  # Downtrending assets go to 0 (SGOV cash)
    assert sum(w.values()) <= 1.0 + 1e-6
    assert all(v <= 0.30 + 1e-6 for v in w.values())


def test_daily_macro_trend_and_cash_secured_wheel_backtests():
    frames = {
        "SPY": _synth_series(300, 500.0, 1.0006),
        "GLD": _synth_series(300, 220.0, 1.0005),
        "TLT": _synth_series(300, 95.0, 0.9995),
    }
    m_3a, dates_3a, eq_3a, snap = run_daily_macro_trend_backtest(
        frames,
        starting_equity_usd=2000.0,
        config=DailyMacroTrendConfig(universe=("SPY", "GLD", "TLT")),
    )
    assert len(dates_3a) == len(eq_3a) == 300
    assert m_3a.ending_equity_usd > 2000.0
    assert "TLT" not in snap.target_weights
    assert snap.sgov_cash_weight >= 0.0

    # Method #4 Cash-Secured Wheel in steady bull market generates positive single-leg option income
    vix = {b.trade_date: 16.5 for b in frames["SPY"]}
    vix3m = {b.trade_date: 19.0 for b in frames["SPY"]}
    m_w, d_w, eq_w = run_cash_secured_wheel_backtest(
        frames["SPY"],
        vix,
        vix3m,
        config=CashSecuredWheelConfig(symbol="SPY"),
        display_equity_usd=2000.0,
    )
    assert len(d_w) == len(eq_w) == 300
    assert m_w.trades > 0
    assert m_w.ending_equity_usd > 2000.0
