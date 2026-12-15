"""Unit tests for zero-leverage XSP options overlay, VIX/VIX3M gate, and Turn-of-Month engine."""

from __future__ import annotations

from datetime import date, timedelta

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.options import (
    XspSpreadConfig,
    black_scholes_put_delta,
    black_scholes_put_price,
    run_turn_of_month_backtest,
    run_xsp_overlay_backtest,
)


def _synthetic_bull_spy(n_days: int = 320, start_price: float = 500.0) -> tuple[list[DailyBar], dict[date, float], dict[date, float]]:
    d0 = date(2024, 1, 2)
    bars: list[DailyBar] = []
    vix: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    px = start_price
    cur = d0
    while len(bars) < n_days:
        if cur.weekday() < 5:
            px *= 1.0005  # steady mild grind higher (~13%/yr)
            bars.append(DailyBar(trade_date=cur, open=px * 0.999, high=px * 1.002, low=px * 0.998, close=px, volume=1e6))
            vix[cur] = 16.0
            vix3m[cur] = 18.5  # normal contango
        cur += timedelta(days=1)
    return bars, vix, vix3m


def test_black_scholes_european_put_price_and_delta_bounds():
    p_atm = black_scholes_put_price(500.0, 500.0, 40.0 / 252.0, 0.045, 0.20)
    p_otm = black_scholes_put_price(500.0, 470.0, 40.0 / 252.0, 0.045, 0.20)
    assert p_atm > p_otm > 0.0
    d_atm = black_scholes_put_delta(500.0, 500.0, 40.0 / 252.0, 0.045, 0.20)
    d_otm = black_scholes_put_delta(500.0, 470.0, 40.0 / 252.0, 0.045, 0.20)
    assert -0.55 < d_atm < -0.40
    assert -0.25 < d_otm < -0.05


def test_xsp_put_credit_spread_zero_leverage_collateral_and_vix_gate():
    bars, vix, vix3m = _synthetic_bull_spy(n_days=320)
    metrics, dates, equities, trades = run_xsp_overlay_backtest(
        bars,
        vix,
        vix3m,
        starting_equity_usd=5000.0,
        config=XspSpreadConfig(max_collateral_fraction=0.50),
    )
    assert len(dates) == len(equities) == 320
    assert metrics.trades > 0
    assert metrics.ending_equity_usd > 5000.0
    assert all(t.collateral_usd <= 5000.0 for t in trades)

    # Inverted VIX (VIX > VIX3M panic) must block all new spread entries
    panic_vix = {d: 26.0 for d in vix}
    panic_vix3m = {d: 22.0 for d in vix3m}
    m_panic, _, _, tr_panic = run_xsp_overlay_backtest(
        bars,
        panic_vix,
        panic_vix3m,
        starting_equity_usd=5000.0,
        config=XspSpreadConfig(require_vix_contango=True),
    )
    assert len(tr_panic) == 0
    assert m_panic.max_drawdown_pct == 0.0


def test_turn_of_month_backtest_limits_exposure_and_tracks_trades():
    bars, _, _ = _synthetic_bull_spy(n_days=260)
    metrics, dates, equities = run_turn_of_month_backtest(bars, symbol="SPY", starting_equity_usd=2000.0)
    assert len(dates) == len(equities) == 260
    assert 10 <= metrics.trades <= 15
    assert metrics.ending_equity_usd > 2000.0
