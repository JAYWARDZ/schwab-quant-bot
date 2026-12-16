"""Unit tests for the multi-asset ETF daily-close swing engine and AUTO/MANUAL RegimeGate."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pandas as pd
import pytest

from schwab_bot.engine.etf_swing import (
    ControlMode,
    DailyBar,
    EtfSwingConfig,
    EtfSwingPortfolioEngine,
    MarketRegime,
    RegimeGate,
)


def test_regime_gate_auto_traffic_light_and_manual_override():
    gate = RegimeGate(control_mode=ControlMode.AUTO)

    bull = gate.evaluate(benchmark_close=510.0, benchmark_sma20=500.0, benchmark_sma200=470.0)
    assert bull.regime == MarketRegime.BULL_GREEN
    assert "etf_dual_momentum" in bull.enabled_sleeves
    assert "etf_ibs_reversion" in bull.enabled_sleeves
    assert "sgov_cash_sweep" in bull.enabled_sleeves

    chop = gate.evaluate(benchmark_close=490.0, benchmark_sma20=500.0, benchmark_sma200=470.0)
    assert chop.regime == MarketRegime.CHOP_YELLOW
    assert "CHOP_YELLOW" in chop.reason

    bear = gate.evaluate(benchmark_close=440.0, benchmark_sma20=460.0, benchmark_sma200=470.0)
    assert bear.regime == MarketRegime.BEAR_RED
    assert "intraday momentum paused" in bear.reason
    assert "sgov_cash_sweep" in bear.enabled_sleeves

    manual_gate = RegimeGate(
        control_mode=ControlMode.MANUAL,
        manual_enabled_sleeves=("sgov_cash_sweep",),
    )
    man = manual_gate.evaluate(benchmark_close=510.0, benchmark_sma20=500.0, benchmark_sma200=470.0)
    assert man.control_mode == ControlMode.MANUAL
    assert man.enabled_sleeves == ("sgov_cash_sweep",)


def test_etf_swing_engine_zero_leverage_sgov_sweep_and_sell_before_buy():
    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
    )
    engine = EtfSwingPortfolioEngine(cfg)
    start = date(2026, 1, 2)
    last_snap = None
    # Simulate 25 days: SPY/QQQ rising steadily, TLT/GLD falling -> SPY/QQQ enter trend sleeve, idle goes to SGOV
    for i in range(25):
        d = start + timedelta(days=i)
        spy_c = 100.0 + i * 0.5
        qqq_c = 100.0 + i * 0.8
        # On day 24, make SPY print a low IBS dip (< 0.20) while still above 20-DMA
        spy_hi = spy_c + 2.0 if i == 24 else spy_c + 0.3
        spy_lo = spy_c - 0.1 if i == 24 else spy_c - 0.3
        bars = {
            "SPY": DailyBar(d, spy_c, spy_hi, spy_lo, spy_c),
            "QQQ": DailyBar(d, qqq_c, qqq_c + 0.3, qqq_c - 0.3, qqq_c),
            "TLT": DailyBar(d, 100.0 - i * 0.4, 100.5 - i * 0.4, 99.5 - i * 0.4, 100.0 - i * 0.4),
            "GLD": DailyBar(d, 100.0 - i * 0.2, 100.3 - i * 0.2, 99.7 - i * 0.2, 100.0 - i * 0.2),
        }
        held = {"TLT": 10} if i == 24 else {}
        last_snap = engine.step(d, bars, equity=2000.0, current_shares=held, cash_etf_price=100.0)

    assert last_snap is not None
    assert last_snap.regime_decision.regime == MarketRegime.BULL_GREEN
    assert sum(last_snap.target_weights.values()) <= 1.0 + 1e-6
    assert "QQQ" in last_snap.target_weights
    assert "SPY" in last_snap.target_weights
    assert "SGOV" in last_snap.target_weights  # Unallocated IBS slot swept into SGOV
    # SELL orders must come strictly before BUY orders to preserve Cash T+1 settled funds
    sides = [o.side for o in last_snap.orders]
    assert sides[0] == "SELL"
    assert last_snap.orders[0].symbol == "TLT"


def test_etf_swing_engine_config_rejects_leverage_over_1x():
    with pytest.raises(ValueError, match="zero leverage"):
        EtfSwingConfig(sleeve_trend_weight=0.70, sleeve_ibs_weight=0.50)


def test_etf_swing_engine_backtest_runs_deterministically_on_real_cached_etfs():
    etf_dir = Path("/home/draw/schwab-quant-bot/data/cache/etf_daily")
    if not (etf_dir / "SPY_2007_2026.parquet").exists():
        pytest.skip("Real cached 2007-2026 ETF Parquet fixtures not present on this machine")

    cfg = EtfSwingConfig()
    frames: dict[str, list[DailyBar]] = {}
    for sym in cfg.universe:
        df = pd.read_parquet(etf_dir / f"{sym}_2007_2026.parquet")
        frames[sym] = [
            DailyBar(r.date, float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
            for r in df.itertuples(index=False)
        ]

    m1 = EtfSwingPortfolioEngine(cfg).backtest(frames, starting_equity=2000.0)
    m2 = EtfSwingPortfolioEngine(cfg).backtest(frames, starting_equity=2000.0)
    assert m1 == m2
    assert m1.trading_days > 4500
    assert m1.cagr_pct > 8.0
    assert m1.max_drawdown_pct < 25.0
    assert m1.raw_sharpe > 0.75


def test_cli_etf_swing_runs_and_writes_latest_plan(tmp_path: Path):
    from schwab_bot.cli import main

    etf_dir = tmp_path / "etf_daily"
    etf_dir.mkdir(parents=True)
    start = date(2025, 1, 2)
    dates = [start + timedelta(days=i) for i in range(230)]
    for sym, slope in [("SPY", 0.2), ("QQQ", 0.3), ("TLT", -0.05), ("GLD", 0.15)]:
        pd.DataFrame(
            {
                "date": dates,
                "open": [100.0 + i * slope for i in range(len(dates))],
                "high": [101.0 + i * slope for i in range(len(dates))],
                "low": [99.0 + i * slope for i in range(len(dates))],
                "close": [100.5 + i * slope for i in range(len(dates))],
                "volume": [1_000_000.0] * len(dates),
            }
        ).to_parquet(etf_dir / f"{sym}_2025.parquet", index=False)

    rc = main(
        [
            "etf-swing",
            "--control",
            "auto",
            "--equity",
            "2000",
            "--etf-dir",
            str(etf_dir),
            "--data-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out_file = tmp_path / "etf_swing_latest.json"
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["regime"] == "BULL_GREEN"
    assert sum(data["target_weights"].values()) <= 1.0 + 1e-6


def test_auto_small_account_tier_routes_below_15k_and_kicks_back_above_15k(tmp_path: Path):
    import httpx
    from schwab_bot.data.etf_daily import fetch_or_load_irx_yield_series
    from schwab_bot.engine.etf_tiers import (
        describe_execution_tier,
        map_target_weights_to_execution_tier,
        resolve_execution_symbol,
    )

    twin_px = {"SPYM": 81.6, "SCHG": 31.34, "IAU": 68.73, "SCHA": 30.76, "SOXQ": 73.74}
    assert resolve_execution_symbol("SPY", 2000.0, available_prices=twin_px) == "SPYM"
    assert resolve_execution_symbol("QQQ", 14999.99, available_prices=twin_px) == "SCHG"
    assert resolve_execution_symbol("SPY", 15000.0, available_prices=twin_px) == "SPY"
    assert resolve_execution_symbol("QQQ", 25000.0, available_prices=twin_px) == "QQQ"
    assert "SMALL_ACCOUNT_TWINS" in describe_execution_tier(2000.0)
    assert "INSTITUTIONAL_PRIMARY" in describe_execution_tier(15000.0)

    mapped_small = map_target_weights_to_execution_tier({"SPY": 0.25, "QQQ": 0.25, "SGOV": 0.50}, 2000.0, available_prices=twin_px)
    assert mapped_small == {"SCHG": 0.25, "SGOV": 0.50, "SPYM": 0.25}

    # Prove whole-share truncation rescue at $2,000: SPY=$691 rounds to 0 shares in $500 slot, SPYM=$81.60 buys 6 shares!
    cfg_primary = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
        auto_small_account_tier=False,
    )
    cfg_tiered = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
        auto_small_account_tier=True,
    )
    eng_p = EtfSwingPortfolioEngine(cfg_primary)
    eng_t = EtfSwingPortfolioEngine(cfg_tiered)
    start = date(2026, 1, 2)
    snap_p = snap_t = None
    for i in range(25):
        d = start + timedelta(days=i)
        bars = {
            "SPY": DailyBar(d, 680.0 + i * 0.5, 681.0 + i * 0.5, 679.0 + i * 0.5, 680.0 + i * 0.5),
            "QQQ": DailyBar(d, 620.0 + i * 0.8, 621.0 + i * 0.8, 619.0 + i * 0.8, 620.0 + i * 0.8),
            "TLT": DailyBar(d, 90.0 - i * 0.2, 90.5 - i * 0.2, 89.5 - i * 0.2, 90.0 - i * 0.2),
            "GLD": DailyBar(d, 340.0 - i * 0.1, 340.5 - i * 0.1, 339.5 - i * 0.1, 340.0 - i * 0.1),
        }
        snap_p = eng_p.step(d, bars, equity=2000.0, cash_etf_price=100.0)
        snap_t = eng_t.step(d, bars, equity=2000.0, cash_etf_price=100.0, execution_prices=twin_px)
    assert snap_p is not None and snap_t is not None
    # Primary heavyweights truncate BOTH SPY ($692) and QQQ ($639) to 0 shares in $500 slots!
    assert snap_p.target_shares.get("SPY", 0) == 0
    assert snap_p.target_shares.get("QQQ", 0) == 0
    # Tiered twins deploy real integer shares into SPYM & SCHG!
    assert snap_t.target_shares["SPYM"] >= 5
    assert snap_t.target_shares["SCHG"] >= 10

    # At $20,000 (>= $15k threshold), tiered engine automatically kicks back to primary SPY & QQQ
    snap_hi = eng_t.step(start + timedelta(days=25), bars, equity=20_000.0, cash_etf_price=100.0, execution_prices=twin_px)
    assert "SPY" in snap_hi.target_weights and "QQQ" in snap_hi.target_weights
    assert "SPYM" not in snap_hi.target_weights and "SCHG" not in snap_hi.target_weights

    # Historical ^IRX time-varying yield realism & integer_shares backtest mode
    frames = {
        sym: [
            DailyBar(
                start + timedelta(days=i),
                100.0 + i * slope,
                100.5 + i * slope,
                99.5 + i * slope,
                100.0 + i * slope,
            )
            for i in range(60)
        ]
        for sym, slope in [("SPY", -0.1), ("QQQ", -0.1), ("TLT", -0.1), ("GLD", -0.1)]
    }
    zero_rf = {start + timedelta(days=i): 0.0 for i in range(60)}
    m_flat = EtfSwingPortfolioEngine(cfg_primary).backtest(frames, starting_equity=2000.0, cash_rf_annual=0.045)
    m_irx0 = EtfSwingPortfolioEngine(cfg_primary).backtest(frames, starting_equity=2000.0, rf_annual_by_date=zero_rf)
    m_int = EtfSwingPortfolioEngine(cfg_primary).backtest(
        frames, starting_equity=2000.0, rf_annual_by_date=zero_rf, integer_shares=True
    )
    assert m_flat.ending_equity > m_irx0.ending_equity  # Flat 4.5% inflates cash-heavy equity vs 0% T-bills
    assert m_int.trading_days == m_irx0.trading_days

    # fetch_or_load_irx_yield_series falls back cleanly to cached Parquet on network error
    pd.DataFrame([{"trade_date": "2026-12-15", "yield_annual": 0.04275}]).to_parquet(
        tmp_path / "IRX_daily.parquet", index=False
    )
    orig_client = httpx.Client

    class _FailClient:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("offline")

    httpx.Client = _FailClient  # type: ignore[misc]
    try:
        irx = fetch_or_load_irx_yield_series(tmp_path, refresh=True)
    finally:
        httpx.Client = orig_client  # type: ignore[misc]
    assert irx == {date(2026, 12, 15): pytest.approx(0.04275)}

