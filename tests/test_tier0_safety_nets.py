"""Unit tests for Tier 0 Safety Nets: Options 2nd-order Greeks/IV/Ex-Div, Post-Trade TCA,
Cross-Asset Risk Aggregator + Global Kill Switch, Sweeper Holdout/Jitter, and Kalshi News Guard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from schwab_bot.analytics.tca import FillTcaRecord, TcaStore, now_utc_iso
from schwab_bot.config import BotConfig
from schwab_bot.engine.portfolio_risk import (
    CrossAssetRiskAggregator,
    GlobalKillSwitch,
    PortfolioRiskLimits,
    TrackRiskSnapshot,
)
from schwab_bot.kalshi.engine import KalshiL2Book, PassiveMarketMaker, PassiveMmConfig
from schwab_bot.lab.sweeper import VectorBTSweeper
from schwab_bot.options.black_scholes import (
    OptionQuoteGateConfig,
    bsm_price_and_greeks,
    evaluate_option_quote,
    has_american_ex_div_early_assignment_risk,
    implied_volatility_bsm,
)


def test_options_second_order_greeks_wing_iv_and_ex_div_guards() -> None:
    s, k, t, r, q, sig = 100.0, 105.0, 30.0 / 365.0, 0.045, 0.015, 0.22
    dv = 1e-4
    dt = 1.0 / 36500.0

    for ot in ("call", "put"):
        val = bsm_price_and_greeks(ot, s, k, t, r, q, sig)  # type: ignore[arg-type]
        v_up = bsm_price_and_greeks(ot, s, k, t, r, q, sig + dv)  # type: ignore[arg-type]
        v_dn = bsm_price_and_greeks(ot, s, k, t, r, q, sig - dv)  # type: ignore[arg-type]
        t_dn = bsm_price_and_greeks(ot, s, k, t - dt, r, q, sig)  # type: ignore[arg-type]

        fd_vanna = (v_up.delta - v_dn.delta) / (2.0 * dv)
        fd_vomma = ((v_up.vega_per_1pct - v_dn.vega_per_1pct) * 100.0) / (2.0 * dv)
        fd_charm_day = ((t_dn.delta - val.delta) / dt) / 365.0

        assert val.vanna == pytest.approx(fd_vanna, abs=1e-3)
        assert val.vomma == pytest.approx(fd_vomma, abs=1e-2)
        assert val.charm_per_day == pytest.approx(fd_charm_day, abs=1e-4)

    # Wing IV convergence (7 DTE, 25% OTM, 85% vol)
    wing_put = bsm_price_and_greeks("put", 100.0, 75.0, 7.0 / 365.0, 0.045, 0.015, 0.85)
    solved_iv = implied_volatility_bsm("put", wing_put.price, 100.0, 75.0, 7.0 / 365.0, 0.045, 0.015)
    assert solved_iv == pytest.approx(0.85, abs=1e-5)

    # Deep-OTM put delta cancellation fix stays finite & non-positive
    deep_otm = bsm_price_and_greeks("put", 100.0, 50.0, 14.0 / 365.0, 0.045, 0.01, 0.20)
    assert deep_otm.delta <= 0.0

    # Vanna crash guard blocks excessive short-put vanna
    put_val = bsm_price_and_greeks("put", 53.0, 50.0, 30.0 / 365.0, 0.045, 0.015, 0.24)
    blocked = evaluate_option_quote(
        put_val,
        50.0,
        30.0,
        put_val.price + 0.08,
        put_val.price + 0.14,
        OptionQuoteGateConfig(max_abs_vanna=0.05),
    )
    assert blocked.action == "NO_TRADE"
    assert blocked.reason == "vanna_crash_risk_exceeded"

    # American ex-dividend early-assignment guard blocks covered call when extrinsic <= dividend
    itm_call = bsm_price_and_greeks("call", 100.0, 95.0, 10.0 / 365.0, 0.045, 0.02, 0.20)
    assert has_american_ex_div_early_assignment_risk("call", itm_call.extrinsic, itm_call.extrinsic + 0.05, 3.0, 10.0)
    assert not has_american_ex_div_early_assignment_risk("put", itm_call.extrinsic, itm_call.extrinsic + 0.05, 3.0, 10.0)
    ex_div_rej = evaluate_option_quote(
        itm_call,
        95.0,
        10.0,
        itm_call.price + 0.08,
        itm_call.price + 0.14,
        OptionQuoteGateConfig(
            min_abs_delta=0.10,
            max_abs_delta=0.95,
            owned_underlying_shares=100,
            upcoming_dividend_usd=itm_call.extrinsic + 0.05,
            days_to_ex_div=3.0,
        ),
    )
    assert ex_div_rej.action == "NO_TRADE"
    assert ex_div_rej.reason == "american_ex_div_early_assignment_risk"


def test_post_trade_tca_store_and_adverse_selection_alert(tmp_path: Path) -> None:
    store = TcaStore(tmp_path / "tca.db")
    rec1 = FillTcaRecord(
        order_id="ord-1",
        ts_utc=now_utc_iso(),
        venue="SCHWAB",
        asset_bucket="equities_etf",
        symbol="SPY",
        side="BUY",
        quantity=10.0,
        arrival_bid=500.00,
        arrival_ask=500.10,
        fill_price=500.02,  # Beat arrival mid 500.05 by -0.6 bps
        commission_usd=0.0,
        strategy="core_blend",
    )
    store.record_fill(rec1)
    assert rec1.implementation_shortfall_bps < 0.0
    assert rec1.es_qs_ratio is not None and rec1.es_qs_ratio < 1.0

    # Backfill negative post-fill markout (price dropped right after BUY -> adverse selection!)
    assert store.update_markouts("ord-1", mid_5s=499.50, mid_30s=499.40, mid_5m=499.60)
    summary = store.summarize(venue="SCHWAB")
    assert summary.fill_count == 1
    assert summary.avg_is_bps < 0.0
    assert summary.avg_markout_5s_bps is not None and summary.avg_markout_5s_bps < -5.0
    assert summary.adverse_selection_alert is True


def test_cross_asset_risk_aggregator_and_global_kill_switch(tmp_path: Path) -> None:
    ks = GlobalKillSwitch(tmp_path / "global_kill.flag")
    agg = CrossAssetRiskAggregator(
        start_of_day_nav_usd=10_000.0,
        kill_switch=ks,
        limits=PortfolioRiskLimits(
            max_daily_loss_pct=0.02,
            max_total_leverage=1.0,
            min_futures_margin_buffer_mult=2.5,
            max_options_net_abs_vanna=100.0,
            max_kalshi_event_concentration_pct=0.15,
        ),
    )

    # Healthy multi-track exposure passes
    agg.update_track(TrackRiskSnapshot(bucket="equities_etf", reserved_collateral_usd=4_000.0, daily_pnl_usd=25.0))
    agg.update_track(TrackRiskSnapshot(bucket="options", reserved_collateral_usd=3_000.0, options_net_vanna=20.0))
    ok = agg.evaluate()
    assert ok.allowed is True
    assert ok.kill_switch_tripped is False

    # Under-buffered CME Micro Futures (<2.5x maintenance margin) is blocked
    bad_fut = agg.evaluate(
        proposed=TrackRiskSnapshot(
            bucket="cme_futures",
            reserved_collateral_usd=1_500.0,
            futures_maintenance_margin_usd=1_000.0,
            futures_allocated_cash_usd=1_500.0,
        )
    )
    assert bad_fut.allowed is False
    assert any("futures_margin_buffer_too_low" in r for r in bad_fut.reasons)

    # Kalshi single-event concentration (>15% of $10k = $1,500) is blocked
    bad_kal = agg.evaluate(
        proposed=TrackRiskSnapshot(
            bucket="kalshi_macro",
            reserved_collateral_usd=2_000.0,
            kalshi_max_single_event_usd=2_000.0,
        )
    )
    assert bad_kal.allowed is False
    assert any("kalshi_event_concentration_exceeded" in r for r in bad_kal.reasons)

    # Aggregate daily loss >= 2.0% ($250 on $10k) auto-trips the durable Global Kill Switch
    agg.update_track(TrackRiskSnapshot(bucket="equities_etf", reserved_collateral_usd=4_000.0, daily_pnl_usd=-250.0))
    tripped = agg.evaluate()
    assert tripped.allowed is False
    assert tripped.kill_switch_tripped is True
    assert ks.is_tripped() is True


def test_kalshi_macro_release_blackout_and_widen_guard() -> None:
    book = KalshiL2Book("KXCPI-26DEC")
    book.apply_snapshot(yes_bids=[(4800, 100)], no_bids=[(4800, 100)], seq=1)  # YES bid 48c, ask 52c
    mm = PassiveMarketMaker(PassiveMmConfig(min_spread_ticks=200, edge_inside_ticks=100))

    # Normal window (30 min before CPI) -> normal passive quote
    normal = mm.on_book_update_with_news_window(book, net_yes_inventory=0, now_ms=1_000, ms_to_next_release=1_800_000)
    assert normal.action == "QUOTE"
    assert normal.yes_bid_ticks is not None

    # Warning window (10 min before CPI) -> widens quote further from mid (+200 ticks cushion)
    warn = mm.on_book_update_with_news_window(book, net_yes_inventory=0, now_ms=2_000, ms_to_next_release=600_000)
    assert warn.action == "QUOTE"
    assert warn.yes_bid_ticks is not None and warn.yes_bid_ticks < normal.yes_bid_ticks

    # Blackout window (2 min before CPI & 1 min after CPI) -> CANCEL_ALL immediately
    pre = mm.on_book_update_with_news_window(book, net_yes_inventory=0, now_ms=3_000, ms_to_next_release=120_000)
    post = mm.on_book_update_with_news_window(book, net_yes_inventory=0, now_ms=4_000, ms_to_next_release=-60_000)
    assert pre.action == "CANCEL_ALL"
    assert "macro_release_blackout_window" in pre.reason
    assert post.action == "CANCEL_ALL"
    assert "macro_release_blackout_window" in post.reason


def test_sweeper_guarded_sweep_holdout_and_jitter() -> None:
    # Build deterministic 60-bar synthetic frame
    ts = pd.date_range("2026-11-02 14:30:00+00:00", periods=60, freq="1min")
    base = 4.0 + 0.05 * np.sin(np.linspace(0, 6.0, 60))
    df = pd.DataFrame(
        {
            "ts_utc": ts,
            "symbol": "XYZ",
            "venue": "NASDAQ",
            "open": base,
            "high": base + 0.04,
            "low": base - 0.04,
            "close": base + 0.01,
            "volume": 50_000.0,
            "bid": base,
            "ask": base + 0.02,
            "bid_size": 500,
            "ask_size": 500,
        }
    )
    sweeper = VectorBTSweeper(BotConfig())
    results = sweeper.run_guarded_sweep("vwap_pullback", df, starting_equity=5_000.0, spread_multipliers=(1.0,))
    assert len(results) > 0
    top = results[0]
    assert top.holdout_scorecard is not None
    assert top.jitter_pass_rate is not None
    assert 0.0 <= top.jitter_pass_rate <= 1.0
    assert isinstance(top.jitter_stable, bool)
