"""Tests for fixed-point integer sub-penny ticks, session policy, and tick-exact cost gating."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from schwab_bot.config import BotConfig, SessionMode
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.session import (
    SessionPolicy,
    parse_hhmm_to_sec,
)
from schwab_bot.engine.ticks import (
    DOLLAR_TICKS,
    PENNY_TICKS,
    SUBPENNY_TICKS,
    TICKS_PER_DOLLAR,
    dollars_to_ticks,
    marketable_buy_limit_ticks,
    marketable_sell_limit_ticks,
    notional_ticks,
    price_to_ticks,
    stop_price_ticks,
    target_price_ticks,
    tick_increment_for_ticks,
    ticks_to_price,
)


def test_price_and_dollars_to_ticks_exact_without_float_drift() -> None:
    assert TICKS_PER_DOLLAR == 10_000
    assert DOLLAR_TICKS == 10_000
    assert PENNY_TICKS == 100
    assert SUBPENNY_TICKS == 1

    assert price_to_ticks(0.29) == 2_900
    assert price_to_ticks(0.9999) == 9_999
    assert price_to_ticks(1.00) == 10_000
    assert price_to_ticks(1.0001) == 10_001
    assert price_to_ticks(6.85) == 68_500
    assert ticks_to_price(68_500) == 6.85
    assert ticks_to_price(9_999) == 0.9999
    assert dollars_to_ticks(0.0) == 0
    assert dollars_to_ticks(6.95) == 69_500
    assert dollars_to_ticks(2_000.0) == 20_000_000

    for bad in (0.0, -1.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            price_to_ticks(bad)


def test_rule_612_tick_increment_and_marketable_limits() -> None:
    assert tick_increment_for_ticks(9_999) == 1
    assert tick_increment_for_ticks(10_000) == 100
    assert tick_increment_for_ticks(10_001) == 100
    assert tick_increment_for_ticks(9_999, min_increment_ticks=100) == 100

    # Buy ceil
    assert marketable_buy_limit_ticks(9_999) == 9_999
    assert marketable_buy_limit_ticks(10_000) == 10_000
    assert marketable_buy_limit_ticks(10_001) == 10_100
    assert marketable_buy_limit_ticks(68_401) == 68_500
    assert marketable_buy_limit_ticks(9_950, min_increment_ticks=100) == 10_000

    # Sell floor with slippage
    assert marketable_sell_limit_ticks(68_500, 0.005) == 68_100  # 68500 * 0.995 = 68157.5 -> floor 68100
    assert marketable_sell_limit_ticks(10_000, 0.005) == 9_950   # crosses below $1.00 -> sub-penny 9950
    assert marketable_sell_limit_ticks(10_000, 0.0) == 10_000
    assert marketable_sell_limit_ticks(5_000, 0.005) == 4_975
    assert marketable_sell_limit_ticks(5_000, 0.005, min_increment_ticks=100) == 4_900
    assert marketable_sell_limit_ticks(50, 0.99) >= 1


def test_stop_target_and_notional_ticks() -> None:
    assert stop_price_ticks(68_500, 0.01) == 67_815
    assert target_price_ticks(68_500, 1_500) == 70_000
    assert notional_ticks(100, 68_500) == 6_850_000


def test_session_policy_regular_extended_and_overnight_wrap() -> None:
    assert parse_hhmm_to_sec("09:30") == 34_200
    assert parse_hhmm_to_sec("15:55") == 57_300

    regular = BotConfig().to_session_policy()
    assert regular.mode == SessionMode.REGULAR_ONLY
    assert regular.order_session == "NORMAL"
    assert not regular.is_entry_allowed(parse_hhmm_to_sec("09:29"), et_weekday=1, is_trading_day=True)
    assert regular.is_entry_allowed(parse_hhmm_to_sec("09:30"), et_weekday=1, is_trading_day=True)
    assert not regular.is_entry_allowed(parse_hhmm_to_sec("15:55"), et_weekday=1, is_trading_day=True)
    assert regular.should_flatten(parse_hhmm_to_sec("15:55"), et_weekday=1)
    assert not regular.is_entry_allowed(parse_hhmm_to_sec("10:00"), et_weekday=5, is_trading_day=False)

    extended = BotConfig(
        session_mode=SessionMode.EXTENDED_HOURS,
        entry_start_et="04:00",
        entry_end_et="19:55",
        flatten_et="19:55",
        order_session="SEAMLESS",
    ).to_session_policy()
    assert extended.is_entry_allowed(parse_hhmm_to_sec("04:15"), et_weekday=2, is_trading_day=True)
    assert extended.is_entry_allowed(parse_hhmm_to_sec("17:30"), et_weekday=2, is_trading_day=True)
    assert extended.should_flatten(parse_hhmm_to_sec("19:55"), et_weekday=2)

    overnight = SessionPolicy(
        mode=SessionMode.CONTINUOUS_24_5,
        entry_start_sec=parse_hhmm_to_sec("20:00"),
        entry_end_sec=parse_hhmm_to_sec("04:00"),
        flatten_sec=None,
        weekend_flatten_weekday=4,  # Friday
        weekend_flatten_sec=parse_hhmm_to_sec("19:55"),
        vwap_reset_sec=parse_hhmm_to_sec("09:30"),
        order_session="SEAMLESS",
    )
    assert overnight.is_entry_allowed(parse_hhmm_to_sec("23:30"), et_weekday=0, is_trading_day=True)
    assert overnight.is_entry_allowed(parse_hhmm_to_sec("02:15"), et_weekday=1, is_trading_day=True)
    assert not overnight.is_entry_allowed(parse_hhmm_to_sec("12:00"), et_weekday=1, is_trading_day=True)
    assert not overnight.should_flatten(parse_hhmm_to_sec("15:55"), et_weekday=1)
    assert overnight.should_flatten(parse_hhmm_to_sec("19:55"), et_weekday=4)
    # Effective VWAP session date stays on prior date before vwap_reset_sec
    assert overnight.effective_session_date(20260106, parse_hhmm_to_sec("08:00"), 20260105) == 20260105
    assert overnight.effective_session_date(20260106, parse_hhmm_to_sec("09:30"), 20260105) == 20260106

    always = BotConfig(
        session_mode=SessionMode.CONTINUOUS_24_7,
        entry_start_et="00:00",
        entry_end_et="23:59",
        flatten_et=None,
        order_session="SEAMLESS",
    ).to_session_policy()
    assert always.is_entry_allowed(parse_hhmm_to_sec("03:00"), et_weekday=6, is_trading_day=False)
    assert not always.should_flatten(parse_hhmm_to_sec("15:55"), et_weekday=4)


def test_bot_config_disaster_stop_pct_and_tick_exact_cost_gate() -> None:
    cfg = BotConfig()
    assert cfg.disaster_stop_pct == 0.05

    now = datetime(2026, 1, 6, 15, 0, tzinfo=timezone.utc)
    # Exact boundary: spread = $0.01 on 100 sh -> $1.00 cost; target = $0.025 -> $2.50 gross => exactly 2.5x PASS
    q = QuoteSnapshot(
        symbol="XYZ",
        venue="NASDAQ",
        bid=4.99,
        ask=5.00,
        bid_size=500,
        ask_size=500,
        ts_utc=now,
    )
    decision = evaluate_cost_gate(q, shares=100, target_move_per_share=0.025, now_utc=now, config=cfg)
    assert decision.passed is True
    assert decision.snapshot.round_trip_cost == pytest.approx(1.0)
    assert decision.snapshot.expected_gross_profit == pytest.approx(2.5)
    assert decision.snapshot.reward_to_cost_ratio == pytest.approx(2.5)
