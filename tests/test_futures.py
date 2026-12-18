"""Unit tests for Track C CME Micro Futures (MES / MNQ) Stage 1 backtest engine & risk guardrails."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from schwab_bot.futures import (
    CME_MICRO_SPECS,
    FuturesBar,
    FuturesRiskConfig,
    run_futures_backtest,
)

ET_TZ = ZoneInfo("America/New_York")


def _make_day_bars(
    day_str: str,
    ohlc_rows: list[tuple[float, float, float, float, float]],
    *,
    start_hour: int = 9,
    start_min: int = 30,
    step_min: int = 5,
) -> list[FuturesBar]:
    y, m, d = (int(x) for x in day_str.split("-"))
    t0 = datetime(y, m, d, start_hour, start_min, tzinfo=ET_TZ)
    out: list[FuturesBar] = []
    for i, (o, h, l, c, v) in enumerate(ohlc_rows):
        ts = (t0 + timedelta(minutes=i * step_min)).astimezone(timezone.utc)
        out.append(FuturesBar(ts_utc=ts, open=o, high=h, low=l, close=c, volume=v))
    return out


def test_cme_micro_contract_specs_and_tick_rounding():
    mes = CME_MICRO_SPECS["MES"]
    mnq = CME_MICRO_SPECS["MNQ"]
    assert mes.multiplier_usd == 5.0
    assert mes.tick_value_usd == 1.25
    assert mes.round_to_tick(7000.13) == 7000.25
    assert mnq.multiplier_usd == 2.0
    assert mnq.tick_value_usd == 0.50
    assert mnq.round_trip_commission_usd == 2.50


def test_orb_worst_case_stop_priority_and_exact_net_pnl():
    # Build 2 days so IS/OOS split works cleanly.
    # Day 1: 15-min ORB = [6000.0, 6004.0] (4 pts, ATR ~ 4 pts -> stop_dist = 6 pts = $30 on MES)
    # Bar 3 (09:45) breaks out above 6004 -> enters LONG on bar 4 open (6005.0 + 0.25 slip = 6005.25)
    # Bar 4 swings BOTH below stop (5999.25) AND above target (6017.25) -> MUST conservatively fill HARD_STOP!
    day1 = _make_day_bars(
        "2026-12-10",
        [
            (6001.0, 6003.0, 6000.0, 6002.0, 500),  # 09:30
            (6002.0, 6004.0, 6000.5, 6003.0, 500),  # 09:35
            (6003.0, 6004.0, 6001.0, 6003.5, 500),  # 09:40 (ORB ends: 6000..6004)
            (6003.5, 6005.5, 6003.0, 6005.0, 800),  # 09:45 -> LONG signal
            (6005.0, 6025.0, 5990.0, 6010.0, 900),  # 09:50 -> entry @ 6005.25; hits BOTH stop & target -> HARD_STOP!
            (6010.0, 6012.0, 6009.0, 6011.0, 400),  # 09:55
        ],
    )
    # Day 2: Clean breakout to take profit
    day2 = _make_day_bars(
        "2026-12-11",
        [
            (6010.0, 6013.0, 6010.0, 6012.0, 500),  # 09:30
            (6012.0, 6014.0, 6011.0, 6013.0, 500),  # 09:35
            (6013.0, 6014.0, 6011.0, 6013.5, 500),  # 09:40 (ORB: 6010..6014)
            (6013.5, 6016.0, 6013.0, 6015.0, 800),  # 09:45 -> LONG signal
            (6015.0, 6018.0, 6014.5, 6017.0, 700),  # 09:50 -> entry @ 6015.25
            (6017.0, 6035.0, 6016.5, 6032.0, 900),  # 09:55 -> hits TAKE_PROFIT
        ],
    )
    rep = run_futures_backtest(
        day1 + day2,
        symbol="MES",
        strategy="orb",
        risk=FuturesRiskConfig(max_trades_per_day=1, max_daily_loss_usd=100.0, max_stop_usd=100.0),
    )
    assert rep.full.trades == 2
    t1, t2 = rep.sample_trades[0], rep.sample_trades[1]
    assert t1["exit_reason"] == "HARD_STOP"
    assert t1["net_pnl_usd"] < 0.0
    assert t2["exit_reason"] == "TAKE_PROFIT"
    assert t2["net_pnl_usd"] > 0.0
    # Verify net = gross - commission - slippage (within rounding)
    for t in rep.sample_trades:
        assert abs(t["net_pnl_usd"] - (t["gross_pnl_usd"] - t["commission_usd"] - t["slippage_usd"])) < 0.05


def test_daily_kill_switch_locks_out_second_trade_and_eod_flattens():
    # Daily loss limit = $20; first trade stops out for >$20 -> MUST lock out any second entry same day!
    day = _make_day_bars(
        "2026-12-15",
        [
            (6000.0, 6004.0, 6000.0, 6002.0, 500),  # 09:30
            (6002.0, 6004.0, 6000.0, 6003.0, 500),  # 09:35
            (6003.0, 6004.0, 6000.0, 6003.5, 500),  # 09:40 (ORB: 6000..6004)
            (6003.5, 6006.0, 6003.0, 6005.0, 800),  # 09:45 -> LONG signal 1
            (6005.0, 6005.5, 5995.0, 5996.0, 900),  # 09:50 -> stops out for ~$35 -> daily kill switch triggers!
            (5996.0, 5997.0, 5990.0, 5992.0, 900),  # 09:55 -> SHORT breakout below ORB low, MUST BE BLOCKED!
            (5992.0, 5993.0, 5985.0, 5986.0, 900),  # 10:00
        ],
    )
    rep = run_futures_backtest(
        day,
        symbol="MES",
        strategy="orb",
        risk=FuturesRiskConfig(max_trades_per_day=3, max_daily_loss_usd=20.0, max_stop_usd=100.0),
    )
    assert rep.full.trades == 1
    assert rep.full.daily_kill_hits == 1

    # Also test mandatory EOD flat when neither stop nor target hits
    day_flat = _make_day_bars(
        "2026-12-14",
        [
            (6000.0, 6003.0, 6000.0, 6002.0, 500),  # 09:30
            (6002.0, 6003.0, 6000.0, 6002.5, 500),  # 09:35
            (6002.5, 6003.0, 6000.0, 6002.75, 500), # 09:40
            (6002.75, 6004.5, 6002.5, 6004.0, 800), # 09:45 -> LONG signal
            (6004.0, 6005.0, 6003.5, 6004.5, 500),  # 09:50 -> entry, stays inside stop/target
            (6004.5, 6005.5, 6004.0, 6005.0, 500),  # 09:55 -> last bar of day -> EOD_FLAT_1555
        ],
    )
    rep_flat = run_futures_backtest(
        day_flat,
        symbol="MES",
        strategy="orb",
        risk=FuturesRiskConfig(max_trades_per_day=1, max_daily_loss_usd=100.0, max_stop_usd=100.0),
    )
    assert rep_flat.full.trades == 1
    assert rep_flat.sample_trades[0]["exit_reason"] == "EOD_FLAT_1555"
