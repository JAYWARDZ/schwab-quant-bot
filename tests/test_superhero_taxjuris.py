"""Defensive verification suite for Superhero Programmer #4 (TaxJuris).

Validates regulatory, tax, settlement, half-day, fail-closed kill-switch,
ex-dividend Parquet hygiene, hysteresis, TCA, and options pin-risk welds.
"""

from __future__ import annotations

import inspect
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from schwab_bot.analytics.tca import TcaStore
from schwab_bot.config import AccountMode, BotConfig, TradingStage
from schwab_bot.data import etf_daily
from schwab_bot.data.etf_daily import EtfDailyDataLoader
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.etf_executor import (
    EtfExecutionHaltedError,
    EtfPaperExecutor,
    EtfSchwabLiveExecutor,
    _assert_not_killed as etf_assert_not_killed,
    _validate_live_quote_nbbo,
    evaluate_etf_paper_graduation,
)
from schwab_bot.engine.etf_swing import DailyBar, EtfSwingConfig, EtfSwingPortfolioEngine
from schwab_bot.engine.etf_tiers import (
    is_small_account_tier,
    map_target_weights_to_execution_tier,
    resolve_execution_symbol,
    resolve_tier_with_hysteresis,
)
from schwab_bot.engine.execution_port import AccountMetrics, FillEvent, OpenOrderView, OrderSubmissionAck
from schwab_bot.engine.ledger import SettledCashLedger, UsMarketCalendar
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.engine.signals import BarEvent, BarSignal
from schwab_bot.engine.strategy_core import StrategyCore
from schwab_bot.futures.engine import FuturesBar, FuturesRiskConfig, run_futures_backtest
from schwab_bot.futures.paper_runner import (
    FuturesPaperHaltedError,
    _assert_not_killed as futures_assert_not_killed,
)
from schwab_bot.options.macro_wheel import DEFAULT_MACRO_TREND_UNIVERSE
from schwab_bot.options.wheel_paper_runner import (
    WheelPaperHaltedError,
    _assert_not_killed as wheel_assert_not_killed,
    run_wheel_paper_step,
)

ET_TZ = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Weld 1: Fedwire Bank-Holiday Settlement & SQLite Durability
# ---------------------------------------------------------------------------


def test_fedwire_bank_holidays_split_trading_vs_settlement_and_prevent_gfv(tmp_path: Path) -> None:
    cal = UsMarketCalendar()

    # Columbus Day 2026 (2nd Monday of Oct = 2026-10-12): NYSE open, Fedwire closed
    assert cal.is_trading_day(date(2026, 10, 12)) is True
    assert cal.is_settlement_day(date(2026, 10, 12)) is False
    assert cal.next_settlement_date(date(2026, 10, 9)) == date(2026, 10, 13)
    assert cal.next_settlement_date(date(2026, 10, 12)) == date(2026, 10, 13)

    # Veterans Day 2026 (Wed Nov 11): NYSE open, Fedwire closed -> Tue trade settles Thu Nov 12
    assert cal.is_trading_day(date(2026, 11, 11)) is True
    assert cal.is_settlement_day(date(2026, 11, 11)) is False
    assert cal.next_settlement_date(date(2026, 11, 10)) == date(2026, 11, 12)
    assert cal.next_settlement_date(date(2026, 11, 11)) == date(2026, 11, 12)

    # Weekend Veterans Day observation (Sat Nov 11, 2023 -> Fri Nov 10; Sun Nov 11, 2029 -> Mon Nov 12)
    assert cal.is_trading_day(date(2023, 11, 10)) is True
    assert cal.is_settlement_day(date(2023, 11, 10)) is False
    assert cal.next_settlement_date(date(2023, 11, 9)) == date(2023, 11, 13)
    assert cal.is_trading_day(date(2029, 11, 12)) is True
    assert cal.is_settlement_day(date(2029, 11, 12)) is False
    assert cal.next_settlement_date(date(2029, 11, 9)) == date(2029, 11, 13)

    # Ad-hoc National Day of Mourning / emergency closure support
    cal_mourning = UsMarketCalendar(extra_closed_dates=[date(2025, 1, 9)])
    assert cal_mourning.is_trading_day(date(2025, 1, 9)) is False
    assert cal_mourning.is_settlement_day(date(2025, 1, 9)) is False
    assert cal_mourning.next_settlement_date(date(2025, 1, 8)) == date(2025, 1, 10)

    # SettledCashLedger: proceeds from sell on Tue Nov 10 stay unsettled on Veterans Day Nov 11 (zero GFV)
    db_path = tmp_path / "fedwire.db"
    with SettledCashLedger(db_path, initial_settled_cash=1000.0, calendar=cal) as ledger:
        # Verify crash-durable SQLite pragmas: synchronous=FULL (2), busy_timeout=5000, journal_mode=wal
        assert ledger._conn.execute("PRAGMA synchronous;").fetchone()[0] == 2
        assert ledger._conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 5000
        assert str(ledger._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"

        settle_dt = ledger.on_sell_fill("s-vet", gross_proceeds=500.0, commission=0.0, trade_date=date(2026, 11, 10))
        assert settle_dt == date(2026, 11, 12)
        assert ledger.available_settled_cash(date(2026, 11, 11)) == pytest.approx(1000.0)
        assert ledger.unsettled_cash(date(2026, 11, 11)) == pytest.approx(500.0)
        assert ledger.available_settled_cash(date(2026, 11, 12)) == pytest.approx(1500.0)


# ---------------------------------------------------------------------------
# Weld 2: Half-Day Early-Close Enforcement & Honest Futures Gap-Stop Fills
# ---------------------------------------------------------------------------


def test_risk_guard_blocks_entries_at_early_close_1255_et(tmp_path: Path) -> None:
    cfg = BotConfig()
    with SettledCashLedger(tmp_path / "rg_half.db", initial_settled_cash=2000.0) as ledger:
        guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)

        def _make_intent(dt_et: datetime, oid: str) -> OrderIntent:
            ts = dt_et.astimezone(timezone.utc)
            return OrderIntent(
                order_id=oid,
                symbol="XYZ",
                strategy="vwap",
                side="BUY",
                shares=20,
                limit_price=6.50,
                target_move_per_share=0.25,
                quote=QuoteSnapshot(
                    symbol="XYZ",
                    venue="NASDAQ",
                    bid=6.49,
                    ask=6.50,
                    bid_size=500,
                    ask_size=500,
                    ts_utc=ts,
                ),
                now_utc=ts,
            )

        # Black Friday 2026-11-27 (13:00 ET close): 12:54 allowed, 12:55 & 14:00 blocked
        ok_1254 = guard.evaluate_entry(_make_intent(datetime(2026, 11, 27, 12, 54, tzinfo=ET_TZ), "o1"), 2000.0, 0.0, 0.0)
        blk_1255 = guard.evaluate_entry(_make_intent(datetime(2026, 11, 27, 12, 55, tzinfo=ET_TZ), "o2"), 2000.0, 0.0, 0.0)
        blk_1400 = guard.evaluate_entry(_make_intent(datetime(2026, 11, 27, 14, 0, tzinfo=ET_TZ), "o3"), 2000.0, 0.0, 0.0)
        assert ok_1254.allowed is True
        assert blk_1255.allowed is False and "12:55" in blk_1255.reason
        assert blk_1400.allowed is False

        # Normal day 2026-11-25: 14:00 ET is still allowed
        ok_normal = guard.evaluate_entry(_make_intent(datetime(2026, 11, 25, 14, 0, tzinfo=ET_TZ), "o4"), 2000.0, 0.0, 0.0)
        assert ok_normal.allowed is True


def test_strategy_core_quote_tick_flattens_on_half_day_1255_et(tmp_path: Path) -> None:
    class _MiniPort:
        def __init__(self) -> None:
            self.seq = 0
            self.pos = 0
            self.submitted: list[dict[str, Any]] = []

        def next_order_id(self, side: str) -> str:
            self.seq += 1
            return f"O-{side}-{self.seq}"

        def min_price_increment_ticks(self, symbol: str) -> int | None:
            return None

        def submit_limit_order(
            self,
            order_id: str,
            side: str,
            shares: int,
            limit_price_ticks: int,
            reduce_only: bool,
            intent_meta: dict[str, Any],
        ) -> OrderSubmissionAck:
            self.submitted.append({"order_id": order_id, "side": side, "shares": shares, "reduce_only": reduce_only})
            return OrderSubmissionAck(order_id=order_id, accepted=True, exec_limit_price_ticks=limit_price_ticks)

        def cancel_order(self, order_id: str) -> None:
            pass

        def get_open_position_qty(self, symbol: str, strategy: str) -> int:
            return self.pos

        def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
            return []

        def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
            return AccountMetrics(current_equity=2000.0, open_long_market_value=0.0, open_buy_reserves=0.0)

    class _OneEntrySignal:
        def __init__(self) -> None:
            self.fired = False

        def on_bar(self, bar: BarEvent) -> BarSignal:
            if not self.fired:
                self.fired = True
                return BarSignal(True, False, "enter", 0.20, 0.02, {})
            return BarSignal(False, False, "hold", 0.0, 0.02, {})

        def evaluate_quote_entry(self, quote: Any, min_increment_ticks: int | None = None) -> None:
            return None

    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    with SettledCashLedger(tmp_path / "sc_half.db", initial_settled_cash=2000.0) as ledger:
        guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
        port = _MiniPort()
        core = StrategyCore(
            symbol="XYZ",
            venue="NASDAQ",
            strategy_name="vwap",
            display_name="VWAP",
            params={"stop_pct": 0.02},
            bot_config=cfg,
            signal_engine=_OneEntrySignal(),
            execution_port=port,
            risk_guard=guard,
        )
        # Enter on Black Friday 2026-11-27 at 11:00 ET
        t_in = datetime(2026, 11, 27, 11, 0, tzinfo=ET_TZ).astimezone(timezone.utc)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=t_in,
                open=6.00,
                high=6.01,
                low=5.99,
                close=6.00,
                volume=1000.0,
                bid=5.99,
                ask=6.00,
                bid_size=200,
                ask_size=200,
                venue="NASDAQ",
            )
        )
        assert len(port.submitted) == 1 and port.submitted[0]["side"] == "BUY"
        port.pos = port.submitted[0]["shares"]
        core.on_order_filled(
            FillEvent(
                order_id=port.submitted[0]["order_id"],
                side="BUY",
                fill_price_ticks=60_000,
                fill_qty=port.pos,
                ts_utc=t_in,
                is_final=True,
            )
        )

        # Quote tick (no bar!) at 12:55 ET on Black Friday MUST trigger EOD flatten SELL!
        t_flat = datetime(2026, 11, 27, 12, 55, tzinfo=ET_TZ).astimezone(timezone.utc)
        core.on_quote_tick(
            QuoteSnapshot(
                symbol="XYZ",
                venue="NASDAQ",
                bid=6.05,
                ask=6.06,
                bid_size=200,
                ask_size=200,
                ts_utc=t_flat,
            )
        )
        assert len(port.submitted) == 2
        assert port.submitted[1]["side"] == "SELL"
        assert port.submitted[1]["reduce_only"] is True


def _make_futures_bars(day_str: str, rows: list[tuple[int, int, float, float, float, float, float]]) -> list[FuturesBar]:
    y, m, d = (int(x) for x in day_str.split("-"))
    out: list[FuturesBar] = []
    for hh, mm, o, h, l, c, v in rows:
        ts = datetime(y, m, d, hh, mm, tzinfo=ET_TZ).astimezone(timezone.utc)
        out.append(FuturesBar(ts_utc=ts, open=o, high=h, low=l, close=c, volume=v))
    return out


def test_futures_engine_early_close_1255_flatten_and_gap_through_stop_fills() -> None:
    # 1. Black Friday 2026-11-27 early close: even if bars run to 15:55 ET, MUST flatten by 12:55 ET!
    bf_rows = [
        (9, 30, 6000.0, 6003.0, 6000.0, 6002.0, 500),
        (9, 35, 6002.0, 6003.0, 6000.0, 6002.5, 500),
        (9, 40, 6002.5, 6003.0, 6000.0, 6002.75, 500),
        (9, 45, 6002.75, 6004.5, 6002.5, 6004.0, 800),   # LONG signal
        (9, 50, 6004.0, 6005.0, 6003.5, 6004.5, 500),    # enters LONG
        (12, 50, 6004.5, 6005.5, 6004.0, 6005.0, 500),
        (12, 55, 6005.0, 6005.5, 6004.5, 6005.25, 500),  # early-close flatten bar
        (15, 55, 6010.0, 6012.0, 6009.0, 6011.0, 500),   # post-13:00 Globex bar MUST be ignored
    ]
    rep_bf = run_futures_backtest(
        _make_futures_bars("2026-11-27", bf_rows),
        symbol="MES",
        strategy="orb",
        risk=FuturesRiskConfig(max_trades_per_day=2, max_daily_loss_usd=100.0, max_stop_usd=100.0),
    )
    assert rep_bf.full.trades == 1
    tr_bf = rep_bf.sample_trades[0]
    assert tr_bf["exit_time_et"] == "12:55"
    assert tr_bf["exit_reason"] == "EOD_FLAT_EARLY_1255"

    # 2. LONG gap-down through stop: bar opens at 5980.0 << stop (~5999.75) -> exit fills at 5980.0 - 0.25 slip = 5979.75!
    long_gap_rows = [
        (9, 30, 6001.0, 6003.0, 6000.0, 6002.0, 500),
        (9, 35, 6002.0, 6004.0, 6000.5, 6003.0, 500),
        (9, 40, 6003.0, 6004.0, 6001.0, 6003.5, 500),
        (9, 45, 6003.5, 6005.5, 6003.0, 6005.0, 800),    # LONG signal
        (9, 50, 6005.0, 6006.0, 6004.0, 6005.5, 600),    # enters LONG @ 6005.25
        (9, 55, 5980.0, 5982.0, 5978.0, 5981.0, 900),    # GAPS DOWN well below stop!
    ]
    rep_lg = run_futures_backtest(
        _make_futures_bars("2026-12-10", long_gap_rows),
        symbol="MES",
        strategy="orb",
        risk=FuturesRiskConfig(max_trades_per_day=1, max_daily_loss_usd=500.0, max_stop_usd=100.0),
    )
    assert rep_lg.full.trades == 1
    tr_lg = rep_lg.sample_trades[0]
    assert tr_lg["side"] == "LONG"
    assert tr_lg["exit_reason"] == "HARD_STOP"
    assert tr_lg["exit_price"] == pytest.approx(5979.75)  # min(stop, 5980.0) - 0.25 slip
    assert tr_lg["exit_price"] < tr_lg["stop_price"] - 10.0

    # 3. SHORT gap-up through stop: bar opens at 6030.0 >> stop -> exit fills at 6030.0 + 0.25 slip = 6030.25!
    short_gap_rows = [
        (9, 30, 6002.0, 6004.0, 6000.0, 6001.0, 500),
        (9, 35, 6001.0, 6003.5, 6000.0, 6000.5, 500),
        (9, 40, 6000.5, 6003.0, 6000.0, 6000.25, 500),
        (9, 45, 6000.25, 6001.0, 5998.0, 5999.0, 800),   # SHORT breakout below 6000 & VWAP
        (9, 50, 5999.0, 5999.5, 5997.5, 5998.0, 600),    # enters SHORT @ 5998.75
        (9, 55, 6030.0, 6032.0, 6029.0, 6031.0, 900),    # GAPS UP well above stop!
    ]
    rep_sg = run_futures_backtest(
        _make_futures_bars("2026-12-11", short_gap_rows),
        symbol="MES",
        strategy="orb",
        risk=FuturesRiskConfig(max_trades_per_day=1, max_daily_loss_usd=500.0, max_stop_usd=100.0),
    )
    assert rep_sg.full.trades == 1
    tr_sg = rep_sg.sample_trades[0]
    assert tr_sg["side"] == "SHORT"
    assert tr_sg["exit_reason"] == "HARD_STOP"
    assert tr_sg["exit_price"] == pytest.approx(6030.25)  # max(stop, 6030.0) + 0.25 slip
    assert tr_sg["exit_price"] > tr_sg["stop_price"] + 10.0


# ---------------------------------------------------------------------------
# Weld 3: SELL Spread Relief, Mapping Staleness/Skew, Fail-Closed Kill Switch & TCA
# ---------------------------------------------------------------------------


def _make_simple_etf_frames(days: int = 35) -> dict[str, list[DailyBar]]:
    cal = UsMarketCalendar()
    dates: list[date] = []
    cur = date(2025, 1, 2)
    while len(dates) < days:
        if cal.is_trading_day(cur):
            dates.append(cur)
        cur += timedelta(days=1)
    slopes = {"SPY": 0.25, "QQQ": 0.35, "TLT": -0.05, "GLD": 0.18}
    frames: dict[str, list[DailyBar]] = {}
    for sym, slope in slopes.items():
        frames[sym] = [
            DailyBar(d, 100.0 + i * slope - 0.2, 100.0 + i * slope + 0.8, 100.0 + i * slope - 0.8, 100.0 + i * slope, 1e6)
            for i, d in enumerate(dates)
        ]
    return frames


def test_etf_live_executor_defensive_sell_spread_relief_and_tca_recording(tmp_path: Path) -> None:
    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
    )
    frames = _make_simple_etf_frames(35)
    dates = [b.trade_date for b in frames["SPY"]]
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}
    eng = EtfSwingPortfolioEngine(cfg)
    for d in dates[:-1]:
        eng.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2000.0, cash_etf_price=100.0)
    last_d = dates[-1]
    last_bars = {s: by_sym_date[s][last_d] for s in frames}

    # Crisis spreads:
    # - TLT (SELL): 3.5% spread -> MUST PASS because risk-reducing SELL allows up to 5.0%
    # - SPY (BUY):  3.5% spread -> MUST FAIL because entry max_spread_pct is 1.5%
    # - QQQ (BUY):  tight 0.05% spread -> PASSES and records fill into TcaStore!
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    class _CrisisClient:
        def __init__(self) -> None:
            self.placed: list[dict[str, Any]] = []

        def get_positions(self) -> list[dict[str, Any]]:
            return [{"symbol": "TLT", "qty": 5}]

        def get_account_balances(self) -> dict[str, float]:
            return {"equity": 2000.0, "settled_cash": 1500.0}

        def get_open_orders(self) -> list[dict[str, Any]]:
            return []

        def get_quote(self, symbol: str) -> dict[str, Any]:
            quotes = {
                "TLT": {"bid": 96.25, "ask": 99.75, "quoteTime": now_ms},   # ~3.57% spread (SELL allowed <= 5%)
                "SPY": {"bid": 106.10, "ask": 109.90, "quoteTime": now_ms}, # ~3.52% spread (BUY blocked > 1.5%)
                "QQQ": {"bid": 111.50, "ask": 111.55, "quoteTime": now_ms}, # tight spread (BUY filled)
                "SGOV": {"bid": 100.00, "ask": 100.02, "quoteTime": now_ms},
            }
            return quotes[symbol]

        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.placed.append(payload)
            return {"order_id": f"LIVE-{len(self.placed)}", "status": "FILLED", "fill_price": payload["price"]}

        def cancel_order(self, order_id: str) -> Any:
            return {"canceled": order_id}

        def is_margin_approved(self) -> bool:
            return False

    grad = evaluate_etf_paper_graduation(starting_equity=2000.0, current_equity=2050.0, trading_days_completed=5)
    (tmp_path / "etf_paper_graduation.json").write_text(json.dumps(grad.model_dump()), encoding="utf-8")

    tca_store = TcaStore(tmp_path / "tca.db")
    live_exec = EtfSchwabLiveExecutor(
        client=_CrisisClient(),
        data_dir=tmp_path,
        bot_config=BotConfig(stage=TradingStage.LIVE, max_spread_pct=0.015),
        risk_reducing_exit_max_spread_pct=0.05,
        tca_store=tca_store,
    )
    _, rep = live_exec.execute_rebalance(
        last_d,
        last_bars,
        engine=eng,
        dry_run=False,
        env={"LIVE_TRADING_CONFIRMED": "true"},
    )
    by_sym = {o.symbol: o for o in rep.orders}
    assert by_sym["TLT"].side == "SELL" and by_sym["TLT"].status == "FILLED"
    assert by_sym["SPY"].side == "BUY" and by_sym["SPY"].status == "REJECTED_QUOTE_GUARD"
    assert "spread_too_wide" in by_sym["SPY"].reason
    assert by_sym["QQQ"].side == "BUY" and by_sym["QQQ"].status == "FILLED"

    # TCA store must have recorded both live fills (TLT SELL + QQQ BUY)
    tca_summary = tca_store.summarize(venue="SCHWAB_LIVE", asset_bucket="equities_etf")
    assert tca_summary.fill_count >= 2

    # Paper executor also records fills into TcaStore
    paper_dir = tmp_path / "paper_tca"
    paper_tca = TcaStore(paper_dir / "paper_tca.db")
    paper_exec = EtfPaperExecutor(paper_dir, starting_equity=2000.0, tca_store=paper_tca)
    try:
        eng_p = EtfSwingPortfolioEngine(cfg)
        for d in dates[:-1]:
            eng_p.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2000.0, cash_etf_price=100.0)
        paper_exec.step_day(last_d, last_bars, engine=eng_p, cash_etf_price=100.0)
        assert paper_tca.summarize(venue="PAPER_ETF", asset_bucket="equities_etf").fill_count >= 1
    finally:
        paper_exec.close()


def test_etf_live_quote_mapping_staleness_and_negative_clock_skew() -> None:
    now = datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc)

    # Fresh mapping quote (epoch ms) passes
    fresh_ms = int((now - timedelta(milliseconds=500)).timestamp() * 1000)
    b, a, err = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.05, "quoteTime": fresh_ms},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
    )
    assert err is None and b == 100.0 and a == 100.05

    # Stale mapping quote (> max_quote_age_ms) rejected
    stale_ms = int((now - timedelta(seconds=12)).timestamp() * 1000)
    _, _, err_stale = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.05, "quoteTime": stale_ms},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
    )
    assert err_stale is not None and "stale_quote" in err_stale

    # Negative clock skew (future timestamp by 5s -> age_ms = -5000 < -2000) rejected for BOTH Mapping and QuoteSnapshot
    future_ts = now + timedelta(seconds=5)
    _, _, err_skew_map = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.05, "ts_utc": future_ts.isoformat()},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
    )
    assert err_skew_map is not None and "future_clock_skew_quote" in err_skew_map

    q_future = QuoteSnapshot(
        symbol="SPY", venue="ARCA", bid=100.0, ask=100.05, bid_size=100, ask_size=100, ts_utc=future_ts
    )
    _, _, err_skew_qs = _validate_live_quote_nbbo(
        q_future, max_spread_pct=0.015, max_quote_age_ms=5000, now_utc=now
    )
    assert err_skew_qs is not None and "future_clock_skew_quote" in err_skew_qs

    # Corrupt timestamp field in Mapping fails closed
    _, _, err_bad_ts = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.05, "ts_utc": "not-a-timestamp"},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
    )
    assert err_bad_ts is not None and "invalid_quote_timestamp" in err_bad_ts


def test_fail_closed_kill_switch_across_etf_futures_and_wheel(tmp_path: Path) -> None:
    runners = [
        (etf_assert_not_killed, EtfExecutionHaltedError),
        (futures_assert_not_killed, FuturesPaperHaltedError),
        (wheel_assert_not_killed, WheelPaperHaltedError),
    ]
    bad_payloads = [
        "{corrupt json!!!",
        "[]",
        json.dumps({"tripped": True}),
        json.dumps({"active": True}),
    ]
    for idx, raw_content in enumerate(bad_payloads):
        d = tmp_path / f"ks_{idx}"
        d.mkdir()
        (d / "kill_switch.json").write_text(raw_content, encoding="utf-8")
        for check_fn, exc_cls in runners:
            with pytest.raises(exc_cls):
                check_fn(d)

    # Clean inactive kill switch passes all three
    ok_dir = tmp_path / "ks_ok"
    ok_dir.mkdir()
    (ok_dir / "kill_switch.json").write_text(json.dumps({"active": False, "tripped": False}), encoding="utf-8")
    for check_fn, _ in runners:
        check_fn(ok_dir)


# ---------------------------------------------------------------------------
# Weld 4: PDBC (1099-DIV), $15k Hysteresis, Ex-Dividend Parquet Drift & Pin Risk
# ---------------------------------------------------------------------------


def test_macro_universe_replaces_k1_dbc_with_1099_pdbc() -> None:
    assert "PDBC" in DEFAULT_MACRO_TREND_UNIVERSE
    assert "DBC" not in DEFAULT_MACRO_TREND_UNIVERSE


def test_etf_tiers_hysteresis_prevents_15k_churn_cliff() -> None:
    # Backward-compatible threshold helper
    assert is_small_account_tier(14_999.99) is True
    assert is_small_account_tier(15_000.00) is False

    # Currently in small-account tier: does NOT flip at $15,000..$16,499; graduates at $16,500
    assert resolve_tier_with_hysteresis(15_100.0, current_is_small=True) is True
    assert resolve_tier_with_hysteresis(16_499.99, current_is_small=True) is True
    assert resolve_tier_with_hysteresis(16_500.00, current_is_small=True) is False

    # Currently in primary tier: does NOT flip back down at $14,900..$13,500; steps down below $13,500
    assert resolve_tier_with_hysteresis(14_900.0, current_is_small=False) is False
    assert resolve_tier_with_hysteresis(13_500.00, current_is_small=False) is False
    assert resolve_tier_with_hysteresis(13_499.99, current_is_small=False) is True

    # Execution symbol & weight mapping respect hysteresis when current_is_small is supplied
    twins = {"SPYM": 80.0, "SCHG": 31.0}
    assert resolve_execution_symbol("SPY", 15_500.0, available_prices=twins, current_is_small=True) == "SPYM"
    assert resolve_execution_symbol("SPY", 14_500.0, available_prices=twins, current_is_small=False) == "SPY"
    assert map_target_weights_to_execution_tier({"SPY": 0.5, "QQQ": 0.5}, 15_500.0, available_prices=twins, current_is_small=True) == {
        "SCHG": 0.5,
        "SPYM": 0.5,
    }


def test_etf_daily_ex_dividend_drift_triggers_full_history_redownload_and_disables_redirects(tmp_path: Path) -> None:
    # Seed 10 cached daily bars with pre-dividend adjusted closes (100..109)
    cal = UsMarketCalendar()
    days: list[date] = []
    cur = date(2026, 11, 2)
    while len(days) < 11:
        if cal.is_trading_day(cur):
            days.append(cur)
        cur += timedelta(days=1)

    old_bars = [
        DailyBar(days[i], 100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i, 1_000_000.0)
        for i in range(10)
    ]
    etf_dir = tmp_path / "etf_div"
    etf_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": [b.trade_date for b in old_bars],
            "open": [b.open for b in old_bars],
            "high": [b.high for b in old_bars],
            "low": [b.low for b in old_bars],
            "close": [b.close for b in old_bars],
            "volume": [b.volume for b in old_bars],
        }
    ).to_parquet(etf_dir / "SPY_2026.parquet", index=False)

    # On day 11, ETF goes ex-dividend by 2% -> all historical adjusted closes drop by factor 0.98!
    adj_all = [
        DailyBar(days[i], (100.0 + i) * 0.98, (101.0 + i) * 0.98, (99.0 + i) * 0.98, (100.0 + i) * 0.98, 1_000_000.0)
        for i in range(11)
    ]
    fetch_calls: list[tuple[date, date]] = []

    def _mock_yahoo(_sym: str, start: date, end: date) -> list[DailyBar]:
        fetch_calls.append((start, end))
        return [b for b in adj_all if start <= b.trade_date <= end]

    loader = EtfDailyDataLoader(etf_dir, yahoo_fetcher=_mock_yahoo)
    now_after_close = datetime(days[-1].year, days[-1].month, days[-1].day, 17, 0, tzinfo=ET_TZ)
    refreshed = loader.load_symbol("SPY", refresh=True, source="yahoo", as_of=days[-1], now_et=now_after_close)

    # Call 1: 5-day overlap window (days[5]..days[10]); Call 2: full-history re-download (<= days[0]..days[10])
    assert len(fetch_calls) == 2
    assert fetch_calls[0][0] == days[5]
    assert fetch_calls[1][0] <= days[0]
    assert len(refreshed) == 11
    # Earliest historical bar MUST be updated to adjusted 0.98 * 100 = 98.0 (zero SMA200/ret60 drift!)
    assert refreshed[0].close == pytest.approx(98.0)
    reloaded = loader.load_symbol("SPY", refresh=False, source="cache")
    assert reloaded[0].close == pytest.approx(98.0)

    # Ensure follow_redirects=True was removed from etf_daily.py HTTP fetchers
    src_text = inspect.getsource(etf_daily)
    assert "follow_redirects=True" not in src_text


def test_wheel_paper_runner_pin_risk_close_and_roll_guard(tmp_path: Path) -> None:
    bars: list[DailyBar] = []
    vix_high: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    vix_low: dict[date, float] = {}
    px = 45.0
    cur = date(2026, 2, 1)
    while len(bars) < 220:
        if cur.weekday() < 5:
            px *= 1.0008
            bars.append(DailyBar(cur, px * 0.999, px * 1.003, px * 0.997, px, 1e6))
            vix_high[cur] = 28.0  # backwardation (> vix3m=22) blocks roll re-entry
            vix_low[cur] = 16.5   # contango (< vix3m=22) allows roll re-entry
            vix3m[cur] = 22.0
        cur += timedelta(days=1)

    latest_px = bars[-1].close
    prev_day_iso = bars[-2].trade_date.isoformat()

    # Case A: Pin-risk close WITHOUT roll (VIX backwardation blocks new short put)
    dir_close = tmp_path / "pin_close"
    dir_close.mkdir()
    seed_state = {
        "symbol": "XLF",
        "starting_equity_usd": 5500.0,
        "cash_usd": 5600.0,
        "shares": 0,
        "open_option": {
            "option_type": "put",
            "strike": round(latest_px),  # ATM strike -> high mark (won't hit 40% early profit take)
            "contracts": 1,
            "entry_date": prev_day_iso,
            "dte_remaining": 6,          # decrements to 5 -> hits close_dte_days=5 pin-risk guard!
            "entry_credit_per_share": 0.90,
        },
        "last_trade_date": prev_day_iso,
        "trading_days_completed": 10,
        "completed_cycles": 0,
        "total_premium_collected_usd": 90.0,
        "total_commissions_usd": 0.65,
        "equity_curve": [],
    }
    (dir_close / "wheel_paper_state.json").write_text(json.dumps(seed_state), encoding="utf-8")
    res_close = run_wheel_paper_step(
        data_dir=dir_close,
        symbol="XLF",
        refresh=False,
        bars=bars,
        vix_map=vix_high,
        vix3m_map=vix3m,
        close_dte_days=5,
    )
    assert res_close.action == "PIN_RISK_CLOSE"
    assert res_close.open_option is None
    assert any(ev["event"] == "PIN_RISK_CLOSE" for ev in res_close.events)

    # Case B: Pin-risk close + automatic roll when gates allow re-entry
    dir_roll = tmp_path / "pin_roll"
    dir_roll.mkdir()
    (dir_roll / "wheel_paper_state.json").write_text(json.dumps(seed_state), encoding="utf-8")
    res_roll = run_wheel_paper_step(
        data_dir=dir_roll,
        symbol="XLF",
        refresh=False,
        bars=bars,
        vix_map=vix_low,
        vix3m_map=vix3m,
        close_dte_days=5,
    )
    assert res_roll.action == "PIN_RISK_ROLL"
    assert res_roll.open_option is not None
    assert res_roll.open_option["dte_remaining"] == 22
    ev_names = [ev["event"] for ev in res_roll.events]
    assert "PIN_RISK_CLOSE" in ev_names and "SELL_CASH_SECURED_PUT" in ev_names


# ---------------------------------------------------------------------------
# Weld 5: Institutional Charter Compliance Amendments
# ---------------------------------------------------------------------------


def test_institutional_charter_includes_sham_ria_and_tts_trade_count_warnings() -> None:
    charter_path = Path(__file__).resolve().parent.parent / "docs" / "INSTITUTIONAL_CHARTER.md"
    text = charter_path.read_text(encoding="utf-8")
    assert 'No "Sham RIA" Warning' in text
    assert "0-client" in text
    assert "501(a)(10)" in text
    assert "TTS / IRC §475(f) Trade-Count Gate" in text
    assert "Swing-only ETF" in text or "swing-only" in text.lower()


# ---------------------------------------------------------------------------
# Round 2 Seal-The-Gaps Verification
# ---------------------------------------------------------------------------


def test_round2_yahoo_fetcher_uses_period1_period2_and_macro_wheel_atomic_et_parquet(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import httpx
    from schwab_bot.options.macro_wheel import load_or_fetch_macro_daily_bars

    captured: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._payload

    # Timestamp 2026-12-16 00:30:00 UTC == 2026-12-15 19:30:00 ET -> must resolve to ET date 2026-12-15
    ts_utc_late = int(datetime(2026, 12, 16, 0, 30, tzinfo=timezone.utc).timestamp())
    ts_2007 = int(datetime(2007, 1, 3, 14, 30, tzinfo=timezone.utc).timestamp())
    fake_payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [ts_2007, ts_utc_late],
                    "indicators": {
                        "quote": [
                            {
                                "open": [140.0, 500.0],
                                "high": [142.0, 505.0],
                                "low": [139.0, 498.0],
                                "close": [141.0, 502.0],
                                "volume": [1_000_000, 2_000_000],
                            }
                        ],
                        "adjclose": [{"adjclose": [100.0, 502.0]}],
                    },
                }
            ]
        }
    }

    def _fake_get(url: str, **kwargs: Any) -> _FakeResp:
        captured.append({"url": url, **kwargs})
        return _FakeResp(fake_payload)

    monkeypatch.setattr(httpx, "get", _fake_get)

    bars = etf_daily._fetch_yahoo_daily_bars("SPY", date(2007, 1, 2), date(2026, 12, 16))
    assert len(captured) == 1
    params = captured[0]["params"]
    assert "period1" in params and "period2" in params and "range" not in params
    assert params["period1"] <= int(datetime(2007, 1, 2, tzinfo=timezone.utc).timestamp())
    assert captured[0]["follow_redirects"] is False
    assert [b.trade_date for b in bars] == [date(2007, 1, 3), date(2026, 12, 15)]

    # macro_wheel.load_or_fetch_macro_daily_bars writes atomic Parquet with ET dates readable by EtfDailyDataLoader
    macro_dir = tmp_path / "macro_cache"
    m_bars = load_or_fetch_macro_daily_bars("PDBC", cache_dir=macro_dir, refresh=True)
    assert [b.trade_date for b in m_bars] == [date(2007, 1, 3), date(2026, 12, 15)]
    assert (macro_dir / "PDBC_2007_2026.parquet").exists()
    assert not (macro_dir / "PDBC_2007_2026.parquet.tmp").exists()
    reloaded = EtfDailyDataLoader(macro_dir).load_symbol("PDBC", refresh=False, source="cache")
    assert [b.trade_date for b in reloaded] == [date(2007, 1, 3), date(2026, 12, 15)]


def test_round2_futures_skips_nyse_holidays_and_scales_half_day_min_rth_bars(tmp_path: Path) -> None:
    from schwab_bot.futures.engine import _group_rth_days
    from schwab_bot.futures.paper_runner import _rth_bars_by_date, run_futures_paper_step

    cfg = FuturesRiskConfig()
    # MLK Day 2026-01-19 (US holiday where CME Globex has a 13:00 ET early halt) MUST be skipped!
    holiday_bars = _make_futures_bars(
        "2026-01-19",
        [(9, 30 + i * 5, 6000.0, 6002.0, 5999.0, 6001.0, 500) for i in range(6)],
    )
    assert _group_rth_days(holiday_bars, cfg) == {}
    assert _rth_bars_by_date(holiday_bars, cfg) == {}

    # Black Friday 2026-11-27 (early-close half-day) with 22 5m bars (< min_rth_bars=35, >= scaled 17)
    # MUST NOT be silently dropped by run_futures_paper_step!
    bf_bars: list[FuturesBar] = []
    px = 6000.0
    t0 = datetime(2026, 11, 27, 9, 30, tzinfo=ET_TZ)
    for step in range(22):
        dt_et = t0 + timedelta(minutes=5 * step)
        bf_bars.append(
            FuturesBar(
                ts_utc=dt_et.astimezone(timezone.utc),
                open=px,
                high=px + 1.0,
                low=px - 0.5,
                close=px + 0.5,
                volume=1000.0,
            )
        )
        px += 0.5

    res = run_futures_paper_step(
        data_dir=tmp_path,
        symbols=("MES",),
        strategies=("orb",),
        refresh=False,
        min_rth_bars=35,
        bars_by_symbol={"MES": holiday_bars + bf_bars},
    )
    assert res.trade_date == "2026-11-27"
    assert res.trading_days_completed == 1


def test_round2_etf_executor_tca_failure_nonfatal_and_missing_timestamp_fail_closed(tmp_path: Path) -> None:
    now = datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc)

    # 1. Explicit None timestamp keys OR require_timestamp=True MUST fail closed with missing_quote_timestamp
    _, _, err_qtil = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.02, "quoteTimeInLong": None},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
    )
    assert err_qtil == "missing_quote_timestamp"

    _, _, err_ts = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.02, "ts_utc": None},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
    )
    assert err_ts == "missing_quote_timestamp"

    _, _, err_req = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.02},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
        require_timestamp=True,
    )
    assert err_req == "missing_quote_timestamp"

    # Minimal mock dict without timestamp keys keeps passing when require_timestamp=False
    b_ok, a_ok, err_ok = _validate_live_quote_nbbo(
        {"bid": 100.0, "ask": 100.02},
        max_spread_pct=0.015,
        max_quote_age_ms=5000,
        now_utc=now,
        require_timestamp=False,
    )
    assert err_ok is None and b_ok == 100.0 and a_ok == 100.02

    # 2. A failing TcaStore MUST NOT abort live/paper rebalance or skip etf_rebalance_log.jsonl!
    class _BrokenTcaStore:
        def record_fill(self, record: Any) -> None:
            raise RuntimeError("SQLite disk full")

    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
    )
    frames = _make_simple_etf_frames(35)
    dates = [b.trade_date for b in frames["SPY"]]
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}
    eng = EtfSwingPortfolioEngine(cfg)
    for d in dates[:-1]:
        eng.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2000.0, cash_etf_price=100.0)

    paper_exec = EtfPaperExecutor(
        tmp_path / "broken_tca_paper",
        starting_equity=2000.0,
        tca_store=_BrokenTcaStore(),  # type: ignore[arg-type]
    )
    try:
        _, rep = paper_exec.step_day(
            dates[-1],
            {s: by_sym_date[s][dates[-1]] for s in frames},
            engine=eng,
            cash_etf_price=100.0,
        )
        assert len(rep.orders) >= 1
        assert (tmp_path / "broken_tca_paper" / "etf_rebalance_log.jsonl").exists()
    finally:
        paper_exec.close()


def test_round2_wheel_itm_covered_call_pin_risk_buywrite_unwind_never_negative_cash(tmp_path: Path) -> None:
    bars: list[DailyBar] = []
    vix: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    px = 45.0
    cur = date(2026, 2, 1)
    while len(bars) < 220:
        if cur.weekday() < 5:
            px *= 1.0008
            bars.append(DailyBar(cur, px * 0.999, px * 1.003, px * 0.997, px, 1e6))
            vix[cur] = 17.0
            vix3m[cur] = 20.0
        cur += timedelta(days=1)

    prev_day_iso = bars[-2].trade_date.isoformat()
    # Deep ITM covered call ($45C while spot is ~$53.60 -> buyback cost ~$860 > $200 cash!)
    seed_state = {
        "symbol": "XLF",
        "starting_equity_usd": 5500.0,
        "cash_usd": 200.0,
        "shares": 100,
        "open_option": {
            "option_type": "call",
            "strike": 45.0,
            "contracts": 1,
            "entry_date": prev_day_iso,
            "dte_remaining": 6,  # decrements to 5 -> triggers close_dte_days=5 pin-risk guard
            "entry_credit_per_share": 1.10,
        },
        "last_trade_date": prev_day_iso,
        "trading_days_completed": 15,
        "completed_cycles": 1,
        "total_premium_collected_usd": 110.0,
        "total_commissions_usd": 0.65,
        "equity_curve": [],
    }
    (tmp_path / "wheel_paper_state.json").write_text(json.dumps(seed_state), encoding="utf-8")
    res = run_wheel_paper_step(
        data_dir=tmp_path,
        symbol="XLF",
        refresh=False,
        bars=bars,
        vix_map=vix,
        vix3m_map=vix3m,
        close_dte_days=5,
    )
    assert res.action == "PIN_RISK_BUYWRITE_UNWIND"
    assert res.shares_held == 0
    assert res.open_option is None
    assert res.cash_after_usd >= 0.0
    assert res.cash_after_usd > 4000.0  # Received spot share proceeds minus call buyback; zero margin debt!
    assert any(ev["event"] == "PIN_RISK_BUYWRITE_UNWIND" for ev in res.events)


def test_round2_extended_hours_half_day_1655_et_cutoff_risk_guard_and_strategy_core(tmp_path: Path) -> None:
    from schwab_bot.session import SessionMode

    cfg_ext = BotConfig(
        session_mode=SessionMode.EXTENDED_HOURS,
        entry_start_et="04:00",
        entry_end_et="19:55",
        flatten_et="19:55",
        order_session="SEAMLESS",
    )
    with SettledCashLedger(tmp_path / "ext_half.db", initial_settled_cash=2000.0) as ledger:
        guard = RiskGuard(cfg_ext, ledger, start_of_day_equity=2000.0)

        def _ext_intent(dt_et: datetime, oid: str) -> OrderIntent:
            ts = dt_et.astimezone(timezone.utc)
            return OrderIntent(
                order_id=oid,
                symbol="XYZ",
                strategy="vwap",
                side="BUY",
                shares=20,
                limit_price=6.50,
                target_move_per_share=0.25,
                quote=QuoteSnapshot(
                    symbol="XYZ",
                    venue="NASDAQ",
                    bid=6.49,
                    ask=6.50,
                    bid_size=500,
                    ask_size=500,
                    ts_utc=ts,
                ),
                now_utc=ts,
            )

        # Black Friday 2026-11-27 in EXTENDED_HOURS: 16:54 allowed, 16:55 & 18:00 blocked!
        ok_1654 = guard.evaluate_entry(_ext_intent(datetime(2026, 11, 27, 16, 54, tzinfo=ET_TZ), "e1"), 2000.0, 0.0, 0.0)
        blk_1655 = guard.evaluate_entry(_ext_intent(datetime(2026, 11, 27, 16, 55, tzinfo=ET_TZ), "e2"), 2000.0, 0.0, 0.0)
        blk_1800 = guard.evaluate_entry(_ext_intent(datetime(2026, 11, 27, 18, 0, tzinfo=ET_TZ), "e3"), 2000.0, 0.0, 0.0)
        assert ok_1654.allowed is True
        assert blk_1655.allowed is False and "16:55" in blk_1655.reason
        assert blk_1800.allowed is False

        # Normal day 2026-11-25 in EXTENDED_HOURS: 18:00 ET is still allowed!
        ok_norm = guard.evaluate_entry(_ext_intent(datetime(2026, 11, 25, 18, 0, tzinfo=ET_TZ), "e4"), 2000.0, 0.0, 0.0)
        assert ok_norm.allowed is True

        # StrategyCore in EXTENDED_HOURS flattens at 16:55 ET on Black Friday (quote tick) & blocks entries
        class _ExtPort:
            def __init__(self) -> None:
                self.seq = 0
                self.pos = 100
                self.submitted: list[dict[str, Any]] = []

            def next_order_id(self, side: str) -> str:
                self.seq += 1
                return f"EXT-{side}-{self.seq}"

            def min_price_increment_ticks(self, symbol: str) -> int | None:
                return None

            def submit_limit_order(
                self,
                order_id: str,
                side: str,
                shares: int,
                limit_price_ticks: int,
                reduce_only: bool,
                intent_meta: dict[str, Any],
            ) -> OrderSubmissionAck:
                self.submitted.append({"order_id": order_id, "side": side, "shares": shares, "reduce_only": reduce_only})
                return OrderSubmissionAck(order_id=order_id, accepted=True, exec_limit_price_ticks=limit_price_ticks)

            def cancel_order(self, order_id: str) -> None:
                pass

            def get_open_position_qty(self, symbol: str, strategy: str) -> int:
                return self.pos

            def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
                return []

            def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
                return AccountMetrics(current_equity=2000.0, open_long_market_value=600.0, open_buy_reserves=0.0)

        class _NoopSignal:
            def on_bar(self, bar: BarEvent) -> BarSignal:
                return BarSignal(False, False, "hold", 0.0, 0.02, {})

            def evaluate_quote_entry(self, quote: Any, min_increment_ticks: int | None = None) -> None:
                return None

        port = _ExtPort()
        core = StrategyCore(
            symbol="XYZ",
            venue="NASDAQ",
            strategy_name="vwap",
            display_name="VWAP",
            params={"stop_pct": 0.02},
            bot_config=cfg_ext,
            signal_engine=_NoopSignal(),
            execution_port=port,
            risk_guard=guard,
        )
        t_1654 = datetime(2026, 11, 27, 16, 54, tzinfo=ET_TZ).astimezone(timezone.utc)
        t_1655 = datetime(2026, 11, 27, 16, 55, tzinfo=ET_TZ).astimezone(timezone.utc)
        assert core._is_entry_window(t_1654) is True
        assert core._is_entry_window(t_1655) is False
        core.on_quote_tick(
            QuoteSnapshot(
                symbol="XYZ",
                venue="NASDAQ",
                bid=6.05,
                ask=6.06,
                bid_size=200,
                ask_size=200,
                ts_utc=t_1655,
            )
        )
        assert len(port.submitted) == 1
        assert port.submitted[0]["side"] == "SELL"
        assert port.submitted[0]["reduce_only"] is True

