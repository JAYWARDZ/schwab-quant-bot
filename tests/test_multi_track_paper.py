"""Unit tests for Track B (Kalshi cumulative ledger), Track C (CME Micro Futures paper), and Method #4 Wheel paper."""

from __future__ import annotations

import importlib.util
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.futures import (
    FuturesBar,
    FuturesPaperHaltedError,
    run_futures_paper_step,
)
from schwab_bot.kalshi import (
    KalshiPaperHaltedError,
    KalshiTrainingCatalog,
    TrainingSessionSummary,
    assert_kalshi_not_killed,
    sync_kalshi_paper_portfolio,
)
from schwab_bot.options import (
    WheelPaperHaltedError,
    run_wheel_paper_step,
)


def _synthetic_rth_day(trade_day: date, base_px: float = 6000.0) -> list[FuturesBar]:
    et = ZoneInfo("America/New_York")
    bars: list[FuturesBar] = []
    px = base_px
    for step in range(78):  # 09:30 to 15:55 in 5m bars
        dt_et = datetime(trade_day.year, trade_day.month, trade_day.day, 9, 30, tzinfo=et) + timedelta(minutes=5 * step)
        # Create an opening range then clean trend breakout
        if step < 3:
            delta = 0.5 if step % 2 == 0 else -0.25
        elif step < 25:
            delta = 1.25
        else:
            delta = 0.25
        o = px
        c = px + delta
        h = max(o, c) + 0.75
        l = min(o, c) - 0.50
        bars.append(
            FuturesBar(
                ts_utc=dt_et.astimezone(timezone.utc),
                open=o,
                high=h,
                low=l,
                close=c,
                volume=1200.0,
            )
        )
        px = c
    return bars


def test_track_c_futures_paper_runner_idempotent_force_and_kill_switch(tmp_path: Path) -> None:
    d1 = date(2026, 12, 15)
    d2 = date(2026, 12, 16)
    bars_d1 = {"MES": _synthetic_rth_day(d1, 6000.0), "MNQ": _synthetic_rth_day(d1, 21000.0)}

    res1 = run_futures_paper_step(data_dir=tmp_path, refresh=False, bars_by_symbol=bars_d1)
    assert res1.skipped_duplicate is False
    assert res1.trade_date == "2026-12-15"
    assert res1.trading_days_completed == 1
    assert res1.total_models == 6

    # Duplicate run without --force skips cleanly
    dup = run_futures_paper_step(data_dir=tmp_path, refresh=False, bars_by_symbol=bars_d1)
    assert dup.skipped_duplicate is True
    assert dup.trading_days_completed == 1

    # Forced same-day rerun does NOT double-count trades, equity, or curve length
    forced = run_futures_paper_step(data_dir=tmp_path, refresh=False, force=True, bars_by_symbol=bars_d1)
    assert forced.skipped_duplicate is False
    assert forced.trading_days_completed == 1
    assert forced.cumulative_net_pnl_usd == pytest.approx(res1.cumulative_net_pnl_usd)
    state_after_force = json.loads((tmp_path / "futures_paper_state.json").read_text(encoding="utf-8"))
    for mv in state_after_force["models"].values():
        assert len(mv["equity_curve"]) == 1

    # Advance to Day 2
    bars_d2 = {
        "MES": bars_d1["MES"] + _synthetic_rth_day(d2, 6030.0),
        "MNQ": bars_d1["MNQ"] + _synthetic_rth_day(d2, 21100.0),
    }
    res2 = run_futures_paper_step(data_dir=tmp_path, refresh=False, bars_by_symbol=bars_d2)
    assert res2.trade_date == "2026-12-16"
    assert res2.trading_days_completed == 2

    # Kill switch blocks Track C paper execution
    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    with pytest.raises(FuturesPaperHaltedError, match="kill switch is ACTIVE"):
        run_futures_paper_step(data_dir=tmp_path, refresh=False, force=True, bars_by_symbol=bars_d2)


def test_track_b_kalshi_cumulative_paper_ledger_and_kill_switch(tmp_path: Path) -> None:
    cat = KalshiTrainingCatalog(tmp_path / "training_catalog.db")
    cat.record_session(
        TrainingSessionSummary(
            session_id="2026-12-15_open_143000Z",
            trade_date="2026-12-15",
            session_window="open",
            strategy="kalshi_fv_shadow",
            started_at_utc="2026-12-15T14:30:00Z",
            finished_at_utc="2026-12-15T14:45:00Z",
            tickers=["KXINXU-TEST"],
            spot_symbols=["ES=F"],
            book_snapshots=900,
            spot_ticks=1800,
            public_trades=20,
            fills_count=2,
            volume_contracts=4,
            net_pnl_0c_usd=0.12,
            net_pnl_parabolic_usd=0.08,
            avg_markout_5s_cents=1.0,
            avg_markout_15s_cents=1.5,
            avg_markout_30s_cents=2.0,
            file_path="data/training/kalshi/2026-12-15/open.jsonl.gz",
            file_size_bytes=50000,
        )
    )
    cat.record_session(
        TrainingSessionSummary(
            session_id="2026-12-16_close_204500Z",
            trade_date="2026-12-16",
            session_window="close",
            strategy="kalshi_fv_shadow",
            started_at_utc="2026-12-16T20:45:00Z",
            finished_at_utc="2026-12-16T21:00:00Z",
            tickers=["KXINXU-TEST2"],
            spot_symbols=["ES=F"],
            book_snapshots=900,
            spot_ticks=1800,
            public_trades=30,
            fills_count=2,
            volume_contracts=4,
            net_pnl_0c_usd=-0.04,
            net_pnl_parabolic_usd=-0.06,
            avg_markout_5s_cents=-0.5,
            avg_markout_15s_cents=-0.5,
            avg_markout_30s_cents=0.0,
            file_path="data/training/kalshi/2026-12-16/close.jsonl.gz",
            file_size_bytes=60000,
        )
    )

    state = sync_kalshi_paper_portfolio(tmp_path, starting_equity_usd=2000.0)
    assert state["total_sessions"] == 2
    assert state["trading_days_completed"] == 2
    assert state["total_fills"] == 4
    assert state["cumulative_net_pnl_0c_usd"] == pytest.approx(0.08)
    assert state["cumulative_net_pnl_parabolic_usd"] == pytest.approx(0.02)
    assert state["current_equity_parabolic_usd"] == pytest.approx(2000.02)
    assert state["avg_markout_5s_cents"] == pytest.approx(0.25)
    assert set(state["by_window"]) == {"open", "close"}
    assert (tmp_path / "kalshi_paper_portfolio_state.json").exists()

    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    with pytest.raises(KalshiPaperHaltedError, match="kill switch is ACTIVE"):
        assert_kalshi_not_killed(tmp_path)


def test_method4_wheel_paper_runner_opens_cash_secured_put_and_respects_kill_switch(tmp_path: Path) -> None:
    d0 = date(2026, 2, 1)
    bars: list[DailyBar] = []
    vix: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    px = 45.0
    cur = d0
    while len(bars) < 220:
        if cur.weekday() < 5:
            px *= 1.0008  # steady uptrend -> spot > SMA200 (~$53.60)
            bars.append(DailyBar(trade_date=cur, open=px * 0.999, high=px * 1.003, low=px * 0.997, close=px, volume=1e6))
            vix[cur] = 17.5
            vix3m[cur] = 20.0  # contango
        cur += timedelta(days=1)

    res1 = run_wheel_paper_step(
        data_dir=tmp_path,
        symbol="XLF",
        starting_equity_usd=5500.0,
        refresh=False,
        bars=bars,
        vix_map=vix,
        vix3m_map=vix3m,
    )
    assert res1.skipped_duplicate is False
    assert res1.action == "SELL_CASH_SECURED_PUT"
    assert res1.open_option is not None
    assert res1.open_option["option_type"] == "put"
    assert res1.cash_after_usd > 5500.0  # Collected option premium

    # Duplicate run skips cleanly
    dup = run_wheel_paper_step(
        data_dir=tmp_path,
        symbol="XLF",
        starting_equity_usd=5500.0,
        refresh=False,
        bars=bars,
        vix_map=vix,
        vix3m_map=vix3m,
    )
    assert dup.skipped_duplicate is True

    # Kill switch blocks Wheel paper step
    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    with pytest.raises(WheelPaperHaltedError, match="kill switch is ACTIVE"):
        run_wheel_paper_step(
            data_dir=tmp_path,
            symbol="XLF",
            starting_equity_usd=5500.0,
            refresh=False,
            force=True,
            bars=bars,
            vix_map=vix,
            vix3m_map=vix3m,
        )


def test_futures_daily_cron_script_routing_and_cli_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_futures_paper_daily.py"
    spec = importlib.util.spec_from_file_location("run_futures_paper_daily_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Regular weekday (2026-12-16) runs on 'regular', skips on 'early'
    et = ZoneInfo("America/New_York")
    ok_reg, _ = mod.should_run_now(datetime(2026, 12, 16, 16, 5, tzinfo=et), slot="regular")
    ok_early, _ = mod.should_run_now(datetime(2026, 12, 16, 13, 5, tzinfo=et), slot="early")
    assert ok_reg is True
    assert ok_early is False

    # Dispatches futures-paper + kalshi-paper-sync
    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "bot_main", lambda argv: calls.append(list(argv)) or 0)
    monkeypatch.setattr(mod, "should_run_now", lambda now_et, slot, force=False: (True, "test"))
    monkeypatch.setenv("SCHWAB_BOT_DISABLE_DOTENV", "1")
    rc = mod.main(["--slot", "regular", "--data-dir", str(tmp_path)])
    assert rc == 0
    assert [c[0] for c in calls] == ["futures-paper", "kalshi-paper-sync", "ops-health"]
