from __future__ import annotations

import json
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from schwab_bot.adapters.paper_adapter import evaluate_paper_graduation
from schwab_bot.adapters.schwab_adapter import SchwabTokenStatus
from schwab_bot.cli import build_parser, main
from schwab_bot.config import AccountMode
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.data.watchlist import WatchlistStore
from schwab_bot.explainability.models import (
    CostCheckSnapshot,
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
    format_plain_english_narrative,
)
from schwab_bot.lab.weekly_metrics import WeeklyScorecard, WeeklyWindowResult
from schwab_bot.ui.viewmodels import (
    build_graduation_checklist,
    build_strategy_chart_figure,
    build_weekly_return_figure,
)


def _sample_cost_check(passed: bool = True) -> CostCheckSnapshot:
    return CostCheckSnapshot(
        bid=6.79,
        ask=6.80,
        spread_dollars=0.01,
        spread_pct=0.0015,
        venue_commission=0.0,
        round_trip_cost=0.30,
        expected_gross_profit=4.50 if passed else 0.20,
        reward_to_cost_ratio=15.0 if passed else 0.67,
        passed=passed,
    )


def test_viewmodels_build_annotated_candlestick_weekly_bars_and_checklist(tmp_path: Path):
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture("XYZ", "NASDAQ", weeks=2, seed=3)
    ev = TradeExplanation(
        ts_utc=df["ts_utc"].iloc[10].to_pydatetime(),
        symbol="XYZ",
        venue="NASDAQ",
        strategy="vwap_pullback",
        params_hash="h1",
        event_type=DecisionEventType.ENTRY_FILLED,
        shares=30,
        limit_price=6.80,
        reason_summary="VWAP bounce with 2.1x RVOL",
        cost_check=_sample_cost_check(True),
        mode=AccountMode.OPTION_A_CASH_T1,
        settled_cash=1796.0,
        slot_label="1/10",
        weekly_net_pnl=0.0,
    )
    ev.narrative = format_plain_english_narrative(ev)
    fig = build_strategy_chart_figure(df.iloc[:40], [ev])
    assert any(ev.narrative in str(t.hovertext) for t in fig.data if getattr(t, "hovertext", None) is not None)

    card = WeeklyScorecard(
        weeks=[
            WeeklyWindowResult(
                week_start=df["ts_utc"].iloc[0].date(),
                week_end=df["ts_utc"].iloc[-1].date(),
                trades=5,
                gross_pnl=40.0,
                spread_cost=4.0,
                commission_cost=0.0,
                net_pnl=36.0,
                net_return_pct=1.8,
                max_intraday_drawdown_pct=0.4,
                net_positive=True,
            )
        ],
        total_net_pnl=36.0,
        weekly_win_rate=1.0,
        worst_week_return_pct=1.8,
        gross_pnl=40.0,
        total_spread_cost=4.0,
        total_commission_cost=0.0,
    )
    wfig = build_weekly_return_figure(card)
    assert len(wfig.data) >= 1
    checklist = build_graduation_checklist(True, evaluate_paper_graduation(card, 5, 0), None)
    assert len(checklist) >= 3 and checklist[0]["passed"] is True


def test_viewmodels_cover_all_marker_categories_loss_weeks_and_token_warnings(tmp_path: Path):
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture("XYZ", "NASDAQ", weeks=2, seed=5)
    t0 = df["ts_utc"].iloc[5].to_pydatetime()
    events = [
        TradeExplanation(
            ts_utc=t0,
            symbol="XYZ",
            venue="NASDAQ",
            strategy="vwap_pullback",
            params_hash="h1",
            event_type=DecisionEventType.ENTRY_FILLED,
            shares=25,
            limit_price=6.75,
            reason_summary="Entry trigger",
            cost_check=_sample_cost_check(True),
            mode=AccountMode.OPTION_A_CASH_T1,
            settled_cash=1800.0,
            slot_label="1/10",
            weekly_net_pnl=0.0,
        ),
        TradeExplanation(
            ts_utc=t0 + timedelta(minutes=5),
            symbol="XYZ",
            venue="NASDAQ",
            strategy="vwap_pullback",
            params_hash="h1",
            event_type=DecisionEventType.EXIT_PROFIT,
            shares=25,
            limit_price=6.95,
            reason_summary="Target hit",
            cost_check=_sample_cost_check(True),
            mode=AccountMode.OPTION_A_CASH_T1,
            settled_cash=1975.0,
            slot_label="1/10",
            weekly_net_pnl=5.0,
        ),
        TradeExplanation(
            ts_utc=t0 + timedelta(minutes=10),
            symbol="XYZ",
            venue="NASDAQ",
            strategy="vwap_pullback",
            params_hash="h1",
            event_type=DecisionEventType.EXIT_STOP,
            shares=25,
            limit_price=6.60,
            reason_summary="Stop triggered",
            cost_check=_sample_cost_check(True),
            mode=AccountMode.OPTION_A_CASH_T1,
            settled_cash=1970.0,
            slot_label="1/10",
            weekly_net_pnl=-2.0,
        ),
        TradeExplanation(
            ts_utc=t0 + timedelta(minutes=15),
            symbol="XYZ",
            venue="OTC",
            strategy="vwap_pullback",
            params_hash="h1",
            event_type=DecisionEventType.SKIPPED_COST_GATE,
            shares=25,
            limit_price=6.70,
            reason_summary="OTC fee too wide",
            cost_check=_sample_cost_check(False),
            mode=AccountMode.OPTION_A_CASH_T1,
            settled_cash=1970.0,
            slot_label="1/10",
            weekly_net_pnl=-2.0,
        ),
    ]
    fig = build_strategy_chart_figure(df.iloc[:30], events)
    trace_names = {t.name for t in fig.data}
    assert {"Price", "Buy", "Sell (Profit)", "Stop / EOD", "Skipped"}.issubset(trace_names)
    for ev in events:
        expected_text = format_plain_english_narrative(ev)
        assert any(
            expected_text in str(t.hovertext)
            for t in fig.data
            if getattr(t, "hovertext", None) is not None
        )

    # Empty inputs must render cleanly without errors
    empty_fig = build_strategy_chart_figure(df.iloc[0:0], [])
    assert len(empty_fig.data) >= 1

    mixed_card = WeeklyScorecard(
        weeks=[
            WeeklyWindowResult(
                week_start=df["ts_utc"].iloc[0].date(),
                week_end=df["ts_utc"].iloc[0].date() + timedelta(days=4),
                trades=3,
                gross_pnl=30.0,
                spread_cost=3.0,
                commission_cost=0.0,
                net_pnl=27.0,
                net_return_pct=1.35,
                max_intraday_drawdown_pct=0.2,
                net_positive=True,
            ),
            WeeklyWindowResult(
                week_start=df["ts_utc"].iloc[0].date() + timedelta(days=7),
                week_end=df["ts_utc"].iloc[0].date() + timedelta(days=11),
                trades=2,
                gross_pnl=-5.0,
                spread_cost=2.0,
                commission_cost=13.90,
                net_pnl=-20.90,
                net_return_pct=-1.03,
                max_intraday_drawdown_pct=1.2,
                net_positive=False,
            ),
        ],
        total_net_pnl=6.10,
        weekly_win_rate=0.5,
        worst_week_return_pct=-1.03,
        gross_pnl=25.0,
        total_spread_cost=5.0,
        total_commission_cost=13.90,
    )
    wfig = build_weekly_return_figure(mixed_card)
    bar_trace = wfig.data[0]
    assert list(bar_trace.marker.color) == ["#16a34a", "#dc2626"]
    assert len(wfig.data) == 2

    warn_token = SchwabTokenStatus(
        access_expires_in_sec=900.0,
        refresh_expires_in_hours=12.0,
        refresh_warning=True,
    )
    ok_token = SchwabTokenStatus(
        access_expires_in_sec=1500.0,
        refresh_expires_in_hours=120.0,
        refresh_warning=False,
    )
    report = evaluate_paper_graduation(mixed_card, trading_days_completed=5, violation_count=0)
    warn_list = build_graduation_checklist(False, report, warn_token)
    ok_list = build_graduation_checklist(True, report, ok_token)
    assert warn_list[0]["passed"] is False
    assert warn_list[-1]["passed"] is False
    assert ok_list[-1]["passed"] is True


def test_cli_live_blocked_without_confirmation_and_sweep_runs_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("LIVE_TRADING_CONFIRMED", raising=False)
    rc_live = main(["live", "--data-dir", str(tmp_path)])
    assert rc_live != 0  # Refuses live without LIVE_TRADING_CONFIRMED=true + graduation

    # Even with LIVE_TRADING_CONFIRMED=true, live remains blocked until paper graduation passes
    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")
    rc_live_no_grad = main(["live", "--data-dir", str(tmp_path)])
    assert rc_live_no_grad != 0

    rc_sweep = main(
        [
            "sweep",
            "--strategy",
            "vwap_pullback",
            "--symbol",
            "XYZ",
            "--source",
            "synthetic",
            "--weeks",
            "4",
            "--data-dir",
            str(tmp_path),
        ]
    )
    assert rc_sweep == 0


def test_cli_subcommands_scan_verify_paper_kill_and_pyproject_script(tmp_path: Path):
    parser = build_parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) is not None
    )
    assert {"scan", "sweep", "verify", "paper", "live", "kill", "ui"}.issubset(
        set(subparsers_action.choices)
    )

    assert main(["scan", "--source", "synthetic", "--data-dir", str(tmp_path)]) == 0
    wl = WatchlistStore(tmp_path / "watchlist.db").active_symbols()
    assert len(wl) >= 1

    assert (
        main(
            [
                "verify",
                "--strategy",
                "vwap_pullback",
                "--symbol",
                "XYZ",
                "--source",
                "synthetic",
                "--weeks",
                "1",
                "--data-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    explanations = ExplanationStore(
        tmp_path / "explanations.db",
        tmp_path / "explanations.jsonl",
    ).query(symbol="XYZ", limit=100)
    assert len(explanations) >= 1

    assert (
        main(
            [
                "paper",
                "--strategy",
                "vwap_pullback",
                "--symbol",
                "XYZ",
                "--source",
                "synthetic",
                "--days",
                "1",
                "--data-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    grad_file = tmp_path / "paper_graduation.json"
    assert grad_file.exists()
    grad_payload = json.loads(grad_file.read_text(encoding="utf-8"))
    assert "passed" in grad_payload and grad_payload["trading_days_completed"] >= 1

    assert main(["kill", "--target", "paper", "--data-dir", str(tmp_path)]) == 0

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["bot"] == "schwab_bot.cli:main"

    from schwab_bot.ui import app as ui_app

    assert ui_app.TAB_TITLES == (
        "Daily Scanner & Watchlist",
        "Strategy Explorer",
        "Weekly Tuner & Comparison Lab",
        "Paper & Live Operations Monitor",
        "Graduation Gate & Kill Switch",
    )
