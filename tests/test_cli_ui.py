from __future__ import annotations

import json
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from schwab_bot.adapters.paper_adapter import evaluate_paper_graduation
from schwab_bot.adapters.schwab_adapter import SchwabTokenStatus
from schwab_bot.cli import build_parser, main
from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.data.watchlist import ScannerCandidate, WatchlistEntry, WatchlistStore
from schwab_bot.explainability.models import (
    CostCheckSnapshot,
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
    format_plain_english_narrative,
)
from schwab_bot.lab.sweeper import SweepCandidate
from schwab_bot.lab.weekly_metrics import WeeklyScorecard, WeeklyWindowResult
from schwab_bot.ui.viewmodels import (
    build_graduation_checklist,
    build_paper_ops_snapshot,
    build_scanner_rows,
    build_strategy_chart_figure,
    build_sweep_comparison_rows,
    build_watchlist_rows,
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
    assert (tmp_path / "kill_switch.json").exists()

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


def test_cli_scan_auto_offline_price_guard_live_option_b_guard_and_table_viewmodels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    assert main(["scan", "--data-dir", str(tmp_path)]) == 0
    assert main(["scan", "--add", "OVER8", "--price", "8.00", "--data-dir", str(tmp_path)]) != 0

    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5, "weekly_net_pnl": 50.0}),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "live",
                "--mode",
                AccountMode.OPTION_B_HIGH_TURNOVER_1X.value,
                "--equity",
                "2000",
                "--data-dir",
                str(tmp_path),
            ]
        )
        != 0
    )

    scanner_rows = build_scanner_rows(
        [
            ScannerCandidate(
                symbol="XYZ",
                venue="NASDAQ",
                price=6.85,
                volume=1_000_000,
                rvol=2.1,
                spread_pct=0.002,
                tier="PRIMARY_6_8",
                commission=0.0,
            ),
            ScannerCandidate(
                symbol="OTCX",
                venue="OTC",
                price=2.40,
                volume=600_000,
                rvol=2.5,
                spread_pct=0.01,
                tier="PENNY_UNDER_6",
                commission=6.95,
            ),
        ]
    )
    assert scanner_rows[0]["Schwab Fee"] == "$0.00"
    assert scanner_rows[1]["Schwab Fee"] == "$6.95 OTC"

    wl_rows = build_watchlist_rows(
        [WatchlistEntry(symbol="XYZ", venue="NASDAQ", source="MANUAL", pinned=True, blacklisted=False, last_price=6.85)]
    )
    assert wl_rows[0]["Pinned"] is True

    card = WeeklyScorecard(
        weeks=[
            WeeklyWindowResult(
                week_start=datetime(2026, 9, 1, tzinfo=timezone.utc).date(),
                week_end=datetime(2026, 9, 4, tzinfo=timezone.utc).date(),
                trades=3,
                gross_pnl=20.0,
                spread_cost=2.0,
                commission_cost=0.0,
                net_pnl=18.0,
                net_return_pct=0.9,
                max_intraday_drawdown_pct=0.3,
                net_positive=True,
            )
        ],
        total_net_pnl=18.0,
        weekly_win_rate=1.0,
        worst_week_return_pct=0.9,
        gross_pnl=20.0,
        total_spread_cost=2.0,
        total_commission_cost=0.0,
    )
    sweep_rows = build_sweep_comparison_rows(
        [
            SweepCandidate(
                strategy="vwap_pullback",
                params={"ema_fast": 9.0},
                spread_multiplier=1.0,
                scorecard=card,
                out_of_sample_scorecard=card,
            )
        ]
    )
    assert sweep_rows[0]["Rank"] == 1
    assert sweep_rows[0]["OOS Net P&L ($)"] == 18.0

    ops = build_paper_ops_snapshot(
        equity=2000.0,
        settled_cash=1800.0,
        unsettled_cash=200.0,
        open_long_mv=500.0,
        mode=AccountMode.OPTION_A_CASH_T1,
        config=BotConfig(),
        weekly_net_pnl=18.0,
    )
    assert ops["active_slots"] == 9
    assert ops["utilization_pct"] == 25.0


def test_live_gate_requires_stage_live_and_validates_option_b_pdt_and_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5, "weekly_net_pnl": 50.0}),
        encoding="utf-8",
    )

    class _MockLiveClient:
        def __init__(self, equity: float, margin_approved: bool) -> None:
            self._equity = equity
            self._margin_approved = margin_approved

        def get_account_balances(self) -> dict[str, float]:
            return {"settled_cash": self._equity, "equity": self._equity}

        def get_open_orders(self) -> list[dict]:
            return []

        def get_positions(self) -> list[dict]:
            return []

        def is_margin_approved(self) -> bool:
            return self._margin_approved

    created_clients: list[_MockLiveClient] = []

    def _fake_factory(env, token_path, account_hash=None, account_number=None):
        return created_clients[-1]

    monkeypatch.setattr("schwab_bot.cli.create_schwab_client_from_env", _fake_factory)

    # Without --stage live, even with LIVE_TRADING_CONFIRMED=true + graduation, live must refuse
    created_clients.append(_MockLiveClient(equity=26000.0, margin_approved=True))
    assert main(["live", "--data-dir", str(tmp_path)]) != 0
    assert main(["live", "--stage", "paper", "--data-dir", str(tmp_path)]) != 0

    # Option B with --stage live still blocks equity < $25,500
    created_clients.append(_MockLiveClient(equity=20000.0, margin_approved=True))
    assert (
        main(
            [
                "live",
                "--stage",
                "live",
                "--mode",
                AccountMode.OPTION_B_HIGH_TURNOVER_1X.value,
                "--equity",
                "20000",
                "--data-dir",
                str(tmp_path),
            ]
        )
        != 0
    )

    # Option B with --stage live blocks unapproved CASH account even at >= $25,500
    created_clients.append(_MockLiveClient(equity=26000.0, margin_approved=False))
    assert (
        main(
            [
                "live",
                "--stage",
                "live",
                "--mode",
                AccountMode.OPTION_B_HIGH_TURNOVER_1X.value,
                "--equity",
                "26000",
                "--data-dir",
                str(tmp_path),
            ]
        )
        != 0
    )

    # Option B with --stage live + verified equity >= $25,500 + approved margin succeeds
    import time as py_time

    now_epoch = py_time.time()
    (tmp_path / "schwab_token.json").write_text(
        json.dumps(
            {
                "creation_timestamp": now_epoch - 3600.0,
                "token": {"expires_at": now_epoch + 1500.0},
            }
        ),
        encoding="utf-8",
    )
    created_clients.append(_MockLiveClient(equity=26000.0, margin_approved=True))
    assert (
        main(
            [
                "live",
                "--stage",
                "live",
                "--mode",
                AccountMode.OPTION_B_HIGH_TURNOVER_1X.value,
                "--equity",
                "26000",
                "--data-dir",
                str(tmp_path),
            ]
        )
        == 0
    )


def test_live_kill_switch_uses_real_l1_quotes_and_fails_without_valid_quote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from schwab_bot.adapters.schwab_adapter import SchwabPyClientBridge
    from schwab_bot.engine.cost_gate import QuoteSnapshot

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeRawClient:
        def get_account_numbers(self) -> _FakeResp:
            return _FakeResp([{"accountNumber": "123", "hashValue": "H1"}])

        def get_quote(self, symbol: str) -> _FakeResp:
            return _FakeResp(
                {
                    symbol: {
                        "quote": {
                            "bidPrice": 6.84,
                            "askPrice": 6.86,
                            "bidSize": 400,
                            "askSize": 300,
                        },
                        "reference": {"exchange": "U"},
                    }
                }
            )

    bridge = SchwabPyClientBridge(_FakeRawClient())
    q = bridge.get_quote("OTCX")
    assert q.bid == pytest.approx(6.84)
    assert q.ask == pytest.approx(6.86)
    assert q.venue == "OTC"

    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5, "weekly_net_pnl": 50.0}),
        encoding="utf-8",
    )

    class _MockKillClient:
        def __init__(self, quote_fn) -> None:
            self._quote_fn = quote_fn
            self.placed: list[dict] = []
            self.canceled: list[str] = []

        def get_open_orders(self) -> list[dict]:
            return [{"order_id": "ord-1", "symbol": "XYZ"}]

        def cancel_order(self, order_id: str) -> None:
            self.canceled.append(order_id)

        def get_positions(self) -> list[dict]:
            return [{"symbol": "XYZ", "venue": "OTC", "qty": 25}]

        def get_account_balances(self) -> dict[str, float]:
            return {"settled_cash": 2000.0, "equity": 2000.0}

        def get_quote(self, symbol: str) -> QuoteSnapshot:
            return self._quote_fn(symbol)

        def place_order(self, payload: dict) -> dict:
            self.placed.append(payload)
            return {"order_id": "sell-1", "status": "FILLED", "avg_fill_price": payload["price"]}

    live_client = _MockKillClient(
        lambda sym: QuoteSnapshot(
            symbol=sym,
            venue="OTC",
            bid=7.20,
            ask=7.22,
            bid_size=300,
            ask_size=300,
            ts_utc=datetime.now(timezone.utc),
        )
    )
    monkeypatch.setattr(
        "schwab_bot.cli.create_schwab_client_from_env",
        lambda env, token_path, account_hash=None, account_number=None: live_client,
    )

    rc = main(["kill", "--target", "live", "--data-dir", str(tmp_path)])
    assert rc == 0
    assert live_client.canceled == ["ord-1"]
    assert len(live_client.placed) == 1
    # Must price from real 7.20 bid (7.20 * 0.995 = 7.16), never hardcoded 1.00
    assert live_client.placed[0]["price"] == pytest.approx(7.16)

    # Missing/invalid quote must fail non-zero and NEVER submit a $1.00 order
    failing_client = _MockKillClient(
        lambda sym: (_ for _ in ()).throw(ValueError(f"No live quote for {sym}"))
    )
    monkeypatch.setattr(
        "schwab_bot.cli.create_schwab_client_from_env",
        lambda env, token_path, account_hash=None, account_number=None: failing_client,
    )
    rc_fail = main(["kill", "--target", "live", "--data-dir", str(tmp_path)])
    assert rc_fail != 0
    assert failing_client.placed == []


def test_paper_kill_switch_flattens_persisted_state_and_writes_durable_flag(tmp_path: Path):
    now_utc = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    (tmp_path / "paper_state.json").write_text(
        json.dumps(
            {
                "strategy": "vwap_pullback",
                "symbol": "XYZ",
                "mode": AccountMode.OPTION_A_CASH_T1.value,
                "halted": False,
                "open_positions": {
                    "XYZ": {
                        "symbol": "XYZ",
                        "venue": "NASDAQ",
                        "strategy": "vwap_pullback",
                        "shares": 30,
                        "avg_entry_price": 6.80,
                        "entry_commission": 0.0,
                        "entry_ts": now_utc.isoformat(),
                        "entry_bid": 6.79,
                        "entry_ask": 6.80,
                        "last_price": 6.90,
                    }
                },
                "working_orders": {
                    "work-1": {
                        "order_id": "work-1",
                        "symbol": "LMN",
                        "venue": "NASDAQ",
                        "strategy": "orb_breakout",
                        "side": "BUY",
                        "shares": 25,
                        "filled_shares": 0,
                        "limit_price": 7.10,
                        "target_move_per_share": 0.20,
                        "status": "WORKING",
                        "reason": "ok",
                        "submitted_at": now_utc.isoformat(),
                    }
                },
                "last_quotes": {
                    "XYZ": {
                        "symbol": "XYZ",
                        "venue": "NASDAQ",
                        "bid": 6.92,
                        "ask": 6.94,
                        "bid_size": 200,
                        "ask_size": 200,
                        "ts_utc": now_utc.isoformat(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    rc = main(["kill", "--target", "paper", "--data-dir", str(tmp_path)])
    assert rc == 0

    kill_payload = json.loads((tmp_path / "kill_switch.json").read_text(encoding="utf-8"))
    assert kill_payload["active"] is True
    assert kill_payload["target"] == "paper"
    assert kill_payload["result"]["canceled_orders"] == ["work-1"]
    assert kill_payload["result"]["flattened_symbols"] == ["XYZ"]

    updated_state = json.loads((tmp_path / "paper_state.json").read_text(encoding="utf-8"))
    assert updated_state["halted"] is True
    assert updated_state["open_positions"] == {}
    assert updated_state["working_orders"] == {}


def test_paper_kill_switch_succeeds_for_option_b_with_default_equity_or_sub_pdt_drawdown(
    tmp_path: Path,
):
    now_utc = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    state_template = {
        "strategy": "micro_momentum",
        "symbol": "XYZ",
        "mode": AccountMode.OPTION_B_HIGH_TURNOVER_1X.value,
        "halted": False,
        "snapshot": {"equity": 24800.0},
        "open_positions": {
            "XYZ": {
                "symbol": "XYZ",
                "venue": "NASDAQ",
                "strategy": "micro_momentum",
                "shares": 100,
                "avg_entry_price": 6.80,
                "entry_commission": 0.0,
                "entry_ts": now_utc.isoformat(),
                "entry_bid": 6.79,
                "entry_ask": 6.80,
                "last_price": 6.75,
            }
        },
        "working_orders": {},
        "last_quotes": {
            "XYZ": {
                "symbol": "XYZ",
                "venue": "NASDAQ",
                "bid": 6.75,
                "ask": 6.77,
                "bid_size": 500,
                "ask_size": 500,
                "ts_utc": now_utc.isoformat(),
            }
        },
    }

    # Case 1: Persisted Option B state with equity < $25,000 (PDT floor) still flattens cleanly
    dir_sub_pdt = tmp_path / "sub_pdt"
    dir_sub_pdt.mkdir()
    (dir_sub_pdt / "paper_state.json").write_text(
        json.dumps(state_template), encoding="utf-8"
    )
    assert main(["kill", "--target", "paper", "--data-dir", str(dir_sub_pdt)]) == 0
    kill_sub = json.loads((dir_sub_pdt / "kill_switch.json").read_text(encoding="utf-8"))
    assert kill_sub["active"] is True
    assert kill_sub["result"]["flattened_symbols"] == ["XYZ"]

    # Case 2: Persisted Option B state without snapshot equity still flattens under default --equity 2000
    dir_no_snap = tmp_path / "no_snap"
    dir_no_snap.mkdir()
    no_snap_state = dict(state_template)
    no_snap_state.pop("snapshot")
    (dir_no_snap / "paper_state.json").write_text(
        json.dumps(no_snap_state), encoding="utf-8"
    )
    assert main(["kill", "--target", "paper", "--data-dir", str(dir_no_snap)]) == 0
    kill_no_snap = json.loads((dir_no_snap / "kill_switch.json").read_text(encoding="utf-8"))
    assert kill_no_snap["active"] is True
    assert kill_no_snap["result"]["flattened_symbols"] == ["XYZ"]


def test_active_kill_switch_blocks_paper_and_live_until_explicit_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5, "weekly_net_pnl": 50.0}),
        encoding="utf-8",
    )

    class _MockLiveClient:
        def get_account_balances(self) -> dict[str, float]:
            return {"settled_cash": 2000.0, "equity": 2000.0}

        def get_open_orders(self) -> list[dict]:
            return []

        def get_positions(self) -> list[dict]:
            return []

    monkeypatch.setattr(
        "schwab_bot.cli.create_schwab_client_from_env",
        lambda env, token_path, account_hash=None, account_number=None: _MockLiveClient(),
    )

    assert main(["kill", "--target", "paper", "--data-dir", str(tmp_path)]) == 0
    assert (
        main(["paper", "--symbol", "XYZ", "--source", "synthetic", "--days", "1", "--data-dir", str(tmp_path)])
        != 0
    )
    assert main(["live", "--stage", "live", "--data-dir", str(tmp_path)]) != 0

    # Explicit reset clears kill_switch.json and allows both live and paper again
    assert main(["kill", "--reset", "--data-dir", str(tmp_path)]) == 0
    kill_data = json.loads((tmp_path / "kill_switch.json").read_text(encoding="utf-8"))
    assert kill_data["active"] is False

    assert main(["live", "--stage", "live", "--data-dir", str(tmp_path)]) == 0
    assert (
        main(["paper", "--symbol", "XYZ", "--source", "synthetic", "--days", "1", "--data-dir", str(tmp_path)])
        == 0
    )

    # Re-trigger kill_switch.json and verify --reset-kill-switch on live also resumes
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5, "weekly_net_pnl": 50.0}),
        encoding="utf-8",
    )
    assert main(["kill", "--target", "paper", "--data-dir", str(tmp_path)]) == 0
    assert main(["live", "--stage", "live", "--data-dir", str(tmp_path)]) != 0
    assert main(["live", "--stage", "live", "--reset-kill-switch", "--data-dir", str(tmp_path)]) == 0

    # Halted paper_state.json alone must also block paper until reset
    state_path = tmp_path / "paper_state.json"
    state_obj = json.loads(state_path.read_text(encoding="utf-8"))
    state_obj["halted"] = True
    state_path.write_text(json.dumps(state_obj), encoding="utf-8")
    assert (
        main(["paper", "--symbol", "XYZ", "--source", "synthetic", "--days", "1", "--data-dir", str(tmp_path)])
        != 0
    )
    assert (
        main(
            [
                "paper",
                "--symbol",
                "XYZ",
                "--source",
                "synthetic",
                "--days",
                "1",
                "--reset-kill-switch",
                "--data-dir",
                str(tmp_path),
            ]
        )
        == 0
    )


def test_kill_forwards_account_hash_and_account_number_for_multi_account_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5, "weekly_net_pnl": 50.0}),
        encoding="utf-8",
    )
    captured_kwargs: list[dict[str, object]] = []

    class _MockClient:
        def get_open_orders(self) -> list[dict]:
            return []

        def get_positions(self) -> list[dict]:
            return []

        def get_account_balances(self) -> dict[str, float]:
            return {"settled_cash": 2000.0, "equity": 2000.0}

    def _capturing_factory(env, token_path, account_hash=None, account_number=None):
        captured_kwargs.append({"account_hash": account_hash, "account_number": account_number})
        return _MockClient()

    monkeypatch.setattr("schwab_bot.cli.create_schwab_client_from_env", _capturing_factory)

    rc = main(
        [
            "kill",
            "--target",
            "live",
            "--account-hash",
            "HASH-2",
            "--account-number",
            "9990002",
            "--data-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert captured_kwargs == [{"account_hash": "HASH-2", "account_number": "9990002"}]


def test_paper_entry_limit_preserves_subdollar_4dp_and_rounds_up_subpenny_within_1x_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import pandas as pd
    from schwab_bot.strategies import STRATEGY_REGISTRY, StrategyMeta

    class _OneShotStrategy:
        @classmethod
        def meta(cls) -> StrategyMeta:
            return StrategyMeta(
                name="_oneshot",
                display_name="OneShot",
                archetype="test",
                plain_english_guide="test",
                default_params={},
                param_grid={},
            )

        @classmethod
        def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
            n = len(df)
            return pd.DataFrame(
                {
                    "enter_long": [i == 0 for i in range(n)],
                    "exit_long": [False] * n,
                    "reason": ["entry" if i == 0 else "" for i in range(n)],
                    "target_move_per_share": [0.10] * n,
                    "stop_pct": [0.0] * n,
                },
                index=df.index,
            )

    monkeypatch.setitem(STRATEGY_REGISTRY, "vwap_pullback", _OneShotStrategy)

    def _make_bars(bid: float, ask: float) -> pd.DataFrame:
        t0 = datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 9, 1, 19, 56, tzinfo=timezone.utc)
        return pd.DataFrame(
            [
                {
                    "ts_utc": t0,
                    "open": bid,
                    "high": ask,
                    "low": bid,
                    "close": ask,
                    "volume": 100_000,
                    "bid": bid,
                    "ask": ask,
                    "bid_size": 1000,
                    "ask_size": 1000,
                    "venue": "NASDAQ",
                },
                {
                    "ts_utc": t1,
                    "open": bid + 0.02,
                    "high": ask + 0.02,
                    "low": bid + 0.02,
                    "close": bid + 0.02,
                    "volume": 100_000,
                    "bid": bid + 0.02,
                    "ask": ask + 0.02,
                    "bid_size": 1000,
                    "ask_size": 1000,
                    "venue": "NASDAQ",
                },
            ]
        )

    # Case 1: Sub-dollar ask 0.4532 must keep 4 decimals and fill immediately (not round down to 0.45)
    d1 = tmp_path / "subdollar"
    monkeypatch.setattr(
        "schwab_bot.cli._load_bars_for_cli",
        lambda **kwargs: _make_bars(0.4530, 0.4532),
    )
    assert main(["paper", "--symbol", "SUB", "--days", "1", "--equity", "2000", "--data-dir", str(d1)]) == 0
    state1 = json.loads((d1 / "paper_state.json").read_text(encoding="utf-8"))
    assert state1["scorecard"]["weeks"][0]["trades"] == 1
    ev1 = ExplanationStore(d1 / "explanations.db", d1 / "explanations.jsonl").query(symbol="SUB", limit=10)
    entry1 = [e for e in ev1 if e.event_type == DecisionEventType.ENTRY_FILLED]
    assert len(entry1) == 1
    assert entry1[0].limit_price == pytest.approx(0.4532)

    # Case 2: Sub-penny >= $1.00 ask 6.804 must round up to 6.81 so it crosses immediately
    d2 = tmp_path / "subpenny"
    monkeypatch.setattr(
        "schwab_bot.cli._load_bars_for_cli",
        lambda **kwargs: _make_bars(6.800, 6.804),
    )
    assert main(["paper", "--symbol", "PEN", "--days", "1", "--equity", "2000", "--data-dir", str(d2)]) == 0
    state2 = json.loads((d2 / "paper_state.json").read_text(encoding="utf-8"))
    assert state2["scorecard"]["weeks"][0]["trades"] == 1

    # Case 3: Sub-dollar 0.506 under Option B ($26,000) and tight single-slot $200 equity stays at 0.5060 (within 1.0x cap)
    d3 = tmp_path / "optb_sub"
    monkeypatch.setattr(
        "schwab_bot.cli._load_bars_for_cli",
        lambda **kwargs: _make_bars(0.5055, 0.5060),
    )
    assert (
        main(
            [
                "paper",
                "--symbol",
                "SUBB",
                "--days",
                "1",
                "--equity",
                "26000",
                "--mode",
                AccountMode.OPTION_B_HIGH_TURNOVER_1X.value,
                "--data-dir",
                str(d3),
            ]
        )
        == 0
    )
    ev3 = ExplanationStore(d3 / "explanations.db", d3 / "explanations.jsonl").query(symbol="SUBB", limit=10)
    entry3 = [e for e in ev3 if e.event_type == DecisionEventType.ENTRY_FILLED]
    assert len(entry3) == 1
    assert entry3[0].limit_price == pytest.approx(0.5060)

    d4 = tmp_path / "tight_200"
    assert main(["paper", "--symbol", "TIGHT", "--days", "1", "--equity", "200", "--data-dir", str(d4)]) == 0
    state4 = json.loads((d4 / "paper_state.json").read_text(encoding="utf-8"))
    assert state4["scorecard"]["weeks"][0]["trades"] == 1


def test_paper_resets_start_of_day_equity_across_trading_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import pandas as pd
    from schwab_bot.strategies import STRATEGY_REGISTRY, StrategyMeta

    class _TwoDayStrategy:
        @classmethod
        def meta(cls) -> StrategyMeta:
            return StrategyMeta(
                name="_twoday",
                display_name="TwoDay",
                archetype="test",
                plain_english_guide="test",
                default_params={},
                param_grid={},
            )

        @classmethod
        def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
            n = len(df)
            # Enter on bar 0 (Day 1) and bar 2 (Day 2)
            return pd.DataFrame(
                {
                    "enter_long": [i in (0, 2) for i in range(n)],
                    "exit_long": [False] * n,
                    "reason": ["entry"] * n,
                    "target_move_per_share": [0.10] * n,
                    "stop_pct": [0.0] * n,
                },
                index=df.index,
            )

    monkeypatch.setitem(STRATEGY_REGISTRY, "vwap_pullback", _TwoDayStrategy)

    # Day 1: Buy @ 5.00, EOD sell @ 6.00 (+$40 profit on $200 slot -> equity grows to $2040)
    # Day 2: Open bar drops equity? Wait: simulate Day 2 entry + check RiskGuard.start_of_day_equity updated!
    bars = pd.DataFrame(
        [
            {
                "ts_utc": datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc),
                "open": 5.00,
                "high": 5.02,
                "low": 4.99,
                "close": 5.00,
                "volume": 100_000,
                "bid": 4.99,
                "ask": 5.00,
                "bid_size": 500,
                "ask_size": 500,
                "venue": "NASDAQ",
            },
            {
                "ts_utc": datetime(2026, 9, 1, 19, 56, tzinfo=timezone.utc),
                "open": 6.00,
                "high": 6.02,
                "low": 5.99,
                "close": 6.00,
                "volume": 100_000,
                "bid": 6.00,
                "ask": 6.01,
                "bid_size": 500,
                "ask_size": 500,
                "venue": "NASDAQ",
            },
            {
                "ts_utc": datetime(2026, 9, 2, 14, 0, tzinfo=timezone.utc),
                "open": 6.00,
                "high": 6.02,
                "low": 5.99,
                "close": 6.00,
                "volume": 100_000,
                "bid": 5.99,
                "ask": 6.00,
                "bid_size": 500,
                "ask_size": 500,
                "venue": "NASDAQ",
            },
        ]
    )
    monkeypatch.setattr("schwab_bot.cli._load_bars_for_cli", lambda **kwargs: bars)

    observed_sod: list[float] = []
    from schwab_bot.engine.risk_guard import RiskGuard as _OrigRiskGuard

    orig_eval = _OrigRiskGuard.evaluate_entry

    def _spy_eval(self, *args, **kwargs):
        observed_sod.append(self.start_of_day_equity)
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(_OrigRiskGuard, "evaluate_entry", _spy_eval)

    rc = main(["paper", "--symbol", "XYZ", "--days", "2", "--equity", "2000", "--data-dir", str(tmp_path)])
    assert rc == 0
    assert len(observed_sod) == 2
    assert observed_sod[0] == pytest.approx(2000.0)
    assert observed_sod[1] > 2000.0  # Updated to Day 2 start-of-day equity (~2040.0)
