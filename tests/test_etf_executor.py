"""Tests for ETF daily-bar refresh, Stage 2 T+1 paper executor, Stage 3 guarded Schwab executor, and CLI."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from schwab_bot.config import AccountMode, BotConfig, TradingStage
from schwab_bot.data.etf_daily import (
    EtfDailyDataLoader,
    parse_stooq_daily_csv,
    parse_yahoo_chart_json,
)
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.etf_executor import (
    EtfExecutionHaltedError,
    EtfPaperExecutor,
    EtfSchwabLiveExecutor,
    compute_marketable_limit_price,
    evaluate_etf_paper_graduation,
)
from schwab_bot.engine.etf_swing import DailyBar, EtfSwingConfig, EtfSwingPortfolioEngine
from schwab_bot.engine.ledger import UsMarketCalendar
from schwab_bot.engine.risk_guard import LiveStageLockedError


def _make_etf_frames(days: int = 230, start: date = date(2025, 1, 2)) -> dict[str, list[DailyBar]]:
    """Build synthetic multi-asset daily ETF histories using actual NYSE trading days."""
    cal = UsMarketCalendar()
    dates: list[date] = []
    cur = start
    while len(dates) < days:
        if cal.is_trading_day(cur):
            dates.append(cur)
        cur += timedelta(days=1)

    frames: dict[str, list[DailyBar]] = {}
    slopes = {"SPY": 0.25, "QQQ": 0.35, "TLT": -0.05, "GLD": 0.18}
    for sym, slope in slopes.items():
        bars: list[DailyBar] = []
        for i, d in enumerate(dates):
            px = 100.0 + i * slope
            bars.append(
                DailyBar(
                    trade_date=d,
                    open=px - 0.2,
                    high=px + 0.8,
                    low=px - 0.8,
                    close=px,
                    volume=1_000_000.0,
                )
            )
        frames[sym] = bars
    return frames


def _write_etf_parquets(etf_dir: Path, frames: dict[str, list[DailyBar]]) -> None:
    etf_dir.mkdir(parents=True, exist_ok=True)
    for sym, bars in frames.items():
        pd.DataFrame(
            {
                "date": [b.trade_date for b in bars],
                "open": [b.open for b in bars],
                "high": [b.high for b in bars],
                "low": [b.low for b in bars],
                "close": [b.close for b in bars],
                "volume": [b.volume for b in bars],
            }
        ).to_parquet(etf_dir / f"{sym}_2025.parquet", index=False)


class _MockSchwabClient:
    """Minimal SchwabClientProtocol test double recording placed LIMIT payloads."""

    def __init__(
        self,
        *,
        positions: list[dict[str, Any]] | None = None,
        equity: float = 2000.0,
        settled_cash: float = 2000.0,
        quotes: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self._positions = positions or []
        self._equity = equity
        self._settled_cash = settled_cash
        self._quotes = quotes or {}
        self.placed_orders: list[dict[str, Any]] = []

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.placed_orders.append(payload)
        return {"order_id": f"MOCK-{len(self.placed_orders)}", "status": "WORKING"}

    def cancel_order(self, order_id: str) -> Any:
        return {"canceled": order_id}

    def get_open_orders(self) -> list[dict[str, Any]]:
        return []

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self._positions)

    def get_account_balances(self) -> dict[str, float]:
        return {"equity": self._equity, "settled_cash": self._settled_cash}

    def get_quote(self, symbol: str) -> QuoteSnapshot:
        bid, ask = self._quotes.get(symbol, (100.0, 100.04))
        return QuoteSnapshot(
            symbol=symbol,
            venue="ARCA",
            bid=bid,
            ask=ask,
            bid_size=500,
            ask_size=500,
            ts_utc=datetime.now(timezone.utc),
        )

    def is_margin_approved(self) -> bool:
        return False


def test_parse_stooq_csv_and_incremental_cache_merge(tmp_path: Path):
    csv_text = (
        "Date,Open,High,Low,Close,Volume\n"
        "2026-12-10,500.0,505.0,499.0,504.0,1000000\n"
        "2026-12-11,504.5,510.0,503.0,509.25,1200000\n"
    )
    parsed = parse_stooq_daily_csv(csv_text)
    assert len(parsed) == 2
    assert parsed[-1].trade_date == date(2026, 12, 11)
    assert parsed[-1].close == pytest.approx(509.25)

    # Seed older cache with one bar, then refresh incrementally via mock Stooq fetcher
    etf_dir = tmp_path / "etf_daily"
    _write_etf_parquets(
        etf_dir,
        {"SPY": [DailyBar(date(2026, 12, 9), 495.0, 501.0, 494.0, 500.0, 900_000.0)]},
    )
    loader = EtfDailyDataLoader(etf_dir, stooq_fetcher=lambda sym: parsed)
    merged = loader.load_symbol("SPY", refresh=True, source="stooq", as_of=date(2026, 12, 11))
    assert [b.trade_date for b in merged] == [
        date(2026, 12, 9),
        date(2026, 12, 10),
        date(2026, 12, 11),
    ]
    # Reloading from cache only should preserve merged history
    reloaded = loader.load_symbol("SPY", refresh=False, source="cache")
    assert len(reloaded) == 3
    assert reloaded[-1].close == pytest.approx(509.25)


def test_etf_loader_falls_back_to_cache_when_network_fails(tmp_path: Path):
    etf_dir = tmp_path / "etf_daily"
    _write_etf_parquets(
        etf_dir,
        {"QQQ": [DailyBar(date(2026, 12, 9), 400.0, 405.0, 399.0, 404.0, 800_000.0)]},
    )

    def _boom(_sym: str) -> list[DailyBar]:
        raise RuntimeError("offline")

    loader = EtfDailyDataLoader(etf_dir, stooq_fetcher=_boom)
    bars = loader.load_symbol("QQQ", refresh=True, source="stooq", as_of=date(2026, 12, 11))
    assert len(bars) == 1
    assert bars[0].close == pytest.approx(404.0)


def test_etf_paper_executor_enforces_t1_settlement_idempotency_and_kill_switch(tmp_path: Path):
    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
    )
    frames = _make_etf_frames(days=40)
    dates = [b.trade_date for b in frames["SPY"]]
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}

    # Warm up engine to day 29
    engine = EtfSwingPortfolioEngine(cfg)
    for d in dates[:30]:
        engine.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2000.0, cash_etf_price=100.0)

    executor = EtfPaperExecutor(tmp_path, starting_equity=2000.0, account_mode=AccountMode.OPTION_A_CASH_T1)
    try:
        # Day 30: initial allocation deploys settled cash into SPY/QQQ/SGOV
        d0 = dates[30]
        _, rep0 = executor.step_day(d0, {s: by_sym_date[s][d0] for s in frames}, engine=engine, cash_etf_price=100.0)
        assert not rep0.skipped_duplicate
        assert sum(rep0.positions_after.values()) > 0
        assert rep0.settled_cash_after >= 0.0

        # Idempotent re-run on the same trade date should be skipped with zero duplicate orders
        _, rep_dup = executor.step_day(d0, {s: by_sym_date[s][d0] for s in frames}, engine=engine, cash_etf_price=100.0)
        assert rep_dup.skipped_duplicate is True
        assert rep_dup.orders == []

        # Simulate a full rotation SELL on Day 31: verify sell proceeds go into unsettled_cash (T+1),
        # so BUYs exceeding remaining settled cash are deferred rather than causing a GFV!
        d1 = dates[31]
        # Force QQQ & SPY below SMA200? Even simpler: inject a held position in TLT that must be sold,
        # drain settled cash to $50, and verify SELL proceeds sit in unsettled_cash on d1 and settle on d2!
        executor.state["positions"] = {"TLT": 20}
        executor.ledger.reconcile_broker_settled_cash(50.0, d1)
        _, rep1 = executor.step_day(d1, {s: by_sym_date[s][d1] for s in frames}, engine=engine, cash_etf_price=100.0)
        sell_orders = [o for o in rep1.orders if o.side == "SELL" and o.status == "FILLED"]
        deferred_buys = [o for o in rep1.orders if o.side == "BUY" and o.status in ("DEFERRED_T1", "PARTIAL_T1_CAPPED")]
        assert len(sell_orders) >= 1
        assert rep1.unsettled_cash_after > 1000.0  # TLT proceeds held in T+1 unsettled bucket
        assert len(deferred_buys) >= 1  # Zero GFV: cannot spend unsettled proceeds on d1

        # On next trading day d2, T+1 proceeds settle automatically and fund the BUYs!
        d2 = dates[32]
        _, rep2 = executor.step_day(d2, {s: by_sym_date[s][d2] for s in frames}, engine=engine, cash_etf_price=100.0)
        assert rep2.unsettled_cash_after == pytest.approx(0.0)
        filled_buys = [o for o in rep2.orders if o.side == "BUY" and o.executed_shares > 0]
        assert len(filled_buys) >= 1

        # Kill switch blocks any further execution
        (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
        with pytest.raises(EtfExecutionHaltedError):
            executor.step_day(dates[33], {s: by_sym_date[s][dates[33]] for s in frames}, engine=engine)
    finally:
        executor.close()


def test_etf_schwab_live_executor_guards_dry_run_and_limit_only_submission(tmp_path: Path):
    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
    )
    frames = _make_etf_frames(days=35)
    dates = [b.trade_date for b in frames["SPY"]]
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}

    def _warm_engine() -> EtfSwingPortfolioEngine:
        eng = EtfSwingPortfolioEngine(cfg)
        for d in dates[:-1]:
            eng.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2000.0, cash_etf_price=100.0)
        return eng

    last_d = dates[-1]
    last_bars = {s: by_sym_date[s][last_d] for s in frames}

    client = _MockSchwabClient(
        positions=[{"symbol": "TLT", "qty": 5}],
        equity=2000.0,
        settled_cash=1500.0,
        quotes={
            "TLT": (98.0, 98.05),
            "SPY": (108.0, 108.05),
            "QQQ": (111.5, 111.55),
            "SGOV": (100.0, 100.02),
        },
    )

    # 1. Live mode MUST be rejected without LIVE_TRADING_CONFIRMED + paper graduation
    locked_exec = EtfSchwabLiveExecutor(
        client=client,
        data_dir=tmp_path,
        bot_config=BotConfig(stage=TradingStage.LIVE, mode=AccountMode.OPTION_A_CASH_T1),
    )
    with pytest.raises(LiveStageLockedError, match="LIVE_TRADING_CONFIRMED"):
        locked_exec.execute_rebalance(last_d, last_bars, engine=_warm_engine(), dry_run=False, env={})

    with pytest.raises(LiveStageLockedError, match="graduation"):
        locked_exec.execute_rebalance(
            last_d,
            last_bars,
            engine=_warm_engine(),
            dry_run=False,
            env={"LIVE_TRADING_CONFIRMED": "true"},
        )

    # 2. Dry-run preview builds exact LIMIT payloads without placing any broker orders
    _, dry_rep = locked_exec.execute_rebalance(last_d, last_bars, engine=_warm_engine(), dry_run=True, env={})
    assert dry_rep.dry_run is True
    assert len(client.placed_orders) == 0
    assert len(dry_rep.orders) >= 2
    assert dry_rep.orders[0].side == "SELL"  # SELL TLT before BUYs
    for o in dry_rep.orders:
        if o.schwab_payload is not None:
            assert o.schwab_payload["orderType"] == "LIMIT"  # ZERO MARKET orders invariant

    # 3. With passed ETF paper graduation + LIVE_TRADING_CONFIRMED=true, submits LIMIT orders
    grad = evaluate_etf_paper_graduation(
        starting_equity=2000.0,
        current_equity=2045.0,
        trading_days_completed=5,
        violation_count=0,
    )
    assert grad.passed is True
    (tmp_path / "etf_paper_graduation.json").write_text(json.dumps(grad.model_dump()), encoding="utf-8")

    _, live_rep = locked_exec.execute_rebalance(
        last_d,
        last_bars,
        engine=_warm_engine(),
        dry_run=False,
        env={"LIVE_TRADING_CONFIRMED": "true"},
    )
    assert live_rep.dry_run is False
    assert len(client.placed_orders) >= 2
    assert all(p["orderType"] == "LIMIT" for p in client.placed_orders)
    assert client.placed_orders[0]["orderLegCollection"][0]["instruction"] == "SELL"
    assert compute_marketable_limit_price("BUY", 100.0, ask=100.02, slippage_bps=5.0) >= 100.02
    assert compute_marketable_limit_price("SELL", 100.0, bid=99.98, slippage_bps=5.0) <= 99.98


def test_cli_etf_swing_paper_sim_and_paper_step(tmp_path: Path):
    from schwab_bot.cli import main

    etf_dir = tmp_path / "etf_daily"
    frames = _make_etf_frames(days=230)
    _write_etf_parquets(etf_dir, frames)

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
            "--execute",
            "paper-sim",
            "--sim-days",
            "5",
        ]
    )
    assert rc == 0
    sim_dir = tmp_path / "paper_sim"
    assert (sim_dir / "etf_paper_state.json").exists()
    assert (sim_dir / "etf_paper_graduation.json").exists()
    assert (sim_dir / "etf_rebalance_log.jsonl").exists()
    # Offline paper-sim must NEVER overwrite real Stage 2 graduation files in data_dir
    assert not (tmp_path / "etf_paper_graduation.json").exists()
    state = json.loads((sim_dir / "etf_paper_state.json").read_text(encoding="utf-8"))
    assert state["trading_days_completed"] == 5
    assert state["current_equity"] > 1900.0
    grad = json.loads((sim_dir / "etf_paper_graduation.json").read_text(encoding="utf-8"))
    assert grad["trading_days_completed"] == 5
    assert grad["violation_count"] == 0
    assert grad["source"] == "paper_sim"
    assert grad["live_eligible"] is False


def test_parse_yahoo_chart_json_and_daily_runner_calendar(tmp_path: Path):
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1797172200, 1797258600],
                    "indicators": {
                        "quote": [
                            {
                                "open": [690.0, 695.0],
                                "high": [696.0, 698.5],
                                "low": [689.0, 694.0],
                                "close": [695.0, 697.43],
                                "volume": [50_000_000, 52_000_000],
                            }
                        ],
                        "adjclose": [{"adjclose": [695.0, 697.43]}],
                    },
                }
            ]
        }
    }
    bars = parse_yahoo_chart_json(payload)
    assert len(bars) == 2
    assert bars[-1].close == pytest.approx(697.43)

    etf_dir = tmp_path / "etf_daily"
    loader = EtfDailyDataLoader(etf_dir, yahoo_fetcher=lambda _s, _a, _b: bars)
    loaded = loader.load_symbol("SPY", refresh=True, source="yahoo", as_of=bars[-1].trade_date)
    assert len(loaded) == 2
    assert loaded[-1].close == pytest.approx(697.43)


def test_oms_hardening_open_orders_quote_guard_expired_token_and_partial_bar_cache(tmp_path: Path):
    import time as py_time
    from zoneinfo import ZoneInfo

    from schwab_bot.cli import clear_kill_switch

    # 1. Partial-bar cache protection: 15:50 ET intraday bar returned in-memory but NOT written to Parquet
    et_tz = ZoneInfo("America/New_York")
    d_prev = date(2026, 12, 15)
    d_today = date(2026, 12, 16)
    intraday_bars = [
        DailyBar(trade_date=d_prev, open=100.0, high=101.0, low=99.0, close=100.5, volume=1e6),
        DailyBar(trade_date=d_today, open=100.5, high=102.0, low=100.0, close=101.25, volume=5e5),
    ]
    official_bars = [
        DailyBar(trade_date=d_prev, open=100.0, high=101.0, low=99.0, close=100.5, volume=1e6),
        DailyBar(trade_date=d_today, open=100.5, high=102.5, low=100.0, close=102.10, volume=1.2e6),
    ]
    etf_dir = tmp_path / "etf_partial"
    loader_1550 = EtfDailyDataLoader(etf_dir, yahoo_fetcher=lambda _s, _a, _b: intraday_bars)
    res_1550 = loader_1550.load_symbol(
        "SPY",
        refresh=True,
        source="yahoo",
        as_of=d_today,
        now_et=datetime(2026, 12, 16, 15, 50, tzinfo=et_tz),
    )
    assert [b.trade_date for b in res_1550] == [d_prev, d_today]
    assert res_1550[-1].close == pytest.approx(101.25)
    # Cache on disk must ONLY have finalized d_prev (NOT unfinalized 15:50 ET d_today!)
    cached_only = loader_1550.load_symbol("SPY", refresh=False, source="cache")
    assert [b.trade_date for b in cached_only] == [d_prev]

    # After 16:30 ET, official consolidated close IS written to cache
    loader_1635 = EtfDailyDataLoader(etf_dir, yahoo_fetcher=lambda _s, _a, _b: official_bars)
    res_1635 = loader_1635.load_symbol(
        "SPY",
        refresh=True,
        source="yahoo",
        as_of=d_today,
        now_et=datetime(2026, 12, 16, 16, 35, tzinfo=et_tz),
    )
    assert res_1635[-1].close == pytest.approx(102.10)
    cached_after = loader_1635.load_symbol("SPY", refresh=False, source="cache")
    assert [b.trade_date for b in cached_after] == [d_prev, d_today]
    assert cached_after[-1].close == pytest.approx(102.10)

    # 2. clear_kill_switch resets etf_paper_state.json halted flag alongside kill_switch.json
    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    (tmp_path / "etf_paper_state.json").write_text(json.dumps({"halted": True}), encoding="utf-8")
    clear_kill_switch(tmp_path)
    assert json.loads((tmp_path / "kill_switch.json").read_text(encoding="utf-8"))["active"] is False
    assert json.loads((tmp_path / "etf_paper_state.json").read_text(encoding="utf-8"))["halted"] is False

    # 3. Live OMS guards: expired token, paper_sim graduation block, open-order dedupe, stale/wide quote guard, partial fill
    cfg = EtfSwingConfig(universe=("SPY", "QQQ", "TLT", "GLD"), sma_days=20, trend_lookback_days=10, trend_top_n=2, rebalance_every_days=5, ibs_max_slots=2)
    frames = _make_etf_frames(days=35)
    dates = [b.trade_date for b in frames["SPY"]]
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}
    last_d = dates[-1]
    last_bars = {s: by_sym_date[s][last_d] for s in frames}

    def _warm() -> EtfSwingPortfolioEngine:
        eng = EtfSwingPortfolioEngine(cfg)
        for d in dates[:-1]:
            eng.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2000.0, cash_etf_price=100.0)
        return eng

    class _HardenedMockClient(_MockSchwabClient):
        def __init__(self) -> None:
            super().__init__(
                positions=[{"symbol": "TLT", "qty": 5}],
                equity=2000.0,
                settled_cash=1500.0,
                quotes={"TLT": (98.0, 98.05), "SPY": (108.0, 108.05), "QQQ": (111.5, 111.55), "SGOV": (100.0, 100.02)},
            )
            self.open_orders: list[dict[str, Any]] = [{"order_id": "OPEN-TLT", "symbol": "TLT"}]
            self.stale_symbols: set[str] = {"SPY"}

        def get_open_orders(self) -> list[dict[str, Any]]:
            return list(self.open_orders)

        def get_quote(self, symbol: str) -> QuoteSnapshot:
            q = super().get_quote(symbol)
            if symbol in self.stale_symbols:
                return QuoteSnapshot(
                    symbol=q.symbol,
                    venue=q.venue,
                    bid=q.bid,
                    ask=q.ask,
                    bid_size=q.bid_size,
                    ask_size=q.ask_size,
                    ts_utc=datetime.now(timezone.utc) - timedelta(seconds=30),
                )
            return q

        def get_order(self, order_id: str) -> dict[str, Any]:
            return {"order_id": order_id, "status": "PARTIALLY_FILLED", "filled_qty": 1}

    client = _HardenedMockClient()
    live_dir = tmp_path / "live_oms"
    live_dir.mkdir()
    tok_path = live_dir / "schwab_token.json"

    # 3a. paper-sim graduation JSON cannot unlock live trading
    sim_grad = evaluate_etf_paper_graduation(starting_equity=2000.0, current_equity=2050.0, trading_days_completed=5, violation_count=0).model_dump()
    sim_grad["source"] = "paper_sim"
    sim_grad["live_eligible"] = False
    (live_dir / "etf_paper_graduation.json").write_text(json.dumps(sim_grad), encoding="utf-8")
    live_exec = EtfSchwabLiveExecutor(client=client, data_dir=live_dir, bot_config=BotConfig(stage=TradingStage.LIVE), token_path=tok_path)
    with pytest.raises(LiveStageLockedError, match="paper-sim"):
        live_exec.execute_rebalance(last_d, last_bars, engine=_warm(), dry_run=False, env={"LIVE_TRADING_CONFIRMED": "true"})

    # 3b. Valid graduation + EXPIRED refresh token blocks live trading
    real_grad = dict(sim_grad, source="paper", live_eligible=True)
    (live_dir / "etf_paper_graduation.json").write_text(json.dumps(real_grad), encoding="utf-8")
    now_ep = py_time.time()
    tok_path.write_text(
        json.dumps({"creation_timestamp": now_ep - 8.0 * 24 * 3600, "token": {"expires_at": now_ep + 1000}}),
        encoding="utf-8",
    )
    with pytest.raises(LiveStageLockedError, match="EXPIRED"):
        live_exec.execute_rebalance(last_d, last_bars, engine=_warm(), dry_run=False, env={"LIVE_TRADING_CONFIRMED": "true"})

    # 3c. Fresh token -> open order on TLT skipped, stale SPY quote blocked, valid order records PARTIALLY_FILLED
    tok_path.write_text(
        json.dumps({"creation_timestamp": now_ep - 3600.0, "token": {"expires_at": now_ep + 1000}}),
        encoding="utf-8",
    )
    _, rep = live_exec.execute_rebalance(last_d, last_bars, engine=_warm(), dry_run=False, env={"LIVE_TRADING_CONFIRMED": "true"})
    by_sym = {o.symbol: o for o in rep.orders}
    assert by_sym["TLT"].status == "SKIPPED_OPEN_ORDER"
    assert by_sym["SPY"].status == "REJECTED_QUOTE_GUARD"
    assert "stale_quote" in by_sym["SPY"].reason
    filled_or_partial = [o for o in rep.orders if o.status == "PARTIALLY_FILLED"]
    assert len(filled_or_partial) >= 1 and filled_or_partial[0].executed_shares == 1


def test_live_etf_executor_isolates_unmanaged_positions_idempotency_and_option_b_gate(tmp_path: Path):
    import time as py_time

    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT", "GLD"),
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
        ibs_max_slots=2,
    )
    frames = _make_etf_frames(days=35)
    dates = [b.trade_date for b in frames["SPY"]]
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}
    last_d = dates[-1]
    last_bars = {s: by_sym_date[s][last_d] for s in frames}

    def _warm() -> EtfSwingPortfolioEngine:
        eng = EtfSwingPortfolioEngine(cfg)
        for d in dates[:-1]:
            eng.step(d, {s: by_sym_date[s][d] for s in frames}, equity=2_000.0, cash_etf_price=100.0)
        return eng

    class _SharedAccountMockClient(_MockSchwabClient):
        def __init__(self, equity: float = 2_000.0, settled_cash: float = 1_500.0) -> None:
            super().__init__(
                positions=[
                    {"symbol": "SGOV", "qty": 5},
                    {"symbol": "NVDA", "qty": 50},
                    {"symbol": "UUP", "qty": 20},
                ],
                equity=equity,
                settled_cash=settled_cash,
                quotes={"TLT": (98.0, 98.05), "SPY": (108.0, 108.05), "QQQ": (111.5, 111.55), "GLD": (105.0, 105.05), "SGOV": (100.0, 100.02)},
            )

        def is_margin_approved(self) -> bool:
            return False

    live_dir = tmp_path / "shared_acct"
    live_dir.mkdir()
    tok_path = live_dir / "schwab_token.json"
    now_ep = py_time.time()
    tok_path.write_text(
        json.dumps({"creation_timestamp": now_ep - 600.0, "token": {"expires_at": now_ep + 1000}}),
        encoding="utf-8",
    )
    grad = evaluate_etf_paper_graduation(
        starting_equity=2000.0, current_equity=2050.0, trading_days_completed=5, violation_count=0
    ).model_dump()
    grad["source"] = "paper"
    grad["live_eligible"] = True
    (live_dir / "etf_paper_graduation.json").write_text(json.dumps(grad), encoding="utf-8")

    client = _SharedAccountMockClient(equity=2_000.0, settled_cash=1_500.0)
    live_exec = EtfSchwabLiveExecutor(
        client=client,
        data_dir=live_dir,
        bot_config=BotConfig(stage=TradingStage.LIVE),
        token_path=tok_path,
    )

    # 1. Unmanaged holdings (NVDA, UUP) MUST NEVER be sold or included in broker_positions
    _, rep = live_exec.execute_rebalance(
        last_d, last_bars, engine=_warm(), dry_run=False, env={"LIVE_TRADING_CONFIRMED": "true"}
    )
    ordered_syms = {o.symbol for o in rep.orders}
    assert "NVDA" not in ordered_syms
    assert "UUP" not in ordered_syms
    assert "NVDA" not in rep.positions_after
    assert "UUP" not in rep.positions_after
    assert any("unmanaged broker position" in n for n in rep.notes)
    orders_first_run = len(client.placed_orders)
    assert orders_first_run >= 1

    # 2. Same-day repeat call is idempotent (0 duplicate orders placed)
    _, rep_dup = live_exec.execute_rebalance(
        last_d, last_bars, engine=_warm(), dry_run=False, env={"LIVE_TRADING_CONFIRMED": "true"}
    )
    assert rep_dup.skipped_duplicate is True
    assert rep_dup.orders == []
    assert len(client.placed_orders) == orders_first_run

    # 3. Option B live execution blocked when equity < PDT unlock floor ($25,000)
    opt_b_exec = EtfSchwabLiveExecutor(
        client=_SharedAccountMockClient(equity=10_000.0, settled_cash=5_000.0),
        data_dir=live_dir,
        bot_config=BotConfig(stage=TradingStage.LIVE, mode=AccountMode.OPTION_B_HIGH_TURNOVER_1X),
        token_path=tok_path,
    )
    with pytest.raises(LiveStageLockedError, match="PDT unlock floor"):
        opt_b_exec.execute_rebalance(
            last_d, last_bars, engine=_warm(), dry_run=False, force=True, env={"LIVE_TRADING_CONFIRMED": "true"}
        )


