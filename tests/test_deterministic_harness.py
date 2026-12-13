"""Pre-production deterministic test harness: Stage 1/2 parity, golden replays, concurrency, latency, and fault injection."""

from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest

from schwab_bot.adapters.paper_adapter import PaperExecutionPort, SimulatedPaperAdapter
from schwab_bot.adapters.schwab_adapter import SchwabExecutionPort, SchwabLiveAdapter
from schwab_bot.cli import main as cli_main
from schwab_bot.config import AccountMode, BotConfig, SessionMode, TradingStage
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.execution_port import (
    AccountMetrics,
    FillEvent,
    OpenOrderView,
    OrderSubmissionAck,
)
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import RiskGuard
from schwab_bot.engine.strategy_core import StrategyCore
from schwab_bot.engine.ticks import price_to_ticks, ticks_to_price
from schwab_bot.explainability.models import DecisionEventType, ExplanationStore
from schwab_bot.lab.sweeper import NautilusVerifier
from schwab_bot.strategies import STRATEGY_REGISTRY
from schwab_bot.strategies.incremental import BarEvent, create_signal_engine


def _run_stage2_replay(
    bars_df: pd.DataFrame,
    strategy_name: str,
    params: dict[str, float],
    cfg: BotConfig,
    tmp_path: Path,
    *,
    starting_equity: float = 2000.0,
    symbol: str = "XYZ",
    venue: str = "NASDAQ",
    tag: str = "s2",
) -> tuple[SimulatedPaperAdapter, StrategyCore, SettledCashLedger, ExplanationStore]:
    ledger = SettledCashLedger(tmp_path / f"{tag}_ledger.db", initial_settled_cash=starting_equity)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=starting_equity)
    if cfg.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
        guard.set_mode(
            AccountMode.OPTION_B_HIGH_TURNOVER_1X,
            verified_equity=starting_equity,
            is_margin_approved=True,
        )
    store = ExplanationStore(tmp_path / f"{tag}_exp.db", tmp_path / f"{tag}_exp.jsonl")
    adapter = SimulatedPaperAdapter(
        cfg,
        ledger,
        guard,
        explanation_store=store,
        starting_equity=starting_equity,
        managed_by_core=True,
    )
    port = PaperExecutionPort(adapter)
    strat_cls = STRATEGY_REGISTRY[strategy_name]
    merged_params = {**strat_cls.meta().default_params, **params}
    clock = [10_000_000]

    def _det_clock() -> int:
        clock[0] += 50
        return clock[0]

    core = StrategyCore(
        symbol=symbol,
        venue=venue,
        strategy_name=strategy_name,
        display_name=strat_cls.meta().display_name,
        params=merged_params,
        bot_config=cfg,
        signal_engine=strat_cls.create_signal_engine(merged_params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
        explanation_store=store,
        trailing_stop=bool(getattr(strat_cls, "trailing_stop", False)),
        clock_ns=_det_clock,
    )
    port.register_core(core)

    for row in bars_df.itertuples(index=False):
        ts = pd.Timestamp(row.ts_utc).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        row_venue = str(getattr(row, "venue", None) or venue)
        bid_px = float(getattr(row, "bid", max(1e-4, float(row.close) - 0.01)))
        ask_px = float(getattr(row, "ask", max(bid_px, float(row.close) + 0.01)))
        bid_sz = int(getattr(row, "bid_size", 100))
        ask_sz = int(getattr(row, "ask_size", 100))
        q = QuoteSnapshot(
            symbol=symbol,
            venue=row_venue,
            bid=bid_px,
            ask=ask_px,
            bid_size=bid_sz,
            ask_size=ask_sz,
            ts_utc=ts,
        )
        port.process_quote(q)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts,
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
                bid=bid_px,
                ask=ask_px,
                bid_size=bid_sz,
                ask_size=ask_sz,
                venue=row_venue,
            )
        )
    core.on_stop()
    return adapter, core, ledger, store


def test_stage1_nautilus_and_stage2_paper_execution_parity(tmp_path: Path) -> None:
    """Identical bar+quote stream through Stage 1 NautilusVerifier and Stage 2 StrategyCore matches trades & flatness."""
    loader = HistoricalDataLoader(tmp_path / "cache")
    bars_df = loader.generate_synthetic_fixture(symbol="XYZ", venue="NASDAQ", weeks=1, seed=7)
    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    params = dict(STRATEGY_REGISTRY["vwap_pullback"].meta().default_params)

    store_s1 = ExplanationStore(tmp_path / "s1_exp.db", tmp_path / "s1_exp.jsonl")
    card_s1, exps_s1 = NautilusVerifier(cfg).verify(
        "vwap_pullback",
        params,
        bars_df,
        starting_equity=2000.0,
        explanation_store=store_s1,
        symbol="XYZ",
    )
    adapter_s2, core_s2, ledger_s2, store_s2 = _run_stage2_replay(
        bars_df, "vwap_pullback", params, cfg, tmp_path, starting_equity=2000.0
    )

    s1_entries = [e for e in exps_s1 if e.event_type == DecisionEventType.ENTRY_FILLED]
    s2_entries = [e for e in core_s2.explanations if e.event_type == DecisionEventType.ENTRY_FILLED]
    assert len(s1_entries) > 0
    assert len(s1_entries) == len(s2_entries)
    for e1, e2 in zip(s1_entries, s2_entries, strict=True):
        assert e1.shares == e2.shares
        assert e1.limit_price == pytest.approx(e2.limit_price, abs=0.01)
    assert len(adapter_s2.positions) == 0  # Guaranteed EOD flat
    assert adapter_s2.violation_count == 0
    assert sum(w.trades for w in card_s1.weeks) == len(adapter_s2.completed_trades)
    store_s1.close()
    store_s2.close()
    ledger_s2.close()


def test_bit_for_bit_golden_replay_digest_determinism(tmp_path: Path) -> None:
    """Fixed deterministic clock + fixed fixture run twice produces byte-for-byte identical canonical digest."""
    loader = HistoricalDataLoader(tmp_path / "cache")
    bars_df = loader.generate_synthetic_fixture(symbol="XYZ", venue="NASDAQ", weeks=1, seed=19)
    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    params = dict(STRATEGY_REGISTRY["vwap_pullback"].meta().default_params)

    digests: list[str] = []
    for run_idx in range(2):
        adapter, core, ledger, store = _run_stage2_replay(
            bars_df,
            "vwap_pullback",
            params,
            cfg,
            tmp_path,
            tag=f"golden_{run_idx}",
        )
        canonical = {
            "orders": [
                (o.order_id, o.side, o.shares, o.limit_price, o.status, o.fill_price)
                for o in adapter.orders.values()
            ],
            "fills": [
                (f.order_id, f.side, f.shares, f.fill_price, f.ts_utc.isoformat())
                for f in adapter.fills
            ],
            "explanations": [
                (e.event_type.value, e.shares, e.limit_price, e.reason_summary, round(e.settled_cash, 4))
                for e in core.explanations
            ],
            "latency": [
                (r.order_id, r.action, r.ts_quote_recv_ns, r.ts_signal_ns, r.ts_order_emit_ns, r.ts_broker_ack_ns)
                for r in core.latency_records
            ],
            "snapshot": {k: round(v, 4) for k, v in adapter.get_account_snapshot().items()},
        }
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digests.append(hashlib.sha256(payload).hexdigest())
        ledger.close()
        store.close()

    assert digests[0] == digests[1]


def test_latency_budgets_p95_under_500us_and_4week_replay_under_2s(tmp_path: Path) -> None:
    """Verify O(1) StrategyCore p95 per-bar processing < 500 us and 4-week (~7,800 bar) replay < 2.0s."""
    loader = HistoricalDataLoader(tmp_path / "cache")
    bars_df = loader.generate_synthetic_fixture(symbol="XYZ", venue="NASDAQ", weeks=4, seed=42)
    assert len(bars_df) >= 7_000

    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    ledger = SettledCashLedger(tmp_path / "lat.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard, starting_equity=2000.0, managed_by_core=True)
    port = PaperExecutionPort(adapter)
    params = dict(STRATEGY_REGISTRY["vwap_pullback"].meta().default_params)
    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name="vwap_pullback",
        display_name="VWAP Pullback",
        params=params,
        bot_config=cfg,
        signal_engine=create_signal_engine("vwap_pullback", params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
    )
    port.register_core(core)

    bar_events = [
        BarEvent.from_utc(
            ts_utc=pd.Timestamp(r.ts_utc).to_pydatetime().replace(tzinfo=timezone.utc)
            if pd.Timestamp(r.ts_utc).tzinfo is None
            else pd.Timestamp(r.ts_utc).to_pydatetime(),
            open=float(r.open),
            high=float(r.high),
            low=float(r.low),
            close=float(r.close),
            volume=float(r.volume),
            bid=float(r.bid),
            ask=float(r.ask),
            bid_size=int(r.bid_size),
            ask_size=int(r.ask_size),
            venue="NASDAQ",
        )
        for r in bars_df.itertuples(index=False)
    ]

    latencies_us: list[float] = []
    t_total_start = time.perf_counter()
    for ev in bar_events:
        t0 = time.perf_counter_ns()
        core.on_bar(ev)
        latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
    total_sec = time.perf_counter() - t_total_start

    latencies_us.sort()
    p95_us = latencies_us[int(0.95 * len(latencies_us))]
    assert p95_us < 500.0, f"p95 latency {p95_us:.1f} us exceeded 500 us budget"
    assert total_sec < 2.0, f"4-week replay took {total_sec:.2f}s (budget < 2.0s)"
    ledger.close()


@pytest.mark.parametrize("mode,equity", [(AccountMode.OPTION_A_CASH_T1, 2000.0), (AccountMode.OPTION_B_HIGH_TURNOVER_1X, 26000.0)])
def test_multi_symbol_and_overlapping_strategy_concurrency_under_shared_risk_guard(
    tmp_path: Path,
    mode: AccountMode,
    equity: float,
) -> None:
    """4 strategies across overlapping + distinct symbols share one RiskGuard + Ledger with zero over-allocation."""
    cfg = BotConfig(mode=mode, target_slots=4)
    ledger = SettledCashLedger(tmp_path / f"conc_{mode.value}.db", initial_settled_cash=equity)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=equity)
    if mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
        guard.set_mode(mode, verified_equity=equity, is_margin_approved=True)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard, starting_equity=equity, managed_by_core=True)
    port = PaperExecutionPort(adapter)

    # 2 strategies competing on XYZ + 2 on distinct symbols ABC, LMN
    specs = [
        ("XYZ", "micro_momentum"),
        ("XYZ", "vwap_pullback"),
        ("ABC", "micro_momentum"),
        ("LMN", "micro_momentum"),
    ]
    cores: list[StrategyCore] = []
    mm_params = {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 4.0, "target_pct": 0.02, "stop_pct": 0.01, "max_hold_bars": 8.0}
    for sym, sname in specs:
        p = mm_params if sname == "micro_momentum" else dict(STRATEGY_REGISTRY[sname].meta().default_params)
        c = StrategyCore(
            symbol=sym,
            venue="NASDAQ",
            strategy_name=sname,
            display_name=sname,
            params=p,
            bot_config=cfg,
            signal_engine=create_signal_engine(sname, p, cfg.to_session_policy()),
            execution_port=port,
            risk_guard=guard,
        )
        port.register_core(c)
        cores.append(c)

    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    for i in range(5):
        ts = base_ts + timedelta(minutes=i)
        for c in cores:
            bar = BarEvent.from_utc(
                ts_utc=ts, open=5.00, high=5.02, low=4.99, close=5.01,
                volume=1000.0 if i < 4 else 6000.0, bid=5.00, ask=5.01,
                bid_size=900 if i == 4 else 100, ask_size=100, venue="NASDAQ",
            )
            c.on_bar(bar)

    # Cash never negative and every held symbol has a single exclusive lock owner
    snap = adapter.get_account_snapshot()
    assert snap["settled_cash"] >= -1e-6
    assert snap["open_long_market_value"] <= equity * 1.0 + 1e-6
    for sym, pos in adapter.positions.items():
        assert guard.symbol_lock_owner(sym) == pos.strategy

    # EOD flattens all positions cleanly and releases every lock
    eod_ts = datetime(2026, 1, 5, 20, 55, tzinfo=timezone.utc)
    for c in cores:
        c.on_bar(
            BarEvent.from_utc(
                ts_utc=eod_ts, open=5.02, high=5.03, low=5.01, close=5.02,
                volume=1000.0, bid=5.01, ask=5.02, bid_size=200, ask_size=200, venue="NASDAQ",
            )
        )
    assert len(adapter.positions) == 0
    for sym in ("XYZ", "ABC", "LMN"):
        assert guard.symbol_lock_owner(sym) is None
    ledger.close()


def test_fault_injection_stale_crossed_nan_quotes_and_trading_halt_recovery(tmp_path: Path) -> None:
    """Stale, crossed, zero, NaN quotes and multi-minute trading halts never trigger bogus exits; orderly exit resumes."""
    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1, max_quote_age_ms=2000)
    ledger = SettledCashLedger(tmp_path / "fault.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard, starting_equity=2000.0, managed_by_core=True)
    port = PaperExecutionPort(adapter)
    params = {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 4.0, "target_pct": 0.05, "stop_pct": 0.02, "max_hold_bars": 50.0}
    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name="micro_momentum",
        display_name="Micro",
        params=params,
        bot_config=cfg,
        signal_engine=create_signal_engine("micro_momentum", params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
    )
    port.register_core(core)

    t0 = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    for i in range(4):
        ts = t0 + timedelta(minutes=i)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts, open=5.00, high=5.02, low=4.99, close=5.01,
                volume=1000.0 if i < 3 else 5000.0, bid=5.00, ask=5.01,
                bid_size=900 if i == 3 else 100, ask_size=100, venue="NASDAQ",
            )
        )
    assert port.get_open_position_qty("XYZ", "micro_momentum") > 0

    # Inject crossed, zero, NaN quotes during a 10-minute trading halt
    halt_ts = t0 + timedelta(minutes=10)
    for bad_q in (
        QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=5.10, ask=4.90, bid_size=100, ask_size=100, ts_utc=halt_ts),
        QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=0.0, ask=5.00, bid_size=100, ask_size=100, ts_utc=halt_ts),
        QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=float("nan"), ask=5.00, bid_size=100, ask_size=100, ts_utc=halt_ts),
    ):
        port.process_quote(bad_q)
    # Position must remain open — zero bogus exits triggered during halt
    assert port.get_open_position_qty("XYZ", "micro_momentum") > 0

    # Market resumes with valid quote hitting profit target -> orderly exit
    resume_ts = t0 + timedelta(minutes=20)
    port.process_quote(
        QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=5.35, ask=5.36, bid_size=500, ask_size=500, ts_utc=resume_ts)
    )
    assert port.get_open_position_qty("XYZ", "micro_momentum") == 0
    assert guard.symbol_lock_owner("XYZ") is None
    assert any(e.event_type == DecisionEventType.EXIT_PROFIT for e in core.explanations)
    ledger.close()


def test_fault_injection_stage3_schwab_reconciled_disaster_stop_and_poll_fills(tmp_path: Path) -> None:
    """Stage 3 SchwabExecutionPort routes reconciled disaster-stop fills and polled fills back into StrategyCore."""

    class _RaceStopClient:
        def __init__(self) -> None:
            self.placed: list[dict[str, Any]] = []
            self.canceled: list[str] = []
            self.stop_already_filled = False
            self.order_statuses: dict[str, dict[str, Any]] = {}

        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            assert payload.get("orderType") != "MARKET"
            oid = f"brk-{len(self.placed) + 1}"
            self.placed.append({"order_id": oid, **payload})
            if payload.get("orderType") == "STOP_LIMIT":
                self.order_statuses[oid] = {"order_id": oid, "status": "WORKING", "filled_qty": 0}
                return {"order_id": oid, "status": "WORKING"}
            # Initial BUY rests WORKING so poll_open_orders exercises asynchronous partial + final fills
            self.order_statuses[oid] = {"order_id": oid, "status": "WORKING", "filled_qty": 0}
            return {"order_id": oid, "status": "WORKING"}

        def cancel_order(self, order_id: str) -> None:
            if self.stop_already_filled:
                raise RuntimeError("Stop already filled at exchange")
            self.canceled.append(order_id)

        def get_order(self, order_id: str) -> dict[str, Any]:
            return dict(self.order_statuses[order_id])

        def get_positions(self) -> list[dict[str, Any]]:
            return []

        def get_balances(self) -> dict[str, float]:
            return {"settled_cash": 2000.0, "equity": 2000.0}

        def get_open_orders(self) -> list[dict[str, Any]]:
            return []

    cfg = BotConfig(stage=TradingStage.LIVE, disaster_stop_pct=0.05)
    ledger = SettledCashLedger(tmp_path / "s3_fault.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    store = ExplanationStore(tmp_path / "s3_fault_exp.db", tmp_path / "s3_fault_exp.jsonl")
    client = _RaceStopClient()
    adapter = SchwabLiveAdapter(
        cfg,
        ledger,
        guard,
        client=client,
        env={"LIVE_TRADING_CONFIRMED": "true"},
        paper_graduated=True,
        explanation_store=store,
        managed_by_core=True,
    )
    port = SchwabExecutionPort(adapter)
    params = {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 4.0, "target_pct": 0.05, "stop_pct": 0.01, "max_hold_bars": 50.0}
    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name="micro_momentum",
        display_name="Micro",
        params=params,
        bot_config=cfg,
        signal_engine=create_signal_engine("micro_momentum", params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
        explanation_store=store,
    )
    port.register_core(core)

    t0 = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    for i in range(4):
        ts = t0 + timedelta(minutes=i)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts, open=5.00, high=5.02, low=4.99, close=5.01,
                volume=1000.0 if i < 3 else 5000.0, bid=5.00, ask=5.01,
                bid_size=900 if i == 3 else 100, ask_size=100, venue="NASDAQ",
            )
        )
    buy_oid = client.placed[0]["order_id"]
    qty = int(client.placed[0]["orderLegCollection"][0]["quantity"])

    # Poll delivers partial (40%) then final (100%) BUY fill -> disaster stop updated to full qty
    part = max(1, (qty * 40) // 100)
    client.order_statuses[buy_oid] = {"order_id": buy_oid, "status": "PARTIALLY_FILLED", "filled_qty": part, "avg_fill_price": 5.01}
    assert port.poll_open_orders(t0 + timedelta(minutes=4)) == 1
    assert "XYZ" in adapter._active_disaster_stops
    client.order_statuses[buy_oid] = {"order_id": buy_oid, "status": "FILLED", "filled_qty": qty, "avg_fill_price": 5.01}
    assert port.poll_open_orders(t0 + timedelta(minutes=5)) == 1
    assert port.get_open_position_qty("XYZ", "micro_momentum") == qty

    # Now simulate disaster stop ALREADY FILLED at exchange right as StrategyCore tries to exit at EOD!
    stop_oid = adapter._active_disaster_stops["XYZ"]
    client.stop_already_filled = True
    client.order_statuses[stop_oid] = {"order_id": stop_oid, "status": "FILLED", "filled_qty": qty, "avg_fill_price": 4.76}

    eod_ts = datetime(2026, 1, 5, 20, 55, tzinfo=timezone.utc)
    core.on_bar(
        BarEvent.from_utc(
            ts_utc=eod_ts, open=4.75, high=4.77, low=4.74, close=4.75,
            volume=1000.0, bid=4.75, ask=4.76, bid_size=100, ask_size=100, venue="NASDAQ",
        )
    )
    # Reconciled disaster stop fill routed into StrategyCore -> position flat, lock released, T+1 proceeds credited!
    assert port.get_open_position_qty("XYZ", "micro_momentum") == 0
    assert guard.symbol_lock_owner("XYZ") is None
    assert ledger.available_settled_cash(date(2026, 1, 6)) > 1900.0  # settled T+1 next day
    assert all(p.get("orderType") != "MARKET" for p in client.placed)
    ledger.close()
    store.close()


def test_fault_injection_overnight_24_5_session_and_kill_switch_recovery(tmp_path: Path) -> None:
    """24/5 overnight session enters at 22:00 ET, holds past midnight, and flattens on Friday 19:55 ET; kill switch blocks restart until reset."""
    cfg = BotConfig(
        mode=AccountMode.OPTION_A_CASH_T1,
        session_mode=SessionMode.CONTINUOUS_24_5,
        entry_start_et="20:00",
        entry_end_et="04:00",
        flatten_et=None,
        weekend_flatten_et="19:55",
        vwap_reset_et="09:30",
        order_session="SEAMLESS",
    )
    ledger = SettledCashLedger(tmp_path / "overnight.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard, starting_equity=2000.0, managed_by_core=True)
    port = PaperExecutionPort(adapter)
    params = {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 4.0, "target_pct": 0.10, "stop_pct": 0.05, "max_hold_bars": 500.0}
    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name="micro_momentum",
        display_name="Micro",
        params=params,
        bot_config=cfg,
        signal_engine=create_signal_engine("micro_momentum", params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
    )
    port.register_core(core)

    # Monday 22:00 ET = Tuesday 03:00 UTC in January
    mon_night_utc = datetime(2026, 1, 6, 3, 0, tzinfo=timezone.utc)
    for i in range(4):
        ts = mon_night_utc + timedelta(minutes=i)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts, open=5.00, high=5.02, low=4.99, close=5.01,
                volume=1000.0 if i < 3 else 5000.0, bid=5.00, ask=5.01,
                bid_size=900 if i == 3 else 100, ask_size=100, venue="NASDAQ",
            )
        )
    assert port.get_open_position_qty("XYZ", "micro_momentum") > 0

    # Tuesday 15:55 ET does NOT flatten in 24/5 mode!
    tue_1555_utc = datetime(2026, 1, 6, 20, 55, tzinfo=timezone.utc)
    core.on_bar(
        BarEvent.from_utc(
            ts_utc=tue_1555_utc, open=5.01, high=5.02, low=5.00, close=5.01,
            volume=1000.0, bid=5.00, ask=5.01, bid_size=100, ask_size=100, venue="NASDAQ",
        )
    )
    assert port.get_open_position_qty("XYZ", "micro_momentum") > 0

    # Friday 19:55 ET = Saturday 00:55 UTC triggers weekend flatten!
    fri_1955_utc = datetime(2026, 1, 10, 0, 55, tzinfo=timezone.utc)
    core.on_bar(
        BarEvent.from_utc(
            ts_utc=fri_1955_utc, open=5.05, high=5.06, low=5.04, close=5.05,
            volume=1000.0, bid=5.04, ask=5.05, bid_size=100, ask_size=100, venue="NASDAQ",
        )
    )
    assert port.get_open_position_qty("XYZ", "micro_momentum") == 0
    ledger.close()

    # Kill switch durability + recovery via CLI
    ks_dir = tmp_path / "ks_cli"
    assert cli_main(["kill", "--target", "paper", "--data-dir", str(ks_dir)]) == 0
    assert cli_main(["paper", "--days", "1", "--data-dir", str(ks_dir)]) == 1
    assert cli_main(["kill", "--reset", "--data-dir", str(ks_dir)]) == 0
    assert cli_main(["paper", "--days", "1", "--data-dir", str(ks_dir)]) == 0
