import ast
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import warnings
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import LatencyModel
from nautilus_trader.config import LoggingConfig, RiskEngineConfig
from nautilus_trader.core.uuid import UUID4
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide, TimeInForce
from nautilus_trader.model.events import OrderDenied
from nautilus_trader.model.identifiers import (
    ClientOrderId,
    InstrumentId,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)
from nautilus_trader.model.instruments import Equity
from nautilus_trader.model.objects import Money, Price, Quantity

from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.explainability.models import DecisionEventType, ExplanationStore
from schwab_bot.strategies import (
    STRATEGY_REGISTRY,
    BaseExplainableStrategy,
    ExplainableStrategyConfig,
    SignalDecision,
    StrategyMeta,
)

FORBIDDEN_IMPORTS = {"schwab", "polygon", "httpx", "requests", "urllib"}
ET_TZ = ZoneInfo("America/New_York")


def test_all_four_strategies_registered_with_plain_english_guides_and_signals(tmp_path: Path):
    assert set(STRATEGY_REGISTRY) == {
        "vwap_pullback",
        "orb_breakout",
        "rsi_bb_reversion",
        "micro_momentum",
    }
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture(
        "XYZ", "NASDAQ", weeks=2, seed=7
    )
    et_times = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(ET_TZ).dt.time

    for name, cls in STRATEGY_REGISTRY.items():
        assert issubclass(cls, BaseExplainableStrategy)
        meta = cls.meta()
        assert isinstance(meta, StrategyMeta)
        assert meta.name == name
        assert len(meta.plain_english_guide) > 40
        assert len(meta.param_grid) >= 2

        sig_df = cls.evaluate_signals_df(df, meta.default_params)
        assert {
            "enter_long",
            "exit_long",
            "reason",
            "target_move_per_share",
            "stop_pct",
        } <= set(sig_df.columns)
        assert sig_df["enter_long"].dtype == bool
        assert sig_df["exit_long"].dtype == bool
        assert sig_df["enter_long"].any(), f"{name} produced zero entry signals on fixture"
        assert sig_df["exit_long"].any(), f"{name} produced zero exit signals on fixture"
        # Entries must never fire at or after 15:55 ET.
        assert not sig_df.loc[et_times >= time(15, 55), "enter_long"].any()


def test_strategy_modules_never_import_broker_or_http_libraries():
    strat_dir = Path(__file__).resolve().parents[1] / "src" / "schwab_bot" / "strategies"
    py_files = list(strat_dir.glob("*.py"))
    assert py_files, f"No python files found under {strat_dir}"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS


def _build_backtest_data(
    instrument_id: InstrumentId,
    bar_type: BarType,
    rows: list[dict],
) -> list[QuoteTick | Bar]:
    items: list[QuoteTick | Bar] = []
    for row in rows:
        ts_ns = int(row["ts_utc"].timestamp() * 1_000_000_000)
        # Emit L1 quote 1ms prior to bar close so quote snapshot is fresh (<5000ms).
        quote_ns = ts_ns - 1_000_000
        items.append(
            QuoteTick(
                instrument_id=instrument_id,
                bid_price=Price.from_str(f"{row['bid']:.2f}"),
                ask_price=Price.from_str(f"{row['ask']:.2f}"),
                bid_size=Quantity.from_int(int(row["bid_size"])),
                ask_size=Quantity.from_int(int(row["ask_size"])),
                ts_event=quote_ns,
                ts_init=quote_ns,
            )
        )
        items.append(
            Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{row['open']:.2f}"),
                high=Price.from_str(f"{row['high']:.2f}"),
                low=Price.from_str(f"{row['low']:.2f}"),
                close=Price.from_str(f"{row['close']:.2f}"),
                volume=Quantity.from_int(int(row["volume"])),
                ts_event=ts_ns,
                ts_init=ts_ns,
            )
        )
    return items


def _run_backtest(
    strategy: BaseExplainableStrategy,
    symbol: str,
    venue: str,
    starting_cash: float,
    rows: list[dict],
    account_type: AccountType = AccountType.CASH,
) -> InstrumentId:
    inst_id = InstrumentId.from_str(f"{symbol}.{venue}")
    bar_type = BarType.from_str(f"{symbol}.{venue}-1-MINUTE-LAST-EXTERNAL")
    engine = BacktestEngine(
        config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True))
    )
    engine.add_venue(
        venue=Venue(venue),
        oms_type=OmsType.NETTING,
        account_type=account_type,
        base_currency=USD,
        starting_balances=[Money(starting_cash, USD)],
        allow_cash_borrowing=False,
        bar_execution=False,
    )
    engine.add_instrument(
        Equity(
            instrument_id=inst_id,
            raw_symbol=Symbol(symbol),
            currency=USD,
            price_precision=2,
            price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(1),
            ts_event=0,
            ts_init=0,
        )
    )
    engine.add_data(_build_backtest_data(inst_id, bar_type, rows))
    engine.add_strategy(strategy)

    # NautilusTrader 1.231.0 internally invokes pd.Timestamp.utcnow() under pandas 3.x.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Timestamp\.utcnow is deprecated",
            category=Warning,
        )
        engine.run()
    return inst_id


def test_nautilus_backtest_engine_smoke_eod_flat_latency_and_explanations(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "ledger.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "exp.db", tmp_path / "exp.jsonl")

    strategy = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={
                "min_imbalance": 0.25,
                "min_vol_burst": 1.6,
                "vol_window": 5.0,
                "target_pct": 0.05,  # Wide target so position stays open until 15:55 ET EOD exit
                "stop_pct": 0.05,
                "max_hold_bars": 500.0,
            },
            eod_flat_et="15:55",
            max_exit_slippage_pct=0.005,
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )

    # 2026-11-10 is EST (UTC-5): 15:48-15:56 ET => 20:48-20:56 UTC
    base_utc = datetime(2026, 11, 10, 20, 48, tzinfo=timezone.utc)
    rows = [
        {
            "ts_utc": base_utc + timedelta(minutes=i),
            "open": 6.80,
            "high": 6.84 if i == 5 else 6.82,
            "low": 6.79,
            "close": 6.83 if i == 5 else 6.81,
            "volume": 9000 if i == 5 else 1500,
            "bid": 6.82 if i == 5 else 6.80,
            "ask": 6.83 if i == 5 else 6.82,
            "bid_size": 1500 if i == 5 else 500,
            "ask_size": 300 if i == 5 else 500,
        }
        for i in range(9)
    ]

    inst_id = _run_backtest(strategy, "XYZ", "NASDAQ", 2000.0, rows)
    assert strategy.cache.positions_open_count(instrument_id=inst_id) == 0
    assert strategy.cache.positions_closed_count(instrument_id=inst_id) >= 1

    explanations = store.query(symbol="XYZ")
    event_types = {e.event_type for e in explanations}
    assert DecisionEventType.ENTRY_FILLED in event_types
    assert DecisionEventType.EXIT_EOD in event_types
    assert all(len(e.narrative) > 20 for e in explanations)

    assert len(strategy.latency_records) >= 2
    for rec in strategy.latency_records:
        assert 0 < rec.ts_quote_recv_ns <= rec.ts_signal_ns <= rec.ts_order_emit_ns
        assert rec.ts_broker_ack_ns is not None and rec.ts_broker_ack_ns >= rec.ts_order_emit_ns
        assert rec.internal_engine_us >= 0.0


def test_strategy_logs_skipped_events_when_symbol_locked_or_cost_gate_fails(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "l2.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "exp2.db", tmp_path / "exp2.jsonl")

    # Lock XYZ to a competing strategy before running micro_momentum on XYZ.NASDAQ
    assert guard.acquire_symbol_lock("XYZ", "vwap_pullback") is True
    strategy = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 5.0},
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )

    base_utc = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    rows = [
        {
            "ts_utc": base_utc + timedelta(minutes=i),
            "open": 6.80,
            "high": 6.84 if i == 5 else 6.82,
            "low": 6.79,
            "close": 6.83 if i == 5 else 6.81,
            "volume": 9000 if i == 5 else 1500,
            "bid": 6.82,
            "ask": 6.83,
            "bid_size": 1500 if i == 5 else 500,
            "ask_size": 300 if i == 5 else 500,
        }
        for i in range(6)
    ]
    inst_id = _run_backtest(strategy, "XYZ", "NASDAQ", 2000.0, rows)
    events = store.query(symbol="XYZ")
    assert any(e.event_type == DecisionEventType.SKIPPED_SYMBOL_LOCK for e in events)
    assert strategy.cache.positions_total_count(instrument_id=inst_id) == 0

    # Verify OTC cost-gate rejection when $6.95 commission crushes target move
    otc_ledger = SettledCashLedger(tmp_path / "otc.db", initial_settled_cash=2000.0)
    otc_guard = RiskGuard(cfg, otc_ledger, start_of_day_equity=2000.0)
    otc_store = ExplanationStore(tmp_path / "otc_exp.db", tmp_path / "otc_exp.jsonl")
    otc_strat = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="ABC.OTC",
            bar_type="ABC.OTC-1-MINUTE-LAST-EXTERNAL",
            venue="OTC",
            params={"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 5.0, "target_pct": 0.008},
        ),
        bot_config=cfg,
        risk_guard=otc_guard,
        explanation_store=otc_store,
    )
    otc_inst_id = _run_backtest(otc_strat, "ABC", "OTC", 2000.0, rows)
    otc_events = otc_store.query(symbol="ABC")
    assert any(e.event_type == DecisionEventType.SKIPPED_COST_GATE for e in otc_events)
    assert otc_strat.cache.positions_total_count(instrument_id=otc_inst_id) == 0

    sig = SignalDecision(
        action="ENTER_LONG",
        limit_price=6.83,
        target_move_per_share=0.10,
        stop_price=6.78,
        reason_summary="L1 imbalance surge",
        indicators={"imbalance": 0.67},
    )
    assert sig.action == "ENTER_LONG"


def test_option_a_t1_cash_lockout_and_option_b_trailing_stop_recycling(tmp_path: Path):
    cfg = BotConfig()
    # Option A with $250 settled cash -> 1 slot; after selling, proceeds are T+1 unsettled so 2nd entry skips
    ledger_a = SettledCashLedger(tmp_path / "a.db", initial_settled_cash=250.0)
    guard_a = RiskGuard(cfg, ledger_a, start_of_day_equity=250.0)
    store_a = ExplanationStore(tmp_path / "a_exp.db", tmp_path / "a_exp.jsonl")
    strat_a = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 4.0, "target_pct": 0.008},
        ),
        bot_config=cfg,
        risk_guard=guard_a,
        explanation_store=store_a,
    )
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)  # 10:00 ET
    rows_a: list[dict] = []
    for i in range(12):
        ts = t0 + timedelta(minutes=i)
        if i in (4, 9):
            rows_a.append({
                "ts_utc": ts, "open": 6.80, "high": 6.84, "low": 6.79, "close": 6.83,
                "volume": 9000, "bid": 6.82, "ask": 6.83, "bid_size": 1500, "ask_size": 300,
            })
        elif i == 5:
            rows_a.append({
                "ts_utc": ts, "open": 6.83, "high": 6.92, "low": 6.83, "close": 6.90,
                "volume": 1200, "bid": 6.90, "ask": 6.91, "bid_size": 500, "ask_size": 500,
            })
        else:
            rows_a.append({
                "ts_utc": ts, "open": 6.80, "high": 6.82, "low": 6.79, "close": 6.81,
                "volume": 1200, "bid": 6.80, "ask": 6.82, "bid_size": 500, "ask_size": 500,
            })
    _run_backtest(strat_a, "XYZ", "NASDAQ", 250.0, rows_a)

    types_a = {e.event_type for e in store_a.query(symbol="XYZ")}
    assert DecisionEventType.ENTRY_FILLED in types_a
    assert DecisionEventType.EXIT_PROFIT in types_a
    assert DecisionEventType.SKIPPED_T1_CASH in types_a

    # Option B + OrbBreakout trailing stop: verify settled_cash ledger untouched and trailing stop fires
    ledger_b = SettledCashLedger(tmp_path / "b.db", initial_settled_cash=26000.0)
    guard_b = RiskGuard(cfg, ledger_b, start_of_day_equity=26000.0)
    guard_b.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=26000.0, is_margin_approved=True)
    store_b = ExplanationStore(tmp_path / "b_exp.db", tmp_path / "b_exp.jsonl")
    strat_b = STRATEGY_REGISTRY["orb_breakout"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"orb_minutes": 5.0, "min_rvol": 1.3, "trailing_stop_pct": 0.01, "target_pct": 0.10},
        ),
        bot_config=cfg,
        risk_guard=guard_b,
        explanation_store=store_b,
    )
    t_open = datetime(2026, 11, 10, 14, 30, tzinfo=timezone.utc)  # 09:30 ET
    orb_rows: list[dict] = []
    for m in range(9):
        ts = t_open + timedelta(minutes=m)
        if m < 5:
            orb_rows.append({
                "ts_utc": ts, "open": 6.80, "high": 6.85, "low": 6.79, "close": 6.82,
                "volume": 1000, "bid": 6.81, "ask": 6.83, "bid_size": 500, "ask_size": 500,
            })
        elif m == 5:
            orb_rows.append({
                "ts_utc": ts, "open": 6.83, "high": 6.91, "low": 6.83, "close": 6.89,
                "volume": 5000, "bid": 6.88, "ask": 6.90, "bid_size": 800, "ask_size": 400,
            })
        elif m == 6:
            orb_rows.append({
                "ts_utc": ts, "open": 6.90, "high": 7.20, "low": 6.90, "close": 7.18,
                "volume": 2000, "bid": 7.17, "ask": 7.19, "bid_size": 500, "ask_size": 500,
            })
        else:
            orb_rows.append({
                "ts_utc": ts, "open": 7.18, "high": 7.18, "low": 7.04, "close": 7.05,
                "volume": 1500, "bid": 7.05, "ask": 7.07, "bid_size": 500, "ask_size": 500,
            })
    inst_id_b = _run_backtest(
        strat_b, "XYZ", "NASDAQ", 26000.0, orb_rows, account_type=AccountType.MARGIN
    )

    events_b = store_b.query(symbol="XYZ")
    types_b = {e.event_type for e in events_b}
    assert DecisionEventType.ENTRY_FILLED in types_b
    assert DecisionEventType.EXIT_STOP in types_b
    assert strat_b.cache.positions_open_count(instrument_id=inst_id_b) == 0
    assert ledger_b.available_settled_cash(t_open.date()) == pytest.approx(26000.0)


def test_option_b_margin_account_equity_not_double_counted_and_enforces_1x_cap(tmp_path: Path):
    cfg = BotConfig(target_slots=2)
    ledger = SettledCashLedger(tmp_path / "optb_eq.db", initial_settled_cash=26000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=26000.0)
    guard.set_mode(
        AccountMode.OPTION_B_HIGH_TURNOVER_1X,
        verified_equity=26000.0,
        is_margin_approved=True,
    )
    store = ExplanationStore(tmp_path / "optb_eq_exp.db", tmp_path / "optb_eq_exp.jsonl")

    strat_xyz = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={
                "min_imbalance": 0.25,
                "min_vol_burst": 1.6,
                "vol_window": 4.0,
                "target_pct": 0.20,
                "stop_pct": 0.20,
                "max_hold_bars": 500.0,
            },
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )
    strat_abc = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="ABC.NASDAQ",
            bar_type="ABC.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={
                "min_imbalance": 0.25,
                "min_vol_burst": 1.6,
                "vol_window": 4.0,
                "target_pct": 0.20,
                "stop_pct": 0.20,
                "max_hold_bars": 500.0,
            },
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )

    eng = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng.add_venue(
        venue=Venue("NASDAQ"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(26000.0, USD)],
        allow_cash_borrowing=False,
        bar_execution=False,
    )
    xyz_id = InstrumentId.from_str("XYZ.NASDAQ")
    abc_id = InstrumentId.from_str("ABC.NASDAQ")
    xyz_bt = BarType.from_str("XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    abc_bt = BarType.from_str("ABC.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    for iid, sym in ((xyz_id, "XYZ"), (abc_id, "ABC")):
        eng.add_instrument(
            Equity(
                instrument_id=iid,
                raw_symbol=Symbol(sym),
                currency=USD,
                price_precision=2,
                price_increment=Price.from_str("0.01"),
                lot_size=Quantity.from_int(1),
                ts_event=0,
                ts_init=0,
            )
        )

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    xyz_rows = [
        {
            "ts_utc": t0 + timedelta(minutes=i),
            "open": 6.84,
            "high": 6.86 if i == 4 else 7.01,
            "low": 6.83,
            "close": 6.85 if i == 4 else (7.00 if i == 5 else 6.84),
            "volume": 9000 if i == 4 else 1200,
            "bid": 6.99 if i == 5 else 6.84,
            "ask": 7.01 if i == 5 else 6.85,
            "bid_size": 1500 if i == 4 else 500,
            "ask_size": 300 if i == 4 else 500,
        }
        for i in range(6)
    ]
    # Second symbol opens at 6.85 and moves to 7.20 mid so cached quote mark pricing is exercised
    abc_rows = [
        {
            "ts_utc": t0 + timedelta(minutes=i),
            "open": 6.84,
            "high": 7.21 if i == 5 else 6.86,
            "low": 6.83,
            "close": 6.85 if i == 4 else (7.20 if i == 5 else 6.84),
            "volume": 9000 if i == 4 else 1200,
            "bid": 7.19 if i == 5 else 6.84,
            "ask": 7.21 if i == 5 else 6.85,
            "bid_size": 1500 if i == 4 else 500,
            "ask_size": 300 if i == 4 else 500,
        }
        for i in range(6)
    ]
    eng.add_data(_build_backtest_data(xyz_id, xyz_bt, xyz_rows) + _build_backtest_data(abc_id, abc_bt, abc_rows))
    eng.add_strategy(strat_xyz)
    eng.add_strategy(strat_abc)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng.run()

    assert strat_xyz.cache.positions_open_count(instrument_id=xyz_id) == 1
    assert strat_abc.cache.positions_open_count(instrument_id=abc_id) == 1
    xyz_qty = int(strat_xyz.cache.positions_open(instrument_id=xyz_id)[0].quantity)
    abc_qty = int(strat_abc.cache.positions_open(instrument_id=abc_id)[0].quantity)

    live_xyz_quote = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.99, ask=7.01, bid_size=500, ask_size=500, ts_utc=t0 + timedelta(minutes=5)
    )
    equity, open_val, _ = strat_xyz._current_equity_and_exposure(live_xyz_quote)
    expected_open_val = xyz_qty * 7.00 + abc_qty * 7.20
    expected_equity = 26000.0 + xyz_qty * (7.00 - 6.85) + abc_qty * (7.20 - 6.85)
    assert open_val == pytest.approx(expected_open_val)
    assert equity == pytest.approx(expected_equity)

    # Attempt an order exceeding 1.0x true equity (~26.3k) while still below buggy double-counted equity (~36.9k)
    excess_decision = guard.evaluate_entry(
        intent=OrderIntent(
            order_id="over-1x",
            symbol="NEW",
            strategy="vwap_pullback",
            side="BUY",
            shares=2500,
            limit_price=6.50,
            target_move_per_share=0.20,
            quote=QuoteSnapshot(
                symbol="NEW", venue="NASDAQ", bid=6.49, ask=6.50, bid_size=500, ask_size=500, ts_utc=t0 + timedelta(minutes=5)
            ),
            now_utc=t0 + timedelta(minutes=5),
        ),
        current_equity=equity,
        open_long_market_value=open_val,
        open_buy_reserves=0.0,
    )
    assert excess_decision.allowed is False
    assert excess_decision.event_type == DecisionEventType.SKIPPED_RISK_LIMIT


def test_orb_breakout_uses_true_opening_range_max_and_no_cross_day_bfill():
    # Day 1 has pre-open 09:29 ET, then 5m ORB where bar 09:30 is high 7.10 and 09:31-09:34 are 6.85
    day1_pre = datetime(2026, 11, 10, 14, 29, tzinfo=timezone.utc)  # 09:29 ET
    day2_pre = datetime(2026, 11, 11, 14, 29, tzinfo=timezone.utc)  # 09:29 ET
    rows = [
        {"ts_utc": day1_pre, "open": 6.80, "high": 6.82, "low": 6.79, "close": 6.81, "volume": 1000},
        # 09:30 ET: high 7.10 (true opening range max)
        {"ts_utc": day1_pre + timedelta(minutes=1), "open": 6.82, "high": 7.10, "low": 6.81, "close": 6.84, "volume": 1200},
        {"ts_utc": day1_pre + timedelta(minutes=2), "open": 6.84, "high": 6.85, "low": 6.82, "close": 6.83, "volume": 1000},
        {"ts_utc": day1_pre + timedelta(minutes=3), "open": 6.83, "high": 6.85, "low": 6.81, "close": 6.82, "volume": 1000},
        {"ts_utc": day1_pre + timedelta(minutes=4), "open": 6.82, "high": 6.85, "low": 6.80, "close": 6.83, "volume": 1000},
        {"ts_utc": day1_pre + timedelta(minutes=5), "open": 6.83, "high": 6.85, "low": 6.81, "close": 6.84, "volume": 1000},
        # 09:35 ET (post-ORB): close 6.95 is above bar 5 high (6.85) but BELOW true ORB max (7.10) -> NO breakout
        {"ts_utc": day1_pre + timedelta(minutes=6), "open": 6.84, "high": 6.96, "low": 6.84, "close": 6.95, "volume": 5000},
        # 09:36 ET: close 7.15 breaks true ORB max (7.10) with high RVOL -> MUST break out
        {"ts_utc": day1_pre + timedelta(minutes=7), "open": 6.95, "high": 7.16, "low": 6.95, "close": 7.15, "volume": 6000},
        # Day 2 pre-open 09:29 ET before Day 2 ORB high 7.50 -> must stay NaN (no backward bfill)
        {"ts_utc": day2_pre, "open": 7.20, "high": 7.22, "low": 7.18, "close": 7.20, "volume": 1000},
        {"ts_utc": day2_pre + timedelta(minutes=1), "open": 7.20, "high": 7.50, "low": 7.19, "close": 7.30, "volume": 1500},
    ]
    df = pd.DataFrame(rows)
    sig_df = STRATEGY_REGISTRY["orb_breakout"].evaluate_signals_df(
        df, {"orb_minutes": 5.0, "min_rvol": 1.3, "trailing_stop_pct": 0.01}
    )

    assert pd.isna(sig_df.loc[0, "orb_high"])
    assert pd.isna(sig_df.loc[8, "orb_high"])
    assert sig_df.loc[6, "orb_high"] == pytest.approx(7.10)
    assert bool(sig_df.loc[6, "enter_long"]) is False
    assert bool(sig_df.loc[7, "enter_long"]) is True


def test_enforce_eod_flat_cancels_and_reprices_stale_unfilled_exit_limit(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "eod_rep.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "eod_rep_exp.db", tmp_path / "eod_rep_exp.jsonl")

    class StaleExitStrategy(STRATEGY_REGISTRY["micro_momentum"]):
        def on_bar(self, bar: Bar) -> None:
            super().on_bar(bar)
            bar_et = self._ns_to_utc(int(bar.ts_event)).astimezone(ET_TZ).time()
            # Before 15:55 ET, leave a stale passive SELL limit at $7.10 unfilled
            if bar_et == time(15, 53) and self._open_position_qty() > 0 and not self._has_open_orders():
                stale_sell = self.order_factory.limit(
                    instrument_id=self.instrument_id,
                    order_side=OrderSide.SELL,
                    quantity=self._make_qty(self._open_position_qty()),
                    price=self._make_price(7.10),
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
                self._pending_exit_order_id = str(stale_sell.client_order_id)
                self._pending_exit_event_type = DecisionEventType.EXIT_PROFIT
                self.submit_order(stale_sell)

    strategy = StaleExitStrategy(
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={
                "min_imbalance": 0.25,
                "min_vol_burst": 1.6,
                "vol_window": 4.0,
                "target_pct": 0.05,
                "stop_pct": 0.05,
                "max_hold_bars": 500.0,
            },
            eod_flat_et="15:55",
            max_exit_slippage_pct=0.005,
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )
    base_utc = datetime(2026, 11, 10, 20, 48, tzinfo=timezone.utc)  # 15:48 ET
    rows = [
        {
            "ts_utc": base_utc + timedelta(minutes=i),
            "open": 6.80,
            "high": 6.84 if i == 4 else 6.82,
            "low": 6.79,
            "close": 6.83 if i == 4 else 6.81,
            "volume": 9000 if i == 4 else 1200,
            "bid": 6.82 if i == 4 else 6.80,
            "ask": 6.83 if i == 4 else 6.82,
            "bid_size": 1500 if i == 4 else 500,
            "ask_size": 300 if i == 4 else 500,
        }
        for i in range(9)  # 15:48..15:56 ET
    ]
    inst_id = _run_backtest(strategy, "XYZ", "NASDAQ", 2000.0, rows)

    assert strategy.cache.positions_open_count(instrument_id=inst_id) == 0
    assert strategy.cache.orders_open_count(instrument_id=inst_id) == 0
    events = store.query(symbol="XYZ")
    assert {e.event_type for e in events} >= {DecisionEventType.ENTRY_FILLED, DecisionEventType.EXIT_EOD}


def test_on_order_denied_releases_reservation_symbol_lock_and_pending_exit(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "denied.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "denied_exp.db", tmp_path / "denied_exp.jsonl")

    strategy = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 4.0},
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )
    inst_id = InstrumentId.from_str("XYZ.NASDAQ")
    bar_type = BarType.from_str("XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    eng = BacktestEngine(
        config=BacktestEngineConfig(
            logging=LoggingConfig(bypass_logging=True),
            risk_engine=RiskEngineConfig(max_notional_per_order={"XYZ.NASDAQ": 50}),
        )
    )
    eng.add_venue(
        venue=Venue("NASDAQ"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=USD,
        starting_balances=[Money(2000.0, USD)],
        allow_cash_borrowing=False,
        bar_execution=False,
    )
    eng.add_instrument(
        Equity(
            instrument_id=inst_id,
            raw_symbol=Symbol("XYZ"),
            currency=USD,
            price_precision=2,
            price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(1),
            ts_event=0,
            ts_init=0,
        )
    )
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    rows = [
        {
            "ts_utc": t0 + timedelta(minutes=i),
            "open": 6.80,
            "high": 6.84 if i == 4 else 6.82,
            "low": 6.79,
            "close": 6.83 if i == 4 else 6.81,
            "volume": 9000 if i == 4 else 1200,
            "bid": 6.82,
            "ask": 6.83,
            "bid_size": 1500 if i == 4 else 500,
            "ask_size": 300 if i == 4 else 500,
        }
        for i in range(6)
    ]
    eng.add_data(_build_backtest_data(inst_id, bar_type, rows))
    eng.add_strategy(strategy)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng.run()

    assert strategy._pending_entry_order_id is None
    assert ledger.available_settled_cash(t0.date()) == pytest.approx(2000.0)
    assert guard.acquire_symbol_lock("XYZ", "competing_strategy") is True
    assert any(e.event_type == DecisionEventType.SKIPPED_RISK_LIMIT for e in store.query(symbol="XYZ"))

    # Also verify OrderDenied clears pending exit tracking cleanly
    strategy._pending_exit_order_id = "exit-denied-1"
    strategy._pending_exit_event_type = DecisionEventType.EXIT_EOD
    strategy.on_order_denied(
        OrderDenied(
            trader_id=TraderId("TRADER-001"),
            strategy_id=StrategyId("MicroMomentumStrategy-000"),
            instrument_id=inst_id,
            client_order_id=ClientOrderId("exit-denied-1"),
            reason="EXCEEDED_RATE_LIMIT",
            event_id=UUID4(),
            ts_init=1,
        )
    )
    assert strategy._pending_exit_order_id is None
    assert strategy._pending_exit_event_type is None


def test_open_reserves_includes_inflight_buy_orders_without_double_counting(
    tmp_path: Path,
):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "inf.db", initial_settled_cash=26000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=26000.0)
    observed: list[tuple[int, int, float]] = []

    class InflightProbeStrategy(STRATEGY_REGISTRY["micro_momentum"]):
        def on_quote_tick(self, tick: QuoteTick) -> None:
            super().on_quote_tick(tick)
            ts_utc = self._ns_to_utc(int(tick.ts_event))
            if ts_utc.second == 0:
                self.order_a = self.order_factory.limit(
                    instrument_id=self.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=self._make_qty(100),
                    price=self._make_price(6.80),
                    time_in_force=TimeInForce.GTC,
                )
                self.submit_order(self.order_a)
            elif ts_utc.second == 10:
                self.order_b = self.order_factory.limit(
                    instrument_id=self.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=self._make_qty(50),
                    price=self._make_price(6.79),
                    time_in_force=TimeInForce.GTC,
                )
                self.submit_order(self.order_b)
                quote = self._last_quote
                assert quote is not None
                _, _, open_res = self._current_equity_and_exposure(quote)
                observed.append(
                    (len(self.cache.orders_open()), len(self.cache.orders_inflight()), open_res)
                )

    strategy = InflightProbeStrategy(
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
        ),
        bot_config=cfg,
        risk_guard=guard,
    )
    inst_id = InstrumentId.from_str("XYZ.NASDAQ")
    eng = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng.add_venue(
        venue=Venue("NASDAQ"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=USD,
        starting_balances=[Money(26000.0, USD)],
        allow_cash_borrowing=False,
        bar_execution=False,
        latency_model=LatencyModel(base_latency_nanos=2_000_000_000),
    )
    eng.add_instrument(
        Equity(
            instrument_id=inst_id,
            raw_symbol=Symbol("XYZ"),
            currency=USD,
            price_precision=2,
            price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(1),
            ts_event=0,
            ts_init=0,
        )
    )
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_ns_1 = int(t0.timestamp() * 1_000_000_000)
    q_ns_mid = int((t0 + timedelta(seconds=5)).timestamp() * 1_000_000_000)
    q_ns_2 = int((t0 + timedelta(seconds=10)).timestamp() * 1_000_000_000)
    eng.add_data(
        [
            QuoteTick(
                instrument_id=inst_id,
                bid_price=Price.from_str("6.83"),
                ask_price=Price.from_str("6.85"),
                bid_size=Quantity.from_int(500),
                ask_size=Quantity.from_int(500),
                ts_event=q_ns_1,
                ts_init=q_ns_1,
            ),
            QuoteTick(
                instrument_id=inst_id,
                bid_price=Price.from_str("6.83"),
                ask_price=Price.from_str("6.85"),
                bid_size=Quantity.from_int(500),
                ask_size=Quantity.from_int(500),
                ts_event=q_ns_mid,
                ts_init=q_ns_mid,
            ),
            QuoteTick(
                instrument_id=inst_id,
                bid_price=Price.from_str("6.83"),
                ask_price=Price.from_str("6.85"),
                bid_size=Quantity.from_int(500),
                ask_size=Quantity.from_int(500),
                ts_event=q_ns_2,
                ts_init=q_ns_2,
            ),
        ]
    )
    eng.add_strategy(strategy)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng.run()

    assert observed == [(1, 1, pytest.approx(1019.50))]
    # Deduplication check: if the same order appears in both collections, count once
    from schwab_bot.strategies.base import compute_open_buy_reserves

    assert compute_open_buy_reserves([strategy.order_a], [strategy.order_a, strategy.order_b]) == pytest.approx(1019.50)


def test_base_strategy_resets_risk_guard_daily_equity_on_new_et_trading_date(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "sod_strat.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "sod_exp.db", tmp_path / "sod_exp.jsonl")

    # Day 1 entry at 6.80, EOD exit at 6.95 (+$4.35 net on ~29 shares -> equity rises above 2000)
    # Day 2 starts at 09:30 ET -> RiskGuard.start_of_day_equity must automatically reset to Day 2 equity
    strat = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={
                "min_imbalance": 0.20,
                "min_vol_burst": 1.2,
                "vol_window": 3.0,
                "target_pct": 0.01,
                "stop_pct": 0.05,
                "max_hold_bars": 20.0,
            },
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )
    day1_open = datetime(2026, 11, 10, 14, 30, tzinfo=timezone.utc)
    rows: list[dict] = []
    for m in range(5):
        rows.append(
            {
                "ts_utc": day1_open + timedelta(minutes=m),
                "open": 6.80,
                "high": 6.81,
                "low": 6.79,
                "close": 6.80,
                "volume": 1000,
                "bid": 6.79,
                "ask": 6.81,
                "bid_size": 400,
                "ask_size": 400,
            }
        )
    # 10:00 ET burst entry
    rows.append(
        {
            "ts_utc": day1_open + timedelta(minutes=30),
            "open": 6.80,
            "high": 6.83,
            "low": 6.80,
            "close": 6.82,
            "volume": 5000,
            "bid": 6.81,
            "ask": 6.82,
            "bid_size": 900,
            "ask_size": 100,
        }
    )
    # 15:55 ET flat exit above entry (+~$0.13/sh)
    rows.append(
        {
            "ts_utc": datetime(2026, 11, 10, 20, 55, tzinfo=timezone.utc),
            "open": 6.94,
            "high": 6.96,
            "low": 6.94,
            "close": 6.95,
            "volume": 1000,
            "bid": 6.95,
            "ask": 6.97,
            "bid_size": 400,
            "ask_size": 400,
        }
    )
    # Day 2 (2026-11-11 09:30 ET)
    rows.append(
        {
            "ts_utc": datetime(2026, 11, 11, 14, 30, tzinfo=timezone.utc),
            "open": 6.95,
            "high": 6.96,
            "low": 6.94,
            "close": 6.95,
            "volume": 1000,
            "bid": 6.94,
            "ask": 6.96,
            "bid_size": 400,
            "ask_size": 400,
        }
    )

    _run_backtest(strat, "XYZ", "NASDAQ", 2000.0, rows)
    assert guard.start_of_day_equity > 2000.0


def test_invalid_zero_bid_and_inverted_quote_ticks_ignored_for_exits_and_last_quote(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "bad_q.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "bad_q_exp.db", tmp_path / "bad_q_exp.jsonl")

    strategy = STRATEGY_REGISTRY["orb_breakout"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"orb_minutes": 5.0, "min_rvol": 1.2, "trailing_stop_pct": 0.02, "target_pct": 0.20},
            eod_flat_et="15:55",
        ),
        bot_config=cfg,
        risk_guard=guard,
        explanation_store=store,
    )
    inst_id = InstrumentId.from_str("XYZ.NASDAQ")
    bar_type = BarType.from_str("XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    eng = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng.add_venue(
        venue=Venue("NASDAQ"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=USD,
        starting_balances=[Money(2000.0, USD)],
        allow_cash_borrowing=False,
        bar_execution=False,
    )
    eng.add_instrument(
        Equity(
            instrument_id=inst_id,
            raw_symbol=Symbol("XYZ"),
            currency=USD,
            price_precision=2,
            price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(1),
            ts_event=0,
            ts_init=0,
        )
    )

    t_open = datetime(2026, 11, 10, 14, 30, tzinfo=timezone.utc)  # 09:30 ET
    rows = []
    for m in range(5):
        rows.append(
            {
                "ts_utc": t_open + timedelta(minutes=m),
                "open": 6.80, "high": 6.85, "low": 6.79, "close": 6.82,
                "volume": 1000, "bid": 6.81, "ask": 6.83, "bid_size": 500, "ask_size": 500,
            }
        )
    # 09:35 ET breakout entry @ 6.90 (trailing stop ~ 6.762)
    rows.append(
        {
            "ts_utc": t_open + timedelta(minutes=5),
            "open": 6.83, "high": 6.91, "low": 6.83, "close": 6.89,
            "volume": 5000, "bid": 6.88, "ask": 6.90, "bid_size": 800, "ask_size": 400,
        }
    )
    data = _build_backtest_data(inst_id, bar_type, rows)
    # Inject transient bad ticks after entry:
    # 1) Zero-bid tick at 10:00 ET (must NOT trigger EXIT_STOP @ $0.01 or overwrite _last_quote)
    t_zero = int(datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    data.append(
        QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str("0.00"),
            ask_price=Price.from_str("6.90"),
            bid_size=Quantity.from_int(100),
            ask_size=Quantity.from_int(100),
            ts_event=t_zero,
            ts_init=t_zero,
        )
    )
    # 2) Inverted tick at 10:01 ET with bid=7.50 > ask=6.80 (must NOT ratchet trailing stop to 7.35!)
    t_inv = int(datetime(2026, 11, 10, 15, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    data.append(
        QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str("7.50"),
            ask_price=Price.from_str("6.80"),
            bid_size=Quantity.from_int(100),
            ask_size=Quantity.from_int(100),
            ts_event=t_inv,
            ts_init=t_inv,
        )
    )
    # 3) Zero-bid tick at 15:55:01 ET (must NOT emit $0.01 EOD sell!)
    t_eod_bad = int(datetime(2026, 11, 10, 20, 55, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    data.append(
        QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str("0.00"),
            ask_price=Price.from_str("6.90"),
            bid_size=Quantity.from_int(100),
            ask_size=Quantity.from_int(100),
            ts_event=t_eod_bad,
            ts_init=t_eod_bad,
        )
    )
    # 4) Valid tick at 15:55:05 ET closes position cleanly near 6.85
    t_eod_ok = int(datetime(2026, 11, 10, 20, 55, 5, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    data.append(
        QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str("6.85"),
            ask_price=Price.from_str("6.87"),
            bid_size=Quantity.from_int(500),
            ask_size=Quantity.from_int(500),
            ts_event=t_eod_ok,
            ts_init=t_eod_ok,
        )
    )

    eng.add_data(data)
    eng.add_strategy(strategy)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng.run()

    assert strategy.cache.positions_open_count(instrument_id=inst_id) == 0
    events = store.query(symbol="XYZ")
    exits = [e for e in events if e.event_type in (DecisionEventType.EXIT_STOP, DecisionEventType.EXIT_EOD)]
    assert len(exits) == 1
    assert exits[0].event_type == DecisionEventType.EXIT_EOD
    assert exits[0].limit_price == pytest.approx(6.85)
    assert strategy._last_quote is not None and strategy._last_quote.bid == pytest.approx(6.85)

    # Direct defensive check on _handle_active_position_tick and _enforce_eod_flat with invalid QuoteSnapshot
    bad_zero = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=0.0, ask=6.90, bid_size=100, ask_size=100,
        ts_utc=datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc),
    )
    assert strategy._handle_active_position_tick(bad_zero, bad_zero.ts_utc, 1) is False
    strategy._enforce_eod_flat(
        bad_zero, bad_zero.ts_utc, bad_zero.ts_utc.astimezone(ET_TZ), {}, 1
    )


def test_subdollar_4dp_and_subpenny_ask_tick_precision_in_strategy(tmp_path: Path):
    # 1) Sub-dollar (< $1.00) 4dp equity on MicroMomentumStrategy (both quote & bar paths)
    cfg = BotConfig()
    ledger_sub = SettledCashLedger(tmp_path / "sub.db", initial_settled_cash=2000.0)
    guard_sub = RiskGuard(cfg, ledger_sub, start_of_day_equity=2000.0)
    store_sub = ExplanationStore(tmp_path / "sub_exp.db", tmp_path / "sub_exp.jsonl")

    strat_sub = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="SUB.NASDAQ",
            bar_type="SUB.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"min_imbalance": 0.20, "min_vol_burst": 1.2, "vol_window": 3.0, "target_pct": 0.015, "stop_pct": 0.05},
        ),
        bot_config=cfg,
        risk_guard=guard_sub,
        explanation_store=store_sub,
    )
    strat_sub._recent_vol_burst = 2.0
    strat_sub._recent_bar_ts_ns = int(datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    q_sub = QuoteSnapshot(
        symbol="SUB", venue="NASDAQ", bid=0.4530, ask=0.4532, bid_size=1200, ask_size=300,
        ts_utc=datetime(2026, 11, 10, 15, 0, 10, tzinfo=timezone.utc),
    )
    quote_dec = strat_sub._evaluate_quote_entry(q_sub)
    assert quote_dec is not None and quote_dec.limit_price == pytest.approx(0.4532)
    q_subpenny = QuoteSnapshot(
        symbol="SUB", venue="NASDAQ", bid=6.800, ask=6.804, bid_size=1200, ask_size=300,
        ts_utc=datetime(2026, 11, 10, 15, 0, 10, tzinfo=timezone.utc),
    )
    subp_dec = strat_sub._evaluate_quote_entry(q_subpenny)
    assert subp_dec is not None and subp_dec.limit_price == pytest.approx(6.81)

    # Full BacktestEngine run on 4dp sub-dollar prices (< $1.00)
    inst_sub = InstrumentId.from_str("SUB.NASDAQ")
    bt_sub = BarType.from_str("SUB.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    eng1 = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng1.add_venue(
        venue=Venue("NASDAQ"), oms_type=OmsType.NETTING, account_type=AccountType.CASH,
        base_currency=USD, starting_balances=[Money(2000.0, USD)], allow_cash_borrowing=False, bar_execution=False,
    )
    eng1.add_instrument(
        Equity(
            instrument_id=inst_sub, raw_symbol=Symbol("SUB"), currency=USD,
            price_precision=4, price_increment=Price.from_str("0.0001"),
            lot_size=Quantity.from_int(1), ts_event=0, ts_init=0,
        )
    )
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    sub_rows = []
    for i in range(6):
        ts = t0 + timedelta(minutes=i)
        if i == 4:
            o, h, l, c, v, b, a, bs, asz = 0.4528, 0.4535, 0.4525, 0.4532, 9000, 0.4530, 0.4532, 1500, 300
        elif i == 5:
            o, h, l, c, v, b, a, bs, asz = 0.4532, 0.5050, 0.4530, 0.5000, 2000, 0.4990, 0.5010, 500, 500
        else:
            o, h, l, c, v, b, a, bs, asz = 0.4520, 0.4525, 0.4518, 0.4522, 1000, 0.4520, 0.4524, 500, 500
        q_ns = int(ts.timestamp() * 1_000_000_000) - 1_000_000
        b_ns = int(ts.timestamp() * 1_000_000_000)
        sub_rows.append(
            QuoteTick(
                instrument_id=inst_sub, bid_price=Price.from_str(f"{b:.4f}"), ask_price=Price.from_str(f"{a:.4f}"),
                bid_size=Quantity.from_int(bs), ask_size=Quantity.from_int(asz), ts_event=q_ns, ts_init=q_ns,
            )
        )
        sub_rows.append(
            Bar(
                bar_type=bt_sub, open=Price.from_str(f"{o:.4f}"), high=Price.from_str(f"{h:.4f}"),
                low=Price.from_str(f"{l:.4f}"), close=Price.from_str(f"{c:.4f}"),
                volume=Quantity.from_int(v), ts_event=b_ns, ts_init=b_ns,
            )
        )
    eng1.add_data(sub_rows)
    eng1.add_strategy(strat_sub)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng1.run()

    assert strat_sub.cache.positions_closed_count(instrument_id=inst_sub) >= 1
    sub_events = store_sub.query(symbol="SUB")
    entry_ev = next(e for e in sub_events if e.event_type == DecisionEventType.ENTRY_FILLED)
    assert entry_ev.limit_price == pytest.approx(0.4532)
    assert strat_sub._marketable_exit_price(0.4530) == pytest.approx(0.4507)

    # 2) Sub-penny >= $1.00 ask (6.804) rounds UP to 6.81 and fills immediately at 6.804
    ledger_sp = SettledCashLedger(tmp_path / "sp.db", initial_settled_cash=2000.0)
    guard_sp = RiskGuard(cfg, ledger_sp, start_of_day_equity=2000.0)
    store_sp = ExplanationStore(tmp_path / "sp_exp.db", tmp_path / "sp_exp.jsonl")
    strat_sp = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="PEN.NASDAQ", bar_type="PEN.NASDAQ-1-MINUTE-LAST-EXTERNAL", venue="NASDAQ",
            params={"min_imbalance": 0.20, "min_vol_burst": 1.2, "vol_window": 3.0, "target_pct": 0.01, "stop_pct": 0.05},
        ),
        bot_config=cfg, risk_guard=guard_sp, explanation_store=store_sp,
    )
    inst_sp = InstrumentId.from_str("PEN.NASDAQ")
    bt_sp = BarType.from_str("PEN.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    eng2 = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng2.add_venue(
        venue=Venue("NASDAQ"), oms_type=OmsType.NETTING, account_type=AccountType.CASH,
        base_currency=USD, starting_balances=[Money(2000.0, USD)], allow_cash_borrowing=False, bar_execution=False,
    )
    eng2.add_instrument(
        Equity(
            instrument_id=inst_sp, raw_symbol=Symbol("PEN"), currency=USD,
            price_precision=4, price_increment=Price.from_str("0.0001"),
            lot_size=Quantity.from_int(1), ts_event=0, ts_init=0,
        )
    )
    sp_rows = []
    for i in range(5):
        ts = t0 + timedelta(minutes=i)
        b, a = (6.8000, 6.8040) if i == 4 else (6.7900, 6.8000)
        bs, asz, v = (1500, 300, 9000) if i == 4 else (500, 500, 1000)
        q_ns = int(ts.timestamp() * 1_000_000_000) - 1_000_000
        b_ns = int(ts.timestamp() * 1_000_000_000)
        sp_rows.append(
            QuoteTick(
                instrument_id=inst_sp, bid_price=Price.from_str(f"{b:.4f}"), ask_price=Price.from_str(f"{a:.4f}"),
                bid_size=Quantity.from_int(bs), ask_size=Quantity.from_int(asz), ts_event=q_ns, ts_init=q_ns,
            )
        )
        sp_rows.append(
            Bar(
                bar_type=bt_sp, open=Price.from_str("6.8000"), high=Price.from_str("6.8050"),
                low=Price.from_str("6.7900"), close=Price.from_str("6.8030"),
                volume=Quantity.from_int(v), ts_event=b_ns, ts_init=b_ns,
            )
        )
    eng2.add_data(sp_rows)
    eng2.add_strategy(strat_sp)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng2.run()

    assert strat_sp.cache.positions_open_count(instrument_id=inst_sp) == 1
    sp_orders = list(strat_sp.cache.orders())
    assert len(sp_orders) == 1 and float(sp_orders[0].price) == pytest.approx(6.81)


def test_unfilled_non_eod_stop_exit_reprices_downward_bounded_by_max_reprices(tmp_path: Path):
    cfg = BotConfig()
    # 1) Fast bid drop leaves initial EXIT_STOP resting -> reprices downward and fills well before 15:55 ET
    ledger1 = SettledCashLedger(tmp_path / "rep1.db", initial_settled_cash=2000.0)
    guard1 = RiskGuard(cfg, ledger1, start_of_day_equity=2000.0)
    store1 = ExplanationStore(tmp_path / "rep1_exp.db", tmp_path / "rep1_exp.jsonl")
    strat1 = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"min_imbalance": 0.20, "min_vol_burst": 1.2, "vol_window": 3.0, "target_pct": 0.10, "stop_pct": 0.01},
            max_exit_slippage_pct=0.005,
            max_exit_reprices=2,
        ),
        bot_config=cfg,
        risk_guard=guard1,
        explanation_store=store1,
    )
    inst_id = InstrumentId.from_str("XYZ.NASDAQ")
    bt = BarType.from_str("XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL")
    eng1 = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng1.add_venue(
        venue=Venue("NASDAQ"), oms_type=OmsType.NETTING, account_type=AccountType.CASH,
        base_currency=USD, starting_balances=[Money(2000.0, USD)],
        allow_cash_borrowing=False, bar_execution=False,
        latency_model=LatencyModel(base_latency_nanos=50_000_000),  # 50ms order wire latency
    )
    eng1.add_instrument(
        Equity(
            instrument_id=inst_id, raw_symbol=Symbol("XYZ"), currency=USD,
            price_precision=2, price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(1), ts_event=0, ts_init=0,
        )
    )
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)  # 10:00 ET (far from 15:55 ET)
    base_rows = [
        {
            "ts_utc": t0 + timedelta(minutes=i),
            "open": 6.81, "high": 6.84, "low": 6.80, "close": 6.83 if i == 4 else 6.81,
            "volume": 9000 if i == 4 else 1000,
            "bid": 6.82 if i == 4 else 6.80, "ask": 6.83 if i == 4 else 6.82,
            "bid_size": 1500 if i == 4 else 500, "ask_size": 300 if i == 4 else 500,
        }
        for i in range(5)
    ]
    data1 = _build_backtest_data(inst_id, bt, base_rows)
    # 10:04:01: ensure latency-delayed BUY fills before 10:05:00 stop simulation
    # 10:05:00.000: bid hits 6.75 (<= stop 6.76) -> submits SELL #1 @ 6.71 (arrives at +.100s)
    # 10:05:00.050: bid drops to 6.60 BEFORE SELL #1 arrives -> SELL #1 rests unfilled at 6.71!
    # 10:05:01.000: bid 6.58 < 6.71 -> strategy cancels SELL #1 & reprices SELL #2 @ 6.54 -> fills at 6.58!
    t_fill1 = int((t0 + timedelta(minutes=4, seconds=1)).timestamp() * 1_000_000_000)
    data1.append(
        QuoteTick(
            instrument_id=inst_id, bid_price=Price.from_str("6.82"), ask_price=Price.from_str("6.83"),
            bid_size=Quantity.from_int(500), ask_size=Quantity.from_int(500), ts_event=t_fill1, ts_init=t_fill1,
        )
    )
    for offset_ms, bid_str, ask_str in [
        (0, "6.75", "6.77"),
        (50, "6.60", "6.62"),
        (1000, "6.58", "6.60"),
        (2000, "6.58", "6.60"),
        (2500, "6.58", "6.60"),
        (3000, "6.58", "6.60"),
    ]:
        ts_ns = int((t0 + timedelta(minutes=5, milliseconds=offset_ms)).timestamp() * 1_000_000_000)
        data1.append(
            QuoteTick(
                instrument_id=inst_id, bid_price=Price.from_str(bid_str), ask_price=Price.from_str(ask_str),
                bid_size=Quantity.from_int(500), ask_size=Quantity.from_int(500), ts_event=ts_ns, ts_init=ts_ns,
            )
        )
    eng1.add_data(data1)
    eng1.add_strategy(strat1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng1.run()

    assert strat1.cache.positions_open_count(instrument_id=inst_id) == 0
    sell_orders1 = [o for o in strat1.cache.orders() if o.is_sell]
    assert len(sell_orders1) == 2
    assert float(sell_orders1[0].price) == pytest.approx(6.71)
    assert float(sell_orders1[1].price) == pytest.approx(6.54)
    events1 = store1.query(symbol="XYZ")
    assert any(e.event_type == DecisionEventType.EXIT_STOP for e in events1)

    # 2) Bounded by max_exit_reprices=2 when bid keeps crashing past every limit before 50ms latency
    ledger2 = SettledCashLedger(tmp_path / "rep2.db", initial_settled_cash=2000.0)
    guard2 = RiskGuard(cfg, ledger2, start_of_day_equity=2000.0)
    strat2 = STRATEGY_REGISTRY["micro_momentum"](
        ExplainableStrategyConfig(
            instrument_id="XYZ.NASDAQ",
            bar_type="XYZ.NASDAQ-1-MINUTE-LAST-EXTERNAL",
            venue="NASDAQ",
            params={"min_imbalance": 0.20, "min_vol_burst": 1.2, "vol_window": 3.0, "target_pct": 0.10, "stop_pct": 0.01},
            max_exit_slippage_pct=0.005,
            max_exit_reprices=2,
        ),
        bot_config=cfg,
        risk_guard=guard2,
    )
    eng2 = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    eng2.add_venue(
        venue=Venue("NASDAQ"), oms_type=OmsType.NETTING, account_type=AccountType.CASH,
        base_currency=USD, starting_balances=[Money(2000.0, USD)],
        allow_cash_borrowing=False, bar_execution=False,
        latency_model=LatencyModel(base_latency_nanos=50_000_000),
    )
    eng2.add_instrument(
        Equity(
            instrument_id=inst_id, raw_symbol=Symbol("XYZ"), currency=USD,
            price_precision=2, price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(1), ts_event=0, ts_init=0,
        )
    )
    data2 = _build_backtest_data(inst_id, bt, base_rows)
    data2.append(
        QuoteTick(
            instrument_id=inst_id, bid_price=Price.from_str("6.82"), ask_price=Price.from_str("6.83"),
            bid_size=Quantity.from_int(500), ask_size=Quantity.from_int(500), ts_event=t_fill1, ts_init=t_fill1,
        )
    )
    # Initial exit at t=0ms (6.75 -> limit 6.71, arrives 100ms); drops at 50ms (6.50);
    # Reprice #1 at 1000ms (6.45 -> cancel arrives 1100ms, limit 6.41 arrives 1200ms); drops at 1150ms (6.20);
    # Reprice #2 at 2000ms (6.15 -> cancel arrives 2100ms, limit 6.11 arrives 2200ms); drops at 2150ms (5.90);
    # Tick at 3000ms (5.85) & 4000ms (5.80) MUST NOT exceed max_exit_reprices=2 (max 3 total sells)!
    for offset_ms, bid_str, ask_str in [
        (0, "6.75", "6.77"),
        (50, "6.50", "6.52"),
        (200, "6.50", "6.52"),
        (300, "6.45", "6.47"),
        (450, "6.45", "6.47"),
        (500, "6.20", "6.22"),
        (700, "6.20", "6.22"),
        (800, "6.15", "6.17"),
        (950, "6.15", "6.17"),
        (1000, "5.90", "5.92"),
        (1200, "5.85", "5.87"),
        (1300, "5.80", "5.82"),
    ]:
        ts_ns = int((t0 + timedelta(minutes=5, milliseconds=offset_ms)).timestamp() * 1_000_000_000)
        data2.append(
            QuoteTick(
                instrument_id=inst_id, bid_price=Price.from_str(bid_str), ask_price=Price.from_str(ask_str),
                bid_size=Quantity.from_int(500), ask_size=Quantity.from_int(500), ts_event=ts_ns, ts_init=ts_ns,
            )
        )
    eng2.add_data(data2)
    eng2.add_strategy(strat2)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Timestamp\.utcnow is deprecated", category=Warning)
        eng2.run()

    sell_orders2 = [o for o in strat2.cache.orders() if o.is_sell]
    assert len(sell_orders2) == 3  # 1 initial + 2 reprices max

