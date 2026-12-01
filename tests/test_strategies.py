import ast
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import warnings
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import Equity
from nautilus_trader.model.objects import Money, Price, Quantity

from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import RiskGuard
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
