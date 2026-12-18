from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from schwab_bot.adapters.dma_contract import DmaAdapterProtocol, LatencyRecord
from schwab_bot.adapters.paper_adapter import (
    SimulatedPaperAdapter,
    evaluate_paper_graduation,
)
from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.explainability.models import DecisionEventType, ExplanationStore
from schwab_bot.lab.weekly_metrics import WeeklyScorecard


def test_paper_adapter_enforces_strict_bid_ask_limit_fills_and_latency_telemetry(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "p.db", 2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard)
    assert isinstance(adapter, DmaAdapterProtocol)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_high = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.84, ask=6.86, bid_size=300, ask_size=300, ts_utc=t0
    )
    order = adapter.submit_limit_order(
        OrderIntent(
            order_id="p1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=30,
            limit_price=6.85,
            target_move_per_share=0.20,
            quote=q_high,
            now_utc=t0,
        )
    )
    assert order.status == "WORKING"  # Ask 6.86 > Limit 6.85 -> must NOT fill
    q_fill = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.83, ask=6.85, bid_size=300, ask_size=300, ts_utc=t0
    )
    fills = adapter.on_quote(q_fill)
    assert len(fills) == 1 and fills[0].fill_price == 6.85
    lat = LatencyRecord(
        order_id="p1",
        ts_quote_recv_ns=1_000_000,
        ts_signal_ns=1_025_000,
        ts_order_emit_ns=1_040_000,
        ts_broker_ack_ns=2_040_000,
    )
    assert lat.internal_engine_us == pytest.approx(40.0) and lat.wire_ack_ms == pytest.approx(1.0)


def test_paper_graduation_gate_requires_5_days_net_positive_and_zero_violations():
    pos_card = WeeklyScorecard(
        weeks=[],
        total_net_pnl=35.0,
        weekly_win_rate=1.0,
        worst_week_return_pct=1.75,
        gross_pnl=40.0,
        total_spread_cost=5.0,
        total_commission_cost=0.0,
    )
    assert evaluate_paper_graduation(pos_card, trading_days_completed=4, violation_count=0).passed is False
    assert evaluate_paper_graduation(pos_card, trading_days_completed=5, violation_count=1).passed is False
    assert evaluate_paper_graduation(pos_card, trading_days_completed=5, violation_count=0).passed is True

    neg_card = pos_card.model_copy(update={"total_net_pnl": 0.0})
    neg_report = evaluate_paper_graduation(neg_card, trading_days_completed=5, violation_count=0)
    assert neg_report.passed is False
    assert neg_report.violations


def test_paper_adapter_sell_realism_otc_commissions_t1_settlement_and_scorecard(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "otc.db", 2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "exp.db", tmp_path / "exp.jsonl")
    adapter = SimulatedPaperAdapter(cfg, ledger, guard, explanation_store=store)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)  # Tue 10:00 ET
    # OTC buy: ask=5.00, bid=4.95 -> spread 1.0% <= 1.5%, commission=$6.95/side ($13.90 RT).
    # 100 sh * $0.40 target = $40.00 >= 2.5 * ($5.00 + $13.90 = $18.90)? 40 < 47.25 -> use target=0.50 ($50 >= $47.25)
    q_otc = QuoteSnapshot(
        symbol="OTCX", venue="OTC", bid=4.95, ask=5.00, bid_size=500, ask_size=500, ts_utc=t0
    )
    buy_order = adapter.submit_limit_order(
        OrderIntent(
            order_id="b-otc",
            symbol="OTCX",
            strategy="vwap_pullback",
            side="BUY",
            shares=100,
            limit_price=5.00,
            target_move_per_share=0.50,
            quote=q_otc,
            now_utc=t0,
        )
    )
    assert buy_order.status == "FILLED"
    assert buy_order.fill_price == pytest.approx(5.00)
    assert buy_order.commission == pytest.approx(6.95)
    assert len(adapter.latency_records) == 1
    assert adapter.latency_records[0].internal_engine_us >= 0.0
    assert adapter.latency_records[0].wire_ack_ms >= 0.0

    # Sell limit at 5.50 must NOT fill when bid is 5.45
    t1 = t0 + timedelta(minutes=15)
    q_low_bid = QuoteSnapshot(
        symbol="OTCX", venue="OTC", bid=5.45, ask=5.50, bid_size=500, ask_size=500, ts_utc=t1
    )
    sell_order = adapter.submit_limit_order(
        OrderIntent(
            order_id="s-otc",
            symbol="OTCX",
            strategy="vwap_pullback",
            side="SELL",
            shares=100,
            limit_price=5.50,
            target_move_per_share=0.0,
            quote=q_low_bid,
            now_utc=t1,
        )
    )
    assert sell_order.status == "WORKING"

    # Bid rises to 5.52 (>= 5.50 limit) -> fills at quote.bid (5.52)
    t2 = t1 + timedelta(minutes=5)
    q_hit_bid = QuoteSnapshot(
        symbol="OTCX", venue="OTC", bid=5.52, ask=5.56, bid_size=500, ask_size=500, ts_utc=t2
    )
    sell_fills = adapter.on_quote(q_hit_bid)
    assert len(sell_fills) == 1
    assert sell_fills[0].fill_price == pytest.approx(5.52)
    assert sell_fills[0].commission == pytest.approx(6.95)

    # Same-day T+0 settled cash remains 2000 - 506.95 = 1493.05; equity includes unsettled net proceeds
    snap_t0 = adapter.get_account_snapshot()
    expected_net_pnl = (5.52 - 5.00) * 100 - (6.95 + 6.95)  # +52.00 - 13.90 = +38.10
    assert snap_t0["settled_cash"] == pytest.approx(1493.05)
    assert snap_t0["equity"] == pytest.approx(2000.0 + expected_net_pnl)

    # Next Fedwire settlement day (skipping 2026-11-11 Veterans Day -> 2026-11-12) settles proceeds
    assert ledger.available_settled_cash(datetime(2026, 11, 12, 15, 0, tzinfo=timezone.utc).date()) == pytest.approx(
        2000.0 + expected_net_pnl
    )

    scorecard = adapter.compute_scorecard()
    assert scorecard.total_net_pnl == pytest.approx(expected_net_pnl)
    assert scorecard.total_commission_cost == pytest.approx(13.90)

    events = store.query(symbol="OTCX")
    assert len(events) == 2
    assert {e.event_type for e in events} == {
        DecisionEventType.ENTRY_FILLED,
        DecisionEventType.EXIT_PROFIT,
    }


def test_paper_adapter_cancel_and_kill_switch_flatten(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "kill.db", 2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_work = QuoteSnapshot(
        symbol="AAA", venue="NASDAQ", bid=6.80, ask=6.85, bid_size=300, ask_size=300, ts_utc=t0
    )
    o_work = adapter.submit_limit_order(
        OrderIntent(
            order_id="w1",
            symbol="AAA",
            strategy="vwap_pullback",
            side="BUY",
            shares=30,
            limit_price=6.82,
            target_move_per_share=0.25,
            quote=q_work,
            now_utc=t0,
        )
    )
    assert o_work.status == "WORKING"
    assert ledger.available_settled_cash(t0.date()) < 2000.0

    adapter.cancel_order("w1")
    assert adapter.orders["w1"].status == "CANCELED"
    assert ledger.available_settled_cash(t0.date()) == pytest.approx(2000.0)
    assert guard.acquire_symbol_lock("AAA", "orb_breakout") is True
    guard.release_symbol_lock("AAA", "orb_breakout")

    # Open a filled position in BBB and a working buy order in CCC, then cancel_all_and_flatten
    q_bbb = QuoteSnapshot(
        symbol="BBB", venue="NASDAQ", bid=6.49, ask=6.50, bid_size=300, ask_size=300, ts_utc=t0
    )
    b_fill = adapter.submit_limit_order(
        OrderIntent(
            order_id="b2",
            symbol="BBB",
            strategy="vwap_pullback",
            side="BUY",
            shares=30,
            limit_price=6.50,
            target_move_per_share=0.20,
            quote=q_bbb,
            now_utc=t0,
        )
    )
    assert b_fill.status == "FILLED"

    q_ccc = QuoteSnapshot(
        symbol="CCC", venue="NASDAQ", bid=6.78, ask=6.82, bid_size=300, ask_size=300, ts_utc=t0
    )
    c_work = adapter.submit_limit_order(
        OrderIntent(
            order_id="w2",
            symbol="CCC",
            strategy="orb_breakout",
            side="BUY",
            shares=30,
            limit_price=6.80,
            target_move_per_share=0.25,
            quote=q_ccc,
            now_utc=t0,
        )
    )
    assert c_work.status == "WORKING"

    out = adapter.cancel_all_and_flatten(
        lambda sym: QuoteSnapshot(
            symbol=sym, venue="NASDAQ", bid=6.45, ask=6.47, bid_size=300, ask_size=300, ts_utc=t0
        )
    )
    assert "w2" in out["canceled_orders"]
    assert out["flattened_symbols"] == ["BBB"]
    assert adapter.positions == {}
    assert adapter.working_orders == {}


def test_paper_adapter_price_improvement_rejections_and_option_b_recycling(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "optb.db", 26000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=26000.0)
    guard.set_mode(
        AccountMode.OPTION_B_HIGH_TURNOVER_1X,
        verified_equity=26000.0,
        is_margin_approved=True,
    )
    adapter = SimulatedPaperAdapter(cfg, ledger, guard)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    # Price >= $8.00 rejected by RiskGuard; SELL without open position rejected
    q_over = QuoteSnapshot(
        symbol="OVR", venue="NASDAQ", bid=8.00, ask=8.02, bid_size=100, ask_size=100, ts_utc=t0
    )
    rej_buy = adapter.submit_limit_order(
        OrderIntent(
            order_id="r1",
            symbol="OVR",
            strategy="vwap_pullback",
            side="BUY",
            shares=10,
            limit_price=8.02,
            target_move_per_share=0.20,
            quote=q_over,
            now_utc=t0,
        )
    )
    assert rej_buy.status == "REJECTED"
    rej_sell = adapter.submit_limit_order(
        OrderIntent(
            order_id="r2",
            symbol="OVR",
            strategy="vwap_pullback",
            side="SELL",
            shares=10,
            limit_price=7.90,
            target_move_per_share=0.0,
            quote=q_over,
            now_utc=t0,
        )
    )
    assert rej_sell.status == "REJECTED"

    # Price improvement: limit 6.85 fills at lower Ask 6.80
    q_imp = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.78, ask=6.80, bid_size=2000, ask_size=2000, ts_utc=t0
    )
    o1 = adapter.submit_limit_order(
        OrderIntent(
            order_id="b1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=1000,
            limit_price=6.85,
            target_move_per_share=0.20,
            quote=q_imp,
            now_utc=t0,
        )
    )
    assert o1.status == "FILLED" and o1.fill_price == pytest.approx(6.80)

    # Exit @ 6.90 (+$100) then recycle > $20,000 on same day under Option B 1.0x cap
    t1 = t0 + timedelta(minutes=10)
    q_exit = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.90, ask=6.92, bid_size=2000, ask_size=2000, ts_utc=t1
    )
    s1 = adapter.submit_limit_order(
        OrderIntent(
            order_id="s1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=1000,
            limit_price=6.90,
            target_move_per_share=0.0,
            quote=q_exit,
            now_utc=t1,
        )
    )
    assert s1.status == "FILLED" and s1.fill_price == pytest.approx(6.90)
    assert adapter.get_account_snapshot()["equity"] == pytest.approx(26100.0)

    t2 = t1 + timedelta(minutes=5)
    q_next = QuoteSnapshot(
        symbol="LMN", venue="NASDAQ", bid=6.78, ask=6.80, bid_size=4000, ask_size=4000, ts_utc=t2
    )
    o2 = adapter.submit_limit_order(
        OrderIntent(
            order_id="b2",
            symbol="LMN",
            strategy="micro_momentum",
            side="BUY",
            shares=3000,
            limit_price=6.80,
            target_move_per_share=0.15,
            quote=q_next,
            now_utc=t2,
        )
    )
    assert o2.status == "FILLED"
    assert adapter.get_account_snapshot()["open_long_market_value"] == pytest.approx(3000 * 6.78)
    assert adapter.get_account_snapshot()["equity"] == pytest.approx(26100.0 - 3000 * 0.02)

    with pytest.raises(ValueError):
        evaluate_paper_graduation(adapter.compute_scorecard(), trading_days_completed=-1, violation_count=0)
    with pytest.raises(ValueError):
        evaluate_paper_graduation(adapter.compute_scorecard(), trading_days_completed=5, violation_count=-1)


def test_paper_adapter_prevents_overselling_across_working_sells_and_preserves_order_on_fill_error(
    tmp_path: Path,
):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "oversell.db", 2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_entry = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=300, ask_size=300, ts_utc=t0
    )
    buy_order = adapter.submit_limit_order(
        OrderIntent(
            order_id="b1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=30,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q_entry,
            now_utc=t0,
        )
    )
    assert buy_order.status == "FILLED"

    t1 = t0 + timedelta(minutes=5)
    q_rest = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.85, ask=6.87, bid_size=300, ask_size=300, ts_utc=t1
    )
    # First resting SELL commits 20 of 30 shares
    s1 = adapter.submit_limit_order(
        OrderIntent(
            order_id="s1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=20,
            limit_price=7.00,
            target_move_per_share=0.0,
            quote=q_rest,
            now_utc=t1,
        )
    )
    assert s1.status == "WORKING"

    # Second resting SELL asking for 15 shares (> 10 remaining) must be rejected cleanly
    s_over = adapter.submit_limit_order(
        OrderIntent(
            order_id="s_over",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=15,
            limit_price=6.95,
            target_move_per_share=0.0,
            quote=q_rest,
            now_utc=t1,
        )
    )
    assert s_over.status == "REJECTED"
    assert "s_over" not in adapter.working_orders

    # A second resting SELL for the remaining 10 shares is allowed; both fill when bid >= 7.00
    s2 = adapter.submit_limit_order(
        OrderIntent(
            order_id="s2",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=10,
            limit_price=6.95,
            target_move_per_share=0.0,
            quote=q_rest,
            now_utc=t1,
        )
    )
    assert s2.status == "WORKING"

    t2 = t1 + timedelta(minutes=5)
    q_fill = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=7.02, ask=7.04, bid_size=300, ask_size=300, ts_utc=t2
    )
    fills = adapter.on_quote(q_fill)
    assert len(fills) == 2
    assert adapter.positions == {}
    assert adapter.working_orders == {}

    # Defensive check: if _try_fill_order encounters an unbacked SELL, raise without corrupting order state
    q_buy2 = QuoteSnapshot(
        symbol="ABC", venue="NASDAQ", bid=6.49, ask=6.50, bid_size=200, ask_size=200, ts_utc=t2
    )
    adapter.submit_limit_order(
        OrderIntent(
            order_id="b2",
            symbol="ABC",
            strategy="vwap_pullback",
            side="BUY",
            shares=20,
            limit_price=6.50,
            target_move_per_share=0.20,
            quote=q_buy2,
            now_utc=t2,
        )
    )
    s_guard = adapter.submit_limit_order(
        OrderIntent(
            order_id="s_guard",
            symbol="ABC",
            strategy="vwap_pullback",
            side="SELL",
            shares=20,
            limit_price=6.80,
            target_move_per_share=0.0,
            quote=q_buy2,
            now_utc=t2,
        )
    )
    assert s_guard.status == "WORKING"
    adapter.positions.pop("ABC")
    q_trigger = QuoteSnapshot(
        symbol="ABC", venue="NASDAQ", bid=6.82, ask=6.84, bid_size=200, ask_size=200, ts_utc=t2
    )
    with pytest.raises(ValueError):
        adapter.on_quote(q_trigger)
    assert s_guard.status == "WORKING"
    assert s_guard.filled_shares == 0
    assert s_guard.fill_price is None
    assert "s_guard" in adapter.working_orders


def test_paper_adapter_scale_in_insufficient_cash_preserves_symbol_lock(tmp_path: Path):
    from unittest.mock import patch
    from schwab_bot.engine.risk_guard import RiskDecision

    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "lock_scale.db", 250.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=250.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard)
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)

    # Case 1: Initial BUY hitting InsufficientSettledCashError releases symbol lock cleanly
    q_init = QuoteSnapshot(
        symbol="AAA", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=300, ask_size=300, ts_utc=t0
    )
    with patch.object(
        guard,
        "evaluate_entry",
        return_value=RiskDecision(allowed=True, event_type=None, reason="ok"),
    ):
        rej_init = adapter.submit_limit_order(
            OrderIntent(
                order_id="init-fail",
                symbol="AAA",
                strategy="vwap_pullback",
                side="BUY",
                shares=40,  # $272 > $250 settled cash -> raises InsufficientSettledCashError in reserve_buy
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q_init,
                now_utc=t0,
            )
        )
    assert rej_init.status == "REJECTED"
    assert guard.acquire_symbol_lock("AAA", "orb_breakout") is True
    guard.release_symbol_lock("AAA", "orb_breakout")

    # Case 2: Existing filled position on XYZ -> scale-in BUY hitting InsufficientSettledCashError MUST keep lock
    q_xyz = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=300, ask_size=300, ts_utc=t0
    )
    ok_buy = adapter.submit_limit_order(
        OrderIntent(
            order_id="xyz-1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=15,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q_xyz,
            now_utc=t0,
        )
    )
    assert ok_buy.status == "FILLED"

    # Scale-in BUY passing evaluate_entry (mocked) but raising InsufficientSettledCashError on reserve_buy
    with patch.object(
        guard,
        "evaluate_entry",
        return_value=RiskDecision(allowed=True, event_type=None, reason="ok"),
    ):
        rej_scale = adapter.submit_limit_order(
            OrderIntent(
                order_id="xyz-scale-fail",
                symbol="XYZ",
                strategy="vwap_pullback",
                side="BUY",
                shares=25,  # $170 > $148 remaining settled cash
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q_xyz,
                now_utc=t0,
            )
        )
    assert rej_scale.status == "REJECTED"
    assert rej_scale.reason
    # Lock MUST remain held by vwap_pullback because XYZ still has an open 15-share position
    assert guard.acquire_symbol_lock("XYZ", "orb_breakout") is False


def test_paper_execution_port_single_owner_accounting_and_kill_switch_override(tmp_path: Path):
    from datetime import date
    from schwab_bot.adapters.paper_adapter import PaperExecutionPort
    from schwab_bot.engine.strategy_core import StrategyCore
    from schwab_bot.strategies.incremental import BarEvent, create_signal_engine

    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    ledger = SettledCashLedger(tmp_path / "core_paper.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    store = ExplanationStore(tmp_path / "exp.db", tmp_path / "exp.jsonl")
    adapter = SimulatedPaperAdapter(
        cfg, ledger, guard, explanation_store=store, managed_by_core=True
    )
    port = PaperExecutionPort(adapter)
    params = {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 10.0, "target_pct": 0.02, "stop_pct": 0.01, "max_hold_bars": 8.0}
    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name="micro_momentum",
        display_name="Micro-Momentum",
        params=params,
        bot_config=cfg,
        signal_engine=create_signal_engine("micro_momentum", params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
        explanation_store=store,
    )
    port.register_core(core)

    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    for i in range(4):
        ts = base_ts + timedelta(minutes=i)
        q = QuoteSnapshot(
            symbol="XYZ", venue="NASDAQ", bid=5.00, ask=5.01,
            bid_size=800 if i == 3 else 100, ask_size=100, ts_utc=ts,
        )
        port.process_quote(q)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts, open=5.00, high=5.02, low=4.99, close=5.01,
                volume=1000.0 if i < 3 else 5000.0, bid=5.00, ask=5.01,
                bid_size=800 if i == 3 else 100, ask_size=100, venue="NASDAQ",
            )
        )

    # Filled once -> single ENTRY_FILLED explanation (no double logging, no double cash debit)
    entries = [e for e in store.query(symbol="XYZ") if e.event_type == DecisionEventType.ENTRY_FILLED]
    assert len(entries) == 1
    filled_shares = entries[0].shares
    assert filled_shares > 0
    assert ledger.available_settled_cash(date(2026, 1, 5)) == pytest.approx(2000.0 - filled_shares * 5.01)

    # Out-of-band kill switch flattens position, updates ledger, releases lock, and logs EXIT_EOD
    res = adapter.cancel_all_and_flatten(
        lambda s: QuoteSnapshot(symbol=s, venue="NASDAQ", bid=5.02, ask=5.03, bid_size=200, ask_size=200, ts_utc=base_ts + timedelta(minutes=10))
    )
    assert res["flattened_symbols"] == ["XYZ"]
    assert guard.symbol_lock_owner("XYZ") is None
    assert any(e.event_type == DecisionEventType.EXIT_EOD for e in store.query(symbol="XYZ"))
    ledger.close()
    store.close()



