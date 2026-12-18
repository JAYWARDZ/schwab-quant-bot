from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import (
    InsufficientSettledCashError,
    SettledCashLedger,
    UsMarketCalendar,
)
from schwab_bot.explainability.models import DecisionEventType, TradeExplanation


def test_cost_gate_passes_liquid_nasdaq_and_rejects_fee_crushed_otc():
    cfg = BotConfig()
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_nasdaq = QuoteSnapshot(
        symbol="XYZ",
        venue="NASDAQ",
        bid=6.83,
        ask=6.85,
        bid_size=500,
        ask_size=400,
        ts_utc=now,
    )
    res = evaluate_cost_gate(q_nasdaq, shares=30, target_move_per_share=0.17, now_utc=now, config=cfg)
    assert res.passed is True and res.snapshot.venue_commission == 0.0

    q_otc = QuoteSnapshot(
        symbol="ABC",
        venue="OTC",
        bid=1.35,
        ask=1.40,
        bid_size=1000,
        ask_size=1000,
        ts_utc=now,
    )
    res_otc = evaluate_cost_gate(q_otc, shares=100, target_move_per_share=0.08, now_utc=now, config=cfg)
    assert res_otc.passed is False and res_otc.snapshot.round_trip_cost == pytest.approx(18.90)


def test_cost_gate_rejects_stale_zero_and_inverted_quotes():  # Review Focus #2
    cfg = BotConfig(max_quote_age_ms=5000)
    now = datetime(2026, 11, 10, 15, 0, 10, tzinfo=timezone.utc)
    for bad in (
        QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=0.0, ask=6.50, bid_size=0, ask_size=100, ts_utc=now),
        QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.60, ask=6.50, bid_size=100, ask_size=100, ts_utc=now),
        QuoteSnapshot(
            symbol="Z",
            venue="NASDAQ",
            bid=6.50,
            ask=6.52,
            bid_size=100,
            ask_size=100,
            ts_utc=now - timedelta(seconds=6),
        ),
    ):
        res = evaluate_cost_gate(bad, shares=30, target_move_per_share=0.20, now_utc=now, config=cfg)
        assert res.passed is False


def test_cost_gate_edge_cases_locked_quote_max_price_and_wide_spread():
    cfg = BotConfig(max_price=8.00, max_spread_pct=0.015, min_reward_to_cost_ratio=2.5)
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)

    # Zero-cost locked NASDAQ quote: no ZeroDivisionError and JSON-serializable snapshot.
    q_locked = QuoteSnapshot(
        symbol="LOCK",
        venue="NASDAQ",
        bid=6.50,
        ask=6.50,
        bid_size=500,
        ask_size=500,
        ts_utc=now,
    )
    res_locked = evaluate_cost_gate(q_locked, shares=30, target_move_per_share=0.10, now_utc=now, config=cfg)
    assert res_locked.passed is True
    assert res_locked.snapshot.round_trip_cost == 0.0
    assert res_locked.snapshot.reward_to_cost_ratio >= cfg.min_reward_to_cost_ratio
    expl = TradeExplanation(
        ts_utc=now,
        symbol="LOCK",
        venue="NASDAQ",
        strategy="vwap_pullback",
        params_hash="deadbeef",
        event_type=DecisionEventType.ENTRY_FILLED,
        shares=30,
        limit_price=6.50,
        reason_summary="Locked spread test",
        cost_check=res_locked.snapshot,
        mode=AccountMode.OPTION_A_CASH_T1,
        settled_cash=1000.0,
        slot_label="1/5",
        weekly_net_pnl=0.0,
    )
    round_tripped = TradeExplanation.model_validate_json(expl.model_dump_json())
    assert round_tripped.cost_check.passed is True

    # ask >= max_price rejected
    q_cap = QuoteSnapshot(symbol="CAP", venue="NASDAQ", bid=7.99, ask=8.00, bid_size=100, ask_size=100, ts_utc=now)
    assert evaluate_cost_gate(q_cap, shares=30, target_move_per_share=0.50, now_utc=now, config=cfg).passed is False

    # Wide spread (> 1.5%) rejected even on zero-commission exchange
    q_wide = QuoteSnapshot(symbol="WIDE", venue="NASDAQ", bid=6.40, ask=6.55, bid_size=100, ask_size=100, ts_utc=now)
    assert evaluate_cost_gate(q_wide, shares=30, target_move_per_share=1.00, now_utc=now, config=cfg).passed is False


def test_t1_settlement_respects_weekends_and_us_holidays(tmp_path: Path):  # Review Focus #1
    cal = UsMarketCalendar()
    assert cal.next_settlement_date(date(2026, 11, 13)) == date(2026, 11, 16)  # Fri -> Mon
    assert cal.next_settlement_date(date(2026, 7, 2)) == date(2026, 7, 6)  # Thu before Fri July 3 observed holiday -> Mon
    ledger = SettledCashLedger(tmp_path / "l.db", initial_settled_cash=1000.0, calendar=cal)
    ledger.reserve_buy("b1", notional=500.0, commission=0.0, as_of=date(2026, 11, 13))
    ledger.on_buy_fill("b1", filled_notional=500.0, commission=0.0, is_final=True)
    settle_dt = ledger.on_sell_fill("s1", gross_proceeds=520.0, commission=0.0, trade_date=date(2026, 11, 13))
    assert settle_dt == date(2026, 11, 16)
    assert ledger.available_settled_cash(date(2026, 11, 14)) == pytest.approx(500.0)
    assert ledger.available_settled_cash(date(2026, 11, 16)) == pytest.approx(1020.0)


def test_nyse_holiday_table_full_coverage():
    cal = UsMarketCalendar()
    # 2026 NYSE holidays
    assert cal.next_settlement_date(date(2025, 12, 31)) == date(2026, 1, 2)   # New Year's (Thu Jan 1)
    assert cal.next_settlement_date(date(2026, 1, 16)) == date(2026, 1, 20)   # MLK (Mon Jan 19)
    assert cal.next_settlement_date(date(2026, 2, 13)) == date(2026, 2, 17)   # Presidents (Mon Feb 16)
    assert cal.next_settlement_date(date(2026, 4, 2)) == date(2026, 4, 6)     # Good Friday (Apr 3)
    assert cal.next_settlement_date(date(2026, 5, 22)) == date(2026, 5, 26)   # Memorial (Mon May 25)
    assert cal.next_settlement_date(date(2026, 6, 18)) == date(2026, 6, 22)   # Juneteenth (Fri Jun 19)
    assert cal.next_settlement_date(date(2026, 9, 4)) == date(2026, 9, 8)     # Labor (Mon Sep 7)
    assert cal.next_settlement_date(date(2026, 11, 25)) == date(2026, 11, 27) # Thanksgiving (Thu Nov 26)
    assert cal.next_settlement_date(date(2026, 12, 24)) == date(2026, 12, 28) # Christmas (Fri Dec 25)
    # Sunday observed holiday: July 4, 2027 is Sunday -> Mon July 5 observed
    assert cal.next_settlement_date(date(2027, 7, 2)) == date(2027, 7, 6)


def test_partial_fill_cancel_releases_unfilled_cash_and_dynamic_slots(tmp_path: Path):  # Review Focus #4
    cfg = BotConfig(target_slots=10, min_slot_notional=200.0)
    ledger = SettledCashLedger(tmp_path / "l2.db", initial_settled_cash=500.0)
    alloc = ledger.compute_slot_allocation(date(2026, 11, 10), limit_price=6.50, config=cfg)
    assert alloc.active_slots == 2 and alloc.slot_budget == pytest.approx(250.0) and alloc.shares == 38
    ledger.reserve_buy("b2", notional=500.0, commission=0.0, as_of=date(2026, 11, 10))
    with pytest.raises(InsufficientSettledCashError):
        ledger.reserve_buy("b3", notional=10.0, commission=0.0, as_of=date(2026, 11, 10))
    ledger.on_buy_fill("b2", filled_notional=200.0, commission=0.0, is_final=False)
    released = ledger.on_buy_cancel("b2")
    assert released == pytest.approx(300.0)
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(300.0)


def test_ledger_persistence_price_improvement_submin_slots_and_reconciliation(tmp_path: Path):
    db_path = tmp_path / "l3.db"
    cfg = BotConfig(target_slots=10, min_slot_notional=200.0)

    ledger = SettledCashLedger(db_path, initial_settled_cash=450.0)
    # Price improvement on final fill returns leftover reservation
    ledger.reserve_buy("b1", notional=300.0, commission=6.95, as_of=date(2026, 11, 10))
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(143.05)
    ledger.on_buy_fill("b1", filled_notional=280.0, commission=6.95, is_final=True)
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(163.05)

    # Below min_slot_notional -> 0 slots / 0 shares
    alloc_low = ledger.compute_slot_allocation(date(2026, 11, 10), limit_price=5.00, config=cfg)
    assert alloc_low.active_slots == 0 and alloc_low.slot_budget == 0.0 and alloc_low.shares == 0

    # Sell with commission settles T+1 (skipping Nov 11 Veterans Day Fedwire bank holiday -> Nov 12)
    settle_dt = ledger.on_sell_fill("s1", gross_proceeds=310.0, commission=6.95, trade_date=date(2026, 11, 10))
    assert settle_dt == date(2026, 11, 12)

    # Reopen persisted SQLite DB (initial_settled_cash arg must not overwrite existing DB state)
    reopened = SettledCashLedger(db_path, initial_settled_cash=9999.0)
    assert reopened.available_settled_cash(date(2026, 11, 10)) == pytest.approx(163.05)
    settled_amt = reopened.settle_due(date(2026, 11, 12))
    assert settled_amt == pytest.approx(303.05)
    assert reopened.available_settled_cash(date(2026, 11, 12)) == pytest.approx(466.10)

    # Reconcile against broker settled cash while holding an open buy reservation
    reopened.reserve_buy("b2", notional=200.0, commission=0.0, as_of=date(2026, 11, 12))
    drift = reopened.reconcile_broker_settled_cash(broker_settled_cash=470.00, as_of=date(2026, 11, 12))
    assert drift == pytest.approx(3.90)
    assert reopened.available_settled_cash(date(2026, 11, 12)) == pytest.approx(270.00)


def test_cost_gate_rejects_non_finite_quote_and_target_inputs():
    cfg = BotConfig()
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    bad_quotes = [
        (QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=float("nan"), ask=6.50, bid_size=100, ask_size=100, ts_utc=now), 0.20),
        (QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.48, ask=float("nan"), bid_size=100, ask_size=100, ts_utc=now), 0.20),
        (QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.48, ask=float("inf"), bid_size=100, ask_size=100, ts_utc=now), 0.20),
        (QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.48, ask=6.50, bid_size=100, ask_size=100, ts_utc=now), float("nan")),
        (QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.48, ask=6.50, bid_size=100, ask_size=100, ts_utc=now), float("inf")),
    ]
    for q, target in bad_quotes:
        res = evaluate_cost_gate(q, shares=30, target_move_per_share=target, now_utc=now, config=cfg)
        assert res.passed is False
        assert "non-finite" in res.reason.lower()


def test_ledger_uses_persistent_wal_connection_and_context_manager(tmp_path):
    db_path = tmp_path / "wal_ledger.db"
    with SettledCashLedger(db_path, initial_settled_cash=1000.0) as ledger:
        mode = ledger._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
        ledger.reserve_buy("w1", notional=300.0, commission=0.0, as_of=date(2026, 11, 10))
        assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(700.0)
    # Reopen after close preserves state
    with SettledCashLedger(db_path, initial_settled_cash=0.0) as reopened:
        assert reopened.available_settled_cash(date(2026, 11, 10)) == pytest.approx(700.0)


def test_us_market_calendar_detects_nyse_early_close_sessions():
    cal = UsMarketCalendar()
    # 2026-11-27 is Black Friday (day after Thanksgiving Thu 2026-11-26) -> 13:00 ET early close
    assert cal.is_early_close(date(2026, 11, 27)) is True
    assert cal.market_close_seconds_et(date(2026, 11, 27)) == 13 * 3600
    # 2026-12-24 is Thursday Christmas Eve -> 13:00 ET early close
    assert cal.is_early_close(date(2026, 12, 24)) is True
    # Normal trading day -> 16:00 ET close
    assert cal.is_early_close(date(2026, 11, 25)) is False
    assert cal.market_close_seconds_et(date(2026, 11, 25)) == 16 * 3600

