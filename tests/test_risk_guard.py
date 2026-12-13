from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from schwab_bot.config import AccountMode, BotConfig, TradingStage
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import (
    LiveStageLockedError,
    ModeSwitchDeniedError,
    OrderIntent,
    RiskGuard,
)
from schwab_bot.explainability.models import DecisionEventType


def _intent(
    symbol="XYZ",
    strategy="vwap",
    price=6.80,
    shares=30,
    hour_utc=15,
    minute=0,
    venue="NASDAQ",
    target_move_per_share=0.20,
    now_utc: datetime | None = None,
):
    ts = now_utc or datetime(2026, 11, 10, hour_utc, minute, tzinfo=timezone.utc)  # 10:00 ET
    return OrderIntent(
        order_id="o1",
        symbol=symbol,
        strategy=strategy,
        side="BUY",
        shares=shares,
        limit_price=price,
        target_move_per_share=target_move_per_share,
        quote=QuoteSnapshot(
            symbol=symbol,
            venue=venue,
            bid=round(price - 0.01, 4),
            ask=price,
            bid_size=500,
            ask_size=500,
            ts_utc=ts,
        ),
        now_utc=ts,
    )


def test_price_ceiling_rth_window_symbol_lock_and_daily_loss_breaker(tmp_path: Path):
    cfg = BotConfig()
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "l.db", 2000.0), start_of_day_equity=2000.0)
    assert guard.mode == AccountMode.OPTION_A_CASH_T1
    assert guard.evaluate_entry(_intent(price=8.05), 2000.0, 0.0, 0.0).allowed is False
    assert guard.evaluate_entry(_intent(hour_utc=13, minute=0), 2000.0, 0.0, 0.0).allowed is False  # 08:00 ET pre-market
    assert guard.acquire_symbol_lock("XYZ", "vwap") is True
    res_lock = guard.evaluate_entry(_intent(strategy="orb"), 2000.0, 0.0, 0.0)
    assert res_lock.allowed is False and res_lock.event_type == DecisionEventType.SKIPPED_SYMBOL_LOCK
    res_loss = guard.evaluate_entry(_intent(symbol="AAA"), 1955.0, 0.0, 0.0)  # -2.25% > 2.0% breaker
    assert res_loss.allowed is False and res_loss.event_type == DecisionEventType.SKIPPED_RISK_LIMIT


def test_option_b_pdt_floor_1x_cap_and_intraday_dip_block(tmp_path: Path):  # Review Focus #3
    cfg = BotConfig()
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "l2.db", 26000.0), start_of_day_equity=26000.0)
    with pytest.raises(ModeSwitchDeniedError):
        guard.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=25100.0, is_margin_approved=True)
    assert guard.mode == AccountMode.OPTION_A_CASH_T1
    with pytest.raises(ModeSwitchDeniedError):
        guard.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=26000.0, is_margin_approved=False)
    guard.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=26000.0, is_margin_approved=True)
    assert guard.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X
    # 1.0x leverage cap: 25900 open + 204 new > 26000 equity
    assert guard.evaluate_entry(_intent(shares=30, price=6.80), 26000.0, 25900.0, 0.0).allowed is False
    # Intraday dip below $25,000 hard PDT floor blocks Option B immediately
    res_pdt = guard.evaluate_entry(_intent(shares=10, price=6.80), 24950.0, 0.0, 0.0)
    assert res_pdt.allowed is False and "25,000" in res_pdt.reason


def test_live_stage_double_opt_in_gate(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "l3.db", 2000.0), start_of_day_equity=2000.0)
    with pytest.raises(LiveStageLockedError):
        guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "false"}, paper_graduated=True)
    with pytest.raises(LiveStageLockedError):
        guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=False)
    guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True)

    paper_guard = RiskGuard(
        BotConfig(stage=TradingStage.PAPER),
        SettledCashLedger(tmp_path / "l4.db", 2000.0),
        start_of_day_equity=2000.0,
    )
    with pytest.raises(LiveStageLockedError):
        paper_guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True)


def test_option_a_cash_gate_cost_gate_lock_release_and_runaway_cap(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "l5.db", 250.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=250.0, max_orders_per_symbol_per_min=2)

    # EOD flat boundary at 15:55 ET (20:55 UTC in Nov EST) blocked; 15:54 ET allowed
    assert guard.evaluate_entry(_intent(hour_utc=20, minute=55), 250.0, 0.0, 0.0).allowed is False
    res_ok = guard.evaluate_entry(_intent(hour_utc=20, minute=54, shares=30, price=6.80), 250.0, 0.0, 0.0)
    assert res_ok.allowed is True and res_ok.event_type is None

    # Same symbol second order in same minute passes (cap=2); third trips runaway cap
    res_ok2 = guard.evaluate_entry(_intent(hour_utc=20, minute=54, shares=30, price=6.80), 250.0, 0.0, 0.0)
    assert res_ok2.allowed is True
    res_runaway = guard.evaluate_entry(_intent(hour_utc=20, minute=54, shares=30, price=6.80), 250.0, 0.0, 0.0)
    assert res_runaway.allowed is False and res_runaway.event_type == DecisionEventType.SKIPPED_RISK_LIMIT

    # Advancing >60s resets the per-symbol window, and insufficient settled cash triggers SKIPPED_T1_CASH
    t_later = datetime(2026, 11, 10, 15, 2, tzinfo=timezone.utc)
    res_cash = guard.evaluate_entry(_intent(now_utc=t_later, shares=50, price=6.80), 250.0, 0.0, 0.0)
    assert res_cash.allowed is False and res_cash.event_type == DecisionEventType.SKIPPED_T1_CASH

    # Cost gate rejection (OTC fee crushes small target move) propagates SKIPPED_COST_GATE
    res_cost = guard.evaluate_entry(
        _intent(symbol="OTCX", venue="OTC", now_utc=t_later, shares=30, price=6.80, target_move_per_share=0.20),
        250.0,
        0.0,
        0.0,
    )
    assert res_cost.allowed is False and res_cost.event_type == DecisionEventType.SKIPPED_COST_GATE

    # Lock ownership: other strategy cannot acquire or release; owner release unblocks
    assert guard.acquire_symbol_lock("LOCKED", "vwap") is True
    assert guard.acquire_symbol_lock("LOCKED", "orb") is False
    guard.release_symbol_lock("LOCKED", "orb")
    assert guard.evaluate_entry(_intent(symbol="LOCKED", strategy="orb", now_utc=t_later + timedelta(minutes=2)), 250.0, 0.0, 0.0).event_type == DecisionEventType.SKIPPED_SYMBOL_LOCK
    guard.release_symbol_lock("LOCKED", "vwap")
    assert guard.acquire_symbol_lock("LOCKED", "orb") is True


def test_reset_daily_equity_restores_trading_next_day_and_set_mode_syncs_config(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "daily.db", 26000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=26000.0)

    # -2.5% intraday drawdown (26000 -> 25350) trips the 2.0% daily loss breaker on Day 1
    day1_ts = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    halted_res = guard.evaluate_entry(_intent(now_utc=day1_ts, shares=20, price=6.80), 25350.0, 0.0, 0.0)
    assert halted_res.allowed is False
    assert halted_res.event_type == DecisionEventType.SKIPPED_RISK_LIMIT
    assert "daily loss breaker" in halted_res.reason

    # Non-finite or non-positive values must be ignored by reset_daily_equity
    guard.reset_daily_equity(0.0)
    guard.reset_daily_equity(-500.0)
    guard.reset_daily_equity(float("nan"))
    guard.reset_daily_equity(float("inf"))
    assert guard.start_of_day_equity == pytest.approx(26000.0)

    # Next trading session resets start-of-day equity to $25,350 -> trading resumes cleanly
    guard.reset_daily_equity(25350.0)
    assert guard.start_of_day_equity == pytest.approx(25350.0)
    day2_ts = datetime(2026, 11, 11, 15, 0, tzinfo=timezone.utc)
    resumed_res = guard.evaluate_entry(_intent(now_utc=day2_ts, shares=20, price=6.80), 25350.0, 0.0, 0.0)
    assert resumed_res.allowed is True

    # set_mode keeps guard.config.mode synchronized with guard.mode
    assert guard.config.mode == AccountMode.OPTION_A_CASH_T1
    guard.set_mode(
        AccountMode.OPTION_B_HIGH_TURNOVER_1X,
        verified_equity=26000.0,
        is_margin_approved=True,
    )
    assert guard.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X
    assert guard.config.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X


def test_risk_guard_rejects_non_finite_numeric_inputs(tmp_path: Path):
    cfg = BotConfig()
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "nan.db", 26000.0), start_of_day_equity=26000.0)

    with pytest.raises(ValueError):
        RiskGuard(cfg, SettledCashLedger(tmp_path / "nan_init.db", 2000.0), start_of_day_equity=float("nan"))

    with pytest.raises(ModeSwitchDeniedError):
        guard.set_mode(
            AccountMode.OPTION_B_HIGH_TURNOVER_1X,
            verified_equity=float("nan"),
            is_margin_approved=True,
        )

    assert guard.evaluate_entry(_intent(price=float("nan")), 26000.0, 0.0, 0.0).allowed is False
    assert guard.evaluate_entry(_intent(), float("nan"), 0.0, 0.0).allowed is False
    assert guard.evaluate_entry(_intent(), 26000.0, float("nan"), 0.0).allowed is False
    assert guard.evaluate_entry(_intent(), 26000.0, 0.0, float("inf")).allowed is False
    assert guard.evaluate_entry(_intent(target_move_per_share=float("nan")), 26000.0, 0.0, 0.0).allowed is False

    nan_bid_intent = _intent().model_copy(
        update={
            "quote": _intent().quote.model_copy(update={"bid": float("nan")}),
        }
    )
    assert guard.evaluate_entry(nan_bid_intent, 26000.0, 0.0, 0.0).allowed is False


def test_risk_guard_atomic_try_acquire_and_reserve_prevents_concurrent_double_allocation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from datetime import date

    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    ledger = SettledCashLedger(tmp_path / "atomic.db", initial_settled_cash=400.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=400.0)

    def _try(idx: int):
        intent = _intent(symbol="XYZ", strategy=f"strat-{idx}", shares=50, price=6.50).model_copy(
            update={"order_id": f"ord-{idx}"}
        )
        return guard.try_acquire_and_reserve_entry(
            intent=intent,
            current_equity=400.0,
            open_long_market_value=0.0,
            open_buy_reserves=0.0,
            reserve_cash=True,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_try, range(6)))

    allowed = [r for r in results if r.allowed]
    assert len(allowed) == 1
    owner = guard.symbol_lock_owner("XYZ")
    assert owner is not None
    assert len(ledger.open_reservations()) == 1
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(75.0)
    ledger.close()


def test_risk_guard_respects_extended_and_24_5_session_modes(tmp_path):
    from schwab_bot.config import SessionMode

    cfg_ext = BotConfig(
        session_mode=SessionMode.EXTENDED_HOURS,
        entry_start_et="04:00",
        entry_end_et="19:55",
        flatten_et="19:55",
        order_session="SEAMLESS",
    )
    ledger = SettledCashLedger(tmp_path / "ext.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg_ext, ledger, start_of_day_equity=2000.0)
    # 07:00 ET = 12:00 UTC in November (EST)
    pre_market_utc = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)
    intent_pm = _intent(now_utc=pre_market_utc).model_copy(update={"order_id": "pm-1"})
    res = guard.evaluate_entry(intent_pm, current_equity=2000.0, open_long_market_value=0.0, open_buy_reserves=0.0)
    assert res.allowed is True
    ledger.close()
