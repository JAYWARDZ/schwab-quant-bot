"""Unit tests for the unified broker-agnostic StrategyCore and ExecutionPort."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pytest

from schwab_bot.config import AccountMode, BotConfig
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
from schwab_bot.explainability.models import DecisionEventType
from schwab_bot.strategies.incremental import BarEvent, create_signal_engine


class FakeExecutionPort:
    """In-memory deterministic ExecutionPort double for StrategyCore unit tests."""

    def __init__(self, cash_dollars: float = 2000.0, min_inc_ticks: int | None = None) -> None:
        self.cash_dollars = cash_dollars
        self.min_inc_ticks = min_inc_ticks
        self.seq = 0
        self.positions: dict[tuple[str, str], int] = {}
        self.orders: dict[str, dict[str, Any]] = {}
        self.submitted: list[dict[str, Any]] = []
        self.canceled: list[str] = []

    def next_order_id(self, side: Literal["BUY", "SELL"]) -> str:
        self.seq += 1
        return f"ORD-{side}-{self.seq:04d}"

    def min_price_increment_ticks(self, symbol: str) -> int | None:
        return self.min_inc_ticks

    def submit_limit_order(
        self,
        order_id: str,
        side: Literal["BUY", "SELL"],
        shares: int,
        limit_price_ticks: int,
        reduce_only: bool,
        intent_meta: dict[str, Any],
    ) -> OrderSubmissionAck:
        rec = {
            "order_id": order_id,
            "symbol": intent_meta["symbol"],
            "strategy": intent_meta["strategy"],
            "side": side,
            "shares": shares,
            "leaves_qty": shares,
            "limit_price_ticks": limit_price_ticks,
            "reduce_only": reduce_only,
            "is_pending_cancel": False,
            "is_inflight": False,
            "order_session": intent_meta.get("order_session", "NORMAL"),
        }
        self.orders[order_id] = rec
        self.submitted.append(dict(rec))
        return OrderSubmissionAck(
            order_id=order_id,
            accepted=True,
            exec_limit_price_ticks=limit_price_ticks,
        )

    def cancel_order(self, order_id: str) -> None:
        self.canceled.append(order_id)
        if order_id in self.orders:
            self.orders[order_id]["is_pending_cancel"] = True

    def complete_cancel(self, order_id: str, core: StrategyCore) -> None:
        self.orders.pop(order_id, None)
        core.on_order_canceled(order_id)

    def trigger_fill(
        self,
        order_id: str,
        fill_qty: int,
        fill_price_ticks: int,
        ts_utc: datetime,
        core: StrategyCore,
        is_final: bool,
    ) -> None:
        rec = self.orders[order_id]
        key = (rec["symbol"], rec["strategy"])
        if rec["side"] == "BUY":
            self.positions[key] = self.positions.get(key, 0) + fill_qty
            self.cash_dollars -= fill_qty * ticks_to_price(fill_price_ticks)
        else:
            self.positions[key] = max(0, self.positions.get(key, 0) - fill_qty)
            self.cash_dollars += fill_qty * ticks_to_price(fill_price_ticks)
        rec["leaves_qty"] = max(0, rec["leaves_qty"] - fill_qty)
        if is_final or rec["leaves_qty"] == 0:
            self.orders.pop(order_id, None)
        core.on_order_filled(
            FillEvent(
                order_id=order_id,
                side=rec["side"],
                fill_price_ticks=fill_price_ticks,
                fill_qty=fill_qty,
                ts_utc=ts_utc,
                is_final=is_final,
            )
        )

    def get_open_position_qty(self, symbol: str, strategy: str) -> int:
        return self.positions.get((symbol, strategy), 0)

    def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
        out: list[OpenOrderView] = []
        for rec in self.orders.values():
            if rec["symbol"] == symbol and rec["strategy"] == strategy:
                out.append(
                    OpenOrderView(
                        order_id=rec["order_id"],
                        side=rec["side"],
                        leaves_qty=rec["leaves_qty"],
                        limit_price_ticks=rec["limit_price_ticks"],
                        is_pending_cancel=rec["is_pending_cancel"],
                        is_inflight=rec["is_inflight"],
                    )
                )
        return out

    def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
        mid = (quote.bid + quote.ask) * 0.5 if quote.bid > 0 and quote.ask > 0 else quote.ask
        open_val = sum(qty * mid for qty in self.positions.values())
        open_res = sum(
            rec["leaves_qty"] * ticks_to_price(rec["limit_price_ticks"])
            for rec in self.orders.values()
            if rec["side"] == "BUY"
        )
        return AccountMetrics(
            current_equity=self.cash_dollars + open_val,
            open_long_market_value=open_val,
            open_buy_reserves=open_res,
        )


def _make_core(
    tmp_path: Path,
    strategy_name: str = "micro_momentum",
    params: dict[str, float] | None = None,
    port: FakeExecutionPort | None = None,
    ledger: SettledCashLedger | None = None,
    guard: RiskGuard | None = None,
    trailing_stop: bool = False,
    max_exit_reprices: int = 3,
    clock_start: int = 1_000_000,
) -> tuple[StrategyCore, FakeExecutionPort, SettledCashLedger, RiskGuard]:
    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    led = ledger or SettledCashLedger(tmp_path / f"{strategy_name}.db", initial_settled_cash=2000.0)
    rg = guard or RiskGuard(cfg, led, start_of_day_equity=2000.0)
    fp = port or FakeExecutionPort(cash_dollars=2000.0)
    p = params or {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 10.0, "target_pct": 0.02, "stop_pct": 0.01, "max_hold_bars": 8.0}
    eng = create_signal_engine(strategy_name, p, session_policy=cfg.to_session_policy())
    ticks_counter = [clock_start]

    def _det_clock() -> int:
        ticks_counter[0] += 100
        return ticks_counter[0]

    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name=strategy_name,
        display_name=strategy_name,
        params=p,
        bot_config=cfg,
        signal_engine=eng,
        execution_port=fp,
        risk_guard=rg,
        trailing_stop=trailing_stop,
        max_exit_reprices=max_exit_reprices,
        clock_ns=_det_clock,
    )
    return core, fp, led, rg


def test_partial_buy_fill_then_cancel_preserves_position_and_releases_unspent_cash(tmp_path: Path) -> None:
    core, port, ledger, guard = _make_core(tmp_path)
    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)  # 09:35 ET (Monday)
    for i in range(4):
        ts = base_ts + timedelta(minutes=i)
        bar = BarEvent.from_utc(
            ts_utc=ts,
            open=5.00,
            high=5.02,
            low=4.99,
            close=5.01,
            volume=1000.0 if i < 3 else 5000.0,
            bid=5.00,
            ask=5.01,
            bid_size=800 if i == 3 else 100,
            ask_size=100,
            venue="NASDAQ",
        )
        core.on_bar(bar)

    assert len(port.submitted) == 1
    buy = port.submitted[0]
    assert buy["side"] == "BUY"
    assert buy["limit_price_ticks"] == 50_100
    buy_id = buy["order_id"]
    total_shares = buy["shares"]
    partial_shares = max(1, (total_shares * 40) // 100)

    # 40% partial BUY fill followed by cancel of remaining 60%
    fill_ts = base_ts + timedelta(minutes=3, seconds=5)
    port.trigger_fill(buy_id, partial_shares, 50_100, fill_ts, core, is_final=False)
    port.complete_cancel(buy_id, core)

    assert port.get_open_position_qty("XYZ", "micro_momentum") == partial_shares
    assert guard.symbol_lock_owner("XYZ") == "micro_momentum"
    assert ledger.open_reservations() == {}
    assert ledger.available_settled_cash(date(2026, 1, 5)) == pytest.approx(
        2000.0 - partial_shares * 5.01
    )
    ledger.close()


def test_downward_exit_repricing_and_eod_flatten_partial_fill_safe(tmp_path: Path) -> None:
    core, port, ledger, guard = _make_core(
        tmp_path,
        params={"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 10.0, "target_pct": 0.10, "stop_pct": 0.01, "max_hold_bars": 8.0},
        trailing_stop=True,
        max_exit_reprices=2,
    )
    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    for i in range(4):
        ts = base_ts + timedelta(minutes=i)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts,
                open=5.00,
                high=5.02,
                low=4.99,
                close=5.01,
                volume=1000.0 if i < 3 else 5000.0,
                bid=5.00,
                ask=5.01,
                bid_size=800 if i == 3 else 100,
                ask_size=100,
                venue="NASDAQ",
            )
        )
    buy_id = port.submitted[0]["order_id"]
    shares = port.submitted[0]["shares"]
    port.trigger_fill(buy_id, shares, 50_100, base_ts + timedelta(minutes=3, seconds=5), core, is_final=True)

    # Price rallies to $5.20 (trailing stop ratchets to ~$5.148) then drops below stop -> SELL submitted
    core.on_quote_tick(QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=5.20, ask=5.21, bid_size=100, ask_size=100, ts_utc=base_ts + timedelta(minutes=4)))
    core.on_quote_tick(QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=5.05, ask=5.06, bid_size=100, ask_size=100, ts_utc=base_ts + timedelta(minutes=5)))

    assert len(port.submitted) == 2
    sell1 = port.submitted[1]
    assert sell1["side"] == "SELL"
    assert sell1["reduce_only"] is True

    # Partial SELL fill of half shares, then bid drops below resting limit -> cancel & reprice remaining shares only!
    half = shares // 2
    port.trigger_fill(sell1["order_id"], half, sell1["limit_price_ticks"], base_ts + timedelta(minutes=5, seconds=2), core, is_final=False)
    core.on_quote_tick(QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=4.95, ask=4.96, bid_size=100, ask_size=100, ts_utc=base_ts + timedelta(minutes=5, seconds=5)))
    assert sell1["order_id"] in port.canceled
    port.complete_cancel(sell1["order_id"], core)

    assert len(port.submitted) == 3
    sell2 = port.submitted[2]
    assert sell2["side"] == "SELL"
    assert sell2["shares"] == shares - half
    assert sell2["limit_price_ticks"] < sell1["limit_price_ticks"]

    # Fill remaining shares -> lock released & position flat
    port.trigger_fill(sell2["order_id"], sell2["shares"], sell2["limit_price_ticks"], base_ts + timedelta(minutes=5, seconds=10), core, is_final=True)
    assert port.get_open_position_qty("XYZ", "micro_momentum") == 0
    assert guard.symbol_lock_owner("XYZ") is None
    assert any(e.event_type == DecisionEventType.EXIT_STOP for e in core.explanations)
    ledger.close()


def test_overlapping_strategy_cannot_liquidate_another_strategys_position(tmp_path: Path) -> None:
    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    ledger = SettledCashLedger(tmp_path / "shared.db", initial_settled_cash=2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    port = FakeExecutionPort(cash_dollars=2000.0)

    core_a, _, _, _ = _make_core(tmp_path, strategy_name="micro_momentum", port=port, ledger=ledger, guard=guard)
    core_b, _, _, _ = _make_core(
        tmp_path,
        strategy_name="vwap_pullback",
        params={"ema_fast": 9.0, "ema_slow": 21.0, "pullback_pct": 0.005, "min_rvol": 1.3, "target_pct": 0.015, "stop_pct": 0.008},
        port=port,
        ledger=ledger,
        guard=guard,
    )

    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    for i in range(4):
        bar = BarEvent.from_utc(
            ts_utc=base_ts + timedelta(minutes=i),
            open=5.00,
            high=5.02,
            low=4.99,
            close=5.01,
            volume=1000.0 if i < 3 else 5000.0,
            bid=5.00,
            ask=5.01,
            bid_size=800 if i == 3 else 100,
            ask_size=100,
            venue="NASDAQ",
        )
        core_a.on_bar(bar)
        core_b.on_bar(bar)

    buy_a = port.submitted[0]
    port.trigger_fill(buy_a["order_id"], buy_a["shares"], 50_100, base_ts + timedelta(minutes=3, seconds=5), core_a, is_final=True)
    assert guard.symbol_lock_owner("XYZ") == "micro_momentum"

    # At 15:55 ET, core_b sees EOD bar -> must NOT submit a SELL for core_a's position
    eod_ts = datetime(2026, 1, 5, 20, 55, tzinfo=timezone.utc)
    eod_bar = BarEvent.from_utc(
        ts_utc=eod_ts,
        open=5.05,
        high=5.06,
        low=5.04,
        close=5.05,
        volume=1000.0,
        bid=5.04,
        ask=5.05,
        bid_size=100,
        ask_size=100,
        venue="NASDAQ",
    )
    core_b.on_bar(eod_bar)
    assert len(port.submitted) == 1  # core_b submitted nothing

    # core_a sees EOD bar -> core_a flattens its own position
    core_a.on_bar(eod_bar)
    assert len(port.submitted) == 2
    assert port.submitted[1]["strategy"] == "micro_momentum"
    assert port.submitted[1]["side"] == "SELL"
    ledger.close()


def test_partial_buy_fills_use_weighted_avg_entry_and_preserve_bars_held(tmp_path: Path):
    """Subsequent partial fills must anchor stop/target to weighted-avg entry and not reset bars_held."""
    from schwab_bot.engine.signals import BarSignal

    class _Scripted:
        def __init__(self, sigs: list[BarSignal]) -> None:
            self._sigs = list(sigs)

        def on_bar(self, bar: BarEvent) -> BarSignal:
            return self._sigs.pop(0) if self._sigs else BarSignal(False, False, "hold", 0.0, 0.01, {})

        def evaluate_quote_entry(self, quote: Any, min_increment_ticks: int | None = None) -> None:
            return None

    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    with SettledCashLedger(tmp_path / "pf.db", initial_settled_cash=2000.0) as ledger:
        guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
        port = FakeExecutionPort()
        core = StrategyCore(
            symbol="XYZ",
            venue="NASDAQ",
            strategy_name="vwap_pullback",
            display_name="VWAP",
            params={"stop_pct": 0.01},
            bot_config=cfg,
            signal_engine=_Scripted(
                [
                    BarSignal(True, False, "enter", 0.20, 0.01, {}),
                    BarSignal(False, False, "hold", 0.0, 0.01, {}),
                ]
            ),
            execution_port=port,
            risk_guard=guard,
        )
        t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=t0, open=5.00, high=5.01, low=4.99, close=5.00,
                volume=1000.0, bid=4.99, ask=5.00, bid_size=100, ask_size=100, venue="NASDAQ",
            )
        )
        oid = port.submitted[0]["order_id"]
        port.trigger_fill(oid, 20, 50_000, t0, core, is_final=False)
        assert core._active_bars_held == 0
        t1 = datetime(2026, 11, 10, 15, 1, tzinfo=timezone.utc)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=t1, open=5.02, high=5.03, low=5.01, close=5.02,
                volume=1000.0, bid=5.01, ask=5.02, bid_size=100, ask_size=100, venue="NASDAQ",
            )
        )
        assert core._active_bars_held == 1
        port.trigger_fill(oid, 20, 52_000, t1, core, is_final=True)
        assert core._active_entry_price_ticks == 51_000
        assert core._active_target_ticks == 53_000
        assert core._active_bars_held == 1


def test_nyse_early_close_flattens_intraday_position_at_1255_et(tmp_path: Path):
    """On Black Friday 2026-11-27 (13:00 ET close), REGULAR_ONLY StrategyCore flattens at 12:55 ET."""
    from schwab_bot.engine.signals import BarSignal

    class _Scripted:
        def __init__(self, sigs: list[BarSignal]) -> None:
            self._sigs = list(sigs)

        def on_bar(self, bar: BarEvent) -> BarSignal:
            return self._sigs.pop(0) if self._sigs else BarSignal(False, False, "hold", 0.0, 0.01, {})

        def evaluate_quote_entry(self, quote: Any, min_increment_ticks: int | None = None) -> None:
            return None

    cfg = BotConfig(mode=AccountMode.OPTION_A_CASH_T1)
    with SettledCashLedger(tmp_path / "ec.db", initial_settled_cash=2000.0) as ledger:
        guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
        port = FakeExecutionPort()
        core = StrategyCore(
            symbol="XYZ",
            venue="NASDAQ",
            strategy_name="vwap_pullback",
            display_name="VWAP",
            params={"stop_pct": 0.01},
            bot_config=cfg,
            signal_engine=_Scripted(
                [
                    BarSignal(True, False, "enter", 0.20, 0.01, {}),
                    BarSignal(False, False, "hold", 0.0, 0.01, {}),
                ]
            ),
            execution_port=port,
            risk_guard=guard,
        )
        t_in = datetime(2026, 11, 27, 16, 0, tzinfo=timezone.utc)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=t_in, open=6.00, high=6.01, low=5.99, close=6.00,
                volume=1000.0, bid=5.99, ask=6.00, bid_size=100, ask_size=100, venue="NASDAQ",
            )
        )
        oid = port.submitted[0]["order_id"]
        port.trigger_fill(oid, port.submitted[0]["shares"], 60_000, t_in, core, is_final=True)
        t_ec = datetime(2026, 11, 27, 17, 55, tzinfo=timezone.utc)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=t_ec, open=6.05, high=6.06, low=6.04, close=6.05,
                volume=1000.0, bid=6.04, ask=6.05, bid_size=100, ask_size=100, venue="NASDAQ",
            )
        )
        assert len(port.submitted) == 2
        assert port.submitted[1]["side"] == "SELL"

