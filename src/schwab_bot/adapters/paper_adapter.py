"""Stage 2 live L1 Bid/Ask simulated paper adapter and 5-day graduation gate."""

from __future__ import annotations

import math
import time as py_time
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel

from schwab_bot.adapters.dma_contract import LatencyRecord
from schwab_bot.config import AccountMode, BotConfig, commission_for_venue
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.execution_port import (
    AccountMetrics,
    FillEvent,
    OpenOrderView,
    OrderSubmissionAck,
)
from schwab_bot.engine.ledger import InsufficientSettledCashError, SettledCashLedger
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.engine.ticks import price_to_ticks, ticks_to_price
from schwab_bot.explainability.models import (
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
)
from schwab_bot.lab.weekly_metrics import WeeklyScorecard, compute_weekly_scorecard

_ET_TZ = ZoneInfo("America/New_York")
_TRADE_COLS = ["exit_ts", "gross_pnl", "spread_cost", "commission_cost"]
_MIN_GRADUATION_DAYS = 5


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_valid_quote(quote: QuoteSnapshot) -> bool:
    return (
        math.isfinite(quote.bid)
        and math.isfinite(quote.ask)
        and quote.bid > 0.0
        and quote.ask > 0.0
        and quote.ask >= quote.bid
    )


class PaperOrder(BaseModel):
    """Order state tracked by SimulatedPaperAdapter."""

    order_id: str
    symbol: str
    venue: str | None
    strategy: str
    side: Literal["BUY", "SELL"]
    shares: int
    filled_shares: int = 0
    limit_price: float
    target_move_per_share: float = 0.0
    status: Literal["WORKING", "FILLED", "CANCELED", "REJECTED"]
    reason: str = "ok"
    submitted_at: datetime
    fill_price: float | None = None
    commission: float = 0.0


class PaperFill(BaseModel):
    """Simulated L1 fill emitted when a limit order crosses live Bid/Ask."""

    order_id: str
    symbol: str
    venue: str | None
    strategy: str
    side: Literal["BUY", "SELL"]
    shares: int
    fill_price: float
    commission: float
    ts_utc: datetime
    realized_gross_pnl: float | None = None
    realized_net_pnl: float | None = None


class PaperPosition(BaseModel):
    """Open long position maintained by SimulatedPaperAdapter."""

    symbol: str
    venue: str | None
    strategy: str
    shares: int
    avg_entry_price: float
    entry_commission: float
    entry_ts: datetime
    entry_bid: float
    entry_ask: float
    last_price: float


class CompletedPaperTrade(BaseModel):
    """Closed round-trip paper trade formatted for WeeklyScorecard calculation."""

    order_id: str
    symbol: str
    strategy: str
    shares: int
    entry_price: float
    exit_price: float
    entry_ts: datetime
    exit_ts: datetime
    gross_pnl: float
    spread_cost: float
    commission_cost: float
    net_pnl: float


class GraduationReport(BaseModel):
    """Stage 2 -> Stage 3 paper trading graduation gate verdict."""

    passed: bool
    trading_days_completed: int
    weekly_net_pnl: float
    violations: list[str]
    summary: str


def evaluate_paper_graduation(
    scorecard: WeeklyScorecard,
    trading_days_completed: int,
    violation_count: int,
) -> GraduationReport:
    """Evaluate whether Stage 2 paper trading qualifies to unlock Stage 3 live execution."""
    if trading_days_completed < 0:
        raise ValueError("trading_days_completed cannot be negative")
    if violation_count < 0:
        raise ValueError("violation_count cannot be negative")

    weekly_net_pnl = float(scorecard.total_net_pnl)
    violations: list[str] = []

    if trading_days_completed < _MIN_GRADUATION_DAYS:
        violations.append(
            f"Completed {trading_days_completed} trading days "
            f"(minimum {_MIN_GRADUATION_DAYS} required)"
        )
    if weekly_net_pnl <= 0.0:
        violations.append(
            f"Weekly net P&L ${weekly_net_pnl:+.2f} is not net positive (> $0.00 required)"
        )
    if violation_count > 0:
        violations.append(
            f"Detected {violation_count} operational/settlement violation(s) (0 required)"
        )

    passed = len(violations) == 0
    if passed:
        summary = (
            f"PASSED: {trading_days_completed} trading days completed, "
            f"net P&L ${weekly_net_pnl:+.2f}, 0 violations."
        )
    else:
        summary = f"FAILED: {'; '.join(violations)}"

    return GraduationReport(
        passed=passed,
        trading_days_completed=trading_days_completed,
        weekly_net_pnl=weekly_net_pnl,
        violations=violations,
        summary=summary,
    )


class SimulatedPaperAdapter:
    """Live L1 Bid/Ask simulated limit-order adapter implementing DmaAdapterProtocol."""

    def __init__(
        self,
        config: BotConfig,
        ledger: SettledCashLedger,
        risk_guard: RiskGuard,
        explanation_store: ExplanationStore | None = None,
        starting_equity: float | None = None,
        managed_by_core: bool = False,
    ) -> None:
        self.config = config
        self.ledger = ledger
        self.risk_guard = risk_guard
        self.explanation_store = explanation_store
        self.managed_by_core = bool(managed_by_core)
        self._emergency_flattening: bool = False
        self.starting_equity = float(
            starting_equity if starting_equity is not None else risk_guard.start_of_day_equity
        )

        self.orders: dict[str, PaperOrder] = {}
        self.working_orders: dict[str, PaperOrder] = {}
        self.positions: dict[str, PaperPosition] = {}
        self.fills: list[PaperFill] = []
        self.completed_trades: list[CompletedPaperTrade] = []
        self.latency_records: list[LatencyRecord] = []
        self.last_quotes: dict[str, QuoteSnapshot] = {}
        self.violation_count: int = 0

        self._reserved_amounts: dict[str, float] = {}
        self._unsettled_by_date: dict[date, float] = {}
        self._trading_dates: set[date] = set()
        self._realized_net_pnl: float = 0.0
        self._option_b_cash_delta: float = 0.0
        self._flatten_orders: set[str] = set()

    def submit_limit_order(self, intent: OrderIntent) -> PaperOrder:
        """Gate, reserve cash, record latency, and submit a resting or marketable limit order."""
        ts_quote_recv_ns = py_time.monotonic_ns()
        if intent.order_id in self.orders:
            raise ValueError(f"Duplicate order_id={intent.order_id!r}")

        symbol = intent.symbol.strip().upper()
        now_utc = _ensure_utc(intent.now_utc)
        et_date = now_utc.astimezone(_ET_TZ).date()
        self.last_quotes[symbol] = intent.quote
        self._trading_dates.add(et_date)

        if intent.side == "BUY":
            if self.managed_by_core and not self._emergency_flattening:
                ts_signal_ns = py_time.monotonic_ns()
                if intent.shares <= 0 or not math.isfinite(intent.limit_price) or intent.limit_price <= 0.0:
                    rejected = PaperOrder(
                        order_id=intent.order_id,
                        symbol=symbol,
                        venue=intent.quote.venue,
                        strategy=intent.strategy,
                        side="BUY",
                        shares=intent.shares,
                        limit_price=intent.limit_price,
                        target_move_per_share=intent.target_move_per_share,
                        status="REJECTED",
                        reason="invalid buy shares or limit price",
                        submitted_at=now_utc,
                    )
                    self.orders[rejected.order_id] = rejected
                    return rejected
            else:
                rejected = self._gate_and_reserve_buy(intent, symbol, now_utc, et_date)
                ts_signal_ns = py_time.monotonic_ns()
                if rejected is not None:
                    self.orders[rejected.order_id] = rejected
                    return rejected
        else:
            ts_signal_ns = py_time.monotonic_ns()
            pos = self.positions.get(symbol)
            committed_sell_shares = sum(
                o.shares
                for o in self.working_orders.values()
                if o.symbol == symbol and o.side == "SELL"
            )
            available_to_sell = (pos.shares - committed_sell_shares) if pos is not None else 0
            if (
                intent.shares <= 0
                or intent.limit_price <= 0.0
                or available_to_sell < intent.shares
            ):
                rejected = PaperOrder(
                    order_id=intent.order_id,
                    symbol=symbol,
                    venue=intent.quote.venue,
                    strategy=intent.strategy,
                    side="SELL",
                    shares=intent.shares,
                    limit_price=intent.limit_price,
                    target_move_per_share=intent.target_move_per_share,
                    status="REJECTED",
                    reason="insufficient open position or invalid sell limit",
                    submitted_at=now_utc,
                )
                self.orders[rejected.order_id] = rejected
                return rejected

        order = PaperOrder(
            order_id=intent.order_id,
            symbol=symbol,
            venue=intent.quote.venue,
            strategy=intent.strategy,
            side=intent.side,
            shares=intent.shares,
            limit_price=intent.limit_price,
            target_move_per_share=intent.target_move_per_share,
            status="WORKING",
            submitted_at=now_utc,
        )
        ts_order_emit_ns = py_time.monotonic_ns()
        self.orders[order.order_id] = order
        self.working_orders[order.order_id] = order
        ts_broker_ack_ns = py_time.monotonic_ns()

        self.latency_records.append(
            LatencyRecord(
                order_id=order.order_id,
                ts_quote_recv_ns=ts_quote_recv_ns,
                ts_signal_ns=ts_signal_ns,
                ts_order_emit_ns=ts_order_emit_ns,
                ts_broker_ack_ns=ts_broker_ack_ns,
            )
        )

        self._try_fill_order(order, intent.quote)
        return order

    def on_quote(self, quote: QuoteSnapshot) -> list[PaperFill]:
        """Process a live L1 quote update and fill any crossing resting limit orders."""
        symbol = quote.symbol.strip().upper()
        quote_utc = _ensure_utc(quote.ts_utc)
        et_date = quote_utc.astimezone(_ET_TZ).date()
        self.last_quotes[symbol] = quote
        self._trading_dates.add(et_date)

        if symbol in self.positions and _is_valid_quote(quote):
            self.positions[symbol].last_price = quote.bid

        if not _is_valid_quote(quote):
            return []

        resting = [
            order for order in self.working_orders.values() if order.symbol == symbol
        ]
        emitted: list[PaperFill] = []
        for order in resting:
            fill = self._try_fill_order(order, quote)
            if fill is not None:
                emitted.append(fill)
        return emitted

    def cancel_order(self, order_id: str) -> None:
        """Cancel a resting order, releasing any T+1 cash reservation and symbol lock."""
        order = self.working_orders.pop(order_id, None)
        if order is None:
            return
        order.status = "CANCELED"
        if self.managed_by_core and not self._emergency_flattening:
            return
        if order.side == "BUY":
            if order_id in self._reserved_amounts:
                self.ledger.on_buy_cancel(order_id)
                del self._reserved_amounts[order_id]
            elif self._emergency_flattening:
                self.ledger.on_buy_cancel(order_id)
            self._maybe_release_symbol_lock(order.symbol, order.strategy)

    def cancel_all_and_flatten(
        self,
        quote_map: Callable[[str], QuoteSnapshot],
    ) -> dict[str, Any]:
        """Cancel all working orders and submit marketable-limit sells for all positions."""
        prev_emergency = self._emergency_flattening
        self._emergency_flattening = True
        try:
            canceled_orders: list[str] = []
            for order_id in list(self.working_orders):
                self.cancel_order(order_id)
                canceled_orders.append(order_id)

            flattened_symbols: list[str] = []
            flatten_fills: list[dict[str, Any]] = []
            for symbol, pos in list(self.positions.items()):
                quote = quote_map(symbol)
                exit_limit = round(
                    max(1e-4, quote.bid * (1.0 - self.config.max_exit_slippage_pct)),
                    4,
                )
                order_id = f"flatten-{symbol}-{len(self.orders) + 1}"
                self._flatten_orders.add(order_id)
                intent = OrderIntent(
                    order_id=order_id,
                    symbol=symbol,
                    strategy=pos.strategy,
                    side="SELL",
                    shares=pos.shares,
                    limit_price=exit_limit,
                    target_move_per_share=0.0,
                    quote=quote,
                    now_utc=quote.ts_utc,
                )
                sell_order = self.submit_limit_order(intent)
                if sell_order.status == "FILLED":
                    flattened_symbols.append(symbol)
                    flatten_fills.append(self.fills[-1].model_dump())

            return {
                "canceled_orders": canceled_orders,
                "flattened_symbols": flattened_symbols,
                "fills": flatten_fills,
            }
        finally:
            self._emergency_flattening = prev_emergency

    def get_account_snapshot(self) -> dict[str, float]:
        """Return current settled cash, unsettled proceeds, exposure, and total equity."""
        as_of = self._current_as_of_date()
        return self._snapshot_for_date(as_of)

    def to_trades_dataframe(self) -> pd.DataFrame:
        """Convert completed round-trip paper trades to the WeeklyScorecard DataFrame format."""
        if not self.completed_trades:
            return pd.DataFrame(columns=_TRADE_COLS)
        rows = [
            {
                "exit_ts": trade.exit_ts,
                "gross_pnl": trade.gross_pnl,
                "spread_cost": trade.spread_cost,
                "commission_cost": trade.commission_cost,
            }
            for trade in self.completed_trades
        ]
        return pd.DataFrame(rows, columns=_TRADE_COLS)

    def compute_scorecard(self) -> WeeklyScorecard:
        """Compute rolling weekly net return scorecard across completed paper trades."""
        return compute_weekly_scorecard(self.to_trades_dataframe(), self.starting_equity)

    def _current_as_of_date(self) -> date:
        if self._trading_dates:
            return max(self._trading_dates)
        return datetime.now(timezone.utc).astimezone(_ET_TZ).date()

    def _snapshot_for_date(self, as_of: date) -> dict[str, float]:
        available_settled = self.ledger.available_settled_cash(as_of)
        self._prune_settled_buckets(as_of)
        if self.managed_by_core:
            ledger_reserves = sum(self.ledger.open_reservations().values())
        else:
            ledger_reserves = sum(self._reserved_amounts.values())
        total_settled = available_settled + ledger_reserves
        unsettled_cash = sum(
            amt for settle_dt, amt in self._unsettled_by_date.items() if settle_dt > as_of
        )
        open_long_mv = sum(
            pos.shares * pos.last_price for pos in self.positions.values()
        )
        open_buy_notional = sum(
            order.shares * order.limit_price
            for order in self.working_orders.values()
            if order.side == "BUY"
        )
        equity = (
            total_settled
            + unsettled_cash
            + self._option_b_cash_delta
            + open_long_mv
        )
        return {
            "settled_cash": float(available_settled),
            "total_settled_cash": float(total_settled),
            "unsettled_cash": float(unsettled_cash),
            "open_buy_reserves": float(open_buy_notional),
            "open_long_market_value": float(open_long_mv),
            "equity": float(equity),
            "realized_net_pnl": float(self._realized_net_pnl),
        }

    def _prune_settled_buckets(self, as_of: date) -> None:
        due_dates = [dt for dt in self._unsettled_by_date if dt <= as_of]
        for dt in due_dates:
            del self._unsettled_by_date[dt]

    def _gate_and_reserve_buy(
        self,
        intent: OrderIntent,
        symbol: str,
        now_utc: datetime,
        et_date: date,
    ) -> PaperOrder | None:
        snap = self._snapshot_for_date(et_date)
        risk_decision = self.risk_guard.evaluate_entry(
            intent=intent,
            current_equity=snap["equity"],
            open_long_market_value=snap["open_long_market_value"],
            open_buy_reserves=snap["open_buy_reserves"],
        )
        if not risk_decision.allowed:
            return self._reject_buy(
                intent,
                symbol,
                now_utc,
                risk_decision.event_type or DecisionEventType.SKIPPED_RISK_LIMIT,
                risk_decision.reason,
                snap["settled_cash"],
            )

        if not self.risk_guard.acquire_symbol_lock(symbol, intent.strategy):
            return self._reject_buy(
                intent,
                symbol,
                now_utc,
                DecisionEventType.SKIPPED_SYMBOL_LOCK,
                f"symbol {symbol} locked by another strategy",
                snap["settled_cash"],
            )

        if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
            notional = intent.shares * intent.limit_price
            commission = commission_for_venue(intent.quote.venue)
            try:
                self.ledger.reserve_buy(
                    order_id=intent.order_id,
                    notional=notional,
                    commission=commission,
                    as_of=et_date,
                )
                self._reserved_amounts[intent.order_id] = notional + commission
            except InsufficientSettledCashError as exc:
                self._maybe_release_symbol_lock(symbol, intent.strategy)
                return self._reject_buy(
                    intent,
                    symbol,
                    now_utc,
                    DecisionEventType.SKIPPED_T1_CASH,
                    str(exc),
                    snap["settled_cash"],
                )
        return None

    def _reject_buy(
        self,
        intent: OrderIntent,
        symbol: str,
        now_utc: datetime,
        event_type: DecisionEventType,
        reason: str,
        settled_cash: float,
    ) -> PaperOrder:
        self._record_explanation(
            ts_utc=now_utc,
            symbol=symbol,
            venue=intent.quote.venue or "UNKNOWN",
            strategy=intent.strategy,
            event_type=event_type,
            shares=intent.shares,
            limit_price=intent.limit_price,
            reason_summary=reason,
            quote=intent.quote,
            target_move=intent.target_move_per_share,
            settled_cash=settled_cash,
        )
        return PaperOrder(
            order_id=intent.order_id,
            symbol=symbol,
            venue=intent.quote.venue,
            strategy=intent.strategy,
            side="BUY",
            shares=intent.shares,
            limit_price=intent.limit_price,
            target_move_per_share=intent.target_move_per_share,
            status="REJECTED",
            reason=reason,
            submitted_at=now_utc,
        )

    def _try_fill_order(
        self,
        order: PaperOrder,
        quote: QuoteSnapshot,
    ) -> PaperFill | None:
        if not _is_valid_quote(quote):
            return None

        if order.side == "BUY":
            if quote.ask > order.limit_price:
                return None
            fill_price = float(quote.ask)
            pos = None
        else:
            if quote.bid < order.limit_price:
                return None
            pos = self.positions.get(order.symbol)
            if pos is None or pos.shares < order.shares:
                self.violation_count += 1
                raise ValueError(f"Cannot settle sell fill for {order.symbol}: missing open position")
            fill_price = float(quote.bid)

        self.working_orders.pop(order.order_id, None)
        venue = quote.venue or order.venue
        commission = commission_for_venue(venue)
        fill_utc = _ensure_utc(quote.ts_utc)
        et_date = fill_utc.astimezone(_ET_TZ).date()

        order.status = "FILLED"
        order.filled_shares = order.shares
        order.fill_price = fill_price
        order.commission = commission

        if order.side == "BUY":
            return self._apply_buy_fill(order, quote, venue, fill_price, commission, fill_utc, et_date)
        assert pos is not None
        return self._apply_sell_fill(order, pos, quote, venue, fill_price, commission, fill_utc, et_date)

    def _apply_buy_fill(
        self,
        order: PaperOrder,
        quote: QuoteSnapshot,
        venue: str | None,
        fill_price: float,
        commission: float,
        fill_utc: datetime,
        et_date: date,
    ) -> PaperFill:
        notional = fill_price * order.shares
        core_owned = self.managed_by_core and not self._emergency_flattening
        if not core_owned:
            if order.order_id in self._reserved_amounts:
                self.ledger.on_buy_fill(
                    order_id=order.order_id,
                    filled_notional=notional,
                    commission=commission,
                    is_final=True,
                )
                del self._reserved_amounts[order.order_id]
            else:
                self._option_b_cash_delta -= notional + commission
        elif self.risk_guard.mode != AccountMode.OPTION_A_CASH_T1:
            self._option_b_cash_delta -= notional + commission

        existing = self.positions.get(order.symbol)
        if existing is None:
            self.positions[order.symbol] = PaperPosition(
                symbol=order.symbol,
                venue=venue,
                strategy=order.strategy,
                shares=order.shares,
                avg_entry_price=fill_price,
                entry_commission=commission,
                entry_ts=fill_utc,
                entry_bid=quote.bid,
                entry_ask=quote.ask,
                last_price=quote.bid,
            )
        else:
            total_shares = existing.shares + order.shares
            existing.avg_entry_price = (
                existing.avg_entry_price * existing.shares + fill_price * order.shares
            ) / total_shares
            existing.shares = total_shares
            existing.entry_commission += commission
            existing.last_price = quote.bid

        fill = PaperFill(
            order_id=order.order_id,
            symbol=order.symbol,
            venue=venue,
            strategy=order.strategy,
            side="BUY",
            shares=order.shares,
            fill_price=fill_price,
            commission=commission,
            ts_utc=fill_utc,
        )
        self.fills.append(fill)

        if not core_owned:
            self._record_explanation(
                ts_utc=fill_utc,
                symbol=order.symbol,
                venue=venue or "UNKNOWN",
                strategy=order.strategy,
                event_type=DecisionEventType.ENTRY_FILLED,
                shares=order.shares,
                limit_price=fill_price,
                reason_summary=f"Paper BUY limit filled @ ${fill_price:.2f} (Ask <= ${order.limit_price:.2f})",
                quote=quote,
                target_move=order.target_move_per_share or 0.05,
                settled_cash=self.ledger.available_settled_cash(et_date),
            )
        return fill

    def _apply_sell_fill(
        self,
        order: PaperOrder,
        pos: PaperPosition,
        quote: QuoteSnapshot,
        venue: str | None,
        fill_price: float,
        commission: float,
        fill_utc: datetime,
        et_date: date,
    ) -> PaperFill:
        gross_proceeds = fill_price * order.shares
        core_owned = self.managed_by_core and not self._emergency_flattening
        if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
            if not core_owned:
                settle_date = self.ledger.on_sell_fill(
                    order_id=order.order_id,
                    gross_proceeds=gross_proceeds,
                    commission=commission,
                    trade_date=et_date,
                )
            else:
                settle_date = self.ledger.calendar.next_settlement_date(et_date)
            net_proceeds = gross_proceeds - commission
            if net_proceeds >= 0.0:
                self._unsettled_by_date[settle_date] = (
                    self._unsettled_by_date.get(settle_date, 0.0) + net_proceeds
                )
        else:
            self._option_b_cash_delta += gross_proceeds - commission

        entry_comm_portion = pos.entry_commission * (order.shares / pos.shares)
        pos.entry_commission = max(0.0, pos.entry_commission - entry_comm_portion)
        pos.shares -= order.shares

        realized_price_pnl = (fill_price - pos.avg_entry_price) * order.shares
        entry_half_spread = max(0.0, (pos.entry_ask - pos.entry_bid) * 0.5)
        exit_half_spread = max(0.0, (quote.ask - quote.bid) * 0.5)
        spread_cost = (entry_half_spread + exit_half_spread) * order.shares
        commission_cost = entry_comm_portion + commission
        gross_pnl = realized_price_pnl + spread_cost
        net_pnl = realized_price_pnl - commission_cost

        self._realized_net_pnl += net_pnl
        self.completed_trades.append(
            CompletedPaperTrade(
                order_id=order.order_id,
                symbol=order.symbol,
                strategy=order.strategy,
                shares=order.shares,
                entry_price=pos.avg_entry_price,
                exit_price=fill_price,
                entry_ts=pos.entry_ts,
                exit_ts=fill_utc,
                gross_pnl=gross_pnl,
                spread_cost=spread_cost,
                commission_cost=commission_cost,
                net_pnl=net_pnl,
            )
        )

        if pos.shares == 0:
            del self.positions[order.symbol]
            if not core_owned:
                self._maybe_release_symbol_lock(order.symbol, pos.strategy)

        fill = PaperFill(
            order_id=order.order_id,
            symbol=order.symbol,
            venue=venue,
            strategy=order.strategy,
            side="SELL",
            shares=order.shares,
            fill_price=fill_price,
            commission=commission,
            ts_utc=fill_utc,
            realized_gross_pnl=gross_pnl,
            realized_net_pnl=net_pnl,
        )
        self.fills.append(fill)

        if order.order_id in self._flatten_orders:
            self._flatten_orders.discard(order.order_id)
            event_type = DecisionEventType.EXIT_EOD
        elif fill_price >= pos.avg_entry_price:
            event_type = DecisionEventType.EXIT_PROFIT
        else:
            event_type = DecisionEventType.EXIT_STOP

        if not core_owned:
            self._record_explanation(
                ts_utc=fill_utc,
                symbol=order.symbol,
                venue=venue or "UNKNOWN",
                strategy=order.strategy,
                event_type=event_type,
                shares=order.shares,
                limit_price=fill_price,
                reason_summary=f"Paper SELL limit filled @ ${fill_price:.2f} (Bid >= ${order.limit_price:.2f})",
                quote=quote,
                target_move=max(0.01, abs(fill_price - pos.avg_entry_price)),
                settled_cash=self.ledger.available_settled_cash(et_date),
            )
        return fill

    def _maybe_release_symbol_lock(self, symbol: str, strategy: str) -> None:
        if symbol in self.positions:
            return
        has_working = any(
            order.symbol == symbol and order.strategy == strategy
            for order in self.working_orders.values()
        )
        if not has_working:
            self.risk_guard.release_symbol_lock(symbol, strategy)

    def _record_explanation(
        self,
        ts_utc: datetime,
        symbol: str,
        venue: str,
        strategy: str,
        event_type: DecisionEventType,
        shares: int,
        limit_price: float,
        reason_summary: str,
        quote: QuoteSnapshot,
        target_move: float,
        settled_cash: float,
    ) -> None:
        if self.explanation_store is None:
            return
        cost_decision = evaluate_cost_gate(
            quote=quote,
            shares=max(1, shares),
            target_move_per_share=max(0.01, target_move),
            now_utc=ts_utc,
            config=self.config,
        )
        self.explanation_store.record(
            TradeExplanation(
                ts_utc=ts_utc,
                symbol=symbol,
                venue=venue,
                strategy=strategy,
                params_hash="paper",
                event_type=event_type,
                shares=shares,
                limit_price=limit_price,
                reason_summary=reason_summary,
                cost_check=cost_decision.snapshot,
                mode=self.risk_guard.mode,
                settled_cash=settled_cash,
                slot_label=f"1/{self.config.target_slots}",
                weekly_net_pnl=self._realized_net_pnl,
            )
        )


class PaperExecutionPort:
    """Thin ExecutionPort connecting StrategyCore to SimulatedPaperAdapter (Stage 2)."""

    def __init__(
        self,
        adapter: SimulatedPaperAdapter,
        min_increment_ticks: int | None = None,
    ) -> None:
        self.adapter = adapter
        self._min_increment_ticks = min_increment_ticks
        self._seq: int = 0
        self._cores: dict[tuple[str, str], Any] = {}
        self._order_owners: dict[str, tuple[str, str]] = {}

    def register_core(self, core: Any) -> None:
        """Register a StrategyCore instance to receive synchronous fill/cancel callbacks."""
        self._cores[(core.symbol.strip().upper(), core.strategy_name)] = core

    def next_order_id(self, side: Literal["BUY", "SELL"]) -> str:
        self._seq += 1
        return f"paper-{side.lower()}-{self._seq:06d}"

    def min_price_increment_ticks(self, symbol: str) -> int | None:
        return self._min_increment_ticks

    def submit_limit_order(
        self,
        order_id: str,
        side: Literal["BUY", "SELL"],
        shares: int,
        limit_price_ticks: int,
        reduce_only: bool,
        intent_meta: dict[str, Any],
    ) -> OrderSubmissionAck:
        sym = str(intent_meta["symbol"]).strip().upper()
        strat = str(intent_meta["strategy"])
        self._order_owners[order_id] = (sym, strat)
        intent = OrderIntent(
            order_id=order_id,
            symbol=sym,
            strategy=strat,
            side=side,
            shares=shares,
            limit_price=ticks_to_price(limit_price_ticks),
            target_move_per_share=float(intent_meta.get("target_move_per_share", 0.0)),
            quote=intent_meta["quote"],
            now_utc=intent_meta["now_utc"],
        )
        order = self.adapter.submit_limit_order(intent)
        if order.status == "REJECTED":
            return OrderSubmissionAck(
                order_id=order_id,
                accepted=False,
                exec_limit_price_ticks=limit_price_ticks,
                reject_reason=order.reason or "rejected",
            )
        core = self._cores.get((sym, strat))
        if core is not None:
            core.on_order_accepted(order_id)
            if order.status == "FILLED" and order.fill_price is not None:
                fill_ts = (
                    self.adapter.fills[-1].ts_utc
                    if self.adapter.fills and self.adapter.fills[-1].order_id == order_id
                    else intent.now_utc
                )
                core.on_order_filled(
                    FillEvent(
                        order_id=order_id,
                        side=side,
                        fill_price_ticks=price_to_ticks(order.fill_price),
                        fill_qty=order.filled_shares,
                        ts_utc=fill_ts,
                        is_final=True,
                    )
                )
        return OrderSubmissionAck(
            order_id=order_id,
            accepted=True,
            exec_limit_price_ticks=limit_price_ticks,
        )

    def cancel_order(self, order_id: str) -> None:
        self.adapter.cancel_order(order_id)
        owner = self._order_owners.get(order_id)
        if owner is not None:
            core = self._cores.get(owner)
            if core is not None:
                core.on_order_canceled(order_id)

    def process_quote(self, quote: QuoteSnapshot) -> list[PaperFill]:
        """Deliver L1 quote to SimulatedPaperAdapter, dispatch fills, then notify StrategyCores."""
        fills = self.adapter.on_quote(quote)
        sym = quote.symbol.strip().upper()
        for fill in fills:
            core = self._cores.get((fill.symbol.strip().upper(), fill.strategy))
            if core is not None:
                core.on_order_filled(
                    FillEvent(
                        order_id=fill.order_id,
                        side=fill.side,
                        fill_price_ticks=price_to_ticks(fill.fill_price),
                        fill_qty=fill.shares,
                        ts_utc=fill.ts_utc,
                        is_final=True,
                    )
                )
        for (core_sym, _), core in list(self._cores.items()):
            if core_sym == sym:
                core.on_quote_tick(quote)
        return fills

    def get_open_position_qty(self, symbol: str, strategy: str) -> int:
        pos = self.adapter.positions.get(symbol.strip().upper())
        if pos is None or pos.strategy != strategy:
            return 0
        return int(pos.shares)

    def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
        sym = symbol.strip().upper()
        out: list[OpenOrderView] = []
        for order in self.adapter.working_orders.values():
            if order.symbol == sym and order.strategy == strategy:
                out.append(
                    OpenOrderView(
                        order_id=order.order_id,
                        side=order.side,
                        leaves_qty=max(0, order.shares - order.filled_shares),
                        limit_price_ticks=price_to_ticks(order.limit_price),
                        is_pending_cancel=False,
                        is_inflight=False,
                    )
                )
        return out

    def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
        snap = self.adapter.get_account_snapshot()
        return AccountMetrics(
            current_equity=float(snap["equity"]),
            open_long_market_value=float(snap["open_long_market_value"]),
            open_buy_reserves=float(snap["open_buy_reserves"]),
        )
