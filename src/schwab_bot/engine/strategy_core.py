"""Unified broker-agnostic deterministic execution state machine (1:1 Rust-portable).

Shared across Stage 1 (NautilusTrader), Stage 2 (SimulatedPaperAdapter), and Stage 3
(SchwabLiveAdapter). Contains zero Pandas, NumPy, NautilusTrader, SQLite, or HTTP imports.
"""

from __future__ import annotations

import hashlib
import json
import math
import time as py_time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

from schwab_bot.config import AccountMode, BotConfig, commission_for_venue
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.execution_port import (
    AccountMetrics,
    ExecutionPort,
    FillEvent,
    LatencyEventRecord,
    OpenOrderView,
)
from schwab_bot.engine.ledger import UsMarketCalendar
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.engine.ticks import (
    TICKS_PER_DOLLAR,
    dollars_to_ticks,
    marketable_buy_limit_ticks,
    marketable_sell_limit_ticks,
    price_to_ticks,
    stop_price_ticks,
    target_price_ticks,
    ticks_to_price,
)
from schwab_bot.explainability.models import (
    CostCheckSnapshot,
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
    format_plain_english_narrative,
)
from schwab_bot.session import SessionMode, SessionPolicy
from schwab_bot.engine.signals import BarEvent, BarSignal, QuoteEvent, SignalEngine

_ET_TZ = ZoneInfo("America/New_York")
_EXTENDED_EARLY_CLOSE_CUTOFF_SEC = 16 * 3600 + 55 * 60  # 16:55 ET (5m before 17:00 ET half-day close)


def _is_valid_quote(quote: QuoteSnapshot | None) -> bool:
    if quote is None:
        return False
    return (
        math.isfinite(quote.bid)
        and math.isfinite(quote.ask)
        and quote.bid > 0.0
        and quote.ask > 0.0
        and quote.ask >= quote.bid
    )


def compute_params_hash(params: dict[str, float]) -> str:
    payload = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:10]


@dataclass(frozen=True, slots=True)
class _CoreDecision:
    action: Literal["HOLD", "ENTER_LONG", "EXIT_PROFIT", "EXIT_STOP", "EXIT_EOD"]
    limit_price_ticks: int | None
    target_move_ticks: int
    stop_price_ticks: int | None
    reason_summary: str
    indicators: dict[str, float]


class StrategyCore:
    """Single deterministic state machine driving Stage 1, Stage 2, and Stage 3 execution."""

    def __init__(
        self,
        *,
        symbol: str,
        venue: str,
        strategy_name: str,
        display_name: str,
        params: dict[str, float],
        bot_config: BotConfig,
        signal_engine: SignalEngine,
        execution_port: ExecutionPort,
        risk_guard: RiskGuard | None = None,
        explanation_store: ExplanationStore | None = None,
        trailing_stop: bool = False,
        max_exit_reprices: int = 3,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        self.symbol = symbol.strip().upper()
        self.venue = venue.strip().upper() or "UNKNOWN"
        self.strategy_name = strategy_name
        self.display_name = display_name
        self.params = dict(params)
        self.params_hash = compute_params_hash(self.params)
        self.bot_config = bot_config
        self.session_policy: SessionPolicy = bot_config.to_session_policy()
        self.signal_engine = signal_engine
        self.port = execution_port
        self.risk_guard = risk_guard
        self._fallback_calendar = UsMarketCalendar()
        self.explanation_store = explanation_store
        self.trailing_stop = bool(trailing_stop)
        self.max_exit_reprices = max(0, int(max_exit_reprices))
        self._clock_ns: Callable[[], int] = clock_ns or py_time.monotonic_ns

        self.explanations: list[TradeExplanation] = []
        self.latency_records: list[LatencyEventRecord] = []
        self._latency_by_order: dict[str, LatencyEventRecord] = {}
        self._reserved_entry_orders: set[str] = set()

        self._last_quote: QuoteSnapshot | None = None
        self._latest_raw_quote: QuoteSnapshot | None = None
        self._last_indicators: dict[str, float] = {}
        self._last_et_session_date: date | None = None

        self._pending_entry_order_id: str | None = None
        self._pending_entry_decision: _CoreDecision | None = None
        self._pending_entry_quote: QuoteSnapshot | None = None
        self._pending_entry_slot_label: str = f"0/{self.bot_config.target_slots}"
        self._pending_entry_cost_check: CostCheckSnapshot | None = None

        self._pending_exit_order_id: str | None = None
        self._pending_exit_event_type: DecisionEventType | None = None
        self._pending_exit_reason: str = ""
        self._pending_exit_indicators: dict[str, float] = {}
        self._pending_exit_quote: QuoteSnapshot | None = None
        self._active_exit_limit_ticks: int | None = None
        self._exit_reprice_attempts: int = 0
        self._pending_exit_reprice: tuple[_CoreDecision, QuoteSnapshot, int] | None = None
        self._eod_reprice_context: tuple[QuoteSnapshot, datetime, dict[str, float], int] | None = None

        self._entry_commission_charged: bool = False
        self._exit_commission_charged: bool = False
        self._active_entry_price_ticks: int | None = None
        self._active_entry_qty: int = 0
        self._active_entry_cost_total: float = 0.0
        self._active_target_ticks: int | None = None
        self._active_stop_ticks: int | None = None
        self._active_stop_pct: float = 0.0
        self._active_highest_ticks: int | None = None
        self._active_bars_held: int = 0
        self._active_slot_label: str = f"0/{self.bot_config.target_slots}"
        self._realized_weekly_pnl: float = 0.0

    # ------------------------------------------------------------------
    # Public deterministic event inputs
    # ------------------------------------------------------------------
    def on_quote_tick(self, quote: QuoteSnapshot) -> None:
        """React to live L1 quote ticks for stops, targets, reprices, EOD, and L1 entries."""
        recv_ns = self._clock_ns()
        self._latest_raw_quote = quote
        if not _is_valid_quote(quote):
            return

        self._last_quote = quote
        ts_utc = self._ensure_utc(quote.ts_utc)
        self._maybe_roll_session_date(ts_utc, quote)

        if self._handle_active_position_tick(quote, ts_utc, recv_ns):
            return
        if not self._is_flat_and_idle() or not self._is_entry_window(ts_utc):
            return

        q_event = QuoteEvent(
            ts_utc_ns=int(round(ts_utc.timestamp() * 1_000_000_000)),
            bid_ticks=price_to_ticks(quote.bid),
            ask_ticks=price_to_ticks(quote.ask),
            bid_size=int(quote.bid_size),
            ask_size=int(quote.ask_size),
            venue=quote.venue or self.venue,
        )
        q_sig = self.signal_engine.evaluate_quote_entry(
            q_event,
            min_increment_ticks=self.port.min_price_increment_ticks(self.symbol),
        )
        if q_sig is not None:
            decision = _CoreDecision(
                action="ENTER_LONG",
                limit_price_ticks=q_sig.limit_price_ticks,
                target_move_ticks=q_sig.target_move_ticks,
                stop_price_ticks=q_sig.stop_price_ticks,
                reason_summary=q_sig.reason,
                indicators=dict(q_sig.indicators),
            )
            signal_ns = self._clock_ns()
            self._try_submit_entry(decision, quote, ts_utc, recv_ns, signal_ns)

    def on_bar(self, bar: BarEvent) -> None:
        """Advance O(1) incremental indicators and execute bar-level lifecycle logic."""
        quote_recv_ns = self._clock_ns()
        bar_ts_utc = datetime.fromtimestamp(bar.ts_utc_ns / 1_000_000_000, tz=timezone.utc)
        quote = self._quote_for_bar(bar_ts_utc, bar)
        self._maybe_roll_session_date(bar_ts_utc, quote)

        bar_sig: BarSignal = self.signal_engine.on_bar(bar)
        indicators = dict(bar_sig.indicators)
        self._last_indicators = indicators

        et_dt = bar_ts_utc.astimezone(_ET_TZ)
        if self._should_flatten_now(et_dt, bar.et_seconds_from_midnight):
            self._enforce_eod_flat(quote, bar_ts_utc, et_dt, indicators, quote_recv_ns)
            return

        open_qty = self._open_position_qty()
        if open_qty > 0:
            self._active_bars_held += 1
            if math.isfinite(bar.high) and bar.high > 0.0:
                self._update_trailing_stop_ticks(price_to_ticks(bar.high))
            if self._pending_exit_order_id is None and not self._has_open_orders():
                exit_decision = self._check_bar_exit(
                    bar_low=bar.low,
                    bar_close=bar.close,
                    quote=quote,
                    bar_sig=bar_sig,
                    indicators=indicators,
                )
                if exit_decision is not None:
                    signal_ns = self._clock_ns()
                    self._submit_exit(exit_decision, open_qty, quote, quote_recv_ns, signal_ns)
            else:
                self._maybe_reprice_active_exit(quote, quote_recv_ns)
            return

        if not self._is_flat_and_idle() or not self._is_entry_window(bar_ts_utc):
            return

        if bar_sig.enter_long:
            entry_quote = quote
            if (
                self._latest_raw_quote is not None
                and not _is_valid_quote(self._latest_raw_quote)
                and abs(
                    (bar_ts_utc - self._ensure_utc(self._latest_raw_quote.ts_utc)).total_seconds()
                )
                * 1000.0
                <= self.bot_config.max_quote_age_ms
            ):
                entry_quote = self._latest_raw_quote

            limit_ticks: int | None = None
            stop_ticks: int | None = None
            if _is_valid_quote(entry_quote):
                ask_ticks = price_to_ticks(entry_quote.ask)
                limit_ticks = marketable_buy_limit_ticks(
                    ask_ticks,
                    min_increment_ticks=self.port.min_price_increment_ticks(self.symbol),
                )
                if bar_sig.stop_pct > 0.0:
                    stop_ticks = stop_price_ticks(limit_ticks, bar_sig.stop_pct)

            target_ticks = (
                dollars_to_ticks(bar_sig.target_move_per_share)
                if math.isfinite(bar_sig.target_move_per_share)
                and bar_sig.target_move_per_share > 0.0
                else 0
            )
            decision = _CoreDecision(
                action="ENTER_LONG",
                limit_price_ticks=limit_ticks,
                target_move_ticks=target_ticks,
                stop_price_ticks=stop_ticks,
                reason_summary=bar_sig.reason or f"{self.display_name} entry signal",
                indicators=indicators,
            )
            signal_ns = self._clock_ns()
            self._try_submit_entry(decision, entry_quote, bar_ts_utc, quote_recv_ns, signal_ns)

    def on_order_accepted(self, order_id: str) -> None:
        self._record_ack_ts(order_id)

    def on_order_filled(self, fill: FillEvent) -> None:
        self._record_ack_ts(fill.order_id)
        fill_utc = self._ensure_utc(fill.ts_utc)
        fill_et_date = fill_utc.astimezone(_ET_TZ).date()
        if fill.side == "BUY":
            self._handle_buy_fill(
                order_id=fill.order_id,
                fill_px_ticks=fill.fill_price_ticks,
                fill_qty=fill.fill_qty,
                fill_utc=fill_utc,
                fill_et_date=fill_et_date,
                is_final=fill.is_final,
            )
        elif fill.side == "SELL":
            self._handle_sell_fill(
                order_id=fill.order_id,
                fill_px_ticks=fill.fill_price_ticks,
                fill_qty=fill.fill_qty,
                fill_utc=fill_utc,
                fill_et_date=fill_et_date,
                is_final=fill.is_final,
            )

    def on_order_canceled(self, order_id: str) -> None:
        self._handle_order_terminal(order_id, rejected_reason=None)

    def on_order_expired(self, order_id: str) -> None:
        self._handle_order_terminal(order_id, rejected_reason=None)

    def on_order_rejected(self, order_id: str, reason: str = "") -> None:
        self._handle_order_terminal(order_id, rejected_reason=reason or "order rejected")

    def on_order_denied(self, order_id: str, reason: str = "") -> None:
        self._handle_order_terminal(order_id, rejected_reason=reason or "order denied")

    def on_stop(self) -> None:
        self._eod_reprice_context = None
        self._pending_exit_reprice = None
        self._maybe_release_symbol_lock()

    # ------------------------------------------------------------------
    # Internal trade lifecycle handlers
    # ------------------------------------------------------------------
    def _handle_buy_fill(
        self,
        *,
        order_id: str,
        fill_px_ticks: int,
        fill_qty: int,
        fill_utc: datetime,
        fill_et_date: date,
        is_final: bool,
    ) -> None:
        fill_px = ticks_to_price(fill_px_ticks)
        comm = 0.0
        if not self._entry_commission_charged:
            comm = commission_for_venue(self.venue)
            self._entry_commission_charged = True

        if self.risk_guard is not None and order_id in self._reserved_entry_orders:
            self.risk_guard.ledger.on_buy_fill(
                order_id=order_id,
                filled_notional=fill_px * fill_qty,
                commission=comm,
                is_final=is_final,
            )
            if is_final:
                self._reserved_entry_orders.discard(order_id)

        prev_qty = self._active_entry_qty
        new_qty = prev_qty + fill_qty
        self._active_entry_cost_total += fill_px * fill_qty + comm
        self._active_entry_qty = new_qty
        if prev_qty == 0 or self._active_entry_price_ticks is None:
            self._active_entry_price_ticks = fill_px_ticks
        else:
            weighted = (self._active_entry_price_ticks * prev_qty + fill_px_ticks * fill_qty) // new_qty
            self._active_entry_price_ticks = max(1, weighted)

        avg_entry_ticks = self._active_entry_price_ticks or fill_px_ticks
        self._active_highest_ticks = max(self._active_highest_ticks or avg_entry_ticks, fill_px_ticks)
        decision = self._pending_entry_decision
        if decision is not None:
            self._active_target_ticks = target_price_ticks(avg_entry_ticks, decision.target_move_ticks)
            if decision.stop_price_ticks is not None and avg_entry_ticks > 0:
                stop_pct = max(
                    0.0,
                    float(self.params.get("stop_pct", self.params.get("trailing_stop_pct", 0.01))),
                )
                self._active_stop_pct = stop_pct
                self._active_stop_ticks = (
                    stop_price_ticks(avg_entry_ticks, stop_pct)
                    if stop_pct > 0.0
                    else decision.stop_price_ticks
                )
        if prev_qty == 0:
            self._active_bars_held = 0
        self._active_slot_label = self._pending_entry_slot_label

        quote = self._pending_entry_quote or self._fallback_quote(fill_utc, fill_px)
        target_move_dollars = (
            decision.target_move_ticks / TICKS_PER_DOLLAR if decision is not None else 0.05
        )
        cost_snap = self._pending_entry_cost_check or self._snapshot_for_quote(
            quote=quote,
            shares=fill_qty,
            target_move=target_move_dollars,
            now_utc=fill_utc,
        )
        self._record_explanation(
            ts_utc=fill_utc,
            trade_date=fill_et_date,
            event_type=DecisionEventType.ENTRY_FILLED,
            shares=fill_qty,
            limit_price=fill_px,
            reason_summary=(
                decision.reason_summary if decision else f"{self.display_name} entry filled"
            ),
            indicators=decision.indicators if decision else self._last_indicators,
            cost_check=cost_snap,
            slot_label=self._active_slot_label,
        )
        if is_final:
            self._pending_entry_order_id = None
            self._pending_entry_decision = None
            self._pending_entry_quote = None
            self._pending_entry_cost_check = None

    def _handle_sell_fill(
        self,
        *,
        order_id: str,
        fill_px_ticks: int,
        fill_qty: int,
        fill_utc: datetime,
        fill_et_date: date,
        is_final: bool,
    ) -> None:
        fill_px = ticks_to_price(fill_px_ticks)
        comm = 0.0
        if not self._exit_commission_charged:
            comm = commission_for_venue(self.venue)
            self._exit_commission_charged = True

        if self.risk_guard is not None and self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
            self.risk_guard.ledger.on_sell_fill(
                order_id=order_id,
                gross_proceeds=fill_px * fill_qty,
                commission=comm,
                trade_date=fill_et_date,
            )

        entry_avg = (
            ticks_to_price(self._active_entry_price_ticks)
            if self._active_entry_price_ticks is not None
            else fill_px
        )
        entry_portion = (
            self._active_entry_cost_total * (fill_qty / self._active_entry_qty)
            if self._active_entry_qty > 0
            else entry_avg * fill_qty
        )
        self._active_entry_cost_total = max(0.0, self._active_entry_cost_total - entry_portion)
        self._active_entry_qty = max(0, self._active_entry_qty - fill_qty)
        self._realized_weekly_pnl += fill_px * fill_qty - comm - entry_portion

        event_type = self._pending_exit_event_type or (
            DecisionEventType.EXIT_PROFIT if fill_px >= entry_avg else DecisionEventType.EXIT_STOP
        )
        quote = self._pending_exit_quote or self._fallback_quote(fill_utc, fill_px)
        cost_snap = self._snapshot_for_quote(
            quote=quote,
            shares=fill_qty,
            target_move=max(1e-4, abs(fill_px - entry_avg)),
            now_utc=fill_utc,
        )
        self._record_explanation(
            ts_utc=fill_utc,
            trade_date=fill_et_date,
            event_type=event_type,
            shares=fill_qty,
            limit_price=fill_px,
            reason_summary=self._pending_exit_reason or f"{self.display_name} exit filled",
            indicators=self._pending_exit_indicators or self._last_indicators,
            cost_check=cost_snap,
            slot_label=self._active_slot_label,
        )

        if is_final:
            self._pending_exit_order_id = None
            self._pending_exit_event_type = None
            self._pending_exit_reason = ""
            self._pending_exit_indicators = {}
            self._pending_exit_quote = None
            self._active_exit_limit_ticks = None

        if self._open_position_qty() == 0:
            self._reset_active_position_state()
            self._maybe_release_symbol_lock()

    def _handle_active_position_tick(
        self,
        quote: QuoteSnapshot,
        ts_utc: datetime,
        recv_ns: int,
    ) -> bool:
        if not _is_valid_quote(quote):
            return False
        open_qty = self._open_position_qty()
        et_dt = ts_utc.astimezone(_ET_TZ)
        et_sec = et_dt.hour * 3600 + et_dt.minute * 60 + et_dt.second
        if self._should_flatten_now(et_dt, et_sec):
            self._enforce_eod_flat(quote, ts_utc, et_dt, self._last_indicators, recv_ns)
            return True

        if open_qty <= 0:
            return False

        bid_ticks = price_to_ticks(quote.bid)
        self._update_trailing_stop_ticks(bid_ticks)
        if self._pending_exit_order_id is not None or self._has_open_orders():
            self._maybe_reprice_active_exit(quote, recv_ns)
            return True

        decision: _CoreDecision | None = None
        if self._active_stop_ticks is not None and bid_ticks <= self._active_stop_ticks:
            decision = _CoreDecision(
                action="EXIT_STOP",
                limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
                target_move_ticks=0,
                stop_price_ticks=None,
                reason_summary=(
                    f"Quote bid ${quote.bid:.2f} hit stop ${ticks_to_price(self._active_stop_ticks):.2f}"
                ),
                indicators=dict(self._last_indicators),
            )
        elif self._active_target_ticks is not None and bid_ticks >= self._active_target_ticks:
            decision = _CoreDecision(
                action="EXIT_PROFIT",
                limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
                target_move_ticks=0,
                stop_price_ticks=None,
                reason_summary=(
                    f"Quote bid ${quote.bid:.2f} reached target ${ticks_to_price(self._active_target_ticks):.2f}"
                ),
                indicators=dict(self._last_indicators),
            )

        if decision is not None:
            signal_ns = self._clock_ns()
            self._submit_exit(decision, open_qty, quote, recv_ns, signal_ns)
        return True

    def _maybe_reprice_active_exit(self, quote: QuoteSnapshot, recv_ns: int) -> bool:
        if not _is_valid_quote(quote):
            return False
        if self._active_exit_limit_ticks is None:
            return False
        if self._pending_exit_event_type not in (
            DecisionEventType.EXIT_STOP,
            DecisionEventType.EXIT_PROFIT,
        ):
            return False
        if self._exit_reprice_attempts >= self.max_exit_reprices:
            return False
        if self._pending_exit_reprice is not None or self._eod_reprice_context is not None:
            return False
        if self._open_position_qty() <= 0:
            return False

        bid_ticks = price_to_ticks(quote.bid)
        if bid_ticks >= self._active_exit_limit_ticks:
            return False

        orders = self._open_orders()
        if any(o.side == "SELL" and o.is_inflight for o in orders):
            return False
        open_sells = [o for o in orders if o.side == "SELL" and not o.is_pending_cancel]
        if not open_sells:
            return False

        new_limit_ticks = self._marketable_exit_ticks(bid_ticks)
        if new_limit_ticks >= self._active_exit_limit_ticks:
            return False

        base_reason = (
            self._pending_exit_reason.split(" [Reprice #")[0]
            if self._pending_exit_reason
            else self._pending_exit_event_type.value
        )
        attempt_num = self._exit_reprice_attempts + 1
        reprice_decision = _CoreDecision(
            action=self._pending_exit_event_type.value,  # type: ignore[arg-type]
            limit_price_ticks=new_limit_ticks,
            target_move_ticks=0,
            stop_price_ticks=None,
            reason_summary=f"{base_reason} [Reprice #{attempt_num} @ ${ticks_to_price(new_limit_ticks):.4f}]",
            indicators=dict(self._pending_exit_indicators or self._last_indicators),
        )
        self._exit_reprice_attempts = attempt_num
        self._pending_exit_reprice = (reprice_decision, quote, recv_ns)
        for o in open_sells:
            self.port.cancel_order(o.order_id)
        return True

    def _check_bar_exit(
        self,
        *,
        bar_low: float,
        bar_close: float,
        quote: QuoteSnapshot,
        bar_sig: BarSignal,
        indicators: dict[str, float],
    ) -> _CoreDecision | None:
        if not _is_valid_quote(quote):
            return None
        bid_ticks = price_to_ticks(quote.bid)
        low_ticks = price_to_ticks(bar_low) if math.isfinite(bar_low) and bar_low > 0.0 else bid_ticks
        close_ticks = price_to_ticks(bar_close) if math.isfinite(bar_close) and bar_close > 0.0 else bid_ticks
        max_hold = int(self.params.get("max_hold_bars", 0))

        if self._active_stop_ticks is not None and (
            low_ticks <= self._active_stop_ticks or close_ticks <= self._active_stop_ticks
        ):
            return _CoreDecision(
                action="EXIT_STOP",
                limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
                target_move_ticks=0,
                stop_price_ticks=None,
                reason_summary=f"Stop triggered @ ${ticks_to_price(self._active_stop_ticks):.2f}",
                indicators=indicators,
            )
        if self._active_target_ticks is not None and close_ticks >= self._active_target_ticks:
            return _CoreDecision(
                action="EXIT_PROFIT",
                limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
                target_move_ticks=0,
                stop_price_ticks=None,
                reason_summary=f"Profit target reached @ ${ticks_to_price(self._active_target_ticks):.2f}",
                indicators=indicators,
            )
        if max_hold > 0 and self._active_bars_held >= max_hold:
            action: Literal["EXIT_PROFIT", "EXIT_STOP"] = (
                "EXIT_PROFIT"
                if self._active_entry_price_ticks is not None
                and close_ticks >= self._active_entry_price_ticks
                else "EXIT_STOP"
            )
            return _CoreDecision(
                action=action,
                limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
                target_move_ticks=0,
                stop_price_ticks=None,
                reason_summary=f"Max hold {max_hold} bars reached",
                indicators=indicators,
            )
        if bar_sig.exit_long:
            action = (
                "EXIT_PROFIT"
                if self._active_entry_price_ticks is not None
                and close_ticks >= self._active_entry_price_ticks
                else "EXIT_STOP"
            )
            return _CoreDecision(
                action=action,
                limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
                target_move_ticks=0,
                stop_price_ticks=None,
                reason_summary=bar_sig.reason or "Strategy exit signal",
                indicators=indicators,
            )
        return None

    def _enforce_eod_flat(
        self,
        quote: QuoteSnapshot,
        ts_utc: datetime,
        et_dt: datetime,
        indicators: dict[str, float],
        recv_ns: int,
    ) -> None:
        if not _is_valid_quote(quote):
            return
        self._pending_exit_reprice = None
        orders = self._open_orders()
        if self._pending_entry_order_id is not None:
            for o in orders:
                if o.order_id == self._pending_entry_order_id and not o.is_pending_cancel:
                    self.port.cancel_order(o.order_id)

        open_qty = self._open_position_qty()
        if open_qty <= 0:
            return

        bid_ticks = price_to_ticks(quote.bid)
        eod_limit_ticks = self._marketable_exit_ticks(bid_ticks)
        open_sells = [o for o in orders if o.side == "SELL" and not o.is_inflight]
        inflight_sells = [o for o in orders if o.side == "SELL" and o.is_inflight]
        if open_sells:
            stale_orders = [
                o
                for o in open_sells
                if not o.is_pending_cancel
                and (
                    self._pending_exit_event_type != DecisionEventType.EXIT_EOD
                    or o.limit_price_ticks > eod_limit_ticks
                )
            ]
            if stale_orders:
                self._eod_reprice_context = (quote, et_dt, dict(indicators), recv_ns)
                for o in stale_orders:
                    self.port.cancel_order(o.order_id)
            return

        if inflight_sells:
            return

        self._submit_eod_exit(open_qty, quote, et_dt, indicators, recv_ns)

    def _submit_eod_exit(
        self,
        open_qty: int,
        quote: QuoteSnapshot,
        et_dt: datetime,
        indicators: dict[str, float],
        recv_ns: int,
    ) -> None:
        bid_ticks = price_to_ticks(quote.bid)
        decision = _CoreDecision(
            action="EXIT_EOD",
            limit_price_ticks=self._marketable_exit_ticks(bid_ticks),
            target_move_ticks=0,
            stop_price_ticks=None,
            reason_summary=(
                f"EOD flat exit at {et_dt.strftime('%H:%M')} ET "
                f"(>= {self.bot_config.eod_flat_et} ET)"
            ),
            indicators=indicators,
        )
        signal_ns = self._clock_ns()
        self._submit_exit(decision, open_qty, quote, recv_ns, signal_ns)

    def _try_submit_entry(
        self,
        decision: _CoreDecision,
        quote: QuoteSnapshot,
        now_utc: datetime,
        quote_recv_ns: int,
        signal_ns: int,
    ) -> None:
        et_date = now_utc.astimezone(_ET_TZ).date()
        target_move_dollars = decision.target_move_ticks / TICKS_PER_DOLLAR
        if not _is_valid_quote(quote):
            cost_decision = evaluate_cost_gate(
                quote=quote,
                shares=1,
                target_move_per_share=max(1e-4, target_move_dollars),
                now_utc=now_utc,
                config=self.bot_config,
            )
            safe_limit = (
                ticks_to_price(decision.limit_price_ticks)
                if decision.limit_price_ticks is not None
                else 0.0
            )
            self._record_skip(
                now_utc=now_utc,
                trade_date=et_date,
                event_type=DecisionEventType.SKIPPED_COST_GATE,
                shares=0,
                limit_price=safe_limit,
                decision=decision,
                block_reason=cost_decision.reason,
                cost_check=cost_decision.snapshot,
                slot_label=f"0/{self.bot_config.target_slots}",
            )
            return

        min_inc = self.port.min_price_increment_ticks(self.symbol)
        raw_limit_ticks = (
            decision.limit_price_ticks
            if decision.limit_price_ticks is not None and decision.limit_price_ticks > 0
            else price_to_ticks(quote.ask)
        )
        limit_ticks = marketable_buy_limit_ticks(raw_limit_ticks, min_increment_ticks=min_inc)
        limit_price = ticks_to_price(limit_ticks)

        shares, slot_label, skip_event, skip_reason = self._compute_entry_shares(
            limit_price=limit_price,
            as_of=et_date,
            quote=quote,
        )
        if skip_event is not None or shares <= 0:
            cost_snap = self._snapshot_for_quote(
                quote=quote,
                shares=max(1, shares),
                target_move=target_move_dollars,
                now_utc=now_utc,
            )
            self._record_skip(
                now_utc=now_utc,
                trade_date=et_date,
                event_type=skip_event or DecisionEventType.SKIPPED_RISK_LIMIT,
                shares=max(0, shares),
                limit_price=limit_price,
                decision=decision,
                block_reason=skip_reason,
                cost_check=cost_snap,
                slot_label=slot_label,
            )
            return

        order_id = self.port.next_order_id("BUY")
        cost_decision = evaluate_cost_gate(
            quote=quote,
            shares=shares,
            target_move_per_share=target_move_dollars,
            now_utc=now_utc,
            config=self.bot_config,
        )

        if self.risk_guard is not None:
            metrics = self.port.get_account_metrics(self.symbol, quote)
            intent = OrderIntent(
                order_id=order_id,
                symbol=self.symbol,
                strategy=self.strategy_name,
                side="BUY",
                shares=shares,
                limit_price=limit_price,
                target_move_per_share=target_move_dollars,
                quote=quote,
                now_utc=now_utc,
            )
            risk_decision = self.risk_guard.try_acquire_and_reserve_entry(
                intent=intent,
                current_equity=metrics.current_equity,
                open_long_market_value=metrics.open_long_market_value,
                open_buy_reserves=metrics.open_buy_reserves,
                reserve_cash=True,
            )
            if not risk_decision.allowed:
                self._record_skip(
                    now_utc=now_utc,
                    trade_date=et_date,
                    event_type=risk_decision.event_type or DecisionEventType.SKIPPED_RISK_LIMIT,
                    shares=shares,
                    limit_price=limit_price,
                    decision=decision,
                    block_reason=risk_decision.reason,
                    cost_check=cost_decision.snapshot,
                    slot_label=slot_label,
                )
                return
            if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
                self._reserved_entry_orders.add(order_id)
        elif not cost_decision.passed:
            self._record_skip(
                now_utc=now_utc,
                trade_date=et_date,
                event_type=DecisionEventType.SKIPPED_COST_GATE,
                shares=shares,
                limit_price=limit_price,
                decision=decision,
                block_reason=cost_decision.reason,
                cost_check=cost_decision.snapshot,
                slot_label=slot_label,
            )
            return

        self._entry_commission_charged = False
        self._pending_entry_order_id = order_id
        self._pending_entry_decision = decision
        self._pending_entry_quote = quote
        self._pending_entry_slot_label = slot_label
        self._pending_entry_cost_check = cost_decision.snapshot

        emit_ns = self._clock_ns()
        self._record_latency(order_id, "ENTER_LONG", quote_recv_ns, signal_ns, emit_ns)

        ack = self.port.submit_limit_order(
            order_id=order_id,
            side="BUY",
            shares=shares,
            limit_price_ticks=limit_ticks,
            reduce_only=False,
            intent_meta={
                "symbol": self.symbol,
                "venue": self.venue,
                "strategy": self.strategy_name,
                "target_move_per_share": target_move_dollars,
                "quote": quote,
                "now_utc": now_utc,
                "order_session": self.session_policy.order_session,
            },
        )
        if not ack.accepted:
            self._handle_order_terminal(order_id, rejected_reason=ack.reject_reason or "rejected")

    def _submit_exit(
        self,
        decision: _CoreDecision,
        shares: int,
        quote: QuoteSnapshot,
        quote_recv_ns: int,
        signal_ns: int,
        *,
        is_reprice: bool = False,
    ) -> None:
        bid_ticks = price_to_ticks(quote.bid)
        limit_ticks = decision.limit_price_ticks or self._marketable_exit_ticks(bid_ticks)
        order_id = self.port.next_order_id("SELL")

        self._exit_commission_charged = False
        self._pending_exit_order_id = order_id
        self._pending_exit_event_type = DecisionEventType[decision.action]
        self._pending_exit_reason = decision.reason_summary
        self._pending_exit_indicators = dict(decision.indicators)
        self._pending_exit_quote = quote
        self._active_exit_limit_ticks = limit_ticks
        if not is_reprice:
            self._exit_reprice_attempts = 0

        emit_ns = self._clock_ns()
        self._record_latency(order_id, decision.action, quote_recv_ns, signal_ns, emit_ns)

        ack = self.port.submit_limit_order(
            order_id=order_id,
            side="SELL",
            shares=shares,
            limit_price_ticks=limit_ticks,
            reduce_only=True,
            intent_meta={
                "symbol": self.symbol,
                "venue": self.venue,
                "strategy": self.strategy_name,
                "target_move_per_share": 0.0,
                "quote": quote,
                "now_utc": quote.ts_utc,
                "order_session": self.session_policy.order_session,
            },
        )
        if not ack.accepted:
            self._handle_order_terminal(order_id, rejected_reason=ack.reject_reason or "rejected")

    def _handle_order_terminal(self, order_id: str, rejected_reason: str | None) -> None:
        if order_id == self._pending_entry_order_id:
            if self.risk_guard is not None:
                if order_id in self._reserved_entry_orders:
                    self.risk_guard.ledger.on_buy_cancel(order_id)
                    self._reserved_entry_orders.discard(order_id)
                self._maybe_release_symbol_lock()
            if rejected_reason is not None and self._pending_entry_decision is not None:
                now_utc = (
                    self._ensure_utc(self._pending_entry_quote.ts_utc)
                    if self._pending_entry_quote
                    else datetime.now(timezone.utc)
                )
                et_date = now_utc.astimezone(_ET_TZ).date()
                quote = self._pending_entry_quote or self._fallback_quote(now_utc, 1.0)
                target_move = self._pending_entry_decision.target_move_ticks / TICKS_PER_DOLLAR
                cost_snap = self._pending_entry_cost_check or self._snapshot_for_quote(
                    quote, 1, target_move, now_utc
                )
                lim_px = (
                    ticks_to_price(self._pending_entry_decision.limit_price_ticks)
                    if self._pending_entry_decision.limit_price_ticks is not None
                    else float(quote.ask)
                )
                self._record_explanation(
                    ts_utc=now_utc,
                    trade_date=et_date,
                    event_type=DecisionEventType.SKIPPED_RISK_LIMIT,
                    shares=0,
                    limit_price=lim_px,
                    reason_summary=f"{self._pending_entry_decision.reason_summary} [Order rejected: {rejected_reason}]",
                    indicators=self._pending_entry_decision.indicators,
                    cost_check=cost_snap,
                    slot_label=self._pending_entry_slot_label,
                )
            self._pending_entry_order_id = None
            self._pending_entry_decision = None
            self._pending_entry_quote = None
            self._pending_entry_cost_check = None
            return

        if (
            order_id == self._pending_exit_order_id
            or self._eod_reprice_context is not None
            or self._pending_exit_reprice is not None
        ):
            if order_id == self._pending_exit_order_id:
                self._pending_exit_order_id = None
                self._pending_exit_event_type = None
                self._pending_exit_reason = ""
                self._pending_exit_indicators = {}
                self._pending_exit_quote = None
                self._active_exit_limit_ticks = None
            if rejected_reason is not None:
                self._eod_reprice_context = None
                self._pending_exit_reprice = None
                return

            has_active_sell = any(o.side == "SELL" for o in self._open_orders())
            open_qty = self._open_position_qty()
            if self._eod_reprice_context is not None:
                self._pending_exit_reprice = None
                if not has_active_sell and open_qty > 0:
                    quote, et_dt, indicators, recv_ns = self._eod_reprice_context
                    self._eod_reprice_context = None
                    self._submit_eod_exit(open_qty, quote, et_dt, indicators, recv_ns)
            elif self._pending_exit_reprice is not None:
                if not has_active_sell and open_qty > 0:
                    decision, quote, recv_ns = self._pending_exit_reprice
                    self._pending_exit_reprice = None
                    self._submit_exit(
                        decision,
                        open_qty,
                        quote,
                        recv_ns,
                        self._clock_ns(),
                        is_reprice=True,
                    )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _compute_entry_shares(
        self,
        *,
        limit_price: float,
        as_of: date,
        quote: QuoteSnapshot,
    ) -> tuple[int, str, DecisionEventType | None, str]:
        if limit_price <= 0.0:
            return (
                0,
                f"0/{self.bot_config.target_slots}",
                DecisionEventType.SKIPPED_RISK_LIMIT,
                "non-positive limit price",
            )
        if self.risk_guard is None:
            shares = math.floor(self.bot_config.min_slot_notional / limit_price)
            return shares, f"1/{self.bot_config.target_slots}", None, ""

        if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
            alloc = self.risk_guard.ledger.compute_slot_allocation(
                as_of=as_of,
                limit_price=limit_price,
                config=self.bot_config,
            )
            slot_label = f"{alloc.active_slots}/{self.bot_config.target_slots}"
            if alloc.shares <= 0:
                avail = self.risk_guard.ledger.available_settled_cash(as_of)
                return (
                    0,
                    slot_label,
                    DecisionEventType.SKIPPED_T1_CASH,
                    f"available settled cash ${avail:.2f} below slot minimum ${self.bot_config.min_slot_notional:.2f}",
                )
            return alloc.shares, slot_label, None, ""

        metrics = self.port.get_account_metrics(self.symbol, quote)
        avail_eq = max(0.0, metrics.current_equity - metrics.open_long_market_value - metrics.open_buy_reserves)
        if avail_eq < self.bot_config.min_slot_notional:
            return (
                0,
                f"0/{self.bot_config.target_slots}",
                DecisionEventType.SKIPPED_RISK_LIMIT,
                f"available 1.0x equity ${avail_eq:.2f} below slot minimum ${self.bot_config.min_slot_notional:.2f}",
            )
        active_slots = max(
            1,
            min(self.bot_config.target_slots, int(avail_eq // self.bot_config.min_slot_notional)),
        )
        shares = math.floor((avail_eq / active_slots) / limit_price)
        slot_label = f"{active_slots}/{self.bot_config.target_slots}"
        if shares <= 0:
            return 0, slot_label, DecisionEventType.SKIPPED_RISK_LIMIT, "computed 0 whole shares"
        return shares, slot_label, None, ""

    def _owns_or_unlocked(self) -> bool:
        if self.risk_guard is None:
            return True
        owner = self.risk_guard.symbol_lock_owner(self.symbol)
        return owner is None or owner == self.strategy_name

    def _open_position_qty(self) -> int:
        if not self._owns_or_unlocked():
            return 0
        return max(0, int(self.port.get_open_position_qty(self.symbol, self.strategy_name)))

    def _open_orders(self) -> list[OpenOrderView]:
        if not self._owns_or_unlocked():
            return []
        return list(self.port.get_open_orders(self.symbol, self.strategy_name))

    def _has_open_orders(self) -> bool:
        return len(self._open_orders()) > 0

    def _is_flat_and_idle(self) -> bool:
        return (
            self._open_position_qty() == 0
            and self._pending_entry_order_id is None
            and not self._has_open_orders()
        )

    def _calendar(self) -> UsMarketCalendar:
        if self.risk_guard is not None:
            return self.risk_guard.ledger.calendar
        return self._fallback_calendar

    def _should_flatten_now(self, et_dt: datetime, et_sec: int) -> bool:
        cal = self._calendar()
        if cal.is_early_close(et_dt.date()):
            if (
                self.session_policy.mode == SessionMode.REGULAR_ONLY
                and et_sec >= (cal.market_close_seconds_et(et_dt.date()) - 300)
            ):
                return True
            if (
                self.session_policy.mode == SessionMode.EXTENDED_HOURS
                and et_sec >= _EXTENDED_EARLY_CLOSE_CUTOFF_SEC
            ):
                return True
        return self.session_policy.should_flatten(et_sec, et_dt.weekday())

    def _is_entry_window(self, ts_utc: datetime) -> bool:
        et_dt = ts_utc.astimezone(_ET_TZ)
        cal = self._calendar()
        is_trading_day = (
            cal.is_trading_day(et_dt.date())
            if self.risk_guard is not None
            else et_dt.weekday() < 5
        )
        et_sec = et_dt.hour * 3600 + et_dt.minute * 60 + et_dt.second
        if cal.is_early_close(et_dt.date()):
            if (
                self.session_policy.mode == SessionMode.REGULAR_ONLY
                and et_sec >= (cal.market_close_seconds_et(et_dt.date()) - 300)
            ):
                return False
            if (
                self.session_policy.mode == SessionMode.EXTENDED_HOURS
                and et_sec >= _EXTENDED_EARLY_CLOSE_CUTOFF_SEC
            ):
                return False
        return self.session_policy.is_entry_allowed(
            et_sec=et_sec,
            et_weekday=et_dt.weekday(),
            is_trading_day=is_trading_day,
        )

    def _marketable_exit_ticks(self, bid_ticks: int) -> int:
        return marketable_sell_limit_ticks(
            bid_ticks,
            self.bot_config.max_exit_slippage_pct,
            min_increment_ticks=self.port.min_price_increment_ticks(self.symbol),
        )

    def _update_trailing_stop_ticks(self, high_ticks: int) -> None:
        if not self.trailing_stop or self._active_stop_pct <= 0.0:
            return
        self._active_highest_ticks = max(self._active_highest_ticks or high_ticks, high_ticks)
        trail = stop_price_ticks(self._active_highest_ticks, self._active_stop_pct)
        self._active_stop_ticks = max(self._active_stop_ticks or 0, trail)

    def _maybe_roll_session_date(self, ts_utc: datetime, quote: QuoteSnapshot) -> None:
        if self.risk_guard is None:
            return
        et_date = ts_utc.astimezone(_ET_TZ).date()
        if self._last_et_session_date is None:
            self._last_et_session_date = et_date
            return
        if et_date > self._last_et_session_date:
            self._last_et_session_date = et_date
            metrics = self.port.get_account_metrics(self.symbol, quote)
            self.risk_guard.reset_daily_equity(metrics.current_equity)

    def _maybe_release_symbol_lock(self) -> None:
        if self.risk_guard is None:
            return
        if self._open_position_qty() > 0 or self._has_open_orders():
            return
        self.risk_guard.release_symbol_lock(self.symbol, self.strategy_name)

    def _reset_active_position_state(self) -> None:
        self._active_entry_price_ticks = None
        self._active_entry_qty = 0
        self._active_entry_cost_total = 0.0
        self._active_target_ticks = None
        self._active_stop_ticks = None
        self._active_stop_pct = 0.0
        self._active_highest_ticks = None
        self._active_bars_held = 0
        self._active_exit_limit_ticks = None
        self._exit_reprice_attempts = 0
        self._pending_exit_reprice = None
        self._eod_reprice_context = None

    def _quote_for_bar(self, bar_ts_utc: datetime, bar: BarEvent) -> QuoteSnapshot:
        if _is_valid_quote(self._last_quote):
            assert self._last_quote is not None
            return self._last_quote
        if (
            math.isfinite(bar.bid)
            and math.isfinite(bar.ask)
            and bar.bid > 0.0
            and bar.ask >= bar.bid
        ):
            return QuoteSnapshot(
                symbol=self.symbol,
                venue=bar.venue or self.venue,
                bid=bar.bid,
                ask=bar.ask,
                bid_size=max(1, int(bar.bid_size)),
                ask_size=max(1, int(bar.ask_size)),
                ts_utc=bar_ts_utc,
            )
        return self._fallback_quote(bar_ts_utc, bar.close)

    def _fallback_quote(self, ts_utc: datetime, ref_price: float) -> QuoteSnapshot:
        bid = round(max(1e-4, ref_price - 0.01), 4)
        ask = round(max(bid, ref_price + 0.01), 4)
        return QuoteSnapshot(
            symbol=self.symbol,
            venue=self.venue,
            bid=bid,
            ask=ask,
            bid_size=100,
            ask_size=100,
            ts_utc=ts_utc,
        )

    def _snapshot_for_quote(
        self,
        quote: QuoteSnapshot,
        shares: int,
        target_move: float,
        now_utc: datetime,
    ) -> CostCheckSnapshot:
        safe_target = float(target_move) if math.isfinite(target_move) else 0.0
        return evaluate_cost_gate(
            quote=quote,
            shares=max(1, shares),
            target_move_per_share=max(1e-4, safe_target),
            now_utc=now_utc,
            config=self.bot_config,
        ).snapshot

    def _record_skip(
        self,
        *,
        now_utc: datetime,
        trade_date: date,
        event_type: DecisionEventType,
        shares: int,
        limit_price: float,
        decision: _CoreDecision,
        block_reason: str,
        cost_check: CostCheckSnapshot,
        slot_label: str,
    ) -> None:
        self._record_explanation(
            ts_utc=now_utc,
            trade_date=trade_date,
            event_type=event_type,
            shares=shares,
            limit_price=limit_price,
            reason_summary=f"{decision.reason_summary} [Blocked: {block_reason}]",
            indicators=decision.indicators,
            cost_check=cost_check,
            slot_label=slot_label,
        )

    def _record_explanation(
        self,
        *,
        ts_utc: datetime,
        trade_date: date,
        event_type: DecisionEventType,
        shares: int,
        limit_price: float,
        reason_summary: str,
        indicators: dict[str, float],
        cost_check: CostCheckSnapshot,
        slot_label: str,
    ) -> TradeExplanation:
        mode = self.risk_guard.mode if self.risk_guard is not None else self.bot_config.mode
        if self.risk_guard is None:
            settled_cash = 0.0
        elif mode == AccountMode.OPTION_A_CASH_T1:
            settled_cash = self.risk_guard.ledger.available_settled_cash(trade_date)
        else:
            quote = self._last_quote or self._fallback_quote(ts_utc, limit_price)
            m = self.port.get_account_metrics(self.symbol, quote)
            settled_cash = max(0.0, m.current_equity - m.open_long_market_value - m.open_buy_reserves)

        event = TradeExplanation(
            ts_utc=ts_utc,
            symbol=self.symbol,
            venue=self.venue,
            strategy=self.strategy_name,
            params_hash=self.params_hash,
            event_type=event_type,
            shares=shares,
            limit_price=limit_price,
            reason_summary=reason_summary,
            indicators=indicators,
            cost_check=cost_check,
            mode=mode,
            settled_cash=settled_cash,
            slot_label=slot_label,
            weekly_net_pnl=self._realized_weekly_pnl,
        )
        if self.explanation_store is not None:
            saved = self.explanation_store.record(event)
        else:
            saved = event.model_copy(
                update={"narrative": format_plain_english_narrative(event)}
            )
        self.explanations.append(saved)
        return saved

    def _record_latency(
        self,
        order_id: str,
        action: str,
        ts_quote_recv_ns: int,
        ts_signal_ns: int,
        ts_order_emit_ns: int,
    ) -> None:
        rec = LatencyEventRecord(
            order_id=order_id,
            symbol=self.symbol,
            action=action,
            ts_quote_recv_ns=ts_quote_recv_ns,
            ts_signal_ns=max(ts_quote_recv_ns, ts_signal_ns),
            ts_order_emit_ns=max(ts_signal_ns, ts_order_emit_ns),
        )
        self.latency_records.append(rec)
        self._latency_by_order[order_id] = rec

    def _record_ack_ts(self, order_id: str) -> None:
        rec = self._latency_by_order.get(order_id)
        if rec is not None and rec.ts_broker_ack_ns is None:
            rec.ts_broker_ack_ns = max(rec.ts_order_emit_ns, self._clock_ns())

    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
