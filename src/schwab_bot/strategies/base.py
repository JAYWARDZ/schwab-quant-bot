"""Shared NautilusTrader strategy base, typed signal models, and vectorized helpers."""

from __future__ import annotations

import hashlib
import json
import math
import time as py_time
from collections import deque
from collections.abc import Iterable
from datetime import date, datetime, time, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

import msgspec
import numpy as np
import pandas as pd
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.events import (
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
)
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy
from pydantic import BaseModel, Field

from schwab_bot.config import AccountMode, BotConfig, commission_for_venue
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import InsufficientSettledCashError
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.explainability.models import (
    CostCheckSnapshot,
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
    format_plain_english_narrative,
)

_ET_TZ = ZoneInfo("America/New_York")
_RTH_OPEN_ET = time(9, 30)
_NON_INDICATOR_COLS = frozenset(
    {
        "enter_long",
        "exit_long",
        "reason",
        "target_move_per_share",
        "stop_pct",
    }
)


def parse_et_time(hh_mm: str) -> time:
    """Parse an HH:MM Eastern Time string into a datetime.time object."""
    hour_str, minute_str = hh_mm.strip().split(":", maxsplit=1)
    return time(int(hour_str), int(minute_str))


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


def marketable_buy_limit(ask: float, min_increment: float | None = None) -> float:
    """Round an ask price up to the valid US equity tick (>= $1.00: $0.01, < $1.00: $0.0001)."""
    if not math.isfinite(ask) or ask <= 0.0:
        raise ValueError(f"ask price must be finite and positive (got {ask})")
    tick = 0.01 if ask >= 1.0 else 0.0001
    if min_increment is not None and math.isfinite(min_increment) and min_increment > tick:
        tick = float(min_increment)
    decimals = 2 if abs(tick - 0.01) < 1e-9 else 4
    return round(math.ceil((ask - 1e-12) / tick) * tick, decimals)


def marketable_sell_limit(
    bid: float,
    slippage_pct: float,
    min_increment: float | None = None,
) -> float:
    """Compute a marketable sell limit floored to the valid US equity tick."""
    if not math.isfinite(bid) or bid <= 0.0:
        raise ValueError(f"bid price must be finite and positive (got {bid})")
    raw = bid * (1.0 - max(0.0, float(slippage_pct)))
    tick = 0.01 if raw >= 1.0 else 0.0001
    if min_increment is not None and math.isfinite(min_increment) and min_increment > tick:
        tick = float(min_increment)
    decimals = 2 if abs(tick - 0.01) < 1e-9 else 4
    floored = round(math.floor((raw + 1e-12) / tick) * tick, decimals)
    return max(tick, floored)


def compute_open_buy_reserves(
    orders_open: Iterable[Any],
    orders_inflight: Iterable[Any],
) -> float:
    """Sum remaining BUY notional across open and inflight orders, deduplicated by order ID."""
    pending_orders = {
        order.client_order_id: order
        for order in (*orders_open, *orders_inflight)
    }
    return sum(
        float(order.leaves_qty) * float(order.price)
        for order in pending_orders.values()
        if order.is_buy
    )


def prepare_bar_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV + L1 quote columns and add Eastern Time session columns."""
    if df.empty:
        out = df.copy()
        out["et_ts"] = pd.Series(dtype="datetime64[ns, America/New_York]")
        out["et_time"] = pd.Series(dtype="object")
        out["session_date"] = pd.Series(dtype="object")
        out["mins_from_open"] = pd.Series(dtype="int64")
        return out

    out = df.copy()
    ts_utc = pd.to_datetime(out["ts_utc"], utc=True)
    et_ts = ts_utc.dt.tz_convert(_ET_TZ)
    out["ts_utc"] = ts_utc
    out["et_ts"] = et_ts
    out["et_time"] = et_ts.dt.time
    out["session_date"] = et_ts.dt.date
    out["mins_from_open"] = (et_ts.dt.hour - 9) * 60 + (et_ts.dt.minute - 30)

    for col in ("open", "high", "low", "close"):
        out[col] = out[col].astype("float64")
    out["volume"] = out["volume"].astype("float64")

    if "bid" not in out.columns:
        out["bid"] = np.maximum(1e-4, out["close"] - 0.01)
    else:
        out["bid"] = out["bid"].astype("float64")
    if "ask" not in out.columns:
        out["ask"] = np.maximum(out["bid"], out["close"] + 0.01)
    else:
        out["ask"] = out["ask"].astype("float64")
    if "bid_size" not in out.columns:
        out["bid_size"] = 100.0
    else:
        out["bid_size"] = out["bid_size"].astype("float64")
    if "ask_size" not in out.columns:
        out["ask_size"] = 100.0
    else:
        out["ask_size"] = out["ask_size"].astype("float64")
    return out


def compute_rvol(
    volume: pd.Series,
    window: int = 20,
    min_periods: int = 5,
) -> pd.Series:
    """Compute relative volume ratio against a rolling baseline."""
    win = max(1, int(window))
    min_p = min(max(1, int(min_periods)), win)
    baseline = volume.rolling(window=win, min_periods=min_p).mean().clip(lower=1.0)
    return (volume / baseline).fillna(1.0).astype("float64")


def compute_intraday_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    session_date: pd.Series,
) -> pd.Series:
    """Compute cumulative intraday VWAP resetting on each US Eastern session date."""
    typical_px = (high + low + close) / 3.0
    cum_pv = (typical_px * volume).groupby(session_date, sort=False).cumsum()
    cum_vol = volume.groupby(session_date, sort=False).cumsum().clip(lower=1.0)
    return (cum_pv / cum_vol).astype("float64")


def build_signal_frame(
    index: pd.Index,
    enter_long: pd.Series,
    exit_long: pd.Series,
    reason: pd.Series | np.ndarray | list[str],
    target_move_per_share: pd.Series | np.ndarray | float,
    stop_pct: pd.Series | np.ndarray | float,
    **indicators: pd.Series,
) -> pd.DataFrame:
    """Assemble standardized signal DataFrame consumed by VectorBT and Nautilus strategies."""
    data: dict[str, Any] = {
        "enter_long": pd.Series(enter_long, index=index).fillna(False).astype(bool),
        "exit_long": pd.Series(exit_long, index=index).fillna(False).astype(bool),
        "reason": pd.Series(reason, index=index).fillna("").astype(str),
        "target_move_per_share": pd.Series(target_move_per_share, index=index).astype("float64"),
        "stop_pct": pd.Series(stop_pct, index=index).astype("float64"),
    }
    for key, series in indicators.items():
        data[key] = pd.Series(series, index=index).astype("float64")
    return pd.DataFrame(data, index=index)


class SignalDecision(BaseModel):
    """Point-in-time action emitted by an explainable long-only strategy."""

    action: Literal["HOLD", "ENTER_LONG", "EXIT_PROFIT", "EXIT_STOP", "EXIT_EOD"]
    limit_price: float | None = None
    target_move_per_share: float = 0.0
    stop_price: float | None = None
    reason_summary: str = ""
    indicators: dict[str, float] = Field(default_factory=dict)


class StrategyMeta(BaseModel):
    """Metadata, plain-English guide, and parameter grid for a strategy."""

    name: str
    display_name: str
    archetype: str
    plain_english_guide: str
    default_params: dict[str, float]
    param_grid: dict[str, list[float]]


class StrategyLatencyEvent(BaseModel):
    """Nanosecond quote-to-signal-to-order telemetry recorded per submitted order."""

    order_id: str
    symbol: str
    action: str
    ts_quote_recv_ns: int
    ts_signal_ns: int
    ts_order_emit_ns: int
    ts_broker_ack_ns: int | None = None

    @property
    def internal_engine_us(self) -> float:
        """Internal quote/bar receive to order emission latency in microseconds."""
        return (self.ts_order_emit_ns - self.ts_quote_recv_ns) / 1000.0


class ExplainableStrategyConfig(StrategyConfig, frozen=True):
    """Serializable NautilusTrader StrategyConfig for explainable long-only strategies."""

    instrument_id: str
    bar_type: str
    venue: str = "NASDAQ"
    params: dict[str, float] = msgspec.field(default_factory=dict)
    eod_flat_et: str = "15:55"
    max_exit_slippage_pct: float = 0.005
    max_exit_reprices: int = 5


class BaseExplainableStrategy(Strategy):
    """Shared NautilusTrader Strategy enforcing RiskGuard, 15:55 ET flat, and explainability."""

    trailing_stop: bool = False
    max_history_bars: int = 420

    def __init__(
        self,
        config: ExplainableStrategyConfig,
        bot_config: BotConfig | None = None,
        risk_guard: RiskGuard | None = None,
        explanation_store: ExplanationStore | None = None,
    ) -> None:
        super().__init__(config)
        self.bot_config = bot_config or BotConfig(
            eod_flat_et=config.eod_flat_et,
            max_exit_slippage_pct=config.max_exit_slippage_pct,
        )
        self.risk_guard = risk_guard
        self.explanation_store = explanation_store

        self.instrument_id = InstrumentId.from_str(config.instrument_id)
        self.bar_type = BarType.from_str(config.bar_type)
        self.symbol = self.instrument_id.symbol.value
        self.venue_str = config.venue.strip().upper() or self.instrument_id.venue.value
        self._eod_flat_time = parse_et_time(config.eod_flat_et)
        self.max_exit_reprices = max(0, int(config.max_exit_reprices))

        meta = self.meta()
        self.params: dict[str, float] = {**meta.default_params, **dict(config.params)}
        self.params_hash = hashlib.sha256(
            json.dumps(self.params, sort_keys=True).encode("utf-8")
        ).hexdigest()[:8]

        self.explanations: list[TradeExplanation] = []
        self.latency_records: list[StrategyLatencyEvent] = []
        self._latency_by_order: dict[str, StrategyLatencyEvent] = {}

        self._instrument: Instrument | None = None
        self._bar_history: deque[dict[str, Any]] = deque(maxlen=self.max_history_bars)
        self._last_quote: QuoteSnapshot | None = None
        self._latest_raw_quote: QuoteSnapshot | None = None
        self._last_quote_recv_ns: int = 0
        self._last_indicators: dict[str, float] = {}

        self._pending_entry_order_id: str | None = None
        self._pending_entry_decision: SignalDecision | None = None
        self._pending_entry_quote: QuoteSnapshot | None = None
        self._pending_entry_slot_label: str = f"1/{self.bot_config.target_slots}"
        self._pending_entry_cost_check: CostCheckSnapshot | None = None
        self._entry_commission_charged: bool = False
        self._reserved_entry_orders: set[str] = set()

        self._pending_exit_order_id: str | None = None
        self._pending_exit_event_type: DecisionEventType | None = None
        self._pending_exit_reason: str = ""
        self._pending_exit_indicators: dict[str, float] = {}
        self._pending_exit_quote: QuoteSnapshot | None = None
        self._exit_commission_charged: bool = False
        self._active_exit_limit_price: float | None = None
        self._exit_reprice_attempts: int = 0
        self._pending_exit_reprice: tuple[SignalDecision, QuoteSnapshot, int] | None = None
        self._eod_reprice_context: tuple[QuoteSnapshot, datetime, dict[str, float], int] | None = None

        self._active_entry_price: float | None = None
        self._active_entry_qty: int = 0
        self._active_entry_cost_total: float = 0.0
        self._active_target_price: float | None = None
        self._active_stop_price: float | None = None
        self._active_stop_pct: float = 0.0
        self._active_highest_price: float | None = None
        self._active_bars_held: int = 0
        self._active_slot_label: str = f"1/{self.bot_config.target_slots}"
        self._realized_weekly_pnl: float = 0.0
        self._last_et_session_date: date | None = None

    @classmethod
    def meta(cls) -> StrategyMeta:
        """Return strategy metadata, plain-English guide, and parameter grid."""
        raise NotImplementedError

    @classmethod
    def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
        """Vectorized bar-level signal evaluation shared between VectorBT and NautilusTrader."""
        raise NotImplementedError

    def on_start(self) -> None:
        """Subscribe to L1 quotes and bars on strategy startup."""
        self._instrument = self.cache.instrument(self.instrument_id)
        self.subscribe_quote_ticks(self.instrument_id)
        self.subscribe_bars(self.bar_type)

    def on_stop(self) -> None:
        """Release any dangling symbol lock held by this strategy on stop."""
        self._eod_reprice_context = None
        self._pending_exit_reprice = None
        if self.risk_guard is not None and self._open_position_qty() == 0:
            self.risk_guard.release_symbol_lock(self.symbol, self.meta().name)

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """Update latest L1 NBBO snapshot, manage live exits, and evaluate quote hooks."""
        recv_ns = py_time.monotonic_ns()
        ts_utc = self._ns_to_utc(int(tick.ts_event))
        quote = QuoteSnapshot(
            symbol=self.symbol,
            venue=self.venue_str,
            bid=float(tick.bid_price),
            ask=float(tick.ask_price),
            bid_size=int(tick.bid_size),
            ask_size=int(tick.ask_size),
            ts_utc=ts_utc,
        )
        self._latest_raw_quote = quote
        if not _is_valid_quote(quote):
            return
        self._last_quote = quote
        self._last_quote_recv_ns = recv_ns
        self._maybe_roll_session_date(ts_utc, quote)

        if self._handle_active_position_tick(quote, ts_utc, recv_ns):
            return

        if self._is_flat_and_idle() and self._is_rth_entry_window(ts_utc):
            decision = self._evaluate_quote_entry(quote)
            if decision is not None and decision.action == "ENTER_LONG":
                signal_ns = py_time.monotonic_ns()
                self._try_submit_entry(decision, quote, ts_utc, recv_ns, signal_ns)

    def on_bar(self, bar: Bar) -> None:
        """Evaluate vectorized bar signals, enforce 15:55 ET flat exit, and submit entries."""
        recv_ns = py_time.monotonic_ns()
        quote_recv_ns = recv_ns
        bar_ts_utc = self._ns_to_utc(int(bar.ts_event))
        close_px = float(bar.close)
        quote = self._quote_for_bar(bar_ts_utc, close_px)
        self._maybe_roll_session_date(bar_ts_utc, quote)

        self._bar_history.append(
            {
                "ts_utc": bar_ts_utc,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": close_px,
                "volume": int(bar.volume),
                "bid": quote.bid,
                "ask": quote.ask,
                "bid_size": quote.bid_size,
                "ask_size": quote.ask_size,
                "venue": self.venue_str,
            }
        )

        hist_df = pd.DataFrame(self._bar_history)
        sig_df = self.evaluate_signals_df(hist_df, self.params)
        row = sig_df.iloc[-1]
        indicators = {
            col: float(row[col])
            for col in sig_df.columns
            if col not in _NON_INDICATOR_COLS and pd.notna(row[col])
        }
        self._last_indicators = indicators

        et_dt = bar_ts_utc.astimezone(_ET_TZ)
        if et_dt.time() >= self._eod_flat_time:
            self._enforce_eod_flat(quote, bar_ts_utc, et_dt, indicators, quote_recv_ns)
            return

        open_qty = self._open_position_qty()
        if open_qty > 0:
            self._active_bars_held += 1
            self._update_trailing_stop(float(bar.high))
            if self._pending_exit_order_id is None and not self._has_open_orders():
                exit_decision = self._check_bar_exit(
                    bar_low=float(bar.low),
                    bar_close=close_px,
                    quote=quote,
                    row=row,
                    indicators=indicators,
                )
                if exit_decision is not None:
                    signal_ns = py_time.monotonic_ns()
                    self._submit_exit(exit_decision, open_qty, quote, quote_recv_ns, signal_ns)
            else:
                self._maybe_reprice_active_exit(quote, quote_recv_ns)
            return

        if not self._is_flat_and_idle() or not self._is_rth_entry_window(bar_ts_utc):
            return

        if bool(row["enter_long"]):
            entry_quote = quote
            if (
                self._latest_raw_quote is not None
                and not _is_valid_quote(self._latest_raw_quote)
                and abs((bar_ts_utc - self._latest_raw_quote.ts_utc).total_seconds()) * 1000.0
                <= self.bot_config.max_quote_age_ms
            ):
                entry_quote = self._latest_raw_quote
            stop_pct = float(row["stop_pct"])
            target_move = float(row["target_move_per_share"])
            limit_px = (
                self._marketable_entry_price(entry_quote.ask)
                if _is_valid_quote(entry_quote)
                else float(entry_quote.ask)
            )
            stop_px = round(limit_px * (1.0 - stop_pct), 4) if stop_pct > 0.0 and math.isfinite(limit_px) else None
            decision = SignalDecision(
                action="ENTER_LONG",
                limit_price=limit_px,
                target_move_per_share=target_move,
                stop_price=stop_px,
                reason_summary=str(row["reason"]) or f"{self.meta().display_name} entry signal",
                indicators=indicators,
            )
            signal_ns = py_time.monotonic_ns()
            self._try_submit_entry(decision, entry_quote, bar_ts_utc, quote_recv_ns, signal_ns)

    def on_order_accepted(self, event: OrderAccepted) -> None:
        """Record broker/engine acceptance timestamp for latency telemetry."""
        self._record_ack_ts(str(event.client_order_id))

    def on_order_filled(self, event: OrderFilled) -> None:
        """Update SettledCashLedger, RiskGuard symbol locks, and TradeExplanation logs."""
        order_id = str(event.client_order_id)
        self._record_ack_ts(order_id)

        fill_px = float(event.last_px)
        fill_qty = int(event.last_qty)
        fill_utc = self._ns_to_utc(int(event.ts_event))
        fill_et_date = fill_utc.astimezone(_ET_TZ).date()
        order = self.cache.order(event.client_order_id)
        is_final = bool(order.is_closed) if order is not None else True

        if event.order_side == OrderSide.BUY:
            self._handle_buy_fill(order_id, fill_px, fill_qty, fill_utc, fill_et_date, is_final)
        elif event.order_side == OrderSide.SELL:
            self._handle_sell_fill(order_id, fill_px, fill_qty, fill_utc, fill_et_date, is_final)

    def _handle_buy_fill(
        self,
        order_id: str,
        fill_px: float,
        fill_qty: int,
        fill_utc: datetime,
        fill_et_date: date,
        is_final: bool,
    ) -> None:
        comm = 0.0
        if not self._entry_commission_charged:
            comm = commission_for_venue(self.venue_str)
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
        self._active_entry_price = (
            (self._active_entry_cost_total - comm) / new_qty
            if prev_qty == 0
            else ((self._active_entry_price or fill_px) * prev_qty + fill_px * fill_qty) / new_qty
        )
        self._active_highest_price = max(self._active_highest_price or fill_px, fill_px)
        decision = self._pending_entry_decision
        if decision is not None:
            self._active_target_price = fill_px + decision.target_move_per_share
            if decision.stop_price is not None and fill_px > 0.0:
                stop_pct = max(
                    0.0,
                    float(self.params.get("stop_pct", self.params.get("trailing_stop_pct", 0.01))),
                )
                self._active_stop_pct = stop_pct
                self._active_stop_price = (
                    round(fill_px * (1.0 - stop_pct), 4) if stop_pct > 0 else decision.stop_price
                )
        self._active_bars_held = 0
        self._active_slot_label = self._pending_entry_slot_label

        quote = self._pending_entry_quote or self._quote_for_bar(fill_utc, fill_px)
        cost_snap = self._pending_entry_cost_check or self._snapshot_for_quote(
            quote=quote,
            shares=fill_qty,
            target_move=decision.target_move_per_share if decision else 0.05,
            now_utc=fill_utc,
        )
        self._record_explanation(
            ts_utc=fill_utc,
            trade_date=fill_et_date,
            event_type=DecisionEventType.ENTRY_FILLED,
            shares=fill_qty,
            limit_price=fill_px,
            reason_summary=(
                decision.reason_summary if decision else f"{self.meta().display_name} entry filled"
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
        order_id: str,
        fill_px: float,
        fill_qty: int,
        fill_utc: datetime,
        fill_et_date: date,
        is_final: bool,
    ) -> None:
        comm = 0.0
        if not self._exit_commission_charged:
            comm = commission_for_venue(self.venue_str)
            self._exit_commission_charged = True

        if (
            self.risk_guard is not None
            and self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1
        ):
            self.risk_guard.ledger.on_sell_fill(
                order_id=order_id,
                gross_proceeds=fill_px * fill_qty,
                commission=comm,
                trade_date=fill_et_date,
            )

        entry_avg = self._active_entry_price or fill_px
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
        quote = self._pending_exit_quote or self._quote_for_bar(fill_utc, fill_px)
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
            reason_summary=self._pending_exit_reason or f"{event_type.value} filled @ ${fill_px:.2f}",
            indicators=self._pending_exit_indicators or self._last_indicators,
            cost_check=cost_snap,
            slot_label=self._active_slot_label,
        )

        if self._open_position_qty() == 0:
            if self.risk_guard is not None:
                self.risk_guard.release_symbol_lock(self.symbol, self.meta().name)
            self._reset_active_position_state()

        if is_final:
            self._pending_exit_order_id = None
            self._pending_exit_event_type = None
            self._pending_exit_reason = ""
            self._pending_exit_indicators = {}
            self._pending_exit_quote = None
            self._active_exit_limit_price = None

    def on_order_canceled(self, event: OrderCanceled) -> None:
        """Release buy cash reservation and symbol lock, and submit pending EOD reprice if queued."""
        self._handle_entry_terminal(str(event.client_order_id), rejected_reason=None)

    def on_order_expired(self, event: OrderExpired) -> None:
        """Release buy cash reservation and symbol lock when an entry order expires."""
        self._handle_entry_terminal(str(event.client_order_id), rejected_reason=None)

    def on_order_rejected(self, event: OrderRejected) -> None:
        """Release reservation/lock and record SKIPPED_RISK_LIMIT on order rejection."""
        self._handle_entry_terminal(str(event.client_order_id), rejected_reason=str(event.reason))

    def on_order_denied(self, event: OrderDenied) -> None:
        """Release reservation/lock and record SKIPPED_RISK_LIMIT on Nautilus RiskEngine denial."""
        self._handle_entry_terminal(str(event.client_order_id), rejected_reason=str(event.reason))

    def _evaluate_quote_entry(self, quote: QuoteSnapshot) -> SignalDecision | None:
        """Optional quote-tick entry hook overridden by tick-reactive strategies."""
        return None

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
        if et_dt.time() >= self._eod_flat_time:
            self._enforce_eod_flat(quote, ts_utc, et_dt, self._last_indicators, recv_ns)
            return True

        if open_qty <= 0:
            return False

        self._update_trailing_stop(quote.bid)
        if self._pending_exit_order_id is not None or self._has_open_orders():
            self._maybe_reprice_active_exit(quote, recv_ns)
            return True

        decision: SignalDecision | None = None
        if self._active_stop_price is not None and quote.bid <= self._active_stop_price:
            decision = SignalDecision(
                action="EXIT_STOP",
                limit_price=self._marketable_exit_price(quote.bid),
                reason_summary=(
                    f"Quote bid ${quote.bid:.2f} hit stop ${self._active_stop_price:.2f}"
                ),
                indicators=self._last_indicators,
            )
        elif self._active_target_price is not None and quote.bid >= self._active_target_price:
            decision = SignalDecision(
                action="EXIT_PROFIT",
                limit_price=self._marketable_exit_price(quote.bid),
                reason_summary=(
                    f"Quote bid ${quote.bid:.2f} reached target ${self._active_target_price:.2f}"
                ),
                indicators=self._last_indicators,
            )

        if decision is not None:
            signal_ns = py_time.monotonic_ns()
            self._submit_exit(decision, open_qty, quote, recv_ns, signal_ns)
        return True

    def _maybe_reprice_active_exit(self, quote: QuoteSnapshot, recv_ns: int) -> bool:
        if not _is_valid_quote(quote):
            return False
        if self._active_exit_limit_price is None:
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
        if quote.bid >= self._active_exit_limit_price - 1e-9:
            return False

        inflight_sells = [
            order
            for order in self.cache.orders_inflight(instrument_id=self.instrument_id)
            if order.is_sell
        ]
        if inflight_sells:
            return False

        open_sells = [
            order
            for order in self.cache.orders_open(instrument_id=self.instrument_id)
            if order.is_sell and not order.is_pending_cancel
        ]
        if not open_sells:
            return False

        new_limit = self._marketable_exit_price(quote.bid)
        target_limit_val = float(self._make_price(new_limit))
        if target_limit_val >= self._active_exit_limit_price - 1e-9:
            return False

        base_reason = (
            self._pending_exit_reason.split(" [Reprice #")[0]
            if self._pending_exit_reason
            else self._pending_exit_event_type.value
        )
        attempt_num = self._exit_reprice_attempts + 1
        reprice_decision = SignalDecision(
            action=self._pending_exit_event_type.value,
            limit_price=new_limit,
            reason_summary=f"{base_reason} [Reprice #{attempt_num} @ ${new_limit:.4f}]",
            indicators=dict(self._pending_exit_indicators or self._last_indicators),
        )
        self._exit_reprice_attempts = attempt_num
        self._pending_exit_reprice = (reprice_decision, quote, recv_ns)
        for order in open_sells:
            self.cancel_order(order)
        return True

    def _check_bar_exit(
        self,
        bar_low: float,
        bar_close: float,
        quote: QuoteSnapshot,
        row: pd.Series,
        indicators: dict[str, float],
    ) -> SignalDecision | None:
        max_hold = int(self.params.get("max_hold_bars", 0))
        if self._active_stop_price is not None and (
            bar_low <= self._active_stop_price or bar_close <= self._active_stop_price
        ):
            return SignalDecision(
                action="EXIT_STOP",
                limit_price=self._marketable_exit_price(quote.bid),
                reason_summary=f"Stop triggered @ ${self._active_stop_price:.2f}",
                indicators=indicators,
            )
        if self._active_target_price is not None and bar_close >= self._active_target_price:
            return SignalDecision(
                action="EXIT_PROFIT",
                limit_price=self._marketable_exit_price(quote.bid),
                reason_summary=f"Profit target reached @ ${self._active_target_price:.2f}",
                indicators=indicators,
            )
        if max_hold > 0 and self._active_bars_held >= max_hold:
            action: Literal["EXIT_PROFIT", "EXIT_STOP"] = (
                "EXIT_PROFIT"
                if self._active_entry_price is not None and bar_close >= self._active_entry_price
                else "EXIT_STOP"
            )
            return SignalDecision(
                action=action,
                limit_price=self._marketable_exit_price(quote.bid),
                reason_summary=f"Max hold {max_hold} bars reached",
                indicators=indicators,
            )
        if bool(row["exit_long"]):
            action = (
                "EXIT_PROFIT"
                if self._active_entry_price is not None and bar_close >= self._active_entry_price
                else "EXIT_STOP"
            )
            return SignalDecision(
                action=action,
                limit_price=self._marketable_exit_price(quote.bid),
                reason_summary=str(row["reason"]) or "Strategy exit signal",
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
        if self._pending_entry_order_id is not None:
            pending = self._find_open_order(self._pending_entry_order_id)
            if pending is not None and pending.is_open and not pending.is_pending_cancel:
                self.cancel_order(pending)

        open_qty = self._open_position_qty()
        if open_qty <= 0:
            return

        eod_limit_px = self._marketable_exit_price(quote.bid)
        target_limit_val = float(self._make_price(eod_limit_px))
        open_sells = [
            order
            for order in self.cache.orders_open(instrument_id=self.instrument_id)
            if order.is_sell
        ]
        inflight_sells = [
            order
            for order in self.cache.orders_inflight(instrument_id=self.instrument_id)
            if order.is_sell
        ]
        if open_sells:
            stale_orders = [
                order
                for order in open_sells
                if not order.is_pending_cancel
                and (
                    self._pending_exit_event_type != DecisionEventType.EXIT_EOD
                    or float(order.price) > target_limit_val + 1e-9
                )
            ]
            if stale_orders:
                self._eod_reprice_context = (quote, et_dt, dict(indicators), recv_ns)
                for order in stale_orders:
                    self.cancel_order(order)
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
        decision = SignalDecision(
            action="EXIT_EOD",
            limit_price=self._marketable_exit_price(quote.bid),
            reason_summary=(
                f"EOD flat exit at {et_dt.strftime('%H:%M')} ET "
                f"(>= {self.config.eod_flat_et} ET)"
            ),
            indicators=indicators,
        )
        signal_ns = py_time.monotonic_ns()
        self._submit_exit(decision, open_qty, quote, recv_ns, signal_ns)

    def _try_submit_entry(
        self,
        decision: SignalDecision,
        quote: QuoteSnapshot,
        now_utc: datetime,
        quote_recv_ns: int,
        signal_ns: int,
    ) -> None:
        et_date = now_utc.astimezone(_ET_TZ).date()
        if not _is_valid_quote(quote):
            safe_target = (
                float(decision.target_move_per_share)
                if math.isfinite(decision.target_move_per_share)
                else 0.0
            )
            cost_decision = evaluate_cost_gate(
                quote=quote,
                shares=1,
                target_move_per_share=max(1e-4, safe_target),
                now_utc=now_utc,
                config=self.bot_config,
            )
            safe_limit = (
                float(decision.limit_price)
                if decision.limit_price is not None and math.isfinite(decision.limit_price)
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
        raw_limit = float(decision.limit_price if decision.limit_price is not None else quote.ask)
        limit_price = self._marketable_entry_price(raw_limit) if raw_limit > 0.0 and math.isfinite(raw_limit) else raw_limit
        shares, slot_label, skip_event, skip_reason = self._compute_entry_shares(
            limit_price=limit_price,
            as_of=et_date,
        )
        if skip_event is not None or shares <= 0:
            cost_snap = self._snapshot_for_quote(
                quote=quote,
                shares=max(1, shares),
                target_move=decision.target_move_per_share,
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

        order = self.order_factory.limit(
            instrument_id=self.instrument_id,
            order_side=OrderSide.BUY,
            quantity=self._make_qty(shares),
            price=self._make_price(limit_price),
            time_in_force=TimeInForce.GTC,
        )
        order_id = str(order.client_order_id)
        exec_limit_px = float(order.price)
        cost_decision = evaluate_cost_gate(
            quote=quote,
            shares=shares,
            target_move_per_share=decision.target_move_per_share,
            now_utc=now_utc,
            config=self.bot_config,
        )

        if self.risk_guard is not None:
            current_equity, open_val, open_reserves = self._current_equity_and_exposure(quote)
            intent = OrderIntent(
                order_id=order_id,
                symbol=self.symbol,
                strategy=self.meta().name,
                side="BUY",
                shares=shares,
                limit_price=exec_limit_px,
                target_move_per_share=decision.target_move_per_share,
                quote=quote,
                now_utc=now_utc,
            )
            risk_decision = self.risk_guard.evaluate_entry(
                intent=intent,
                current_equity=current_equity,
                open_long_market_value=open_val,
                open_buy_reserves=open_reserves,
            )
            if not risk_decision.allowed:
                self._record_skip(
                    now_utc=now_utc,
                    trade_date=et_date,
                    event_type=risk_decision.event_type or DecisionEventType.SKIPPED_RISK_LIMIT,
                    shares=shares,
                    limit_price=exec_limit_px,
                    decision=decision,
                    block_reason=risk_decision.reason,
                    cost_check=cost_decision.snapshot,
                    slot_label=slot_label,
                )
                return

            if not self.risk_guard.acquire_symbol_lock(self.symbol, self.meta().name):
                self._record_skip(
                    now_utc=now_utc,
                    trade_date=et_date,
                    event_type=DecisionEventType.SKIPPED_SYMBOL_LOCK,
                    shares=shares,
                    limit_price=exec_limit_px,
                    decision=decision,
                    block_reason="symbol locked",
                    cost_check=cost_decision.snapshot,
                    slot_label=slot_label,
                )
                return

            if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
                try:
                    self.risk_guard.ledger.reserve_buy(
                        order_id=order_id,
                        notional=shares * exec_limit_px,
                        commission=commission_for_venue(self.venue_str),
                        as_of=et_date,
                    )
                    self._reserved_entry_orders.add(order_id)
                except InsufficientSettledCashError as exc:
                    self._maybe_release_symbol_lock()
                    self._record_skip(
                        now_utc=now_utc,
                        trade_date=et_date,
                        event_type=DecisionEventType.SKIPPED_T1_CASH,
                        shares=shares,
                        limit_price=exec_limit_px,
                        decision=decision,
                        block_reason=str(exc),
                        cost_check=cost_decision.snapshot,
                        slot_label=slot_label,
                    )
                    return
        elif not cost_decision.passed:
            self._record_skip(
                now_utc=now_utc,
                trade_date=et_date,
                event_type=DecisionEventType.SKIPPED_COST_GATE,
                shares=shares,
                limit_price=exec_limit_px,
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

        self.submit_order(order)
        emit_ns = py_time.monotonic_ns()
        self._record_latency(order_id, "ENTER_LONG", quote_recv_ns, signal_ns, emit_ns)

    def _record_skip(
        self,
        now_utc: datetime,
        trade_date: date,
        event_type: DecisionEventType,
        shares: int,
        limit_price: float,
        decision: SignalDecision,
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

    def _submit_exit(
        self,
        decision: SignalDecision,
        shares: int,
        quote: QuoteSnapshot,
        quote_recv_ns: int,
        signal_ns: int,
        *,
        is_reprice: bool = False,
    ) -> None:
        limit_px = float(decision.limit_price or self._marketable_exit_price(quote.bid))
        order = self.order_factory.limit(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL,
            quantity=self._make_qty(shares),
            price=self._make_price(limit_px),
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )
        order_id = str(order.client_order_id)
        self._exit_commission_charged = False
        self._pending_exit_order_id = order_id
        self._pending_exit_event_type = DecisionEventType[decision.action]
        self._pending_exit_reason = decision.reason_summary
        self._pending_exit_indicators = dict(decision.indicators)
        self._pending_exit_quote = quote
        self._active_exit_limit_price = float(order.price)
        if not is_reprice:
            self._exit_reprice_attempts = 0

        self.submit_order(order)
        emit_ns = py_time.monotonic_ns()
        self._record_latency(order_id, decision.action, quote_recv_ns, signal_ns, emit_ns)

    def _compute_entry_shares(
        self,
        limit_price: float,
        as_of: date,
    ) -> tuple[int, str, DecisionEventType | None, str]:
        if limit_price <= 0.0:
            return 0, f"0/{self.bot_config.target_slots}", DecisionEventType.SKIPPED_RISK_LIMIT, "non-positive limit price"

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

        quote = self._last_quote or QuoteSnapshot(
            symbol=self.symbol,
            venue=self.venue_str,
            bid=limit_price,
            ask=limit_price,
            bid_size=100,
            ask_size=100,
            ts_utc=datetime.now(timezone.utc),
        )
        current_equity, open_val, open_reserves = self._current_equity_and_exposure(quote)
        avail_eq = max(0.0, current_equity - open_val - open_reserves)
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

    def _current_equity_and_exposure(self, quote: QuoteSnapshot) -> tuple[float, float, float]:
        open_val = 0.0
        unrealized_pnl = 0.0
        local_mid = (quote.bid + quote.ask) * 0.5 if quote.bid > 0 and quote.ask > 0 else quote.ask
        for pos in self.cache.positions_open():
            qty = float(pos.quantity)
            if pos.instrument_id == self.instrument_id:
                px_val = local_mid
            else:
                cached_tick = self.cache.quote_tick(pos.instrument_id)
                if (
                    cached_tick is not None
                    and float(cached_tick.bid_price) > 0.0
                    and float(cached_tick.ask_price) > 0.0
                ):
                    px_val = (float(cached_tick.bid_price) + float(cached_tick.ask_price)) * 0.5
                else:
                    px_val = float(pos.avg_px_open)
            inst = self.cache.instrument(pos.instrument_id)
            mark_price_obj = (
                inst.make_price(max(float(inst.price_increment), px_val))
                if inst is not None
                else Price.from_str(f"{max(1e-4, px_val):.4f}")
            )
            open_val += qty * px_val
            unrealized_pnl += float(pos.unrealized_pnl(mark_price_obj))

        open_reserves = compute_open_buy_reserves(
            self.cache.orders_open(),
            self.cache.orders_inflight(),
        )

        acct = self.portfolio.account(self.instrument_id.venue)
        if acct is not None:
            currency = (
                self._instrument.quote_currency
                if self._instrument is not None
                else acct.base_currency
            )
            cash_total = float(acct.balance_total(currency)) if currency is not None else 0.0
            equity = (
                cash_total + unrealized_pnl
                if acct.is_margin_account
                else cash_total + open_val
            )
            return equity, open_val, open_reserves

        fallback_equity = (
            self.risk_guard.start_of_day_equity + self._realized_weekly_pnl
            if self.risk_guard is not None
            else self.bot_config.min_slot_notional
        )
        return fallback_equity, open_val, open_reserves

    def _handle_entry_terminal(self, order_id: str, rejected_reason: str | None) -> None:
        if order_id == self._pending_entry_order_id:
            if self.risk_guard is not None:
                if order_id in self._reserved_entry_orders:
                    self.risk_guard.ledger.on_buy_cancel(order_id)
                    self._reserved_entry_orders.discard(order_id)
                self._maybe_release_symbol_lock()
            if rejected_reason is not None and self._pending_entry_decision is not None:
                now_utc = self._pending_entry_quote.ts_utc if self._pending_entry_quote else datetime.now(timezone.utc)
                et_date = now_utc.astimezone(_ET_TZ).date()
                quote = self._pending_entry_quote or self._quote_for_bar(now_utc, 1.0)
                cost_snap = self._pending_entry_cost_check or self._snapshot_for_quote(
                    quote, 1, self._pending_entry_decision.target_move_per_share, now_utc
                )
                self._record_explanation(
                    ts_utc=now_utc,
                    trade_date=et_date,
                    event_type=DecisionEventType.SKIPPED_RISK_LIMIT,
                    shares=0,
                    limit_price=float(self._pending_entry_decision.limit_price or quote.ask),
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
                self._active_exit_limit_price = None
            if rejected_reason is not None:
                self._eod_reprice_context = None
                self._pending_exit_reprice = None
                return
            has_active_sell = any(
                o.is_sell
                for o in (
                    *self.cache.orders_open(instrument_id=self.instrument_id),
                    *self.cache.orders_inflight(instrument_id=self.instrument_id),
                )
            )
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
                        py_time.monotonic_ns(),
                        is_reprice=True,
                    )

    def _record_explanation(
        self,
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
            quote = self._last_quote or self._quote_for_bar(ts_utc, limit_price)
            eq, open_val, open_res = self._current_equity_and_exposure(quote)
            settled_cash = max(0.0, eq - open_val - open_res)
        event = TradeExplanation(
            ts_utc=ts_utc,
            symbol=self.symbol,
            venue=self.venue_str,
            strategy=self.meta().name,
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
        rec = StrategyLatencyEvent(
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
            ack_ns = max(rec.ts_order_emit_ns, py_time.monotonic_ns())
            rec.ts_broker_ack_ns = ack_ns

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

    def _quote_for_bar(self, bar_ts_utc: datetime, close_px: float) -> QuoteSnapshot:
        if _is_valid_quote(self._last_quote):
            assert self._last_quote is not None
            return self._last_quote
        bid = round(max(1e-4, close_px - 0.01), 4)
        ask = round(max(bid, close_px + 0.01), 4)
        return QuoteSnapshot(
            symbol=self.symbol,
            venue=self.venue_str,
            bid=bid,
            ask=ask,
            bid_size=100,
            ask_size=100,
            ts_utc=bar_ts_utc,
        )

    def _instrument_min_increment(self) -> float | None:
        if self._instrument is not None:
            return float(self._instrument.price_increment)
        return None

    def _marketable_entry_price(self, ask: float) -> float:
        return marketable_buy_limit(ask, min_increment=self._instrument_min_increment())

    def _marketable_exit_price(self, bid: float) -> float:
        return marketable_sell_limit(
            bid,
            self.config.max_exit_slippage_pct,
            min_increment=self._instrument_min_increment(),
        )

    def _make_price(self, value: float) -> Price:
        if self._instrument is not None:
            min_tick = float(self._instrument.price_increment)
            return self._instrument.make_price(max(min_tick, value))
        if value < 1.0:
            return Price.from_str(f"{max(1e-4, value):.4f}")
        return Price.from_str(f"{value:.2f}")

    def _make_qty(self, shares: int) -> Quantity:
        if self._instrument is not None:
            return self._instrument.make_qty(shares)
        return Quantity.from_int(shares)

    def _open_position_qty(self) -> int:
        qty = 0
        for pos in self.cache.positions_open(instrument_id=self.instrument_id):
            qty += int(pos.quantity)
        return qty

    def _has_open_orders(self) -> bool:
        return (
            self.cache.orders_open_count(instrument_id=self.instrument_id) > 0
            or self.cache.orders_inflight_count(instrument_id=self.instrument_id) > 0
        )

    def _is_flat_and_idle(self) -> bool:
        return (
            self._open_position_qty() == 0
            and self._pending_entry_order_id is None
            and not self._has_open_orders()
        )

    def _is_rth_entry_window(self, ts_utc: datetime) -> bool:
        et_dt = ts_utc.astimezone(_ET_TZ)
        if self.risk_guard is not None and not self.risk_guard.ledger.calendar.is_trading_day(
            et_dt.date()
        ):
            return False
        return _RTH_OPEN_ET <= et_dt.time() < self._eod_flat_time

    def _update_trailing_stop(self, high_px: float) -> None:
        if not self.trailing_stop or self._active_stop_pct <= 0.0:
            return
        self._active_highest_price = max(self._active_highest_price or high_px, high_px)
        trail = round(self._active_highest_price * (1.0 - self._active_stop_pct), 4)
        self._active_stop_price = max(self._active_stop_price or 0.0, trail)

    def _find_open_order(self, order_id_str: str) -> Any:
        for order in self.cache.orders_open(instrument_id=self.instrument_id):
            if str(order.client_order_id) == order_id_str:
                return order
        return None

    def _maybe_roll_session_date(self, ts_utc: datetime, quote: QuoteSnapshot) -> None:
        if self.risk_guard is None:
            return
        et_date = ts_utc.astimezone(_ET_TZ).date()
        if self._last_et_session_date is None:
            self._last_et_session_date = et_date
            return
        if et_date > self._last_et_session_date:
            self._last_et_session_date = et_date
            current_equity, _, _ = self._current_equity_and_exposure(quote)
            self.risk_guard.reset_daily_equity(current_equity)

    def _maybe_release_symbol_lock(self) -> None:
        if self.risk_guard is None:
            return
        if self._open_position_qty() > 0 or self._has_open_orders():
            return
        self.risk_guard.release_symbol_lock(self.symbol, self.meta().name)

    def _reset_active_position_state(self) -> None:
        self._active_entry_price = None
        self._active_entry_qty = 0
        self._active_entry_cost_total = 0.0
        self._active_target_price = None
        self._active_stop_price = None
        self._active_stop_pct = 0.0
        self._active_highest_price = None
        self._active_bars_held = 0
        self._active_exit_limit_price = None
        self._exit_reprice_attempts = 0
        self._pending_exit_reprice = None
        self._eod_reprice_context = None

    @staticmethod
    def _ns_to_utc(ts_ns: int) -> datetime:
        return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
