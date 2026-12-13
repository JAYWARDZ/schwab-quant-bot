"""Shared NautilusTrader strategy shell, vectorized helpers, and NautilusExecutionPort.

All hot-path signal evaluation (O(1) incremental) and order/position lifecycle logic
delegates to the unified broker-agnostic `StrategyCore` — zero per-bar Pandas rebuilds.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from datetime import datetime, time, timezone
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

from schwab_bot.config import BotConfig
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.execution_port import (
    AccountMetrics,
    FillEvent,
    LatencyEventRecord,
    OpenOrderView,
    OrderSubmissionAck,
)
from schwab_bot.engine.risk_guard import RiskGuard
from schwab_bot.engine.strategy_core import StrategyCore
from schwab_bot.engine.ticks import (
    TICKS_PER_DOLLAR,
    dollars_to_ticks,
    marketable_buy_limit_ticks,
    marketable_sell_limit_ticks,
    price_to_ticks,
    ticks_to_price,
)
from schwab_bot.explainability.models import (
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
)
from schwab_bot.session import SessionPolicy
from schwab_bot.strategies.incremental import (
    BarEvent,
    BarSignal,
    QuoteEntrySignal,
    QuoteEvent,
    SignalEngine,
    create_signal_engine,
)

_NON_INDICATOR_COLS = frozenset(
    {"enter_long", "exit_long", "reason", "target_move_per_share", "stop_pct"}
)


class _DataFrameFallbackSignalEngine:
    """Compatibility SignalEngine wrapper for custom test subclasses defining only evaluate_signals_df."""

    def __init__(self, strategy_cls: type[BaseExplainableStrategy], params: dict[str, float]) -> None:
        self._cls = strategy_cls
        self._params = dict(params)
        self._history: deque[dict[str, Any]] = deque(maxlen=420)

    def on_bar(self, bar: BarEvent) -> BarSignal:
        ts_utc = datetime.fromtimestamp(bar.ts_utc_ns / 1_000_000_000, tz=timezone.utc)
        self._history.append(
            {
                "ts_utc": ts_utc,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "bid": bar.bid,
                "ask": bar.ask,
                "bid_size": bar.bid_size,
                "ask_size": bar.ask_size,
                "venue": bar.venue,
            }
        )
        sig_df = self._cls.evaluate_signals_df(pd.DataFrame(self._history), self._params)
        row = sig_df.iloc[-1]
        indicators = {
            col: float(row[col])
            for col in sig_df.columns
            if col not in _NON_INDICATOR_COLS and pd.notna(row[col])
        }
        return BarSignal(
            enter_long=bool(row["enter_long"]),
            exit_long=bool(row["exit_long"]),
            reason=str(row["reason"]),
            target_move_per_share=float(row["target_move_per_share"]),
            stop_pct=float(row["stop_pct"]),
            indicators=indicators,
        )

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        return None

_ET_TZ = ZoneInfo("America/New_York")
_RTH_OPEN_ET = time(9, 30)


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
    ask_ticks = price_to_ticks(ask)
    min_inc_ticks = (
        dollars_to_ticks(min_increment)
        if min_increment is not None and math.isfinite(min_increment) and min_increment > 0.0
        else None
    )
    return ticks_to_price(marketable_buy_limit_ticks(ask_ticks, min_increment_ticks=min_inc_ticks))


def marketable_sell_limit(
    bid: float,
    slippage_pct: float,
    min_increment: float | None = None,
) -> float:
    """Compute a marketable sell limit floored to the valid US equity tick."""
    bid_ticks = price_to_ticks(bid)
    min_inc_ticks = (
        dollars_to_ticks(min_increment)
        if min_increment is not None and math.isfinite(min_increment) and min_increment > 0.0
        else None
    )
    return ticks_to_price(
        marketable_sell_limit_ticks(bid_ticks, slippage_pct, min_increment_ticks=min_inc_ticks)
    )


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
    """Assemble standardized signal DataFrame consumed by VectorBT and tests."""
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


class NautilusExecutionPort:
    """Thin ExecutionPort implementation bridging StrategyCore to NautilusTrader Strategy."""

    def __init__(self, strategy: BaseExplainableStrategy) -> None:
        self._strat = strategy
        self._pending_orders: dict[str, Any] = {}

    def next_order_id(self, side: Literal["BUY", "SELL"]) -> str:
        # Allocate a Nautilus client_order_id directly via the strategy's id generator.
        return str(self._strat.order_factory.generate_client_order_id())

    def min_price_increment_ticks(self, symbol: str) -> int | None:
        inst = self._strat._instrument
        if inst is not None:
            inc = float(inst.price_increment)
            if math.isfinite(inc) and inc > 0.0:
                return dollars_to_ticks(inc)
        return None

    def submit_limit_order(
        self,
        order_id: str,
        side: Literal["BUY", "SELL"],
        shares: int,
        limit_price_ticks: int,
        reduce_only: bool,
        intent_meta: dict[str, Any],
    ) -> OrderSubmissionAck:
        limit_px = ticks_to_price(limit_price_ticks)
        order_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL
        order = self._strat.order_factory.limit(
            instrument_id=self._strat.instrument_id,
            order_side=order_side,
            quantity=self._strat._make_qty(shares),
            price=self._strat._make_price(limit_px),
            time_in_force=TimeInForce.GTC,
            reduce_only=reduce_only,
            client_order_id=self._strat.order_factory.generate_client_order_id()
            if not order_id
            else None,
        )
        # Keep the order's actual client_order_id synchronized with StrategyCore.
        actual_id = str(order.client_order_id)
        if actual_id != order_id:
            # Update StrategyCore pending order ID maps cleanly when Nautilus assigns its own ID
            self._strat._remap_order_id(order_id, actual_id)
        exec_ticks = price_to_ticks(float(order.price))
        self._strat.submit_order(order)
        return OrderSubmissionAck(
            order_id=actual_id,
            accepted=True,
            exec_limit_price_ticks=exec_ticks,
        )

    def cancel_order(self, order_id: str) -> None:
        for order in self._strat.cache.orders_open(instrument_id=self._strat.instrument_id):
            if str(order.client_order_id) == order_id:
                self._strat.cancel_order(order)
                return

    def get_open_position_qty(self, symbol: str, strategy: str) -> int:
        qty = 0
        for pos in self._strat.cache.positions_open(instrument_id=self._strat.instrument_id):
            qty += int(pos.quantity)
        return qty

    def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
        seen: dict[str, OpenOrderView] = {}
        for order in self._strat.cache.orders_open(instrument_id=self._strat.instrument_id):
            oid = str(order.client_order_id)
            seen[oid] = OpenOrderView(
                order_id=oid,
                side="BUY" if order.is_buy else "SELL",
                leaves_qty=int(order.leaves_qty),
                limit_price_ticks=price_to_ticks(float(order.price)),
                is_pending_cancel=bool(order.is_pending_cancel),
                is_inflight=False,
            )
        for order in self._strat.cache.orders_inflight(instrument_id=self._strat.instrument_id):
            oid = str(order.client_order_id)
            if oid not in seen:
                seen[oid] = OpenOrderView(
                    order_id=oid,
                    side="BUY" if order.is_buy else "SELL",
                    leaves_qty=int(order.leaves_qty),
                    limit_price_ticks=price_to_ticks(float(order.price)),
                    is_pending_cancel=bool(order.is_pending_cancel),
                    is_inflight=True,
                )
        return list(seen.values())

    def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
        open_val = 0.0
        unrealized_pnl = 0.0
        local_mid = (quote.bid + quote.ask) * 0.5 if quote.bid > 0 and quote.ask > 0 else quote.ask
        for pos in self._strat.cache.positions_open():
            qty = float(pos.quantity)
            if pos.instrument_id == self._strat.instrument_id:
                px_val = local_mid
            else:
                cached_tick = self._strat.cache.quote_tick(pos.instrument_id)
                if (
                    cached_tick is not None
                    and float(cached_tick.bid_price) > 0.0
                    and float(cached_tick.ask_price) > 0.0
                ):
                    px_val = (float(cached_tick.bid_price) + float(cached_tick.ask_price)) * 0.5
                else:
                    px_val = float(pos.avg_px_open)
            inst = self._strat.cache.instrument(pos.instrument_id)
            mark_price_obj = (
                inst.make_price(max(float(inst.price_increment), px_val))
                if inst is not None
                else Price.from_str(f"{max(1e-4, px_val):.4f}")
            )
            open_val += qty * px_val
            unrealized_pnl += float(pos.unrealized_pnl(mark_price_obj))

        open_reserves = compute_open_buy_reserves(
            self._strat.cache.orders_open(),
            self._strat.cache.orders_inflight(),
        )

        acct = self._strat.portfolio.account(self._strat.instrument_id.venue)
        if acct is not None:
            currency = (
                self._strat._instrument.quote_currency
                if self._strat._instrument is not None
                else acct.base_currency
            )
            cash_total = float(acct.balance_total(currency)) if currency is not None else 0.0
            equity = (
                cash_total + unrealized_pnl
                if acct.is_margin_account
                else cash_total + open_val
            )
            return AccountMetrics(
                current_equity=equity,
                open_long_market_value=open_val,
                open_buy_reserves=open_reserves,
            )

        fallback_equity = (
            self._strat.risk_guard.start_of_day_equity + self._strat._core._realized_weekly_pnl
            if self._strat.risk_guard is not None
            else self._strat.bot_config.min_slot_notional
        )
        return AccountMetrics(
            current_equity=fallback_equity,
            open_long_market_value=open_val,
            open_buy_reserves=open_reserves,
        )


class BaseExplainableStrategy(Strategy):
    """Thin NautilusTrader Strategy shell delegating all logic to deterministic StrategyCore."""

    trailing_stop: bool = False

    def __init__(
        self,
        config: ExplainableStrategyConfig,
        bot_config: BotConfig | None = None,
        risk_guard: RiskGuard | None = None,
        explanation_store: ExplanationStore | None = None,
    ) -> None:
        super().__init__(config)
        if bot_config is not None:
            self.bot_config = bot_config.model_copy(
                update={
                    "eod_flat_et": config.eod_flat_et,
                    "max_exit_slippage_pct": config.max_exit_slippage_pct,
                }
            )
        else:
            self.bot_config = BotConfig(
                eod_flat_et=config.eod_flat_et,
                max_exit_slippage_pct=config.max_exit_slippage_pct,
            )
        self.risk_guard = risk_guard
        self.explanation_store = explanation_store

        self.instrument_id = InstrumentId.from_str(config.instrument_id)
        self.bar_type = BarType.from_str(config.bar_type)
        self.symbol = self.instrument_id.symbol.value
        self.venue_str = config.venue.strip().upper() or self.instrument_id.venue.value
        self.max_exit_reprices = max(0, int(config.max_exit_reprices))
        self._instrument: Instrument | None = None

        meta = self.meta()
        merged_params: dict[str, float] = {**meta.default_params, **dict(config.params)}
        self._port = NautilusExecutionPort(self)
        signal_engine = self.create_signal_engine(
            merged_params,
            session_policy=self.bot_config.to_session_policy(),
        )
        self._core = StrategyCore(
            symbol=self.symbol,
            venue=self.venue_str,
            strategy_name=meta.name,
            display_name=meta.display_name,
            params=merged_params,
            bot_config=self.bot_config,
            signal_engine=signal_engine,
            execution_port=self._port,
            risk_guard=self.risk_guard,
            explanation_store=self.explanation_store,
            trailing_stop=self.trailing_stop,
            max_exit_reprices=self.max_exit_reprices,
        )
        self.params: dict[str, float] = self._core.params
        self.params_hash: str = self._core.params_hash
        self.explanations: list[TradeExplanation] = self._core.explanations
        self.latency_records: list[LatencyEventRecord] = self._core.latency_records

    @classmethod
    def meta(cls) -> StrategyMeta:
        raise NotImplementedError

    @classmethod
    def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
        raise NotImplementedError

    @classmethod
    def create_signal_engine(
        cls,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> SignalEngine:
        merged = {**cls.meta().default_params, **params}
        try:
            return create_signal_engine(cls.meta().name, merged, session_policy=session_policy)
        except ValueError:
            return _DataFrameFallbackSignalEngine(cls, merged)

    # Compatibility property & method shims for existing tests and subclasses
    def _open_position_qty(self) -> int:
        return self._core._open_position_qty()

    def _has_open_orders(self) -> bool:
        return self._core._has_open_orders()

    def _current_equity_and_exposure(self, quote: QuoteSnapshot) -> tuple[float, float, float]:
        m = self._port.get_account_metrics(self.symbol, quote)
        return m.current_equity, m.open_long_market_value, m.open_buy_reserves

    def _marketable_entry_price(self, ask: float) -> float:
        inc_ticks = self._port.min_price_increment_ticks(self.symbol)
        return ticks_to_price(marketable_buy_limit_ticks(price_to_ticks(ask), min_increment_ticks=inc_ticks))

    def _marketable_exit_price(self, bid: float) -> float:
        return ticks_to_price(self._core._marketable_exit_ticks(price_to_ticks(bid)))
    @property
    def _pending_entry_order_id(self) -> str | None:
        return self._core._pending_entry_order_id

    @_pending_entry_order_id.setter
    def _pending_entry_order_id(self, value: str | None) -> None:
        self._core._pending_entry_order_id = value

    @property
    def _pending_exit_order_id(self) -> str | None:
        return self._core._pending_exit_order_id

    @_pending_exit_order_id.setter
    def _pending_exit_order_id(self, value: str | None) -> None:
        self._core._pending_exit_order_id = value

    @property
    def _pending_exit_event_type(self) -> DecisionEventType | None:
        return self._core._pending_exit_event_type

    @_pending_exit_event_type.setter
    def _pending_exit_event_type(self, value: DecisionEventType | None) -> None:
        self._core._pending_exit_event_type = value

    @property
    def _last_quote(self) -> QuoteSnapshot | None:
        return self._core._last_quote

    @_last_quote.setter
    def _last_quote(self, value: QuoteSnapshot | None) -> None:
        self._core._last_quote = value

    def _handle_active_position_tick(
        self,
        quote: QuoteSnapshot,
        ts_utc: datetime,
        recv_ns: int,
    ) -> bool:
        return self._core._handle_active_position_tick(quote, ts_utc, recv_ns)

    def _enforce_eod_flat(
        self,
        quote: QuoteSnapshot,
        ts_utc: datetime,
        et_dt: datetime,
        indicators: dict[str, float],
        recv_ns: int,
    ) -> None:
        self._core._enforce_eod_flat(quote, ts_utc, et_dt, indicators, recv_ns)

    def _remap_order_id(self, old_id: str, new_id: str) -> None:
        """Synchronize Nautilus-generated client_order_id into StrategyCore tracking & ledger."""
        c = self._core
        if c._pending_entry_order_id == old_id:
            c._pending_entry_order_id = new_id
        if c._pending_exit_order_id == old_id:
            c._pending_exit_order_id = new_id
        if old_id in c._latency_by_order:
            rec = c._latency_by_order.pop(old_id)
            rec.order_id = new_id
            c._latency_by_order[new_id] = rec
        if old_id in c._reserved_entry_orders:
            c._reserved_entry_orders.discard(old_id)
            c._reserved_entry_orders.add(new_id)
            if self.risk_guard is not None:
                with self.risk_guard.ledger._lock:
                    conn = self.risk_guard.ledger._ensure_conn()
                    with conn:
                        conn.execute(
                            "UPDATE open_reservations SET order_id = ? WHERE order_id = ?",
                            (new_id, old_id),
                        )

    def on_start(self) -> None:
        self._instrument = self.cache.instrument(self.instrument_id)
        self.subscribe_quote_ticks(self.instrument_id)
        self.subscribe_bars(self.bar_type)

    def on_stop(self) -> None:
        self._core.on_stop()

    def on_quote_tick(self, tick: QuoteTick) -> None:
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
        self._core.on_quote_tick(quote)

    def on_bar(self, bar: Bar) -> None:
        bar_ts_utc = self._ns_to_utc(int(bar.ts_event))
        close_px = float(bar.close)
        q = self._core._last_quote
        if _is_valid_quote(q):
            assert q is not None
            bid_px, ask_px, bid_sz, ask_sz = q.bid, q.ask, q.bid_size, q.ask_size
        else:
            bid_px = round(max(1e-4, close_px - 0.01), 4)
            ask_px = round(max(bid_px, close_px + 0.01), 4)
            bid_sz, ask_sz = 100, 100
        bar_event = BarEvent.from_utc(
            ts_utc=bar_ts_utc,
            open=float(bar.open),
            high=float(bar.high),
            low=float(bar.low),
            close=close_px,
            volume=float(int(bar.volume)),
            bid=bid_px,
            ask=ask_px,
            bid_size=bid_sz,
            ask_size=ask_sz,
            venue=self.venue_str,
        )
        self._core.on_bar(bar_event)

    def on_order_accepted(self, event: OrderAccepted) -> None:
        self._core.on_order_accepted(str(event.client_order_id))

    def on_order_filled(self, event: OrderFilled) -> None:
        order = self.cache.order(event.client_order_id)
        is_final = bool(order.is_closed) if order is not None else True
        side: Literal["BUY", "SELL"] = "BUY" if event.order_side == OrderSide.BUY else "SELL"
        self._core.on_order_filled(
            FillEvent(
                order_id=str(event.client_order_id),
                side=side,
                fill_price_ticks=price_to_ticks(float(event.last_px)),
                fill_qty=int(event.last_qty),
                ts_utc=self._ns_to_utc(int(event.ts_event)),
                is_final=is_final,
            )
        )

    def on_order_canceled(self, event: OrderCanceled) -> None:
        self._core.on_order_canceled(str(event.client_order_id))

    def on_order_expired(self, event: OrderExpired) -> None:
        self._core.on_order_expired(str(event.client_order_id))

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._core.on_order_rejected(str(event.client_order_id), str(event.reason))

    def on_order_denied(self, event: OrderDenied) -> None:
        self._core.on_order_denied(str(event.client_order_id), str(event.reason))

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

    @staticmethod
    def _ns_to_utc(ts_ns: int) -> datetime:
        return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
