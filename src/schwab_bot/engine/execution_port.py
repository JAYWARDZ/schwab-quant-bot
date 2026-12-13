"""Broker-agnostic ExecutionPort protocol and flat event structs (1:1 Rust-portable).

Contains zero Pandas, NumPy, NautilusTrader, SQLite, or HTTP/broker imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from schwab_bot.engine.cost_gate import QuoteSnapshot


@dataclass(frozen=True, slots=True)
class OrderSubmissionAck:
    """Synchronous acknowledgement returned by ExecutionPort.submit_limit_order."""

    order_id: str
    accepted: bool
    exec_limit_price_ticks: int
    reject_reason: str | None = None


@dataclass(frozen=True, slots=True)
class OpenOrderView:
    """Immutable view of one working/inflight order scoped to (symbol, strategy)."""

    order_id: str
    side: Literal["BUY", "SELL"]
    leaves_qty: int
    limit_price_ticks: int
    is_pending_cancel: bool = False
    is_inflight: bool = False


@dataclass(frozen=True, slots=True)
class AccountMetrics:
    """Point-in-time account equity and exposure metrics used for risk gating."""

    current_equity: float
    open_long_market_value: float
    open_buy_reserves: float


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Deterministic fill notification delivered back into StrategyCore.on_order_filled."""

    order_id: str
    side: Literal["BUY", "SELL"]
    fill_price_ticks: int
    fill_qty: int
    ts_utc: datetime
    is_final: bool


@dataclass(slots=True)
class LatencyEventRecord:
    """Nanosecond quote-to-signal-to-emit-to-ack latency record for one emitted order."""

    order_id: str
    symbol: str
    action: str
    ts_quote_recv_ns: int
    ts_signal_ns: int
    ts_order_emit_ns: int
    ts_broker_ack_ns: int | None = None

    @property
    def internal_engine_us(self) -> float:
        return (self.ts_order_emit_ns - self.ts_quote_recv_ns) / 1000.0


@runtime_checkable
class ExecutionPort(Protocol):
    """Thin 7-method venue/broker bridge (maps 1:1 to Rust `trait ExecutionPort`)."""

    def next_order_id(self, side: Literal["BUY", "SELL"]) -> str:
        """Allocate a unique client order ID for the next submission."""
        ...

    def min_price_increment_ticks(self, symbol: str) -> int | None:
        """Return optional coarser venue tick increment in $0.0001 ticks, or None."""
        ...

    def submit_limit_order(
        self,
        order_id: str,
        side: Literal["BUY", "SELL"],
        shares: int,
        limit_price_ticks: int,
        reduce_only: bool,
        intent_meta: dict[str, Any],
    ) -> OrderSubmissionAck:
        """Submit a strictly LIMIT order to the venue/simulator/broker."""
        ...

    def cancel_order(self, order_id: str) -> None:
        """Request cancellation of a working order."""
        ...

    def get_open_position_qty(self, symbol: str, strategy: str) -> int:
        """Return current long open share quantity scoped to `(symbol, strategy)`."""
        ...

    def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
        """Return working/inflight orders scoped to `(symbol, strategy)` (excluding disaster stops)."""
        ...

    def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
        """Return current account equity, open long market value, and open BUY reserves."""
        ...
