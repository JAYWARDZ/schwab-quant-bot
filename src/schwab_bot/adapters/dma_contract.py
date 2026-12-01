"""Pluggable low-latency DMA/broker adapter contract and nanosecond latency telemetry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.risk_guard import OrderIntent


class LatencyRecord(BaseModel):
    """Nanosecond quote-to-signal-to-emit-to-ack latency breakdown for one order."""

    order_id: str
    ts_quote_recv_ns: int
    ts_signal_ns: int
    ts_order_emit_ns: int
    ts_broker_ack_ns: int

    @property
    def internal_engine_us(self) -> float:
        """Internal quote-receive to order-emission latency in microseconds."""
        return (self.ts_order_emit_ns - self.ts_quote_recv_ns) / 1000.0

    @property
    def wire_ack_ms(self) -> float:
        """Order-emission to broker-acknowledgement wire latency in milliseconds."""
        return (self.ts_broker_ack_ns - self.ts_order_emit_ns) / 1_000_000.0


@runtime_checkable
class DmaAdapterProtocol(Protocol):
    """Structural interface shared by SimulatedPaperAdapter, SchwabLiveAdapter, and DMA/FIX adapters."""

    def submit_limit_order(self, intent: OrderIntent) -> Any:
        """Submit a limit order intent to the execution venue or simulator."""
        ...

    def cancel_order(self, order_id: str) -> None:
        """Cancel an open working order by order_id."""
        ...

    def cancel_all_and_flatten(self, quote_map: Callable[[str], QuoteSnapshot]) -> dict[str, Any]:
        """Cancel all working orders and flatten all open positions via marketable limits."""
        ...

    def get_account_snapshot(self) -> dict[str, float]:
        """Return current account cash, exposure, and equity metrics."""
        ...
