"""Pure-stdlib signal event structs and SignalEngine protocol (1:1 Rust-portable).

Leaf module with zero third-party imports and zero dependency on `schwab_bot.strategies`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from zoneinfo import ZoneInfo

_ET_TZ = ZoneInfo("America/New_York")


@dataclass(frozen=True, slots=True)
class BarEvent:
    """Flat, Rust-portable 1-minute bar + top-of-book L1 snapshot."""

    ts_utc_ns: int
    session_date_int: int  # YYYYMMDD in America/New_York
    et_seconds_from_midnight: int  # 0..86399
    et_weekday: int  # 0=Mon .. 6=Sun
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    venue: str = "NASDAQ"

    @classmethod
    def from_utc(
        cls,
        *,
        ts_utc: datetime,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        bid: float,
        ask: float,
        bid_size: int = 100,
        ask_size: int = 100,
        venue: str = "NASDAQ",
    ) -> BarEvent:
        """Construct a BarEvent from a UTC datetime (computes ET integer clock fields once)."""
        utc_dt = (
            ts_utc.replace(tzinfo=timezone.utc)
            if ts_utc.tzinfo is None
            else ts_utc.astimezone(timezone.utc)
        )
        et_dt = utc_dt.astimezone(_ET_TZ)
        ts_ns = int(round(utc_dt.timestamp() * 1_000_000_000))
        date_int = et_dt.year * 10_000 + et_dt.month * 100 + et_dt.day
        et_sec = et_dt.hour * 3600 + et_dt.minute * 60 + et_dt.second
        return cls(
            ts_utc_ns=ts_ns,
            session_date_int=date_int,
            et_seconds_from_midnight=et_sec,
            et_weekday=et_dt.weekday(),
            open=float(open),
            high=float(high),
            low=float(low),
            close=float(close),
            volume=float(volume),
            bid=float(bid),
            ask=float(ask),
            bid_size=int(bid_size),
            ask_size=int(ask_size),
            venue=venue,
        )


@dataclass(frozen=True, slots=True)
class QuoteEvent:
    """Flat, Rust-portable L1 quote tick with integer sub-penny ticks."""

    ts_utc_ns: int
    bid_ticks: int
    ask_ticks: int
    bid_size: int
    ask_size: int
    venue: str = "NASDAQ"


@dataclass(frozen=True, slots=True)
class BarSignal:
    """Deterministic per-bar signal emitted by an O(1) SignalEngine."""

    enter_long: bool
    exit_long: bool
    reason: str
    target_move_per_share: float
    stop_pct: float
    indicators: dict[str, float]


@dataclass(frozen=True, slots=True)
class QuoteEntrySignal:
    """Deterministic mid-bar quote-tick entry signal (e.g. MicroMomentum L1)."""

    limit_price_ticks: int
    target_move_ticks: int
    stop_price_ticks: int
    reason: str
    indicators: dict[str, float]


class SignalEngine(Protocol):
    """Stateful O(1) incremental signal engine (1:1 mirror of Rust SignalEngine trait)."""

    def on_bar(self, bar: BarEvent) -> BarSignal:
        """Advance indicator state by one bar and return deterministic entry/exit signal."""
        ...

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        """Optional tick-level entry hook evaluated between bars."""
        ...
