"""Configurable trading session windows (pure Python stdlib, 1:1 Rust-portable).

Supports Regular Trading Hours (09:30-16:00 ET), Extended Hours (04:00-20:00 ET),
23/5 & 24/5 overnight windows (including midnight-wrapping intervals), and 24/7 mode.
All hot-path checks operate purely on integer Eastern Time seconds-from-midnight
(0..86399) and integer weekday (0=Monday .. 6=Sunday).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

SECONDS_PER_DAY: int = 86_400


class SessionMode(StrEnum):
    """Supported trading-hours policy modes."""

    REGULAR_ONLY = "REGULAR_ONLY"
    EXTENDED_HOURS = "EXTENDED_HOURS"
    CONTINUOUS_24_5 = "CONTINUOUS_24_5"
    CONTINUOUS_24_7 = "CONTINUOUS_24_7"


def parse_hhmm_to_sec(hh_mm: str) -> int:
    """Parse an 'HH:MM' or 'HH:MM:SS' Eastern Time clock string into seconds from midnight."""
    parts = hh_mm.strip().split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Invalid HH:MM time string: {hh_mm!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    second = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError(f"Out-of-range time string: {hh_mm!r}")
    return hour * 3600 + minute * 60 + second


@dataclass(frozen=True, slots=True)
class SessionPolicy:
    """Integer-clock session window and flatten policy (1:1 mirror of Rust SessionPolicy)."""

    mode: SessionMode = SessionMode.REGULAR_ONLY
    entry_start_sec: int = 34_200  # 09:30:00 ET
    entry_end_sec: int = 57_300    # 15:55:00 ET
    flatten_sec: int | None = 57_300  # 15:55:00 ET; None disables daily EOD flatten
    weekend_flatten_weekday: int | None = None  # 4 = Friday
    weekend_flatten_sec: int | None = None
    vwap_reset_sec: int = 34_200   # 09:30:00 ET
    order_session: str = "NORMAL"  # NORMAL | AM | PM | SEAMLESS

    def is_in_time_window(self, et_sec: int) -> bool:
        """Return True if ``et_sec`` lies inside [entry_start_sec, entry_end_sec) with midnight wrap."""
        if self.entry_start_sec == self.entry_end_sec:
            return True
        if self.entry_start_sec < self.entry_end_sec:
            return self.entry_start_sec <= et_sec < self.entry_end_sec
        # Overnight wrap-around window (e.g., 20:00 -> 04:00 ET)
        return et_sec >= self.entry_start_sec or et_sec < self.entry_end_sec

    def is_entry_allowed(self, et_sec: int, et_weekday: int, is_trading_day: bool) -> bool:
        """Return True if new entries are permitted at this ET clock time and weekday."""
        if self.mode == SessionMode.CONTINUOUS_24_7:
            return self.is_in_time_window(et_sec)
        if self.mode == SessionMode.CONTINUOUS_24_5:
            if et_weekday == 5:  # Saturday closed in 24/5
                return False
            if self.should_flatten(et_sec, et_weekday):
                return False
            return self.is_in_time_window(et_sec)
        if not is_trading_day:
            return False
        if self.should_flatten(et_sec, et_weekday):
            return False
        return self.is_in_time_window(et_sec)

    def should_flatten(self, et_sec: int, et_weekday: int) -> bool:
        """Return True if open positions must be flattened at this ET clock time."""
        if self.flatten_sec is not None and et_sec >= self.flatten_sec:
            if self.entry_start_sec <= self.entry_end_sec or et_sec < self.entry_start_sec:
                return True
        if (
            self.weekend_flatten_weekday is not None
            and self.weekend_flatten_sec is not None
            and et_weekday == self.weekend_flatten_weekday
            and et_sec >= self.weekend_flatten_sec
        ):
            return True
        return False

    def effective_session_date(
        self,
        session_date_int: int,
        et_sec: int,
        prev_date_int: int,
    ) -> int:
        """Return the active VWAP/ORB trading-day integer (YYYYMMDD) respecting ``vwap_reset_sec``."""
        if self.mode in (SessionMode.CONTINUOUS_24_5, SessionMode.CONTINUOUS_24_7):
            if et_sec < self.vwap_reset_sec and prev_date_int > 0:
                return prev_date_int
        return session_date_int
