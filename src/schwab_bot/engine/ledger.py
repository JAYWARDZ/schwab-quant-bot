"""US NYSE settlement calendar and SQLite-persisted T+1 settled cash ledger."""

from __future__ import annotations

import math
import sqlite3
import threading
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel

from schwab_bot.config import BotConfig
from schwab_bot.engine.ticks import TICKS_PER_DOLLAR, dollars_to_ticks


class InsufficientSettledCashError(Exception):
    """Raised when a buy reservation exceeds available settled cash."""


class SlotAllocation(BaseModel):
    """Dynamic balance-driven slot count, per-slot budget, and share sizing."""

    active_slots: int
    slot_budget: float
    shares: int


def _observed_holiday(d: date) -> date:
    weekday = d.weekday()
    if weekday == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if weekday == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    next_first = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = next_first - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using the Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


class UsMarketCalendar:
    """US NYSE trading and DTC/Fedwire T+1 settlement calendar."""

    def __init__(self, extra_closed_dates: Iterable[date] | None = None) -> None:
        self._holiday_cache: dict[int, frozenset[date]] = {}
        self._bank_holiday_cache: dict[int, frozenset[date]] = {}
        self._extra_closed_dates: frozenset[date] = frozenset(extra_closed_dates or ())

    def holidays_for_year(self, year: int) -> frozenset[date]:
        """Return observed NYSE trading holidays for the given calendar year."""
        cached = self._holiday_cache.get(year)
        if cached is not None:
            return cached

        jan1 = date(year, 1, 1)
        new_years = date(year, 1, 2) if jan1.weekday() == 6 else jan1
        holidays: set[date] = {
            new_years,
            _nth_weekday_of_month(year, 1, 0, 3),   # MLK Jr. Day
            _nth_weekday_of_month(year, 2, 0, 3),   # Presidents' Day
            _easter_sunday(year) - timedelta(days=2),  # Good Friday
            _last_weekday_of_month(year, 5, 0),     # Memorial Day
            _observed_holiday(date(year, 7, 4)),    # Independence Day
            _nth_weekday_of_month(year, 9, 0, 1),   # Labor Day
            _nth_weekday_of_month(year, 11, 3, 4),  # Thanksgiving Day
            _observed_holiday(date(year, 12, 25)),  # Christmas Day
        }
        if year >= 2022:
            holidays.add(_observed_holiday(date(year, 6, 19)))  # Juneteenth

        frozen = frozenset(holidays)
        self._holiday_cache[year] = frozen
        return frozen

    def fedwire_bank_holidays_for_year(self, year: int) -> frozenset[date]:
        """Return non-NYSE Fedwire/DTC bank holidays (Columbus Day & Veterans Day).

        US equity exchanges remain OPEN on these dates, but DTC/Fedwire cash settlement
        is CLOSED so T+1 trades effectively settle on the next open settlement day (T+2).
        """
        cached = self._bank_holiday_cache.get(year)
        if cached is not None:
            return cached

        bank_holidays = frozenset(
            {
                _nth_weekday_of_month(year, 10, 0, 2),   # Columbus Day (2nd Mon of Oct)
                _observed_holiday(date(year, 11, 11)),   # Veterans Day (Nov 11, obs Fri/Mon)
            }
        )
        self._bank_holiday_cache[year] = bank_holidays
        return bank_holidays

    def is_trading_day(self, day: date) -> bool:
        """Return True if the NYSE is open for trading on ``day``."""
        return (
            day.weekday() < 5
            and day not in self.holidays_for_year(day.year)
            and day not in self._extra_closed_dates
        )

    def is_settlement_day(self, day: date) -> bool:
        """Return True if BOTH NYSE and DTC/Fedwire banks are open for settlement on ``day``."""
        return (
            self.is_trading_day(day)
            and day not in self.fedwire_bank_holidays_for_year(day.year)
        )

    def early_close_days_for_year(self, year: int) -> frozenset[date]:
        """Return standard NYSE 13:00 ET early-close sessions (July 3, Black Friday, Christmas Eve)."""
        early: set[date] = set()
        # Day after Thanksgiving (4th Thursday of November + 1 day = Friday)
        thanksgiving = _nth_weekday_of_month(year, 11, 3, 4)
        black_friday = thanksgiving + timedelta(days=1)
        if self.is_trading_day(black_friday):
            early.add(black_friday)
        # Day before Independence Day if Mon-Thu (and not itself a holiday)
        july3 = date(year, 7, 3)
        if july3.weekday() < 4 and self.is_trading_day(july3):
            early.add(july3)
        # Christmas Eve if Mon-Thu (and not itself a holiday)
        xmas_eve = date(year, 12, 24)
        if xmas_eve.weekday() < 4 and self.is_trading_day(xmas_eve):
            early.add(xmas_eve)
        return frozenset(early)

    def is_early_close(self, day: date) -> bool:
        """Return True if ``day`` is a scheduled NYSE 13:00 ET early-close session."""
        return self.is_trading_day(day) and day in self.early_close_days_for_year(day.year)

    def market_close_seconds_et(self, day: date) -> int:
        """Return scheduled NYSE equity close in seconds from midnight ET (13:00 on half-days, 16:00 normal)."""
        return (13 * 3600) if self.is_early_close(day) else (16 * 3600)

    def next_settlement_date(self, trade_date: date) -> date:
        """Return the T+1 US equity settlement date after ``trade_date`` (skipping Fedwire bank holidays)."""
        candidate = trade_date + timedelta(days=1)
        while not self.is_settlement_day(candidate):
            candidate += timedelta(days=1)
        return candidate


class SettledCashLedger:
    """SQLite-persisted T+1 settled cash, unsettled buckets, and buy reservations."""

    def __init__(
        self,
        db_path: Path,
        initial_settled_cash: float,
        calendar: UsMarketCalendar | None = None,
    ) -> None:
        if initial_settled_cash < 0.0:
            raise ValueError("initial_settled_cash cannot be negative")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.calendar = calendar or UsMarketCalendar()
        self._lock = threading.RLock()
        self._conn = self._open_connection()
        self._init_schema(initial_settled_cash)

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open_connection()
        return self._conn

    def close(self) -> None:
        """Close the persistent SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def __enter__(self) -> SettledCashLedger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._conn = None

    def _init_schema(self, initial_settled_cash: float) -> None:
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS settled_cash (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        balance REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS unsettled_buckets (
                        settle_date TEXT PRIMARY KEY,
                        amount REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS open_reservations (
                        order_id TEXT PRIMARY KEY,
                        remaining_amount REAL NOT NULL,
                        created_date TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT OR IGNORE INTO settled_cash (id, balance) VALUES (1, ?)",
                    (float(initial_settled_cash),),
                )

    def _settle_due_conn(self, conn: sqlite3.Connection, as_of: date) -> float:
        cutoff = as_of.isoformat()
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0.0) FROM unsettled_buckets WHERE settle_date <= ?",
            (cutoff,),
        ).fetchone()
        due = float(row[0]) if row is not None else 0.0
        if due != 0.0:
            conn.execute("DELETE FROM unsettled_buckets WHERE settle_date <= ?", (cutoff,))
            conn.execute(
                "UPDATE settled_cash SET balance = balance + ? WHERE id = 1",
                (due,),
            )
        return due

    def _available_conn(self, conn: sqlite3.Connection) -> float:
        balance = float(
            conn.execute("SELECT balance FROM settled_cash WHERE id = 1").fetchone()[0]
        )
        reserved = float(
            conn.execute(
                "SELECT COALESCE(SUM(remaining_amount), 0.0) FROM open_reservations"
            ).fetchone()[0]
        )
        return max(0.0, balance - reserved)

    def open_reservations(self) -> dict[str, float]:
        """Return mapping of order_id -> remaining reserved USD amount."""
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                "SELECT order_id, remaining_amount FROM open_reservations"
            ).fetchall()
        return {str(row[0]): float(row[1]) for row in rows}

    def settle_due(self, as_of: date) -> float:
        """Promote any unsettled proceeds due on or before ``as_of`` into settled cash."""
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                return self._settle_due_conn(conn, as_of)

    def available_settled_cash(self, as_of: date) -> float:
        """Return settled cash minus open buy reservations after settling due buckets."""
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                self._settle_due_conn(conn, as_of)
                return self._available_conn(conn)

    def unsettled_cash(self, as_of: date) -> float:
        """Return total unsettled T+1 sell proceeds still pending after ``as_of``."""
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                self._settle_due_conn(conn, as_of)
                row = conn.execute(
                    "SELECT COALESCE(SUM(amount), 0.0) FROM unsettled_buckets WHERE settle_date > ?",
                    (as_of.isoformat(),),
                ).fetchone()
                return float(row[0]) if row is not None else 0.0

    def compute_slot_allocation(
        self,
        as_of: date,
        limit_price: float,
        config: BotConfig,
    ) -> SlotAllocation:
        """Compute active slot count, per-slot budget, and whole-share order quantity."""
        avail = self.available_settled_cash(as_of)
        if not math.isfinite(limit_price) or limit_price <= 0.0:
            return SlotAllocation(active_slots=0, slot_budget=0.0, shares=0)
        avail_ticks = dollars_to_ticks(avail)
        min_slot_ticks = dollars_to_ticks(config.min_slot_notional)
        price_ticks = dollars_to_ticks(limit_price)
        if avail_ticks < min_slot_ticks or price_ticks <= 0:
            return SlotAllocation(active_slots=0, slot_budget=0.0, shares=0)

        active_slots = max(
            1,
            min(config.target_slots, int(avail_ticks // min_slot_ticks)),
        )
        slot_budget_ticks = avail_ticks // active_slots
        shares = int(slot_budget_ticks // price_ticks)
        return SlotAllocation(
            active_slots=active_slots,
            slot_budget=avail / active_slots,
            shares=shares,
        )

    def reserve_buy(
        self,
        order_id: str,
        notional: float,
        commission: float,
        as_of: date,
    ) -> None:
        """Reserve settled cash for a pending buy order or raise InsufficientSettledCashError."""
        if notional < 0.0 or commission < 0.0:
            raise ValueError("notional and commission must be non-negative")
        required = notional + commission
        required_ticks = dollars_to_ticks(required)

        with self._lock:
            conn = self._ensure_conn()
            with conn:
                self._settle_due_conn(conn, as_of)
                existing = conn.execute(
                    "SELECT 1 FROM open_reservations WHERE order_id = ?",
                    (order_id,),
                ).fetchone()
                if existing is not None:
                    raise ValueError(f"Reservation already exists for order_id={order_id!r}")

                avail = self._available_conn(conn)
                if dollars_to_ticks(avail) < required_ticks:
                    raise InsufficientSettledCashError(
                        f"Order {order_id} requires ${required:.2f}, "
                        f"but only ${avail:.2f} settled cash is available"
                    )
                conn.execute(
                    """
                    INSERT INTO open_reservations (order_id, remaining_amount, created_date)
                    VALUES (?, ?, ?)
                    """,
                    (order_id, required_ticks / TICKS_PER_DOLLAR, as_of.isoformat()),
                )

    def on_buy_fill(
        self,
        order_id: str,
        filled_notional: float,
        commission: float,
        is_final: bool,
    ) -> None:
        """Debit actual buy fill cost from settled cash and update/clear reservation."""
        if filled_notional < 0.0 or commission < 0.0:
            raise ValueError("filled_notional and commission must be non-negative")
        fill_cost = filled_notional + commission

        with self._lock:
            conn = self._ensure_conn()
            with conn:
                conn.execute(
                    "UPDATE settled_cash SET balance = balance - ? WHERE id = 1",
                    (fill_cost,),
                )
                row = conn.execute(
                    "SELECT remaining_amount FROM open_reservations WHERE order_id = ?",
                    (order_id,),
                ).fetchone()
                if row is None:
                    return
                if is_final:
                    conn.execute(
                        "DELETE FROM open_reservations WHERE order_id = ?",
                        (order_id,),
                    )
                else:
                    new_remaining = max(0.0, float(row[0]) - fill_cost)
                    conn.execute(
                        "UPDATE open_reservations SET remaining_amount = ? WHERE order_id = ?",
                        (new_remaining, order_id),
                    )

    def on_buy_cancel(self, order_id: str) -> float:
        """Cancel an open buy reservation and return the released reserved cash."""
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                row = conn.execute(
                    "SELECT remaining_amount FROM open_reservations WHERE order_id = ?",
                    (order_id,),
                ).fetchone()
                if row is None:
                    return 0.0
                released = float(row[0])
                conn.execute(
                    "DELETE FROM open_reservations WHERE order_id = ?",
                    (order_id,),
                )
                return released

    def on_sell_fill(
        self,
        order_id: str,
        gross_proceeds: float,
        commission: float,
        trade_date: date,
    ) -> date:
        """Record net sell proceeds into the T+1 unsettled bucket and return settle_date."""
        if gross_proceeds < 0.0 or commission < 0.0:
            raise ValueError("gross_proceeds and commission must be non-negative")
        net_proceeds = gross_proceeds - commission
        settle_date = self.calendar.next_settlement_date(trade_date)

        with self._lock:
            conn = self._ensure_conn()
            with conn:
                if net_proceeds >= 0.0:
                    conn.execute(
                        """
                        INSERT INTO unsettled_buckets (settle_date, amount)
                        VALUES (?, ?)
                        ON CONFLICT(settle_date)
                        DO UPDATE SET amount = amount + excluded.amount
                        """,
                        (settle_date.isoformat(), net_proceeds),
                    )
                else:
                    conn.execute(
                        "UPDATE settled_cash SET balance = balance + ? WHERE id = 1",
                        (net_proceeds,),
                    )
        return settle_date

    def reconcile_broker_settled_cash(self, broker_settled_cash: float, as_of: date) -> float:
        """Synchronize local settled cash with broker-reported settled cash and return drift."""
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                self._settle_due_conn(conn, as_of)
                local_settled = float(
                    conn.execute("SELECT balance FROM settled_cash WHERE id = 1").fetchone()[0]
                )
                drift = broker_settled_cash - local_settled
                conn.execute(
                    "UPDATE settled_cash SET balance = ? WHERE id = 1",
                    (float(broker_settled_cash),),
                )
                return drift
